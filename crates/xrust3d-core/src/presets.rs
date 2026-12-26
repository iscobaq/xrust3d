//! Ready-made effects: `"presets": [{"use": "trueno", "set": "Calle", "at": 60}]` in a plan.
//!
//! A preset is one JSON file, so anybody can add one without touching Rust. It lives in `presets/`
//! (shared) or in `privado/presets/` (ignored by git), and it only adds things a plan could already say:
//! props, models, light, and extra fields for actors and shots. `presets/README.md` has the rules.

use crate::paths::read_text_utf8_bom;
use anyhow::{anyhow, bail, ensure, Context, Result};
use regex::{Captures, Regex};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Param {
    /// What it does, in plain words.
    pub about: String,
    /// Value when the plan leaves it out. Without one the plan has to give it.
    #[serde(default)]
    pub default: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub about: String,
    pub params: BTreeMap<String, Param>,
    /// A `presets` entry ready to copy.
    pub example: Map<String, Value>,
    /// What it adds to the plan, with `{param}` holes.
    pub adds: Map<String, Value>,
}

const LISTS: [&str; 2] = ["stage_props", "bursts"];
const BY_NAME: [&str; 2] = ["actors", "shots"];

/// Folders that hold presets, first match wins: private ones go before the shared ones.
pub fn folders(plan_path: &Path) -> Vec<PathBuf> {
    let exe = std::env::current_exe().unwrap_or_default();
    let plan = plan_path.canonicalize().unwrap_or_else(|_| plan_path.to_path_buf());
    let mut out: Vec<PathBuf> = Vec::new();
    for base in plan.ancestors().skip(1).chain(exe.ancestors().skip(1)) {
        // Next to the plan, or in the engine that sits beside the studio.
        for engine in [base.to_path_buf(), base.join("xrust3d")] {
            for dir in [engine.join("privado").join("presets"), engine.join("presets")] {
                let dir = dir.canonicalize().unwrap_or(dir);
                if dir.is_dir() && !out.contains(&dir) {
                    out.push(dir);
                }
            }
        }
    }
    out.sort_by_key(|d| !is_private(d));
    out
}

pub fn is_private(dir: &Path) -> bool {
    dir.parent().is_some_and(|p| p.ends_with("privado"))
}

pub fn load(path: &Path) -> Result<Preset> {
    let p: Preset = serde_json::from_str(&read_text_utf8_bom(path)?).with_context(|| format!("Efecto inválido en {}", path.display()))?;
    if let Some(k) = p.adds.keys().find(|k| !LISTS.contains(&k.as_str()) && !BY_NAME.contains(&k.as_str()) && *k != "models" && *k != "lights") {
        bail!("Efecto {}: `adds` no admite '{k}'. Usa stage_props, models, lights, actors, shots o bursts", path.display());
    }
    Ok(p)
}

/// Every preset found, by name, with the file it comes from.
pub fn list(dirs: &[PathBuf]) -> Result<BTreeMap<String, (PathBuf, Preset)>> {
    let mut out = BTreeMap::new();
    for dir in dirs {
        for e in std::fs::read_dir(dir).with_context(|| format!("No se pudo leer {}", dir.display()))? {
            let path = e?.path();
            if path.extension().is_some_and(|x| x == "json") {
                let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                if !out.contains_key(&name) {
                    out.insert(name, (path.clone(), load(&path)?));
                }
            }
        }
    }
    Ok(out)
}

/// Read a plan and swap its `presets` for what they add.
pub fn read_plan(path: &Path) -> Result<Value> {
    let plan: Value = serde_json::from_str(&read_text_utf8_bom(path)?).map_err(|e| anyhow!("Plan inválido en {}: {e}", path.display()))?;
    if plan.get("presets").is_none() {
        return Ok(plan);
    }
    expand(plan, &folders(path)).with_context(|| format!("En {}", path.display()))
}

pub fn expand(mut plan: Value, dirs: &[PathBuf]) -> Result<Value> {
    let uses = match plan.as_object_mut().and_then(|o| o.remove("presets")) {
        None => return Ok(plan),
        Some(Value::Array(a)) => a,
        Some(_) => bail!("`presets` es una lista: [{{\"use\": \"trueno\", ...}}]"),
    };
    for (i, u) in uses.iter().enumerate() {
        let name = u.get("use").and_then(Value::as_str).ok_or_else(|| anyhow!("presets[{i}]: falta \"use\" con el nombre del efecto"))?;
        let plain = name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-');
        let file = dirs.iter().map(|d| d.join(format!("{name}.json"))).find(|p| plain && p.is_file());
        let Some(file) = file else {
            let known = list(dirs)?.into_keys().collect::<Vec<_>>().join(", ");
            bail!("No existe el efecto '{name}'. Hay: {}", if known.is_empty() { "ninguno (falta la carpeta presets/)" } else { &known });
        };
        apply(&mut plan, &load(&file)?, u.as_object().expect("object"), i).with_context(|| format!("Efecto '{name}' (presets[{i}])"))?;
    }
    Ok(plan)
}

fn apply(plan: &mut Value, p: &Preset, given: &Map<String, Value>, nth: usize) -> Result<()> {
    if let Some(k) = given.keys().find(|k| *k != "use" && !p.params.contains_key(*k)) {
        let known = p.params.keys().cloned().collect::<Vec<_>>().join(", ");
        bail!("no tiene el ajuste '{k}'. Tiene: {known}");
    }
    let mut vals = Map::new();
    for (k, par) in &p.params {
        let v = given.get(k).or(par.default.as_ref()).ok_or_else(|| anyhow!("falta el ajuste '{k}': {}", par.about))?;
        vals.insert(k.clone(), v.clone());
    }
    let mut adds = fill(&Value::Object(p.adds.clone()), &vals)?;
    // Two uses of one preset must not share names.
    let tag = |s: &str| format!("{s}__{nth}");
    let own: HashSet<String> = adds.get("models").and_then(Value::as_object).map(|m| m.keys().cloned().collect()).unwrap_or_default();
    for prop in adds.get_mut("stage_props").and_then(Value::as_array_mut).into_iter().flatten() {
        for (key, model) in [("name", false), ("kind", true)] {
            let Some(s) = prop.get(key).and_then(Value::as_str) else { continue };
            if !model {
                prop[key] = tag(s).into();
            } else if s.strip_prefix("model:").is_some_and(|m| own.contains(m)) {
                prop[key] = tag(s).into();
            }
        }
    }
    let root = plan.as_object_mut().ok_or_else(|| anyhow!("el plan no es un objeto"))?;
    for (section, v) in adds.as_object_mut().expect("object") {
        match section.as_str() {
            "models" => {
                let to = root.entry("models").or_insert_with(|| Map::new().into()).as_object_mut().ok_or_else(|| anyhow!("`models` debe ser un objeto"))?;
                to.extend(v.as_object().into_iter().flatten().map(|(k, m)| (tag(k), m.clone())));
            }
            "lights" => {
                let to = root.entry("lights").or_insert_with(|| Map::new().into());
                merge(to, v);
            }
            s if BY_NAME.contains(&s) => {
                for (who, extra) in v.as_object().into_iter().flatten().filter(|(who, _)| !who.is_empty()) {
                    let list = root.get_mut(s).and_then(Value::as_array_mut).map(|l| l.iter_mut()).into_iter().flatten();
                    let mut found = false;
                    for item in list.filter(|x| x.get("name").and_then(Value::as_str) == Some(who)) {
                        merge(item, extra);
                        found = true;
                    }
                    ensure!(found, "no hay nadie llamado '{who}' en `{s}`");
                }
            }
            _ => {
                let to = root.entry(section.clone()).or_insert_with(|| Value::Array(Vec::new())).as_array_mut().ok_or_else(|| anyhow!("`{section}` debe ser una lista"))?;
                to.extend(v.as_array().into_iter().flatten().cloned());
            }
        }
    }
    Ok(())
}

/// Lists grow, objects merge, anything else is replaced.
fn merge(to: &mut Value, from: &Value) {
    match (to, from) {
        (Value::Array(a), Value::Array(b)) => a.extend(b.iter().cloned()),
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in b {
                match a.get_mut(k) {
                    Some(old) => merge(old, v),
                    None => {
                        a.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (to, from) => *to = from.clone(),
    }
}

fn hole() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\{([^{}]+)\}").unwrap())
}

fn fill(v: &Value, vals: &Map<String, Value>) -> Result<Value> {
    Ok(match v {
        Value::String(s) => {
            // A lone hole keeps its type: number, list or text.
            if let Some(c) = hole().captures(s).filter(|c| c[0].len() == s.len()) {
                return formula(&c[1], vals);
            }
            text(s, vals)?.into()
        }
        Value::Array(a) => a.iter().map(|x| fill(x, vals)).collect::<Result<Vec<_>>>()?.into(),
        Value::Object(o) => o.iter().map(|(k, x)| Ok((text(k, vals)?, fill(x, vals)?))).collect::<Result<Map<_, _>>>()?.into(),
        other => other.clone(),
    })
}

fn text(s: &str, vals: &Map<String, Value>) -> Result<String> {
    let mut err = None;
    let out = hole().replace_all(s, |c: &Captures| match formula(&c[1], vals) {
        Ok(Value::String(t)) => t,
        Ok(other) => other.to_string(),
        Err(e) => {
            err = Some(e);
            String::new()
        }
    });
    let out = out.into_owned();
    err.map_or(Ok(out), Err)
}

/// `name`, `name.2` (third value of a list), and `+ - *` from left to right: `at+4`, `loc.2+alto*0.5`.
fn formula(src: &str, vals: &Map<String, Value>) -> Result<Value> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^\s*([+*-]?)\s*([\p{L}_][\p{L}\p{N}_]*(?:\.\d+)?|-?\d+(?:\.\d+)?)").unwrap());
    let get = |t: &str| -> Result<Value> {
        if let Ok(n) = t.parse::<f64>() {
            return Ok(number(n));
        }
        let (name, idx) = t.split_once('.').map_or((t, None), |(n, i)| (n, i.parse::<usize>().ok()));
        let v = vals.get(name).ok_or_else(|| anyhow!("'{{{src}}}' usa '{name}', que no está en `params`"))?;
        match idx {
            None => Ok(v.clone()),
            Some(i) => v.get(i).cloned().ok_or_else(|| anyhow!("'{name}' necesita al menos {} valores", i + 1)),
        }
    };
    let (mut rest, mut acc) = (src, None::<Value>);
    while !rest.trim().is_empty() {
        let c = re.captures(rest).ok_or_else(|| anyhow!("no entiendo '{{{src}}}'"))?;
        let v = get(&c[2])?;
        acc = Some(match (acc, &c[1]) {
            (None, "") => v,
            (Some(a), op) if !op.is_empty() => combine(&a, op, &v).ok_or_else(|| anyhow!("no se puede calcular '{{{src}}}' con {a} y {v}"))?,
            _ => bail!("no entiendo '{{{src}}}'"),
        });
        rest = &rest[c[0].len()..];
    }
    acc.ok_or_else(|| anyhow!("hueco vacío '{{}}'"))
}

fn number(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 1e15 { (n as i64).into() } else { n.into() }
}

fn combine(a: &Value, op: &str, b: &Value) -> Option<Value> {
    let y = b.as_f64()?;
    if let Some(x) = a.as_f64() {
        return Some(number(match op {
            "+" => x + y,
            "-" => x - y,
            _ => x * y,
        }));
    }
    // A moment tied to a word or a shot: `@luz#2` plus 4 is `@luz#2+4`.
    let t = a.as_str().filter(|t| t.starts_with(['@', '$']) && op != "*" && y.fract() == 0.0)?;
    let cut = t.rfind(['+', '-']).filter(|i| t[i + 1..].parse::<u32>().is_ok());
    let (base, step) = cut.map_or((t, 0), |i| (&t[..i], t[i..].parse::<i64>().unwrap_or(0)));
    let step = step + if op == "+" { y as i64 } else { -y as i64 };
    Some(if step == 0 { base.into() } else { format!("{base}{step:+}").into() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{compile_plan_spec, PlanSpec};
    use serde_json::json;

    fn shared() -> Vec<PathBuf> {
        vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets")]
    }

    fn stage(uses: Value) -> Value {
        json!({"source":"demo","end":300,"sets":{"Escena":["day"]},"presets":uses,
            "models":{"caja":[{"shape":"box","size":[1,1,1],"color":"aa7744"}]},
            "actors":[{"name":"Isco","kind":"isco_v4","set":"Escena","rig":"articulated"}],
            "shots":[{"name":"Plano","set":"Escena","camera":[[0,[0,-8,2],[0,0,1],35,0],[299,[0,-8,2],[0,0,1],35,0]]}]})
    }

    #[test]
    fn formulas_keep_types_and_move_word_times() {
        let v = json!({"at": 10, "w": "@luz#2", "s": "$Calle-3", "loc": [1, 2.5, 4], "c": "ff0000"});
        let f = |s| formula(s, v.as_object().unwrap()).unwrap();
        assert_eq!((f("at+4"), f("loc"), f("loc.1*2"), f("at+loc.2-1")), (json!(14), json!([1, 2.5, 4]), json!(5), json!(13)));
        assert_eq!((f("w+4"), f("w"), f("s+3"), f("s-2"), f("c")), (json!("@luz#2+4"), json!("@luz#2"), json!("$Calle"), json!("$Calle-5"), json!("ff0000")));
        for bad in ["nada", "at at", "c+1", "loc.7", "+"] {
            assert!(formula(bad, v.as_object().unwrap()).is_err(), "{bad}");
        }
    }

    /// The rule of the folder: every preset explains itself and its example works as it is, even twice.
    #[test]
    fn every_shared_preset_follows_the_rules() {
        let all = list(&shared()).unwrap();
        assert!(all.len() >= 8, "{}", all.len());
        for (name, (_, p)) in &all {
            assert!(name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'), "'{name}': minúsculas, números y _");
            assert!(p.about.len() > 20 && p.params.values().all(|q| q.about.len() > 5), "'{name}' no se explica");
            assert_eq!(p.example.get("use"), Some(&json!(name)), "el ejemplo de '{name}' usa otro efecto");
            let ex = Value::Object(p.example.clone());
            let plan = expand(stage(json!([ex, ex])), &shared()).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let spec: PlanSpec = serde_json::from_value(plan).unwrap_or_else(|e| panic!("{name}: {e}"));
            let ir = compile_plan_spec(&spec, "demo", &[]).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let mut seen = HashSet::new();
            assert!(ir.stage_props.iter().all(|s| seen.insert(s.name.clone())), "{name}: nombres repetidos");
        }
    }

    #[test]
    fn mistakes_are_explained() {
        let err = |u| format!("{:#}", expand(stage(json!([u])), &shared()).unwrap_err());
        assert!(err(json!({"use":"truenoo"})).contains("trueno"));
        assert!(err(json!({"use":"../presets/trueno"})).contains("No existe"));
        assert!(err(json!({"use":"fuego","actor":"Isco","at":1,"colr":"ff0000"})).contains("colr"));
        assert!(err(json!({"use":"fuego","at":1})).contains("actor"));
        assert!(err(json!({"use":"fuego","actor":"Otro","at":1})).contains("Otro"));
    }
}
