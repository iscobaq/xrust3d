//! Reading and changing `edit.json` as a document, without losing what the person wrote.
use crate::timeline::{check_edit, parse_edit_project, EditValidationReport};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};
use xrust3d_core::paths::read_text_utf8_bom;

/// JSON Schema of `edit.json`: every field, its default and what it does.
pub const EDIT_SCHEMA: &str = include_str!("../schema/edit.v1.schema.json");

pub fn read_edit(path: &Path) -> Result<Value> {
    serde_json::from_str(&read_text_utf8_bom(path)?).with_context(|| format!("JSON inválido en {}", path.display()))
}

/// Apply `patch` over `target`: objects merge, `null` removes, anything else replaces.
/// A list can also be changed item by item with an object whose keys are the `id` or the position:
/// `{"clips": {"hook": {"trim_end": 5}, "3": null}}`.
pub fn merge(target: &mut Value, patch: &Value) -> Result<()> {
    match (target, patch) {
        (Value::Object(t), Value::Object(p)) => {
            for (key, change) in p {
                if change.is_null() {
                    t.remove(key);
                } else {
                    merge(t.entry(key.clone()).or_insert(Value::Null), change)
                        .with_context(|| format!("en '{key}'"))?;
                }
            }
        }
        (Value::Array(list), Value::Object(p)) => {
            // Find everything first: removing one item must not move the others.
            let mut found = Vec::new();
            for (key, change) in p {
                let at = list
                    .iter()
                    .position(|item| item["id"] == key.as_str())
                    .or_else(|| key.parse::<usize>().ok().filter(|&i| i < list.len()));
                match at {
                    Some(i) => found.push((i, change)),
                    None => bail!("no hay ningún elemento '{key}' (usa su id o su posición, de 0 a {})", list.len().saturating_sub(1)),
                }
            }
            found.sort_by_key(|(i, _)| std::cmp::Reverse(*i));
            for (i, change) in found {
                if change.is_null() {
                    list.remove(i);
                } else {
                    merge(&mut list[i], change)?;
                }
            }
        }
        (t, p) => *t = p.clone(),
    }
    Ok(())
}

/// Check a project and write it. One that does not compile is not written.
/// The previous version stays next to it as `<name>.prev`.
pub fn save_edit(path: &Path, project: &Value, studio_root: Option<&Path>) -> Result<EditValidationReport> {
    let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let report = check_edit(&parse_edit_project(project.clone())?, base_dir, studio_root)?.validation_report();
    std::fs::create_dir_all(base_dir)?;
    if path.is_file() {
        std::fs::copy(path, beside(path, "prev"))?;
    }
    // Write aside and rename, so that a cut never leaves half a file.
    let tmp = beside(path, "tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(project)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(report)
}

/// Keep a copy of a project that is about to be generated again: it may have changes made by hand.
pub fn keep_copy(path: &Path) -> Result<Option<PathBuf>> {
    if !path.is_file() {
        return Ok(None);
    }
    let copy = (1..).map(|n| beside(path, &format!("bak{n}"))).find(|p| !p.exists()).unwrap();
    std::fs::copy(path, &copy)?;
    Ok(Some(copy))
}

fn beside(path: &Path, ending: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{ending}"));
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn schema_and_project_have_the_same_fields() {
        let schema: Value = serde_json::from_str(EDIT_SCHEMA).unwrap();
        let clip = json!({"source": "a", "transition_in": {"kind": "flash"}, "color": {}});
        let full = json!({
            "clips": [clip], "graphics": [{"kind": "title"}], "subtitles": {},
            "audio": {"music": [{"path": "m"}], "sfx": [{"at": 0, "sound": "pop"}]}
        });
        let known = serde_json::to_value(parse_edit_project(full).unwrap()).unwrap();
        let fields = |v: &Value| {
            let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
            k.sort();
            k
        };
        let def = |name: &str| fields(&schema["definitions"][name]["properties"]);
        assert_eq!(fields(&schema["properties"]), fields(&known));
        for (name, value) in [
            ("clip", &known["clips"][0]),
            ("transform", &known["clips"][0]["transform"]),
            ("frame", &known["clips"][0]["frame"]),
            ("transition", &known["clips"][0]["transition_in"]),
            ("color", &known["color"]),
            ("graphic", &known["graphics"][0]),
            ("subtitles", &known["subtitles"]),
            ("audio", &known["audio"]),
            ("voice_chain", &known["audio"]["voice_chain"]),
            ("music", &known["audio"]["music"][0]),
            ("sfx", &known["audio"]["sfx"][0]),
        ] {
            assert_eq!(def(name), fields(value), "{name}");
            // What the program itself writes as null must be accepted.
            for (field, _) in value.as_object().unwrap().iter().filter(|(_, v)| v.is_null()) {
                let rule = &schema["definitions"][name]["properties"][field];
                let null = |list: &Value| list.as_array().is_some_and(|l| l.iter().any(|x| x.is_null() || x == "null" || x["type"] == "null"));
                assert!(["type", "enum", "oneOf", "anyOf"].iter().any(|k| null(&rule[*k])), "{name}.{field}");
            }
        }
        assert_eq!(
            schema["definitions"]["transition"]["properties"]["kind"]["enum"],
            json!(crate::timeline::VALID_TRANSITIONS)
        );
        assert_eq!(
            schema["definitions"]["graphic"]["properties"]["kind"]["enum"],
            json!(crate::timeline::GRAPHIC_KINDS)
        );
    }

    #[test]
    fn a_patch_changes_items_by_id_or_position() {
        let mut p = json!({"name": "a", "clips": [{"id": "x", "speed": 1}, {"id": "y"}, {"id": "z"}], "color": {"grain": 0.1}});
        merge(&mut p, &json!({"clips": {"0": null, "z": {"speed": 2}}, "color": {"grain": null, "exposure": 1}})).unwrap();
        assert_eq!(p, json!({"name": "a", "clips": [{"id": "y"}, {"id": "z", "speed": 2}], "color": {"exposure": 1}}));
        assert!(merge(&mut p, &json!({"clips": {"nadie": {"speed": 2}}})).is_err());
        merge(&mut p, &json!({"clips": [{"id": "solo"}]})).unwrap();
        assert_eq!(p["clips"], json!([{"id": "solo"}]));
    }

    #[test]
    fn only_a_valid_project_is_saved_and_the_previous_one_stays() {
        let dir = std::env::temp_dir().join(format!("xr-edit-save-{}", std::process::id()));
        let file = dir.join("edit.json");
        let project = |secs: f64| {
            json!({"sources": {"c": {"kind": "color", "color": "#112233"}}, "clips": [{"source": "c", "duration": secs, "sped": 2}]})
        };
        let report = save_edit(&file, &project(2.0), None).unwrap();
        assert!(report.warnings.iter().any(|w| w.contains("clips[0].sped") && w.contains("'speed'")), "{:?}", report.warnings);
        assert!(save_edit(&file, &json!({"clips": []}), None).is_err());
        assert_eq!(read_edit(&file).unwrap(), project(2.0));
        save_edit(&file, &project(3.0), None).unwrap();
        assert_eq!(read_edit(&beside(&file, "prev")).unwrap(), project(2.0));
        assert!(keep_copy(&file).unwrap().unwrap().ends_with("edit.json.bak1"));
        assert!(keep_copy(&file).unwrap().unwrap().ends_with("edit.json.bak2"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
