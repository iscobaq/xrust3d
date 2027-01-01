//! Small, deterministic Spanish storyboard assistant. Its output is a normal editable plan.
use super::*;
use anyhow::ensure;
use serde_json::{json, Value};
use xrust3d_core::{plan::compile_project_text, SceneIr};
use xrust3d_render3d::anim::{eval_actor_pose_raw, eval_stage_prop_pose};

#[derive(clap::Args)]
pub struct Options {
    /// Acciones en español, por ejemplo «Saluda, sonríe y baila».
    #[arg(default_value = "")]
    descripcion: String,
    /// Reencuadra una escena ya escrita en vez de crear una nueva.
    #[arg(long)]
    plan: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    /// Texto de referencia. ISCO conserva la boca original y usa expresiones.
    #[arg(long)]
    dice: Option<String>,
    #[arg(long, default_value_t = 6)]
    segundos: u32,
    #[arg(long)]
    vertical: bool,
    #[arg(long)]
    bake: bool,
}

fn storyboard(text: &str, speech: Option<&str>, seconds: u32, portrait: bool) -> Result<Value> {
    ensure!((2..=600).contains(&seconds), "Duración de 2 a 600 segundos");
    ensure!(
        !text.trim().is_empty() || speech.is_some(),
        "Escribe una descripción o usa --plan"
    );
    let end = seconds * 30;
    let text = text.to_lowercase();
    let mut beats = Vec::new();
    for word in text.split(|c: char| !c.is_alphabetic()) {
        let verb = match word {
            "saluda" | "saludar" => "wave",
            "señala" | "apunta" => "point",
            "rie" | "ríe" | "riendo" => "laugh",
            "baila" | "bailar" => "dance",
            "asiente" => "nod",
            "piensa" => "think",
            "salta" | "saltar" => "jump",
            "gira" => "spin",
            "aplaude" => "clap",
            "celebra" => "cheer",
            "llora" => "cry",
            "trepa" | "escala" => "climb",
            "abraza" => "hug",
            "empuja" => "push",
            "tira" => "pull",
            "recoge" => "pick_up",
            "levanta" => "lift",
            "carga" | "sostiene" => "carry",
            "habla" | "dice" | "explica" => "talk",
            "sienta" => "sit",
            "mira" => "look_around",
            "suspira" => "sigh",
            "sorprende" => "startle",
            "agacha" => "crouch",
            "bebe" => "drink",
            "niega" => "deny",
            "cae" => "fall_back",
            _ => continue,
        };
        beats.push(verb);
    }
    if beats.is_empty() {
        beats.push(if speech.is_some() { "talk" } else { "wave" });
    }
    ensure!(
        beats.len() as u32 <= end / 12,
        "Amplía la duración para que quepan los gestos"
    );
    let step = end / beats.len() as u32;
    let mut actions = vec![];
    let mut props = vec![];
    for (i, &verb) in beats.iter().enumerate() {
        let at = i as u32 * step;
        actions.push(json!({"do":verb,"at":at,"frames":step,"reps":if verb=="talk"{(step/22).max(1)}else{1}}));
        if matches!(verb, "carry" | "lift" | "pick_up" | "push" | "pull") {
            props.push(
                json!({"name":format!("Caja {}",i+1),"set":"S","kind":"model:caja",
                "window":[at,at+step],"loc":[0,-0.05,0],"follow":{"to":"Luz.hands","lag":0}}),
            );
        }
    }
    let isco = text
        .split(|c: char| !c.is_alphabetic())
        .any(|name| name == "isco");
    let mut actor = json!({"name":"Luz","kind":"acad_mc","rig":"articulated","set":"S","opts":{"grip_width":0.68},
        "faces":[[0,"acad_face:girl_cheerful"]],"actions":actions});
    if isco {
        actor["name"] = json!("Isco");
        actor["kind"] = json!("isco_v4");
        actor["size"] = json!(0.95);
        actor["opts"] = json!({"body":"bloque","outfit":"camisa","streak":"3f8f63","badge":true,"grip_width":0.68});
        let mut faces = Vec::new();
        for (i, &verb) in beats.iter().enumerate() {
            let face = match verb {
                "think" | "deny" => "baam_suspicious_squint",
                "cry" | "startle" => "baam_serious_fear",
                "push" | "lift" | "pick_up" | "climb" => "baam_serious_mute",
                "cheer" | "laugh" => "baam_proud_closed",
                _ => "baam_classic_happy",
            };
            faces.push(json!([i as u32 * step, face]));
        }
        actor["faces"] = Value::Array(faces);
        for p in &mut props {
            p["follow"]["to"] = json!("Isco.hands");
        }
        if let Some(line) = speech {
            actor["speech"] = json!({"text":line,"start":2,"frames":end-4});
        }
    } else if let Some(line) = speech {
        actor["speech"] = json!({"text":line,"start":2,"frames":end-4,"expression":true,"mouth":[0.50,0.72,0.17]});
    }
    let mut shots = vec![];
    let count = if isco {
        (seconds * 2).div_ceil(3)
    } else {
        seconds.div_ceil(3).min(60)
    };
    for i in 0..count {
        let start = i * end / count;
        let finish = (i + 1) * end / count - 1;
        shots.push(json!({"name":format!("Plano {}",i+1),"set":"S","camera":[
            [start,[0,-6,2],[0,0,1.3],32,0],[finish,[0,-6,2],[0,0,1.3],32,0]]}));
    }
    let mut plan = json!({"source":"direccion","fps":30,"end":end,"output_fps":60,"finish":"clean",
        "flow":1,"alive":1,"secondary_physics":true,"ik":true,"portrait":portrait||text.contains("vertical"),
        "sets":{"S":["studio"]},"shots":shots,"actors":[actor],"stage_props":props});
    if isco {
        plan["finish"] = json!("isco");
        plan["sharp"] = json!(1);
        plan["lights"] = json!({"S":[[0,{"soft":1,"haze":0.08,"sky_strength":1,"sun_energy":3.0,"sun_dir":[-0.45,-0.75,0.55]}]]});
    }
    if !plan["stage_props"].as_array().unwrap().is_empty() {
        plan["models"] = json!({"caja":[{"shape":"box","color":"bf8147","material":"wood","size":[0.44,0.34,0.38],"bevel":0.012}]});
    }
    Ok(plan)
}

type Point = [f64; 3];
fn blocked(eye: Point, center: Point, obstacle: Point, r: f64) -> bool {
    let d: Point = std::array::from_fn(|i| center[i] - eye[i]);
    let dot: f64 = (0..3).map(|i| (obstacle[i] - eye[i]) * d[i]).sum();
    let u = (dot / d.iter().map(|x| x * x).sum::<f64>().max(1e-8)).clamp(0.0, 1.0);
    (0..3)
        .map(|i| (eye[i] + u * d[i] - obstacle[i]).powi(2))
        .sum::<f64>()
        < r * r
}

fn recamera(plan: &mut Value, ir: &SceneIr) -> Result<()> {
    let mut last_side = 0.0f64;
    let shots = plan["shots"].as_array_mut().context("Faltan los planos")?;
    ensure!(
        shots.len() == ir.shots.len(),
        "Expande las plantillas antes de reencuadrar"
    );
    for (i, (s, raw)) in ir.shots.iter().zip(shots).enumerate() {
        if raw.get("track").is_some() {
            continue;
        }
        let mut keys = vec![];
        let step = ir.fps.max(1);
        let mut f = s.start;
        loop {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for a in ir
                .actors
                .iter()
                .filter(|a| a.set == s.set && a.window.is_none_or(|[u, v]| u <= f && f < v))
            {
                let pose = eval_actor_pose_raw(a, f as f32, s.start as f32);
                for k in 0..3 {
                    let p = pose.loc[k] as f64;
                    lo[k] = lo[k].min(p - if k == 2 { 0.12 } else { 0.85 } * a.size);
                    hi[k] = hi[k].max(p + if k == 2 { 2.72 } else { 0.85 } * a.size);
                }
            }
            if !lo[0].is_finite() {
                keys.clear();
                break;
            }
            let target: Point = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
            let lens = if i % 2 == 0 { 32.0 } else { 42.0 };
            let (fx, fy) = if ir.portrait {
                (9.0 / 16.0, 1.0)
            } else {
                (1.0, 9.0 / 16.0)
            };
            let radius = ((hi[0] - lo[0]) / fx).max((hi[2] - lo[2]) / fy) * 0.58;
            let dist = radius * lens / 18.0 + 0.5 * (hi[1] - lo[1]);
            let desired = if i % 2 == 0 { -0.28 } else { 0.28 };
            let mut obstacles = vec![];
            for p in ir.stage_props.iter().filter(|p| {
                p.set == s.set
                    && p.follow.is_none()
                    && p.window.is_none_or(|[u, v]| u <= f && f < v)
            }) {
                let (loc, _, scale) = eval_stage_prop_pose(p, f as f32);
                let r = p
                    .kind
                    .strip_prefix("model:")
                    .and_then(|k| ir.models.get(k))
                    .map_or(0.45, |parts| {
                        parts
                            .iter()
                            .map(|part| {
                                part.size.iter().map(|a| a * a).sum::<f64>().sqrt() * 0.5
                                    + part.loc.iter().map(|a| a * a).sum::<f64>().sqrt()
                            })
                            .fold(0.1, f64::max)
                    });
                obstacles.push((loc.to_array().map(f64::from), r * scale as f64 + 0.13));
            }
            let mut best = (f64::INFINITY, [0.0; 3], 0.0);
            for side in [0.0, 0.28, -0.28, 0.68, -0.68, 1.1, -1.1] as [f64; 7] {
                for lift in [0.12, 0.38, 0.70] {
                    let eye = [
                        target[0] + side.sin() * dist,
                        target[1] - side.cos() * dist,
                        target[2] + dist * lift,
                    ];
                    let occluded = obstacles
                        .iter()
                        .filter(|&&(o, r)| blocked(eye, target, o, r))
                        .count();
                    let cost = occluded as f64 * 100.0
                        + (side - desired).abs()
                        + lift
                        + (side - last_side).abs() * 0.42;
                    if cost < best.0 {
                        best = (cost, eye, side);
                    }
                }
            }
            last_side = best.2;
            keys.push(json!([f, best.1, target, lens, 0]));
            if f == s.end - 1 {
                break;
            }
            f = if s.end - 1 - f <= step + step / 3 {
                s.end - 1
            } else {
                f + step
            };
        }
        if keys.len() >= 2 {
            raw["camera"] = Value::Array(keys);
        }
    }
    Ok(())
}

pub fn generate(
    paths: &StudioPaths,
    description: &str,
    line: Option<&str>,
    seconds: u32,
    portrait: bool,
) -> Result<Value> {
    let mut p = storyboard(description, line, seconds, portrait)?;
    finish(paths, &mut p, &paths.episodes.join("direccion/plan.json"))?;
    Ok(p)
}
fn finish(paths: &StudioPaths, p: &mut Value, at: &Path) -> Result<()> {
    let (ir, _) = compile_project_text(&p.to_string(), at, &paths.episodes)?;
    recamera(p, &ir)?;
    let (ir, _) = compile_project_text(&p.to_string(), at, &paths.episodes)?;
    let audit = audit_scene_coherence(&ir);
    if let Some(err) = audit.errors().next() {
        bail!("{} en f{}. {}", err.gate, err.frame, err.message);
    }
    for n in xrust3d_render3d::continuity::review(&ir)
        .notes
        .iter()
        .take(6)
    {
        eprintln!("{} · f{} · {}", n.shot, n.frame, n.text);
    }
    Ok(())
}
pub fn run(paths: &StudioPaths, o: Options) -> Result<()> {
    let mut plan = if let Some(source) = o.plan {
        ensure!(
            o.descripcion.is_empty() && o.dice.is_none(),
            "Usa --plan para reencuadrar o una descripción para crear"
        );
        serde_json::from_str(&read_text_utf8_bom(&source)?)?
    } else {
        storyboard(&o.descripcion, o.dice.as_deref(), o.segundos, o.vertical)?
    };
    if o.bake {
        plan["bake"] = json!(true);
        plan["ssr"] = json!(true);
    }
    finish(paths, &mut plan, &o.out)?;
    if let Some(dir) = o.out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&o.out)
        .with_context(|| format!("Elige un destino nuevo para el plan {}", o.out.display()))?;
    writeln!(file, "{}", serde_json::to_string_pretty(&plan)?)?;
    println!("[OK] Plan editable en {}", o.out.display());
    Ok(())
}

#[test]
fn isco_keeps_costume_and_changes_expression() {
    let v = storyboard("Isco saluda y piensa", Some("Hola"), 4, false).unwrap();
    let a = &v["actors"][0];
    assert_eq!(v["finish"], "isco");
    assert_eq!(a["kind"], "isco_v4");
    assert_eq!(a["opts"]["outfit"], "camisa");
    assert_eq!(a["speech"]["text"], "Hola");
    assert_ne!(a["faces"][0][1], a["faces"][1][1]);
    assert_eq!(v["shots"].as_array().unwrap().len(), 3);
}

#[test]
fn turns_away_from_foreground() {
    let obstacle = [0., -2., 1.];
    assert!(blocked([0., -5., 1.], [0., 0., 1.], obstacle, 0.5));
    assert!(!blocked([3., -4., 1.], [0., 0., 1.], obstacle, 0.5));
}
