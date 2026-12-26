use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::process::Command;
use xrust3d_render2d::VideoEncoder;
use xrust3d_render3d::Render3dEngine;

fn version(tool: &str) -> Result<String> {
    let out = Command::new(tool)
        .arg("-version")
        .output()
        .with_context(|| format!("No se encontró {tool} en PATH"))?;
    ensure!(out.status.success(), "{tool} terminó con {}", out.status);
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .to_string())
}

fn check<T: serde::Serialize>(result: Result<T>) -> Value {
    match result {
        Ok(v) => json!({"ok":true,"value":v}),
        Err(e) => json!({"ok":false,"error":format!("{e:#}")}),
    }
}

pub fn report() -> Value {
    let gpu = check(Render3dEngine::probe_adapter());
    let ffmpeg = check(version("ffmpeg"));
    let ffprobe = check(version("ffprobe"));
    let nvenc = check(VideoEncoder::Nvenc.probe(640, 360, 60));
    let x264 = check(VideoEncoder::X264.probe(640, 360, 60));
    let encoder = if nvenc["ok"] == true {
        Some("nvenc")
    } else if x264["ok"] == true {
        Some("x264")
    } else {
        None
    };
    let formats = gpu["value"]["formats"]
        .as_object()
        .is_some_and(|m| m.values().all(|v| v == true));
    let ok = formats && ffmpeg["ok"] == true && ffprobe["ok"] == true && encoder.is_some();
    json!({"ok":ok,"gpu":gpu,"ffmpeg":ffmpeg,"ffprobe":ffprobe,"nvenc":nvenc,"x264":x264,
        "recommended_encoder":encoder,"probe":{"width":640,"height":360,"fps":60}})
}

pub fn run(json: bool) -> Result<()> {
    let r = report();
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        for key in ["gpu", "ffmpeg", "ffprobe", "nvenc", "x264"] {
            let v = &r[key];
            if v["ok"] != true {
                println!("[--] {key}  {}", v["error"].as_str().unwrap_or_default());
            } else if key == "gpu" {
                let gpu = &v["value"];
                println!(
                    "[OK] GPU  {} ({})",
                    gpu["name"].as_str().unwrap_or_default(),
                    gpu["backend"].as_str().unwrap_or_default()
                );
                if let Some(formats) = gpu["formats"].as_object() {
                    for (name, ok) in formats {
                        println!("     {} {name}", if ok == true { "[OK]" } else { "[--]" });
                    }
                }
            } else if let Some(version) = v["value"].as_str() {
                println!("[OK] {version}");
            } else {
                println!("[OK] {key}  640×360 a 60 fps");
            }
        }
        if let Some(enc) = r["recommended_encoder"].as_str() {
            println!("Codificador recomendado  {enc}");
        }
    }
    ensure!(
        r["ok"] == true,
        "Faltan requisitos para renderizar y verificar el vídeo"
    );
    Ok(())
}
