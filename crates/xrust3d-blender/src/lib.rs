use anyhow::{bail, Context, Result};
use xrust3d_core::{SceneIr, StudioPaths};
use std::path::{Path, PathBuf};
use std::process::Command;

const BASE_CAST: &[&str] = &[
    "isco_v2",
    "dante_blue",
    "girl_ugc",
    "toby_yellow",
    "npc_student",
];

#[derive(Debug, Clone)]
pub enum RenderFrames {
    Board,
    All,
    Range(u32, u32),
    List(Vec<u32>),
}

impl RenderFrames {
    pub fn parse(spec: &str) -> Result<Self> {
        if spec == "board" {
            return Ok(Self::Board);
        }
        if spec == "all" {
            return Ok(Self::All);
        }
        if let Some((a, b)) = spec.split_once('-') {
            let start: u32 = a.trim().parse().context("Inicio de rango inválido")?;
            let end: u32 = b.trim().parse().context("Fin de rango inválido")?;
            if start > end {
                bail!("Rango inválido: {start} > {end}");
            }
            return Ok(Self::Range(start, end));
        }
        let list: Result<Vec<u32>, _> = spec.split(',').map(|s| s.trim().parse::<u32>()).collect();
        let list = list.context("Lista de fotogramas inválida (usa ej. 0,15,30 o 10-25)")?;
        if list.is_empty() {
            bail!("Lista de fotogramas vacía");
        }
        Ok(Self::List(list))
    }

    pub fn to_cli_arg(&self) -> String {
        match self {
            Self::Board => "board".to_string(),
            Self::All => "all".to_string(),
            Self::Range(a, b) => format!("{a}-{b}"),
            Self::List(v) => v
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlenderRenderConfig {
    pub blender_exe: PathBuf,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub out_dir: PathBuf,
    pub frames: RenderFrames,
    pub resume: bool,
    pub save_blend: bool,
    pub refresh_cast: bool,
    pub guide_wav: Option<PathBuf>,
}

/// Locate Blender 5.3 automatically from explicit override, `BLENDER` env var, PATH, or default install path.
pub fn find_blender(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("Blender no encontrado en {}", p.display());
    }
    if let Ok(env_b) = std::env::var("BLENDER") {
        let p = PathBuf::from(&env_b);
        if p.is_file() {
            return Ok(p);
        }
    }
    let default_win = PathBuf::from(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe");
    if default_win.is_file() {
        return Ok(default_win);
    }
    // Try PATH lookup
    if let Ok(out) = Command::new("where").arg("blender").output() {
        if out.status.success() {
            if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                let p = PathBuf::from(line.trim());
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
    }
    bail!("No se encontró Blender 5.3. Pasa --blender <ruta> o define BLENDER.");
}

/// Ensure the base R6 cast GLBs exist before running Blender Cycles.
pub fn ensure_cast_glbs(paths: &StudioPaths, force_refresh: bool) -> Result<()> {
    let cast_dir = paths.cast_dir();
    let missing = BASE_CAST
        .iter()
        .any(|name| !cast_dir.join(format!("{name}.glb")).is_file());
    if !force_refresh && !missing {
        return Ok(());
    }
    let exporter = paths.root.join("remotion").join("export-cast.mjs");
    if !exporter.is_file() {
        bail!("No existe exportador de rigs en {}", exporter.display());
    }
    let status = Command::new("node")
        .arg(&exporter)
        .current_dir(&paths.root)
        .status()
        .context("Error ejecutando export-cast.mjs")?;
    if !status.success() {
        bail!("Falló la exportación de rigs R6");
    }
    Ok(())
}

/// Optional legacy adapter, only selected via the Blender backend.
pub fn run_blender_render(
    paths: &StudioPaths,
    ir: &SceneIr,
    cfg: &BlenderRenderConfig,
) -> Result<PathBuf> {
    ensure_cast_glbs(paths, cfg.refresh_cast)?;
    std::fs::create_dir_all(&cfg.out_dir)?;

    let work_dir = cfg.out_dir.parent().unwrap_or(&cfg.out_dir);
    let ir_path = work_dir.join("scene_ir.json");
    std::fs::write(&ir_path, serde_json::to_string_pretty(ir)?)?;

    let bridge = paths.root.join("scripts/cine36/legacy_bridge.py");
    if !bridge.is_file() {
        bail!("Falta el puente Blender en {}", bridge.display());
    }

    let mut cmd = Command::new(&cfg.blender_exe);
    cmd.args([
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
    ])
    .arg(&bridge)
    .arg("--")
    .arg(&ir_path)
    .args([
        "--root",
        &paths.root.to_string_lossy(),
        "--width",
        &cfg.width.to_string(),
        "--height",
        &cfg.height.to_string(),
        "--samples",
        &cfg.samples.to_string(),
        "--out",
        &cfg.out_dir.to_string_lossy(),
        "--frames",
        &cfg.frames.to_cli_arg(),
    ]);

    if cfg.resume {
        cmd.arg("--resume");
    }

    if cfg.save_blend {
        cmd.arg("--save");
        if let Some(wav) = &cfg.guide_wav {
            if wav.is_file() {
                let guide = work_dir.join("guide.wav");
                let dur = ir.end as f64 / ir.fps as f64;
                let fade_st = (dur - 0.07).max(0.0);
                let st = Command::new("ffmpeg")
                    .args(["-v", "error", "-y", "-i"])
                    .arg(wav)
                    .args([
                        "-t",
                        &format!("{dur:.4}"),
                        "-af",
                        &format!("afade=t=out:st={fade_st:.4}:d=0.07"),
                    ])
                    .arg(&guide)
                    .status()?;
                if st.success() {
                    cmd.arg("--audio").arg(&guide);
                }
            }
        }
    }

    let status = cmd
        .current_dir(&paths.root)
        .status()
        .with_context(|| format!("No se pudo lanzar Blender ({})", cfg.blender_exe.display()))?;
    if !status.success() {
        bail!("Blender Cycles terminó con error ({status})");
    }

    Ok(ir_path)
}
