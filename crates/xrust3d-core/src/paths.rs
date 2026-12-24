use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

/// Standard folder layout for the `roblox3d` vNext studio workspace.
#[derive(Debug, Clone)]
pub struct StudioPaths {
    /// Root of `roblox3d/`
    pub root: PathBuf,
    /// Episode sources (`roblox3d/episodes`)
    pub episodes: PathBuf,
    /// Working render cache (`roblox3d/episodes/_cine36`)
    pub work: PathBuf,
    /// Delivery output directory (`../iscobox`)
    pub media: PathBuf,
    /// Shared static assets (`roblox3d/remotion/public`)
    pub public_assets: PathBuf,
    /// Shared audio SFX/music (`roblox3d/assets`)
    pub audio_assets: PathBuf,
    /// Rust engine directory (`roblox3d/engine`)
    pub engine: PathBuf,
}

impl StudioPaths {
    pub fn discover(explicit_root: Option<&Path>) -> Result<Self> {
        let root = if let Some(p) = explicit_root {
            p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
        } else if let Ok(env_root) = std::env::var("XRUST3D_ROOT").or_else(|_| std::env::var("ISCO_ROOT")) {
            PathBuf::from(env_root)
        } else {
            find_studio_root()?
        };

        let episodes = root.join("episodes");
        let work = episodes.join("_cine36");
        let media = root
            .parent()
            .map(|p| p.join("iscobox"))
            .unwrap_or_else(|| root.join("output"));
        let public_assets = root.join("remotion").join("public");
        let audio_assets = root.join("assets");
        let engine = root.parent().map(|p| p.join("xrust3d")).filter(|p| p.is_dir()).unwrap_or_else(|| root.join("engine"));

        Ok(Self {
            root,
            episodes,
            work,
            media,
            public_assets,
            audio_assets,
            engine,
        })
    }

    pub fn episode_source(&self, name: &str) -> PathBuf {
        self.episodes.join(name)
    }

    pub fn episode_work(&self, name: &str) -> PathBuf {
        self.work.join(name)
    }

    pub fn cast_dir(&self) -> PathBuf {
        self.work.join("cast")
    }

    pub fn mix_wav(&self, source_name: &str) -> PathBuf {
        self.episode_source(source_name)
            .join(format!("{source_name}_mix.wav"))
    }
}

fn find_studio_root() -> Result<PathBuf> {
    let cwd = std::env::current_dir()?;
    let mut cur = Some(cwd.as_path());
    while let Some(dir) = cur {
        if dir.join("episodes").is_dir() && dir.join("scripts").is_dir() {
            return Ok(dir.to_path_buf());
        }
        // Also check child `roblox3d/` if launched from parent workspace (`video/`)
        let child = dir.join("roblox3d");
        if child.join("episodes").is_dir() && child.join("scripts").is_dir() {
            return Ok(child);
        }
        cur = dir.parent();
    }
    bail!(
        "No se encontró la raíz de `roblox3d/` desde {}. Usa --root <ruta> o define ISCO_ROOT.",
        cwd.display()
    );
}

/// Strip UTF-8 BOM if present before JSON parsing.
pub fn read_text_utf8_bom(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("No se pudo leer {}: {e}", path.display()))?;
    Ok(raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_string())
}
