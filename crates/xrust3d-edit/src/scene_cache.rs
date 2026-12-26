//! A generated scene belongs to its inputs, not to the timestamp of plan.json.
use anyhow::{Context, Result};
use std::collections::{hash_map::DefaultHasher, BTreeSet};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Read};
use std::path::Path;

/// Hash file contents in bounded chunks, including absence of optional sidecars.
fn add_file(state: &mut DefaultHasher, path: &Path) -> Result<()> {
    path.hash(state);
    match std::fs::File::open(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false.hash(state),
        Err(e) => return Err(e).with_context(|| format!("No se pudo leer {}", path.display())),
        Ok(file) => {
            true.hash(state);
            let mut reader = BufReader::new(file);
            let len = reader.get_ref().metadata()?.len();
            len.hash(state);
            let mut left = len;
            let mut buf = vec![0; 65536];
            while left != 0 {
                let n = left.min(buf.len() as u64) as usize;
                reader.read_exact(&mut buf[..n])?;
                state.write(&buf[..n]);
                left -= n as u64;
            }
        }
    }
    Ok(())
}

/// Is the video next to this stamp the same scene, at least as large as it is needed?
/// A storyboard or a small preview reuses the full-size render instead of asking for another one.
pub fn is_fresh(stamp: &str, signature: &str, width: u32, height: u32) -> bool {
    let Some((sig, size)) = stamp.trim().rsplit_once(' ') else { return false };
    let Some((w, h)) = size.split_once('x').and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?))) else {
        return false;
    };
    let same_shape = ((w / h) / (width as f64 / height as f64) - 1.0).abs() < 0.02;
    sig == signature && w >= width as f64 && same_shape
}

/// Signature of everything the scene is made of, and its length in seconds.
pub fn fingerprint(
    plan: &Path,
    root: Option<&Path>,
    episode: Option<&str>,
    portrait: bool,
) -> Result<(String, f64)> {
    let root = root.unwrap_or_else(|| plan.parent().unwrap_or(Path::new(".")));
    let episodes = root.join("episodes");
    let (scene, dir) = xrust3d_core::compile_project(plan, &episodes)?;
    let mut state = DefaultHasher::new();
    (
        env!("CARGO_PKG_VERSION"),
        portrait,
        episode,
        plan,
        root,
    )
        .hash(&mut state);
    // The resolved plan includes expanded presets and embedded drawing SVGs.
    // Value sorts the keys of the IR's HashMaps so that a new process gets the same key.
    let mut canonical = serde_json::to_value(&scene)?;
    canonical.sort_all_objects();
    serde_json::to_vec(&canonical)?.hash(&mut state);
    for name in [
        "words.json",
        "three_props.json",
        "ayudas.json",
        "produccion.json",
    ] {
        add_file(&mut state, &dir.join(name))?;
    }
    let mix = format!("{}_mix.wav", scene.source);
    add_file(&mut state, &episodes.join(&scene.source).join(mix))?;
    let models: BTreeSet<_> = scene
        .models
        .values()
        .flatten()
        .filter_map(|p| p.file.as_deref())
        .collect();
    for file in models {
        add_file(&mut state, &root.join(file))?;
    }
    let secs = scene.end as f64 / (scene.fps as f64).max(1.0);
    Ok((format!("xr-scene-2-{:016x}", state.finish()), secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecars_and_content_invalidate_a_stable_cache() {
        let root = std::env::temp_dir().join(format!("xr-scene-cache-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let plan = root.join("plan.json");
        let model = root.join("item.glb");
        let captions = root.join("words.json");
        std::fs::write(
            &plan,
            r#"{
          "source":"check", "end":30, "sets":{"Room":["day"]},
          "models":{"Item":[{"shape":"glb","file":"item.glb"}]},
          "shots":[{"name":"A","set":"Room","camera":[
            [0,[0,-6,2],[0,0,1],35,0],[29,[0,-5,2],[0,0,1],35,0]]}]
        }"#,
        )
        .unwrap();
        let key = || fingerprint(&plan, Some(&root), None, false).unwrap().0;
        std::fs::write(&model, "abc").unwrap();
        let a = key();
        assert_eq!(a, key());
        assert_eq!(fingerprint(&plan, Some(&root), None, false).unwrap().1, 1.0);
        let stamp = format!("{a} 1920x1080");
        assert!(is_fresh(&stamp, &a, 1920, 1080));
        assert!(is_fresh(&stamp, &a, 400, 224), "a storyboard reuses the full render");
        assert!(!is_fresh(&stamp, &a, 3840, 2160), "a larger export needs a new one");
        assert!(!is_fresh(&stamp, &a, 1080, 1920));
        assert!(!is_fresh("", &a, 640, 360));
        std::fs::write(&model, "xyz").unwrap();
        let b = key();
        assert_ne!(a, b);
        std::fs::write(&captions, r#"{"words":[]}"#).unwrap();
        assert_ne!(b, key());
        for file in [model, captions, plan] {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir(root).unwrap();
    }
}
