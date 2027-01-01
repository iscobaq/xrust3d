//! A generated scene belongs to its inputs, not to the timestamp of plan.json.
use anyhow::{Context, Result};
use std::collections::{hash_map::DefaultHasher, BTreeSet};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Read};
use std::path::Path;

/// Hash file contents in bounded chunks, including absence of optional sidecars.
fn add_file(state: &mut DefaultHasher, path: &Path) -> Result<()> {
    path.file_name().hash(state);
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

// Only walk asset libraries. Never include the renderer's own output tree.
fn library(state: &mut DefaultHasher, root: &Path) -> Result<()> {
    if !root.is_dir() { return Ok(()); }
    let mut files = std::fs::read_dir(root)?.collect::<std::io::Result<Vec<_>>>()?;
    files.sort_by_key(|e| e.file_name());
    for file in files {
        let kind = file.file_type()?;
        let path = file.path();
        if kind.is_dir() {
            file.file_name().hash(state);
            library(state, &path)?;
        } else if kind.is_file() {
            file.file_name().hash(state);
            add_file(state, &path)?;
        }
    }
    Ok(())
}

fn model_inputs(state: &mut DefaultHasher, path: &Path) -> Result<()> {
    add_file(state, path)?;
    for dep in model_dependencies(path)? {add_file(state,&dep)?;}
    Ok(())
}

pub fn model_dependencies(path:&Path)->Result<Vec<std::path::PathBuf>>{
    let mut result=Vec::new();
    if !path.extension().is_some_and(|s| s.eq_ignore_ascii_case("glb") || s.eq_ignore_ascii_case("gltf")) {
        return Ok(result);
    }
    // Read the JSON chunk only. Large binary buffers have already been hashed.
    let Ok(f) = std::fs::File::open(path) else { return Ok(result) };
    let mut input = BufReader::new(f);
    use std::io::BufRead;
    let doc: serde_json::Value = if input.fill_buf()?.starts_with(b"glTF") {
        let mut header = [0;20];
        input.read_exact(&mut header)?;
        let len = u32::from_le_bytes(header[12..16].try_into().unwrap());
        serde_json::from_reader(input.take(len.into()))?
    } else {
        let Ok(value) = serde_json::from_reader(input) else { return Ok(result) };
        value
    };
    for key in ["images","buffers"] {
        for uri in doc[key].as_array().into_iter().flatten().filter_map(|v| v["uri"].as_str()) {
            if uri.starts_with("data:") || uri.contains("://") {continue;}
            let file = urlencoding::decode(uri)?;
            result.push(path.with_file_name(file.as_ref()));
        }
    }
    Ok(result)
}

/// Is the video next to this stamp the same scene, at least as large as it is needed?
/// A storyboard or a small preview reuses the full-size render instead of asking for another one.
pub fn is_fresh(stamp: &str, signature: &str, width: u32, height: u32) -> bool {
    let Some((sig, size)) = stamp.trim().rsplit_once(' ') else { return false };
    let Some((w, h)) = size.split_once('x').and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?))) else {
        return false;
    };
    let same_shape = ((w / h) / (width as f64 / height as f64) - 1.0).abs() < 0.02;
    (sig == signature || sig.strip_suffix("+rgb") == Some(signature)) && w >= width as f64 && same_shape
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
        "delivery-v3",
        xrust3d_core::clean_output(),
        portrait,
        episode,
        std::env::var("XRUST3D_PROFILE").ok(),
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
    for actor in &scene.actors {
        if let Some(file) = actor.speech.as_ref().and_then(|s| s.wav.as_ref()) {
            add_file(&mut state, &root.join(file))?;
        }
    }
    let models: BTreeSet<_> = scene
        .models
        .values()
        .flatten()
        .filter_map(|p| p.file.as_deref())
        .collect();
    for file in models {
        model_inputs(&mut state, &root.join(file))?;
    }
    for dir in ["remotion/public/faces", "remotion/public/baam_ugc", "episodes/_cine36/ropa2d",
                "episodes/_cine36/cast", "assets/cast"] {
        dir.hash(&mut state);
        library(&mut state, &root.join(dir))?;
    }
    let secs = scene.end as f64 / (scene.fps as f64).max(1.0);
    Ok((format!("xr-scene-3-{:016x}", state.finish()), secs))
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
        assert!(!is_fresh(&stamp, &format!("{a}+rgb"), 640, 360));
        assert!(is_fresh(&format!("{a}+rgb 640x360"), &a, 640, 360));
        std::fs::write(&model, "xyz").unwrap();
        let b = key();
        assert_ne!(a, b);
        std::fs::write(&captions, r#"{"words":[]}"#).unwrap();
        assert_ne!(b, key());
        let faces = root.join("remotion/public/faces");
        std::fs::create_dir_all(&faces).unwrap();
        let texture = faces.join("face.png");
        let before = key();
        std::fs::write(&texture,"abc").unwrap();
        let changed = key();
        assert_ne!(before, changed);
        std::fs::write(&texture,"xyz").unwrap();
        assert_ne!(changed, key());
        std::fs::remove_file(texture).unwrap();
        assert_eq!(before, key());
        for sub in ["remotion/public/faces","remotion/public","remotion"] {
            std::fs::remove_dir(root.join(sub)).unwrap();
        }
        std::fs::write(&model,r#"{"images":[{"uri":"my%20map.png"}]}"#).unwrap();
        let a = key();
        let sidecar = root.join("my map.png");
        std::fs::write(&sidecar,"abc").unwrap();
        assert_ne!(a,key());
        for file in [model, captions, plan, sidecar] {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir(root).unwrap();
    }
}
