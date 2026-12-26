//! Run with: cargo test --release -p xrust3d-cli --test gpu -- --ignored
use std::path::{Path, PathBuf};
use std::process::Command;

fn render(root: &Path, depth: u8, name: &str, selection: &[&str]) -> Vec<u8> {
    let plan = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/academia_practica/plan.json");
    let file = root.join(format!("{name}.mp4"));
    let run = Command::new(env!("CARGO_BIN_EXE_xrust3d"))
        .env("XRUST3D_READBACKS", depth.to_string())
        .arg("--root")
        .arg(root)
        .args(["produce", "demo", "--plan"])
        .arg(plan)
        .args(["--rapido", "--width", "640", "--encoder", "x264", "--out"])
        .arg(&file)
        .args(selection)
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    let frames = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&file)
        .args(["-map", "0:v", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(frames.status.success(), "{frames:?}");
    frames.stdout
}

#[test]
#[ignore = "requires GPU, FFmpeg and libx264"]
fn queued_frames_equal_serial_frames_and_partial_metadata_is_local() {
    let root = std::env::temp_dir().join(format!("xr-gpu-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    // Starts at a cut, includes 3D, graphics and captions, ends with a partial batch.
    let serial = render(&root, 1, "serial", &["--tramo", "26", "54"]);
    let queued = render(&root, 3, "queued", &["--plano", "S01b_Sneakers_Skid"]);
    assert_eq!(
        String::from_utf8_lossy(&serial),
        String::from_utf8_lossy(&queued)
    );
    assert_eq!(
        String::from_utf8_lossy(&queued)
            .lines()
            .filter(|l| !l.starts_with('#'))
            .count(),
        56
    );
    let work = root.join("episodes/_cine36/demo");
    let cuts = std::fs::read(work.join("rust_640_tramo_26_54/cuts_output.json")).unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&cuts).unwrap(),
        serde_json::json!([{"name":"S01b_Sneakers_Skid","start":0,"end":56}])
    );
    assert!(!work.join("rust_640").exists());
    std::fs::remove_dir_all(&root).unwrap();
}
