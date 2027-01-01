//! Run with: cargo test --release -p xrust3d-cli --test gpu -- --ignored
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
#[ignore = "requires a GPU"]
fn isco_board_has_readable_labels_and_lit_rock() {
    let root = std::env::temp_dir().join(format!("xr-rock-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let plan = serde_json::json!({
        "source":"check","finish":"isco","end":12,"sets":{"S":["model:wall"]},
        "models":{"wall":[{"shape":"box","color":"766fa1","size":[15,1,10],"material":"rock","loc":[0,0,1]}]},
        "shots":[{"name":"Rock","set":"S","camera":[
            [0,[0,-3,1],[0,0,1],36,0],[11,[0,-3,1],[0,0,1],36,0]]}]
    });
    let file = root.join("plan.json");
    std::fs::write(&file, plan.to_string()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_xrust3d"))
        .env_remove("XRUST3D_CLEAN")
        .env_remove("XRUST3D_PROFILE")
        .arg("--root").arg(&root)
        .args(["render3d", "check", "--plan"]).arg(file)
        .args(["--board","--width","320"]).output().unwrap();
    assert!(run.status.success(), "{run:?}");
    let sheet = image::open(root.join("episodes/_cine36/check/board_rust.jpg")).unwrap().to_luma8();
    assert_eq!(sheet.dimensions(), (960,202));
    for tile in 0..3 {
        let start = tile * 320;
        let label = image::imageops::crop_imm(&sheet, start, 183, 180, 17).to_image();
        assert!(label.pixels().filter(|p| p[0] > 170).count() > 25);
        let rock = image::imageops::crop_imm(&sheet, start + 80, 40, 160, 100).to_image();
        let pixels = rock.as_raw();
        assert!(pixels.iter().max().unwrap() - pixels.iter().min().unwrap() > 10, "rock was painted as flat ink");
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
#[ignore = "requires a GPU"]
fn stationary_svg_keeps_its_colors_and_position_in_a_lit_3d_scene() {
    let root = std::env::temp_dir().join(format!("xr-ink-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="100" viewBox="0 0 300 100">
        <rect width="100" height="100" fill="#ec3664"/>
        <rect x="100" width="100" height="100" fill="#2079bf"/>
        <rect x="200" width="100" height="100" fill="#f3f3f3"/>
    </svg>"##;
    let plan = serde_json::json!({
        "source":"ink","end":30,"sets":{"F":["studio"]},
        "stage_props":[{"name":"card","kind":"drawing","set":"F",
            "loc":[0,0,1.5],"drawing":{"show":svg,"height":1}}],
        "shots":[{"name":"Fixed","set":"F","camera":[
            [0,[0,-5,2],[0,0,2],36,0],[29,[0,-5,2],[0,0,2],36,0]]}]
    });
    let file = root.join("plan.json");
    std::fs::write(&file, plan.to_string()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_xrust3d"))
        .env_remove("XRUST3D_CLEAN")
        .arg("--root")
        .arg(&root)
        .args(["render3d", "ink", "--plan"])
        .arg(file)
        .args(["--frames", "0,15,29", "--width", "640"])
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    let mut reference = Vec::new();
    for frame in [0, 15, 29] {
        let output = root.join(format!(
            "episodes/_cine36/ink/full_640/f{frame:04}_rust.png"
        ));
        let rgb = image::open(output).unwrap().to_rgb8();
        for (x, color) in [
            (192, [236, 54, 100]),
            (320, [32, 121, 191]),
            (448, [243, 243, 243]),
        ] {
            for (a, b) in rgb.get_pixel(x, 180).0.into_iter().zip(color) {
                assert!(
                    a.abs_diff(b) <= 1,
                    "frame {frame}, x={x}, channel {a}, expected {b}"
                );
            }
        }
        // Compare the card and its internal edges. The moving sky is outside the region.
        let card = image::imageops::crop_imm(&rgb, 128, 116, 384, 128)
            .to_image()
            .into_raw();
        if frame == 0 {
            reference = card;
        } else {
            assert!(card == reference, "card drifted at {frame}");
        }
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
#[ignore = "requires a GPU, FFmpeg and libx264rgb"]
fn neutral_2d_and_clean_override_preserve_rgb_and_single_pixel_edges() {
    let root = std::env::temp_dir().join(format!("xr-color-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let chart = image::RgbImage::from_fn(512, 256, |x, y| {
        let b = if (x + y) % 2 == 0 { 255 } else { 0 };
        image::Rgb([x as u8, y as u8, b])
    });
    chart.save(root.join("chart.png")).unwrap();
    let mut project = serde_json::json!({
        "width":512, "height":256, "fps":30,
        "sources":{"chart":{"kind":"image","path":"chart.png"}},
        "clips":[{"source":"chart","duration":1}]
    });
    let preview = |doc: &serde_json::Value, clean: bool| {
        let path = root.join("edit.json");
        let png = root.join("frame.png");
        std::fs::write(&path, doc.to_string()).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_xrust3d"));
        cmd.env_remove("XRUST3D_CLEAN")
            .arg("--root")
            .arg(&root)
            .args(["edit", "preview"])
            .arg(&path)
            .arg("--out")
            .arg(&png);
        if clean {
            cmd.arg("--limpio");
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(std::fs::read_to_string(path).unwrap(), doc.to_string());
        image::open(png).unwrap().to_rgb8()
    };
    let differences = |result: image::RgbImage| {
        assert_eq!(result.dimensions(), chart.dimensions());
        result
            .pixels()
            .zip(chart.pixels())
            .filter(|(a, b)| a != b)
            .count()
    };
    assert_eq!(differences(preview(&project, false)), 0);
    project["color"] = serde_json::json!({"lut":"film_warm","grain":0.04,"vignette":0.25});
    project["clips"][0]["color"] = serde_json::json!({"saturation":0.2,"contrast":1.2});
    assert!(differences(preview(&project, false)) > 10000);
    assert_eq!(differences(preview(&project, true)), 0);
    let movie = root.join("master.mp4");
    let encode = Command::new(env!("CARGO_BIN_EXE_xrust3d"))
        .arg("--root")
        .arg(&root)
        .args(["edit", "render"])
        .arg(root.join("edit.json"))
        .args(["--limpio", "--encoder", "lossless", "--out"])
        .arg(&movie)
        .output()
        .unwrap();
    assert!(encode.status.success(), "{encode:?}");
    verify_color(&movie, true);
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&movie)
        .args(["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert!(decode.status.success());
    assert_eq!(decode.stdout.len(), chart.as_raw().len() * 30);
    assert!(decode
        .stdout
        .chunks_exact(chart.as_raw().len())
        .all(|pixels| pixels == chart.as_raw()));
    std::fs::remove_dir_all(&root).unwrap();
}

fn verify_color(file: &Path, rgb: bool) {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(file)
        .output()
        .unwrap();
    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let stream = &report["streams"][0];
    assert_eq!(stream["color_primaries"], "bt709");
    assert_eq!(
        stream["color_transfer"],
        if rgb { "iec61966-2-1" } else { "bt709" }
    );
    assert_eq!(stream["color_space"], if rgb { "gbr" } else { "bt709" });
    assert_eq!(stream["color_range"], if rgb { "pc" } else { "tv" });
}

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
    verify_color(&file, false);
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

#[test]
#[ignore = "requires a GPU"]
fn speech_changes_the_face_and_optional_color_can_be_bypassed() {
    let root = std::env::temp_dir().join(format!("xr-voice-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    // Two channels of opposite polarity check that the energy measurement never phase-cancels.
    let mut wav = hound::WavWriter::create(
        root.join("voice.wav"),
        hound::WavSpec {
            channels: 2,
            sample_rate: 22050,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for i in 0..22050 {
        let v = if (5000..16000).contains(&i) {
            8000i16
        } else {
            0
        };
        wav.write_sample(v).unwrap();
        wav.write_sample(-v).unwrap();
    }
    wav.finalize().unwrap();
    let mut plan = serde_json::json!({
        // Isolate the decal. With GI the changing mouth also reflects light onto the skin.
        "source":"talk","end":30,"sets":{"F":["studio"]},"gi":false,
        "actors":[{"name":"Speaker","kind":"acad_mc","set":"F",
            "faces":[[0,"acad_face:girl_cheerful"]],
            "speech":{"wav":"voice.wav","mouth":[0.50,0.72,0.17]}}],
        "shots":[{"name":"Fixed","set":"F","camera":[
            [0,[0,-3,2],[0,0,1.92],40,0],[29,[0,-3,2],[0,0,1.92],40,0]]}]
    });
    let render = |plan: &serde_json::Value, clean: bool| {
        let file = root.join("plan.json");
        std::fs::write(&file, plan.to_string()).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_xrust3d"));
        cmd.env_remove("XRUST3D_CLEAN")
            .arg("--root")
            .arg(&root)
            .args(["render3d", "talk", "--plan"])
            .arg(file)
            .args(["--frames", "15", "--width", "640"]);
        if clean {
            cmd.arg("--limpio");
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        image::open(root.join("episodes/_cine36/talk/full_640/f0015_rust.png"))
            .unwrap()
            .to_rgb8()
    };
    let speaking = render(&plan, false);
    plan["actors"][0]["speech"]["start"] = serde_json::json!(14);
    let resting = render(&plan, false);
    let mut changed = 0;
    for (x, y, p) in speaking.enumerate_pixels() {
        if p != resting.get_pixel(x, y) {
            assert!(
                (250..390).contains(&x) && (165..255).contains(&y),
                "unexpected change at {x},{y}"
            );
            changed += 1;
        }
    }
    assert!(changed > 40, "no visible jaw movement");
    plan["shots"][0]["style"] = serde_json::json!({"kind":"plata"});
    let silver = render(&plan, false);
    assert!(silver
        .pixels()
        .all(|p| p[0].abs_diff(p[1]) <= 1 && p[1].abs_diff(p[2]) <= 1));
    assert_ne!(silver, resting);
    assert_eq!(render(&plan, true), resting);
    // The ISCO profile keeps the authored mouth, even with a voice reference.
    plan["finish"] = serde_json::json!("isco");
    plan["actors"][0]["kind"] = serde_json::json!("isco_v4");
    let still = render(&plan, false);
    plan["actors"][0]["speech"]["start"] = serde_json::json!(0);
    assert_eq!(still, render(&plan, false));
    std::fs::remove_dir_all(&root).unwrap();
}
