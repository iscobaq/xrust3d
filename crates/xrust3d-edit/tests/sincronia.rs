//! Picture and sound of an edit must be the moment of the source that the project asks for.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use xrust3d_edit::audio_mix::render_edit_audio;
use xrust3d_edit::decode::PipeVideoDecoder;
use xrust3d_edit::timeline::{check_edit, parse_edit_project, CompiledEdit};

/// Folder with a 12 s video whose brightness tells the second, with a tone all along.
fn studio(name: &str) -> Option<PathBuf> {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("ffmpeg no está instalado: prueba omitida");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("xr-sync-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ok = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
        .arg("color=black:s=64x36:r=30:d=12,format=gray,geq=lum='20*T'")
        .args(["-f", "lavfi", "-i", "sine=f=440:d=12"])
        .args(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "4", "-c:a", "aac"])
        .arg(dir.join("reloj.mp4"))
        .status()
        .unwrap();
    assert!(ok.success());
    Some(dir)
}

fn compile(dir: &Path, project: Value) -> CompiledEdit {
    check_edit(&parse_edit_project(project).unwrap(), dir, None).unwrap()
}

/// Loudest sample of each second of the mix.
fn loudness_by_second(edit: &CompiledEdit, dir: &Path) -> Vec<f32> {
    let wav = dir.join("mezcla.wav");
    render_edit_audio(edit, &wav, None).unwrap();
    let mut reader = hound::WavReader::open(&wav).unwrap();
    let per_second = reader.spec().sample_rate as usize * 2;
    let samples: Vec<f32> = reader.samples::<i32>().map(|s| s.unwrap() as f32 / 8_388_608.0).collect();
    samples.chunks(per_second).map(|c| c.iter().fold(0.0, |m: f32, x| m.max(x.abs()))).collect()
}

#[test]
fn a_sped_up_clip_starts_where_it_is_trimmed() {
    let Some(dir) = studio("velocidad") else { return };
    let video = dir.join("reloj.mp4");
    let light = |start: f64, speed: f64, frame: u32| {
        let mut d = PipeVideoDecoder::open(&video, start, speed, 30, 64, 36).unwrap();
        d.frame_at(frame).unwrap().rgba[64 * 18 * 4] as f64
    };
    for (start, speed) in [(6.0, 2.0), (6.0, 0.5), (1.0, 4.0), (0.0, 2.0)] {
        for frame in [0, 30] {
            let source_second = start + frame as f64 / 30.0 * speed;
            let expected = light(source_second, 1.0, 0);
            let got = light(start, speed, frame);
            assert!((got - expected).abs() <= 4.0, "{start}s x{speed}, cuadro {frame}: {got} y debía ser {expected}");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn music_that_starts_late_still_reaches_the_end() {
    let Some(dir) = studio("musica") else { return };
    let edit = compile(&dir, json!({
        "sources": {"c": {"kind": "color", "color": "#223344"}},
        "clips": [{"source": "c", "duration": 9}],
        "audio": {"music": [{"path": "reloj.mp4", "trim_start": 7, "fade_in": 0, "fade_out": 0}]}
    }));
    let loud = loudness_by_second(&edit, &dir);
    assert_eq!(loud.len(), 9);
    assert!(loud.iter().all(|&l| l > 0.05), "{loud:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_sound_of_a_clip_ends_with_its_picture() {
    let Some(dir) = studio("duracion") else { return };
    let edit = compile(&dir, json!({
        "sources": {"v": {"kind": "video", "path": "reloj.mp4"}, "c": {"kind": "color", "color": "#223344"}},
        "clips": [{"source": "v", "trim_start": 1, "trim_end": 9, "duration": 2}, {"source": "c", "duration": 4}]
    }));
    let loud = loudness_by_second(&edit, &dir);
    assert!(loud[0] > 0.05 && loud[1] > 0.05, "{loud:?}");
    assert!(loud[3..].iter().all(|&l| l < 0.001), "{loud:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_transition_only_leaves_from_the_clip_that_touches_it() {
    let edit = compile(Path::new("."), json!({
        "sources": {"c": {"kind": "color", "color": "#223344"}},
        "clips": [
            {"source": "c", "duration": 9, "transition_in": {"kind": "crossfade"}},
            {"source": "c", "track": 1, "at": 6, "duration": 1, "transition_in": {"kind": "flash"}},
            {"source": "c", "track": 1, "at": 1, "duration": 1},
            {"source": "c", "track": 1, "at": 2, "duration": 1, "transition_in": {"kind": "whip_left"}}
        ]
    }));
    let from: Vec<_> = edit.clips.iter().map(|c| c.transition_in.as_ref().map(|t| t.from_clip)).collect();
    assert_eq!(from, [Some(None), Some(None), None, Some(Some(2))]);
}

#[test]
fn unknown_names_are_reported_with_the_closest_one() {
    let edit = compile(Path::new("."), json!({
        "$schema": "x",
        "sources": {"c": {"kind": "color", "color": "#223344", "colour_bottom": "#000000"}},
        "clips": [{"source": "c", "duration": 2, "layout": {"x": 0, "y": 0, "w": 1, "h": 1}, "transform": {"enter": "slideup"}}],
        "graphics": [{"kind": "lowerthird"}, {"kind": "svg", "svg": "no_existe.svg"}]
    }));
    for part in ["sources.c.colour_bottom", "'color_bottom'", "'slide_up'", "'lower_third'", "no_existe.svg"] {
        assert!(edit.warnings.iter().any(|w| w.contains(part)), "{part}: {:?}", edit.warnings);
    }
    assert!(!edit.warnings.iter().any(|w| w.contains("$schema")));
}
