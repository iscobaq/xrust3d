//! Shared, side-effect-free plan preflight for the CLI and the MCP server.
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use xrust3d_core::{
    audit_overlay_face_clearance, audit_scene_coherence,
    ayudas::{compile_track_from_data, AyudasSpec},
    compile_project, load_words,
    paths::read_text_utf8_bom,
    prepare_words, CoherenceReport, SceneIr, StudioPaths,
};
use xrust3d_qa::{audit_audio_subtitle_sync, AudioSyncReport};

pub struct Audit {
    pub scene: SceneIr,
    pub source_dir: PathBuf,
    pub report: CoherenceReport,
    pub words: usize,
    pub graphics: Option<(usize, [u32; 2])>,
    pub sync: Option<AudioSyncReport>,
}

pub fn inspect(
    paths: &StudioPaths,
    plan: &Path,
    portrait: bool,
    frames: Option<&Path>,
) -> Result<Audit> {
    let (mut scene, source_dir) = compile_project(plan, &paths.episodes)?;
    scene.portrait |= portrait;
    let mut anchors = xrust3d_render3d::check_scene_with_anchors(&scene, paths)?;
    let mut report = audit_scene_coherence(&scene);
    let words = prepare_words(&load_words(&source_dir)?, scene.end, None)?;
    let overlay_path = source_dir.join("ayudas.json");
    let graphics = if overlay_path.is_file() {
        let spec: AyudasSpec = serde_json::from_str(&read_text_utf8_bom(&overlay_path)?)
            .with_context(|| format!("Ayudas inválidas en {}", overlay_path.display()))?;
        let canvas = if scene.portrait {
            [1080, 1920]
        } else {
            [1920, 1080]
        };
        let mut cuts = scene.cuts();
        // Explicit Blender/legacy metadata is allowed. Never silently pick up
        // old files from a previous render when validating a new plan.
        if let Some(dir) = frames {
            let a = dir.join("anclas.json");
            let c = dir.join("cuts.json");
            if a.is_file() {
                anchors = serde_json::from_str(&read_text_utf8_bom(&a)?)?;
            }
            if c.is_file() {
                cuts = serde_json::from_str(&read_text_utf8_bom(&c)?)?;
            }
        }
        let track =
            compile_track_from_data(&spec, &cuts, &anchors, scene.end, &words, Some(canvas))?;
        report
            .issues
            .extend(audit_overlay_face_clearance(&track, &anchors)?);
        Some((track.events.len(), track.canvas))
    } else {
        None
    };
    let audio_plan = source_dir.join("audio.json");
    if audio_plan.is_file() {
        let _: xrust3d_audio::AudioPlan =
            serde_json::from_str(&read_text_utf8_bom(&audio_plan)?)
                .with_context(|| format!("Audio inválido en {}", audio_plan.display()))?;
    }
    let wav = paths.mix_wav(&scene.source);
    let sync = if wav.is_file() && !words.is_empty() {
        Some(audit_audio_subtitle_sync(&wav, &words, scene.fps)?)
    } else {
        None
    };
    Ok(Audit {
        scene,
        source_dir,
        report,
        words: words.len(),
        graphics,
        sync,
    })
}
