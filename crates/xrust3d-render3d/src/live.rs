//! One loaded episode, any frame on demand: what the live view shows.

use crate::anim::eval_camera;
use crate::{GpuScene, Render3dEngine};
use anyhow::Result;
use glam::Vec3;
use std::path::Path;
use xrust3d_core::plan::ResolvedCameraKey;
use xrust3d_core::{AnchorTrackFile, CompiledTrack, SceneIr, ShotCut, WordTiming};
use xrust3d_render2d::{overlay_rgb_frame_in_place, GradeParams, OverlayRenderer};

/// Camera of the plan format, relative to the centre of the set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub lens: f32,
}

pub struct LiveScene {
    ir: SceneIr,
    scene: GpuScene,
    track: Option<CompiledTrack>,
    words: Vec<WordTiming>,
    grade: GradeParams,
    overlay: OverlayRenderer,
}

impl LiveScene {
    pub fn ir(&self) -> &SceneIr {
        &self.ir
    }

    /// Camera of the plan at `frame`.
    pub fn view(&self, frame: u32) -> View {
        let shot = self.ir.shots.iter().find(|s| frame >= s.start && frame < s.end).unwrap_or(&self.ir.shots[0]);
        let c = eval_camera(shot, Vec3::ZERO, frame as f32, 1080, 1080);
        View { eye: c.eye.to_array(), target: c.target.to_array(), lens: c.lens_mm }
    }
}

impl Render3dEngine {
    /// Load an episode. `work_dir` receives the anchors that the 2D graphics need.
    pub fn open_live(&mut self, mut ir: SceneIr, source_dir: &Path, work_dir: &Path) -> Result<LiveScene> {
        // One sample per picture: sharper to look at and several times faster.
        ir.motion_blur = false;
        let scene = self.build_gpu_scene(&ir)?;
        std::fs::create_dir_all(work_dir)?;
        let anchors: AnchorTrackFile = crate::project_anchors(&ir, &scene.motion);
        std::fs::write(work_dir.join("anclas.json"), serde_json::to_string(&anchors)?)?;
        let cuts: Vec<ShotCut> = ir.shots.iter().map(|s| ShotCut { name: s.name.clone(), start: s.start, end: s.end }).collect();
        std::fs::write(work_dir.join("cuts.json"), serde_json::to_string(&cuts)?)?;
        let raw = xrust3d_core::load_words(source_dir)?;
        let plain = xrust3d_core::prepare_words(&raw, ir.end, None)?;
        let canvas = if ir.portrait { [1080, 1920] } else { [1920, 1080] };
        let track = xrust3d_core::compile_track(source_dir, work_dir, ir.end, &plain, Some(canvas))?;
        let words = match &track {
            Some(t) => xrust3d_core::prepare_words(&raw, ir.end, Some(&t.colors))?,
            None => plain,
        };
        let grade = track.as_ref().map(|t| GradeParams::from_spec(&t.grade)).unwrap_or_default();
        Ok(LiveScene { ir, scene, track, words, grade, overlay: OverlayRenderer::new()? })
    }

    /// Picture of `frame` as RGB, through the plan's camera or a free one.
    pub fn live_frame(&self, live: &LiveScene, frame: u32, free: Option<View>, graphics: bool, rgb: &mut Vec<u8>) -> Result<()> {
        let frame = frame.min(live.ir.end.saturating_sub(1));
        // A picture on its own: nothing blends with the one asked for before.
        self.taa_initialized.set(false);
        let moved;
        let ir = match free {
            None => &live.ir,
            Some(v) => {
                let mut ir = live.ir.clone();
                if let Some(s) = ir.shots.iter_mut().find(|s| frame >= s.start && frame < s.end) {
                    s.shake.clear();
                    s.camera = vec![ResolvedCameraKey {
                        frame: s.start,
                        eye: v.eye.map(f64::from),
                        target: v.target.map(f64::from),
                        lens_mm: f64::from(v.lens),
                        roll_deg: 0.0,
                    }];
                }
                moved = ir;
                &moved
            }
        };
        self.render_frame_rgb(ir, &live.scene, frame, frame as f32, 1.0, rgb)?;
        // Graphics are pinned to the plan's camera: with a free one they would float.
        if graphics && free.is_none() {
            overlay_rgb_frame_in_place(&live.overlay, rgb, self.width, self.height, frame, live.track.as_ref(), &live.words, true, &live.grade)?;
        }
        Ok(())
    }
}
