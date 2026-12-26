use crate::audio_mix::render_edit_audio;
use crate::decode::{watched_files, FrameProvider};
use crate::gpu::{GpuCompositor, LayerDrawParams};
use crate::graphics::GraphicsEngine;
use crate::schema::FitMode;
use crate::timeline::{compile_edit, eval_clip_transform, eval_easing, load_edit_project, CompiledEdit};
use anyhow::Result;
use std::path::{Path, PathBuf};

/// Interactive GPU editing session powering `xrust3d vivo --edit <edit.json>` (hot-reload + live scrubbing!).
pub struct EditLiveSession {
    pub edit: CompiledEdit,
    pub gpu: GpuCompositor,
    pub provider: FrameProvider,
    pub gfx: GraphicsEngine,
    pub preview_audio_wav: Option<PathBuf>,
    pub watched: Vec<PathBuf>,
}

impl EditLiveSession {
    pub fn open(
        edit_json: &Path,
        preview_width: Option<u32>,
        studio_root: Option<&Path>,
        work_dir: &Path,
    ) -> Result<Self> {
        let mut proj = load_edit_project(edit_json)?;
        let base_dir = edit_json.parent().unwrap_or(Path::new("."));

        // Scale down for snappy interactive preview in browser if requested
        if let Some(pw) = preview_width {
            let orig_w = proj.width.unwrap_or(if proj.portrait { 1080 } else { 1920 });
            let orig_h = proj.height.unwrap_or(if proj.portrait { 1920 } else { 1080 });
            let ph = ((orig_h as f64 * pw as f64 / orig_w.max(1) as f64).round() as u32 & !1).max(160);
            proj.width = Some((pw & !1).max(160));
            proj.height = Some(ph);
        }

        let edit = compile_edit(&proj, base_dir, studio_root, None)?;
        let gpu = GpuCompositor::new(edit.width, edit.height)?;
        let provider = FrameProvider::new(&edit, false)?;
        let gfx = GraphicsEngine::new(&edit, studio_root)?;

        std::fs::create_dir_all(work_dir)?;
        let audio_wav = work_dir.join("vivo_edit_mix.wav");
        let preview_audio_wav = match render_edit_audio(&edit, &audio_wav, studio_root) {
            Ok(_) => Some(audio_wav),
            Err(_) => None,
        };
        let watched = watched_files(&edit, edit_json);

        Ok(Self {
            edit,
            gpu,
            provider,
            gfx,
            preview_audio_wav,
            watched,
        })
    }

    /// Render a single interactive preview frame (RGB24) for `vivo`.
    pub fn render_frame(
        &mut self,
        frame_idx: u32,
        show_graphics: bool,
        out_rgb: &mut Vec<u8>,
    ) -> Result<()> {
        let f = frame_idx.min(self.edit.total_frames.saturating_sub(1));
        compose_edit_frame(
            &self.edit,
            f,
            &mut self.gpu,
            &mut self.provider,
            &self.gfx,
            false,
            show_graphics,
            show_graphics,
            out_rgb,
        )
    }

    /// Metadata payload matching `vivo.html` (`nombre`, `fps`, `fin`, `audio`, `planos`).
    pub fn vivo_info_json(&self) -> serde_json::Value {
        let mut segs: Vec<serde_json::Value> = self
            .edit
            .clips
            .iter()
            .filter(|c| c.track == 0)
            .map(|c| {
                serde_json::json!({
                    "nombre": c.id,
                    "inicio": c.start_frame,
                    "fin": c.end_frame
                })
            })
            .collect();
        if segs.is_empty() {
            segs.push(serde_json::json!({
                "nombre": self.edit.name,
                "inicio": 0,
                "fin": self.edit.total_frames
            }));
        }
        serde_json::json!({
            "nombre": format!("{} (edit)", self.edit.name),
            "fps": self.edit.fps,
            "fin": self.edit.total_frames,
            "audio": self.preview_audio_wav.is_some(),
            "planos": segs,
        })
    }
}

/// Core single-frame render function shared by streaming `render_edit`, `preview`, `--board`, and `vivo`!
#[allow(clippy::too_many_arguments)]
pub fn compose_edit_frame(
    edit: &CompiledEdit,
    frame_idx: u32,
    gpu: &mut GpuCompositor,
    provider: &mut FrameProvider,
    gfx: &GraphicsEngine,
    streaming: bool,
    show_graphics: bool,
    show_subs: bool,
    out_rgb: &mut Vec<u8>,
) -> Result<()> {
    gpu.begin_frame(edit.background_rgb);

    let active = edit.active_clips_at(frame_idx);
    for clip in active {
        if edit.sources[&clip.source_key].is_audio_only() {
            continue; // a voice-over is heard, not seen
        }
        let local_f = frame_idx.saturating_sub(clip.start_frame);
        let in_frame = if streaming {
            provider.get_streaming_frame(edit, clip, frame_idx)?
        } else {
            provider.get_random_access_frame(edit, clip, frame_idx)?
        };
        let in_xform = eval_clip_transform(clip, frame_idx, edit.fps);
        let in_params = LayerDrawParams {
            frame: &in_frame,
            rect: clip.layout_rect,
            crop: clip.crop,
            fit: clip.fit,
            blend: clip.blend,
            xform: in_xform,
            style: &clip.frame_style,
            color: clip.color.as_ref(),
        };

        // Check if this clip is currently inside a GPU transition from its previous clip on the same track!
        if let Some(tr) = &clip.transition_in {
            if local_f < tr.duration_frames {
                let raw_p = (local_f as f64 + 0.5) / tr.duration_frames.max(1) as f64;
                let eased_p = eval_easing(tr.ease, raw_p) as f32;
                let Some(from) = tr.from_clip else {
                    // Nothing right before it on this track: it enters over whatever lies below.
                    let mut below = in_xform;
                    below.opacity = 0.0;
                    let out_params = LayerDrawParams {
                        frame: &in_frame,
                        rect: clip.layout_rect,
                        crop: clip.crop,
                        fit: FitMode::Cover,
                        blend: clip.blend,
                        xform: below,
                        style: &clip.frame_style,
                        color: None,
                    };
                    gpu.draw_transition(&out_params, &in_params, &tr.kind, eased_p, &edit.base_dir)?;
                    continue;
                };
                let prev_clip = &edit.clips[from];
                let out_frame = if streaming {
                    provider.get_streaming_frame(edit, prev_clip, frame_idx)?
                } else {
                    provider.get_random_access_frame(edit, prev_clip, frame_idx)?
                };
                let out_xform = eval_clip_transform(prev_clip, frame_idx, edit.fps);
                let out_params = LayerDrawParams {
                    frame: &out_frame,
                    rect: prev_clip.layout_rect,
                    crop: prev_clip.crop,
                    fit: prev_clip.fit,
                    blend: prev_clip.blend,
                    xform: out_xform,
                    style: &prev_clip.frame_style,
                    color: prev_clip.color.as_ref(),
                };
                gpu.draw_transition(&out_params, &in_params, &tr.kind, eased_p, &edit.base_dir)?;
                continue;
            }
        }

        gpu.draw_layer(&in_params, &edit.base_dir)?;
    }

    gpu.finish_frame_rgb24(&edit.color, frame_idx, &edit.base_dir, out_rgb)?;
    let _ = gfx.render_onto_rgb24(edit, frame_idx, out_rgb, show_graphics, show_subs)?;
    Ok(())
}
