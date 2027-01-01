pub mod audio_mix;
pub mod decode;
pub mod gpu;
pub mod graphics;
pub mod live;
pub mod lut;
pub mod media;
pub mod project;
pub mod scene_cache;
pub mod schema;
pub mod timeline;

use anyhow::Result;
use audio_mix::{render_edit_audio, EditAudioReport, BUILTIN_SFX};
use decode::FrameProvider;
use gpu::GpuCompositor;
use graphics::GraphicsEngine;
use live::compose_edit_frame;
use lut::BUILTIN_LUTS;
use serde::Serialize;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;
use timeline::{
    check_edit, compile_edit, load_edit_project, CompiledEdit, EditValidationReport, SceneRenderer,
    ENTER_ANIMATIONS, EXIT_ANIMATIONS, VALID_TRANSITIONS,
};
use xrust3d_render2d::grade::composite_premul_rgba_over_rgb24;
use xrust3d_render2d::{encode_video_frames_from_callback, OverlayRenderer, VideoEncoder};

pub use live::EditLiveSession;
pub use media::{
    detect_speech_segments, generate_auto_edit, inspect_path, load_words_or_srt,
    make_media_contact_sheet, probe_media, AutoEditOptions, InspectedAsset, MediaInfo,
    MediaInspectReport, SpeechAnalysis, TimeSpan,
};
pub use project::{keep_copy, merge, read_edit, save_edit, EDIT_SCHEMA};
pub use schema::EditProject;

#[derive(Debug, Clone, Serialize)]
pub struct EditRenderReport {
    pub output_mp4: String,
    pub gpu_adapter: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub frames_rendered: u32,
    pub duration_secs: f64,
    pub elapsed_secs: f64,
    pub effective_fps: f64,
    pub output_bytes: u64,
    pub master_lufs: f64,
    pub peak_db: f64,
    pub warnings: Vec<String>,
}

/// Complete JSON catalog of `xrust3d-edit` features for humans and AI MCP clients!
pub fn edit_catalog_json() -> serde_json::Value {
    let luts: Vec<_> = BUILTIN_LUTS
        .iter()
        .map(|(k, desc)| serde_json::json!({ "name": k, "description": desc }))
        .collect();
    let sfx: Vec<_> = BUILTIN_SFX
        .iter()
        .map(|(k, desc)| serde_json::json!({ "name": k, "description": desc }))
        .collect();
    serde_json::json!({
        "module": "xrust3d-edit",
        "description": "GPU-accelerated programmable NLE video editor built into xrust3d (zero Chromium, zero temp frames, direct NVENC/x264 MP4 output)",
        "project_file": "edit.json; every field with its default is in the JSON schema (resource xrust3d://docs/edit-schema). Misspelled fields are reported by validate_edit",
        "source_kinds": ["video (mp4/mov/mkv/webm + optional raw words.json/srt; a sound file works as a voice-over: heard, not seen)", "image (png/jpg)", "color (solid or vertical gradient)", "scene3d (xrust3d plan.json seamlessly embedded in timeline)"],
        "layout_presets": ["full", "pip_top_right", "pip_top_left", "pip_bottom_right", "pip_bottom_left", "split_left", "split_right", "split_top", "split_bottom", "center_card", "or custom {x, y, w, h}"],
        "fit_modes": ["cover", "contain", "stretch", "blur_fill (blurred darkened backdrop + crisp foreground for 16:9 <-> 9:16)"],
        "blend_modes": ["normal", "add", "multiply", "screen", "overlay"],
        "easing_curves": ["linear", "ease_in", "ease_out", "ease_in_out", "cubic_out", "expo_out", "smoothstep", "spring"],
        "enter_animations": ENTER_ANIMATIONS,
        "exit_animations": EXIT_ANIMATIONS,
        "gpu_transitions": VALID_TRANSITIONS,
        "transition_rule": "leaves from the clip that ends where this one starts on the same track; with nothing there it enters over whatever lies below",
        "builtin_luts": luts,
        "custom_lut": "Any Adobe .cube 3D LUT file path",
        "color_controls": ["exposure", "contrast", "saturation", "vibrance", "temperature", "tint", "lift [r,g,b]", "gamma [r,g,b]", "gain [r,g,b]", "lut", "lut_intensity", "vignette", "grain"],
        "frame_card_style": ["radius (rounded corners px)", "border_width", "border_color", "shadow_blur", "shadow_opacity", "shadow_offset", "feather"],
        "graphic_kinds": ["title", "lower_third", "callout", "chapter", "badge", "progress_bar", "svg (inline SVG or external .svg file)"],
        "subtitle_styles": ["karaoke (phrase with live highlighted word)", "pop (punchy viral word)", "cinema (clean outlined)", "box (modern dark rounded pill)"],
        "subtitle_inputs": ["native words.json", "Whisper verbose JSON", ".srt", ".vtt", "automatic source-to-timeline remapping across jump cuts & speed changes"],
        "audio_features": ["clip audio extraction", "J-cuts & L-cuts", "20ms cosine click-free crossfades", "pitch-preserving speed (atempo)", "broadcast voice chain (highpass + warmth/presence EQ + compressor)", "sidechain music ducking", "auto_transition_sfx", "EBU R128 -14.5 LUFS + -1.0 dBTP limiter"],
        "builtin_sfx": sfx
    })
}

/// Validate an `edit.json` project without spinning up the GPU.
pub fn validate_edit_file(
    edit_json: &Path,
    studio_root: Option<&Path>,
) -> Result<(CompiledEdit, EditValidationReport)> {
    let proj = load_edit_project(edit_json)?;
    let base_dir = edit_json.parent().unwrap_or(Path::new("."));
    let compiled = check_edit(&proj, base_dir, studio_root)?;
    let report = compiled.validation_report();
    Ok((compiled, report))
}

/// Render a single frame of `edit.json` directly to PNG for instant visual QA.
pub fn render_edit_preview_png(
    edit_json: &Path,
    frame_idx: u32,
    out_png: &Path,
    width_override: Option<u32>,
    show_graphics: bool,
    show_subs: bool,
    studio_root: Option<&Path>,
) -> Result<PathBuf> {
    let mut proj = load_edit_project(edit_json)?;
    let base_dir = edit_json.parent().unwrap_or(Path::new("."));
    if let Some(w) = width_override {
        let orig_w = proj.width.unwrap_or(if proj.portrait { 1080 } else { 1920 });
        let orig_h = proj.height.unwrap_or(if proj.portrait { 1920 } else { 1080 });
        let h = ((orig_h as f64 * w as f64 / orig_w.max(1) as f64).round() as u32 & !1).max(160);
        proj.width = Some((w & !1).max(160));
        proj.height = Some(h);
    }
    let edit = compile_edit(&proj, base_dir, studio_root, None)?;
    let mut gpu = GpuCompositor::new(edit.width, edit.height)?;
    let mut provider = FrameProvider::new(&edit, false)?;
    let gfx = GraphicsEngine::new(&edit, studio_root)?;

    let f = frame_idx.min(edit.total_frames.saturating_sub(1));
    let mut rgb = Vec::new();
    compose_edit_frame(
        &edit,
        f,
        &mut gpu,
        &mut provider,
        &gfx,
        false,
        show_graphics,
        show_subs,
        &mut rgb,
    )?;

    if let Some(parent) = out_png.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(out_png)?;
    let w = BufWriter::new(file);
    let mut enc = png::Encoder::new(w, edit.width, edit.height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(&rgb)?;
    Ok(out_png.to_path_buf())
}

/// Render a fast storyboard contact sheet (`cols × rows`) of the compiled edit for human & AI QA!
pub fn render_edit_board(
    edit_json: &Path,
    out_jpg: &Path,
    cols: u32,
    rows: u32,
    show_graphics: bool,
    show_subs: bool,
    studio_root: Option<&Path>,
) -> Result<PathBuf> {
    let mut proj = load_edit_project(edit_json)?;
    let base_dir = edit_json.parent().unwrap_or(Path::new("."));
    let orig_w = proj.width.unwrap_or(if proj.portrait { 1080 } else { 1920 });
    let orig_h = proj.height.unwrap_or(if proj.portrait { 1920 } else { 1080 });
    let portrait = orig_h > orig_w;
    let tile_w: u32 = if portrait { 270 } else { 400 };
    let tile_h: u32 = ((orig_h as f64 * tile_w as f64 / orig_w.max(1) as f64).round() as u32 & !1).max(160);
    proj.width = Some(tile_w);
    proj.height = Some(tile_h);

    let edit = compile_edit(&proj, base_dir, studio_root, None)?;
    let mut gpu = GpuCompositor::new(tile_w, tile_h)?;
    let mut provider = FrameProvider::new(&edit, false)?;
    let gfx = GraphicsEngine::new(&edit, studio_root)?;

    let count = (cols * rows).max(1);
    let sheet_w = tile_w * cols;
    let sheet_h = tile_h * rows;
    let mut canvas = vec![12u8; (sheet_w * sheet_h * 3) as usize];
    let mut rgb = Vec::new();
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w}" height="{sheet_h}" viewBox="0 0 {sheet_w} {sheet_h}">"##
    );

    for idx in 0..count {
        let frac = (idx as f64 + 0.5) / count as f64;
        let f = ((frac * edit.total_frames as f64).floor() as u32)
            .min(edit.total_frames.saturating_sub(1));
        compose_edit_frame(
            &edit,
            f,
            &mut gpu,
            &mut provider,
            &gfx,
            false,
            show_graphics,
            show_subs,
            &mut rgb,
        )?;
        let col = idx % cols;
        let row = idx / cols;
        let ox = (col * tile_w) as usize;
        let oy = (row * tile_h) as usize;
        for y in 0..tile_h as usize {
            let src_row = &rgb[y * tile_w as usize * 3..(y + 1) * tile_w as usize * 3];
            let dst_off = ((oy + y) * sheet_w as usize + ox) * 3;
            canvas[dst_off..dst_off + tile_w as usize * 3].copy_from_slice(src_row);
        }

        let sec = f as f64 / edit.fps as f64;
        let label = format!("f{f} · {sec:.1}s");
        let bx = ox + 6;
        let by = oy + tile_h as usize - 28;
        svg.push_str(&format!(
            r##"<rect x="{bx}" y="{by}" width="98" height="22" rx="4" fill="#000000" fill-opacity="0.76"/>
<text x="{tx}" y="{ty}" font-family="Segoe UI Black, Arial, sans-serif" font-size="12" font-weight="700" fill="#59ffc6">{label}</text>
<rect x="{ox}" y="{oy}" width="{tile_w}" height="{tile_h}" fill="none" stroke="#222630" stroke-width="2"/>"##,
            tx = bx + 7,
            ty = by + 15,
        ));
    }
    svg.push_str("</svg>");

    if let Ok(ov) = OverlayRenderer::new() {
        if let Ok(mut rgba) = ov.render_svg_to_rgba(&svg, sheet_w, sheet_h) {
            for px in rgba.chunks_exact_mut(4) {
                let a = px[3] as u32;
                px[0] = ((px[0] as u32 * a + 127) / 255) as u8;
                px[1] = ((px[1] as u32 * a + 127) / 255) as u8;
                px[2] = ((px[2] as u32 * a + 127) / 255) as u8;
            }
            composite_premul_rgba_over_rgb24(&mut canvas, &rgba);
        }
    }

    if let Some(parent) = out_jpg.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = File::create(out_jpg)?;
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 88).encode(
        &canvas,
        sheet_w,
        sheet_h,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(out_jpg.to_path_buf())
}

/// Full end-to-end streaming GPU NLE render:
/// Decodes video clips via FFmpeg pipes -> composites layers, LUTs, color & transitions on GPU (`wgpu`)
/// -> renders vector motion graphics & dynamic subtitles (`resvg`) -> mixes broadcast audio (-14.5 LUFS)
/// -> encodes directly to H.264 NVENC/x264 MP4 with ZERO intermediate frame files on disk!
#[allow(clippy::too_many_arguments)]
pub fn render_edit_to_mp4(
    edit_json: &Path,
    out_mp4: &Path,
    width_override: Option<u32>,
    encoder: VideoEncoder,
    show_graphics: bool,
    show_subs: bool,
    studio_root: Option<&Path>,
    scene3d_renderer: Option<&mut SceneRenderer<'_>>,
) -> Result<EditRenderReport> {
    let t0 = Instant::now();
    let mut proj = load_edit_project(edit_json)?;
    let base_dir = edit_json.parent().unwrap_or(Path::new("."));
    if let Some(w) = width_override {
        let orig_w = proj.width.unwrap_or(if proj.portrait { 1080 } else { 1920 });
        let orig_h = proj.height.unwrap_or(if proj.portrait { 1920 } else { 1080 });
        let h = ((orig_h as f64 * w as f64 / orig_w.max(1) as f64).round() as u32 & !1).max(160);
        proj.width = Some((w & !1).max(160));
        proj.height = Some(h);
    }

    let edit = timeline::compile_output(&proj, base_dir, studio_root, scene3d_renderer, encoder == VideoEncoder::Lossless)?;

    // 1) Mix broadcast audio track first (48 kHz 24-bit WAV with J/L-cuts, vocal chain, ducking, SFX, -14.5 LUFS)
    let tmp_wav = out_mp4.with_extension("edit_mix.tmp.wav");
    let audio_rep: EditAudioReport = render_edit_audio(&edit, &tmp_wav, studio_root)?;

    // 2) Initialize GPU compositor, streaming decoders, and vector graphics engine
    let mut gpu = GpuCompositor::new(edit.width, edit.height)?;
    let adapter_name = gpu.adapter_name.clone();
    let mut provider = FrameProvider::new(&edit, true)?;
    let gfx = GraphicsEngine::new(&edit, studio_root)?;

    // Preload all referenced LUTs once before streaming frames
    if let Some(l) = &edit.color.lut {
        gpu.ensure_lut(l, &edit.base_dir)?;
    }
    for c in &edit.clips {
        if let Some(col) = &c.color {
            if let Some(l) = &col.lut {
                gpu.ensure_lut(l, &edit.base_dir)?;
            }
        }
    }

    // 3) Stream frames straight from GPU -> resvg -> FFmpeg NVENC/x264 MP4!
    let stats = encode_video_frames_from_callback(
        edit.width,
        edit.height,
        edit.fps,
        edit.total_frames,
        Some(tmp_wav.as_path()),
        out_mp4,
        encoder,
        |frame_idx, rgb_buf| {
            provider.retire_finished(frame_idx);
            compose_edit_frame(
                &edit,
                frame_idx,
                &mut gpu,
                &mut provider,
                &gfx,
                true,
                show_graphics,
                show_subs,
                rgb_buf,
            )
        },
    );

    let _ = std::fs::remove_file(&tmp_wav);
    let stats = stats?;
    let elapsed = t0.elapsed().as_secs_f64();

    Ok(EditRenderReport {
        output_mp4: out_mp4.display().to_string(),
        gpu_adapter: adapter_name,
        width: edit.width,
        height: edit.height,
        fps: edit.fps,
        frames_rendered: edit.total_frames,
        duration_secs: (edit.duration_secs * 1000.0).round() / 1000.0,
        elapsed_secs: (elapsed * 100.0).round() / 100.0,
        effective_fps: ((edit.total_frames as f64 / elapsed.max(1e-6)) * 10.0).round() / 10.0,
        output_bytes: stats.bytes_written,
        master_lufs: audio_rep.master_lufs,
        peak_db: audio_rep.peak_db,
        warnings: edit.warnings,
    })
}
