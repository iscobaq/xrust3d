pub mod grade;
pub mod svg_scene;

use anyhow::{bail, Context, Result};
use grade::{composite_premul_rgba_over_rgb24, resize_rgb24, ColorGrade};
use xrust3d_core::{CompiledTrack, WordTiming};
use rayon::prelude::*;
use resvg::{tiny_skia, usvg};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoder {
    /// NVIDIA NVENC hardware encoder (fastest on RTX 4060)
    Nvenc,
    /// Software x264 (archival reference quality, CRF 14)
    X264,
}

#[derive(Debug, Clone)]
pub struct ComposeConfig {
    pub frames_dir: PathBuf,
    pub audio_wav: PathBuf,
    pub output_mp4: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub length: u32,
    pub show_subs: bool,
    pub encoder: VideoEncoder,
    pub batch_size: usize,
}

#[derive(Debug, Clone)]
pub struct ComposeReport {
    pub frames_rendered: u32,
    pub overlay_frames: u32,
    pub elapsed_secs: f64,
    pub effective_fps: f64,
    pub output_bytes: u64,
}

/// Custom font resolver that delegates font selection to `FontdbResolver`,
/// while preventing Latin `Segoe UI Black` spans from falling back to `Segoe UI Emoji`
/// (which also contains thin Latin glyphs). Emojis are wrapped in explicit `<tspan>`s.
struct StudioFontResolver {
    inner: usvg::FontdbResolver,
}

impl usvg::FontResolver for StudioFontResolver {
    fn select_font(&self, font: &usvg::Font) -> Option<usvg::FontKey> {
        self.inner.select_font(font)
    }

    fn select_fallback(
        &self,
        c: char,
        font: &usvg::Font,
        used: &[usvg::FontKey],
    ) -> Option<usvg::FontKey> {
        let cp = c as u32;
        if matches!(cp, 0x2600..=0x27BF | 0xFE0E..=0xFE0F | 0x1F000..=0x1FAFF) {
            return None;
        }
        self.inner.select_fallback(c, font, used)
    }

    fn load(&self, key: usvg::FontKey) -> Option<usvg::FontData> {
        self.inner.load(key)
    }
}

/// Reusable high-speed native Rust 2D compositor (zero Chromium, zero temp JPEGs).
pub struct Compositor {
    font_resolver: StudioFontResolver,
}

impl Compositor {
    pub fn new() -> Self {
        let inner = usvg::FontdbResolver::new(|| {
            let mut db = usvg::fontdb::Database::new();
            // Load studio fonts directly for instant startup (~4ms vs scanning all OS fonts)
            let candidates = [
                r"C:\Windows\Fonts\seguibl.ttf",
                r"C:\Windows\Fonts\seguibli.ttf",
                r"C:\Windows\Fonts\ariblk.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\seguiemj.ttf",
                r"C:\Windows\Fonts\seguisym.ttf",
            ];
            let mut loaded = 0usize;
            for path in candidates {
                if Path::new(path).is_file() && db.load_font_file(path).is_ok() {
                    loaded += 1;
                }
            }
            if loaded == 0 {
                db.load_system_fonts();
            }
            let first_family = db
                .faces()
                .next()
                .and_then(|f| f.families.first())
                .map(|(name, _)| name.clone())
                .unwrap_or_else(|| "Segoe UI".to_string());
            db.set_sans_serif_family(first_family);
            db
        });
        Self {
            font_resolver: StudioFontResolver { inner },
        }
    }

    /// Decode a JPEG frame with SIMD `zune-jpeg`, resize if needed, apply fused color grade,
    /// and composite the vector SVG overlays + subtitles in memory.
    pub fn render_frame_rgb24(
        &self,
        frame_idx: u32,
        frame_path: &Path,
        width: u32,
        height: u32,
        canvas: [u32; 2],
        grade: &ColorGrade,
        track: Option<&CompiledTrack>,
        word: Option<&WordTiming>,
        show_subs: bool,
    ) -> Result<(Vec<u8>, bool)> {
        let bytes = std::fs::read(frame_path)
            .with_context(|| format!("No se pudo leer cuadro {}", frame_path.display()))?;
        if bytes.len() < 4 || &bytes[bytes.len() - 2..] != b"\xff\xd9" {
            bail!("JPEG incompleto o corrupto: {}", frame_path.display());
        }

        let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(&bytes), opts);
        let mut rgb = decoder
            .decode()
            .with_context(|| format!("Error decodificando JPEG {}", frame_path.display()))?;
        let info = decoder
            .info()
            .ok_or_else(|| anyhow::anyhow!("Sin cabecera JPEG en {}", frame_path.display()))?;
        if info.width as u32 != width || info.height as u32 != height {
            rgb = resize_rgb24(
                &rgb,
                info.width as usize,
                info.height as usize,
                width as usize,
                height as usize,
            );
        }

        grade.apply_rgb24(&mut rgb);

        let svg_opt = svg_scene::build_frame_svg(frame_idx, canvas, track, word, show_subs);
        let had_overlay = svg_opt.is_some();
        if let Some(svg_str) = svg_opt {
            let usvg_opts = usvg::Options {
                font_family: "Segoe UI Black".to_string(),
                ..usvg::Options::default()
            };
            let resolvers = usvg::Resolvers {
                font: &self.font_resolver,
                ..usvg::Resolvers::default()
            };
            let tree = usvg::Tree::from_str(&svg_str, &usvg_opts, &resolvers)
                .with_context(|| format!("Error parseando SVG en cuadro {frame_idx}"))?;

            let mut pixmap = tiny_skia::Pixmap::new(width, height)
                .ok_or_else(|| anyhow::anyhow!("Resolución inválida {width}x{height}"))?;
            let sx = width as f32 / canvas[0] as f32;
            let sy = height as f32 / canvas[1] as f32;
            let transform = tiny_skia::Transform::from_scale(sx, sy);
            resvg::render(&tree, transform, &mut pixmap.as_mut());

            composite_premul_rgba_over_rgb24(&mut rgb, pixmap.data());
        }

        Ok((rgb, had_overlay))
    }

    /// Render a single frame directly to PNG for instant visual QA (<50ms).
    pub fn render_single_frame_png(
        &self,
        frame_idx: u32,
        frames_dir: &Path,
        out_png: &Path,
        width: u32,
        height: u32,
        track: Option<&CompiledTrack>,
        words: &[WordTiming],
        show_subs: bool,
    ) -> Result<()> {
        let canvas = track
            .map(|t| t.canvas)
            .unwrap_or_else(|| if height > width { [1080, 1920] } else { [1920, 1080] });
        let grade = ColorGrade::from_spec(track.map(|t| &t.grade));
        let word = find_word(words, frame_idx);
        let frame_path = frames_dir.join(format!("f{frame_idx:04}.jpg"));
        let (rgb, _) = self.render_frame_rgb24(
            frame_idx,
            &frame_path,
            width,
            height,
            canvas,
            &grade,
            track,
            word,
            show_subs,
        )?;
        if let Some(parent) = out_png.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(out_png)?;
        let w = BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&rgb)?;
        Ok(())
    }

    /// Parallel-render all frames in bounded RAM batches and pipe raw RGB24 straight to FFmpeg
    /// with audio muxing in a single zero-temp-file pass, then validate via `ffprobe`.
    pub fn compose_to_mp4(
        &self,
        cfg: &ComposeConfig,
        track: Option<&CompiledTrack>,
        words: &[WordTiming],
    ) -> Result<ComposeReport> {
        if !cfg.audio_wav.is_file() {
            bail!("Falta archivo de audio: {}", cfg.audio_wav.display());
        }
        if let Some(parent) = cfg.output_mp4.parent() {
            std::fs::create_dir_all(parent)?;
        }

        // Fast parallel JPEG integrity pre-check across all frames
        (0..cfg.length).into_par_iter().try_for_each(|i| -> Result<()> {
            let p = cfg.frames_dir.join(format!("f{i:04}.jpg"));
            let mut f = File::open(&p)
                .with_context(|| format!("Falta fotograma {}", p.display()))?;
            use std::io::{Read, Seek, SeekFrom};
            f.seek(SeekFrom::End(-2))?;
            let mut tail = [0u8; 2];
            f.read_exact(&mut tail)?;
            if tail != [0xff, 0xd9] {
                bail!("JPEG incompleto (sin EOI FFD9): {}", p.display());
            }
            Ok(())
        })?;

        let canvas = track.map(|t| t.canvas).unwrap_or_else(|| {
            if cfg.height > cfg.width {
                [1080, 1920]
            } else {
                [1920, 1080]
            }
        });
        let grade = ColorGrade::from_spec(track.map(|t| &t.grade));

        let draft = cfg.output_mp4.with_extension("partial.mp4");
        let dur_sec = cfg.length as f64 / cfg.fps as f64;
        let fade_start = (dur_sec - 0.07).max(0.0);

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", cfg.width, cfg.height),
            "-framerate",
            &cfg.fps.to_string(),
            "-i",
            "pipe:0",
            "-i",
        ])
        .arg(&cfg.audio_wav)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            &format!("{dur_sec:.6}"),
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
        ]);

        match cfg.encoder {
            VideoEncoder::Nvenc => {
                cmd.args([
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-cq",
                    "16",
                    "-b:v",
                    "0",
                    "-profile:v",
                    "high",
                ]);
            }
            VideoEncoder::X264 => {
                cmd.args(["-c:v", "libx264", "-preset", "fast", "-crf", "14"]);
            }
        }

        cmd.args([
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-af",
            &format!("atrim=duration={dur_sec:.6},afade=t=out:st={fade_start:.6}:d=0.07"),
            "-movflags",
            "+faststart",
        ])
        .arg(&draft)
        .stdin(Stdio::piped())
        .stderr(Stdio::inherit());

        let t0 = Instant::now();
        let mut child = cmd.spawn().context("No se pudo iniciar FFmpeg")?;
        let mut stdin = BufWriter::with_capacity(
            (cfg.width as usize) * (cfg.height as usize) * 3,
            child.stdin.take().unwrap(),
        );

        let batch = cfg.batch_size.max(4);
        let mut overlay_frames = 0u32;
        let mut start_f = 0u32;

        while start_f < cfg.length {
            let end_f = (start_f + batch as u32).min(cfg.length);
            let rendered: Result<Vec<(Vec<u8>, bool)>> = (start_f..end_f)
                .into_par_iter()
                .map(|f| {
                    let path = cfg.frames_dir.join(format!("f{f:04}.jpg"));
                    let word = find_word(words, f);
                    self.render_frame_rgb24(
                        f,
                        &path,
                        cfg.width,
                        cfg.height,
                        canvas,
                        &grade,
                        track,
                        word,
                        cfg.show_subs,
                    )
                })
                .collect();

            for (buf, had_ov) in rendered? {
                if had_ov {
                    overlay_frames += 1;
                }
                stdin.write_all(&buf)?;
            }
            start_f = end_f;
        }

        stdin.flush()?;
        drop(stdin);

        let status = child.wait()?;
        if !status.success() {
            bail!("FFmpeg falló al codificar {}", draft.display());
        }

        verify_mp4_probe(&draft, cfg.width, cfg.height, cfg.fps, cfg.length, dur_sec)?;
        std::fs::rename(&draft, &cfg.output_mp4)?;

        let elapsed = t0.elapsed().as_secs_f64();
        let bytes = std::fs::metadata(&cfg.output_mp4)?.len();
        Ok(ComposeReport {
            frames_rendered: cfg.length,
            overlay_frames,
            elapsed_secs: elapsed,
            effective_fps: cfg.length as f64 / elapsed.max(1e-6),
            output_bytes: bytes,
        })
    }
}

impl Default for Compositor {
    fn default() -> Self {
        Self::new()
    }
}

/// Binary-search active word for frame `f` in O(log W).
#[inline]
fn find_word(words: &[WordTiming], f: u32) -> Option<&WordTiming> {
    let idx = words.partition_point(|w| w.start_frame <= f);
    if idx == 0 {
        return None;
    }
    let w = &words[idx - 1];
    if w.start_frame <= f && f < w.end_frame {
        Some(w)
    } else {
        None
    }
}

fn verify_mp4_probe(
    path: &Path,
    width: u32,
    height: u32,
    fps: u32,
    length: u32,
    dur_sec: f64,
) -> Result<()> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(path)
        .output()
        .context("No se pudo ejecutar ffprobe")?;
    if !out.status.success() {
        bail!("ffprobe falló en {}", path.display());
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = v["streams"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("ffprobe sin streams"))?;
    let vs = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .ok_or_else(|| anyhow::anyhow!("Sin pista de video"))?;
    let a_s = streams
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .ok_or_else(|| anyhow::anyhow!("Sin pista de audio"))?;

    let w = vs["width"].as_u64().unwrap_or(0) as u32;
    let h = vs["height"].as_u64().unwrap_or(0) as u32;
    let rate = vs["avg_frame_rate"].as_str().unwrap_or("");
    let nb_frames: u32 = vs["nb_frames"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let expected_rate = format!("{fps}/1");
    if (w, h, rate, nb_frames) != (width, height, expected_rate.as_str(), length) {
        bail!(
            "MP4 inesperado: {w}x{h} @ {rate} ({nb_frames}f), esperado {width}x{height} @ {expected_rate} ({length}f)"
        );
    }
    let a_dur: f64 = a_s["duration"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    if (a_dur - dur_sec).abs() > 0.05 {
        bail!("El audio ({a_dur:.3}s) no cubre la escena ({dur_sec:.3}s)");
    }
    Ok(())
}

/// Reusable lightweight wrapper for direct RGB24 streaming from `xrust3d-render3d` (zero temp JPEGs!).
pub struct OverlayRenderer {
    inner: Compositor,
}

impl OverlayRenderer {
    pub fn new() -> Result<Self> {
        Ok(Self {
            inner: Compositor::new(),
        })
    }

    /// Render any SVG string directly to straight-alpha RGBA8 bytes (used for crisp 512x512 procedural
    /// anime faces, Roblox R6 patterned outfits, and architectural signs in `xrust3d-render3d`!).
    pub fn render_svg_to_rgba(&self, svg: &str, width: u32, height: u32) -> Result<Vec<u8>> {
        let usvg_opts = usvg::Options {
            font_family: "Segoe UI Black".to_string(),
            ..usvg::Options::default()
        };
        let resolvers = usvg::Resolvers {
            font: &self.inner.font_resolver,
            ..usvg::Resolvers::default()
        };
        let tree = usvg::Tree::from_str(svg, &usvg_opts, &resolvers)
            .context("Error parseando SVG procedural")?;
        let mut pix = tiny_skia::Pixmap::new(width, height)
            .ok_or_else(|| anyhow::anyhow!("Tamaño SVG inválido {width}x{height}"))?;
        let sz = tree.size();
        let sx = width as f32 / sz.width().max(1.0);
        let sy = height as f32 / sz.height().max(1.0);
        resvg::render(&tree, tiny_skia::Transform::from_scale(sx, sy), &mut pix.as_mut());

        // Un-premultiply tiny_skia premultiplied RGBA8 -> crisp straight-alpha RGBA8 for GPU textures!
        let src = pix.data();
        let mut out = vec![0u8; src.len()];
        for i in (0..src.len()).step_by(4) {
            let a = src[i + 3];
            out[i + 3] = a;
            if a == 255 {
                out[i] = src[i];
                out[i + 1] = src[i + 1];
                out[i + 2] = src[i + 2];
            } else if a > 0 {
                let af = a as f32 / 255.0;
                out[i] = ((src[i] as f32 / af).round().clamp(0.0, 255.0)) as u8;
                out[i + 1] = ((src[i + 1] as f32 / af).round().clamp(0.0, 255.0)) as u8;
                out[i + 2] = ((src[i + 2] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct GradeParams {
    grade: ColorGrade,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            grade: ColorGrade::from_spec(None),
        }
    }
}

impl GradeParams {
    pub fn from_spec(spec: &xrust3d_core::GradeSpec) -> Self {
        Self {
            grade: ColorGrade::from_spec(Some(spec)),
        }
    }
}

/// Apply studio color grade + vector SVG overlays/subtitles directly onto an in-memory RGB24 frame.
#[allow(clippy::too_many_arguments)]
pub fn overlay_rgb_frame_in_place(
    renderer: &OverlayRenderer,
    rgb: &mut [u8],
    width: u32,
    height: u32,
    frame_idx: u32,
    track: Option<&CompiledTrack>,
    words: &[WordTiming],
    show_subs: bool,
    grade: &GradeParams,
) -> Result<bool> {
    let canvas = track
        .map(|t| t.canvas)
        .unwrap_or_else(|| if height > width { [1080, 1920] } else { [1920, 1080] });
    grade.grade.apply_rgb24(rgb);

    let word = find_word(words, frame_idx);
    let svg_opt = svg_scene::build_frame_svg(frame_idx, canvas, track, word, show_subs);
    let had_overlay = svg_opt.is_some();
    if let Some(svg_str) = svg_opt {
        let usvg_opts = usvg::Options {
            font_family: "Segoe UI Black".to_string(),
            ..usvg::Options::default()
        };
        let resolvers = usvg::Resolvers {
            font: &renderer.inner.font_resolver,
            ..usvg::Resolvers::default()
        };
        let tree = usvg::Tree::from_str(&svg_str, &usvg_opts, &resolvers)
            .with_context(|| format!("Error parseando SVG en cuadro {frame_idx}"))?;

        let mut pixmap = tiny_skia::Pixmap::new(width, height)
            .ok_or_else(|| anyhow::anyhow!("Resolución inválida {width}x{height}"))?;
        let sx = width as f32 / canvas[0] as f32;
        let sy = height as f32 / canvas[1] as f32;
        resvg::render(&tree, tiny_skia::Transform::from_scale(sx, sy), &mut pixmap.as_mut());
        composite_premul_rgba_over_rgb24(rgb, pixmap.data());
    }
    Ok(had_overlay)
}

/// Fast pure-Rust cinema cut transition blur (`whip_left`, `whip_right`, `whip_up`, `whip_down`, `zoom_push`).
/// Applied right on the RGB24 buffer over 2–4 frames at shot boundaries for buttery Custerk-style flow!
pub fn apply_transition_fx_rgb24(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    kind: &str,
    intensity: f32,
) {
    let amt = intensity.clamp(0.0, 1.0);
    if amt <= 0.01 || width < 4 || height < 4 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let src = rgb.to_vec();
    let taps: i32 = 12; // 25-tap dense directional streak (~2px step -> zero comb ghosting!)

    match kind {
        "whip_left" | "whip_right" => {
            let dir = if kind == "whip_left" { -1.0_f32 } else { 1.0_f32 };
            let span = (width as f32 * 0.028 * amt).max(2.0);
            for y in 0..h {
                let row_off = y * w * 3;
                for x in 0..w {
                    let (mut r, mut g, mut b, mut wsum) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for k in -taps..=taps {
                        let frac = k as f32 / taps as f32;
                        let wt = 1.0 - 0.62 * frac.abs();
                        let sx = ((x as f32 + dir * frac * span).round() as i32).clamp(0, w as i32 - 1) as usize;
                        let p = row_off + sx * 3;
                        r += src[p] as f32 * wt;
                        g += src[p + 1] as f32 * wt;
                        b += src[p + 2] as f32 * wt;
                        wsum += wt;
                    }
                    let dst = row_off + x * 3;
                    rgb[dst] = (r / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 1] = (g / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 2] = (b / wsum).clamp(0.0, 255.0) as u8;
                }
            }
        }
        "whip_up" | "whip_down" => {
            let dir = if kind == "whip_up" { -1.0_f32 } else { 1.0_f32 };
            let span = (height as f32 * 0.026 * amt).max(2.0);
            for y in 0..h {
                for x in 0..w {
                    let (mut r, mut g, mut b, mut wsum) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for k in -taps..=taps {
                        let frac = k as f32 / taps as f32;
                        let wt = 1.0 - 0.62 * frac.abs();
                        let sy = ((y as f32 + dir * frac * span).round() as i32).clamp(0, h as i32 - 1) as usize;
                        let p = (sy * w + x) * 3;
                        r += src[p] as f32 * wt;
                        g += src[p + 1] as f32 * wt;
                        b += src[p + 2] as f32 * wt;
                        wsum += wt;
                    }
                    let dst = (y * w + x) * 3;
                    rgb[dst] = (r / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 1] = (g / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 2] = (b / wsum).clamp(0.0, 255.0) as u8;
                }
            }
        }
        "zoom_push" => {
            let cx = w as f32 * 0.5;
            let cy = h as f32 * 0.5;
            let zoom_span = 0.038 * amt;
            for y in 0..h {
                let dy = y as f32 - cy;
                for x in 0..w {
                    let dx = x as f32 - cx;
                    let (mut r, mut g, mut b, mut wsum) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for k in 0..=8 {
                        let frac = k as f32 / 8.0;
                        let scale = 1.0 - frac * zoom_span;
                        let wt = 1.0 - 0.50 * frac;
                        let sx = ((cx + dx * scale).round() as i32).clamp(0, w as i32 - 1) as usize;
                        let sy = ((cy + dy * scale).round() as i32).clamp(0, h as i32 - 1) as usize;
                        let p = (sy * w + sx) * 3;
                        r += src[p] as f32 * wt;
                        g += src[p + 1] as f32 * wt;
                        b += src[p + 2] as f32 * wt;
                        wsum += wt;
                    }
                    let dst = (y * w + x) * 3;
                    rgb[dst] = (r / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 1] = (g / wsum).clamp(0.0, 255.0) as u8;
                    rgb[dst + 2] = (b / wsum).clamp(0.0, 255.0) as u8;
                }
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
pub struct StreamEncodeStats {
    pub bytes_written: u64,
}

/// Stream RGB24 frames directly from a callback (e.g. `xrust3d-render3d` GPU) straight into FFmpeg H.264 + AAC mux!
#[allow(clippy::too_many_arguments)]
pub fn encode_video_frames_from_callback<F>(
    width: u32,
    height: u32,
    fps: u32,
    length: u32,
    audio_wav: Option<&Path>,
    output_mp4: &Path,
    encoder: VideoEncoder,
    mut produce_frame: F,
) -> Result<StreamEncodeStats>
where
    F: FnMut(u32, &mut Vec<u8>) -> Result<()>,
{
    if let Some(parent) = output_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let draft = output_mp4.with_extension("partial.mp4");
    let dur_sec = length as f64 / fps as f64;
    let fade_start = (dur_sec - 0.05).max(0.0);

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-framerate",
        &fps.to_string(),
        "-i",
        "pipe:0",
    ]);

    if let Some(wav) = audio_wav {
        if !wav.is_file() {
            bail!("Falta archivo de audio: {}", wav.display());
        }
        cmd.arg("-i").arg(wav).args(["-map", "0:v:0", "-map", "1:a:0"]);
    } else {
        cmd.args(["-map", "0:v:0"]);
    }

    cmd.args([
        "-t",
        &format!("{dur_sec:.6}"),
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
    ]);

    match encoder {
        VideoEncoder::Nvenc => {
            cmd.args([
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "16", "-b:v", "0", "-profile:v", "high",
            ]);
        }
        VideoEncoder::X264 => {
            cmd.args(["-c:v", "libx264", "-preset", "fast", "-crf", "14"]);
        }
    }

    if audio_wav.is_some() {
        cmd.args([
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-af",
            &format!("atrim=duration={dur_sec:.6},afade=t=out:st={fade_start:.6}:d=0.05"),
        ]);
    }
    cmd.args(["-movflags", "+faststart"])
        .arg(&draft)
        .stdin(Stdio::piped())
        .stderr(Stdio::inherit());

    let mut child = cmd.spawn().context("No se pudo iniciar FFmpeg")?;
    {
        let mut stdin = BufWriter::with_capacity(
            (width as usize) * (height as usize) * 3,
            child.stdin.take().unwrap(),
        );
        let mut frame_buf = vec![0u8; (width as usize) * (height as usize) * 3];
        for f in 0..length {
            produce_frame(f, &mut frame_buf)?;
            stdin.write_all(&frame_buf)?;
        }
        stdin.flush()?;
    }
    let status = child.wait()?;
    if !status.success() {
        let _ = std::fs::remove_file(&draft);
        bail!("FFmpeg falló al codificar {}", output_mp4.display());
    }
    if output_mp4.exists() {
        let _ = std::fs::remove_file(output_mp4);
    }
    std::fs::rename(&draft, output_mp4)?;
    if audio_wav.is_some() {
        verify_mp4_probe(output_mp4, width, height, fps, length, dur_sec)?;
    }
    let bytes_written = std::fs::metadata(output_mp4)?.len();
    Ok(StreamEncodeStats { bytes_written })
}

#[cfg(test)]
mod tests {
    use super::*;
    use xrust3d_core::{CaptionStyleSpec, CompiledCue, CompiledTrack, GradeSpec};
    use std::collections::HashMap;

    #[test]
    fn renders_mixed_bold_latin_and_variation_selector_emoji_without_panic() {
        let comp = Compositor::new();
        let cue = CompiledCue {
            id: "chat_test".into(),
            kind: "movil".into(),
            start: 0,
            end: 10,
            xy: vec![[540.0, 825.0]; 10],
            to_xy: None,
            size: 0.96,
            flame: false,
            held: false,
            danger: false,
            label: Some("amigas 💅".into()),
            rank: None,
            title: Some("Nina".into()),
            focus: None,
            rows: None,
            amount: None,
            filled: None,
            icon: None,
            steps: None,
            suffix: None,
            theme: None,
            text: Some("Salí con mis".into()),
            month: None,
            day: None,
            mode: Some("chat".into()),
            subtitle: Some("En línea".into()),
            items: None,
            big_num: None,
            store: None,
            item: None,
            stamp: None,
            order: None,
            button: None,
            time: Some("01:58 AM".into()),
            eyes: None,
            angle: None,
            color: None,
        };
        let track = CompiledTrack {
            events: vec![cue],
            colors: HashMap::new(),
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            canvas: [1080, 1920],
        };
        let svg = svg_scene::build_frame_svg(5, [1080, 1920], Some(&track), None, false)
            .expect("svg must be emitted");
        let opts = usvg::Options {
            font_family: "Segoe UI Black".to_string(),
            ..usvg::Options::default()
        };
        let resolvers = usvg::Resolvers {
            font: &comp.font_resolver,
            ..usvg::Resolvers::default()
        };
        let tree = usvg::Tree::from_str(&svg, &opts, &resolvers).expect("valid SVG tree");
        let mut pix = tiny_skia::Pixmap::new(540, 960).unwrap();
        resvg::render(&tree, tiny_skia::Transform::from_scale(0.5, 0.5), &mut pix.as_mut());
        assert!(pix.data().iter().any(|&b| b != 0));
    }

    #[test]
    fn renders_non_modal_badges_and_world_fx_with_transparent_scene_background() {
        let ov = OverlayRenderer::new().unwrap();
        let mk_cue = |id: &str, kind: &str, xy: [f64; 2], text: Option<&str>, mode: Option<&str>| CompiledCue {
            id: id.into(),
            kind: kind.into(),
            start: 0,
            end: 20,
            xy: vec![xy; 20],
            to_xy: None,
            size: 1.0,
            flame: false,
            held: false,
            danger: kind == "sello",
            label: None,
            rank: None,
            title: None,
            focus: None,
            rows: None,
            amount: Some(2),
            filled: None,
            icon: None,
            steps: None,
            suffix: None,
            theme: None,
            text: text.map(String::from),
            month: None,
            day: None,
            mode: mode.map(String::from),
            subtitle: None,
            items: None,
            big_num: None,
            store: None,
            item: None,
            stamp: None,
            order: None,
            button: None,
            time: None,
            eyes: None,
            angle: Some(-5.5),
            color: None,
        };
        let track = CompiledTrack {
            events: vec![
                mk_cue("loss", "sello", [260.0, 920.0], Some("LOSS #7"), None),
                mk_cue("rep", "cinta", [175.0, 74.0], Some("REPLAY"), None),
                mk_cue("diz", "estrellas_mareo", [960.0, 500.0], None, None),
                mk_cue("sw", "reaccion_manga", [1220.0, 400.0], None, Some("gota")),
            ],
            colors: HashMap::new(),
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            canvas: [1920, 1080],
        };
        let svg = svg_scene::build_frame_svg(5, [1920, 1080], Some(&track), None, false).unwrap();
        let rgba = ov.render_svg_to_rgba(&svg, 480, 270).unwrap();
        // Verify non-modal: center-right open area pixel (x=380, y=200) must stay 100% transparent!
        let center_open_alpha = rgba[((200 * 480 + 380) * 4) + 3];
        assert_eq!(center_open_alpha, 0, "Non-modal 2D overlay must NEVER dim or block open 3D space!");
        // Verify corner badge & stars actually rendered opaque pixels!
        assert!(rgba.iter().skip(3).step_by(4).filter(|&&a| a > 200).count() > 800);
    }
}

/// Outline of one character, ready to become a 3D mesh. Units: cap height = 1, y grows upwards, x starts at 0.
pub struct GlyphShape {
    pub width: f32,
    pub fill: Vec<Vec<[f32; 2]>>,
    /// Ring of `border` around the letter.
    pub edge: Vec<Vec<[f32; 2]>>,
}

fn flatten(path: &tiny_skia::Path, unit: impl Fn(tiny_skia::Point) -> [f32; 2]) -> Vec<Vec<[f32; 2]>> {
    use tiny_skia::{PathSegment, Point};
    let mut out: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut last = Point::from_xy(0.0, 0.0);
    let mix = |a: Point, b: Point, t: f32| Point::from_xy(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
    for s in path.segments() {
        match s {
            PathSegment::MoveTo(p) => {
                out.push(vec![unit(p)]);
                last = p;
            }
            PathSegment::LineTo(p) => {
                out.last_mut().expect("contorno").push(unit(p));
                last = p;
            }
            PathSegment::QuadTo(c, p) => {
                for k in 1..=5 {
                    let t = k as f32 / 5.0;
                    out.last_mut().expect("contorno").push(unit(mix(mix(last, c, t), mix(c, p, t), t)));
                }
                last = p;
            }
            PathSegment::CubicTo(c, d, p) => {
                for k in 1..=6 {
                    let t = k as f32 / 6.0;
                    let (a, m, b) = (mix(last, c, t), mix(c, d, t), mix(d, p, t));
                    out.last_mut().expect("contorno").push(unit(mix(mix(a, m, t), mix(m, b, t), t)));
                }
                last = p;
            }
            PathSegment::Close => {}
        }
    }
    out.retain(|c| c.len() > 2);
    out
}

/// Shapes of `chars` in the studio's heavy font. A character nobody can draw comes back as `None`.
pub fn glyph_shapes(chars: &[char], border: f32) -> Vec<Option<GlyphShape>> {
    const EM: f32 = 100.0;
    const CAP: f32 = 0.70 * EM;
    fn first(g: &usvg::Group) -> Option<tiny_skia::Path> {
        g.children().iter().find_map(|n| match n {
            usvg::Node::Path(p) => p.data().clone().transform(p.abs_transform()),
            usvg::Node::Text(t) => first(t.flattened()),
            usvg::Node::Group(g) => first(g),
            _ => None,
        })
    }
    let studio = Compositor::new();
    let opts = usvg::Options { font_family: "Segoe UI Black".to_string(), ..usvg::Options::default() };
    let resolvers = usvg::Resolvers { font: &studio.font_resolver, ..usvg::Resolvers::default() };
    chars
        .iter()
        .map(|c| {
            let safe = match c {
                '&' => "&amp;".to_string(),
                '<' => "&lt;".to_string(),
                c => c.to_string(),
            };
            let svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><text x="100" y="200" font-family="{}" font-weight="900" font-size="{EM}" fill="black">{safe}</text></svg>"#, svg_scene::FONT_FAMILY);
            let tree = usvg::Tree::from_str(&svg, &opts, &resolvers).ok()?;
            let path = first(tree.root())?;
            let x0 = path.bounds().left();
            let unit = |p: tiny_skia::Point| [(p.x - x0) / CAP, (200.0 - p.y) / CAP];
            let stroke = tiny_skia::Stroke { width: border * CAP * 2.0, line_join: tiny_skia::LineJoin::Round, ..Default::default() };
            let edge = path.stroke(&stroke, 1.0).map(|p| flatten(&p, unit)).unwrap_or_default();
            Some(GlyphShape { width: path.bounds().width() / CAP, fill: flatten(&path, unit), edge })
        })
        .collect()
}

#[cfg(test)]
mod glyph_tests {
    use super::*;

    #[test]
    fn letters_become_outlines() {
        let g = glyph_shapes(&['0', 'I', 'Ñ', '$'], 0.1);
        let zero = g[0].as_ref().expect("el 0 tiene trazo");
        assert_eq!(zero.fill.len(), 2, "un 0 tiene borde y hueco");
        assert!(g.iter().all(|s| s.as_ref().is_some_and(|s| s.width > 0.1 && !s.edge.is_empty())));
    }
}
