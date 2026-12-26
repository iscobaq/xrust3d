use crate::schema::{
    AnimFloat, AudioProjectSpec, ClipSpec, ColorGradeSpec, Easing, EditProject, FitMode, FloatKey,
    FrameStyleSpec, GraphicSpec, LayoutPreset, LayoutSpec, MusicTrackSpec, SourceSpec,
    SubtitleSpec, TransformSpec, TransitionSpec, VoiceChainSpec,
};
use crate::timeline::TimedWord;
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use xrust3d_core::paths::read_text_utf8_bom;
use xrust3d_render2d::grade::composite_premul_rgba_over_rgb24;
use xrust3d_render2d::OverlayRenderer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    pub kind: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_secs: f64,
    pub has_audio: bool,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeSpan {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechAnalysis {
    pub duration_secs: f64,
    pub threshold_db: f64,
    pub min_silence_secs: f64,
    pub avg_rms_db: f64,
    pub peak_db: f64,
    pub speech_ratio: f64,
    pub speech_segments: Vec<TimeSpan>,
    pub silence_gaps: Vec<TimeSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedAsset {
    pub id: String,
    pub info: MediaInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech: Option<SpeechAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact_sheet: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInspectReport {
    pub root: String,
    pub count: usize,
    pub assets: Vec<InspectedAsset>,
}

/// Probe a video, image, or audio file using `image` / `ffprobe`.
pub fn probe_media(path: &Path) -> Result<MediaInfo> {
    if !path.is_file() {
        bail!("Archivo multimedia no encontrado: {}", path.display());
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
        let (w, h) = image::image_dimensions(path)
            .with_context(|| format!("Error leyendo dimensiones de imagen {}", path.display()))?;
        return Ok(MediaInfo {
            path: path.display().to_string(),
            kind: "image".to_string(),
            width: w,
            height: h,
            fps: 0.0,
            duration_secs: 0.0,
            has_audio: false,
            video_codec: Some(ext),
            audio_codec: None,
        });
    }

    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .with_context(|| format!("No se pudo ejecutar ffprobe en {}", path.display()))?;
    if !out.status.success() {
        bail!(
            "ffprobe falló en {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }

    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = v["streams"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("ffprobe sin streams en {}", path.display()))?;
    let vstream = streams.iter().find(|s| s["codec_type"] == "video");
    let astream = streams.iter().find(|s| s["codec_type"] == "audio");

    let duration_secs = v["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            vstream
                .and_then(|s| s["duration"].as_str())
                .and_then(|s| s.parse::<f64>().ok())
        })
        .unwrap_or(0.0);

    let (width, height, fps, video_codec, kind) = if let Some(vs) = vstream {
        let mut w = vs["width"].as_u64().unwrap_or(0) as u32;
        let mut h = vs["height"].as_u64().unwrap_or(0) as u32;
        // Respect smartphone rotation metadata (90° or 270° rotated portrait clips)
        let rot = vs["tags"]["rotate"]
            .as_str()
            .and_then(|s| s.parse::<i32>().ok())
            .or_else(|| {
                vs["side_data_list"]
                    .as_array()
                    .and_then(|arr| {
                        arr.iter()
                            .find_map(|d| d["rotation"].as_i64().map(|r| r as i32))
                    })
            })
            .unwrap_or(0);
        if rot.abs() == 90 || rot.abs() == 270 {
            std::mem::swap(&mut w, &mut h);
        }
        let fps = parse_ffprobe_rate(
            vs["avg_frame_rate"]
                .as_str()
                .filter(|r| *r != "0/0")
                .or_else(|| vs["r_frame_rate"].as_str())
                .unwrap_or("30/1"),
        );
        let codec = vs["codec_name"].as_str().map(String::from);
        (w, h, fps, codec, "video".to_string())
    } else if astream.is_some() {
        (0, 0, 0.0, None, "audio".to_string())
    } else {
        bail!("Archivo sin pistas de video ni audio: {}", path.display());
    };

    let audio_codec = astream.and_then(|s| s["codec_name"].as_str().map(String::from));

    Ok(MediaInfo {
        path: path.display().to_string(),
        kind,
        width,
        height,
        fps: (fps * 1000.0).round() / 1000.0,
        duration_secs: (duration_secs * 1000.0).round() / 1000.0,
        has_audio: astream.is_some(),
        video_codec,
        audio_codec,
    })
}

fn parse_ffprobe_rate(s: &str) -> f64 {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.parse().unwrap_or(30.0);
        let d: f64 = den.parse().unwrap_or(1.0);
        if d > 0.0 && n > 0.0 {
            return n / d;
        }
    }
    s.parse::<f64>().unwrap_or(30.0)
}

/// Analyze audio RMS envelope in 20 ms windows to detect speech segments vs dead silences.
pub fn detect_speech_segments(
    path: &Path,
    threshold_db: f64,
    min_silence_secs: f64,
    pad_secs: f64,
) -> Result<SpeechAnalysis> {
    const SR: usize = 16_000;
    const WIN_MS: usize = 20;
    const WIN_SAMPLES: usize = SR * WIN_MS / 1000; // 320 samples

    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        .output()
        .with_context(|| format!("No se pudo analizar audio de {}", path.display()))?;
    if !out.status.success() {
        bail!("FFmpeg falló leyendo audio de {}", path.display());
    }

    let n_samples = out.stdout.len() / 4;
    if n_samples == 0 {
        return Ok(SpeechAnalysis {
            duration_secs: 0.0,
            threshold_db,
            min_silence_secs,
            avg_rms_db: -90.0,
            peak_db: -90.0,
            speech_ratio: 0.0,
            speech_segments: Vec::new(),
            silence_gaps: Vec::new(),
        });
    }

    let mut samples = Vec::with_capacity(n_samples);
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for ch in out.stdout.chunks_exact(4) {
        let x = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
        samples.push(x);
        sum_sq += x * x;
        peak = peak.max(x.abs());
    }

    let duration_secs = n_samples as f64 / SR as f64;
    let avg_rms = (sum_sq / n_samples as f64).sqrt().max(1e-6);
    let avg_rms_db = 20.0 * avg_rms.log10();
    let peak_db = 20.0 * peak.max(1e-6).log10();

    let n_wins = (n_samples + WIN_SAMPLES - 1) / WIN_SAMPLES;
    let win_sec = WIN_MS as f64 / 1000.0;
    let mut active = vec![false; n_wins];
    for (w, slot) in active.iter_mut().enumerate() {
        let s0 = w * WIN_SAMPLES;
        let s1 = ((w + 1) * WIN_SAMPLES).min(n_samples);
        let mut w_sq = 0.0_f64;
        for &x in &samples[s0..s1] {
            w_sq += x * x;
        }
        let rms = (w_sq / (s1 - s0).max(1) as f64).sqrt().max(1e-6);
        let db = 20.0 * rms.log10();
        *slot = db >= threshold_db;
    }

    // Raw speech runs
    let mut raw_speech: Vec<(f64, f64)> = Vec::new();
    let mut i = 0;
    while i < n_wins {
        if active[i] {
            let s = i;
            while i < n_wins && active[i] {
                i += 1;
            }
            let t0 = (s as f64 * win_sec - pad_secs).max(0.0);
            let t1 = (i as f64 * win_sec + pad_secs).min(duration_secs);
            raw_speech.push((t0, t1));
        } else {
            i += 1;
        }
    }

    // Merge adjacent segments separated by less than `min_silence_secs`
    let mut speech: Vec<TimeSpan> = Vec::new();
    for (t0, t1) in raw_speech {
        if let Some(last) = speech.last_mut() {
            if t0 <= last.end + min_silence_secs {
                last.end = last.end.max(t1);
                last.duration = round3(last.end - last.start);
                continue;
            }
        }
        let s = round3(t0);
        let e = round3(t1);
        if e - s >= 0.12 {
            speech.push(TimeSpan {
                start: s,
                end: e,
                duration: round3(e - s),
            });
        }
    }

    // Complement gives silence gaps
    let mut silences: Vec<TimeSpan> = Vec::new();
    let mut cur = 0.0;
    for sp in &speech {
        if sp.start > cur + 0.05 {
            silences.push(TimeSpan {
                start: round3(cur),
                end: sp.start,
                duration: round3(sp.start - cur),
            });
        }
        cur = sp.end;
    }
    if duration_secs > cur + 0.05 {
        silences.push(TimeSpan {
            start: round3(cur),
            end: round3(duration_secs),
            duration: round3(duration_secs - cur),
        });
    }

    let speech_total: f64 = speech.iter().map(|s| s.duration).sum();
    let speech_ratio = (speech_total / duration_secs.max(1e-6)).clamp(0.0, 1.0);

    Ok(SpeechAnalysis {
        duration_secs: round3(duration_secs),
        threshold_db,
        min_silence_secs,
        avg_rms_db: (avg_rms_db * 10.0).round() / 10.0,
        peak_db: (peak_db * 10.0).round() / 10.0,
        speech_ratio: (speech_ratio * 1000.0).round() / 1000.0,
        speech_segments: speech,
        silence_gaps: silences,
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Generate a crisp timestamped contact sheet JPEG for visual inspection (by human or vision AI).
pub fn make_media_contact_sheet(
    video: &Path,
    out_jpg: &Path,
    cols: u32,
    rows: u32,
) -> Result<PathBuf> {
    let info = probe_media(video)?;
    let count = (cols * rows).max(1);
    let portrait = info.height > info.width;
    let tile_w: u32 = if portrait { 240 } else { 320 };
    let tile_h: u32 = if portrait { 426 } else { 180 };
    let sheet_w = tile_w * cols;
    let sheet_h = tile_h * rows;

    let mut canvas = vec![16u8; (sheet_w * sheet_h * 3) as usize];
    let dur = info.duration_secs.max(0.1);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w}" height="{sheet_h}" viewBox="0 0 {sheet_w} {sheet_h}">"##
    );

    for idx in 0..count {
        let frac = (idx as f64 + 0.5) / count as f64;
        let t = (frac * dur).clamp(0.0, (dur - 0.04).max(0.0));
        let pre = (t - 1.5).max(0.0);
        let fine = t - pre;

        let out = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-ss", &format!("{pre:.3}"), "-i"])
            .arg(video)
            .args([
                "-ss",
                &format!("{fine:.3}"),
                "-frames:v",
                "1",
                "-vf",
                &format!(
                    "scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black"
                ),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()?;

        let expected = (tile_w * tile_h * 3) as usize;
        let col = idx % cols;
        let row = idx / cols;
        let ox = (col * tile_w) as usize;
        let oy = (row * tile_h) as usize;

        if out.status.success() && out.stdout.len() >= expected {
            for y in 0..tile_h as usize {
                let src_row = &out.stdout[y * tile_w as usize * 3..(y + 1) * tile_w as usize * 3];
                let dst_off = ((oy + y) * sheet_w as usize + ox) * 3;
                canvas[dst_off..dst_off + tile_w as usize * 3].copy_from_slice(src_row);
            }
        }

        let mins = (t / 60.0).floor() as u32;
        let secs = t - mins as f64 * 60.0;
        let label = format!("{mins}:{secs:04.1}s");
        let bx = ox + 8;
        let by = oy + 8;
        svg.push_str(&format!(
            r##"<rect x="{bx}" y="{by}" width="78" height="24" rx="5" fill="#000000" fill-opacity="0.78"/>
<text x="{tx}" y="{ty}" font-family="Segoe UI Black, Arial, sans-serif" font-size="14" font-weight="700" fill="#ffd84d">{label}</text>
<rect x="{ox}" y="{oy}" width="{tile_w}" height="{tile_h}" fill="none" stroke="#222630" stroke-width="2"/>"##,
            tx = bx + 8,
            ty = by + 17,
        ));
    }
    svg.push_str("</svg>");

    if let Ok(ov) = OverlayRenderer::new() {
        if let Ok(rgba) = ov.render_svg_to_rgba(&svg, sheet_w, sheet_h) {
            // Premultiply straight alpha for composite_premul_rgba_over_rgb24
            let mut premul = rgba;
            for px in premul.chunks_exact_mut(4) {
                let a = px[3] as u32;
                px[0] = ((px[0] as u32 * a + 127) / 255) as u8;
                px[1] = ((px[1] as u32 * a + 127) / 255) as u8;
                px[2] = ((px[2] as u32 * a + 127) / 255) as u8;
            }
            composite_premul_rgba_over_rgb24(&mut canvas, &premul);
        }
    }

    if let Some(parent) = out_jpg.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(out_jpg)?;
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 86).encode(
        &canvas,
        sheet_w,
        sheet_h,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(out_jpg.to_path_buf())
}

/// Inspect a single media file or an entire folder of footage (with optional silence analysis & contact sheets).
pub fn inspect_path(
    target: &Path,
    detect_silences: bool,
    silence_db: f64,
    min_silence: f64,
    sheets_dir: Option<&Path>,
) -> Result<MediaInspectReport> {
    let mut files = Vec::new();
    if target.is_file() {
        files.push(target.to_path_buf());
    } else if target.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(target)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_media_file(p))
            .collect();
        entries.sort();
        files.extend(entries);
    } else {
        bail!("Ruta no encontrada: {}", target.display());
    }

    let mut assets = Vec::with_capacity(files.len());
    for (idx, file) in files.iter().enumerate() {
        let info = probe_media(file)?;
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("clip")
            .to_lowercase()
            .replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_");
        let id = if idx == 0 && files.len() == 1 {
            stem
        } else {
            format!("{stem}_{idx:02}")
        };
        let speech = if detect_silences && info.has_audio {
            detect_speech_segments(file, silence_db, min_silence, 0.08).ok()
        } else {
            None
        };
        let contact_sheet = if info.kind == "video" {
            if let Some(sdir) = sheets_dir {
                let sheet_path = sdir.join(format!("{id}_sheet.jpg"));
                make_media_contact_sheet(file, &sheet_path, 4, 3)
                    .ok()
                    .map(|p| p.display().to_string())
            } else {
                None
            }
        } else {
            None
        };
        assets.push(InspectedAsset {
            id,
            info,
            speech,
            contact_sheet,
        });
    }

    Ok(MediaInspectReport {
        root: target.display().to_string(),
        count: assets.len(),
        assets,
    })
}

pub fn is_media_file(p: &Path) -> bool {
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "png" | "jpg" | "jpeg" | "wav" | "mp3" | "m4a" | "flac"
    )
}

/// Load word-level timings from native `words.json`, Whisper verbose JSON, `.srt`, or `.vtt`.
pub fn load_words_or_srt(path: &Path, default_fps: u32) -> Result<Vec<TimedWord>> {
    let txt = read_text_utf8_bom(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "srt" || ext == "vtt" {
        return parse_srt_or_vtt(&txt);
    }

    let v: serde_json::Value = serde_json::from_str(&txt)
        .with_context(|| format!("JSON de palabras inválido en {}", path.display()))?;
    let fps = v["fps"].as_f64().unwrap_or(default_fps as f64).max(1.0);

    // 1) Native `{"words": [...]}` or top-level array `[...]`
    let arr_opt = v["words"].as_array().or_else(|| v.as_array());
    if let Some(arr) = arr_opt {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let word = item["word"]
                .as_str()
                .or_else(|| item["text"].as_str())
                .unwrap_or("")
                .trim();
            if word.is_empty() {
                continue;
            }
            let start_sec = item["start"]
                .as_f64()
                .or_else(|| item["start_sec"].as_f64())
                .or_else(|| item["startFrame"].as_f64().map(|f| f / fps))
                .unwrap_or(0.0);
            let end_sec = item["end"]
                .as_f64()
                .or_else(|| item["end_sec"].as_f64())
                .or_else(|| item["endFrame"].as_f64().map(|f| f / fps))
                .unwrap_or(start_sec + 0.25);
            let color = item["color"].as_str().map(String::from);
            out.push(TimedWord {
                word: word.to_string(),
                start_sec,
                end_sec: end_sec.max(start_sec + 0.04),
                color,
                break_after: false,
            });
        }
        return Ok(out);
    }

    // 2) Whisper verbose JSON `{"segments": [{"start":..., "end":..., "text":..., "words": [...]}]}`
    if let Some(segments) = v["segments"].as_array() {
        let mut out = Vec::new();
        for seg in segments {
            if let Some(words) = seg["words"].as_array() {
                for w in words {
                    let word = w["word"].as_str().unwrap_or("").trim();
                    if word.is_empty() {
                        continue;
                    }
                    let s = w["start"].as_f64().unwrap_or(0.0);
                    let e = w["end"].as_f64().unwrap_or(s + 0.2);
                    out.push(TimedWord {
                        word: word.to_string(),
                        start_sec: s,
                        end_sec: e.max(s + 0.04),
                        color: None,
                        break_after: false,
                    });
                }
            } else if let Some(text) = seg["text"].as_str() {
                let s = seg["start"].as_f64().unwrap_or(0.0);
                let e = seg["end"].as_f64().unwrap_or(s + 1.0);
                split_cue_into_words(text, s, e, &mut out);
            }
        }
        return Ok(out);
    }

    bail!(
        "Formato de palabras no reconocido en {} (soporta words.json, Whisper JSON, .srt, .vtt)",
        path.display()
    )
}

/// Parse `.srt` or `.vtt` subtitles and estimate proportional per-word timings inside each cue.
pub fn parse_srt_or_vtt(text: &str) -> Result<Vec<TimedWord>> {
    static TIME_RE: OnceLock<Regex> = OnceLock::new();
    let re = TIME_RE.get_or_init(|| {
        Regex::new(r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})")
            .unwrap()
    });

    let mut out = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if let Some(caps) = re.captures(lines[i]) {
            let h1: f64 = caps.get(1).and_then(|m| m.as_str().parse().ok()).unwrap_or(0.0);
            let m1: f64 = caps[2].parse().unwrap_or(0.0);
            let s1: f64 = caps[3].parse().unwrap_or(0.0);
            let ms1: f64 = caps[4].parse().unwrap_or(0.0);
            let start = h1 * 3600.0 + m1 * 60.0 + s1 + ms1 / 1000.0;

            let h2: f64 = caps.get(5).and_then(|m| m.as_str().parse().ok()).unwrap_or(0.0);
            let m2: f64 = caps[6].parse().unwrap_or(0.0);
            let s2: f64 = caps[7].parse().unwrap_or(0.0);
            let ms2: f64 = caps[8].parse().unwrap_or(0.0);
            let end = h2 * 3600.0 + m2 * 60.0 + s2 + ms2 / 1000.0;

            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].trim().is_empty() {
                body.push(lines[i].trim());
                i += 1;
            }
            let joined = body.join(" ");
            split_cue_into_words(&joined, start, end, &mut out);
        } else {
            i += 1;
        }
    }
    Ok(out)
}

fn split_cue_into_words(text: &str, start: f64, end: f64, out: &mut Vec<TimedWord>) {
    // Strip basic HTML tags (e.g. <i>...</i>)
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    let clean = tag_re.replace_all(text, "");
    let tokens: Vec<&str> = clean.split_whitespace().collect();
    if tokens.is_empty() || end <= start {
        return;
    }
    let total_weight: f64 = tokens
        .iter()
        .map(|t| (t.chars().count().max(2)) as f64)
        .sum();
    let span = end - start;
    let mut cur = start;
    let last_idx = tokens.len() - 1;
    for (idx, tok) in tokens.iter().enumerate() {
        let w = (tok.chars().count().max(2)) as f64 / total_weight * span;
        let next = (cur + w).min(end);
        out.push(TimedWord {
            word: (*tok).to_string(),
            start_sec: cur,
            end_sec: next.max(cur + 0.04),
            color: None,
            break_after: idx == last_idx,
        });
        cur = next;
    }
}

/// Smart Premiere-style rough-cut generator: removes dead silences, adds alternating punch-ins,
/// weaves B-roll clips with GPU transitions & PiP/cutaway styling, adds music ducking & lower-third!
#[derive(Debug, Clone)]
pub struct AutoEditOptions {
    pub name: String,
    pub main_video: PathBuf,
    pub broll: Vec<PathBuf>,
    pub music: Option<PathBuf>,
    pub words_file: Option<PathBuf>,
    pub portrait: bool,
    pub fps: u32,
    pub style: String, // "youtube" | "shorts" | "documentary"
    pub cut_silences: bool,
    pub silence_db: f64,
    pub min_silence_secs: f64,
    pub speaker_name: Option<String>,
    pub speaker_role: Option<String>,
}

pub fn generate_auto_edit(opts: &AutoEditOptions, base_dir: &Path) -> Result<EditProject> {
    let main_info = probe_media(&opts.main_video)?;
    if main_info.kind != "video" {
        bail!("--main debe ser un video: {}", opts.main_video.display());
    }

    let rel = |p: &Path| -> String {
        let text = p.strip_prefix(base_dir).unwrap_or(p).to_string_lossy().replace('\\', "/");
        // `canonicalize` on Windows answers `\\?\C:\...`, which other programs do not read.
        text.strip_prefix("//?/").filter(|t| !t.starts_with("UNC/")).map(String::from).unwrap_or(text)
    };

    let mut sources = HashMap::new();
    sources.insert(
        "main".to_string(),
        SourceSpec::Video {
            path: rel(&opts.main_video),
            words: opts.words_file.as_deref().map(rel),
        },
    );

    let mut broll_keys = Vec::new();
    for (i, bp) in opts.broll.iter().enumerate() {
        let binfo = probe_media(bp)?;
        let key = format!("broll_{:02}", i + 1);
        match binfo.kind.as_str() {
            "video" => {
                sources.insert(
                    key.clone(),
                    SourceSpec::Video {
                        path: rel(bp),
                        words: None,
                    },
                );
                broll_keys.push((key, binfo));
            }
            "image" => {
                sources.insert(key.clone(), SourceSpec::Image { path: rel(bp) });
                broll_keys.push((key, binfo));
            }
            _ => {}
        }
    }

    // Determine speech segments (cut silences if enabled & audio present)
    let segments = if opts.cut_silences && main_info.has_audio {
        let analysis = detect_speech_segments(
            &opts.main_video,
            opts.silence_db,
            opts.min_silence_secs,
            0.09,
        )?;
        if analysis.speech_segments.is_empty() {
            vec![TimeSpan {
                start: 0.0,
                end: main_info.duration_secs,
                duration: main_info.duration_secs,
            }]
        } else {
            analysis.speech_segments
        }
    } else {
        vec![TimeSpan {
            start: 0.0,
            end: main_info.duration_secs,
            duration: main_info.duration_secs,
        }]
    };

    let is_shorts = opts.style == "shorts" || opts.portrait;
    let is_doc = opts.style == "documentary";
    let lut_name = if is_doc {
        "film_warm"
    } else if is_shorts {
        "vivid_pop"
    } else {
        "clean_pro"
    };

    // Build A-roll track 0 clips with subtle Premiere punch-in rhythm
    let mut clips = Vec::new();
    let mut tl_cursor = 0.0;
    for (i, seg) in segments.iter().enumerate() {
        let punch: f64 = if is_doc {
            1.0 + if i % 2 == 1 { 0.05 } else { 0.0 }
        } else if i % 2 == 1 {
            1.08
        } else {
            1.0
        };
        let end_scale: f64 = if seg.duration > 3.0 {
            punch + 0.04
        } else {
            punch
        };
        let transform = TransformSpec {
            scale: Some(if (end_scale - punch).abs() > 0.005 {
                AnimFloat::Keys(vec![
                    FloatKey {
                        t: 0.0,
                        v: punch,
                        ease: Easing::Linear,
                    },
                    FloatKey {
                        t: seg.duration,
                        v: end_scale,
                        ease: Easing::Smoothstep,
                    },
                ])
            } else {
                AnimFloat::Const(punch)
            }),
            ..TransformSpec::default()
        };

        clips.push(ClipSpec {
            id: Some(format!("aroll_{:02}", i + 1)),
            source: "main".to_string(),
            track: 0,
            at: None,
            trim_start: seg.start,
            trim_end: Some(seg.end),
            duration: None,
            speed: 1.0,
            layout: Some(LayoutSpec::Preset(LayoutPreset::Full)),
            fit: FitMode::Cover,
            crop: None,
            blend: Default::default(),
            transform,
            frame: FrameStyleSpec::default(),
            color: None,
            transition_in: None,
            audio_volume: Some(1.0),
            audio_bus: Some("voice".to_string()),
            j_cut: if i > 0 { 0.04 } else { 0.0 },
            l_cut: 0.03,
            audio_fade: Some(0.02),
            carry_subtitles: true,
        });
        tl_cursor += seg.duration;
    }

    // Weave B-roll clips dynamically over track 1
    if !broll_keys.is_empty() && tl_cursor > 3.0 {
        let slot_interval = (tl_cursor / (broll_keys.len() as f64 + 1.0)).max(2.5);
        for (i, (key, binfo)) in broll_keys.iter().enumerate() {
            let at = ((i as f64 + 0.8) * slot_interval).min((tl_cursor - 1.8).max(0.5));
            let dur = if binfo.kind == "video" && binfo.duration_secs > 0.5 {
                binfo.duration_secs.min(if is_shorts { 2.4 } else { 3.5 })
            } else {
                2.8
            };
            if at + 0.8 >= tl_cursor {
                break;
            }
            let actual_dur = dur.min(tl_cursor - at - 0.2).max(0.8);
            let use_pip = i % 2 == 1;
            let layout = if use_pip {
                LayoutSpec::Preset(LayoutPreset::PipTopRight)
            } else {
                LayoutSpec::Preset(LayoutPreset::Full)
            };
            let frame = if use_pip {
                FrameStyleSpec {
                    radius: 22.0,
                    border_width: 3.0,
                    border_color: Some("#ffffff".to_string()),
                    shadow_blur: 28.0,
                    shadow_opacity: Some(0.55),
                    shadow_offset: Some([0.0, 10.0]),
                    feather: 0.0,
                }
            } else {
                FrameStyleSpec::default()
            };
            let b_mismatch =
                (binfo.width > binfo.height) != (!opts.portrait);
            clips.push(ClipSpec {
                id: Some(format!("broll_{:02}", i + 1)),
                source: key.clone(),
                track: 1,
                at: Some(round3(at)),
                trim_start: 0.0,
                trim_end: None,
                duration: Some(round3(actual_dur)),
                speed: 1.0,
                layout: Some(layout),
                fit: if !use_pip && b_mismatch {
                    FitMode::BlurFill
                } else {
                    FitMode::Cover
                },
                crop: None,
                blend: Default::default(),
                transform: TransformSpec {
                    scale: Some(AnimFloat::Keys(vec![
                        FloatKey { t: 0.0, v: 1.0, ease: Easing::Linear },
                        FloatKey { t: actual_dur, v: 1.07, ease: Easing::Smoothstep },
                    ])),
                    enter: Some(if use_pip { "pop" } else { "fade" }.to_string()),
                    enter_dur: Some(0.28),
                    exit: Some("fade".to_string()),
                    exit_dur: Some(0.22),
                    ..TransformSpec::default()
                },
                frame,
                color: None,
                transition_in: if !use_pip && i > 0 {
                    Some(TransitionSpec {
                        kind: "whip_left".to_string(),
                        duration: 0.25,
                        ease: Easing::EaseInOut,
                    })
                } else {
                    None
                },
                audio_volume: Some(0.0),
                audio_bus: Some("sfx".to_string()),
                j_cut: 0.0,
                l_cut: 0.0,
                audio_fade: Some(0.02),
                carry_subtitles: false,
            });
        }
    }

    let mut graphics = Vec::new();
    if let Some(speaker) = &opts.speaker_name {
        graphics.push(GraphicSpec {
            id: Some("intro_lower_third".to_string()),
            kind: "lower_third".to_string(),
            start: 0.6,
            end: Some((4.2_f64).min(tl_cursor)),
            text: Some(speaker.clone()),
            subtitle: opts.speaker_role.clone(),
            position: None,
            scale: 1.0,
            accent: Some("#ff9355".to_string()),
            color: Some("#ffffff".to_string()),
            bg_color: Some("#111520".to_string()),
            svg: None,
            align: Some("left".to_string()),
        });
    }
    if is_shorts {
        graphics.push(GraphicSpec {
            id: Some("progress".to_string()),
            kind: "progress_bar".to_string(),
            start: 0.0,
            end: None,
            text: None,
            subtitle: None,
            position: None,
            scale: 1.0,
            accent: Some("#ffd84d".to_string()),
            color: None,
            bg_color: None,
            svg: None,
            align: None,
        });
    }

    let mut music = Vec::new();
    if let Some(mp) = &opts.music {
        music.push(MusicTrackSpec {
            path: rel(mp),
            at: 0.0,
            trim_start: 0.0,
            duration: None,
            volume: 0.35,
            loop_to_end: true,
            fade_in: 0.8,
            fade_out: 1.5,
        });
    }

    let subtitles = opts.words_file.as_ref().map(|_| SubtitleSpec {
        enabled: true,
        style: if is_shorts { "karaoke" } else { "box" }.to_string(),
        file: None, // automatically remapped from main source `words`!
        y: None,
        scale: 1.0,
        highlight_color: Some("#ffd84d".to_string()),
        text_color: Some("#ffffff".to_string()),
        max_words: Some(if is_shorts { 3 } else { 5 }),
        uppercase: is_shorts,
        colors: HashMap::new(),
    });

    Ok(EditProject {
        version: 1,
        name: opts.name.clone(),
        width: None,
        height: None,
        portrait: opts.portrait,
        fps: opts.fps,
        background: "#0b0d12".to_string(),
        sources,
        clips,
        color: ColorGradeSpec {
            lut: Some(lut_name.to_string()),
            lut_intensity: Some(0.85),
            vignette: if is_doc { 0.25 } else { 0.12 },
            grain: if is_doc { 0.025 } else { 0.0 },
            ..ColorGradeSpec::default()
        },
        graphics,
        ayudas: None,
        subtitles,
        audio: AudioProjectSpec {
            voice_chain: VoiceChainSpec::default(),
            sidechain_ducking: true,
            auto_transition_sfx: true,
            music,
            sfx: Vec::new(),
            master_lufs: -14.5,
            music_lufs: -24.5,
            sfx_lufs: -24.0,
            ceiling_dbtp: -1.0,
            master_override: None,
        },
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_srt_into_proportional_word_timings() {
        let srt = "1\n00:00:01,000 --> 00:00:02,500\nHola mundo Rust\n\n2\n00:00:03,000 --> 00:00:04,000\n<i>Edición</i> pro\n";
        let words = parse_srt_or_vtt(srt).unwrap();
        assert_eq!(words.len(), 5);
        assert_eq!(words[0].word, "Hola");
        assert!((words[0].start_sec - 1.0).abs() < 1e-4);
        assert!((words[2].end_sec - 2.5).abs() < 1e-4);
        assert_eq!(words[3].word, "Edición");
        assert_eq!(words[4].word, "pro");
    }
}
