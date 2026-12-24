use anyhow::{bail, Context, Result};
use xrust3d_core::ShotCut;
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotMotionStat {
    pub name: String,
    pub start: u32,
    pub end: u32,
    pub delta: f64,
    pub min_luma: f64,
    pub max_luma: f64,
    pub exact_duplicates: usize,
    #[serde(default)]
    pub dark_flashes: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaThresholds {
    pub min_sec_delta: f64,
    pub min_cuts_per_min: f64,
    pub max_median_shot: f64,
    pub max_hold_shot: f64,
    pub min_avg_luma: f64,
    pub max_avg_luma: f64,
    pub min_avg_std: f64,
    pub max_blown_frames: usize,
    pub check_rhythm: bool,
}

impl Default for QaThresholds {
    fn default() -> Self {
        Self {
            min_sec_delta: 1.8,
            min_cuts_per_min: 34.0,
            max_median_shot: 2.2,
            max_hold_shot: 4.2,
            min_avg_luma: 70.0,
            max_avg_luma: 132.0,
            min_avg_std: 42.0,
            max_blown_frames: 2,
            check_rhythm: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaReport {
    pub video: String,
    pub width: u32,
    pub height: u32,
    pub fps: String,
    pub duration_secs: f64,
    pub avg_sec_delta: f64,
    pub min_sec_delta: f64,
    pub frozen_secs: Vec<(usize, f64)>,
    pub cuts_detected: usize,
    pub cuts_per_min: f64,
    pub median_shot_secs: f64,
    pub max_shot_secs: f64,
    pub avg_luma: f64,
    pub avg_std: f64,
    pub black_frames: usize,
    pub blown_frames: usize,
    pub shot_stats: Vec<ShotMotionStat>,
    pub failures: Vec<String>,
}

/// Parallel JPEG integrity verifier (`FFD8` SOI + `FFD9` EOI + readable file).
pub fn verify_jpeg_sequence(frames_dir: &Path, count: u32) -> Result<()> {
    (0..count).into_par_iter().try_for_each(|i| -> Result<()> {
        let p = frames_dir.join(format!("f{i:04}.jpg"));
        let mut f = File::open(&p)
            .with_context(|| format!("Falta fotograma {}", p.display()))?;
        let len = f.metadata()?.len();
        if len < 4 {
            bail!("JPEG vacío o truncado: {}", p.display());
        }
        let mut head = [0u8; 2];
        f.read_exact(&mut head)?;
        f.seek(SeekFrom::End(-2))?;
        let mut tail = [0u8; 2];
        f.read_exact(&mut tail)?;
        if head != [0xff, 0xd8] || tail != [0xff, 0xd9] {
            bail!("JPEG corrupto (SOI/EOI inválido): {}", p.display());
        }
        Ok(())
    })
}

/// Run the full Studio QA Suite on a rendered MP4 (metadata, 6-FPS motion, cut rhythm,
/// exposure/contrast, optional shot-by-shot motion.json, decoded.jpg contact sheet, and split compare).
pub fn audit_video(
    video: &Path,
    shots: Option<&[ShotCut]>,
    thresholds: &QaThresholds,
    portrait: bool,
) -> Result<QaReport> {
    if !video.is_file() {
        bail!("Video no encontrado: {}", video.display());
    }

    // 1) ffprobe metadata & A/V sync
    let probe_out = Command::new("ffprobe")
        .args(["-v", "error", "-show_format", "-show_streams", "-of", "json"])
        .arg(video)
        .output()
        .context("No se pudo ejecutar ffprobe")?;
    if !probe_out.status.success() {
        bail!("ffprobe falló en {}", video.display());
    }
    let probe: serde_json::Value = serde_json::from_slice(&probe_out.stdout)?;
    let streams = probe["streams"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("ffprobe sin streams"))?;
    let vstream = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .ok_or_else(|| anyhow::anyhow!("Sin stream de video"))?;
    let width = vstream["width"].as_u64().unwrap_or(0) as u32;
    let height = vstream["height"].as_u64().unwrap_or(0) as u32;
    let fps = vstream["r_frame_rate"].as_str().unwrap_or("30/1").to_string();
    let dur: f64 = probe["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);

    let mut failures = Vec::new();

    if let Some(astream) = streams.iter().find(|s| s["codec_type"] == "audio") {
        let adur: f64 = astream["duration"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .unwrap_or(dur);
        if (adur - dur).abs() > 0.08 {
            failures.push(format!(
                "AV_SYNC_DRIFT: video={dur:.3}s audio={adur:.3}s"
            ));
        }
    }

    // 2) 6-FPS Windowed Motion + Exposure/Contrast Gate
    let (sw, sh) = if height > width { (90usize, 160usize) } else { (160usize, 90usize) };
    let raw_out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(video)
        .args([
            "-vf",
            &format!("fps=6,scale={sw}:{sh}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .context("Error decodificando video a 6 FPS")?;
    if !raw_out.status.success() {
        bail!("ffmpeg falló decodificando frames a 6 FPS");
    }
    let raw = raw_out.stdout;
    let fb = sw * sh * 3;
    let nf = raw.len() / fb;
    if nf == 0 {
        bail!("Video sin fotogramas decodificables");
    }

    // Compute per-frame luma & std in parallel via Rayon!
    let frame_stats: Vec<(f64, f64)> = (0..nf)
        .into_par_iter()
        .map(|i| {
            let chunk = &raw[i * fb..(i + 1) * fb];
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let count = (sw * sh) as f64;
            for px in chunk.chunks_exact(3) {
                let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
                sum += l;
                sum_sq += l * l;
            }
            let avg = sum / count;
            let var = (sum_sq / count - avg * avg).max(0.0);
            (avg, var.sqrt())
        })
        .collect();

    let mut black_frames = 0usize;
    let mut blown_frames = 0usize;
    let mut luma_sum = 0.0_f64;
    let mut std_sum = 0.0_f64;
    for &(avg, sd) in &frame_stats {
        luma_sum += avg;
        std_sum += sd;
        if avg < 8.0 {
            black_frames += 1;
        }
        if avg > 228.0 {
            blown_frames += 1;
        }
    }
    let avg_luma = luma_sum / nf as f64;
    let avg_std = std_sum / nf as f64;

    // Frame-to-frame RGB deltas in parallel
    let deltas: Vec<f64> = (1..nf)
        .into_par_iter()
        .map(|i| {
            let c1 = &raw[i * fb..(i + 1) * fb];
            let c0 = &raw[(i - 1) * fb..i * fb];
            let mut acc = 0u64;
            for (&a, &b) in c1.iter().zip(c0.iter()) {
                acc += a.abs_diff(b) as u64;
            }
            acc as f64 / fb as f64
        })
        .collect();

    let mut sec_deltas = Vec::new();
    let total_secs = dur.floor().max(1.0) as usize;
    for s in 0..total_secs {
        let lo = s * 6;
        let hi = ((s + 1) * 6).min(deltas.len());
        if lo < hi {
            let mean = deltas[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
            sec_deltas.push(mean);
        }
    }
    let avg_sec_delta = if sec_deltas.is_empty() {
        0.0
    } else {
        sec_deltas.iter().sum::<f64>() / sec_deltas.len() as f64
    };
    let min_sec_delta = sec_deltas.iter().copied().fold(f64::INFINITY, f64::min);
    let min_sec_delta = if min_sec_delta.is_finite() {
        min_sec_delta
    } else {
        0.0
    };
    let frozen_secs: Vec<(usize, f64)> = sec_deltas
        .iter()
        .enumerate()
        .filter(|(_, &d)| d < thresholds.min_sec_delta)
        .map(|(i, &d)| (i, round2(d)))
        .collect();
    if !frozen_secs.is_empty() {
        failures.push(format!(
            "FROZEN_SECONDS: {:?} (< {:.1} delta @ 6fps)",
            frozen_secs, thresholds.min_sec_delta
        ));
    }

    // 3) Cut Rhythm Gate
    let sc_out = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(video)
        .args([
            "-vf",
            "select='gt(scene,0.28)',showinfo",
            "-f",
            "null",
            "-",
        ])
        .output()
        .context("Error ejecutando detección de cortes")?;
    let stderr_txt = String::from_utf8_lossy(&sc_out.stderr);
    static RE_PTS: OnceLock<Regex> = OnceLock::new();
    let re_pts = RE_PTS.get_or_init(|| Regex::new(r"pts_time:(\d+\.?\d*)").unwrap());
    let mut dedup: Vec<f64> = Vec::new();
    for cap in re_pts.captures_iter(&stderr_txt) {
        if let Ok(ct) = cap[1].parse::<f64>() {
            if dedup.last().map(|&prev| ct - prev >= 0.25).unwrap_or(true) {
                dedup.push(ct);
            }
        }
    }
    let mut pts = Vec::with_capacity(dedup.len() + 2);
    pts.push(0.0);
    pts.extend_from_slice(&dedup);
    pts.push(dur);
    let mut shot_durs: Vec<f64> = pts.windows(2).map(|w| (w[1] - w[0]).max(0.0)).collect();
    shot_durs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_shot = shot_durs.get(shot_durs.len() / 2).copied().unwrap_or(dur);
    let max_shot = shot_durs.last().copied().unwrap_or(dur);
    let cuts_per_min = (dedup.len() as f64) * (60.0 / dur.max(1.0));

    if thresholds.check_rhythm {
        if cuts_per_min < thresholds.min_cuts_per_min {
            failures.push(format!(
                "LOW_CUT_RATE: {cuts_per_min:.1}/min < {:.1}",
                thresholds.min_cuts_per_min
            ));
        }
        if median_shot > thresholds.max_median_shot {
            failures.push(format!(
                "HIGH_MEDIAN_SHOT: {median_shot:.2}s > {:.2}s",
                thresholds.max_median_shot
            ));
        }
        if max_shot > thresholds.max_hold_shot {
            failures.push(format!(
                "LONG_HOLD_SHOT: {max_shot:.2}s > {:.2}s",
                thresholds.max_hold_shot
            ));
        }
    }

    if avg_luma < thresholds.min_avg_luma || avg_luma > thresholds.max_avg_luma {
        failures.push(format!(
            "LUMA_OUT_OF_RANGE: {avg_luma:.1} not in [{:.0}, {:.0}]",
            thresholds.min_avg_luma, thresholds.max_avg_luma
        ));
    }
    if avg_std < thresholds.min_avg_std {
        failures.push(format!(
            "FLAT_CONTRAST: avgStd={avg_std:.1} < {:.1}",
            thresholds.min_avg_std
        ));
    }
    if black_frames > 0 || blown_frames > thresholds.max_blown_frames {
        failures.push(format!(
            "BAD_FRAMES: black={black_frames} blown={blown_frames}"
        ));
    }

    // 4) Optional per-shot full-frame-rate motion pass (excluding bottom caption band)
    let shot_stats = if let Some(cut_list) = shots {
        analyze_shots_motion(video, cut_list, portrait)?
    } else {
        Vec::new()
    };

    let flashes: Vec<_> = shot_stats.iter().flat_map(|s| &s.dark_flashes).collect();
    if !flashes.is_empty() {
        failures.push(format!("TRANSIENT_DARK_BLOCK: {flashes:?}"));
    }
    Ok(QaReport {
        video: video.display().to_string(),
        width,
        height,
        fps,
        duration_secs: round2(dur),
        avg_sec_delta: round2(avg_sec_delta),
        min_sec_delta: round2(min_sec_delta),
        frozen_secs,
        cuts_detected: dedup.len(),
        cuts_per_min: round2(cuts_per_min),
        median_shot_secs: round2(median_shot),
        max_shot_secs: round2(max_shot),
        avg_luma: round2(avg_luma),
        avg_std: round2(avg_std),
        black_frames,
        blown_frames,
        shot_stats,
        failures,
    })
}

// A transient square from a corrupt bloom neighborhood covers about 16x16
// samples at this resolution. Require both adjacent frames to be brighter.
fn dark_flash(before: &[u8], mid: &[u8], after: &[u8], w: usize) -> bool {
    for y in (0..=mid.len() / w - 10).step_by(4) {
        for x in (0..=w - 10).step_by(4) {
            let i = y * w + x;
            if mid[i] > 18 || mid[i + 9 * w + 9] > 18 { continue; }
            let mut hits = 0;
            for row in 0..10 {
                for j in i + row*w..i + row*w + 10 {
                    if mid[j] <= 18 && before[j].min(after[j]) >= 40 { hits += 1; }
                }
            }
            if hits >= 88 { return true; }
        }
    }
    false
}

#[test]
fn transient_block_requires_bright_neighbors() {
    let bright = vec![80; 72 * 96];
    let mut block = bright.clone();
    for row in 24..40 { block[row * 72 + 8..row * 72 + 24].fill(10); }
    assert!(dark_flash(&bright, &block, &bright, 72));
    assert!(!dark_flash(&block, &block, &bright, 72));
    assert!(!dark_flash(&bright, &bright, &bright, 72));
}

fn analyze_shots_motion(
    video: &Path,
    shots: &[ShotCut],
    portrait: bool,
) -> Result<Vec<ShotMotionStat>> {
    let (rw, rh, ch) = if portrait {
        (72usize, 128usize, 96usize)
    } else {
        (128usize, 72usize, 56usize)
    };
    let frame_bytes = rw * ch;
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(video)
        .args([
            "-vf",
            &format!("scale={rw}:{rh},crop={rw}:{ch}:0:0"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context("No se pudo iniciar ffmpeg para análisis por plano")?;

    let mut stdout = child.stdout.take().unwrap();
    let mut stats = Vec::with_capacity(shots.len());
    let mut cur = vec![0u8; frame_bytes];
    let mut prev = vec![0u8; frame_bytes];
    let mut older = vec![0u8; frame_bytes];

    for shot in shots {
        let mut has_prev = false;
        let mut diff_sum = 0.0_f64;
        let mut diff_cnt = 0usize;
        let mut min_luma = f64::INFINITY;
        let mut max_luma = f64::NEG_INFINITY;
        let mut exact_duplicates = 0usize;
        let mut dark_flashes = Vec::new();

        for f in shot.start..shot.end {
            stdout
                .read_exact(&mut cur)
                .with_context(|| format!("No se pudo decodificar el cuadro {f}"))?;
            let luma = cur.iter().map(|&b| b as f64).sum::<f64>() / frame_bytes as f64;
            if !(8.0..=248.0).contains(&luma) {
                let _ = child.kill();
                bail!("Exposición anómala en cuadro {f} ({luma:.1})");
            }
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
            if has_prev {
                let d_sum: u64 = cur
                    .iter()
                    .zip(&prev)
                    .map(|(&a, &b)| a.abs_diff(b) as u64)
                    .sum();
                if d_sum == 0 {
                    exact_duplicates += 1;
                }
                diff_sum += d_sum as f64 / frame_bytes as f64;
                diff_cnt += 1;
            }
            if diff_cnt >= 2 && dark_flash(&older, &prev, &cur, rw) {
                dark_flashes.push(f - 1);
            }
            std::mem::swap(&mut older, &mut prev);
            std::mem::swap(&mut cur, &mut prev);
            has_prev = true;
        }

        stats.push(ShotMotionStat {
            name: shot.name.clone(),
            start: shot.start,
            end: shot.end,
            delta: round2(diff_sum / diff_cnt.max(1) as f64),
            min_luma: round2(min_luma),
            max_luma: round2(max_luma),
            exact_duplicates,
            dark_flashes,
        });
    }

    // Drain any trailing byte and check ffmpeg status
    let mut extra = [0u8; 1];
    let has_extra = stdout.read(&mut extra).unwrap_or(0) > 0;
    if has_extra { let _ = child.kill(); }
    let status = child.wait()?;
    if has_extra || !status.success() {
        bail!("Duración o codificación de video no coincide con cuts.json");
    }

    Ok(stats)
}

/// Generate a 3-frames-per-shot contact sheet (`start | mid | end`) from either a JPEG folder or an MP4.
pub fn make_contact_sheet(
    frames_dir: &Path,
    shots: &[ShotCut],
    output_jpg: &Path,
    mp4: Option<&Path>,
    portrait: bool,
) -> Result<()> {
    let indices: Vec<u32> = shots
        .iter()
        .flat_map(|s| [s.start, (s.start + s.end) / 2, s.end.saturating_sub(1)])
        .collect();

    let tile_sz = if portrait { "180:320" } else { "320:180" };
    let per_col = if portrait { 16usize } else { 64usize };
    let groups = 1 + shots.len().saturating_sub(1) / per_col;
    let rows = shots.len().div_ceil(groups);

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y"]);

    let select = if let Some(video) = mp4 {
        cmd.arg("-i").arg(video);
        format!("select='{}',", balanced_select_expr(&indices))
    } else {
        let listing = frames_dir
            .parent()
            .unwrap_or(frames_dir)
            .join("board.ffconcat");
        let folder_name = frames_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(".");
        let mut txt = String::new();
        for f in &indices {
            txt.push_str(&format!("file '{folder_name}/f{f:04}.jpg'\n"));
        }
        std::fs::write(&listing, txt)?;
        cmd.args(["-f", "concat", "-safe", "0", "-i"]).arg(&listing);
        String::new()
    };

    let vf = format!(
        "{select}scale={tile_sz},tile={}x{rows}:padding=3:color=0x13121d",
        groups * 3
    );
    let status = cmd
        .args(["-vf", &vf, "-frames:v", "1", "-q:v", "2"])
        .arg(output_jpg)
        .status()
        .context("Error ejecutando ffmpeg para contact sheet")?;
    if !status.success() {
        bail!("Falló la generación del contact sheet {}", output_jpg.display());
    }
    Ok(())
}

/// Generate a side-by-side comparison MP4 against a reference clip (e.g. `parte_01.mp4`).
pub fn make_split_compare(
    video: &Path,
    reference: &Path,
    output: &Path,
    left_label: &str,
    right_label: &str,
) -> Result<()> {
    let get_dur = |p: &Path| -> Result<f64> {
        let out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=duration",
                "-of",
                "json",
            ])
            .arg(p)
            .output()?;
        let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        Ok(v["streams"][0]["duration"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20.0))
    };
    let duration = get_dur(reference)?.min(get_dur(video)?);

    let view = |i: usize, label: &str| {
        let color = if i == 0 { "0xe1e6f4" } else { "0x6ef3cb" };
        format!(
            "[{i}:v]setpts=PTS-STARTPTS,fps=30,scale=960:540:force_original_aspect_ratio=decrease,\
pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,pad=960:608:0:68:color=0x11151e,\
drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':fontsize=26:text='{label}':fontcolor={color}:x=(w-tw)/2:y=22[v{i}]"
        )
    };
    let graph = format!(
        "{};{};[v0][v1]hstack=inputs=2,drawbox=x=959:y=0:w=2:h=ih:c=0x11151e:t=fill[v]",
        view(0, left_label),
        view(1, right_label)
    );

    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(reference)
        .arg("-i")
        .arg(video)
        .args([
            "-filter_complex",
            &graph,
            "-map",
            "[v]",
            "-map",
            "1:a:0",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-t",
            &format!("{duration:.4}"),
            "-movflags",
            "+faststart",
        ])
        .arg(output)
        .status()?;
    if !status.success() {
        bail!("Falló la comparativa split {}", output.display());
    }
    Ok(())
}

fn balanced_select_expr(vals: &[u32]) -> String {
    if vals.len() <= 16 {
        return vals
            .iter()
            .map(|f| format!("eq(n,{f})"))
            .collect::<Vec<_>>()
            .join("+");
    }
    let mid = vals.len() / 2;
    format!(
        "({})+({})",
        balanced_select_expr(&vals[..mid]),
        balanced_select_expr(&vals[mid..])
    )
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioSyncReport {
    pub words_checked: usize,
    pub voiced_words_pct: f64,
    pub silent_words: usize,
    pub passed: bool,
}

/// Pure-Rust audio-to-subtitle alignment audit: reads the WAV waveform directly,
/// measures per-frame RMS energy, and verifies that subtitled words fall on active audio
/// (catches 0.5s–2.0s subtitle drift like mismatched `events.json` vs `sync.json`).
pub fn audit_audio_subtitle_sync(
    wav_path: &Path,
    words: &[xrust3d_core::WordTiming],
    fps: u32,
) -> Result<AudioSyncReport> {
    if words.is_empty() {
        return Ok(AudioSyncReport {
            words_checked: 0,
            voiced_words_pct: 100.0,
            silent_words: 0,
            passed: true,
        });
    }
    let mut reader = hound::WavReader::open(wav_path)
        .with_context(|| format!("No se pudo abrir WAV {}", wav_path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    let sr = spec.sample_rate as usize;
    let spf = (sr / fps.max(1) as usize).max(1);

    let mono: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = ((1i64 << (spec.bits_per_sample - 1)) as f32).max(1.0);
            let samples: Vec<i32> = reader.samples::<i32>().filter_map(Result::ok).collect();
            samples
                .chunks(ch)
                .map(|frame| frame.iter().map(|&s| s as f32 / max_val).sum::<f32>() / ch as f32)
                .collect()
        }
        hound::SampleFormat::Float => {
            let samples: Vec<f32> = reader.samples::<f32>().filter_map(Result::ok).collect();
            samples
                .chunks(ch)
                .map(|frame| frame.iter().sum::<f32>() / ch as f32)
                .collect()
        }
    };

    let n_frames = mono.len() / spf;
    let mut frame_rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let sl = &mono[f * spf..(f + 1) * spf];
        let sq: f32 = sl.iter().map(|&x| x * x).sum();
        frame_rms.push((sq / sl.len() as f32).sqrt());
    }

    let mut sorted = frame_rms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p75 = sorted
        .get((sorted.len() * 3) / 4)
        .copied()
        .unwrap_or(0.02);
    let voice_thresh = (p75 * 0.14).max(0.004);

    let mut silent_words = 0usize;
    for w in words {
        let lo = (w.start_frame as usize).min(n_frames.saturating_sub(1));
        let hi = (w.end_frame as usize).min(n_frames).max(lo + 1);
        let peak_rms = frame_rms[lo..hi.min(n_frames)]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        if peak_rms < voice_thresh {
            silent_words += 1;
        }
    }

    let voiced_pct = ((words.len() - silent_words) as f64 / words.len() as f64) * 100.0;
    Ok(AudioSyncReport {
        words_checked: words.len(),
        voiced_words_pct: round2(voiced_pct),
        silent_words,
        passed: voiced_pct >= 88.0,
    })
}
