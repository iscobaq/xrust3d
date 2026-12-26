use crate::schema::{AudioProjectSpec, VoiceChainSpec};
use crate::timeline::{resolve_asset_path, CompiledEdit, ResolvedSource};
use anyhow::{bail, Context, Result};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;
use xrust3d_audio::loudness::{apply_limiter, measure_loudness, sidechain_duck};
use xrust3d_audio::synth::{Rng, StereoBus, SAMPLE_RATE};
use xrust3d_audio::write_wav_24bit;

pub const BUILTIN_SFX: &[(&str, &str)] = &[
    ("whoosh", "Smooth stereo air whoosh for whip/slide transitions (0.38s)"),
    ("whoosh_fast", "Snappy short whoosh for rapid cuts (0.22s)"),
    ("swoosh", "Bright filtered sweep for zoom pushes & flashes (0.32s)"),
    ("pop", "Crisp editorial UI bubble pop for lower thirds & badges (0.09s)"),
    ("riser", "Building filtered tension swell (0.90s)"),
    ("boom", "Deep cinematic sub impact hit (0.65s)"),
    ("chime", "Warm studio harmonic chime for stats/callouts (0.55s)"),
    ("tick", "Sharp micro-tick for counters & highlights (0.04s)"),
    ("shutter", "Crisp double camera shutter click (0.14s)"),
];

pub fn is_builtin_sfx(name: &str) -> bool {
    let k = name.trim().to_ascii_lowercase();
    BUILTIN_SFX.iter().any(|(n, _)| *n == k)
}

#[derive(Debug, Clone)]
pub struct EditAudioReport {
    pub wav_path: PathBuf,
    pub duration_secs: f64,
    pub master_lufs: f64,
    pub peak_db: f64,
    pub clip_audio_count: usize,
    pub sfx_count: usize,
    pub music_count: usize,
}

/// Mix all clip audio (with J/L-cuts, pitch-preserving speed, micro-crossfades, vocal chain),
/// music tracks (with voice-driven sidechain ducking), and explicit + auto-transition SFX
/// into a broadcast-mastered 48 kHz 24-bit WAV!
pub fn render_edit_audio(
    edit: &CompiledEdit,
    out_wav: &Path,
    studio_root: Option<&Path>,
) -> Result<EditAudioReport> {
    let audio_cfg: &AudioProjectSpec = &edit.project.audio;

    // Optional external master audio override
    if let Some(override_path) = &audio_cfg.master_override {
        let src = resolve_asset_path(override_path, &edit.base_dir, studio_root);
        let stereo = decode_stereo_segment(&src, 0.0, Some(edit.duration_secs), 1.0, None, false)?;
        let mut master = StereoBus::new(edit.duration_secs, SAMPLE_RATE);
        master.place_stereo(0.0, &stereo, 1.0);
        if let Some(parent) = out_wav.parent() {
            std::fs::create_dir_all(parent)?;
        }
        write_wav_24bit(out_wav, &master)?;
        let m = measure_loudness(&master);
        return Ok(EditAudioReport {
            wav_path: out_wav.to_path_buf(),
            duration_secs: edit.duration_secs,
            master_lufs: round2(m.integrated_lufs),
            peak_db: round2(m.sample_peak_db),
            clip_audio_count: 1,
            sfx_count: 0,
            music_count: 0,
        });
    }

    let mut voice = StereoBus::new(edit.duration_secs, SAMPLE_RATE);
    let mut music = StereoBus::new(edit.duration_secs, SAMPLE_RATE);
    let mut sfx = StereoBus::new(edit.duration_secs, SAMPLE_RATE);
    let mut rng = Rng::new(7919);

    let mut clip_audio_count = 0usize;
    let voice_filter = build_voice_chain_filter(&audio_cfg.voice_chain);

    // 1) Extract embedded audio from each timeline clip (with J-cuts, L-cuts, speed & click-free fades!)
    for clip in &edit.clips {
        if clip.audio_volume <= 1e-4 {
            continue;
        }
        let ResolvedSource::Video { path, info, .. } = &edit.sources[&clip.source_key] else {
            continue;
        };
        if !info.has_audio {
            continue;
        }

        // J-cut starts audio earlier (clamped to clip source start >= 0 and timeline >= 0)
        let max_j_src = clip.trim_start / clip.speed;
        let actual_j = clip.j_cut.min(max_j_src).min(clip.start_sec);
        let src_start = (clip.trim_start - actual_j * clip.speed).max(0.0);

        // L-cut extends audio past video cut (clamped to source natural duration)
        let max_src_after = (info.duration_secs - (clip.trim_start + clip.source_duration)).max(0.0);
        let actual_l = clip.l_cut.min(max_src_after / clip.speed);
        let src_dur = (clip.source_duration + (actual_j + actual_l) * clip.speed)
            .min((info.duration_secs - src_start).max(0.02));
        let tl_start = (clip.start_sec - actual_j).max(0.0);

        let is_voice = matches!(clip.audio_bus.as_str(), "voice" | "spoken" | "locucion");
        let af = if is_voice {
            voice_filter.as_deref()
        } else {
            None
        };

        let mut samples =
            decode_stereo_segment(path, src_start, Some(src_dur), clip.speed, af, false)?;
        if samples.is_empty() {
            continue;
        }

        let fade_in = clip.audio_fade.max(if actual_j > 0.05 { 0.04 } else { 0.015 });
        let fade_out = clip.audio_fade.max(if actual_l > 0.05 { 0.04 } else { 0.015 });
        apply_cosine_fades_stereo(&mut samples, SAMPLE_RATE, fade_in, fade_out);

        let bus = match clip.audio_bus.as_str() {
            "music" | "musica" => &mut music,
            "sfx" | "efectos" => &mut sfx,
            _ => &mut voice,
        };
        bus.place_stereo(tl_start, &samples, clip.audio_volume);
        clip_audio_count += 1;
    }

    // 2) Mix music tracks
    let mut music_count = 0usize;
    for m in &audio_cfg.music {
        let p = resolve_asset_path(&m.path, &edit.base_dir, studio_root);
        let dur = m
            .duration
            .unwrap_or_else(|| (edit.duration_secs - m.at).max(0.1));
        let mut samples =
            decode_stereo_segment(&p, m.trim_start, Some(dur), 1.0, None, m.loop_to_end)?;
        if samples.is_empty() {
            continue;
        }
        apply_cosine_fades_stereo(&mut samples, SAMPLE_RATE, m.fade_in, m.fade_out);
        music.place_stereo(m.at, &samples, m.volume);
        music_count += 1;
    }

    // 3) Explicit SFX cues (external audio OR built-in synthesized pro SFX!)
    let mut sfx_count = 0usize;
    for cue in &audio_cfg.sfx {
        if is_builtin_sfx(&cue.sound) {
            let sig = synth_builtin_sfx(&cue.sound, cue.duration, SAMPLE_RATE, &mut rng);
            sfx.place_mono(cue.at, &sig, cue.volume, cue.pan);
            sfx_count += 1;
        } else {
            let p = resolve_asset_path(&cue.sound, &edit.base_dir, studio_root);
            let mut samples = decode_stereo_segment(&p, 0.0, cue.duration, 1.0, None, false)?;
            apply_cosine_fades_stereo(&mut samples, SAMPLE_RATE, 0.005, 0.025);
            if cue.pan != 0.0 {
                let pan = cue.pan.clamp(-1.0, 1.0) as f32;
                for lr in samples.chunks_exact_mut(2) {
                    lr[0] *= (1.0 - pan).min(1.0);
                    lr[1] *= (1.0 + pan).min(1.0);
                }
            }
            sfx.place_stereo(cue.at, &samples, cue.volume);
            sfx_count += 1;
        }
    }

    // 4) Automatic subtle SFX on transitions & graphic reveals (when enabled)
    if audio_cfg.auto_transition_sfx {
        for clip in &edit.clips {
            if let Some(tr) = &clip.transition_in {
                let (preset, vol) = match tr.kind.as_str() {
                    "whip_left" | "whip_right" | "whip_up" | "whip_down" => ("whoosh_fast", 0.34),
                    "zoom_push" | "zoom_pull" => ("swoosh", 0.30),
                    "flash" => ("shutter", 0.28),
                    "slide_left" | "slide_right" | "slide_up" | "slide_down" => ("whoosh", 0.26),
                    _ => continue,
                };
                let sig = synth_builtin_sfx(preset, Some(tr.duration_secs.max(0.18)), SAMPLE_RATE, &mut rng);
                sfx.place_mono(clip.start_sec, &sig, vol, 0.0);
                sfx_count += 1;
            }
            if clip.track > 0 && clip.transform.enter.as_deref() == Some("pop") {
                let sig = synth_builtin_sfx("pop", None, SAMPLE_RATE, &mut rng);
                sfx.place_mono(clip.start_sec, &sig, 0.24, 0.0);
                sfx_count += 1;
            }
        }
        for g in &edit.graphics {
            if matches!(g.kind.as_str(), "lower_third" | "callout" | "badge") {
                let sig = synth_builtin_sfx("pop", None, SAMPLE_RATE, &mut rng);
                sfx.place_mono(g.start_sec, &sig, 0.20, 0.0);
                sfx_count += 1;
            }
        }
    }

    // 5) Relative bus leveling + smooth voice-driven sidechain ducking on music!
    let has_voice = voice.peak() > 1e-4;
    if has_voice {
        level_bus(&mut voice, audio_cfg.master_lufs + 0.1);
    }
    if music.peak() > 1e-4 {
        let target_m = if has_voice {
            audio_cfg.music_lufs
        } else {
            audio_cfg.master_lufs - 1.0
        };
        level_bus(&mut music, target_m);
        if audio_cfg.sidechain_ducking && has_voice {
            sidechain_duck(&mut music, &voice, 0.048, 2.8, 8.0, 180.0);
        }
    }
    if sfx.peak() > 1e-4 {
        level_bus(&mut sfx, audio_cfg.sfx_lufs);
    }

    // 6) Sum buses -> Master broadcast LUFS + -1.0 dBTP true-peak limiter + clean outro fade
    let mut master = StereoBus::new(edit.duration_secs, SAMPLE_RATE);
    for i in 0..master.len() {
        master.left[i] = voice.left[i] + music.left[i] + sfx.left[i];
        master.right[i] = voice.right[i] + music.right[i] + sfx.right[i];
    }

    if master.peak() > 1e-5 {
        let safe_ceiling = audio_cfg.ceiling_dbtp - 0.35;
        for _ in 0..2 {
            level_bus(&mut master, audio_cfg.master_lufs);
            apply_limiter(&mut master, safe_ceiling, 65.0);
        }
    }

    let fade_samples = ((SAMPLE_RATE as f64) * 0.06).round() as usize;
    let total = master.len();
    for j in 0..fade_samples.min(total) {
        let idx = total - 1 - j;
        let g = (j as f32) / (fade_samples as f32);
        master.left[idx] *= g;
        master.right[idx] *= g;
    }

    if let Some(parent) = out_wav.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_wav_24bit(out_wav, &master)?;
    let metrics = measure_loudness(&master);

    Ok(EditAudioReport {
        wav_path: out_wav.to_path_buf(),
        duration_secs: edit.duration_secs,
        master_lufs: round2(metrics.integrated_lufs),
        peak_db: round2(metrics.sample_peak_db),
        clip_audio_count,
        sfx_count,
        music_count,
    })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn level_bus(bus: &mut StereoBus, target_lufs: f64) {
    if bus.peak() < 1e-5 {
        return;
    }
    let m = measure_loudness(bus);
    if m.integrated_lufs > -68.0 {
        let diff = (target_lufs - m.integrated_lufs).clamp(-24.0, 24.0);
        bus.apply_gain(10.0_f64.powf(diff / 20.0) as f32);
    }
}

fn build_voice_chain_filter(vc: &VoiceChainSpec) -> Option<String> {
    if !vc.enabled {
        return None;
    }
    Some(format!(
        "highpass=f={:.1},equalizer=f=180:t=q:w=1.2:g={:.1},equalizer=f=3200:t=q:w=1.4:g={:.1},acompressor=threshold=-18dB:ratio={:.2}:attack=8:release=115:makeup=2",
        vc.highpass_hz.clamp(20.0, 300.0),
        vc.warmth_db.clamp(-6.0, 6.0),
        vc.presence_db.clamp(-6.0, 6.0),
        vc.comp_ratio.clamp(1.0, 8.0),
    ))
}

/// Build pitch-preserving FFmpeg `atempo` chain for any clip speed (`0.05..16.0`).
fn build_atempo_chain(speed: f64) -> String {
    let mut parts = Vec::new();
    let mut rem = speed.clamp(0.05, 16.0);
    while rem > 2.0 {
        parts.push("atempo=2.0".to_string());
        rem /= 2.0;
    }
    while rem < 0.5 {
        parts.push("atempo=0.5".to_string());
        rem /= 0.5;
    }
    parts.push(format!("atempo={rem:.6}"));
    parts.join(",")
}

fn decode_stereo_segment(
    path: &Path,
    start: f64,
    duration: Option<f64>,
    speed: f64,
    extra_filter: Option<&str>,
    loop_stream: bool,
) -> Result<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if loop_stream {
        cmd.args(["-stream_loop", "-1"]);
    }
    if start > 0.001 && !loop_stream {
        cmd.args(["-ss", &format!("{start:.6}")]);
    }
    cmd.arg("-i").arg(path);

    let mut filters = Vec::new();
    // A looped stream cannot seek its input: the start is trimmed here, together with the end.
    let from = if loop_stream { start.max(0.0) } else { 0.0 };
    if let Some(d) = duration {
        filters.push(format!("atrim={from:.6}:{:.6},asetpts=PTS-STARTPTS", from + d));
    }
    if (speed - 1.0).abs() > 1e-4 {
        filters.push(build_atempo_chain(speed));
    }
    if let Some(ef) = extra_filter {
        if !ef.trim().is_empty() {
            filters.push(ef.to_string());
        }
    }
    filters.push(format!("aresample={SAMPLE_RATE}"));
    cmd.args(["-vn", "-af", &filters.join(",")]);
    if loop_stream {
        if let Some(d) = duration {
            cmd.args(["-t", &format!("{d:.6}")]);
        }
    }
    cmd.args(["-ac", "2", "-ar", &SAMPLE_RATE.to_string(), "-f", "f32le", "pipe:1"]);

    let out = cmd
        .output()
        .with_context(|| format!("Error decodificando audio de {}", path.display()))?;
    if !out.status.success() {
        bail!("FFmpeg falló decodificando audio de {}", path.display());
    }
    let mut samples = Vec::with_capacity(out.stdout.len() / 4);
    for ch in out.stdout.chunks_exact(4) {
        samples.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(samples)
}

/// Smooth raised-cosine fade-in / fade-out on interleaved stereo samples (zero clicks at cuts!).
fn apply_cosine_fades_stereo(samples: &mut [f32], sr: u32, fade_in: f64, fade_out: f64) {
    let frames = samples.len() / 2;
    if frames == 0 {
        return;
    }
    let fi = ((fade_in * sr as f64).round() as usize).min(frames / 2);
    let fo = ((fade_out * sr as f64).round() as usize).min(frames / 2);
    for f in 0..fi {
        let u = f as f64 / fi.max(1) as f64;
        let g = (0.5 - 0.5 * (u * std::f64::consts::PI).cos()) as f32;
        samples[f * 2] *= g;
        samples[f * 2 + 1] *= g;
    }
    for j in 0..fo {
        let f = frames - 1 - j;
        let u = j as f64 / fo.max(1) as f64;
        let g = (0.5 - 0.5 * (u * std::f64::consts::PI).cos()) as f32;
        samples[f * 2] *= g;
        samples[f * 2 + 1] *= g;
    }
}

/// Procedural broadcast SFX synthesizer (whooshes, pops, risers, booms, chimes, ticks, shutters).
pub fn synth_builtin_sfx(
    name: &str,
    dur_override: Option<f64>,
    sr: u32,
    rng: &mut Rng,
) -> Vec<f32> {
    let key = name.trim().to_ascii_lowercase();
    let default_dur = match key.as_str() {
        "whoosh" => 0.38,
        "whoosh_fast" => 0.22,
        "swoosh" => 0.32,
        "pop" => 0.09,
        "riser" => 0.90,
        "boom" => 0.65,
        "chime" => 0.55,
        "tick" => 0.04,
        "shutter" => 0.14,
        _ => 0.25,
    };
    let dur = dur_override.unwrap_or(default_dur).clamp(0.02, 4.0);
    let n = (dur * sr as f64).round() as usize;
    let mut out = vec![0.0_f32; n];
    let sr_f = sr as f64;

    match key.as_str() {
        "whoosh" | "whoosh_fast" | "swoosh" => {
            // Swept resonant low-pass + high-pass shaped air whoosh
            let mut lp = 0.0_f64;
            let mut hp = 0.0_f64;
            let mut prev = 0.0_f64;
            let peak_f = if key == "swoosh" { 2600.0 } else { 1450.0 };
            for (i, slot) in out.iter_mut().enumerate() {
                let u = i as f64 / n.max(1) as f64;
                let env = (u * std::f64::consts::PI).sin().powf(1.35);
                let noise = rng.next_signed();
                let cutoff = 180.0 + peak_f * (u * std::f64::consts::PI).sin().powf(1.6);
                let alpha = (TAU * cutoff / sr_f).clamp(0.01, 0.85);
                lp += alpha * (noise - lp);
                hp = 0.96 * (hp + lp - prev);
                prev = lp;
                let sub = (TAU * (90.0 + 70.0 * env) * (i as f64 / sr_f)).sin() * 0.22;
                *slot = ((hp * 1.45 + sub) * env * 0.85) as f32;
            }
        }
        "pop" => {
            let mut phase = 0.0_f64;
            for (i, slot) in out.iter_mut().enumerate() {
                let u = i as f64 / n.max(1) as f64;
                let env = (1.0 - u).powf(2.2) * (u * 20.0).min(1.0);
                let freq = 340.0 + 620.0 * u.powf(0.65);
                phase += TAU * freq / sr_f;
                *slot = (phase.sin() * env * 0.82) as f32;
            }
        }
        "riser" => {
            let mut lp = 0.0_f64;
            let mut phase = 0.0_f64;
            for (i, slot) in out.iter_mut().enumerate() {
                let u = i as f64 / n.max(1) as f64;
                let env = u.powf(1.9) * ((1.0 - u) * 28.0).min(1.0);
                let noise = rng.next_signed();
                let cutoff = 220.0 + 4200.0 * u * u;
                let alpha = (TAU * cutoff / sr_f).clamp(0.01, 0.85);
                lp += alpha * (noise - lp);
                phase += TAU * (110.0 + 520.0 * u * u) / sr_f;
                *slot = ((lp * 0.7 + phase.sin() * 0.35) * env * 0.8) as f32;
            }
        }
        "boom" => {
            let mut phase = 0.0_f64;
            let mut lp = 0.0_f64;
            for (i, slot) in out.iter_mut().enumerate() {
                let t = i as f64 / sr_f;
                let u = i as f64 / n.max(1) as f64;
                let freq = 34.0 + 78.0 * (-t * 14.0).exp();
                phase += TAU * freq / sr_f;
                let sub_env = (-t * 4.8).exp() * (t * 250.0).min(1.0);
                let hit_env = (-t * 32.0).exp();
                lp += 0.14 * (rng.next_signed() - lp);
                let sig = phase.sin() * sub_env * 0.9 + lp * hit_env * 0.65;
                *slot = (sig * (1.0 - u.powi(6))).tanh() as f32 * 0.88;
            }
        }
        "chime" => {
            let freqs = [523.25_f64, 783.99, 1318.51];
            let amps = [0.50, 0.32, 0.18];
            for (i, slot) in out.iter_mut().enumerate() {
                let t = i as f64 / sr_f;
                let env = (-t * 6.5).exp() * (t * 220.0).min(1.0);
                let mut v = 0.0;
                for (&f, &a) in freqs.iter().zip(&amps) {
                    v += (TAU * f * t).sin() * a;
                }
                *slot = (v * env * 0.78) as f32;
            }
        }
        "tick" => {
            for (i, slot) in out.iter_mut().enumerate() {
                let t = i as f64 / sr_f;
                let env = (-t * 120.0).exp();
                let sig = (TAU * 1850.0 * t).sin() * 0.65 + rng.next_signed() * 0.35;
                *slot = (sig * env * 0.8) as f32;
            }
        }
        "shutter" => {
            let mut lp = 0.0_f64;
            for (i, slot) in out.iter_mut().enumerate() {
                let t = i as f64 / sr_f;
                let e1 = (-t * 110.0).exp();
                let e2 = if t > 0.045 { (-(t - 0.045) * 140.0).exp() * 0.75 } else { 0.0 };
                lp += 0.35 * (rng.next_signed() - lp);
                *slot = (lp * (e1 + e2) * 0.85) as f32;
            }
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_sfx_synthesize_finite_audio() {
        let mut rng = Rng::new(42);
        for &(name, _) in BUILTIN_SFX {
            let sig = synth_builtin_sfx(name, None, SAMPLE_RATE, &mut rng);
            assert!(!sig.is_empty(), "{name} empty");
            let pk = sig.iter().fold(0.0_f32, |a, &x| a.max(x.abs()));
            assert!(pk > 0.05 && pk <= 1.05, "{name} bad peak {pk}");
        }
    }

    #[test]
    fn atempo_chain_handles_extreme_speeds() {
        assert_eq!(build_atempo_chain(4.0), "atempo=2.0,atempo=2.000000");
        assert_eq!(build_atempo_chain(0.25), "atempo=0.5,atempo=0.500000");
        assert_eq!(build_atempo_chain(0.1), "atempo=0.5,atempo=0.5,atempo=0.5,atempo=0.800000");
    }
}
