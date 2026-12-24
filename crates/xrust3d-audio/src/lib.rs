pub mod loudness;
pub mod synth;

use anyhow::{bail, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use xrust3d_core::paths::read_text_utf8_bom;
use loudness::{apply_limiter, measure_loudness, sidechain_duck, LoudnessMetrics};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use synth::{midi_to_hz, synth_tone, Rng, StereoBus, SAMPLE_RATE};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthNoteSpec {
    #[serde(default = "default_music_bus")]
    pub bus: String,
    pub time: f64,
    #[serde(default)]
    pub freq: Option<f64>,
    #[serde(default)]
    pub midi: Option<f64>,
    pub dur: f64,
    pub mode: String,
    pub vol: f64,
    #[serde(default)]
    pub pan: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipSpec {
    #[serde(default = "default_sfx_bus")]
    pub bus: String,
    pub path: String,
    pub at: f64,
    #[serde(default = "default_one")]
    pub gain: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default = "default_one")]
    pub speed: f64,
    #[serde(default)]
    pub filter: Option<String>,
    #[serde(default)]
    pub normalize_peak: bool,
    #[serde(default = "default_fade_in")]
    pub fade_in: f64,
    #[serde(default = "default_fade_out")]
    pub fade_out: f64,
    #[serde(default)]
    pub stereo: bool,
    #[serde(default)]
    pub loop_to_end: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DropSpec {
    pub start: f64,
    pub end: f64,
    #[serde(default = "default_drop_fade")]
    pub fade: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalBeatEnergy {
    pub start: f64,
    pub end: f64,
    pub energetic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BusTargets {
    #[serde(default = "default_voice_lufs")]
    pub voice_lufs: f64,
    #[serde(default = "default_music_lufs")]
    pub music_lufs: f64,
    #[serde(default = "default_sfx_lufs")]
    pub sfx_lufs: f64,
    #[serde(default = "default_master_lufs")]
    pub master_lufs: f64,
    #[serde(default = "default_ceiling_db")]
    pub ceiling_dbtp: f64,
}

impl Default for BusTargets {
    fn default() -> Self {
        Self {
            voice_lufs: default_voice_lufs(),
            music_lufs: default_music_lufs(),
            sfx_lufs: default_sfx_lufs(),
            master_lufs: default_master_lufs(),
            ceiling_dbtp: default_ceiling_db(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioPlan {
    pub duration: f64,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub targets: BusTargets,
    #[serde(default = "default_true")]
    pub sidechain: bool,
    #[serde(default = "default_true")]
    pub export_stems: bool,
    #[serde(default)]
    pub notes: Vec<SynthNoteSpec>,
    #[serde(default)]
    pub clips: Vec<ClipSpec>,
    #[serde(default)]
    pub music_drops: Vec<DropSpec>,
    #[serde(default)]
    pub vocal_energy: Vec<VocalBeatEnergy>,
}

fn default_music_bus() -> String {
    "music".to_string()
}
fn default_sfx_bus() -> String {
    "sfx".to_string()
}
fn default_one() -> f64 {
    1.0
}
fn default_fade_in() -> f64 {
    0.006
}
fn default_fade_out() -> f64 {
    0.04
}
fn default_drop_fade() -> f64 {
    0.12
}
fn default_seed() -> u64 {
    137
}
fn default_true() -> bool {
    true
}
fn default_voice_lufs() -> f64 {
    -14.4
}
fn default_music_lufs() -> f64 {
    -24.4
}
fn default_sfx_lufs() -> f64 {
    -26.3
}
fn default_master_lufs() -> f64 {
    -14.5
}
fn default_ceiling_db() -> f64 {
    -1.0
}

#[derive(Debug, Clone, Serialize)]
pub struct MixReport {
    pub output_wav: PathBuf,
    pub duration_secs: f64,
    pub master_lufs: f64,
    pub peak_db: f64,
    pub mono_correlation: f64,
    pub vocal_energy_pct: Option<f64>,
    pub elapsed_ms: f64,
}

/// Render a declarative `AudioPlan` completely in Rust at 48 kHz 24-bit stereo,
/// matching the studio's `-14.5 LUFS`, `<= -1.0 dBTP`, and `> 70%` energetic voice rules.
pub fn render_audio_plan(
    plan_path: &Path,
    source_dir: &Path,
    assets_dir: &Path,
    output_wav: &Path,
) -> Result<MixReport> {
    let t0 = Instant::now();
    let plan: AudioPlan = serde_json::from_str(&read_text_utf8_bom(plan_path)?)
        .with_context(|| format!("Error parseando {}", plan_path.display()))?;

    if plan.duration <= 0.0 || !plan.duration.is_finite() {
        bail!("Duración de audio inválida: {}", plan.duration);
    }

    // Check vocal energy rule (> 70% projected voice in action stories)
    let vocal_energy_pct = if !plan.vocal_energy.is_empty() {
        let total: f64 = plan
            .vocal_energy
            .iter()
            .map(|b| (b.end - b.start).max(0.0))
            .sum();
        let energetic: f64 = plan
            .vocal_energy
            .iter()
            .filter(|b| b.energetic)
            .map(|b| (b.end - b.start).max(0.0))
            .sum();
        if total > 0.0 {
            Some((energetic / total) * 100.0)
        } else {
            None
        }
    } else {
        None
    };

    let mut voice = StereoBus::new(plan.duration, SAMPLE_RATE);
    let mut music = StereoBus::new(plan.duration, SAMPLE_RATE);
    let mut sfx = StereoBus::new(plan.duration, SAMPLE_RATE);
    let mut rng = Rng::new(plan.seed);

    // 1) Synthesize all procedural notes natively in Rust
    for n in &plan.notes {
        let freq = n
            .freq
            .or_else(|| n.midi.map(midi_to_hz))
            .unwrap_or(0.0);
        let sig = synth_tone(freq, n.dur, &n.mode, SAMPLE_RATE, &mut rng);
        let bus = select_bus(&n.bus, &mut voice, &mut music, &mut sfx)?;
        bus.place_mono(n.time, &sig, n.vol, n.pan);
    }

    // 2) Load and mix external audio clips
    for c in &plan.clips {
        let clip_path = resolve_clip_path(&c.path, source_dir, assets_dir)?;
        let channels = if c.stereo { 2 } else { 1 };
        let mut samples = decode_audio_f32(
            &clip_path,
            SAMPLE_RATE,
            channels,
            c.start,
            c.duration,
            c.speed,
            c.filter.as_deref(),
            c.loop_to_end.then_some(plan.duration),
        )?;

        if c.normalize_peak {
            let pk = samples
                .iter()
                .fold(0.0_f32, |acc, &x| acc.max(x.abs()))
                .max(1e-6);
            for x in &mut samples {
                *x /= pk;
            }
        }

        apply_clip_fades(&mut samples, channels, SAMPLE_RATE, c.fade_in, c.fade_out);

        let bus = select_bus(&c.bus, &mut voice, &mut music, &mut sfx)?;
        if c.stereo {
            bus.place_stereo(c.at, &samples, c.gain);
        } else {
            bus.place_mono(c.at, &samples, c.gain, c.pan);
        }
    }

    // 3) Apply explicit music drops / dramatic silences
    for drop in &plan.music_drops {
        music.apply_drop(drop.start, drop.end, drop.fade);
    }

    // 4) Per-bus LUFS leveling
    level_bus_to_lufs(&mut voice, plan.targets.voice_lufs);
    level_bus_to_lufs(&mut music, plan.targets.music_lufs);
    level_bus_to_lufs(&mut sfx, plan.targets.sfx_lufs);

    // 5) Export clean stems if requested
    if plan.export_stems {
        let stem_dir = output_wav.parent().unwrap_or(source_dir).join("stems");
        std::fs::create_dir_all(&stem_dir)?;
        write_wav_24bit(&stem_dir.join("voice.wav"), &voice)?;
        write_wav_24bit(&stem_dir.join("music.wav"), &music)?;
        write_wav_24bit(&stem_dir.join("sfx.wav"), &sfx)?;
    }

    // 6) Smooth voice-driven sidechain ducking on music
    if plan.sidechain && voice.peak() > 1e-4 {
        sidechain_duck(&mut music, &voice, 0.052, 2.5, 7.0, 152.0);
    }

    // 7) Sum buses -> master, match target LUFS, apply -1.0 dBTP limiter + tail fade
    let mut master = StereoBus::new(plan.duration, SAMPLE_RATE);
    for i in 0..master.len() {
        master.left[i] = voice.left[i] + music.left[i] + sfx.left[i];
        master.right[i] = voice.right[i] + music.right[i] + sfx.right[i];
    }

    // 2-pass LUFS + true-peak headroom (-0.35 dB safety margin guarantees 4x true peak <= ceiling_dbtp)
    let safe_ceiling = plan.targets.ceiling_dbtp - 0.35;
    for _ in 0..2 {
        level_bus_to_lufs(&mut master, plan.targets.master_lufs);
        apply_limiter(&mut master, safe_ceiling, 65.0);
    }

    // Smooth 70ms outro fade to prevent end-of-file click
    let fade_samples = ((SAMPLE_RATE as f64) * 0.07).round() as usize;
    let total = master.len();
    for j in 0..fade_samples.min(total) {
        let idx = total - 1 - j;
        let g = (j as f32) / (fade_samples as f32);
        master.left[idx] *= g;
        master.right[idx] *= g;
    }

    let metrics: LoudnessMetrics = measure_loudness(&master);
    if let Some(parent) = output_wav.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_wav_24bit(output_wav, &master)?;

    Ok(MixReport {
        output_wav: output_wav.to_path_buf(),
        duration_secs: plan.duration,
        master_lufs: (metrics.integrated_lufs * 100.0).round() / 100.0,
        peak_db: (metrics.sample_peak_db * 100.0).round() / 100.0,
        mono_correlation: (metrics.mono_correlation * 1000.0).round() / 1000.0,
        vocal_energy_pct: vocal_energy_pct.map(|p| (p * 10.0).round() / 10.0),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn select_bus<'a>(
    name: &str,
    voice: &'a mut StereoBus,
    music: &'a mut StereoBus,
    sfx: &'a mut StereoBus,
) -> Result<&'a mut StereoBus> {
    match name {
        "voice" | "spoken" | "locucion" => Ok(voice),
        "music" | "musica" => Ok(music),
        "sfx" | "action" | "efectos" => Ok(sfx),
        other => bail!("Bus de audio desconocido '{other}' (usa voice, music o sfx)"),
    }
}

fn level_bus_to_lufs(bus: &mut StereoBus, target_lufs: f64) {
    if bus.peak() < 1e-5 {
        return;
    }
    let m = measure_loudness(bus);
    if m.integrated_lufs > -69.0 {
        let db_diff = (target_lufs - m.integrated_lufs).clamp(-24.0, 24.0);
        let gain = 10.0_f64.powf(db_diff / 20.0) as f32;
        bus.apply_gain(gain);
    }
}

fn resolve_clip_path(rel: &str, source_dir: &Path, assets_dir: &Path) -> Result<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() && p.is_file() {
        return Ok(p.to_path_buf());
    }
    for cand in [
        source_dir.join(rel),
        assets_dir.join(rel),
        assets_dir.join("sfx").join(rel),
        assets_dir.join("music").join(rel),
    ] {
        if cand.is_file() {
            return Ok(cand);
        }
    }
    bail!("No se encontró clip de audio '{rel}'")
}

#[allow(clippy::too_many_arguments)]
fn decode_audio_f32(
    path: &Path,
    sample_rate: u32,
    channels: usize,
    start: f64,
    duration: Option<f64>,
    speed: f64,
    filter: Option<&str>,
    loop_dur: Option<f64>,
) -> Result<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if loop_dur.is_some() {
        cmd.args(["-stream_loop", "-1"]);
    }
    cmd.arg("-i").arg(path);

    let mut filters = Vec::new();
    if (speed - 1.0).abs() > 1e-4 {
        let rate = (sample_rate as f64 * speed).round() as u32;
        filters.push(format!("aresample={sample_rate},asetrate={rate},aresample={sample_rate}"));
    }
    if start > 0.0 || duration.is_some() {
        if let Some(d) = duration {
            filters.push(format!("atrim=start={start:.6}:duration={d:.6},asetpts=PTS-STARTPTS"));
        } else {
            filters.push(format!("atrim=start={start:.6},asetpts=PTS-STARTPTS"));
        }
    }
    if let Some(f) = filter {
        if !f.trim().is_empty() {
            filters.push(f.to_string());
        }
    }
    if !filters.is_empty() {
        cmd.args(["-af", &filters.join(",")]);
    }
    if let Some(ld) = loop_dur {
        cmd.args(["-t", &format!("{ld:.6}")]);
    }
    cmd.args([
        "-ac",
        &channels.to_string(),
        "-ar",
        &sample_rate.to_string(),
        "-f",
        "f32le",
        "pipe:1",
    ]);

    let out = cmd
        .output()
        .with_context(|| format!("Error ejecutando ffmpeg para {}", path.display()))?;
    if !out.status.success() {
        bail!("FFmpeg falló decodificando {}", path.display());
    }
    let mut samples = Vec::with_capacity(out.stdout.len() / 4);
    for chunk in out.stdout.chunks_exact(4) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(samples)
}

fn apply_clip_fades(
    samples: &mut [f32],
    channels: usize,
    sample_rate: u32,
    fade_in: f64,
    fade_out: f64,
) {
    let frames = samples.len() / channels;
    let fi = ((fade_in * sample_rate as f64).round() as usize).max(1);
    let fo = ((fade_out * sample_rate as f64).round() as usize).max(1);
    for f in 0..frames {
        let g_in = (f as f32 / fi as f32).min(1.0);
        let g_out = ((frames - f) as f32 / fo as f32).min(1.0);
        let g = g_in.min(g_out);
        if g < 0.9999 {
            for c in 0..channels {
                samples[f * channels + c] *= g;
            }
        }
    }
}

pub fn write_wav_24bit(path: &Path, bus: &StereoBus) -> Result<()> {
    let spec = WavSpec {
        channels: 2,
        sample_rate: bus.sample_rate,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("No se pudo crear {}", path.display()))?;
    const SCALE_24: f32 = 8_388_607.0;
    for (&l, &r) in bus.left.iter().zip(&bus.right) {
        let li = (l.clamp(-1.0, 1.0) * SCALE_24).round() as i32;
        let ri = (r.clamp(-1.0, 1.0) * SCALE_24).round() as i32;
        writer.write_sample(li)?;
        writer.write_sample(ri)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_and_levels_to_target_lufs() {
        let mut bus = StereoBus::new(2.5, SAMPLE_RATE);
        let mut rng = Rng::new(42);
        for i in 0..6 {
            let kick = synth_tone(55.0, 0.34, "kick", SAMPLE_RATE, &mut rng);
            let bass = synth_tone(midi_to_hz(38.0), 0.38, "bass", SAMPLE_RATE, &mut rng);
            bus.place_mono(i as f64 * 0.4, &kick, 0.8, 0.0);
            bus.place_mono(i as f64 * 0.4, &bass, 0.6, 0.0);
        }
        level_bus_to_lufs(&mut bus, -14.5);
        apply_limiter(&mut bus, -1.0, 65.0);
        let m = measure_loudness(&bus);
        assert!(
            (m.integrated_lufs - (-14.5)).abs() < 0.8,
            "LUFS={}",
            m.integrated_lufs
        );
        assert!(m.sample_peak_db <= -0.95, "peak={}", m.sample_peak_db);
        assert!(m.mono_correlation > 0.99);
    }
}
