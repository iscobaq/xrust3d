//! Offline voice envelope, sampled on the source timeline, including shutter subframes.
use anyhow::{ensure, Context, Result};
use std::path::Path;
use xrust3d_core::speech::{Speech, Viseme};

const HZ: u64 = 100;
pub struct Voice(Vec<f32>);

impl Voice {
    pub fn load(spec: Option<&Speech>, root: &Path) -> Result<Self> {
        let Some(file) = spec.and_then(|s| s.wav.as_ref()) else {
            return Ok(Self(Vec::new()));
        };
        let mut reader = hound::WavReader::open(root.join(file))
            .with_context(|| format!("speech.wav: {file}"))?;
        let fmt = reader.spec();
        let hz = u64::from(fmt.sample_rate);
        ensure!(
            hz >= HZ && fmt.channels > 0 && (1..=32).contains(&fmt.bits_per_sample),
            "Formato WAV no compatible: {file}"
        );
        let mut energy = Vec::new();
        let mut sum = 0.0f32;
        let mut count = 0;
        let scale = 2f32.powi(i32::from(fmt.bits_per_sample) - 1);
        let samples: Box<dyn Iterator<Item = hound::Result<f32>> + '_> = match fmt.sample_format {
            hound::SampleFormat::Float => Box::new(reader.samples::<f32>()),
            hound::SampleFormat::Int => {
                Box::new(reader.samples::<i32>().map(|v| v.map(|x| x as f32 / scale)))
            }
        };
        for (i, s) in samples.enumerate() {
            let bin = i as u64 / u64::from(fmt.channels) * HZ / hz;
            if bin > energy.len() as u64 {
                energy.push((sum / count as f32).sqrt());
                count = 0;
                sum = 0.0;
            }
            let v = s?;
            ensure!(v.is_finite(), "Muestra no finita en {file}");
            sum += v.clamp(-1.0, 1.0).powi(2);
            count += 1;
        }
        ensure!(count > 0, "WAV vacio: {file}");
        energy.push((sum / count as f32).sqrt());
        Ok(Self::envelope(energy))
    }

    fn envelope(mut rms: Vec<f32>) -> Self {
        // A robust reference prevents a single plosive from shrinking the whole performance.
        let mut voiced: Vec<_> = rms.iter().copied().filter(|x| *x > 0.008).collect();
        let pivot = voiced.len() * 95 / 100;
        let reference = if voiced.is_empty() {
            1.0
        } else {
            (*voiced.select_nth_unstable_by(pivot, f32::total_cmp).1).max(0.04)
        };
        rms.extend([0.0; 14]);
        let mut jaw = 0.0;
        for v in &mut rms {
            let goal = ((*v - 0.008) / (reference - 0.008)).clamp(0.0, 1.0).sqrt();
            jaw += (goal - jaw) * if goal > jaw { 0.55 } else { 0.34 };
            *v = jaw;
        }
        Self(rms)
    }

    /// Returns (amount to open, rounding). Negative openness leaves the painted face alone.
    pub fn at(&self, spec: &Speech, frame: f32, fps: u32) -> [f32; 2] {
        let t = frame - spec.start as f32;
        let none = [-1.0, 0.0];
        if t < 0.0 {
            return none;
        }
        let tick = t * HZ as f32 / fps as f32;
        let i = tick as usize;
        let voice = self
            .0
            .get(i..)
            .and_then(|s| s.get(..2))
            .map(|a| a[0] + (a[1] - a[0]) * tick.fract());
        let keys = &spec.visemes;
        let next = keys.partition_point(|(f, _)| *f as f32 <= t);
        let blend = (fps as f32 * 0.075).max(1.0);
        if next == 0 || (next == keys.len() && t > keys[next - 1].0 as f32 + blend) {
            return voice.map_or(none, |v| [v, 0.0]);
        }
        let (f, shape) = keys[next - 1];
        let pose = |v| match v {
            Viseme::Rest | Viseme::M => [0.0, 0.0],
            Viseme::A => [1.0, 0.1],
            Viseme::E => [0.45, -0.5],
            Viseme::I => [0.23, -0.85],
            Viseme::O => [0.78, 0.7],
            Viseme::U => [0.40, 1.0],
            Viseme::F => [0.10, -0.2],
        };
        let [a, b] = pose(shape);
        let (end, [c, d]) = keys
            .get(next)
            .map_or((f as f32 + blend, [0.0, 0.0]), |&(k, v)| {
                (k as f32, pose(v))
            });
        let x = (1.0 - (end - t) / blend.min(end - f as f32)).clamp(0.0, 1.0);
        let u = x * x * (3.0 - 2.0 * x);
        [(a + (c - a) * u) * voice.unwrap_or(1.0), b + (d - b) * u]
    }
}

#[test]
fn mouth_timing_is_seekable_and_silence_closes_it() {
    let spec: Speech =
        serde_json::from_str(r#"{"start":10,"visemes":[[0,"m"],[4,"a"],[8,"u"],[12,"rest"]]}"#)
            .unwrap();
    let v = Voice(vec![]);
    assert_eq!(v.at(&spec, 9.0, 30)[0], -1.0);
    assert_eq!(v.at(&spec, 18.0, 30), [0.4, 1.0]);
    assert_eq!(v.at(&spec, 14.0, 30)[0], 1.0);
    assert_eq!(v.at(&spec, 10.0, 30)[0], 0.0);
    let voice = Voice::envelope([vec![0.0; 20], vec![0.2; 20], vec![0.0; 30]].concat());
    assert_eq!(voice.at(&spec, 14.0, 30)[0], 0.0);
    let auto: Speech = serde_json::from_str(r#"{"wav":"a.wav"}"#).unwrap();
    assert_eq!(voice.at(&auto, 0.0, 30), [0.0, 0.0]);
    assert!(voice.at(&auto, 9.0, 30)[0] > 0.98);
    assert_eq!(voice.at(&auto, 18.0, 60), voice.at(&auto, 9.0, 30));
    assert!(voice.at(&auto, 38.0, 60)[0] <= 0.01);
}
