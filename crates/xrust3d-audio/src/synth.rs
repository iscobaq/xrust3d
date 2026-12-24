use std::f64::consts::{PI, TAU};

pub const SAMPLE_RATE: u32 = 48_000;

/// Fast deterministic PRNG for reproducible procedural drums/noise.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform float in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

#[inline]
pub fn midi_to_hz(note: f64) -> f64 {
    440.0 * 2.0_f64.powf((note - 69.0) / 12.0)
}

#[derive(Debug, Clone)]
pub struct StereoBus {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub sample_rate: u32,
}

impl StereoBus {
    pub fn new(duration_secs: f64, sample_rate: u32) -> Self {
        let n = (duration_secs * sample_rate as f64).round().max(1.0) as usize;
        Self {
            left: vec![0.0; n],
            right: vec![0.0; n],
            sample_rate,
        }
    }

    pub fn len(&self) -> usize {
        self.left.len()
    }

    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }

    /// Place mono signal onto stereo bus with equal-power pan (`-1.0` left .. `+1.0` right).
    pub fn place_mono(&mut self, start_sec: f64, signal: &[f32], gain: f64, pan: f64) {
        let pan = pan.clamp(-1.0, 1.0);
        let gl = (gain * (1.0 - pan).sqrt()) as f32;
        let gr = (gain * (1.0 + pan).sqrt()) as f32;
        let offset = (start_sec * self.sample_rate as f64).round() as isize;
        let n = self.left.len() as isize;
        for (i, &x) in signal.iter().enumerate() {
            let k = offset + i as isize;
            if k < 0 {
                continue;
            }
            if k >= n {
                break;
            }
            let idx = k as usize;
            self.left[idx] += x * gl;
            self.right[idx] += x * gr;
        }
    }

    /// Place interleaved stereo signal (`[L0, R0, L1, R1, ...]`) onto stereo bus.
    pub fn place_stereo(&mut self, start_sec: f64, interleaved: &[f32], gain: f64) {
        let g = gain as f32;
        let offset = (start_sec * self.sample_rate as f64).round() as isize;
        let n = self.left.len() as isize;
        for (i, lr) in interleaved.chunks_exact(2).enumerate() {
            let k = offset + i as isize;
            if k < 0 {
                continue;
            }
            if k >= n {
                break;
            }
            let idx = k as usize;
            self.left[idx] += lr[0] * g;
            self.right[idx] += lr[1] * g;
        }
    }

    pub fn peak(&self) -> f32 {
        let mut p = 0.0_f32;
        for (&l, &r) in self.left.iter().zip(&self.right) {
            p = p.max(l.abs()).max(r.abs());
        }
        p
    }

    pub fn apply_gain(&mut self, linear_gain: f32) {
        for (l, r) in self.left.iter_mut().zip(&mut self.right) {
            *l *= linear_gain;
            *r *= linear_gain;
        }
    }

    pub fn apply_drop(&mut self, start_sec: f64, end_sec: f64, fade_sec: f64) {
        let sr = self.sample_rate as f64;
        let fade = fade_sec.max(0.005);
        for j in 0..self.left.len() {
            let t = j as f64 / sr;
            if t >= start_sec - fade && t <= end_sec + fade {
                let g = (((start_sec - t) / fade).max(0.0) + ((t - end_sec) / fade).max(0.0))
                    .clamp(0.0, 1.0) as f32;
                self.left[j] *= g;
                self.right[j] *= g;
            }
        }
    }
}

/// Procedural studio synthesizer voices matching Cine36 action audio aesthetics (no piano!).
pub fn synth_tone(
    freq: f64,
    dur_secs: f64,
    mode: &str,
    sample_rate: u32,
    rng: &mut Rng,
) -> Vec<f32> {
    let sr = sample_rate as f64;
    let total = (sr * dur_secs).round().max(1.0) as usize;
    let start_phase = rng.next_f64() * TAU;
    let mut out = Vec::with_capacity(total);
    let mut q = 0.0_f64;
    let mut z = 0.0_f64;
    let mut last = 0.0_f64;

    for j in 0..total {
        let t = j as f64 / sr;
        let u = t / dur_secs.max(1e-6);
        let tail = ((dur_secs - t) * 90.0).clamp(0.0, 1.0);
        let s = match mode {
            "kick" => {
                let a = TAU * (freq * t + 3.1 * (1.0 - (-t * 45.0).exp()));
                (a.sin() + 0.21 * (2.0 * a).sin() + 0.11 * rng.next_signed() * (-t * 180.0).exp())
                    * (-t * 14.0).exp()
                    * (t * 1200.0).min(1.0)
            }
            "bass" => {
                let a = TAU * freq * t;
                (0.64 * a.sin()
                    + 0.43 * (2.0 * a).sin()
                    + 0.26 * (3.0 * a).sin()
                    + 0.13 * (5.0 * a).sin())
                    * (t * 96.0).min(1.0)
                    * (-t * 3.0).exp()
                    * (15.0 * (dur_secs - t)).min(1.0)
            }
            "stroke" => {
                let a = TAU * freq * t + start_phase;
                (0.52 * a.sin()
                    + 0.23 * (2.0 * a).sin()
                    + 0.18 * (3.0 * a).sin()
                    + 0.14 * (4.0 * a).sin()
                    + 0.065 * (6.0 * a).sin()
                    + 0.06 * (7.0 * a).sin()
                    + 0.035 * (9.0 * a).sin())
                    * (t * 91.0).min(1.0)
                    * (-t * 9.0).exp()
            }
            "wide" => {
                let a = TAU * freq * t + start_phase + 0.032 * (31.0 * t).sin();
                (a.sin()
                    + 0.33 * (2.0 * a).sin()
                    + 0.21 * (3.003 * a).sin()
                    + 0.12 * (4.01 * a).sin()
                    + 0.08 * (5.0 * a).sin())
                    * (t * 18.0).min(1.0)
                    * ((dur_secs - t) * 3.0).min(1.0)
            }
            "spark" => {
                let a = TAU * freq * t + 0.33 * (TAU * freq * 1.498 * t).sin() * (-t * 16.0).exp();
                (a.sin() + 0.22 * (2.013 * a).sin()) * (t * 450.0).min(1.0) * (-6.0 * u).exp()
            }
            "tom" => {
                let a = TAU * (freq * t + 1.3 * (1.0 - (-t * 26.0).exp()));
                (a.sin() + 0.44 * (1.61 * a).sin() + 0.14 * (3.2 * a).sin())
                    * (-t * 13.0).exp()
                    * (1900.0 * t).min(1.0)
            }
            "charge" => {
                let a = TAU * freq * dur_secs * (2.0_f64.powf(u * 2.0) - 1.0) / (2.0 * 2.0_f64.ln());
                (a.sin() + 0.35 * (2.0 * a).sin() + 0.14 * (3.0 * a).sin())
                    * u
                    * u
                    * ((dur_secs - t) * 24.0).min(1.0)
            }
            _ => {
                let noise = rng.next_signed();
                q += 0.34 * (noise - q);
                z += 0.07 * (q - z);
                let val = match mode {
                    "hat" => (noise - last) * 0.53 * (-u * 6.0).exp(),
                    "snare" => {
                        (0.65 * (q - z)
                            + 0.19 * (noise - q)
                            + 0.31 * (TAU * 201.0 * t).sin() * (-40.0 * t).exp())
                            * (-24.0 * t).exp()
                    }
                    _ => (q - z) * (PI * u).sin().powf(1.85), // "air"
                };
                last = noise;
                val
            }
        };
        out.push((tail * s) as f32);
    }
    out
}
