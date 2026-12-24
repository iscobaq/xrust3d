use crate::synth::StereoBus;

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// ITU-R BS.1770-4 K-weighting filter pair at 48 kHz.
struct KWeight {
    shelf: Biquad,
    highpass: Biquad,
}

impl KWeight {
    fn new_48k() -> Self {
        // Exact BS.1770-4 coefficients for 48 kHz
        let shelf = Biquad::new(
            1.53512485958697,
            -2.69169618940638,
            1.19839281085285,
            -1.69065929318241,
            0.73248077421585,
        );
        let highpass = Biquad::new(
            1.0,
            -2.0,
            1.0,
            -1.99004745483398,
            0.99007225036621,
        );
        Self { shelf, highpass }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let s = self.shelf.process(x);
        self.highpass.process(s)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LoudnessMetrics {
    pub integrated_lufs: f64,
    pub sample_peak_db: f64,
    pub mono_correlation: f64,
}

/// Measure ITU-R BS.1770-4 integrated LUFS, peak dBFS, and stereo-to-mono correlation.
pub fn measure_loudness(bus: &StereoBus) -> LoudnessMetrics {
    let n = bus.len();
    if n == 0 {
        return LoudnessMetrics {
            integrated_lufs: -70.0,
            sample_peak_db: -120.0,
            mono_correlation: 1.0,
        };
    }

    let mut kw_l = KWeight::new_48k();
    let mut kw_r = KWeight::new_48k();

    let mut fl = Vec::with_capacity(n);
    let mut fr = Vec::with_capacity(n);

    let mut peak = 0.0_f64;
    let mut sum_lr = 0.0_f64;
    let mut sum_ll = 0.0_f64;
    let mut sum_rr = 0.0_f64;

    for i in 0..n {
        let l = bus.left[i] as f64;
        let r = bus.right[i] as f64;
        peak = peak.max(l.abs()).max(r.abs());
        sum_lr += l * r;
        sum_ll += l * l;
        sum_rr += r * r;
        fl.push(kw_l.process(l));
        fr.push(kw_r.process(r));
    }

    let sample_peak_db = if peak > 1e-12 {
        20.0 * peak.log10()
    } else {
        -120.0
    };
    let mono_correlation = if sum_ll > 1e-12 && sum_rr > 1e-12 {
        (sum_lr / (sum_ll * sum_rr).sqrt()).clamp(-1.0, 1.0)
    } else {
        1.0
    };

    // 400ms blocks with 100ms hop (75% overlap)
    let block_len = ((bus.sample_rate as usize) * 400) / 1000;
    let hop = ((bus.sample_rate as usize) * 100) / 1000;

    if n < block_len {
        let mean_sq: f64 = fl
            .iter()
            .zip(&fr)
            .map(|(a, b)| a * a + b * b)
            .sum::<f64>()
            / n as f64;
        let lufs = if mean_sq > 1e-12 {
            -0.691 + 10.0 * mean_sq.log10()
        } else {
            -70.0
        };
        return LoudnessMetrics {
            integrated_lufs: lufs,
            sample_peak_db,
            mono_correlation,
        };
    }

    let mut block_powers = Vec::new();
    let mut start = 0usize;
    while start + block_len <= n {
        let mut sum = 0.0_f64;
        for i in start..start + block_len {
            sum += fl[i] * fl[i] + fr[i] * fr[i];
        }
        let z = sum / block_len as f64;
        let l_j = if z > 1e-12 {
            -0.691 + 10.0 * z.log10()
        } else {
            -120.0
        };
        // Absolute gate: > -70 LUFS
        if l_j > -70.0 {
            block_powers.push(z);
        }
        start += hop;
    }

    if block_powers.is_empty() {
        return LoudnessMetrics {
            integrated_lufs: -70.0,
            sample_peak_db,
            mono_correlation,
        };
    }

    let ungated_mean = block_powers.iter().sum::<f64>() / block_powers.len() as f64;
    let rel_threshold = -0.691 + 10.0 * ungated_mean.log10() - 10.0;

    let mut gated_sum = 0.0_f64;
    let mut gated_cnt = 0usize;
    for &z in &block_powers {
        let l_j = -0.691 + 10.0 * z.log10();
        if l_j > rel_threshold {
            gated_sum += z;
            gated_cnt += 1;
        }
    }

    let integrated_lufs = if gated_cnt > 0 {
        -0.691 + 10.0 * (gated_sum / gated_cnt as f64).log10()
    } else {
        -70.0
    };

    LoudnessMetrics {
        integrated_lufs,
        sample_peak_db,
        mono_correlation,
    }
}

/// Smooth lookahead brickwall limiter protecting the `-1.0 dBTP` ceiling.
pub fn apply_limiter(bus: &mut StereoBus, ceiling_db: f64, release_ms: f64) {
    let ceiling = 10.0_f64.powf(ceiling_db / 20.0) as f32;
    let release_coeff = (-1.0 / (bus.sample_rate as f64 * (release_ms / 1000.0))).exp() as f32;
    let lookahead = ((bus.sample_rate as usize) * 4) / 1000; // 4 ms lookahead
    let n = bus.len();

    let mut env = 1.0_f32;
    for i in 0..n {
        let mut window_peak = bus.left[i].abs().max(bus.right[i].abs());
        let hi = (i + lookahead).min(n);
        for j in (i + 1)..hi {
            window_peak = window_peak.max(bus.left[j].abs()).max(bus.right[j].abs());
        }
        let target_gain = if window_peak > ceiling {
            ceiling / window_peak
        } else {
            1.0
        };
        if target_gain < env {
            // Instant attack for peak safety
            env = target_gain;
        } else {
            env = env * release_coeff + target_gain * (1.0 - release_coeff);
        }
        bus.left[i] = (bus.left[i] * env).clamp(-ceiling, ceiling);
        bus.right[i] = (bus.right[i] * env).clamp(-ceiling, ceiling);
    }
}

/// Voice-driven smooth sidechain compressor that ducks `music` whenever `voice` speaks.
pub fn sidechain_duck(
    music: &mut StereoBus,
    voice: &StereoBus,
    threshold: f32,
    ratio: f32,
    attack_ms: f64,
    release_ms: f64,
) {
    let n = music.len().min(voice.len());
    let sr = music.sample_rate as f64;
    let atk = (-1.0 / (sr * (attack_ms / 1000.0))).exp() as f32;
    let rel = (-1.0 / (sr * (release_ms / 1000.0))).exp() as f32;

    let mut env = 0.0_f32;
    for i in 0..n {
        let level = voice.left[i].abs().max(voice.right[i].abs());
        if level > env {
            env = atk * env + (1.0 - atk) * level;
        } else {
            env = rel * env + (1.0 - rel) * level;
        }
        let gain = if env > threshold {
            let over = env / threshold;
            let compressed = over.powf(1.0 / ratio);
            (compressed / over).clamp(0.18, 1.0)
        } else {
            1.0
        };
        music.left[i] *= gain;
        music.right[i] *= gain;
    }
}
