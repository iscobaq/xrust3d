use anyhow::{bail, Context, Result};
use std::path::Path;

/// 3D Color Lookup Table (Adobe `.cube` format or built-in cinema preset).
/// Stored in R-fastest `[r + g*size + b*size*size]` RGBA8 order ready for GPU `Texture3d` upload!
#[derive(Debug, Clone)]
pub struct Lut3d {
    pub name: String,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// RGBA8 texels (`size * size * size * 4` bytes), alpha = 255.
    pub rgba8: Vec<u8>,
}

pub const BUILTIN_LUTS: &[(&str, &str)] = &[
    ("clean_pro", "Neutral modern YouTube/commercial clarity with gentle S-curve and crisp midtones"),
    ("teal_orange", "Hollywood teal shadows and warm golden skin/highlights"),
    ("film_warm", "Kodak-inspired warm golden highlights, lifted soft blacks, gentle highlight rolloff"),
    ("moody_cinema", "Deep cool shadows, desaturated greens, dramatic cinematic contrast"),
    ("vivid_pop", "Punchy high-energy Shorts/Reels color boost with clean skin tones"),
    ("bw_high_contrast", "Editorial monochrome with sculpted contrast and deep blacks"),
];

impl Lut3d {
    /// Identity 2x2x2 LUT (used as fallback when no LUT is configured).
    pub fn identity() -> Self {
        let size = 2u32;
        let mut rgba8 = Vec::with_capacity((size * size * size * 4) as usize);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    rgba8.push(if r == 1 { 255 } else { 0 });
                    rgba8.push(if g == 1 { 255 } else { 0 });
                    rgba8.push(if b == 1 { 255 } else { 0 });
                    rgba8.push(255);
                }
            }
        }
        Self {
            name: "identity".to_string(),
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            rgba8,
        }
    }

    /// Resolve either a built-in cinema preset name or an Adobe `.cube` file on disk.
    pub fn load(spec: &str, base_dir: &Path) -> Result<Self> {
        let trimmed = spec.trim();
        if let Some(preset) = Self::builtin(trimmed) {
            return Ok(preset);
        }
        let p = Path::new(trimmed);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        };
        if !full.is_file() {
            let names: Vec<&str> = BUILTIN_LUTS.iter().map(|(k, _)| *k).collect();
            bail!(
                "LUT '{trimmed}' no encontrada ni como archivo ({}) ni como preset integrado ({})",
                full.display(),
                names.join(", ")
            );
        }
        Self::from_cube_file(&full)
    }

    /// Parse standard Adobe `.cube` 3D LUT file.
    pub fn from_cube_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("No se pudo leer LUT {}", path.display()))?;
        Self::parse_cube_str(
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom"),
            &raw,
        )
    }

    pub fn parse_cube_str(name: &str, text: &str) -> Result<Self> {
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut values: Vec<[f32; 3]> = Vec::new();

        for line in text.lines() {
            let l = line.split('#').next().unwrap_or("").trim();
            if l.is_empty() {
                continue;
            }
            let parts: Vec<&str> = l.split_whitespace().collect();
            match parts[0].to_ascii_uppercase().as_str() {
                "TITLE" => {}
                "LUT_3D_SIZE" => {
                    if parts.len() < 2 {
                        bail!("LUT_3D_SIZE sin tamaño en '{name}'");
                    }
                    let n: u32 = parts[1].parse().context("LUT_3D_SIZE inválido")?;
                    if !(2..=65).contains(&n) {
                        bail!("LUT_3D_SIZE fuera de rango [2..65]: {n}");
                    }
                    size = Some(n);
                }
                "LUT_1D_SIZE" => {
                    bail!("LUT 1D no soportada en '{name}' (usa un .cube 3D con LUT_3D_SIZE)");
                }
                "DOMAIN_MIN" if parts.len() >= 4 => {
                    domain_min = [
                        parts[1].parse().unwrap_or(0.0),
                        parts[2].parse().unwrap_or(0.0),
                        parts[3].parse().unwrap_or(0.0),
                    ];
                }
                "DOMAIN_MAX" if parts.len() >= 4 => {
                    domain_max = [
                        parts[1].parse().unwrap_or(1.0),
                        parts[2].parse().unwrap_or(1.0),
                        parts[3].parse().unwrap_or(1.0),
                    ];
                }
                _ => {
                    if parts.len() >= 3 {
                        if let (Ok(r), Ok(g), Ok(b)) = (
                            parts[0].parse::<f32>(),
                            parts[1].parse::<f32>(),
                            parts[2].parse::<f32>(),
                        ) {
                            values.push([r, g, b]);
                        }
                    }
                }
            }
        }

        let n = size.ok_or_else(|| anyhow::anyhow!("Falta LUT_3D_SIZE en '{name}'"))?;
        let expected = (n * n * n) as usize;
        if values.len() != expected {
            bail!(
                "LUT '{name}' tiene {} entradas pero LUT_3D_SIZE={n} exige {expected}",
                values.len()
            );
        }

        let mut rgba8 = Vec::with_capacity(expected * 4);
        for [r, g, b] in values {
            rgba8.push((r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba8.push((g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba8.push((b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba8.push(255);
        }

        Ok(Self {
            name: name.to_string(),
            size: n,
            domain_min,
            domain_max,
            rgba8,
        })
    }

    /// Generate a high-precision 33×33×33 built-in filmic/studio 3D LUT.
    pub fn builtin(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        let f: fn(f32, f32, f32) -> [f32; 3] = match key.as_str() {
            "clean_pro" => lut_clean_pro,
            "teal_orange" => lut_teal_orange,
            "film_warm" => lut_film_warm,
            "moody_cinema" => lut_moody_cinema,
            "vivid_pop" => lut_vivid_pop,
            "bw_high_contrast" => lut_bw_high_contrast,
            _ => return None,
        };
        let size = 33u32;
        let denom = (size - 1) as f32;
        let mut rgba8 = Vec::with_capacity((size * size * size * 4) as usize);
        for bi in 0..size {
            let b = bi as f32 / denom;
            for gi in 0..size {
                let g = gi as f32 / denom;
                for ri in 0..size {
                    let r = ri as f32 / denom;
                    let [or, og, ob] = f(r, g, b);
                    rgba8.push((or.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    rgba8.push((og.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    rgba8.push((ob.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    rgba8.push(255);
                }
            }
        }
        Some(Self {
            name: key,
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            rgba8,
        })
    }

    /// CPU trilinear lookup (used in unit tests & validation).
    pub fn sample_cpu(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size as f32;
        let max_i = self.size - 1;
        let norm = |v: f32, lo: f32, hi: f32| {
            ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0) * (n - 1.0)
        };
        let fx = norm(rgb[0], self.domain_min[0], self.domain_max[0]);
        let fy = norm(rgb[1], self.domain_min[1], self.domain_max[1]);
        let fz = norm(rgb[2], self.domain_min[2], self.domain_max[2]);
        let x0 = (fx.floor() as u32).min(max_i);
        let y0 = (fy.floor() as u32).min(max_i);
        let z0 = (fz.floor() as u32).min(max_i);
        let x1 = (x0 + 1).min(max_i);
        let y1 = (y0 + 1).min(max_i);
        let z1 = (z0 + 1).min(max_i);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let at = |x: u32, y: u32, z: u32| -> [f32; 3] {
            let idx = ((x + y * self.size + z * self.size * self.size) * 4) as usize;
            [
                self.rgba8[idx] as f32 / 255.0,
                self.rgba8[idx + 1] as f32 / 255.0,
                self.rgba8[idx + 2] as f32 / 255.0,
            ]
        };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c00 = lerp3(at(x0, y0, z0), at(x1, y0, z0), tx);
        let c10 = lerp3(at(x0, y1, z0), at(x1, y1, z0), tx);
        let c01 = lerp3(at(x0, y0, z1), at(x1, y0, z1), tx);
        let c11 = lerp3(at(x0, y1, z1), at(x1, y1, z1), tx);
        let c0 = lerp3(c00, c10, ty);
        let c1 = lerp3(c01, c11, ty);
        lerp3(c0, c1, tz)
    }
}

#[inline]
fn s_curve(x: f32, strength: f32) -> f32 {
    let s = x * x * (3.0 - 2.0 * x);
    x + (s - x) * strength
}

#[inline]
fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn lut_clean_pro(r: f32, g: f32, b: f32) -> [f32; 3] {
    let r = s_curve(r, 0.22);
    let g = s_curve(g, 0.22);
    let b = s_curve(b, 0.22);
    let l = luma(r, g, b);
    let sat = 1.07;
    [
        (l + (r - l) * sat) * 1.01,
        l + (g - l) * sat,
        (l + (b - l) * sat) * 0.995,
    ]
}

fn lut_teal_orange(r: f32, g: f32, b: f32) -> [f32; 3] {
    let mut r = s_curve(r, 0.32);
    let mut g = s_curve(g, 0.30);
    let mut b = s_curve(b, 0.32);
    let l = luma(r, g, b);
    // Shadows -> cool teal, mid/highlights -> warm amber/orange
    let shadow_w = (1.0 - l).powf(1.6);
    let hi_w = l.powf(1.2);
    r = r - 0.055 * shadow_w + 0.065 * hi_w;
    g = g + 0.015 * shadow_w + 0.012 * hi_w;
    b = b + 0.075 * shadow_w - 0.055 * hi_w;
    let l2 = luma(r, g, b);
    [l2 + (r - l2) * 1.12, l2 + (g - l2) * 1.06, l2 + (b - l2) * 1.10]
}

fn lut_film_warm(r: f32, g: f32, b: f32) -> [f32; 3] {
    // Soft lifted blacks + golden highlights + gentle roll-off
    let lift = 0.025;
    let mut r = lift + s_curve(r, 0.28) * (1.0 - lift * 1.1);
    let mut g = lift + s_curve(g, 0.28) * (1.0 - lift * 1.1);
    let mut b = lift * 0.85 + s_curve(b, 0.28) * (1.0 - lift * 1.25);
    let l = luma(r, g, b);
    r += 0.035 * l;
    g += 0.012 * l;
    b -= 0.028 * l;
    [r, g, b]
}

fn lut_moody_cinema(r: f32, g: f32, b: f32) -> [f32; 3] {
    let r = s_curve(r, 0.45) * 0.96;
    let g = s_curve(g, 0.45) * 0.96;
    let b = s_curve(b, 0.42) * 0.99;
    let l = luma(r, g, b);
    let shadow_w = (1.0 - l).powf(1.8);
    [
        l + (r - l) * 0.86 - 0.02 * shadow_w,
        l + (g - l) * 0.84 + 0.005 * shadow_w,
        l + (b - l) * 0.92 + 0.045 * shadow_w,
    ]
}

fn lut_vivid_pop(r: f32, g: f32, b: f32) -> [f32; 3] {
    let r = s_curve(r, 0.30);
    let g = s_curve(g, 0.30);
    let b = s_curve(b, 0.30);
    let l = luma(r, g, b);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let cur_sat = mx - mn;
    // Vibrance-style boost (less push on already saturated colors)
    let boost = 1.0 + 0.28 * (1.0 - cur_sat);
    [l + (r - l) * boost, l + (g - l) * boost, l + (b - l) * boost]
}

fn lut_bw_high_contrast(r: f32, g: f32, b: f32) -> [f32; 3] {
    // Red-weighted portrait monochrome
    let y = 0.32 * r + 0.56 * g + 0.12 * b;
    let c = s_curve(y, 0.55);
    [c, c, c]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cube_file_and_samples_trilinearly() {
        let cube = r#"
TITLE "Test Cube"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
"#;
        let lut = Lut3d::parse_cube_str("test", cube).unwrap();
        assert_eq!(lut.size, 2);
        let mid = lut.sample_cpu([0.5, 0.25, 0.75]);
        assert!((mid[0] - 0.5).abs() < 0.01);
        assert!((mid[1] - 0.25).abs() < 0.01);
        assert!((mid[2] - 0.75).abs() < 0.01);
    }

    #[test]
    fn builtin_luts_transform_cleanly_within_bounds() {
        for &(name, _) in BUILTIN_LUTS {
            let lut = Lut3d::builtin(name).expect("preset must exist");
            assert_eq!(lut.size, 33);
            let out = lut.sample_cpu([0.5, 0.4, 0.3]);
            for c in out {
                assert!((0.0..=1.0).contains(&c), "{name} out of bounds: {c}");
            }
        }
    }
}
