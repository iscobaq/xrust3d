use xrust3d_core::GradeSpec;

#[test]
fn omitted_and_empty_grades_preserve_every_code_value() {
    let input: Vec<u8> = (0..=255u8).flat_map(|x| [x, 255-x, x / 2]).collect();
    for spec in [None, Some(GradeSpec::default())] {
        let mut pixels = input.clone();
        let grade = ColorGrade::from_spec(spec.as_ref());
        assert!(!grade.active);
        grade.apply_rgb24(&mut pixels);
        assert_eq!(pixels, input);
    }
}

/// Fused CSS `brightness() saturate() contrast()` color grade in one RGB pass.
#[derive(Debug, Clone, Copy)]
pub struct ColorGrade {
    pub active: bool,
    // 3x3 matrix + bias applied to normalized [0..255] RGB
    m: [[f32; 3]; 3],
    bias: f32,
}

impl ColorGrade {
    pub fn from_spec(spec: Option<&GradeSpec>) -> Self {
        if xrust3d_core::clean_output() {
            return Self::identity();
        }
        let Some(g) = spec else {
            return Self::identity();
        };
        let b = g.brightness.unwrap_or(1.0) as f32;
        let s = g.saturation.unwrap_or(1.0) as f32;
        let c = g.contrast.unwrap_or(1.0) as f32;

        if (b - 1.0).abs() < 1e-4 && (s - 1.0).abs() < 1e-4 && (c - 1.0).abs() < 1e-4 {
            return Self::identity();
        }

        // CSS filter order matches `brightness(b) saturate(s) contrast(c)`:
        // 1) v1 = b * v
        // 2) v2 = lum(v1) + s * (v1 - lum(v1)) = S * (b * v)
        // 3) v3 = (v2 - 127.5) * c + 127.5 = (c * b * S) * v + 127.5 * (1 - c)
        let lr = 0.2126_f32;
        let lg = 0.7152_f32;
        let lb = 0.0722_f32;
        let inv_s = 1.0 - s;
        let k = b * c;

        let m = [
            [
                k * (lr * inv_s + s),
                k * (lg * inv_s),
                k * (lb * inv_s),
            ],
            [
                k * (lr * inv_s),
                k * (lg * inv_s + s),
                k * (lb * inv_s),
            ],
            [
                k * (lr * inv_s),
                k * (lg * inv_s),
                k * (lb * inv_s + s),
            ],
        ];
        let bias = 127.5 * (1.0 - c);
        Self {
            active: true,
            m,
            bias,
        }
    }

    pub const fn identity() -> Self {
        Self {
            active: false,
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            bias: 0.0,
        }
    }

    pub fn apply_wide(&self, frame: &mut [u8]) {
        if !self.active { return; }
        for px in frame.chunks_exact_mut(6) {
            let at = |i| u16::from_le_bytes([px[i],px[i+1]]) as f32;
            let (r,g,b) = (at(0),at(2),at(4));
            for (p,[x,y,z]) in px.chunks_exact_mut(2).zip(self.m) {
                let v = (r*x + g*y + b*z + self.bias*257.0).round() as u16;
                p.copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    /// Apply fused color grade in-place on an RGB24 buffer.
    #[inline]
    pub fn apply_rgb24(&self, rgb: &mut [u8]) {
        if !self.active {
            return;
        }
        let m = self.m;
        let bias = self.bias;
        for px in rgb.chunks_exact_mut(3) {
            let r = px[0] as f32;
            let g = px[1] as f32;
            let b = px[2] as f32;
            let nr = (m[0][0] * r + m[0][1] * g + m[0][2] * b + bias).clamp(0.0, 255.0);
            let ng = (m[1][0] * r + m[1][1] * g + m[1][2] * b + bias).clamp(0.0, 255.0);
            let nb = (m[2][0] * r + m[2][1] * g + m[2][2] * b + bias).clamp(0.0, 255.0);
            px[0] = (nr + 0.5) as u8;
            px[1] = (ng + 0.5) as u8;
            px[2] = (nb + 0.5) as u8;
        }
    }
}

/// Alpha-composite a premultiplied RGBA8888 overlay (from `tiny_skia::Pixmap`)
/// over an opaque RGB24 frame buffer. Fast-paths alpha == 0 and alpha == 255.
#[inline]
pub fn composite_premul_rgba_over_rgb24(dst_rgb: &mut [u8], overlay_rgba: &[u8]) {
    debug_assert_eq!(dst_rgb.len() / 3, overlay_rgba.len() / 4);
    for (dst, src) in dst_rgb
        .chunks_exact_mut(3)
        .zip(overlay_rgba.chunks_exact(4))
    {
        let a = src[3];
        if a == 0 {
            continue;
        }
        if a == 255 {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        } else {
            let inv = 255 - a as u32;
            dst[0] = (src[0] as u32 + ((dst[0] as u32 * inv + 127) / 255)).min(255) as u8;
            dst[1] = (src[1] as u32 + ((dst[1] as u32 * inv + 127) / 255)).min(255) as u8;
            dst[2] = (src[2] as u32 + ((dst[2] as u32 * inv + 127) / 255)).min(255) as u8;
        }
    }
}

/// Fast bilinear RGB24 resize (only used when source JPEG dimensions differ from target).
pub fn resize_rgb24(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![0u8; dw * dh * 3];
    let x_scale = sw as f32 / dw as f32;
    let y_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let sy = ((dy as f32 + 0.5) * y_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dw {
            let sx = ((dx as f32 + 0.5) * x_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;

            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let di = (dy * dw + dx) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                dst[di + c] = (top * (1.0 - fy) + bot * fy + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}
