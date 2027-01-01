//! Rain that follows its own clock (it can thin out, freeze or climb back), lightning, and light that
//! changes inside a shot.

use crate::anim::smootherstep;
use crate::cast::MeshPiece;
use crate::materials::{hex_linear, MaterialSpec};
use crate::mesh::{CpuMesh, Vertex};
use crate::models::hash01;
use crate::worlds::StageLighting;
use glam::{Mat4, Vec3, Vec4};
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{LightKey, Rain};
use xrust3d_core::plan::ResolvedStageProp;

/// Rain is drawn as this many thin slices that fall one behind the other.
const SLICES: usize = 16;
/// Part of the next fall during which a landed slice shows its splashes.
const SPLASH: f32 = 0.30;

// ---------- Tracks ----------

/// Value of `get` at `frame`, eased between the keys that define it.
fn sample<K, const N: usize>(keys: &[(u32, K)], frame: f32, get: impl Fn(&K) -> Option<[f32; N]>) -> Option<[f32; N]> {
    let (mut prev, mut next) = (None, None);
    for (f, k) in keys {
        let Some(v) = get(k) else { continue };
        if *f as f32 <= frame {
            prev = Some((*f as f32, v));
        } else {
            next = Some((*f as f32, v));
            break;
        }
    }
    match (prev, next) {
        (Some((a, v)), Some((b, w))) => {
            let u = smootherstep((frame - a) / (b - a));
            Some(std::array::from_fn(|i| v[i] + (w[i] - v[i]) * u))
        }
        (Some((_, v)), None) | (None, Some((_, v))) => Some(v),
        (None, None) => None,
    }
}

pub fn number(keys: &[(u32, f64)], frame: f32, default: f32) -> f32 {
    sample(keys, frame, |v| Some([*v as f32])).map_or(default, |v| v[0])
}

fn rgb(hex: &str) -> [f32; 3] {
    let c = hex_linear(hex);
    [c[0], c[1], c[2]]
}

/// Share turned into crayon; from 100 on, everything lower than the rest of the number is already rubbed out.
pub fn crayon(sketch: &[(u32, f64)], erase: &[(u32, f64)], frame: f32, floor: f32) -> f32 {
    let gone = number(erase, frame, 0.0);
    if gone > 0.0 { 100.0 + floor + gone } else { number(sketch, frame, 0.0) }
}

/// Material of a prop painted by its `tint` and `glow` tracks; `None` when it keeps its own.
pub fn paint(spec: &ResolvedStageProp, frame: f32, mat: &MaterialSpec) -> Option<MaterialSpec> {
    let reveal = spec.drawing.as_ref().map_or(1.0, |d| number(&d.reveal, frame, 1.0));
    let sketch = crayon(&spec.sketch, &spec.erase, frame, 0.0);
    if spec.tint.is_empty() && spec.glow.is_empty() && reveal == 1.0 && sketch == 0.0 {
        return None;
    }
    let mut m = mat.clone();
    (m.sketch, m.reveal) = (sketch, reveal);
    let t = sample(&spec.tint, frame, |h| Some(rgb(h))).unwrap_or([1.0; 3]);
    let g = number(&spec.glow, frame, 0.0);
    for i in 0..3 {
        m.base_color[i] *= t[i];
        m.emissive[i] = m.emissive[i] * t[i] + m.base_color[i] * g;
    }
    Some(m)
}

/// Light of a set at `frame`, with its extra exposure (stops), storm (0 to 1) haze (0 clear air, 1 as always)
/// and cinema night (0 studio look, 1 realistic night; never by day).
pub fn light_at(base: &StageLighting, keys: Option<&Vec<(u32, LightKey)>>, frame: f32) -> (StageLighting, f32, f32, f32, f32) {
    let mut l = base.clone();
    let Some(keys) = keys else { return (l, 0.0, 0.0, 1.0, 0.0) };
    let hex = |get: fn(&LightKey) -> &Option<String>| sample(keys, frame, |k| get(k).as_deref().map(rgb));
    let num = |get: fn(&LightKey) -> Option<f64>| sample(keys, frame, |k| get(k).map(|v| [v as f32])).map(|v| v[0]);
    l.sky_color = hex(|k| &k.sky).unwrap_or(l.sky_color);
    l.ground_color = hex(|k| &k.ground).unwrap_or(l.ground_color);
    l.sun_color = hex(|k| &k.sun).unwrap_or(l.sun_color);
    l.sky_strength = num(|k| k.sky_strength).unwrap_or(l.sky_strength);
    l.sun_energy = num(|k| k.sun_energy).unwrap_or(l.sun_energy);
    if let Some(d) = sample(keys, frame, |k| k.sun_dir.map(|d| d.map(|v| v as f32))) {
        l.sun_dir = Vec3::from(d).normalize_or(l.sun_dir);
    }
    if let Some(k) = num(|k| k.lamps) {
        l.lights.iter_mut().for_each(|x| x.energy *= k);
    }
    let unit = |get: fn(&LightKey) -> Option<f64>, default: f32| num(get).unwrap_or(default).clamp(0.0, 1.0);
    let cinema = if l.day { 0.0 } else { unit(|k| k.cinema, 0.0) };
    (l, num(|k| k.exposure).unwrap_or(0.0), unit(|k| k.storm, 0.0), unit(|k| k.haze, 1.0), cinema)
}

/// Metres the sun shadows of a set reach (0: only the usual box around its centre) and strength of its lamps.
pub fn large_set(keys: Option<&Vec<(u32, LightKey)>>, frame: f32) -> (f32, f32) {
    let num = |get: fn(&LightKey) -> Option<f64>| keys.and_then(|k| sample(k, frame, |k| get(k).map(|v| [v as f32]))).map(|v| v[0]);
    let reach = num(|k| k.shadow_reach).unwrap_or(0.0);
    (if reach < 1.0 { 0.0 } else { reach.max(40.0) }, num(|k| k.lamps).unwrap_or(1.0).max(0.0))
}

/// Clouds of the sky (0 to 1), height of the sea of clouds and whether there is one.
pub fn air(keys: Option<&Vec<(u32, LightKey)>>, frame: f32) -> [f32; 4] {
    let num = |get: fn(&LightKey) -> Option<f64>| keys.and_then(|k| sample(k, frame, |k| get(k).map(|v| [v as f32]))).map(|v| v[0]);
    let sea = num(|k| k.cloud_sea);
    [num(|k| k.clouds).unwrap_or(0.0).clamp(0.0, 1.0), sea.unwrap_or(0.0), if sea.is_some() { 1.0 } else { 0.0 }, 0.0]
}

/// Wall of fog: y where it starts, height of its top, thickness (0: there is none). Last, how soft the light is.
pub fn fog_bank(keys: Option<&Vec<(u32, LightKey)>>, frame: f32) -> [f32; 4] {
    let b = keys.and_then(|k| sample(k, frame, |k| k.fog_bank.map(|b| b.map(|v| v as f32)))).unwrap_or([0.0; 3]);
    let soft = keys.and_then(|k| sample(k, frame, |k| k.soft.map(|v| [v as f32]))).map_or(0.0, |v| v[0].clamp(0.0, 1.0));
    [b[0], b[1], b[2].max(0.0), soft]
}

/// Cinema polish controls: `rim_cfg = [r, g, b, rim_strength]`, `polish = [face_fill, cavity, ink_edge, bg_blur]`.
pub fn polish(keys: Option<&Vec<(u32, LightKey)>>, frame: f32) -> ([f32; 4], [f32; 4]) {
    let Some(keys) = keys else { return ([0.0; 4], [0.0; 4]) };
    let num = |get: fn(&LightKey) -> Option<f64>| sample(keys, frame, |k| get(k).map(|v| [v as f32])).map(|v| v[0]);
    let rim_col = sample(keys, frame, |k| k.rim_color.as_deref().map(rgb)).unwrap_or([1.0, 0.90, 0.72]);
    let rim = num(|k| k.rim).unwrap_or(0.0).clamp(0.0, 2.5);
    let face_fill = num(|k| k.face_fill).unwrap_or(0.0).clamp(0.0, 1.5);
    let cavity = num(|k| k.cavity).unwrap_or(0.0).clamp(0.0, 1.5);
    let ink_edge = num(|k| k.ink_edge).unwrap_or(0.0).clamp(0.0, 1.0);
    let bg_blur = num(|k| k.bg_blur).unwrap_or(0.0).clamp(0.0, 1.0);
    ([rim_col[0], rim_col[1], rim_col[2], rim], [face_fill, cavity, ink_edge, bg_blur])
}

// ---------- Rain ----------

/// Long drop: two four-sided points joined, thicker near the front.
fn drop_mesh(out: &mut CpuMesh, at: Vec3, r: f32, len: f32) {
    let base = out.vertices.len() as u32;
    let mut push = |p: Vec3, n: Vec3| out.vertices.push(Vertex { pos: (at + p).to_array(), normal: n.to_array(), uv: [0.5; 2] });
    push(Vec3::Z * len * 0.72, Vec3::Z);
    push(Vec3::Z * -len * 0.28, Vec3::NEG_Z);
    for k in 0..4 {
        let a = k as f32 * PI * 0.5;
        let d = Vec3::new(a.cos(), a.sin(), 0.0);
        push(d * r, d);
    }
    for k in 0..4u32 {
        let (a, b) = (base + 2 + k, base + 2 + (k + 1) % 4);
        out.indices.extend_from_slice(&[a, b, base, b, a, base + 1]);
    }
}

pub struct RainClock {
    /// Metres fallen since the start, on every frame.
    fallen: Vec<f32>,
}

impl RainClock {
    pub fn new(r: &Rain<u32>, end: u32, fps: u32) -> Self {
        let mut d = 0.0;
        let fallen = (0..=end + 1)
            .map(|f| {
                let here = d;
                d += r.speed as f32 / fps as f32 * number(&r.flow, f as f32 + 0.5, 1.0);
                here
            })
            .collect();
        Self { fallen }
    }

    fn at(&self, frame: f32) -> f32 {
        let x = frame.clamp(0.0, (self.fallen.len() - 1) as f32);
        let i = x as usize;
        let j = (i + 1).min(self.fallen.len() - 1);
        self.fallen[i] + (self.fallen[j] - self.fallen[i]) * x.fract()
    }
}

/// Slices first, then the splashes of each one.
pub fn rain_meshes(r: &Rain<u32>) -> Vec<Vec<MeshPiece>> {
    let mut mat = MaterialSpec::emissive(&r.color, 0.0, 0.2, r.glow as f32);
    mat.base_color[3] = 2.0; // the shader hides the drops that touch the lens
    let [w, d, h] = r.size.map(|v| v as f32);
    let (rad, len) = (r.drop[0] as f32, r.drop[1] as f32);
    let each = (r.drops as usize).div_ceil(SLICES).max(1);
    let spot = |s: usize, i: usize| {
        let n = (s * each + i) as u32;
        let rnd = |k| hash01(r.seed ^ 0x51, n, k);
        Vec3::new((rnd(0) - 0.5) * w, (rnd(1) - 0.5) * d, rnd(2) * h / SLICES as f32)
    };
    let piece = |mesh| vec![MeshPiece { mesh, mat: mat.clone(), local_mat: Mat4::IDENTITY }];
    let mut out: Vec<Vec<MeshPiece>> = (0..SLICES)
        .map(|s| {
            let mut m = CpuMesh::new();
            (0..each).for_each(|i| drop_mesh(&mut m, spot(s, i), rad * (0.7 + 0.6 * hash01(r.seed, i as u32, 9)), len));
            piece(m)
        })
        .collect();
    if r.splash {
        out.extend((0..SLICES).map(|s| {
            let mut m = CpuMesh::new();
            for i in 0..each {
                let p = spot(s, i);
                for k in 0..5 {
                    let a = k as f32 / 5.0 * TAU + hash01(r.seed, i as u32, 12) * TAU;
                    let q = Vec3::new(p.x + a.cos() * rad * 3.4, p.y + a.sin() * rad * 3.4, rad * 3.0 + rad * 3.0 * hash01(7, i as u32, k));
                    drop_mesh(&mut m, q, rad * 0.8, rad * 3.0);
                }
            }
            piece(m)
        }));
    }
    out
}

/// Which meshes of [`rain_meshes`] show at `frame`, and where, relative to the top of the rain.
pub fn rain_at(r: &Rain<u32>, clock: &RainClock, window: Option<[u32; 2]>, frame: f32) -> Vec<(usize, Mat4)> {
    let h = r.size[2] as f32;
    let slant = Vec3::new(r.slant[0] as f32, r.slant[1] as f32, 0.0);
    let now = clock.at(frame);
    let rising = number(&r.flow, frame, 1.0) < 0.0;
    let first = window.map_or(0.0, |w| w[0] as f32);
    let turn = |cycle: f32, s: usize| if hash01(r.seed ^ 3, cycle.rem_euclid(4096.0) as u32, s as u32) < 0.5 { 0.0 } else { PI };
    // A slice exists if it was raining when it left the cloud.
    let raining = |gone: f32| {
        if rising {
            return number(&r.amount, frame, 1.0);
        }
        let mut f = frame;
        while f > first && now - clock.at(f) < gone {
            f -= 1.0;
        }
        number(&r.amount, f.max(first), 1.0)
    };
    let mut out = Vec::with_capacity(SLICES * 2);
    for s in 0..SLICES {
        let x = now / h + s as f32 / SLICES as f32;
        let (cycle, p) = (x.floor(), x.rem_euclid(1.0));
        // Thin rain keeps slices spread over the whole height.
        let rank = ((s * 7) % SLICES) as f32 + 0.5;
        let on = |gone: f32| rank < raining(gone) * SLICES as f32;
        if on(p * h) {
            // Drops lean the way they drift.
            let lean = Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::new(-slant.x / h, -slant.y / h, 1.0, 0.0), Vec4::W);
            out.push((s, Mat4::from_translation(slant * p - Vec3::Z * h * p) * lean * Mat4::from_rotation_z(turn(cycle, s))));
        }
        if r.splash && p < SPLASH && on((1.0 + p) * h) {
            let up = (p / SPLASH * PI).sin().max(0.02);
            let at = Mat4::from_translation(slant - Vec3::Z * h) * Mat4::from_scale(Vec3::new(1.0, 1.0, up));
            out.push((SLICES + s, at * Mat4::from_rotation_z(turn(cycle - 1.0, s))));
        }
    }
    out
}

// ---------- Lightning ----------

/// `"kind": "bolt"`: a jagged bolt from the prop to `opts.to` (relative), with `width`, `branches`, `seed` and `color`.
pub fn bolt(spec: &ResolvedStageProp) -> Vec<MeshPiece> {
    let num = |k: &str, d: f64| spec.opts.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
    let to = spec.opts.get("to").and_then(|v| v.as_array()).map_or(Vec3::new(0.0, 0.0, -4.0), |a| {
        let g = |i: usize| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        Vec3::new(g(0), g(1), g(2))
    });
    let (seed, width) = (num("seed", 1.0) as u32, num("width", 0.05));
    let mut m = CpuMesh::new();
    let mut strand = |a: Vec3, b: Vec3, w0: f32, w1: f32, seed: u32| -> Vec<Vec3> {
        let mut pts = vec![a, b];
        let mut kick = a.distance(b) * 0.17;
        for level in 0..5u32 {
            let mut next = vec![pts[0]];
            for (i, s) in pts.windows(2).enumerate() {
                let r = |k| hash01(seed, level * 97 + i as u32, k) * 2.0 - 1.0;
                next.push((s[0] + s[1]) * 0.5 + Vec3::new(r(0), r(1), r(2) * 0.35) * kick);
                next.push(s[1]);
            }
            pts = next;
            kick *= 0.52;
        }
        let n = pts.len() - 1;
        let base = m.vertices.len() as u32;
        for (i, p) in pts.iter().enumerate() {
            let dir = (pts[(i + 1).min(n)] - pts[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Z);
            let u = dir.any_orthonormal_vector();
            let v = dir.cross(u);
            let r = w0 + (w1 - w0) * i as f32 / n as f32;
            for k in 0..5 {
                let a = k as f32 / 5.0 * TAU;
                let d = u * a.cos() + v * a.sin();
                m.vertices.push(Vertex { pos: (*p + d * r).to_array(), normal: d.to_array(), uv: [0.5; 2] });
            }
        }
        for i in 0..n as u32 {
            for k in 0..5u32 {
                let (a, b) = (base + i * 5 + k, base + i * 5 + (k + 1) % 5);
                m.indices.extend_from_slice(&[a, b, b + 5, a, b + 5, a + 5]);
            }
        }
        pts
    };
    let main = strand(Vec3::ZERO, to, width, width * 0.35, seed);
    for b in 0..num("branches", 4.0) as u32 {
        let r = |k| hash01(seed + 31, b, k);
        let from = main[((0.12 + 0.62 * r(0)) * (main.len() - 1) as f32) as usize];
        let side = Vec3::new(r(1) - 0.5, r(2) - 0.5, 0.0).normalize_or(Vec3::X) * to.length() * (0.16 + 0.20 * r(3));
        strand(from, from + side + to * (0.12 + 0.16 * r(4)), width * 0.5, width * 0.08, seed + 77 + b);
    }
    let color = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("d9e4ff");
    vec![MeshPiece { mesh: m, mat: MaterialSpec::emissive(color, 0.0, 0.2, num("glow", 7.0)), local_mat: Mat4::IDENTITY }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rain(v: serde_json::Value) -> Rain<u32> {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn rain_starts_at_the_cloud_and_can_freeze() {
        let r = rain(serde_json::json!({"size":[1,1,3],"speed":6,"amount":[[29,0],[30,1]],"flow":[[59,1],[60,0]]}));
        let c = RainClock::new(&r, 120, 30);
        assert!(rain_at(&r, &c, None, 20.0).is_empty());
        // Just after it starts, nothing is halfway down.
        let low = |f: f32| rain_at(&r, &c, None, f).iter().map(|(_, m)| m.w_axis.z).fold(0.0, f32::min);
        assert!(low(33.0) > -1.2, "{}", low(33.0));
        assert!(low(50.0) < -2.5);
        let pose = |f| rain_at(&r, &c, None, f).iter().map(|(s, m)| (*s, m.w_axis.z)).collect::<Vec<_>>();
        assert_eq!(pose(80.0), pose(110.0));
        assert_eq!(pose(80.0).len(), SLICES);
    }

    #[test]
    fn rubbing_out_wins_over_the_sketch() {
        let sketch = vec![(0, 1.0)];
        let erase = vec![(10, 0.0), (20, 1.8)];
        assert_eq!(crayon(&sketch, &erase, 0.0, 0.5), 1.0);
        assert!(crayon(&sketch, &erase, 15.0, 0.5) > 100.5);
        assert!((crayon(&sketch, &erase, 20.0, 0.5) - 102.3).abs() < 1e-4);
        assert_eq!(crayon(&[], &[], 5.0, 0.5), 0.0);
    }

    #[test]
    fn light_moves_only_what_the_plan_names() {
        let base = StageLighting::default();
        let keys = vec![(0, LightKey { sun_energy: Some(2.0), ..Default::default() }), (10, LightKey { sun_energy: Some(0.0), storm: Some(1.0), ..Default::default() })];
        let (l, e, s, h, c) = light_at(&base, Some(&keys), 5.0);
        assert_eq!((h, c), (1.0, 0.0));
        assert!((l.sun_energy - 1.0).abs() < 1e-3 && l.sky_color == base.sky_color && e == 0.0 && s == 1.0);
    }

    #[test]
    fn cinema_night_is_asked_for_and_comes_in_gradually() {
        let dark = |c| LightKey { sky: Some("050b1c".into()), cinema: c, ..Default::default() };
        let base = StageLighting { day: false, ..Default::default() };
        let at = |base: &StageLighting, keys: Vec<(u32, LightKey)>, f| light_at(base, Some(&keys), f).4;
        assert_eq!(at(&base, vec![(0, dark(None))], 5.0), 0.0, "un cielo oscuro no la enciende solo");
        let mid = at(&base, vec![(0, dark(Some(0.0))), (10, dark(Some(1.0)))], 5.0);
        assert!((mid - 0.5).abs() < 1e-3, "{mid}");
        assert_eq!(at(&StageLighting { day: true, ..base.clone() }, vec![(0, dark(Some(1.0)))], 5.0), 0.0);
    }

    #[test]
    fn polish_defaults_to_zero_and_interpolates_keys() {
        assert_eq!(polish(None, 5.0), ([0.0; 4], [0.0; 4]));
        let keys = vec![
            (0, LightKey { rim: Some(0.0), rim_color: Some("ffffff".into()), face_fill: Some(0.2), cavity: Some(0.0), ink_edge: Some(0.0), bg_blur: Some(0.0), ..Default::default() }),
            (10, LightKey { rim: Some(1.6), rim_color: Some("66aaff".into()), face_fill: Some(0.8), cavity: Some(1.0), ink_edge: Some(0.6), bg_blur: Some(0.8), ..Default::default() }),
        ];
        let (rim, pol) = polish(Some(&keys), 5.0);
        assert!((rim[3] - 0.8).abs() < 1e-3, "rim={rim:?}");
        assert!((pol[0] - 0.5).abs() < 1e-3 && (pol[1] - 0.5).abs() < 1e-3 && (pol[2] - 0.3).abs() < 1e-3 && (pol[3] - 0.4).abs() < 1e-3, "pol={pol:?}");
    }
}
