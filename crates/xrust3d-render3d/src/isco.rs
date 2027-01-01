//! ISCO's official look (`isco_v4`): smooth Roblox body, ribbed knit beanie, sculpted silver hair and
//! green braces. `"opts": {"outfit": "hoodie"}` dresses him in a hoodie, trousers and sneakers;
//! `"camisa"`, in a white long-sleeved shirt under the braces. Everything is modelled here as smooth surfaces with folds and ribs, so it
//! needs no textures except the painted hair gradient and the Baam face decals.

use crate::cast::{build_hand_prop_pieces, BoneId, BuiltActor, MeshPiece};
use crate::materials::{surface, MaterialSpec};
use crate::mesh::{cylinder, torus, trs_deg, uv_sphere, CpuMesh, RigHeadMeshes, Vertex};
use crate::models::hash01;
use crate::rig::{Build, Joints, THIGH, UPPER_ARM};
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::{Path, PathBuf};
use xrust3d_core::plan::ResolvedActor;

pub const KIND: &str = "isco_v4";

/// How much closer to the body than on the classic R6 rig the shoulders sit (slimmer torso).
pub fn shoulder_inset(kind: &str) -> f32 {
    if slim(kind) { 0.075 } else { 0.0 }
}

/// Bodies that share ISCO's proportions.
pub fn slim(kind: &str) -> bool {
    kind == KIND || kind == crate::vecino::KIND
}

/// The street outfit is optional; by default he wears just the beanie and the braces.
pub fn wears_shoes(spec: &ResolvedActor) -> bool {
    spec.kind == crate::vecino::KIND
        || spec.kind == KIND
            && match Outfit::of(spec) {
                Outfit::Plain => false,
                Outfit::Hoodie => true,
                Outfit::Shirt => trousers(spec).is_some(),
            }
}

#[derive(Clone, Copy, PartialEq)]
enum Outfit {
    Plain,
    Hoodie,
    Shirt,
}

impl Outfit {
    fn of(spec: &ResolvedActor) -> Self {
        match text(spec, "outfit") {
            Some("hoodie") => Self::Hoodie,
            Some("camisa") => Self::Shirt,
            _ => Self::Plain,
        }
    }
}

fn text<'a>(spec: &'a ResolvedActor, key: &str) -> Option<&'a str> {
    spec.opts.get(key).and_then(|v| v.as_str())
}

/// Colour of the trousers that go with the shirt; `"bottom_color": "none"` leaves his legs bare.
fn trousers(spec: &ResolvedActor) -> Option<&str> {
    Some(text(spec, "bottom_color").unwrap_or("26262c")).filter(|c| *c != "none")
}

/// Tall and slim: mostly longer legs, with torso and arms following.
pub const BUILD: Build = Build { leg: 1.16, torso: 1.08, arm: 1.10, joints: Joints::Loose, fem: false };
/// ISCO himself: the same body on longer legs.
pub const ISCO: Build = Build { leg: 1.25, ..BUILD };
/// Heights (classic body) between which each part stretches; the rest only shifts and keeps its shape.
pub(crate) const LEG_ZONE: [f32; 2] = [-0.640, 0.0];
pub(crate) const ARM_ZONE: [f32; 2] = [-0.560, 0.0];
pub(crate) const TORSO_ZONE: [f32; 2] = [0.360, 0.660];

/// Lengthen a mesh by `extra` inside `zone`, moving everything beyond it away from the pivot.
pub(crate) fn lengthen(m: &mut CpuMesh, zone: [f32; 2], extra: f32) {
    let up = zone[0] > 0.0;
    for v in &mut m.vertices {
        let t = ((v.pos[2] - zone[0]) / (zone[1] - zone[0])).clamp(0.0, 1.0);
        v.pos[2] += if up { t * extra } else { (t - 1.0) * extra };
    }
}

/// Height in the classic mesh that ends up at `z` once lengthened (limbs only).
fn before(z: f32, zone: [f32; 2], extra: f32) -> f32 {
    z / (1.0 + extra / (zone[1] - zone[0]))
}

/// Beanie and braces share it.
const KNIT: &str = "1a5631";
const SHIRT: &str = "f4f3ef";
const GREEN: [&str; 2] = ["265c3c", "204f34"];
const BLACK: [&str; 2] = ["232327", "1b1b1f"];
pub(crate) const TORSO: [f32; 2] = [0.74, 0.41];
pub(crate) const SLEEVE: [f32; 2] = [0.365, 0.40];
pub(crate) const TROUSER: [f32; 2] = [0.35, 0.385];

// ---------- Surface helpers ----------

pub(crate) fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Mesh of `f(u, v)` over the unit square with smooth normals that point away from its centre.
pub(crate) fn sheet(nu: usize, nv: usize, wrap: bool, f: impl Fn(f32, f32) -> Vec3) -> CpuMesh {
    let w = nu + 1;
    let p: Vec<Vec3> =
        (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))).map(|(i, j)| f(i as f32 / nu as f32, j as f32 / nv as f32)).collect();
    let at = |i: usize, j: usize| p[j * w + i];
    let mut normals: Vec<Vec3> = Vec::with_capacity(p.len());
    for j in 0..=nv {
        for i in 0..=nu {
            let (a, b) = if wrap && (i == 0 || i == nu) { (nu - 1, 1) } else { (i.saturating_sub(1), (i + 1).min(nu)) };
            let du = at(b, j) - at(a, j);
            let dv = at(i, (j + 1).min(nv)) - at(i, j.saturating_sub(1));
            normals.push(du.cross(dv).normalize_or_zero());
        }
    }
    let centre = p.iter().sum::<Vec3>() / p.len() as f32;
    let flip = p.iter().zip(&normals).map(|(p, n)| (*p - centre).normalize_or_zero().dot(*n)).sum::<f32>() < 0.0;
    let mut m = CpuMesh::new();
    for (k, (pos, n)) in p.iter().zip(&normals).enumerate() {
        let n = if flip { -*n } else { *n };
        let n = if n.length_squared() < 0.5 { (*pos - centre).normalize_or(Vec3::Z) } else { n };
        m.vertices.push(Vertex {
            pos: pos.to_array(),
            normal: n.to_array(),
            uv: [(k % w) as f32 / nu as f32, (k / w) as f32 / nv as f32],
        });
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = (j * w + i) as u32;
            let (b, c, d) = (a + 1, a + 1 + w as u32, a + w as u32);
            m.indices.extend_from_slice(&if flip { [a, c, b, a, d, c] } else { [a, b, c, a, c, d] });
        }
    }
    m
}

/// Point and outward normal at arc fraction `u` of a rounded rectangle, plus the arc length there.
fn round_rect(size: [f32; 2], r: f32, u: f32) -> (Vec2, Vec2, f32) {
    let (hx, hy) = (size[0] * 0.5 - r, size[1] * 0.5 - r);
    let quarter = FRAC_PI_2 * r;
    let total = 4.0 * (hx + hy + quarter);
    let s0 = u.rem_euclid(1.0) * total;
    let mut s = s0;
    // Starts in the middle of the back so the seam never faces the camera.
    let runs = [
        (Vec2::new(0.0, hy), Vec2::X, hx),
        (Vec2::new(hx, hy), Vec2::NEG_Y, 2.0 * hy),
        (Vec2::new(hx, -hy), Vec2::NEG_X, 2.0 * hx),
        (Vec2::new(-hx, -hy), Vec2::Y, 2.0 * hy),
        (Vec2::new(-hx, hy), Vec2::X, hx),
    ];
    for (k, (start, dir, len)) in runs.into_iter().enumerate() {
        let n = Vec2::new(-dir.y, dir.x);
        if s <= len || k == 4 {
            return (start + dir * s.min(len) + n * r, n, s0);
        }
        s -= len;
        if s <= quarter {
            let a = s / r.max(1e-5);
            let nn = n * a.cos() + dir * a.sin();
            return (start + dir * len + nn * r, nn, s0);
        }
        s -= quarter;
    }
    unreachable!()
}

/// Soft box from `z0` up to `z1`, pushed outwards by `puff(point, outward, arc)`.
pub(crate) fn soft_box(size: [f32; 2], z0: f32, z1: f32, r: f32, res: [usize; 2], puff: impl Fn(Vec3, Vec2, f32) -> f32) -> CpuMesh {
    let edge = (r * 0.9).min((z1 - z0) * 0.45);
    let corner = r.max(0.02).min(size[0].min(size[1]) * 0.45);
    sheet(res[0], res[1], true, |u, v| {
        let (p, n, arc) = round_rect(size, corner, u);
        // 8 % of the rows for each cap and 10 % for each rounded edge.
        let arc_z = |a: f32| (edge * (1.0 - (a * FRAC_PI_2).cos()), edge * (1.0 - (a * FRAC_PI_2).sin()));
        let (z, inset, cap) = if v < 0.08 {
            (z0, edge, v / 0.08)
        } else if v < 0.18 {
            let (h, i) = arc_z((v - 0.08) / 0.10);
            (z0 + h, i, 1.0)
        } else if v <= 0.82 {
            (z0 + edge + (z1 - z0 - 2.0 * edge) * (v - 0.18) / 0.64, 0.0, 1.0)
        } else if v < 0.92 {
            let (h, i) = arc_z((0.92 - v) / 0.10);
            (z1 - h, i, 1.0)
        } else {
            (z1, edge, (1.0 - v) / 0.08)
        };
        let side = p - n * inset;
        let out = puff(Vec3::new(p.x, p.y, z), n, arc) * cap * (1.0 - inset / edge.max(1e-4)).max(0.0);
        let q = (side + n * out) * cap;
        Vec3::new(q.x, q.y, z)
    })
}

/// Soft crease along the segment `a`-`b`.
pub(crate) fn crease(p: Vec2, a: [f32; 2], b: [f32; 2], width: f32) -> f32 {
    let (a, b) = (Vec2::from(a), Vec2::from(b));
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
    let d = (p - a - ab * t).length() / (1.35 * width * (0.55 + 0.45 * (t * PI).sin()));
    // A ridge with a shallow valley beside it reads as folded cloth, not as a bump.
    (-d * d).exp() - 0.35 * (-(d - 1.7) * (d - 1.7) * 1.6).exp()
}

/// Folds of a sleeve or trouser leg. They die out at the joint (`dz` = height over it) and never sink
/// on the flanks, so the piece inside the joint stays hidden.
fn limb_folds(dz: f32, front: f32, flank: f32, n: Vec2) -> f32 {
    (front * n.y.abs() + flank.max(0.0) * n.x.abs()) * smooth(0.015, 0.075, dz.abs())
}

pub(crate) fn cloth(hex: &str) -> MaterialSpec {
    // Sheen without the coarse weave, which reads as plastic studs up close.
    let mut m = MaterialSpec::cloth(hex);
    m.detail_scale = 0.02;
    m
}

pub(crate) fn ribs(arc: f32, pitch: f32) -> f32 {
    (arc / pitch * PI).sin().abs().powf(0.7) - 0.6
}

// ---------- Hair ----------

/// Point on a cylinder around the head: `deg` 0 = nose, 90 = the actor's left (+X).
pub(crate) fn around(deg: f32, r: f32, z: f32) -> Vec3 {
    let a = deg.to_radians();
    Vec3::new(r * a.sin(), -r * a.cos(), z)
}

/// One sculpted lock: a curved horn with a soft off-centre crest and a needle tip.
/// `u` of the texture runs across it and `v` from root to tip.
pub(crate) fn lock(c: [Vec3; 4], width: f32, thick: f32, crest: f32) -> CpuMesh {
    const N: usize = 16;
    const PROFILE: [(f32, f32); 7] = [(-1.0, 0.0), (-0.72, 0.42), (-0.34, 0.76), (0.0, 1.0), (0.40, 0.70), (0.76, 0.34), (1.0, 0.0)];
    let mut m = CpuMesh::new();
    let mut rows: Vec<Vec<Vec3>> = Vec::with_capacity(N + 1);
    for i in 0..=N {
        let t = i as f32 / N as f32;
        let u = 1.0 - t;
        let p = c[0] * (u * u * u) + c[1] * (3.0 * u * u * t) + c[2] * (3.0 * u * t * t) + c[3] * (t * t * t);
        let d = ((c[1] - c[0]) * (u * u) + (c[2] - c[1]) * (2.0 * u * t) + (c[3] - c[2]) * (t * t)).normalize_or(Vec3::NEG_Z);
        let radial = Vec3::new(p.x, p.y, 0.10).normalize_or(Vec3::NEG_Y);
        let out = (radial - d * radial.dot(d)).normalize_or(Vec3::Z);
        let across = d.cross(out);
        let body = (0.80 + 0.20 * (t * 2.4).min(1.0)) * (1.0 - t.powf(1.9)).max(0.0) + 0.004;
        let mut row: Vec<Vec3> = PROFILE
            .iter()
            .map(|&(x, h)| {
                let x = x + crest * h * (1.0 - x.abs());
                p + across * (x * width * body) + out * (h * thick * body.powf(0.8))
            })
            .collect();
        row.push(p - out * (0.30 * thick * body)); // back
        rows.push(row);
    }
    let k = PROFILE.len() + 1;
    let facet = |i: usize, j: usize| {
        let (a, b) = (i.min(N - 1), (j + 1) % k);
        (rows[a][b] - rows[a][j]).cross(rows[a + 1][j] - rows[a][j]).normalize_or_zero()
    };
    // Orientation of the front facets.
    let sign = if facet(4, 3).dot(rows[4][3] - rows[4][k - 1]) < 0.0 { -1.0 } else { 1.0 };
    for i in 0..=N {
        for j in 0..k {
            let (own, prev, next) = (facet(i, j), facet(i, (j + k - 1) % k), facet(i, (j + 1) % k));
            for (col, other) in [(j, prev), ((j + 1) % k, next)] {
                // The crest and the outer edges stay crisp; everything else is round.
                let crisp = matches!(col, 0 | 3 | 6 | 7);
                let n = (own + other * if crisp { 0.35 } else { 1.0 }).normalize_or(own) * sign;
                let u = if col < 7 { col as f32 / 6.0 } else { 0.0 };
                m.vertices.push(Vertex { pos: rows[i][col].to_array(), normal: n.to_array(), uv: [u, i as f32 / N as f32] });
            }
        }
    }
    let w = 2 * k as u32;
    for i in 0..N as u32 {
        for j in 0..k as u32 {
            let a = i * w + 2 * j;
            let (b, c, d) = (a + 1, a + 1 + w, a + w);
            m.indices.extend_from_slice(&if sign > 0.0 { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] });
        }
    }
    m
}

/// Lock that leaves the beanie at angle `from` and ends at (`to`, `tip_r`, `tip_z`).
/// `sweep` bends its middle sideways (degrees) and `lift` pushes it off the head.
struct Tuft {
    from: f32,
    to: f32,
    tip: [f32; 2],
    width: f32,
    sweep: f32,
    lift: f32,
}

const fn tuft(from: f32, to: f32, tip: [f32; 2], width: f32, sweep: f32, lift: f32) -> Tuft {
    Tuft { from, to, tip, width, sweep, lift }
}

impl Tuft {
    fn mesh(&self, root_z: f32, crest: f32) -> CpuMesh {
        let [r, z] = self.tip;
        let mid = |k: f32| self.from + (self.to - self.from) * k;
        // Tips that end away from the head hug it first and flick out at the end.
        let flick = ((r - 0.335) / 0.09).clamp(0.0, 1.0);
        let root_z = root_z - 0.055 * flick;
        let drop = root_z - z;
        lock(
            [
                around(self.from, 0.292 + self.lift * 0.6, root_z),
                around(mid(0.22) + self.sweep * 0.7, 0.325 + self.lift, root_z - drop * 0.24),
                around(mid(0.62) + self.sweep, 0.322 + self.lift * 0.8 + (r - 0.31).max(0.0) * 0.20, root_z - drop * (0.70 + 0.22 * flick)),
                around(self.to, r, z),
            ],
            self.width,
            self.width * 0.40,
            crest,
        )
    }
}

fn hair() -> (CpuMesh, CpuMesh, CpuMesh) {
    // Fringe and temples, measured on the reference: outer layer first.
    const FRONT: [Tuft; 28] = [
        tuft(-31.0, -20.0, [0.322, 0.372], 0.046, -6.0, 0.01),
        tuft(-19.0, -4.0, [0.326, 0.300], 0.050, -3.0, 0.02),
        tuft(-6.0, 5.0, [0.318, 0.284], 0.048, -7.0, 0.012),
        tuft(9.0, -13.0, [0.334, 0.318], 0.043, 7.0, 0.03),
        tuft(14.0, 9.0, [0.322, 0.372], 0.045, 6.0, 0.014),
        tuft(27.0, 31.0, [0.322, 0.378], 0.046, -6.0, 0.016),
        tuft(38.0, 49.0, [0.326, 0.232], 0.054, 8.0, 0.02),
        tuft(50.0, 58.0, [0.33, 0.196], 0.059, 7.0, 0.026),
        tuft(-41.0, -50.0, [0.326, 0.33], 0.055, 6.0, 0.02),
        tuft(-50.0, -55.0, [0.328, 0.245], 0.057, -6.0, 0.024),
        tuft(-61.0, -62.0, [0.33, 0.182], 0.057, -6.0, 0.02),
        tuft(11.0, -3.0, [0.358, 0.476], 0.032, 4.0, 0.04),
        tuft(-27.0, -12.0, [0.36, 0.488], 0.028, -5.0, 0.046),
        tuft(24.0, 32.0, [0.36, 0.492], 0.028, 5.0, 0.042),
        tuft(20.0, 16.0, [0.34, 0.42], 0.039, 5.0, 0.034),
        tuft(-36.0, -27.0, [0.344, 0.43], 0.039, -5.0, 0.034),
        tuft(43.0, 62.0, [0.392, 0.44], 0.042, -3.0, 0.048),
        tuft(-46.0, -70.0, [0.42, 0.44], 0.045, 3.0, 0.046),
        tuft(-60.0, -78.0, [0.452, 0.362], 0.050, 3.0, 0.044),
        tuft(-66.0, -80.0, [0.408, 0.292], 0.054, 4.0, 0.04),
        tuft(-74.0, -84.0, [0.36, 0.262], 0.054, 4.0, 0.036),
        tuft(-80.0, -88.0, [0.346, 0.196], 0.054, 4.0, 0.028),
        tuft(62.0, 80.0, [0.462, 0.366], 0.050, -3.0, 0.046),
        tuft(68.0, 82.0, [0.436, 0.3], 0.054, -4.0, 0.042),
        tuft(74.0, 84.0, [0.398, 0.262], 0.054, -4.0, 0.04),
        tuft(76.0, 88.0, [0.384, 0.212], 0.054, -4.0, 0.034),
        tuft(68.0, 72.0, [0.34, 0.146], 0.057, 5.0, 0.026),
        tuft(84.0, 96.0, [0.35, 0.15], 0.054, -4.0, 0.026),
    ];
    let mut front = CpuMesh::new();
    // Under layer: closes the forehead between the long locks.
    for i in 0..11 {
        let deg = -50.0 + i as f32 * 10.0;
        let t = tuft(deg, deg + (hash01(5, i, 0) - 0.5) * 14.0, [0.304, 0.435 + hash01(5, i, 1) * 0.040], 0.047, 0.0, -0.006);
        front.append_transformed(&t.mesh(0.600, 0.3), Mat4::IDENTITY);
    }
    for (i, t) in FRONT.iter().enumerate() {
        front.append_transformed(&t.mesh(0.610, if i % 2 == 0 { 0.32 } else { -0.28 }), Mat4::IDENTITY);
    }
    // Back: two staggered layers; the outer one flicks out.
    let mut back = CpuMesh::new();
    for (n, r, z, width, lift) in [(13, 0.318, 0.075, 0.074, 0.014), (12, 0.372, 0.150, 0.068, 0.034), (10, 0.408, 0.270, 0.058, 0.046)] {
        for i in 0..n {
            let h = |k: u32| hash01(77, (n * 31 + i) as u32, k) - 0.5;
            let deg = 98.0 + (i as f32 + 0.5 + h(1) * 0.4) / n as f32 * 164.0;
            let t = tuft(deg, deg + h(2) * 16.0, [r + h(3) * 0.03, z + h(4) * 0.07], width * (1.0 + h(5) * 0.2), h(6) * 14.0, lift);
            back.append_transformed(&t.mesh(0.580, h(7) * 0.8), Mat4::IDENTITY);
        }
    }
    // Hair close to the scalp, so no skin shows between the locks. It stops at the temples.
    let scalp = sheet(48, 10, true, |u, v| {
        let deg = u * 360.0 - 180.0;
        let low = 0.520 - 0.365 * smooth(52.0, 84.0, deg.abs());
        around(deg, 0.285 + 0.010 * (v * PI).sin(), 0.640 + (low - 0.640) * v)
    });
    (front, back, scalp)
}

// ---------- Clothes ----------

/// Knit beanie on the head bone. `fit` above 1 is a size too big: wider, and further down the forehead.
pub(crate) fn beanie(fit: f32) -> CpuMesh {
    const RIBS: f32 = 46.0;
    // (radius, height) from the inside of the cuff, up its outside, over the fold and up the crown.
    let profile = |v: f32| -> (f32, f32, f32) {
        let mix = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        if v < 0.06 {
            let (r, z) = mix((0.300, -0.060), (0.352, -0.088), v / 0.06);
            (r, z, 0.3)
        } else if v < 0.42 {
            // Rolled cuff: a flat oval.
            let a = -FRAC_PI_2 + (v - 0.06) / 0.36 * PI;
            (0.352 + 0.044 * a.cos().max(0.0).powf(0.42), 0.090 * a.sin().signum() * a.sin().abs().powf(0.85), 1.0)
        } else {
            let a = (v - 0.42) / 0.58 * FRAC_PI_2;
            (0.350 * a.cos().max(0.0).powf(0.84) + 0.002, 0.066 + 0.345 * a.sin(), 1.0 - smooth(0.80, 1.0, v) * 0.75)
        }
    };
    let shape = sheet(46 * 7, 120, true, |u, v| {
        let (r, z, amp) = profile(v);
        let a = u * TAU;
        let phase = (a * RIBS * 0.5).sin().abs();
        let rib = phase.powf(0.62) - 0.62;
        // Stitches: little V rows riding on every rib.
        let stitch = ((v * 74.0 + phase * 1.1) * PI).sin() * phase * 0.0014;
        let wobble = 0.0045 * (a * 3.0 + v * 7.0).sin() + 0.003 * (a * 7.0 - v * 11.0).sin();
        let k = r + (rib * 0.0125 + stitch + wobble * smooth(0.4, 0.6, v)) * amp * (r / 0.35).min(1.0);
        // Loose top: leans back and to one side, with a dent where the cloth gives way.
        let h = ((z - 0.05) / 0.34).max(0.0);
        let dent = crease(Vec2::new(a - 5.05, z), [-0.7, 0.20], [0.7, 0.13], 0.05) * 0.018 * smooth(0.42, 0.55, v);
        Vec3::new((k - dent) * a.sin() * 1.02 + 0.045 * h * h, -(k - dent) * a.cos() + 0.055 * h * h, z)
    });
    let mut m = CpuMesh::new();
    m.append_transformed(&shape, beanie_place(fit));
    m
}

/// Where the beanie sits on the head.
fn beanie_place(fit: f32) -> Mat4 {
    trs_deg([0.006, 0.036, 0.572 - 0.10 * (fit - 1.0)], [-14.0, 6.0, 0.0], [fit; 3])
}

/// Hoodie in a main and a darker colour.
pub(crate) fn torso_items(out: &mut Vec<(CpuMesh, MaterialSpec)>, strings: &mut Vec<(CpuMesh, MaterialSpec)>, [main, dark]: [&str; 2]) {
    let green = cloth(main);
    let front = -TORSO[1] * 0.5;
    let folds = |p: Vec3, n: Vec2, _| {
        let q = Vec2::new(p.x, p.z);
        let m = Vec2::new(-p.x, p.z);
        let f = crease(q, [0.35, 0.66], [0.20, 0.47], 0.034) * 0.9
            + crease(m, [0.35, 0.63], [0.23, 0.50], 0.030) * 0.8
            + crease(q, [0.36, 0.50], [0.24, 0.37], 0.028) * 0.7
            + crease(m, [0.36, 0.44], [0.27, 0.34], 0.026) * 0.7
            + crease(q, [0.12, 0.42], [-0.05, 0.38], 0.030) * 0.35;
        let side = crease(Vec2::new(p.y, p.z), [-0.14, 0.55], [0.12, 0.44], 0.035) + crease(Vec2::new(p.y, p.z), [-0.12, 0.30], [0.14, 0.36], 0.035);
        let blouse = 0.012 * (1.0 - smooth(0.08, 0.26, p.z));
        f * 0.0062 * n.y.abs() + side * 0.005 * n.x.abs() + blouse
    };
    out.push((soft_box(TORSO, 0.045, 0.845, 0.038, [200, 110], folds), green.clone()));
    // Ribbed hem.
    let hem = [TORSO[0] + 0.012, TORSO[1] + 0.012];
    out.push((soft_box(hem, 0.0, 0.098, 0.050, [520, 26], |_, _, arc| 0.0042 * ribs(arc, 0.0235)), cloth(dark)));

    // Kangaroo pocket with double-stitched slanted openings.
    let pocket = sheet(110, 60, false, |u, v| {
        let half = 0.262 - 0.082 * smooth(0.12, 1.0, v).powf(0.85);
        let (x, z) = ((u * 2.0 - 1.0) * half, 0.098 + 0.245 * v);
        let edge = ((1.0 - (u * 2.0 - 1.0).abs()) * half).min((1.0 - v) * 0.245);
        let stitch = |at: f32| (-((edge - at) / 0.0034).powi(2)).exp();
        let puff = 0.017 * smooth(0.0, 0.009, edge) + 0.006 * (v * PI).sin() * (1.0 - (u * 2.0 - 1.0).powi(2))
            - 0.0042 * (stitch(0.018) + stitch(0.030) * 0.7)
            + 0.004 * crease(Vec2::new(x, z), [0.16, 0.13], [0.02, 0.21], 0.03)
            + 0.004 * crease(Vec2::new(-x, z), [0.17, 0.14], [0.04, 0.19], 0.028);
        Vec3::new(x, front - 0.010 + 0.012 * (1.0 - smooth(0.0, 0.006, edge)) - puff, z)
    });
    out.push((pocket, green.clone()));

    // White T-shirt in the neck opening.
    out.push((soft_box([0.24, 0.10], 0.735, 0.895, 0.03, [60, 24], |_, _, _| 0.0), cloth("e9e9ec")));
    let last = out.len() - 1;
    let mut tee = CpuMesh::new();
    tee.append_transformed(&out[last].0, trs_deg([0.0, front + 0.043, 0.0], [0.0; 3], [1.0; 3]));
    out[last].0 = tee;

    // Hood: a thick folded collar, open in a V at the front and piled up behind the neck.
    let collar = |lift: f32, grow: f32, fat: f32| {
        sheet(120, 28, true, move |u, v| {
            let a = u * TAU; // 0 = back
            // Both sides run down and meet in a point on the chest.
            let vee = (1.0 - (a - PI).abs() / 1.25).max(0.0).powf(1.15);
            let fwd = 0.5 - 0.5 * a.cos();
            // Squarer at the front, so it lies on the chest instead of sinking into it.
            let depth = if a.cos() < 0.0 { -(-a.cos()).powf(0.55) } else { a.cos() };
            let c = Vec3::new(a.sin() * (0.292 + grow), depth * (0.232 + grow) + 0.018 - 0.012 * vee, 0.0);
            let z = 0.915 + lift - 0.025 * fwd - 0.142 * vee;
            let out_dir = Vec3::new(a.sin(), a.cos(), 0.0);
            let tall = (0.092 - 0.012 * fwd - 0.042 * vee) * fat;
            let thick = (0.054 - 0.006 * fwd - 0.020 * vee) * fat;
            let b = v * TAU;
            let fold = 1.0 + 0.07 * (a * 5.0 + b).sin() * (1.0 - vee) + 0.05 * (a * 9.0 - 2.0 * b).sin() * (1.0 - fwd);
            // Slopes outwards towards the shoulders.
            let (o, h) = (b.cos() * thick * fold, b.sin() * tall * fold);
            c + out_dir * (o - h * 0.30) + Vec3::Z * (z + h)
        })
    };
    out.push((collar(-0.012, 0.0, 1.0), green.clone()));
    let bag = sheet(60, 36, true, |u, v| {
        let (a, b) = (u * TAU, (v - 0.5) * PI);
        let p = Vec3::new(a.cos() * b.cos() * 0.285, a.sin() * b.cos() * 0.105, b.sin() * 0.185);
        let fold = 1.0 + 0.05 * (p.x * 26.0 + p.z * 18.0).sin();
        Vec3::new(p.x * fold, p.y * fold + 0.205, p.z + 0.765 + 0.25 * p.x * p.x)
    });
    out.push((bag, green));

    let steel = MaterialSpec::solid("c9ced4", 0.55, 0.30);
    for s in [-1.0_f32, 1.0] {
        let x = s * 0.108;
        let put = |m: &CpuMesh, loc: [f32; 3], rot: [f32; 3]| {
            let mut o = CpuMesh::new();
            o.append_transformed(m, trs_deg(loc, rot, [1.0; 3]));
            o
        };
        out.push((put(&torus(0.017, 0.0055, 20, 10), [x, front - 0.054, 0.768], [90.0, 0.0, 0.0]), steel.clone()));
        // Round cord hanging from the eyelet.
        let cord = sheet(12, 40, true, |u, v| {
            let a = u * TAU;
            let r = 0.0125 * (1.0 + 0.05 * (v * 130.0 + a).sin());
            let y = front - 0.056 - 0.010 * (v * PI).sin() + 0.030 * v;
            Vec3::new(x + s * 0.012 * (v * PI).sin() + r * a.cos(), y + r * a.sin(), 0.770 - 0.300 * v)
        });
        strings.push((cord, cloth("eef0f2")));
        strings.push((put(&cylinder(0.0105, 0.040, 12), [x, front - 0.027, 0.452], [0.0; 3]), steel.clone()));
    }
}

/// One brace: a ribbon from the front clip over the shoulder and down the back, with its buckle.
fn brace(side: f32) -> Vec<(CpuMesh, MaterialSpec)> {
    const HALF: f32 = 0.036;
    const THICK: f32 = 0.013;
    let (hy, top, r) = (TORSO[1] * 0.5, 0.855_f32, 0.040_f32);
    let (rise, arc, flat) = (top - r - 0.060, FRAC_PI_2 * r, 2.0 * (hy - r));
    let total = 2.0 * (rise + arc) + flat;
    // Side view of the torso: up the front, round the shoulder and down the back.
    let path = move |s: f32| -> (Vec2, Vec2) {
        let half = s.min(total - s);
        let (p, n) = if half < rise {
            (Vec2::new(-hy, 0.060 + half), Vec2::NEG_X)
        } else if half < rise + arc {
            let a = (half - rise) / r;
            let n = Vec2::new(-a.cos(), a.sin());
            (Vec2::new(-hy + r, top - r) + n * r, n)
        } else {
            (Vec2::new(-hy + r + half - rise - arc, top), Vec2::Y)
        };
        if s * 2.0 > total { (p * Vec2::new(-1.0, 1.0), n * Vec2::new(-1.0, 1.0)) } else { (p, n) }
    };
    let strap = sheet(40, 220, true, move |u, v| {
        let (p, n) = path(v * total);
        let a = u * TAU;
        // Flat ribbon with rounded edges and a stitched groove along each one.
        let sq = |x: f32, e: f32| x.signum() * x.abs().powf(e);
        let x = sq(a.sin(), 0.45) * HALF;
        let groove = 0.0030 * (-((x.abs() - HALF * 0.72) / 0.0032).powi(2)).exp();
        let h = (sq(a.cos(), 0.35) * 0.5 + 0.5) * THICK - if a.cos() > 0.0 { groove } else { 0.0 };
        // Behind, both braces lean towards the spine.
        let back = smooth(0.5, 1.0, v);
        let q = p + n * h;
        Vec3::new(side * (0.232 - 0.085 * back) + x, q.x, q.y)
    });
    let gold = MaterialSpec::solid("d9a93a", 0.30, 0.28).with_clearcoat(0.7);
    let plate = |size: [f32; 2], z: [f32; 2], x: f32, y: f32| {
        let mut m = CpuMesh::new();
        m.append_transformed(&soft_box(size, z[0], z[1], size[1] * 0.45, [60, 24], |_, _, _| 0.0), trs_deg([x, y, 0.0], [0.0; 3], [1.0; 3]));
        m
    };
    let x = side * 0.232;
    vec![
        (strap, cloth(KNIT)),
        (plate([0.104, 0.030], [0.262, 0.352], x, -hy - 0.012), gold.clone()),
        (plate([0.070, 0.020], [0.279, 0.335], x, -hy - 0.021), MaterialSpec::solid("1a1a1e", 0.05, 0.40)),
        (plate([0.084, 0.032], [0.030, 0.096], x, -hy - 0.010), gold.clone()),
        (plate([0.084, 0.032], [0.030, 0.096], side * 0.147, hy + 0.010), gold),
    ]
}

fn placed(m: &CpuMesh, loc: [f32; 3], rot: [f32; 3]) -> CpuMesh {
    let mut o = CpuMesh::new();
    o.append_transformed(m, trs_deg(loc, rot, [1.0; 3]));
    o
}

/// White shirt with collar and button line, tucked into the waistband when there are `trousers`.
fn shirt_items(trousers: Option<&str>) -> Vec<(CpuMesh, MaterialSpec)> {
    let front = -TORSO[1] * 0.5;
    // Tucked in, the button line ends at the waistband.
    let low = if trousers.is_some() { 0.095 } else { 0.02 };
    let mut v = vec![
        (soft_box(TORSO, 0.0, 0.850, 0.040, [180, 100], crate::vecino::body_folds(0.0)), cloth(SHIRT)),
        (soft_box([0.27, 0.25], 0.80, 0.895, 0.10, [60, 20], |_, _, _| 0.0), skin()),
        (placed(&soft_box([0.082, 0.018], low, 0.80, 0.008, [24, 30], |_, _, _| 0.0), [0.0, front - 0.003, 0.0], [0.0; 3]), cloth(SHIRT)),
    ];
    // Collar: a band round the neck and two points folded over it.
    let mut band = CpuMesh::new();
    band.append_transformed(&torus(0.212, 0.030, 48, 14), trs_deg([0.0, 0.0, 0.862], [0.0; 3], [1.0, 0.88, 1.0]));
    v.push((band, cloth(SHIRT)));
    for s in [-1.0_f32, 1.0] {
        // Closed sheet with real thickness: the points stand off the chest and cast a shadow.
        let flap = sheet(28, 24, true, |u, w| {
            let a = u * TAU;
            let sq = |x: f32, e: f32| x.signum() * x.abs().powf(e);
            let (across, out) = (0.5 + 0.5 * sq(a.sin(), 0.6), sq(a.cos(), 0.6));
            // The front edges part as they go down, and each ends in a point.
            let x = 0.010 + 0.205 * across + 0.062 * w * (1.0 - across);
            let drop = (0.165 - 0.120 * across) * w;
            let thick = 0.013 * (1.0 - w.powi(8)).max(0.0).sqrt();
            Vec3::new(s * x, front - 0.024 - 0.014 * (w * PI * 0.7).sin() + 0.075 * across * across - out * thick, 0.880 - 0.012 * across - drop)
        });
        v.push((flap, cloth(SHIRT)));
    }
    let mut buttons = CpuMesh::new();
    for k in 0..4 {
        buttons.append_transformed(&cylinder(0.016, 0.010, 18), trs_deg([0.0, front - 0.016, 0.175 + 0.155 * k as f32], [90.0, 0.0, 0.0], [1.0; 3]));
    }
    v.push((buttons, MaterialSpec::solid(KNIT, 0.0, 0.32).with_clearcoat(0.5)));
    if let Some(hex) = trousers {
        v.push((soft_box([TORSO[0] + 0.016, TORSO[1] + 0.016], -0.004, 0.112, 0.044, [140, 16], |_, _, _| 0.0), cloth(hex)));
    }
    v
}

/// Bow tie under the collar.
fn bow_tie(hex: &str) -> Vec<(CpuMesh, MaterialSpec)> {
    let y = -TORSO[1] * 0.5 - 0.050;
    let mut m = CpuMesh::new();
    for s in [-1.0_f32, 1.0] {
        let wing = sheet(40, 40, true, |u, v| {
            let a = u * TAU;
            let sq = |x: f32, e: f32| x.signum() * x.abs().powf(e);
            // Pinched at the knot, open at the end.
            let close = (1.0 - (2.0 * v - 1.0).max(0.0).powi(10)).sqrt();
            let h = (0.024 + 0.046 * smooth(0.0, 0.85, v)) * close;
            let t = (0.014 + 0.014 * (v * PI).sin()) * close;
            let pleat = 0.004 * (a.sin() * 7.0).cos() * (1.0 - v);
            Vec3::new(s * (0.012 + 0.118 * v), y - sq(a.cos(), 0.8) * (t + pleat), 0.792 + sq(a.sin(), 0.7) * h)
        });
        m.append_transformed(&wing, Mat4::IDENTITY);
    }
    let knot = placed(&soft_box([0.050, 0.046], 0.764, 0.820, 0.016, [40, 16], |_, _, _| 0.0), [0.0, y - 0.004, 0.0], [0.0; 3]);
    vec![(m, cloth(hex)), (knot, cloth(hex))]
}

/// Gold box pinned to the cuff of the beanie, in the space of the head.
fn badge(fit: f32) -> Vec<(CpuMesh, MaterialSpec)> {
    let deg = 24.0_f32;
    let on_cuff = beanie_place(fit) * trs_deg([0.402 * deg.to_radians().sin(), -0.402 * deg.to_radians().cos(), 0.0], [90.0, 0.0, deg], [1.0; 3]);
    let put = |m: &CpuMesh, mat: MaterialSpec| {
        let mut o = CpuMesh::new();
        o.append_transformed(m, on_cuff);
        (o, mat.worn_as_hat())
    };
    let gold = || MaterialSpec::solid("d9a93a", 0.30, 0.28).with_clearcoat(0.7);
    let bar = |size: [f32; 2], at: f32| placed(&soft_box(size, 0.010, 0.026, 0.006, [32, 8], |_, _, _| 0.0), [0.0, at, 0.0], [0.0; 3]);
    let mut letter = bar([0.022, 0.066], 0.0);
    for at in [-0.030, 0.030] {
        letter.append_transformed(&bar([0.052, 0.018], at), Mat4::IDENTITY);
    }
    vec![
        put(&soft_box([0.122, 0.122], -0.014, 0.012, 0.022, [60, 10], |_, _, _| 0.0), gold()),
        put(&soft_box([0.096, 0.096], -0.010, 0.0155, 0.014, [50, 10], |_, _, _| 0.0), MaterialSpec::solid("f6f4ec", 0.0, 0.35)),
        put(&letter, MaterialSpec::solid(KNIT, 0.0, 0.35)),
    ]
}

/// Smooth body part from `z0` to `z1`.
fn body(size: [f32; 2], z0: f32, z1: f32) -> (CpuMesh, MaterialSpec) {
    (soft_box(size, z0, z1, 0.040, [120, 80], |_, _, _| 0.0), skin())
}

pub(crate) fn arm_items(side: f32, [main, dark]: [&str; 2], hand: MaterialSpec) -> Vec<(CpuMesh, MaterialSpec)> {
    let extra = 0.753 * (BUILD.arm - 1.0);
    let elbow = before(-UPPER_ARM * BUILD.arm, ARM_ZONE, extra);
    let folds = |p: Vec3, n: Vec2, _| {
        let q = Vec2::new(p.x * side, p.z);
        let s = Vec2::new(p.y, p.z);
        let f = crease(q, [-0.17, -0.36], [0.05, -0.43], 0.030)
            + crease(q, [0.17, -0.40], [-0.02, -0.50], 0.030)
            + crease(q, [-0.16, -0.52], [0.08, -0.54], 0.024) * 0.7
            + crease(q, [0.16, -0.10], [0.06, -0.24], 0.034) * 0.6;
        let g = crease(s, [-0.17, -0.34], [0.06, -0.42], 0.032) + crease(s, [0.18, -0.46], [-0.06, -0.51], 0.028) + crease(s, [-0.17, -0.14], [-0.02, -0.25], 0.034) * 0.6;
        // The sleeve gathers a little above the cuff.
        let gather = 0.004 * smooth(-0.42, -0.55, p.z);
        limb_folds(p.z - elbow, f, g, n) * 0.0066 + gather
    };
    let mut v = vec![
        (soft_box(SLEEVE, -0.605, 0.0, 0.036, [170, 100], folds), cloth(main)),
        (soft_box([SLEEVE[0] + 0.004, SLEEVE[1] + 0.004], -0.686, -0.574, 0.036, [400, 24], |_, _, arc| 0.0040 * ribs(arc, 0.0225)), cloth(dark)),
        (soft_box([SLEEVE[0] - 0.018, SLEEVE[1] - 0.018], -0.830, -0.640, 0.036, [90, 40], |_, _, _| 0.0), hand),
    ];
    v.iter_mut().for_each(|(m, _)| lengthen(m, ARM_ZONE, extra));
    v
}

pub(crate) fn leg_items(build: Build, side: f32, [trousers, shoes]: [&str; 2]) -> Vec<(CpuMesh, MaterialSpec)> {
    let extra = build.hip() - 0.86;
    let knee = before(-THIGH * build.leg, LEG_ZONE, extra);
    let black = cloth(trousers);
    let shoe = MaterialSpec::solid(shoes, 0.0, 0.50);
    let folds = |p: Vec3, n: Vec2, _| {
        let q = Vec2::new(p.x * side, p.z);
        let s = Vec2::new(p.y, p.z);
        let f = crease(q, [-0.15, -0.38], [0.06, -0.44], 0.030) + crease(q, [0.15, -0.60], [-0.05, -0.655], 0.026) + crease(q, [-0.15, -0.66], [0.04, -0.69], 0.022);
        let g = crease(s, [-0.17, -0.40], [0.08, -0.46], 0.032) + crease(s, [0.17, -0.62], [-0.08, -0.67], 0.026);
        limb_folds(p.z - knee, f, g, n) * 0.0060 + 0.008 * smooth(-0.55, -0.69, p.z)
    };
    let mut v = vec![(soft_box(TROUSER, -0.715, 0.0, 0.036, [150, 100], folds), black)];
    // Upper: high at the heel, sloping to a round toe.
    let place = |m: CpuMesh, y: f32| {
        let mut o = CpuMesh::new();
        o.append_transformed(&m, trs_deg([0.0, y, 0.0], [0.0; 3], [1.0; 3]));
        o
    };
    let mut upper = place(soft_box([0.350, 0.480], -0.815, -0.655, 0.085, [110, 50], |_, _, _| 0.0), -0.040);
    for q in &mut upper.vertices {
        let toe = smooth(-0.06, -0.27, q.pos[1]);
        let z = q.pos[2] + 0.815;
        q.pos[2] = -0.815 + z * (1.0 - 0.46 * toe);
        q.pos[0] *= 1.0 - 0.10 * toe * toe;
        let n = Vec3::from(q.normal);
        q.normal = (n + Vec3::NEG_Y * 0.5 * n.z.max(0.0) * smooth(-0.04, -0.12, q.pos[1]) * (1.0 - smooth(-0.22, -0.28, q.pos[1]))).normalize().to_array();
    }
    v.push((upper, shoe.clone()));
    v.push((place(soft_box([0.376, 0.512], -0.858, -0.800, 0.095, [110, 26], |p, _, _| 0.004 * smooth(-0.815, -0.845, p.z)), -0.040), MaterialSpec::solid("131316", 0.0, 0.62)));
    // Laces.
    for (y, z, w) in [(-0.150, -0.676, 0.088), (-0.182, -0.694, 0.082), (-0.214, -0.716, 0.074)] {
        for s in [-1.0_f32, 1.0] {
            let lace = sheet(10, 14, true, |u, v| {
                let (a, x) = (u * TAU, v * 2.0 - 1.0);
                let r = 0.0085 * (1.0 - x.powi(8)).max(0.0).sqrt();
                Vec3::new(x * w, y + s * x * 0.013 + r * a.cos(), z - 0.030 * x * x + r * a.sin())
            });
            v.push((lace, MaterialSpec::solid("2c2c31", 0.0, 0.7)));
        }
    }
    v.iter_mut().for_each(|(m, _)| lengthen(m, LEG_ZONE, extra));
    v
}

pub(crate) fn skin() -> MaterialSpec {
    MaterialSpec::skin("cdd0d3")
}

// ---------- Actor ----------

pub fn try_build(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    faces_dir: &Path,
    textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<BuiltActor> {
    if spec.kind != KIND {
        return None;
    }
    let head = rig_heads.get("isco_v2").or_else(|| rig_heads.values().next())?;
    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();
    let mut put = |bone: BoneId, items: Vec<(CpuMesh, MaterialSpec)>| {
        pieces.extend(items.into_iter().map(|(mesh, mut mat)| {
            crate::models::anchor_surface(&mut mat);
            (bone, MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY })
        }));
    };

    let hair_tex = "acad_hair:isco4".to_string();
    textures.push((hair_tex.clone(), PathBuf::new(), false));
    let strands = MaterialSpec::textured("ffffff", &hair_tex, 0.0, 0.62).with_surface(surface::SKIN, 1.0, 0.0).worn_as_hair();
    let (front, back, scalp) = hair();
    // `beanie_fit`: 1 is his own size; 1.2, somebody else's.
    let fit = spec.opts.get("beanie_fit").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    put(BoneId::Head, vec![(head.head_mesh.clone(), skin()), (front, strands.clone()), (scalp, MaterialSpec::skin("a9a6b6").worn_as_hair()), (beanie(fit), cloth(KNIT).worn_as_hat())]);
    put(BoneId::HairSec, vec![(back, strands)]);
    // Details that go with any outfit: a coloured lock in the fringe and a pin on the beanie.
    if let Some(hex) = text(spec, "streak") {
        let mut m = CpuMesh::new();
        for t in [tuft(9.0, -13.5, [0.340, 0.312], 0.034, 7.0, 0.036), tuft(15.0, 6.0, [0.336, 0.362], 0.030, 6.0, 0.030), tuft(39.0, 50.0, [0.336, 0.240], 0.034, 8.0, 0.030)] {
            m.append_transformed(&t.mesh(0.610, 0.3), Mat4::IDENTITY);
        }
        put(BoneId::Head, vec![(m, MaterialSpec::textured(hex, &hair_tex, 0.0, 0.62).with_surface(surface::SKIN, 1.0, 0.0).worn_as_hair())]);
    }
    if spec.opts.get("badge").and_then(|v| v.as_bool()) == Some(true) {
        put(BoneId::Head, badge(fit));
    }

    let outfit = Outfit::of(spec);
    let (mut torso, mut strings) = (Vec::new(), Vec::new());
    match outfit {
        Outfit::Hoodie => torso_items(&mut torso, &mut strings, GREEN),
        Outfit::Shirt => torso.extend(shirt_items(trousers(spec)).into_iter().chain(text(spec, "tie").map(bow_tie).unwrap_or_default())),
        Outfit::Plain => torso.push(body(TORSO, 0.0, 0.855)),
    }
    if outfit != Outfit::Hoodie {
        torso.extend([-1.0, 1.0].into_iter().flat_map(brace));
    }
    let extra = 0.855 * (BUILD.torso - 1.0);
    torso.iter_mut().for_each(|(m, _)| lengthen(m, TORSO_ZONE, extra));
    // The cords hang from the collar with their own length.
    strings.iter_mut().flat_map(|(m, _)| &mut m.vertices).for_each(|v| v.pos[2] += extra);
    let long = |part: (CpuMesh, MaterialSpec), zone: [f32; 2], extra: f32| {
        let mut v = vec![part];
        lengthen(&mut v[0].0, zone, extra);
        v
    };
    let arm = |s: f32| match outfit {
        Outfit::Hoodie => arm_items(s, GREEN, skin()),
        Outfit::Shirt => crate::vecino::sleeve(s, true, SHIRT, text(spec, "cuff_color").unwrap_or(SHIRT), &skin()),
        Outfit::Plain => long(body(SLEEVE, -0.830, 0.0), ARM_ZONE, 0.753 * (BUILD.arm - 1.0)),
    };
    let build = Build::of_actor(spec);
    let leg = |s: f32| match (outfit, trousers(spec)) {
        (Outfit::Hoodie, _) => leg_items(build, s, BLACK),
        (Outfit::Shirt, Some(hex)) => leg_items(build, s, [hex, text(spec, "shoes").unwrap_or("f4f3ef")]),
        _ => long(body(TROUSER, -0.860, 0.0), LEG_ZONE, build.hip() - 0.86),
    };
    put(BoneId::Torso, torso);
    put(BoneId::ScarfSec, strings);
    put(BoneId::ArmL, arm(-1.0));
    put(BoneId::ArmR, arm(1.0));
    put(BoneId::LegL, leg(-1.0));
    put(BoneId::LegR, leg(1.0));

    // `tears_window` works as on the rest of the cast.
    let mut timed_pieces = Vec::new();
    if let Some([a, b]) = spec.opts.get("tears_window").and_then(|v| v.as_array()).and_then(|v| Some([v.first()?.as_u64()? as u32, v.get(1)?.as_u64()? as u32])) {
        let mut m = CpuMesh::new();
        for x in [-0.15_f32, 0.15] {
            m.append_transformed(&uv_sphere(0.026, [0.85, 0.55, 1.45], 12, 10, false), trs_deg([x, -0.240, 0.215], [0.0; 3], [1.0; 3]));
        }
        timed_pieces.push((BoneId::Head, Some([a, b]), MeshPiece { mesh: m, mat: MaterialSpec::emissive("86e8ff", 0.0, 0.12, 1.25), local_mat: Mat4::IDENTITY }));
    }

    let faces = if spec.faces.is_empty() { vec![(0, "baam_classic_happy".to_string())] } else { spec.faces.clone() };
    let face_keys = faces
        .into_iter()
        .map(|(f, name)| {
            let file = baam_face(&name);
            let key = format!("bface:isco4:{file}");
            textures.push((key.clone(), faces_dir.join(format!("{file}.png")), false));
            (f, key)
        })
        .collect();

    // The drawings are square and the decal is wider than tall: narrow them back to their shape.
    let mut face_mesh = head.face_mesh.clone();
    // They also sit a little lower, so the fringe does not cover the eyes.
    face_mesh.vertices.iter_mut().for_each(|v| v.uv = [0.5 + (v.uv[0] - 0.5) * 1.20, v.uv[1] - 0.055]);

    let hand_props = spec
        .props
        .iter()
        .map(|p| {
            let bone = if p.side == "L" { BoneId::PalmL } else { BoneId::PalmR };
            (bone, p.window, build_hand_prop_pieces(&p.model, p.offset.map(|v| v as f32), p.rotation.map(|v| v as f32), p.size as f32))
        })
        .collect();
    let anchors = spec.anchors.iter().map(|(n, a)| (n.clone(), (BoneId::from_name(&a.bone), Vec3::from(a.offset.map(|v| v as f32))))).collect();

    Some(BuiltActor {
        name: spec.name.clone(),
        stage_origin,
        base_loc: Vec3::from(spec.loc.map(|v| v as f32)),
        base_yaw: spec.yaw as f32,
        size: spec.size as f32,
        window: spec.window,
        pieces,
        arm_r_burn_swap: None,
        timed_pieces,
        chest_star: None,
        face_mesh,
        face_keys,
        wrist_digit: None,
        hand_props,
        anchors,
    })
}

// ---------- Painted textures ----------

/// ISCO wears the Baam faces. Names from his earlier packs give the closest one.
fn baam_face(name: &str) -> &str {
    match name.strip_prefix("isco_v4_").or_else(|| name.strip_prefix("isco_v2_")) {
        Some("smile") => "baam_classic_happy",
        Some("happy_laugh" | "laugh") => "baam_crying_laugh",
        Some("smug") => "baam_smug_side",
        Some("serious_glare" | "serious") => "baam_suspicious_squint",
        Some("angry") => "baam_angry_teeth",
        Some("shock") => "baam_shock_jawdrop",
        Some("worried_sweat" | "worried" | "smile_sweat") => "baam_sweat_awkward",
        Some("sad") => "baam_crying_flood",
        Some("eyes_closed" | "closed") => "baam_proud_closed",
        _ => name,
    }
}

/// SVG for `acad_hair:isco4` and its size in pixels.
pub fn texture_svg(key: &str) -> Option<(u32, String)> {
    (key == "acad_hair:isco4").then(|| (256, hair_svg()))
}

/// Soft lilac shade at the root and on one flank, clean white on the crest and tip.
fn hair_svg() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs>
<linearGradient id="v" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8b8898"/><stop offset=".25" stop-color="#c0bfcc"/><stop offset=".55" stop-color="#e2e2ec"/><stop offset="1" stop-color="#f4f4fb"/></linearGradient>
<linearGradient id="u"><stop offset="0" stop-color="#6d6a80" stop-opacity=".40"/><stop offset=".40" stop-color="#7d7a90" stop-opacity=".26"/><stop offset=".52" stop-color="#fff" stop-opacity=".30"/><stop offset=".85" stop-color="#fff" stop-opacity=".10"/><stop offset="1" stop-color="#7d7a90" stop-opacity=".22"/></linearGradient>
</defs><rect width="100" height="100" fill="url(#v)"/><rect width="100" height="100" fill="url(#u)"/></svg>"##
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(m: &CpuMesh) -> (Vec3, Vec3) {
        m.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())))
    }

    #[test]
    fn every_part_is_finite_and_faces_outwards() {
        let (a, b, c) = hair();
        let mut parts = vec![a, b, c, beanie(1.0), beanie(1.3)];
        let (mut torso, mut strings) = (Vec::new(), Vec::new());
        torso_items(&mut torso, &mut strings, GREEN);
        parts.extend(torso.into_iter().chain(strings).chain(arm_items(1.0, GREEN, skin())).chain(leg_items(ISCO, -1.0, BLACK)).chain(brace(1.0)).chain([body(TORSO, 0.0, 0.855)]).chain(shirt_items(Some("26262c"))).chain(bow_tie(KNIT)).chain(badge(1.0)).map(|(m, _)| m));
        for (k, m) in parts.iter().enumerate() {
            assert!(!m.indices.is_empty());
            let mut agree = 0usize;
            for t in m.indices.chunks(3) {
                let [p, q, r] = [0, 1, 2].map(|i| &m.vertices[t[i] as usize]);
                let g = (Vec3::from(q.pos) - Vec3::from(p.pos)).cross(Vec3::from(r.pos) - Vec3::from(p.pos));
                assert!(g.is_finite());
                agree += (g.dot(Vec3::from(p.normal) + Vec3::from(q.normal) + Vec3::from(r.normal)) >= -1e-9) as usize;
            }
            assert!(agree as f32 > 0.97 * (m.indices.len() / 3) as f32, "pieza {k}: {agree}/{}", m.indices.len() / 3);
        }
    }

    #[test]
    fn body_matches_the_rig() {
        let (lo, _) = leg_items(ISCO, 1.0, BLACK).iter().map(|(m, _)| bounds(m)).fold((Vec3::MAX, Vec3::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        assert!((lo.z + ISCO.hip()).abs() < 0.006, "suela {lo}");
        let (lo, hi) = bounds(&arm_items(1.0, GREEN, skin())[0].0);
        assert!(hi.z.abs() < 0.002 && 0.635 - shoulder_inset(KIND) + lo.x < TORSO[0] * 0.5 + 0.02, "{lo} {hi}");
    }
}
