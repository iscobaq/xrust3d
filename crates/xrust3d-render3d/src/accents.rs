//! Accents drawn the way anime does them (`"kind": "accent"`): focus lines, bursts, slashes, dust, wind and
//! the marks beside a head. Solid shapes in flat ink that stand in the scene; the picture itself is never touched.
//! Shapes change every two frames, as when they are drawn by hand; places move at every frame.

use crate::anim::{eval_camera, smootherstep};
use crate::cast::MeshPiece;
use crate::materials::{surface, MaterialSpec};
use crate::mesh::{uv_sphere, CpuMesh, Vertex};
use crate::models::hash01;
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::f32::consts::{PI, TAU};
use xrust3d_core::alive::{Accent, AccentSpec};
use xrust3d_core::plan::{ResolvedStageProp, SceneIr};

const DARK: &str = "15131f";
/// Pieces of a curl of wind, and how many show at once.
const CURL: usize = 44;
const TAIL: usize = 20;

fn ink(hex: &str) -> MaterialSpec {
    let mut m = MaterialSpec::solid(hex, 0.0, 0.9);
    m.surface = surface::INK;
    m.clearcoat = 0.0;
    m
}

fn piece(mesh: CpuMesh, mat: &MaterialSpec) -> MeshPiece {
    MeshPiece { mesh, mat: mat.clone(), local_mat: Mat4::IDENTITY }
}

/// Flat outline filled from `heart`, at depth `y`, seen from both sides.
fn fill(outline: &[Vec2], heart: Vec2, y: f32) -> CpuMesh {
    let mut m = CpuMesh::new();
    let put = |p: Vec2| Vertex { pos: [p.x, y, p.y], normal: [0.0, -1.0, 0.0], uv: [0.5; 2] };
    m.vertices.push(put(heart));
    m.vertices.extend(outline.iter().map(|p| put(*p)));
    let n = outline.len() as u32;
    for i in 0..n {
        let (a, b) = (1 + i, 1 + (i + 1) % n);
        m.indices.extend([0, a, b, 0, b, a]);
    }
    m
}

/// Round brush stroke along points, thinner towards the ends if `taper`.
fn brush(path: &[Vec2], r: f32, taper: bool, y: f32) -> CpuMesh {
    let mut m = CpuMesh::new();
    let n = path.len();
    let put = |p: Vec2| Vertex { pos: [p.x, y, p.y], normal: [0.0, -1.0, 0.0], uv: [0.5; 2] };
    for i in 0..n {
        let t = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec2::X);
        let k = i as f32 / (n - 1) as f32;
        let w = if taper { r * (PI * k).sin().powf(0.6).max(0.05) } else { r };
        m.vertices.extend([put(path[i] + t.perp() * w), put(path[i] - t.perp() * w)]);
        if i > 0 {
            let b = i as u32 * 2;
            m.indices.extend([b - 2, b - 1, b + 1, b - 2, b + 1, b, b - 2, b + 1, b - 1, b - 2, b, b + 1]);
        }
    }
    if !taper {
        for end in [path[0], path[n - 1]] {
            let ring: Vec<Vec2> = (0..14).map(|i| end + Vec2::from_angle(i as f32 / 14.0 * TAU) * r).collect();
            m.append_transformed(&fill(&ring, end, y), Mat4::IDENTITY);
        }
    }
    m
}

/// The same strokes with a dark edge behind.
fn edged(strokes: &[(Vec<Vec2>, f32, bool)], hex: &str) -> Vec<MeshPiece> {
    let (mut front, mut back) = (CpuMesh::new(), CpuMesh::new());
    for (path, r, taper) in strokes {
        front.append_transformed(&brush(path, *r, *taper, 0.0), Mat4::IDENTITY);
        back.append_transformed(&brush(path, r + 0.018, *taper, 0.012), Mat4::IDENTITY);
    }
    vec![piece(front, &ink(hex)), piece(back, &ink(DARK))]
}

/// Spiky star, uneven on purpose.
fn star(spikes: u32, inner: f32, seed: u32, grow: f32) -> Vec<Vec2> {
    (0..spikes * 2)
        .map(|i| {
            let a = (i as f32 + 0.35 * (hash01(seed, i, 1) - 0.5)) / (spikes * 2) as f32 * TAU;
            let r = if i % 2 == 0 { 0.72 + 0.28 * hash01(seed, i, 2) } else { inner * (0.85 + 0.3 * hash01(seed, i, 3)) };
            Vec2::from_angle(a) * (r + grow)
        })
        .collect()
}

fn line(points: &[[f32; 2]]) -> Vec<Vec2> {
    points.iter().map(|p| Vec2::from(*p)).collect()
}

fn arc(c: Vec2, r: f32, from: f32, to: f32, n: u32) -> Vec<Vec2> {
    (0..=n).map(|i| c + Vec2::from_angle((from + (to - from) * i as f32 / n as f32).to_radians()) * r).collect()
}

/// Path of a curl of wind, 1 long, with a loop near the end.
fn curl(t: f32) -> Vec3 {
    let k = smootherstep((t - 0.52) / 0.36);
    let turn = TAU * k;
    let r = 0.075;
    let x = t * 0.86 + r * turn.sin();
    let z = 0.035 * (t * 7.0).sin() * (1.0 - k) + r * (1.0 - turn.cos());
    Vec3::new(x - 0.45, 0.02 * (t * 5.0).cos(), z)
}

pub fn accent_meshes(a: &AccentSpec<u32>) -> Vec<Vec<MeshPiece>> {
    let hue = |d: &str| a.color.clone().unwrap_or_else(|| d.into());
    match a.kind {
        // Unit wedge: the tip at the origin, 1 long towards +X.
        Accent::Focus => vec![vec![piece(fill(&line(&[[0.0, 0.0], [1.0, -0.5], [1.0, 0.5]]), Vec2::new(0.7, 0.0), 0.0), &ink(&hue("ffffff")))]],
        Accent::Speed => vec![vec![piece(fill(&line(&[[-0.5, 0.0], [0.1, -0.5], [0.5, 0.0], [0.1, 0.5]]), Vec2::ZERO, 0.0), &ink(&hue("ffffff")))]],
        Accent::Impact => {
            let hex = hue("ffc531");
            let mut out: Vec<Vec<MeshPiece>> = (0..4)
                .map(|s| {
                    vec![
                        piece(fill(&star(11, 0.36, s, 0.0).iter().map(|p| *p * 0.62).collect::<Vec<_>>(), Vec2::ZERO, -0.02), &ink("ffffff")),
                        piece(fill(&star(11, 0.40, s, 0.0), Vec2::ZERO, 0.0), &ink(&hex)),
                        piece(fill(&star(11, 0.45, s, 0.045), Vec2::ZERO, 0.02), &ink(DARK)),
                    ]
                })
                .collect();
            // Ring of dashes, thinner and thinner.
            for thin in [0.030, 0.020, 0.010] {
                let mut m = CpuMesh::new();
                for i in 0..9 {
                    let from = i as f32 * 40.0 + 9.0 * hash01(5, i, 0);
                    m.append_transformed(&brush(&arc(Vec2::ZERO, 1.0, from, from + 20.0 + 9.0 * hash01(5, i, 1), 8), thin, true, 0.03), Mat4::IDENTITY);
                }
                out.push(vec![piece(m, &ink("ffffff"))]);
            }
            out
        }
        Accent::Slash => (0..7)
            .map(|k| {
                // The blade enters, fills the arc and leaves by its end.
                let (from, to) = [(200.0, 130.0), (200.0, 60.0), (200.0, -10.0), (170.0, -20.0), (110.0, -20.0), (55.0, -20.0), (15.0, -20.0)][k];
                let moon = |fat: f32, out: f32| -> Vec<Vec2> {
                    let n = 26;
                    let at = |i: u32| (from + (to - from) * i as f32 / f32_f(n)).to_radians();
                    let body = |i: u32| fat * (PI * i as f32 / f32_f(n)).sin().max(0.0).powf(0.75);
                    (0..=n).map(|i| Vec2::from_angle(at(i)) * (1.0 + out)).chain((0..=n).rev().map(|i| Vec2::from_angle(at(i)) * (1.0 - body(i) - out))).collect()
                };
                let strip = |p: Vec<Vec2>, y: f32| {
                    // Arc against arc: a fan would cut across the hollow.
                    let half = p.len() / 2;
                    let mut m = CpuMesh::new();
                    m.vertices.extend(p.iter().map(|q| Vertex { pos: [q.x, y, q.y], normal: [0.0, -1.0, 0.0], uv: [0.5; 2] }));
                    for i in 0..half as u32 - 1 {
                        let (a, b, c, d) = (i, i + 1, 2 * half as u32 - 1 - i, 2 * half as u32 - 2 - i);
                        m.indices.extend([a, b, c, b, d, c, a, c, b, b, c, d]);
                    }
                    m
                };
                vec![piece(strip(moon(0.20, 0.0), 0.0), &ink("ffffff")), piece(strip(moon(0.30, 0.03), 0.02), &ink(&hue("5ad1ff")))]
            })
            .collect(),
        Accent::Dust => ["fffaf0", "fdf3e2", "f8ebd6"]
            .iter()
            .map(|h| {
                // Cartoon puff: light on top, one tone of shadow below and a soft edge.
                let round = |g: f32, at: [f32; 3], c: &str| MeshPiece { local_mat: Mat4::from_translation(Vec3::from(at)), ..piece(uv_sphere(1.0, [g, 0.25, g * 0.88], 28, 14, false), &ink(c)) };
                vec![round(0.84, [-0.07, -0.30, 0.12], &a.color.clone().unwrap_or_else(|| h.to_string())), round(1.0, [0.0, 0.0, 0.0], "dcc9a8"), round(1.09, [0.0, 0.35, 0.0], "8c7355")]
            })
            .collect(),
        Accent::Wind => (0..3)
            .flat_map(|w| {
                let r = [0.0022, 0.0042, 0.0058][w];
                (0..CURL).map(move |k| (r, k))
            })
            .map(|(r, k)| {
                let (p, q) = (curl(k as f32 / CURL as f32), curl((k as f32 + 1.25) / CURL as f32));
                let len = p.distance(q).max(1e-4);
                let turn = Mat4::from_translation((p + q) * 0.5) * Mat4::from_quat(glam::Quat::from_rotation_arc(Vec3::Z, (q - p) / len));
                let mut m = CpuMesh::new();
                m.append_transformed(&crate::mesh::cylinder(r, len, 8), turn);
                vec![piece(m, &ink(&hue("ffffff")))]
            })
            .collect(),
        Accent::Sparkle => {
            let four = |g: f32| -> Vec<Vec2> { (0..32).map(|i| { let a = i as f32 / 32.0 * TAU; Vec2::from_angle(a) * ((1.0 / ((a.cos().abs() + 0.02).powf(0.55) + (a.sin().abs() + 0.02).powf(0.55)).powf(1.0 / 0.55)) + g) }).collect() };
            vec![vec![piece(fill(&four(0.0), Vec2::ZERO, 0.0), &ink("ffffff")), piece(fill(&four(0.055), Vec2::ZERO, 0.01), &ink(&hue("ffd75e")))]]
        }
        Accent::Sweat => {
            let drop = |g: f32| -> Vec<Vec2> { (0..28).map(|i| { let u = i as f32 / 28.0 * TAU; Vec2::new(0.062 * u.sin() * (u * 0.5).sin().powf(1.3), 0.1 * u.cos()) }).map(|p| p + p.normalize_or(Vec2::Y) * g).collect() };
            vec![vec![
                piece(fill(&arc(Vec2::new(-0.02, -0.045), 0.014, 0.0, 330.0, 12), Vec2::new(-0.02, -0.045), -0.02), &ink("ffffff")),
                piece(fill(&drop(0.0), Vec2::new(0.0, -0.04), 0.0), &ink(&hue("62c4ff"))),
                piece(fill(&drop(0.016), Vec2::new(0.0, -0.04), 0.012), &ink(DARK)),
            ]]
        }
        Accent::Anger => {
            let vein = |sx: f32, sz: f32| (line(&[[0.115, 0.030], [0.060, 0.036], [0.036, 0.060], [0.030, 0.115]]).into_iter().map(|p| p * Vec2::new(sx, sz)).collect::<Vec<_>>(), 0.017, false);
            vec![edged(&[vein(1.0, 1.0), vein(-1.0, 1.0), vein(1.0, -1.0), vein(-1.0, -1.0)], &hue("f0303a"))]
        }
        Accent::Surprise => {
            let ray = |deg: f32, r0: f32, r1: f32| { let d = Vec2::from_angle(deg.to_radians()); ((0..8).map(|i| d * (r0 + (r1 - r0) * i as f32 / 7.0)).collect::<Vec<_>>(), 0.024, true) };
            vec![edged(&[ray(28.0, 0.10, 0.24), ray(56.0, 0.10, 0.29), ray(84.0, 0.10, 0.24)], &hue("ffe25a"))]
        }
        Accent::Doubt => {
            let mut hook = arc(Vec2::new(0.0, 0.09), 0.058, 170.0, -58.0, 18);
            hook.extend(line(&[[0.008, 0.012], [0.0, -0.022]]));
            vec![edged(&[(hook, 0.021, false), (line(&[[0.0, -0.085], [0.0, -0.086]]), 0.024, false)], &hue("ffffff"))]
        }
        Accent::Gloom => vec![(0..7)
            .map(|i| {
                let x = (i as f32 - 3.0) * 0.085;
                let long = 0.16 + 0.15 * hash01(3, i, 0);
                piece(brush(&(0..8).map(|k| Vec2::new(x, 0.12 - long * k as f32 / 7.0)).collect::<Vec<_>>(), 0.0085, true, 0.0), &ink(&hue("4a4f8c")))
            })
            .collect()],
    }
}

fn f32_f(n: u32) -> f32 {
    n as f32
}

/// What shows at `frame`. `top` is where the prop stands.
pub fn accent_at(ir: &SceneIr, spec: &ResolvedStageProp, a: &AccentSpec<u32>, top: Mat4, frame: f32) -> Vec<(usize, Mat4)> {
    let tick = ir.fps as f32 / 30.0;
    let long = a.lasts(ir.fps) as f32 / tick;
    let t = (frame - a.at as f32) / tick;
    let Some(shot) = ir.shots.iter().find(|s| frame >= s.start as f32 && frame < s.end as f32).filter(|s| s.set == spec.set && t >= 0.0 && t < long) else { return Vec::new() };
    let (w, h) = if ir.portrait { (1080, 1920) } else { (1920, 1080) };
    let cam = eval_camera(shot, Vec3::ZERO, frame, w, h);
    let inv = cam.view.inverse();
    let (right, up, ahead) = (inv.x_axis.truncate(), inv.y_axis.truncate(), -inv.z_axis.truncate());
    let at = top.w_axis.truncate();
    let size = top.x_axis.truncate().length();
    // Towards the lens: X to the right of the picture, Z up.
    let facing = |p: Vec3| Mat4::from_cols(right.extend(0.0), ahead.extend(0.0), up.extend(0.0), p.extend(1.0));
    let tilt = |deg: f32| Mat4::from_rotation_y(-deg.to_radians());
    let u = t / long;
    let held = (t / 2.0).floor() as u32;
    let r = |i: u32, k: u32| hash01(a.at.wrapping_mul(7) ^ spec.name.len() as u32, i.wrapping_add(held.wrapping_mul(131)), k);
    let still = |i: u32, k: u32| hash01(a.at.wrapping_add(17), i, k);
    let flat = |sx: f32, sz: f32| Mat4::from_scale(Vec3::new(sx, 1.0, sz));
    let mut out = Vec::new();
    match a.kind {
        Accent::Focus | Accent::Speed => {
            const NEAR: f32 = 0.45;
            let tall = NEAR / cam.proj.y_axis.y;
            let wide = tall * w as f32 / h as f32;
            let corner = tall.hypot(wide);
            let glass = facing(cam.eye + ahead * NEAR);
            let come = smootherstep(t / 3.0) * smootherstep((long - t) / 5.0);
            if a.kind == Accent::Focus {
                let n = (64.0 * a.amount) as u32;
                for i in 0..n {
                    let deg = (i as f32 + 0.9 * r(i, 1)) / n as f32 * 360.0;
                    let from = corner * (0.60 + 0.34 * r(i, 2) + 0.5 * (1.0 - come));
                    let d = Vec2::from_angle(deg.to_radians()) * from;
                    // Wider pictures leave the same air at the sides.
                    let d = Vec2::new(d.x * (wide / corner * 1.18).min(1.25), d.y * (tall / corner * 1.35).min(1.25));
                    out.push((0, glass * Mat4::from_translation(Vec3::new(d.x, 0.0, d.y)) * tilt(deg) * flat(corner * 0.95, tall * (0.014 + 0.070 * r(i, 3).powi(2)))));
                }
            } else {
                let n = (34.0 * a.amount) as u32;
                for i in 0..n {
                    let across = (i as f32 + still(i, 1)) / n as f32 * 2.0 - 1.0;
                    // The middle is left clear for whoever runs.
                    if across.abs() < 0.34 && still(i, 5) > 0.22 { continue; }
                    let len = corner * (0.35 + 0.75 * still(i, 2));
                    let run = (still(i, 3) + t * (0.085 + 0.06 * still(i, 4))).fract();
                    let along = (0.5 - run) * 2.0 * (corner + len);
                    out.push((0, glass * tilt(a.angle as f32) * Mat4::from_translation(Vec3::new(along, 0.0, across * corner)) * flat(len, tall * (0.004 + 0.011 * still(i, 6)) * come)));
                }
            }
        }
        Accent::Impact => {
            let pop = smootherstep((t + 1.4) / 2.4) * (1.0 + 0.10 * u) * (1.0 - smootherstep((u - 0.55) / 0.45));
            let put = facing(at - ahead * 0.05 * size) * tilt(a.angle as f32);
            if pop > 0.02 { out.push((held as usize % 4, put * tilt(37.0 * held as f32) * Mat4::from_scale(Vec3::splat(0.62 * size * pop)))); }
            let ring = 0.45 + 1.15 * (1.0 - (1.0 - u).powi(3));
            out.push((4 + (u * 2.99) as usize, put * flat(ring * size, ring * size)));
        }
        Accent::Slash => {
            let k = ((u * 7.0) as usize).min(6);
            out.push((k, facing(at) * tilt(a.angle as f32) * flat(size, 0.62 * size)));
        }
        Accent::Dust => {
            let n = (14.0 * a.amount) as u32;
            for i in 0..n {
                let deg = (i as f32 + 0.8 * still(i, 1)) / n as f32 * TAU;
                let life = (u * (1.0 + 0.45 * still(i, 2))).min(1.0);
                let go = 1.0 - (1.0 - life).powi(3);
                let far = size * (0.16 + (0.34 + 0.42 * still(i, 3)) * go);
                let fat = size * (0.075 + 0.075 * still(i, 4)) * smootherstep((life + 0.12) / 0.25) * (1.0 - smootherstep((life - 0.38) / 0.62));
                if fat < 0.004 { continue; }
                let p = at + Vec3::new(deg.cos() * far, deg.sin() * far, fat * 0.7 + size * 0.20 * still(i, 5) * go);
                out.push((i as usize % 3, facing(p) * Mat4::from_scale(Vec3::splat(fat))));
            }
        }
        Accent::Wind => {
            let n = (3.0 * a.amount).ceil() as u32;
            let turn = Mat4::from_rotation_z(a.angle.to_radians() as f32);
            for i in 0..n {
                let head = ((t - 9.0 * i as f32 - 6.0 * still(i, 1)) / (long * 0.62)) * (CURL + TAIL) as f32;
                let off = Vec3::new((still(i, 2) - 0.5) * 1.1, (still(i, 3) - 0.5) * 1.2, (i as f32 / n as f32 - 0.4) * 0.9 + 0.2 * still(i, 4)) * size;
                let put = Mat4::from_translation(at + off) * turn * Mat4::from_scale(Vec3::splat(size * (1.5 + 0.9 * still(i, 5))));
                for k in 0..CURL {
                    let behind = head - k as f32;
                    if behind < 0.0 || behind > TAIL as f32 { continue; }
                    // Thin where it starts and where it fades.
                    let thick = (behind.min(TAIL as f32 - behind) / 3.0).min(2.0) as usize;
                    out.push((thick * CURL + k, put));
                }
            }
        }
        Accent::Sparkle => {
            let n = (7.0 * a.amount) as u32;
            for i in 0..n {
                let life = ((t / long * 1.6 - still(i, 1) * 0.9) / 0.6).clamp(0.0, 1.0);
                let s = (PI * life).sin() * (0.04 + 0.05 * still(i, 2)) * size;
                if s < 0.003 { continue; }
                let p = at + (right * (still(i, 3) - 0.5) * 1.5 + up * (still(i, 4) - 0.5) * 1.5) * size - ahead * 0.35 * size;
                out.push((0, facing(p) * tilt(20.0 * life) * Mat4::from_scale(Vec3::splat(s * 2.0))));
            }
        }
        _ => {
            // Beside the head, on whichever side the picture leaves free, and never inside it.
            let pop = { let k = (t / 5.0).min(1.0); 1.0 + (-(k * 5.0)).exp() * -(k * 9.0).cos() } * smootherstep((long - t) / 4.0);
            let (x, z, turn, beat) = match a.kind {
                Accent::Sweat => (0.40, 0.62 - 0.16 * smootherstep((u - 0.25) / 0.75), -14.0, 1.0),
                Accent::Anger => (0.36, 0.74, 8.0, 1.0 + 0.12 * (t * 0.9).sin()),
                Accent::Surprise => (0.24, 0.78, 0.0, 1.0),
                Accent::Doubt => (0.42, 0.88 + 0.02 * (t * 0.25).sin(), -12.0 + 5.0 * (t * 0.2).sin(), 1.0),
                _ => (0.0, 0.62, 0.0, 1.0),
            };
            let s = size * pop * beat * 1.5;
            let p = at + (right * x + up * (z - 0.30) - ahead * 0.48) * size;
            if s > 0.01 { out.push((0, facing(p) * tilt(turn + a.angle as f32) * Mat4::from_scale(Vec3::splat(s)))); }
        }
    }
    debug_assert!(out.iter().all(|(_, m)| m.w_axis != Vec4::ZERO));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_accent_shows_something_and_goes_away() {
        for kind in ["focus", "speed", "impact", "slash", "dust", "wind", "sparkle", "sweat", "anger", "surprise", "doubt", "gloom"] {
            let plan = serde_json::json!({"source": "x", "fps": 30, "end": 120, "sets": {"A": ["floor"]},
                "shots": [{"name": "s", "set": "A", "camera": [[0, [0, -5, 1.5], [0, 0, 1], 35, 0], [119, [0, -5, 1.5], [0, 0, 1], 35, 0]]}],
                "stage_props": [{"name": "k", "kind": "accent", "set": "A", "loc": [0, 0, 1], "accent": {"do": kind, "at": 30}}]});
            let ir = xrust3d_core::plan::compile_plan_spec(&serde_json::from_value(plan).unwrap(), "x", &[]).unwrap();
            let p = &ir.stage_props[0];
            let a = p.accent.as_ref().unwrap();
            let meshes = accent_meshes(a);
            let end = a.at + a.lasts(30);
            assert_eq!(p.window, Some([30, end]));
            let mut seen = 0;
            for f in 0..120 {
                let now = accent_at(&ir, p, a, Mat4::IDENTITY, f as f32);
                assert!(now.iter().all(|(k, m)| *k < meshes.len() && m.is_finite()), "{kind} at {f}");
                seen += usize::from(!now.is_empty());
                assert!(now.is_empty() || (30..end).contains(&f), "{kind} at {f}");
            }
            assert!(seen >= 7, "{kind} hardly shows: {seen}");
        }
    }
}
