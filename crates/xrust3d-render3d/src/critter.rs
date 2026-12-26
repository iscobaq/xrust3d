//! Small animals with a life of their own (`"kind": "critter"`): they step where they go, and ears, tail and
//! body lag behind and overshoot. Everything is worked out once, frame by frame, before rendering.

use crate::cast::MeshPiece;
use crate::materials::MaterialSpec;
use crate::mesh::{torus, CpuMesh, Vertex};
use crate::models::hash01;
use glam::{Mat4, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{Act, Critter, Species, Target};
use xrust3d_core::plan::ResolvedStageProp;

// Meshes, in this order.
const BODY: usize = 0;
const HEAD: usize = 1;
const JAW: usize = 2;
const TONGUE: usize = 3;
const EAR: usize = 4; // left and right
const EYE: usize = 6;
const EYE_HAPPY: usize = 7;
const EYE_LOVE: usize = 8;
const BROW: usize = 9;
const LEG: usize = 10;
const PAW: usize = 11;
const TAIL: usize = 12; // four links

const TAIL_LINKS: usize = 4;
const HIP: Vec3 = Vec3::new(0.115, 0.17, -0.06);
const NECK: Vec3 = Vec3::new(0.0, -0.17, 0.10);
const RUMP: Vec3 = Vec3::new(0.0, 0.25, 0.10);
const BODY_Z: f32 = 0.38;

/// Rounded solid between a ball (`e = 1`) and a box (`e -> 0`).
fn blob(dims: [f32; 3], e: f32) -> CpuMesh {
    let half = Vec3::from(dims) * 0.5;
    let (segs, rings) = (36u32, 20u32);
    let pw = |v: f32, k: f32| v.signum() * v.abs().powf(k);
    let mut m = CpuMesh::new();
    for r in 0..=rings {
        let phi = r as f32 / rings as f32 * PI;
        for s in 0..=segs {
            let th = s as f32 / segs as f32 * TAU;
            let (cp, sp) = (phi.cos(), phi.sin().max(0.0));
            let p = Vec3::new(pw(sp, e) * pw(th.cos(), e), pw(sp, e) * pw(th.sin(), e), pw(cp, e));
            let k = 2.0 - e;
            let n = Vec3::new(pw(sp, k) * pw(th.cos(), k), pw(sp, k) * pw(th.sin(), k), pw(cp, k)) / half;
            m.vertices.push(Vertex { pos: (p * half).to_array(), normal: n.normalize_or(Vec3::Z).to_array(), uv: [s as f32 / segs as f32, r as f32 / rings as f32] });
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let a = r * (segs + 1) + s;
            let (b, c, d) = (a + segs + 1, a + segs + 2, a + 1);
            m.indices.extend([a, b, c, a, c, d]);
        }
    }
    m
}

/// Round line along a curve, with round ends.
fn stroke(path: &dyn Fn(f32) -> Vec3, r: f32) -> CpuMesh {
    let (n, ring) = (24u32, 10u32);
    let mut m = CpuMesh::new();
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let along = (path((t + 0.02).min(1.0)) - path((t - 0.02).max(0.0))).normalize_or(Vec3::X);
        let (a, b) = along.any_orthonormal_pair();
        let end = (t.min(1.0 - t) * n as f32 / 2.0).min(1.0);
        let fat = r * (1.0 - (1.0 - end).powi(2)).max(0.0).sqrt().max(0.02);
        for k in 0..=ring {
            let u = k as f32 / ring as f32 * TAU;
            let d = a * u.cos() + b * u.sin();
            m.vertices.push(Vertex { pos: (path(t) + d * fat).to_array(), normal: d.to_array(), uv: [0.5; 2] });
        }
    }
    for i in 0..n {
        for k in 0..ring {
            let p = i * (ring + 1) + k;
            m.indices.extend([p, p + 1, p + ring + 2, p, p + ring + 2, p + ring + 1]);
        }
    }
    m
}

/// Puffy heart facing -Y.
fn heart(size: f32) -> CpuMesh {
    let (n, rings) = (48u32, 7u32);
    let curve = |i: u32| {
        let t = i as f32 / n as f32 * TAU;
        Vec2::new(16.0 * t.sin().powi(3), 13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos()) / 34.0 * size
    };
    let mut m = CpuMesh::new();
    for r in 0..=rings {
        let a = r as f32 / rings as f32 * PI * 0.5;
        for i in 0..=n {
            let c = curve(i);
            let (p, q) = (curve((i + 1) % n), curve((i + n - 1) % n));
            let t = (p - q).normalize_or(Vec2::X);
            let out = Vec3::new(-t.y, 0.0, t.x);
            let normal = (out * a.sin() + Vec3::NEG_Y * a.cos()).normalize_or(Vec3::NEG_Y);
            m.vertices.push(Vertex { pos: [c.x * a.sin(), -a.cos() * size * 0.26, c.y * a.sin()], normal: normal.to_array(), uv: [0.5; 2] });
        }
    }
    for r in 0..rings {
        for i in 0..n {
            let a = r * (n + 1) + i;
            m.indices.extend([a, a + n + 1, a + n + 2, a, a + n + 2, a + 1, a, a + n + 2, a + n + 1, a, a + 1, a + n + 2]);
        }
    }
    m
}

pub fn critter_meshes(c: &Critter<u32>) -> Vec<Vec<MeshPiece>> {
    let dog = c.species == Species::Dog;
    let coat = MaterialSpec::solid(&c.coat, 0.0, 0.62);
    let patch = MaterialSpec::solid(&c.patch, 0.0, 0.62);
    let light = MaterialSpec::solid(&c.light, 0.0, 0.62);
    let dark = MaterialSpec::solid("2b1a18", 0.0, 0.16).with_clearcoat(0.8);
    let mouth = MaterialSpec::solid("5a1f28", 0.0, 0.5);
    let pink = MaterialSpec::solid(if dog { "f08a9b" } else { "e88c96" }, 0.0, 0.35);
    let white = MaterialSpec::emissive("ffffff", 0.0, 0.2, 0.5);
    let sclera = MaterialSpec::solid("fbf7ee", 0.0, 0.3);
    let put = |mesh: CpuMesh, mat: &MaterialSpec, at: Vec3, rot: Vec3| MeshPiece {
        mesh,
        mat: mat.clone(),
        local_mat: Mat4::from_translation(at) * Mat4::from_rotation_z(rot.z.to_radians()) * Mat4::from_rotation_y(rot.y.to_radians()) * Mat4::from_rotation_x(rot.x.to_radians()),
    };
    let v = Vec3::new;
    let o = Vec3::ZERO;
    let mut out: Vec<Vec<MeshPiece>> = vec![Vec::new(); TAIL + TAIL_LINKS];

    out[BODY] = vec![
        put(blob([0.36, 0.60, 0.33], 0.72), &coat, o, o),
        put(blob([0.30, 0.50, 0.24], 0.8), &light, v(0.0, -0.06, -0.065), o),
        put(blob([0.365, 0.30, 0.20], 0.75), &patch, v(0.0, 0.10, 0.082), o),
        put(blob([0.25, 0.20, 0.27], 0.8), &light, v(0.0, -0.225, -0.01), v(-18.0, 0.0, 0.0)),
    ];
    let (mz, my) = if dog { (0.10, -0.33) } else { (0.095, -0.285) };
    out[HEAD] = vec![
        put(blob([0.54, 0.46, 0.44], 0.62), &coat, v(0.0, -0.10, 0.21), o),
        put(blob([0.25, 0.24, 0.30], 0.85), &coat, v(0.0, 0.02, -0.01), o),
        put(blob(if dog { [0.29, 0.25, 0.185] } else { [0.24, 0.15, 0.14] }, 0.78), &light, v(0.0, my, mz + 0.025), o),
        put(blob([0.10, 0.06, 0.24], 0.8), &light, v(0.0, -0.315, 0.29), v(-12.0, 0.0, 0.0)),
        put(blob([0.09, 0.15, 0.09], 0.9), &light, v(0.0, -0.17, 0.425), v(18.0, 0.0, 0.0)),
        put(blob(if dog { [0.115, 0.07, 0.08] } else { [0.06, 0.045, 0.04] }, 0.85), if dog { &dark } else { &pink }, v(0.0, my - if dog { 0.115 } else { 0.07 }, mz + 0.085), o),
    ];
    for s in [-1.0f32, 1.0] {
        out[HEAD].push(put(blob([0.075, 0.02, 0.045], 1.0), &pink, v(s * 0.185, -0.305, 0.115), v(0.0, 0.0, s * 24.0)));
        if !dog {
            for k in [-1.0f32, 0.6] {
                out[HEAD].push(put(blob([0.17, 0.007, 0.007], 0.9), &sclera, v(s * 0.185, my - 0.03, mz + 0.03 + k * 0.018), v(0.0, -s * k * 10.0, s * 12.0)));
            }
        }
    }
    // The seam from the nose down and the smile, drawn over the curve of the muzzle.
    let (half, deep) = if dog { (0.145, 0.125) } else { (0.12, 0.075) };
    let on_muzzle = |x: f32, z: f32| v(x, my - deep * (1.0 - (x / half).powi(2) - ((z - mz - 0.025) / (half * 0.66)).powi(2)).max(0.0).powf(0.40), z);
    let low = mz - if dog { 0.012 } else { 0.004 };
    out[HEAD].push(put(stroke(&|t| on_muzzle(0.0, mz + 0.06 + (low - mz - 0.06) * t), 0.006), &dark, o, o));
    for s in [-1.0f32, 1.0] {
        let w = if dog { 0.095 } else { 0.06 };
        out[HEAD].push(put(stroke(&|t| on_muzzle(s * w * t, low - 0.014 * (PI * t).sin() + 0.040 * t * t), 0.006), &dark, o, o));
    }
    if let Some(hex) = &c.collar {
        out[HEAD].push(put(torus(0.150, 0.03, 40, 12), &MaterialSpec::solid(hex, 0.0, 0.4), v(0.0, -0.005, -0.005), v(14.0, 0.0, 0.0)));
        out[HEAD].push(put(blob([0.085, 0.03, 0.085], 0.9), &MaterialSpec::solid("f2b632", 0.3, 0.24).with_clearcoat(0.7), v(0.0, -0.172, -0.085), v(-10.0, 0.0, 0.0)));
    }
    // Hangs from the back of the jaw.
    out[JAW] = vec![
        put(blob([0.20, 0.17, 0.075], 0.8), &light, v(0.0, -0.10, -0.028), o),
        put(blob([0.165, 0.145, 0.05], 0.85), &mouth, v(0.0, -0.10, 0.002), o),
    ];
    out[TONGUE] = vec![put(blob([0.095, 0.042, 0.17], 0.8), &pink, v(0.0, -0.01, -0.07), o)];

    if dog {
        for (k, s) in [-1.0f32, 1.0].into_iter().enumerate() {
            out[EAR + k] = vec![
                put(blob([0.075, 0.20, 0.36], 0.8), &patch, v(s * 0.012, 0.0, -0.165), o),
                put(blob([0.03, 0.14, 0.27], 0.85), &pink, v(-s * 0.02, 0.0, -0.175), o),
            ];
        }
    } else {
        for k in 0..2 {
            let cone = crate::star_village::cone_mesh(0.095, 0.02, 0.19, 28);
            let mut squash = CpuMesh::new();
            squash.append_transformed(&cone, Mat4::from_scale(v(1.0, 0.55, 1.0)));
            let mut inner = CpuMesh::new();
            inner.append_transformed(&cone, Mat4::from_translation(v(0.0, -0.022, -0.008)) * Mat4::from_scale(v(0.66, 0.4, 0.74)));
            out[EAR + k] = vec![put(squash, &patch, v(0.0, 0.0, 0.075), o), put(inner, &pink, v(0.0, 0.0, 0.075), o)];
        }
    }

    out[EYE] = vec![
        put(blob([0.142, 0.05, 0.165], 0.95), &sclera, o, o),
        put(blob([0.122, 0.052, 0.146], 0.95), &dark, v(0.0, -0.008, -0.002), o),
        put(blob([0.044, 0.02, 0.05], 1.0), &white, v(-0.022, -0.034, 0.034), o),
        put(blob([0.02, 0.014, 0.022], 1.0), &white, v(0.024, -0.034, -0.03), o),
    ];
    out[EYE_HAPPY] = vec![put(stroke(&|t| { let a = PI * (0.06 + 0.88 * t); v(a.cos() * 0.066, -0.014, a.sin() * 0.062 - 0.02) }, 0.0125), &dark, o, o)];
    out[EYE_LOVE] = vec![
        put(heart(0.27), &MaterialSpec::emissive("ff5a78", 0.0, 0.2, 0.25), v(0.0, -0.02, 0.0), o),
        put(blob([0.045, 0.02, 0.03], 1.0), &white, v(-0.055, -0.075, 0.045), v(0.0, 30.0, 0.0)),
    ];
    out[BROW] = vec![put(blob([0.10, 0.04, 0.034], 0.85), &patch, o, o)];
    // One metre long downwards: stretched from the hip to the paw.
    out[LEG] = vec![put(blob([0.135, 0.145, 1.0], 0.72), &coat, v(0.0, 0.0, -0.5), o)];
    out[PAW] = vec![put(blob([0.15, 0.20, 0.10], 0.72), &light, v(0.0, -0.025, 0.05), o)];
    for s in [-1.0f32, 1.0] {
        out[PAW].push(put(blob([0.008, 0.02, 0.04], 0.9), &patch, v(s * 0.024, -0.122, 0.05), o));
    }
    for k in 0..TAIL_LINKS {
        let t = k as f32 / (TAIL_LINKS - 1) as f32;
        let fat = if dog { 0.105 - 0.03 * (t - 0.4).abs() } else { 0.075 };
        let tip = k + 1 == TAIL_LINKS;
        out[TAIL + k] = vec![put(blob([fat, fat, 0.20], 0.9), if tip { &light } else { &patch }, v(0.0, 0.0, 0.055), o)];
    }
    out
}

/// What the body does in one frame. Angles in radians.
#[derive(Clone, Copy, Default)]
struct Mood {
    drop: f32,
    pitch: f32,
    head_pitch: f32,
    head_roll: f32,
    neck: f32,
    tail_up: f32,
    wag: f32,
    jaw: f32,
    tongue: f32,
    lid: f32,
    brow: f32,
    front: Vec3,
    back: Vec3,
    ear: f32,
}

/// How each mood settles.
fn mood(act: Act, t: f32) -> Mood {
    let calm = Mood { tail_up: 0.75, wag: 0.12, lid: 1.0, ..Default::default() };
    match act {
        Act::Stand | Act::Shake | Act::Jump => calm,
        Act::Sit => Mood { drop: 0.045, pitch: 0.62, tail_up: 1.35, wag: 0.25, front: Vec3::new(0.0, 0.04, 0.0), back: Vec3::new(0.05, -0.12, 0.0), ..calm },
        Act::Beg => Mood {
            drop: -0.02,
            pitch: 1.15,
            tail_up: 1.7,
            wag: 0.5,
            jaw: 0.18,
            tongue: 0.5,
            front: Vec3::new(-0.02, -0.02 + 0.03 * (t * 9.0).sin(), 0.42 + 0.03 * (t * 9.0).sin()),
            back: Vec3::new(0.05, -0.13, 0.0),
            ..calm
        },
        Act::Lie | Act::Sleep => {
            let asleep = act == Act::Sleep;
            Mood {
                drop: 0.215,
                neck: if asleep { -0.10 } else { -0.02 },
                head_pitch: if asleep { 0.10 } else { 0.0 },
                head_roll: if asleep { 0.12 } else { 0.0 },
                tail_up: 1.5,
                wag: if asleep { 0.0 } else { 0.18 },
                lid: if asleep { 0.05 } else { 0.85 },
                front: Vec3::new(0.03, -0.20, 0.0),
                back: Vec3::new(0.11, -0.08, 0.0),
                ..calm
            }
        }
        Act::Happy | Act::Love => Mood { head_pitch: -0.10, head_roll: 0.09 * (t * 5.0).sin(), tail_up: 0.55, wag: 0.95, jaw: 0.42, tongue: 1.0, ..calm },
        Act::Sad => Mood { drop: 0.03, neck: -0.05, head_pitch: 0.34, tail_up: 2.35, wag: 0.03, lid: 0.86, brow: 1.0, ear: -0.12, ..calm },
        Act::Alert => Mood { neck: 0.05, head_pitch: -0.10, tail_up: 0.35, wag: 0.0, ear: 0.42, lid: 1.14, brow: -0.45, ..calm },
        Act::Sniff => Mood { drop: 0.03, pitch: -0.16, neck: -0.10, head_pitch: 0.55 + 0.05 * (t * 17.0).sin(), tail_up: 0.6, wag: 0.3, ..calm },
    }
}

/// A value with weight: it lags, overshoots and settles.
#[derive(Clone, Copy, Default)]
struct Spring {
    x: f32,
    v: f32,
}

impl Spring {
    fn pull(&mut self, to: f32, stiff: f32, damp: f32, push: f32, dt: f32) {
        self.v += ((to - self.x) * stiff * stiff - 2.0 * damp * stiff * self.v + push) * dt;
        self.x += self.v * dt;
    }
}

/// Everything needed to draw one frame; frames in between are mixed.
#[derive(Clone, Copy)]
struct Shape {
    here: bool,
    pos: Vec3,
    size: Vec3,
    heading: f32,
    body: [f32; 4], // drop, pitch, roll, squash
    head: [f32; 4], // pitch, yaw, roll, neck
    face: [f32; 5], // jaw, tongue, lid, brow, sway of the tongue
    eyes: Act,
    ears: [[f32; 2]; 2], // out, back
    tail: [f32; 2 + TAIL_LINKS],
    paws: [Vec3; 4],
}

pub struct Pet {
    start: f32,
    species: Species,
    frames: Vec<Shape>,
}

fn turn_to(from: f32, to: f32) -> f32 {
    from + (to - from + PI).rem_euclid(TAU) - PI
}

impl Pet {
    /// `path`: where the prop stands on every frame from `start`. `target`: where a look key points.
    pub fn new(c: &Critter<u32>, spec: &ResolvedStageProp, start: u32, fps: u32, path: Vec<Option<Mat4>>, target: impl Fn(&Target, f32) -> Option<Vec3>) -> Self {
        let dt = 1.0 / fps as f32;
        let own_turns = spec.poses.iter().any(|(_, p)| p.rot.is_some());
        let split = |m: &Mat4| {
            let (s, q, t) = m.to_scale_rotation_translation();
            let f = q * Vec3::Y;
            (s, (-f.x).atan2(f.y), t)
        };
        let at = |i: usize| path[i.min(path.len() - 1)].as_ref().or(path.iter().flatten().next()).map(split).unwrap_or((Vec3::ONE, 0.0, Vec3::ZERO));
        let (_, mut heading, mut last) = at(0);
        let mut body = [Spring::default(); 4];
        let mut head = [Spring::default(); 4];
        let mut face = [Spring::default(); 5];
        let mut ears = [[Spring::default(); 2]; 2];
        let mut tail = [Spring::default(); 2 + TAIL_LINKS];
        let mut feet = [[Spring::default(); 3]; 2];
        let (mut gait, mut pace, mut slow_v) = (0.0f32, 0.0f32, Vec3::ZERO);
        let (mut old_top, mut old_v) = (Vec3::ZERO, Vec3::ZERO);
        let mut frames = Vec::with_capacity(path.len());
        // Runs a moment before the first frame so nothing starts by settling.
        for i in -30i32..path.len() as i32 {
            let k = i.max(0) as usize;
            let frame = (start as usize + k) as f32;
            let (size, yaw, pos) = at(k);
            let scale = size.max_element().max(0.05);
            let mut step = (pos - last) * fps as f32 / scale;
            if step.length() > 14.0 {
                // It was moved, not walking: it already looks where it is about to go.
                let go = at(k + 1).2 - pos;
                heading = if own_turns || go.truncate().length() * (fps as f32) < 0.25 * scale { yaw } else { go.x.atan2(-go.y) };
                step = Vec3::ZERO;
                slow_v = go * fps as f32 / scale;
            }
            last = pos;
            slow_v += (step - slow_v) * (1.0 - (-dt * 14.0).exp());
            let speed = slow_v.truncate().length();
            let looks = c.look.iter().rev().find(|(f, _)| *f as f32 <= frame).and_then(|(_, t)| target(t, frame));
            let goal = if own_turns || speed < 0.25 { if own_turns || i < 1 { yaw } else { heading } } else { slow_v.x.atan2(-slow_v.y) };
            // What is behind makes the whole body turn, not only the neck.
            let aside = looks.filter(|_| !own_turns && speed < 0.25 && !matches!(c.acts.iter().rev().find(|(f, _)| *f as f32 <= frame), Some((_, Act::Lie | Act::Sleep)))).map_or(0.0, |p| {
                let d = p - pos;
                let yaw = turn_to(0.0, d.x.atan2(-d.y) - heading);
                (yaw.abs() - 0.8).max(0.0) * yaw.signum()
            });
            let goal = goal + aside;
            let before = heading;
            heading = turn_to(heading, goal);
            heading = before + (heading - before) * if own_turns { 1.0 } else { 1.0 - (-dt * 11.0).exp() };
            let spin = (heading - before) / dt;

            let key = c.acts.iter().rev().find(|(f, _)| *f as f32 <= frame).copied();
            let (since, mut act) = key.map_or((frame, Act::Stand), |(f, a)| (frame - f as f32, a));
            let t = since * dt;
            pace += ((speed / 0.5).min(1.0) - pace) * (1.0 - (-dt * 10.0).exp());
            if pace > 0.35 && matches!(act, Act::Sit | Act::Lie | Act::Sleep | Act::Beg) {
                act = Act::Stand;
            }
            let mut m = mood(act, t);
            // ---- steps: from a trot to a gallop
            let run = ((speed - 1.6) / 1.4).clamp(0.0, 1.0);
            let stride = 0.42 + 0.16 * speed.min(5.0);
            gait += speed * dt / stride;
            let duty = 0.58 - 0.2 * run;
            let mut paws = [Vec3::ZERO; 4];
            for (n, p) in paws.iter_mut().enumerate() {
                let (left, front) = (n % 2 == 0, n < 2);
                let trot = if left == front { 0.0 } else { 0.5 };
                let gallop = if front { 0.0 } else { 0.5 } + if left { 0.0 } else { 0.09 };
                let u = (gait + trot + (gallop - trot) * run).rem_euclid(1.0);
                let span = stride * duty;
                let (y, z) = if u < duty {
                    ((u / duty - 0.5) * span, 0.0)
                } else {
                    let w = (u - duty) / (1.0 - duty);
                    let e = w * w * (3.0 - 2.0 * w);
                    ((0.5 - e) * span, (PI * w).sin() * (0.075 + 0.05 * run))
                };
                *p = Vec3::new(0.0, y, z) * pace;
            }
            let beat = gait * TAU;
            let hop = pace * ((1.0 - run) * 0.012 * (2.0 * beat).cos() + run * 0.055 * (beat + 0.6).sin());
            m.pitch += pace * run * 0.13 * (beat - 0.5).sin();
            m.tail_up += pace * run * 0.35;
            m.jaw = m.jaw.max(0.22 * run * pace);
            m.tongue = m.tongue.max(0.7 * run * pace);
            m.wag *= 1.0 - 0.6 * run * pace;
            let mut lift = hop;
            let mut squash = 0.0;
            let mut roll = (-spin * speed * 0.03).clamp(-0.22, 0.22);
            let mut shake = 0.0;
            match act {
                Act::Happy | Act::Love if pace < 0.3 => {
                    let b = (t * 2.3).fract();
                    lift += 0.075 * (b * (1.0 - b) * 4.0);
                    squash += if b < 0.16 || b > 0.9 { -0.10 } else { 0.05 };
                    roll += 0.07 * (t * 2.3 * PI).sin();
                }
                Act::Shake if t < 0.95 => {
                    shake = (t * TAU * 7.5).sin() * (PI * (t / 0.95)).sin();
                    m.lid = 0.12;
                }
                Act::Jump => {
                    let (crouch, air) = (0.17, 0.52);
                    if t < crouch {
                        m.drop += 0.10;
                        squash -= 0.14;
                        m.head_pitch += 0.12;
                    } else if t < crouch + air {
                        let w = (t - crouch) / air;
                        lift += 0.62 * 4.0 * w * (1.0 - w);
                        squash += 0.10 * (1.0 - w);
                        m.pitch += 0.32 * (1.0 - 2.0 * w);
                        let tuck = (PI * w).sin();
                        m.front += Vec3::new(0.0, -0.09, 0.05) * tuck;
                        m.back += Vec3::new(0.0, 0.10, 0.03) * tuck;
                        m.ear += 0.5 * (w - 0.2);
                        m.jaw = 0.35;
                    } else if t < crouch + air + 0.14 {
                        m.drop += 0.09;
                        squash -= 0.16;
                    }
                }
                _ => {}
            }
            let breath = (frame * dt * if act == Act::Sleep { 1.7 } else { 2.9 }).sin() * if act == Act::Sleep { 0.022 } else { 0.008 };
            // ---- where it looks
            let (mut look_yaw, mut look_pitch) = (0.0, 0.0);
            if let Some(p) = looks {
                let d = Quat::from_rotation_z(-heading) * (p - pos - Vec3::Z * 0.62 * scale);
                look_yaw = d.x.atan2(-d.y).clamp(-1.15, 1.15);
                look_pitch = (-(d.z / d.truncate().length().max(0.05)).atan()).clamp(-0.85, 0.7);
            } else if act == Act::Stand && pace < 0.2 {
                // Curious even when nothing happens.
                let slot = (frame * dt / 1.9).floor();
                look_yaw = (hash01(c.seed, slot as u32, 5) - 0.5) * 0.7;
            }
            m.head_pitch = m.head_pitch * if looks.is_some() { 0.4 } else { 1.0 } + look_pitch;
            // ---- weight
            let n = 4;
            let h = dt / n as f32;
            let crown = pos / scale + Vec3::Z * lift + Quat::from_rotation_z(heading) * Vec3::new(0.0, -0.3, 0.6);
            let v = if i == -30 || step == Vec3::ZERO && (crown - old_top).length() > 0.5 { Vec3::ZERO } else { (crown - old_top) / dt };
            let acc = Quat::from_rotation_z(-heading) * ((v - old_v) / dt).clamp_length_max(90.0);
            (old_top, old_v) = (crown, v);
            for _ in 0..n {
                for (s, to) in body.iter_mut().zip([m.drop, m.pitch, roll + shake * 0.22, squash + breath]) {
                    s.pull(to, 17.0, 0.62, 0.0, h);
                }
                for (s, to) in head.iter_mut().zip([m.head_pitch + body[1].x * 0.85, look_yaw, m.head_roll - shake * 0.5, m.neck]) {
                    s.pull(to, 13.0, 0.6, 0.0, h);
                }
                for (s, to) in face.iter_mut().zip([m.jaw + 0.05 * m.tongue * (t * 22.0).sin(), m.tongue, m.lid, m.brow, 0.0]) {
                    s.pull(to, 20.0, 0.7, 0.0, h);
                }
                face[4].v += (-acc.x * 0.05 + spin * 0.03) * h * 20.0;
                for (e, side) in ears.iter_mut().zip([-1.0f32, 1.0]) {
                    // Falling lifts them, stopping throws them forward, turning opens them.
                    let up = (-v.z * 0.24).clamp(-0.1, 1.1);
                    e[0].pull(m.ear + 0.10 + up + shake * side * 0.9 + (spin * side * 0.05).clamp(-0.3, 0.5), 15.0, 0.30, acc.z * 1.2, h);
                    e[1].pull((speed * 0.13).min(0.6) + body[1].x * 0.5, 13.0, 0.28, acc.y * 1.5, h);
                }
                let swing = m.wag * ((frame * dt) * TAU * (1.4 + 1.5 * m.wag)).sin();
                tail[0].pull(m.tail_up, 11.0, 0.5, acc.z * 0.8, h);
                tail[1].pull(0.0, 11.0, 0.5, 0.0, h);
                let mut lead = swing - spin * 0.05;
                for s in &mut tail[2..] {
                    s.pull(lead, 19.0, 0.5, acc.x * 0.5, h);
                    lead = s.x;
                }
                for (f, to) in feet.iter_mut().zip([m.front, m.back]) {
                    for (s, to) in f.iter_mut().zip(to.to_array()) {
                        s.pull(to, 18.0, 0.8, 0.0, h);
                    }
                }
            }
            for (n, p) in paws.iter_mut().enumerate() {
                let f = &feet[n / 2];
                p.x += if n % 2 == 0 { -f[0].x } else { f[0].x };
                p.y += f[1].x;
                p.z = (p.z + f[2].x).max(0.0) + if act == Act::Jump { lift } else { 0.0 };
                if matches!(act, Act::Happy | Act::Love) && n < 2 {
                    p.z += lift.max(0.0);
                }
            }
            let every = 2.4 + 1.8 * hash01(c.seed, (frame * dt / 4.0) as u32, 1);
            let blink = (frame * dt + hash01(c.seed, 3, 3) * 3.0) % every;
            let lid = face[2].x * if blink < 0.13 { 0.08 } else { 1.0 };
            if i >= 0 {
                frames.push(Shape {
                    here: path[k].is_some(),
                    pos,
                    size,
                    heading,
                    body: [body[0].x - lift, body[1].x, body[2].x, body[3].x],
                    head: head.map(|s| s.x),
                    face: [face[0].x.max(0.0), face[1].x.max(0.0), lid.clamp(0.06, 1.2), face[3].x, face[4].x.clamp(-0.6, 0.6)],
                    eyes: act,
                    ears: ears.map(|e| [e[0].x.clamp(-0.12, 2.2), e[1].x.clamp(-0.9, 1.1)]),
                    tail: std::array::from_fn(|n| tail[n].x),
                    paws,
                });
            }
        }
        Self { start: start as f32, species: c.species, frames }
    }

    /// Every mesh of the animal at `frame`, in stage space.
    pub fn at(&self, frame: f32) -> Vec<(usize, Mat4)> {
        let x = (frame - self.start).clamp(0.0, (self.frames.len() - 1) as f32);
        let (a, b, k) = (&self.frames[x as usize], &self.frames[(x as usize + 1).min(self.frames.len() - 1)], x.fract());
        if !a.here || !b.here {
            return Vec::new();
        }
        let k = if a.pos.distance(b.pos) > a.size.x * 0.6 { 0.0 } else { k };
        let f = |p: f32, q: f32| p + (q - p) * k;
        let dog = self.species == Species::Dog;
        let rx = Mat4::from_rotation_x;
        let ry = Mat4::from_rotation_y;
        let rz = Mat4::from_rotation_z;
        let mv = Mat4::from_translation;
        let root = mv(a.pos.lerp(b.pos, k)) * rz(f(a.heading, b.heading)) * Mat4::from_scale(a.size.lerp(b.size, k));
        let [drop, pitch, roll, squash] = std::array::from_fn(|i| f(a.body[i], b.body[i]));
        let fat = Mat4::from_scale(Vec3::new(1.0 - squash * 0.5, 1.0 - squash * 0.25, 1.0 + squash));
        // Rearing pivots on the hips, not on the belly.
        let hips = Vec3::new(0.0, 0.16, 0.0);
        let rear = pitch.max(0.0);
        // Positive pitch raises the front (it faces -Y).
        let body = root * mv(Vec3::Z * (BODY_Z - drop) + hips - Vec3::Z * rear.min(1.2) * 0.02) * ry(roll) * rx(-pitch) * mv(-hips) * fat;
        let mut out = vec![(BODY, body)];

        let [hp, hy, hr, neck] = std::array::from_fn(|i| f(a.head[i], b.head[i]));
        let head = body * mv(NECK + Vec3::Z * neck) * rz(hy) * rx(hp) * ry(hr);
        out.push((HEAD, head));
        let [jaw, tongue, lid, brow, sway] = std::array::from_fn(|i| f(a.face[i], b.face[i]));
        let (mz, my) = if dog { (0.10, -0.33) } else { (0.095, -0.285) };
        if jaw > 0.03 {
            let at = head * mv(Vec3::new(0.0, my + 0.09, mz - 0.03)) * Mat4::from_scale(if dog { Vec3::ONE } else { Vec3::splat(0.72) });
            out.push((JAW, at * rx(jaw)));
            if tongue > 0.15 {
                let t = tongue.min(1.0);
                out.push((TONGUE, at * rx(jaw * 0.8) * mv(Vec3::new(0.0, -0.17, 0.02)) * rx(-0.35) * ry(sway) * Mat4::from_scale(Vec3::new(1.0, 1.0, t))));
            }
        }
        for (n, s) in [-1.0f32, 1.0].into_iter().enumerate() {
            let [open, back] = std::array::from_fn(|i| f(a.ears[n][i], b.ears[n][i]));
            let ear = if dog {
                mv(Vec3::new(s * 0.235, -0.07, 0.36)) * rx(back) * ry(-s * (open + 0.16))
            } else {
                mv(Vec3::new(s * 0.165, -0.09, 0.40)) * rx(-back * 0.35) * ry(s * (0.30 - (open - 0.1) * 0.3))
            };
            out.push((EAR + n, head * ear));
            let eye = head * mv(Vec3::new(s * 0.142, -0.318, 0.235)) * rz(s * 0.20) * rx(-0.06);
            out.push(match a.eyes {
                Act::Love => (EYE_LOVE, eye * Mat4::from_scale(Vec3::splat(1.0 + 0.09 * (frame * 0.5).sin()))),
                Act::Happy => (EYE_HAPPY, eye),
                _ => (EYE, eye * Mat4::from_scale(Vec3::new(1.0 + (1.0 - lid.min(1.0)) * 0.08, 1.0, lid))),
            });
            if brow.abs() > 0.08 {
                out.push((BROW, eye * mv(Vec3::new(-s * 0.005, -0.012, 0.115 - 0.035 * brow)) * ry(s * brow * 0.42)));
            }
        }
        // ---- legs: from the hip to a paw that stays where it stepped
        for n in 0..4 {
            let (s, front) = (if n % 2 == 0 { -1.0 } else { 1.0 }, n < 2);
            let hip = body.transform_point3(Vec3::new(s * HIP.x, if front { -HIP.y } else { HIP.y }, HIP.z));
            let off = a.paws[n].lerp(b.paws[n], k);
            let foot = Vec3::new(s * HIP.x, if front { -HIP.y } else { HIP.y }, 0.0) + off;
            let paw = root * mv(foot);
            let ankle = root.transform_point3(foot + Vec3::Z * 0.06);
            let d = ankle - hip;
            let size = a.size.x;
            let aim = Quat::from_rotation_arc(Vec3::NEG_Z, d.normalize_or(Vec3::NEG_Z));
            let heading = Quat::from_rotation_z(f(a.heading, b.heading));
            out.push((LEG, Mat4::from_scale_rotation_translation(Vec3::new(size, size, (d.length() + 0.03 * size).max(0.05 * size)), aim * heading, hip)));
            // In the air the paw hangs.
            let hang = (off.z * 3.0).min(0.9) * if front { 1.0 } else { 0.6 };
            out.push((PAW, paw * rx(hang)));
        }
        let mut link = body * mv(RUMP) * rx(-f(a.tail[0], b.tail[0]));
        for n in 0..TAIL_LINKS {
            let side = f(a.tail[2 + n], b.tail[2 + n]);
            link *= ry(side * 0.62) * rx(if dog { 0.24 } else { 0.10 + 0.22 * n as f32 });
            out.push((TAIL + n, link));
            link *= mv(Vec3::Z * if dog { 0.095 } else { 0.115 });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pet(speed: f32) -> (Vec<Vec<MeshPiece>>, Pet) {
        let plan = serde_json::from_value(serde_json::json!({
            "source":"check","end":120,"sets":{"A":["day"]},
            "shots":[{"name":"P","set":"A","camera":[[0,[0,-9,2],[0,0,1],35,0],[119,[0,-8,2],[0,0,1],35,0]]}],
            "stage_props":[{"name":"Perro","kind":"critter","set":"A","critter":{"acts":[[0,"stand"],[70,"sit"]]}}]
        }))
        .unwrap();
        let ir = xrust3d_core::plan::compile_plan_spec(&plan, "check", &[]).unwrap();
        let spec = &ir.stage_props[0];
        let c = spec.critter.as_ref().unwrap();
        let path = (0..120).map(|f| Some(Mat4::from_translation(Vec3::X * speed * (f as f32).min(60.0) / 30.0))).collect();
        (critter_meshes(c), Pet::new(c, spec, 0, 30, path, |_, _| None))
    }

    #[test]
    fn a_dog_walks_without_sinking_or_jumping_and_faces_where_it_goes() {
        for speed in [0.0, 0.8, 4.5] {
            let (meshes, p) = pet(speed);
            let mut before: Option<Vec3> = None;
            for f in 0..119 {
                let parts = p.at(f as f32);
                assert!(parts.iter().all(|(k, m)| *k < meshes.len() && m.is_finite()), "f{f}");
                let paws: Vec<Vec3> = parts.iter().filter(|x| x.0 == PAW).map(|x| x.1.w_axis.truncate()).collect();
                assert_eq!(paws.len(), 4);
                assert!(paws.iter().all(|q| q.z > -0.03 && q.z < 0.6), "{speed} f{f}: {paws:?}");
                let middle = paws.iter().sum::<Vec3>() / 4.0;
                if let Some(b) = before {
                    assert!(b.distance(middle) < 0.12 + speed / 30.0 * 2.0, "{speed} f{f}: jump of {}", b.distance(middle));
                }
                before = Some(middle);
            }
            if speed > 0.0 {
                let nose = p.at(50.0).iter().find(|x| x.0 == PAW).unwrap().1.transform_vector3(Vec3::NEG_Y);
                assert!(nose.x > 0.9, "looks towards +X: {nose}");
            }
        }
    }
}
