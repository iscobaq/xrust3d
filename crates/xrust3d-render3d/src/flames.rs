//! Fire and energy around a character (`auras` of an actor).
//!
//! Flamelets are born on the body, where it was at that moment, and rise from there: they wrap any pose and
//! trail behind whoever runs. Everything is a function of the frame, like the rest of the engine.

use crate::anim::{eval_actor_pose_ik, smootherstep, EvalCamera};
use crate::cast::{compute_bones, BoneId};
use crate::materials::hex_linear;
use crate::mesh::Vertex;
use crate::models::hash01;
use crate::physics::SecondaryPose;
use crate::rig::THIGH;
use crate::weather::number;
use glam::Vec3;
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{Aura, AuraStyle};
use xrust3d_core::plan::{Rig, SceneIr};

const JOINTS: usize = 14;
type Joints = [Vec3; JOINTS];

/// Joint pair, thickness of the body there, share of the flames and part of the body.
struct Segment(usize, usize, f32, f32, &'static str);
const SEGMENTS: [Segment; 10] = [
    Segment(0, 1, 0.30, 2.6, "head"),
    Segment(3, 2, 0.34, 3.4, "body"),
    Segment(4, 5, 0.17, 1.1, "body"),
    Segment(5, 6, 0.17, 1.4, "hands"),
    Segment(7, 8, 0.17, 1.1, "body"),
    Segment(8, 9, 0.17, 1.4, "hands"),
    Segment(3, 10, 0.20, 0.9, "body"),
    Segment(10, 11, 0.20, 1.2, "feet"),
    Segment(3, 12, 0.20, 0.9, "body"),
    Segment(12, 13, 0.20, 1.2, "feet"),
];

struct Body {
    actor: usize,
    first: u32,
    /// Joints on every frame of the actor's window, from `first`.
    joints: Vec<Joints>,
    scale: Vec<f32>,
}

pub struct Flames {
    bodies: Vec<Body>,
}

/// One aura ready to draw.
pub struct FlameDraw {
    pub vertices: Vec<Vertex>,
    /// Linear colours: outside, middle and heart of the flame.
    pub colors: [[f32; 3]; 3],
    /// How much it hides what is behind, against just adding light.
    pub cover: f32,
    pub bright: f32,
    /// Distance to the camera, for the depth of field.
    pub distance: f32,
    pub light: Option<(Vec3, f32, [f32; 3])>,
}

fn shot_start(ir: &SceneIr, frame: u32) -> u32 {
    ir.shots.iter().find(|s| frame >= s.start && frame < s.end).map_or(0, |s| s.start)
}

fn palette(a: &Aura<u32>) -> [[f32; 3]; 3] {
    let rgb = |hex: &str| {
        let c = hex_linear(hex);
        [c[0], c[1], c[2]]
    };
    match (&a.color, a.style) {
        (Some(hex), _) => {
            let mid = rgb(hex);
            let top = mid.iter().cloned().fold(0.05, f32::max);
            [mid.map(|v| (v / top).powf(1.9) * top * 0.75), mid, mid.map(|v| v + (1.0 - v) * 0.72)]
        }
        (None, AuraStyle::Fire) => [rgb("e4260a"), rgb("ff8412"), rgb("fff0a6")],
        (None, AuraStyle::Energy) => [rgb("0b4dff"), rgb("20c4ff"), rgb("e6fdff")],
    }
}

impl Flames {
    pub fn new(ir: &SceneIr) -> Self {
        let bodies = (ir.actors.iter().enumerate())
            .filter(|(_, a)| !a.auras.is_empty())
            .map(|(actor, a)| {
                let comps = ir.stages.iter().find(|s| s.name == a.set).map(|s| s.components.clone()).unwrap_or_default();
                let [first, end] = a.window.unwrap_or([0, ir.end.max(1)]);
                let end = end.min(ir.end.max(1)).max(first + 1);
                let (joints, scale) = (first..end)
                    .map(|f| {
                        let pose = eval_actor_pose_ik(a, &comps, f as f32, shot_start(ir, f) as f32, ir.ik);
                        let b = compute_bones(Vec3::ZERO, &pose, SecondaryPose::default());
                        let at = |id: BoneId| b.get(id).w_axis.truncate();
                        let bent = a.rig == Rig::Articulated;
                        let leg = pose.build.leg;
                        let limb = |upper: BoneId, lower: BoneId, end: Vec3, whole: Vec3| -> [Vec3; 2] {
                            if bent {
                                [at(lower), b.get(lower).transform_point3(end)]
                            } else {
                                [b.get(upper).transform_point3(whole * 0.5), b.get(upper).transform_point3(whole)]
                            }
                        };
                        let sole = Vec3::Z * ((THIGH - 0.86) * leg + 0.06);
                        let whole = Vec3::Z * (-0.80 * leg);
                        let [kl, fl] = limb(BoneId::LegL, BoneId::ShinL, sole, whole);
                        let [kr, fr] = limb(BoneId::LegR, BoneId::ShinR, sole, whole);
                        let (pl, pr) = (b.palm_l.w_axis.truncate(), b.palm_r.w_axis.truncate());
                        let elbow = |upper: BoneId, lower: BoneId, palm: Vec3| if bent { at(lower) } else { (at(upper) + palm) * 0.5 };
                        let j: Joints = [
                            b.head.transform_point3(Vec3::Z * 0.18),
                            b.head.transform_point3(Vec3::Z * 0.72),
                            b.torso.transform_point3(Vec3::Z * 0.84 * pose.build.torso),
                            b.torso.transform_point3(Vec3::Z * 0.04),
                            at(BoneId::ArmL),
                            elbow(BoneId::ArmL, BoneId::ForearmL, pl),
                            pl,
                            at(BoneId::ArmR),
                            elbow(BoneId::ArmR, BoneId::ForearmR, pr),
                            pr,
                            kl,
                            fl,
                            kr,
                            fr,
                        ];
                        (j, pose.size)
                    })
                    .unzip();
                Body { actor, first, joints, scale }
            })
            .collect();
        Self { bodies }
    }

    /// Joints at a fractional frame, never mixing two shots.
    fn at(body: &Body, frame: f32, start: f32, end: f32) -> (Joints, f32) {
        let x = (frame.clamp(start, end) - body.first as f32).clamp(0.0, (body.joints.len() - 1) as f32);
        let i = x as usize;
        let j = (i + 1).min(body.joints.len() - 1);
        let k = x - i as f32;
        (std::array::from_fn(|n| body.joints[i][n].lerp(body.joints[j][n], k)), body.scale[i] + (body.scale[j] - body.scale[i]) * k)
    }

    /// Everything that burns in `set` at `frame`. `origin` is where the set stands.
    pub fn draws(&self, ir: &SceneIr, set: &str, origin: Vec3, shot: [f32; 2], frame: f32, cam: &EvalCamera) -> Vec<FlameDraw> {
        let mut out = Vec::new();
        for body in &self.bodies {
            let a = &ir.actors[body.actor];
            if a.set != set || a.window.is_some_and(|w| (frame.floor() as u32) < w[0] || (frame.floor() as u32) >= w[1]) {
                continue;
            }
            for (n, aura) in a.auras.iter().enumerate() {
                out.extend(one(body, aura, n as u32, origin, shot, frame, ir.fps as f32, cam));
            }
        }
        out
    }
}

fn one(body: &Body, aura: &Aura<u32>, n: u32, origin: Vec3, shot: [f32; 2], frame: f32, fps: f32, cam: &EvalCamera) -> Option<FlameDraw> {
    let tick = fps / 30.0;
    let power = |f: f32| number(&aura.amount, f, 1.0).max(0.0);
    let now = power(frame);
    let recent = power((frame - 12.0).max(shot[0]));
    if now.max(recent) < 0.01 {
        return None;
    }
    let energy = aura.style == AuraStyle::Energy;
    let parts: Vec<&Segment> = SEGMENTS.iter().filter(|s| aura.on.is_empty() || aura.on.iter().any(|p| p == s.4)).collect();
    let total: f32 = parts.iter().map(|s| s.3).sum();
    let seed = aura.seed ^ (body.actor as u32 * 977 + n * 131);
    let forward = (cam.target - cam.eye).normalize_or(Vec3::Y);
    let right = forward.cross(Vec3::Z).normalize_or(Vec3::X);
    let mut v: Vec<Vertex> = Vec::new();
    let ring = |v: &mut Vec<Vertex>, p: Vec3, r: f32, strength: f32| {
        let c = |x: f32, y: f32| Vertex { pos: (p + Vec3::new(x, y, 0.0) * r).to_array(), normal: [strength, 0.0, 4.0], uv: [x, y] };
        v.extend([c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0), c(-1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)]);
    };
    let quad = |v: &mut Vec<Vertex>, p: Vec3, up: Vec3, w: f32, h: f32, data: [f32; 3], y0: f32| {
        let side = forward.cross(up).normalize_or(right) * w;
        let c = |x: f32, y: f32| Vertex { pos: (p + side * x + up * (h * y)).to_array(), normal: data, uv: [x, y] };
        v.extend([c(-1.0, y0), c(1.0, y0), c(1.0, 1.0), c(-1.0, y0), c(1.0, 1.0), c(-1.0, 1.0)]);
    };

    let (joints, scale) = Flames::at(body, frame, shot[0], shot[1]);
    let size = scale * aura.size as f32;
    let whole = parts.len() > 6;
    let middle = parts.iter().map(|s| (joints[s.0] + joints[s.1]) * 0.5 * s.3).sum::<Vec3>() / total.max(0.01);
    // Soft light behind the body.
    let wide = if whole { 1.75 } else { 0.95 } * size * (0.75 + 0.25 * now.min(3.0));
    if energy && whole {
        let floor = joints[11].z.min(joints[13].z) - 0.03 * scale;
        ring(&mut v, origin + middle.with_z(floor), 1.35 * size * (0.8 + 0.25 * now.min(3.0)), now.min(1.5));
    }
    quad(&mut v, origin + middle + forward * 0.6 * scale, Vec3::Z, wide, wide * 1.25, [0.10 * now.min(1.6), 0.0, 1.0], -1.0);

    let count = (total * if energy { 15.0 } else { 14.0 }) as u32;
    for i in 0..count {
        let r0 = |c: u32| hash01(seed, i, c);
        let life = (if energy { 11.0 } else { 15.0 }) * (0.75 + 0.6 * r0(0));
        let x = frame / (life * tick) + r0(1) * 7.0;
        let (cycle, u) = (x.floor(), x.fract());
        let r = |c: u32| hash01(seed ^ 0x9e37, i.wrapping_mul(613).wrapping_add(cycle as u32), c);
        let born = frame - u * life * tick;
        let p = power(born.max(shot[0]));
        if r(0) >= p {
            continue;
        }
        let mut pick = r(1) * total;
        let seg = parts.iter().find(|s| { pick -= s.3; pick <= 0.0 }).unwrap_or(&parts[0]);
        let (j, s) = Flames::at(body, born, shot[0], shot[1]);
        // Half carried along by the body, half left behind: a runner drags a tail, not a wall of fire.
        let here = joints[seg.0].lerp(joints[seg.1], r(2));
        let axis = j[seg.0].lerp(j[seg.1], r(2)).lerp(here, 0.55);
        let wind = (axis - here).clamp_length_max(1.2);
        let lean = (Vec3::Z + wind * 1.5).normalize();
        let turn = r(3) * TAU;
        let around = Vec3::new(turn.cos(), turn.sin(), 0.0) * seg.2 * s;
        let grow = p.sqrt().min(2.2) * s * aura.size as f32;
        let secs = u * life / 30.0;
        // Flames lean together as they climb, which draws the pointed top.
        let gather = 1.0 - 0.55 * u;
        let sway = Vec3::new((secs * 9.0 + turn).sin(), (secs * 7.0 + turn * 2.0).cos(), 0.0) * 0.05 * u * grow;
        let climb = (if energy { 2.3 } else { 1.55 }) * secs * (0.7 + 0.6 * r(4)) * grow;
        let show = smootherstep(u / 0.16) * (1.0 - u).powf(0.6);
        let (w, h) = (0.36 * grow * (0.70 + 0.6 * r(5)) * show.sqrt(), 1.05 * grow * (0.6 + 0.8 * r(6)) * (0.35 + 0.65 * show));
        // Most of them burn behind the body, so the face stays clear.
        let front = r(7) < 0.16 && seg.4 == "feet";
        let depth = if front { -0.26 } else if seg.4 == "head" { 0.62 } else { 0.40 } * s;
        let mut at = origin + axis + around * gather + sway + Vec3::Z * (climb - 0.30 * grow) + forward * depth;
        // A flat flame in front of the head would slice through the hat: send it behind.
        let to_head = at - (origin + joints[1]);
        if !front && to_head.dot(right).abs() < 0.46 * s + w * 0.8 && to_head.z + h > -0.6 * s {
            at += forward * (0.62 * s - to_head.dot(forward)).max(0.0);
        }
        quad(&mut v, at, lean, w, h, [r(8), show.min(1.0) * if front { 0.40 } else { 1.0 }, 0.0], 0.0);
    }

    if aura.sparks {
        let sparks = (total * 2.6) as u32;
        for i in 0..sparks {
            let life = 26.0 * (0.7 + 0.7 * hash01(seed, i, 21));
            let x = frame / (life * tick) + hash01(seed, i, 22) * 5.0;
            let (cycle, u) = (x.floor(), x.fract());
            let r = |c: u32| hash01(seed ^ 0x77, i.wrapping_mul(311).wrapping_add(cycle as u32), c);
            let born = frame - u * life * tick;
            let p = power(born.max(shot[0]));
            if r(0) >= p {
                continue;
            }
            let (j, s) = Flames::at(body, born, shot[0], shot[1]);
            let seg = parts[(r(1) * parts.len() as f32) as usize % parts.len()];
            let turn = r(3) * TAU;
            let out = Vec3::new(turn.cos(), turn.sin(), 0.0);
            let secs = u * life / 30.0;
            let at = j[seg.0].lerp(j[seg.1], r(2)) + out * (seg.2 + 0.05 + (0.35 + 0.4 * r(4)) * secs) * s
                + Vec3::Z * (1.3 + 1.6 * r(5)) * secs * s * p.sqrt()
                + Vec3::new((secs * 8.0 + turn).sin(), (secs * 6.0).cos(), 0.0) * 0.06 * s;
            let d = 0.026 * s * (0.6 + 0.8 * r(6)) * (1.0 - u).sqrt();
            quad(&mut v, origin + at, Vec3::Z, d, d, [1.0 - u, 0.0, 2.0], -1.0);
        }
    }

    if energy {
        // Electric arcs: a jagged path beside the body, redrawn every couple of frames.
        for i in 0..(total * 0.7) as u32 {
            let life = 5.0 + 4.0 * hash01(seed, i, 41);
            let x = frame / (life * tick) + hash01(seed, i, 42) * 9.0;
            let (cycle, u) = (x.floor(), x.fract());
            let shape = (frame / (2.0 * tick)).floor() as u32;
            let r = |c: u32| hash01(seed ^ 0x1f3, i.wrapping_mul(739).wrapping_add(cycle as u32), c);
            if r(0) >= 0.55 * now.min(1.6) {
                continue;
            }
            let seg = parts[(r(1) * parts.len() as f32) as usize % parts.len()];
            let side = if r(2) < 0.5 { -1.0 } else { 1.0 };
            let (a0, b0) = (joints[seg.0], joints[seg.1]);
            const STEPS: usize = 9;
            let path: [Vec3; STEPS + 1] = std::array::from_fn(|k| {
                let t = k as f32 / STEPS as f32;
                let jag = |c: u32| hash01(seed ^ shape.wrapping_mul(7919), i * 64 + k as u32, c) - 0.5;
                let bulge = (t * PI).sin();
                let mut p = a0.lerp(b0, t * 1.15 - 0.05) + right * side * (seg.2 + 0.05 + (0.10 + 0.32 * r(3)) * bulge) * scale;
                p += (right * jag(1) + Vec3::Z * jag(2)) * 0.20 * scale - forward * 0.10 * scale;
                origin + p
            });
            for k in 0..STEPS {
                let run = path[k + 1] - path[k];
                quad(&mut v, path[k] - run * 0.08, run.normalize_or(Vec3::Z), 0.030 * scale * (1.0 - 0.5 * u), run.length() * 1.16, [1.0 - u * u, 0.0, 3.0], 0.0);
            }
        }
    }

    let colors = palette(aura);
    let frame = frame / tick;
    let flicker = 0.88 + 0.12 * ((frame * 0.9).sin() * (frame * 0.37 + 1.3).sin());
    let light = (aura.light > 0.0).then(|| (origin + middle - forward * 0.75 * scale + Vec3::Z * 0.2, 1.5 * now.min(3.0).sqrt() * flicker * aura.light as f32 * if whole { 1.0 } else { 0.6 }, colors[1].map(|c| c * 0.68 + 0.32)));
    Some(FlameDraw {
        vertices: v,
        colors,
        cover: if energy { 0.45 } else { 0.80 },
        bright: if energy { 2.1 } else { 2.3 },
        distance: (origin + middle).distance(cam.eye),
        light,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::eval_camera;
    use xrust3d_core::plan::{PlanSpec, SceneIr};

    fn scene(auras: serde_json::Value) -> SceneIr {
        let plan: PlanSpec = serde_json::from_value(serde_json::json!({
            "source": "demo", "end": 60, "sets": {"Arena": ["sky"]},
            "actors": [{"name": "Isco", "kind": "isco_v4", "set": "Arena", "rig": "articulated", "auras": auras,
                "poses": [[0, {"loc": [0, 0, 0]}], [59, {"loc": [8, 0, 0]}]]}],
            "shots": [{"name": "a", "set": "Arena", "camera": [[0, [0, -8, 2], [0, 0, 1.5], 60, 0], [59, [0, -8, 2], [0, 0, 1.5], 60, 0]]}]
        }))
        .unwrap();
        xrust3d_core::plan::compile_plan_spec(&plan, "demo", &[]).unwrap()
    }

    fn at(ir: &SceneIr, frame: f32) -> Vec<FlameDraw> {
        let cam = eval_camera(&ir.shots[0], Vec3::ZERO, frame, 1080, 1920);
        Flames::new(ir).draws(ir, "Arena", Vec3::ZERO, [0.0, 59.0], frame, &cam)
    }

    #[test]
    fn burns_around_the_body_and_repeats() {
        assert!(at(&scene(serde_json::json!([])), 30.0).is_empty());
        let ir = scene(serde_json::json!([{"style": "energy"}]));
        let (a, b) = (at(&ir, 40.0), at(&ir, 40.0));
        assert_eq!(bytemuck::cast_slice::<_, u8>(&a[0].vertices), bytemuck::cast_slice::<_, u8>(&b[0].vertices));
        // By frame 40 the runner is past x = 5 and most of the fire went along.
        let near = a[0].vertices.iter().filter(|v| (v.pos[0] - 5.4).abs() < 2.4).count();
        assert!(near * 10 > a[0].vertices.len() * 8, "{near} de {}", a[0].vertices.len());
    }

    #[test]
    fn amount_turns_it_off_and_hands_burn_less() {
        let off = scene(serde_json::json!([{"amount": [[0, 0]]}]));
        assert!(at(&off, 30.0).is_empty());
        let (all, hands) = (scene(serde_json::json!([{}])), scene(serde_json::json!([{"on": ["hands"]}])));
        assert!(at(&hands, 30.0)[0].vertices.len() * 2 < at(&all, 30.0)[0].vertices.len());
    }
}
