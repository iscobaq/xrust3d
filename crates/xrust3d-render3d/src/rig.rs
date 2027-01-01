//! Articulated rig: elbows, knees, two-bone IK, a planted walk/run cycle and body actions.
//!
//! Actors opt in with `"rig": "articulated"`. The classic one-piece body never enters this module,
//! so older episodes render exactly as before. Leg angles follow the engine convention
//! (positive = backwards), arm pitch is negative forwards, and flexion is always positive.

use crate::acting::style;
use crate::anim::{eval_pose_vec2, eval_spline_vec3, name_phase, smootherstep, EvalActorPose};
use crate::cast::{BoneId, BuiltActor, MeshPiece};
use crate::ik::stage_ground_height;
use crate::mesh::{euler_xyz_deg, CpuMesh, Vertex};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{ActionKind, Side};
use xrust3d_core::plan::{ActorPose, ResolvedActor};

/// Shoulder -> elbow and elbow -> palm, in actor units.
pub const UPPER_ARM: f32 = 0.40;
pub const FOREARM: f32 = 0.353;
/// Elbow -> knuckles, for actions that touch with the end of the fist.
const KNUCKLES: f32 = 0.43;
/// Hip -> knee and knee -> sole.
pub const THIGH: f32 = 0.42;
const SHIN: f32 = 0.44;
const HIP: f32 = THIGH + SHIN;
const KNEE_RADIUS: f32 = 0.22;

/// Length of the legs, torso and arms relative to the classic body. Widths, shoes, hands and head
/// keep their size, so a taller character does not look like a zoomed one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Build {
    pub leg: f32,
    pub torso: f32,
    pub arm: f32,
    pub joints: Joints,
    /// Feminine Roblox Woman/Girl silhouette (slimmer shoulders/waist/arms, fuller curved hips).
    pub fem: bool,
}

/// How the limbs meet the torso.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Joints {
    /// Boxes beside the torso, as on the classic body.
    Loose,
    /// Shoulders and hips are balls sunk into the torso (`unido.rs`).
    Ball,
    /// Square body of classic proportions: each limb is half as wide as the torso (`unido.rs`).
    Block,
}

impl Build {
    pub fn of(kind: &str) -> Self {
        if kind == crate::isco::KIND {
            crate::isco::ISCO
        } else if crate::isco::slim(kind) {
            crate::isco::BUILD
        } else {
            Self { leg: 1.0, torso: 1.0, arm: 1.0, joints: Joints::Loose, fem: false }
        }
    }
    pub fn of_actor(spec: &ResolvedActor) -> Self {
        let k = Self::of(&spec.kind);
        let fem = crate::unido::wants_fem(spec);
        match crate::unido::wants(spec) {
            Joints::Loose => Self { fem, ..k },
            joints @ Joints::Ball => Self { arm: 1.0, joints, fem, ..k },
            // Shorter legs, so the torso stops looking narrow.
            joints @ Joints::Block => Self { arm: 1.0, leg: k.leg * 0.9, joints, fem, ..k },
        }
    }
    pub fn joined(&self) -> bool {
        self.joints != Joints::Loose
    }
    /// Sideways distance of each hip.
    pub fn hip_x(&self) -> f32 {
        match self.joints {
            Joints::Loose => 0.215,
            Joints::Ball => crate::unido::HIP_X,
            Joints::Block => {
                if self.fem {
                    crate::unido::FEM_BLOCK_HIP_X
                } else {
                    crate::unido::BLOCK_HIP_X
                }
            }
        }
    }
    /// Torso origin above the floor.
    pub fn hip(&self) -> f32 {
        // Written out: THIGH + SHIN rounds to a different float and would shift the classic body.
        0.86 * self.leg
    }
    pub fn shoulder(&self, right: bool) -> Vec3 {
        if self.joined() {
            let s = if self.joints == Joints::Block {
                if self.fem {
                    crate::unido::FEM_BLOCK_SHOULDER
                } else {
                    crate::unido::BLOCK_SHOULDER
                }
            } else if self.fem {
                crate::unido::FEM_SHOULDER
            } else {
                crate::unido::SHOULDER
            };
            return Vec3::new(if right { s.x } else { -s.x }, s.y, s.z);
        }
        Vec3::new(if right { 0.635 } else { -0.635 }, 0.0, 0.82 * self.torso)
    }
}

// ---------- Splitting one-piece limbs ----------

fn lower_bone(b: BoneId, k: Build) -> Option<(BoneId, f32)> {
    match b {
        BoneId::ArmL => Some((BoneId::ForearmL, UPPER_ARM * k.arm)),
        BoneId::ArmR => Some((BoneId::ForearmR, UPPER_ARM * k.arm)),
        BoneId::LegL => Some((BoneId::ShinL, THIGH * k.leg)),
        BoneId::LegR => Some((BoneId::ShinR, THIGH * k.leg)),
        _ => None,
    }
}

fn lerp_vertex(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    Vertex {
        pos: Vec3::from(a.pos).lerp(Vec3::from(b.pos), t).to_array(),
        normal: Vec3::from(a.normal).lerp(Vec3::from(b.normal), t).normalize_or_zero().to_array(),
        uv: Vec2::from(a.uv).lerp(Vec2::from(b.uv), t).to_array(),
    }
}

/// Keep the part of `mesh` above (`keep_upper`) or below the plane `z = cut`.
/// `rim` collects the cut segments so the joint can continue the same texture.
fn clip_z(mesh: &CpuMesh, cut: f32, keep_upper: bool, rim: &mut Vec<[Vertex; 2]>) -> CpuMesh {
    let side = |v: &Vertex| if keep_upper { v.pos[2] - cut } else { cut - v.pos[2] };
    let mut out = CpuMesh::new();
    for tri in mesh.indices.chunks_exact(3) {
        let t: [Vertex; 3] = std::array::from_fn(|i| mesh.vertices[tri[i] as usize]);
        let mut poly: Vec<Vertex> = Vec::with_capacity(4);
        let mut crossing: Vec<Vertex> = Vec::with_capacity(2);
        for i in 0..3 {
            let (a, b) = (&t[i], &t[(i + 1) % 3]);
            let (da, db) = (side(a), side(b));
            if da >= 0.0 {
                poly.push(*a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let v = lerp_vertex(a, b, da / (da - db));
                poly.push(v);
                crossing.push(v);
            }
        }
        if let [a, b] = crossing[..] {
            rim.push([a, b]);
        }
        let base = out.vertices.len() as u32;
        for i in 2..poly.len() as u32 {
            out.indices.extend_from_slice(&[base, base + i - 1, base + i]);
        }
        if poly.len() >= 3 {
            out.vertices.extend(poly);
        }
    }
    out
}

/// Rounded joint across X that hides the open ends when the limb bends.
fn joint_piece(rim: &[[Vertex; 2]], cut: f32, src: &MeshPiece) -> MeshPiece {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for v in rim.iter().flatten() {
        lo = lo.min(Vec3::from(v.pos));
        hi = hi.max(Vec3::from(v.pos));
    }
    let c = (lo + hi) * 0.5;
    // Follow the outline of the cut, chamfers included, so a straight limb shows no knob.
    let half_depth = |x: f32| {
        rim.iter()
            .filter_map(|[a, b]| {
                let (a, b) = (Vec3::from(a.pos), Vec3::from(b.pos));
                let (x0, x1) = (a.x.min(b.x), a.x.max(b.x));
                (x >= x0 - 1e-4 && x <= x1 + 1e-4).then(|| {
                    if x1 - x0 < 1e-4 {
                        // The flat side: its far end belongs to the chamfer that starts there.
                        (a.y - c.y).abs().max((b.y - c.y).abs())
                    } else {
                        (a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x) - c.y).abs()
                    }
                })
            })
            .fold(0.0, f32::max)
    };
    let mut xs: Vec<f32> = rim.iter().flatten().map(|v| v.pos[0]).chain([c.x]).collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    let cols: Vec<(f32, f32)> =
        xs.iter().map(|&x| (c.x + (x - c.x) * 0.985, (half_depth(x) - 0.004).max(0.01))).collect();
    let uv_at = |p: Vec2| -> [f32; 2] {
        let mut best = (f32::MAX, [0.0; 2]);
        for [a, b] in rim {
            let (pa, pb) = (Vec3::from(a.pos).truncate(), Vec3::from(b.pos).truncate());
            let ab = pb - pa;
            let t = ((p - pa).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let d = (pa + ab * t - p).length_squared();
            if d < best.0 {
                best = (d, Vec2::from(a.uv).lerp(Vec2::from(b.uv), t).to_array());
            }
        }
        best.1
    };
    // Rounded corners turn the light towards the flank; flat chamfers keep their plain shading.
    let lean = |j: usize| {
        if cols.len() <= 8 {
            return 0.0;
        }
        let ((x0, r0), (x1, r1)) = (cols[j.saturating_sub(1)], cols[(j + 1).min(cols.len() - 1)]);
        ((r0 - r1) / (x1 - x0).max(1e-4)).clamp(-4.0, 4.0)
    };
    const SEGS: usize = 28;
    let mut m = CpuMesh::new();
    for i in 0..=SEGS {
        let a = i as f32 / SEGS as f32 * TAU;
        let (s, k) = a.sin_cos();
        for (j, &(x, r)) in cols.iter().enumerate() {
            // Front half samples the front face, back half the back face.
            let face_y = if k < 0.0 { lo.y } else { hi.y };
            m.vertices.push(Vertex {
                pos: [x, c.y + r * k, cut + r * s],
                normal: Vec3::new(lean(j), k, s).normalize().to_array(),
                uv: uv_at(Vec2::new(x, face_y)),
            });
        }
    }
    let w = cols.len() as u32;
    for i in 0..SEGS as u32 {
        for j in 0..w - 1 {
            let q = i * w + j;
            m.indices.extend_from_slice(&[q, q + 1, q + w + 1, q, q + w + 1, q + w]);
        }
    }
    for sx in [-1.0_f32, 1.0] {
        let base = m.vertices.len() as u32;
        let (x, r) = if sx < 0.0 { cols[0] } else { cols[cols.len() - 1] };
        let uv = uv_at(Vec2::new(if sx < 0.0 { lo.x } else { hi.x }, c.y));
        m.vertices.push(Vertex { pos: [x, c.y, cut], normal: [sx, 0.0, 0.0], uv });
        for i in 0..=SEGS {
            let (s, k) = (i as f32 / SEGS as f32 * TAU).sin_cos();
            m.vertices.push(Vertex { pos: [x, c.y + r * k, cut + r * s], normal: [sx, 0.0, 0.0], uv });
        }
        for i in 1..=SEGS as u32 {
            let t = if sx > 0.0 { [base, base + i, base + i + 1] } else { [base, base + i + 1, base + i] };
            m.indices.extend_from_slice(&t);
        }
    }
    MeshPiece { mesh: m, mat: src.mat.clone(), local_mat: Mat4::IDENTITY }
}

type Split = Vec<(BoneId, MeshPiece)>;

/// Split one limb piece. The second value is the joint candidate with its cut perimeter.
fn split_piece(bone: BoneId, piece: &MeshPiece, k: Build) -> (Split, Option<(f32, MeshPiece)>) {
    let Some((lower, joint)) = lower_bone(bone, k) else {
        return (vec![(bone, piece.clone())], None);
    };
    let cut = -joint;
    let mut baked = CpuMesh::new();
    baked.append_transformed(&piece.mesh, piece.local_mat);
    let (lo, hi) = baked.vertices.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v.pos[2]), h.max(v.pos[2])));
    let down = Mat4::from_translation(Vec3::new(0.0, 0.0, joint));
    let as_lower = |mesh: CpuMesh| {
        let mut m = CpuMesh::new();
        m.append_transformed(&mesh, down);
        (lower, MeshPiece { mesh: m, mat: piece.mat.clone(), local_mat: Mat4::IDENTITY })
    };
    // Cuffs, bands and buckles that barely touch the joint stay rigid on one side.
    let span = (hi - lo).max(1e-5);
    if (hi - cut) / span < 0.2 {
        return (vec![as_lower(baked)], None);
    }
    if (cut - lo) / span < 0.2 {
        return (vec![(bone, MeshPiece { mesh: baked, mat: piece.mat.clone(), local_mat: Mat4::IDENTITY })], None);
    }
    let mut rim = Vec::new();
    let upper_mesh = clip_z(&baked, cut, true, &mut rim);
    let lower_mesh = clip_z(&baked, cut, false, &mut Vec::new());
    let upper = (bone, MeshPiece { mesh: upper_mesh, mat: piece.mat.clone(), local_mat: Mat4::IDENTITY });
    let perimeter: f32 = rim.iter().map(|[a, b]| Vec3::from(a.pos).distance(Vec3::from(b.pos))).sum();
    let joint = (perimeter > 0.6).then(|| (perimeter, joint_piece(&rim, cut, piece)));
    (vec![upper, as_lower(lower_mesh)], joint)
}

/// Turn a freshly built one-piece actor into an articulated one.
pub fn articulate(built: &mut BuiltActor, k: Build) {
    let mut joints: Vec<(BoneId, bool, f32, MeshPiece)> = Vec::new();
    let mut pieces = Vec::with_capacity(built.pieces.len() + 8);
    for (bone, piece) in &built.pieces {
        let (split, joint) = split_piece(*bone, piece, k);
        pieces.extend(split);
        if let Some((per, jp)) = joint {
            let masked = jp.mat.alpha_cutoff > 0.0;
            match joints.iter_mut().find(|(b, m, ..)| *b == *bone && *m == masked) {
                Some(cur) if per > cur.2 => (cur.2, cur.3) = (per, jp),
                Some(_) => {}
                None => joints.push((*bone, masked, per, jp)),
            }
        }
    }
    pieces.extend(joints.into_iter().map(|(b, _, _, p)| (b, p)));
    built.pieces = pieces;

    let mut timed = Vec::new();
    let mut add_timed = |bone: BoneId, win: Option<[u32; 2]>, piece: &MeshPiece| {
        let (split, joint) = split_piece(bone, piece, k);
        timed.extend(split.into_iter().map(|(b, p)| (b, win, p)));
        if let Some((_, jp)) = joint {
            timed.push((bone, win, jp));
        }
    };
    for (bone, win, piece) in &built.timed_pieces {
        add_timed(*bone, *win, piece);
    }
    if let Some((until, burnt, clean)) = built.arm_r_burn_swap.take() {
        add_timed(BoneId::ArmR, Some([0, until]), &burnt);
        add_timed(BoneId::ArmR, Some([until, u32::MAX]), &clean);
    }
    built.timed_pieces = timed;

    if let Some(wd) = &mut built.wrist_digit {
        if let Some((lower, joint)) = lower_bone(wd.bone, k) {
            wd.bone = lower;
            wd.base_local = Mat4::from_translation(Vec3::new(0.0, 0.0, joint)) * wd.base_local;
        }
    }
    for (bone, off) in built.anchors.values_mut() {
        if let Some((lower, joint)) = lower_bone(*bone, k) {
            if off.z < -joint {
                *bone = lower;
                off.z += joint;
            }
        }
    }
}

// ---------- Two-bone IK ----------

/// Shoulder angles and elbow flexion that put the hand on `target` (torso space, relative to the
/// shoulder). The elbow falls down, out and slightly back. Unreachable targets stretch the arm.
pub fn solve_arm(target: Vec3, is_right: bool, lower: f32) -> ([f32; 3], f32) {
    let side = if is_right { 1.0 } else { -1.0 };
    let reach = target.length().clamp((UPPER_ARM - lower).abs() + 0.06, UPPER_ARM + lower - 0.002);
    let u = target.try_normalize().unwrap_or(Vec3::NEG_Z);
    let cos_inner = (UPPER_ARM * UPPER_ARM + lower * lower - reach * reach) / (2.0 * UPPER_ARM * lower);
    let elbow = PI - cos_inner.clamp(-1.0, 1.0).acos();
    // Hand direction before the shoulder turns.
    let s = lower * elbow.sin() / reach;
    let c = (UPPER_ARM + lower * elbow.cos()) / reach;
    let from = Mat3::from_cols(Vec3::X, Vec3::new(0.0, -s, -c), Vec3::new(0.0, c, -s));
    let pole = Vec3::new(side * 0.55, 0.35, -0.75);
    let p = (pole - u * pole.dot(u)).try_normalize().unwrap_or(Vec3::Y);
    let to = Mat3::from_cols(u.cross(p), u, p);
    let (rz, ry, rx) = Quat::from_mat3(&(to * from.transpose())).to_euler(EulerRot::ZYX);
    ([rx.to_degrees(), ry.to_degrees(), rz.to_degrees()], elbow.to_degrees())
}

/// Hip and knee angles (degrees) that put the middle of the sole `forward` metres ahead of the
/// hip and `down` below it.
pub(crate) fn solve_leg(forward: f32, down: f32) -> (f32, f32) {
    let d = forward.hypot(down).clamp(0.24, HIP - 0.002);
    let line = (-forward).atan2(down);
    let inner = ((THIGH * THIGH + d * d - SHIN * SHIN) / (2.0 * THIGH * d)).clamp(-1.0, 1.0).acos();
    let knee = PI - ((THIGH * THIGH + SHIN * SHIN - d * d) / (2.0 * THIGH * SHIN)).clamp(-1.0, 1.0).acos();
    ((line - inner).to_degrees(), knee.to_degrees())
}

/// Shoe length in front of and behind the leg axis.
fn shoe(spec: &ResolvedActor) -> (f32, f32) {
    let joints = crate::unido::wants(spec);
    if joints == Joints::Block {
        if crate::isco::wears_shoes(spec) { (0.32, 0.235) } else { (0.225, 0.225) }
    } else if spec.kind.starts_with("star_") || crate::isco::wears_shoes(spec) { (0.29, 0.21) } else if joints == Joints::Ball { (0.31, 0.19) } else if spec.kind == crate::isco::KIND { (0.19, 0.19) } else { (0.22, 0.22) }
}

/// Lowest point of a leg relative to the sole height of a straight standing leg, in leg units.
fn leg_low_point(hip_deg: f32, knee_deg: f32, (toe, heel): (f32, f32), knee: f32) -> f32 {
    let (t, s) = (hip_deg.to_radians(), (hip_deg + knee_deg).to_radians());
    let knee_z = HIP - THIGH * t.cos();
    let sole = knee_z - SHIN * s.cos();
    (sole - toe * s.sin()).min(sole + heel * s.sin()).min(knee_z - knee)
}

/// Blend two shoulder rotations along the shortest arc.
fn blend_euler(a: [f32; 3], b: [f32; 3], w: f32) -> [f32; 3] {
    if w >= 0.999 {
        return b;
    }
    let q = |e: [f32; 3]| Quat::from_mat4(&euler_xyz_deg(e));
    let (rz, ry, rx) = q(a).slerp(q(b), w).to_euler(EulerRot::ZYX);
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

// ---------- Locomotion ----------

struct Gait {
    /// Steps taken since the shot began, in cycles.
    phase: f32,
    weight: f32,
    run: f32,
    /// +1 walking where the actor looks, -1 backwards.
    along: f32,
    /// Square body: runs upright on a straight supporting leg, with a small hop between steps.
    block: bool,
    /// Length of the steps next to a neutral walk, and extra knee on the leg that swings.
    stride: f32,
    lift: f32,
}

/// Length of a full two-step cycle relative to body size. The square body takes shorter, quicker steps.
fn cycle_length(run: f32, block: bool) -> f32 {
    1.24 + if block { 0.62 } else { 1.06 } * run
}

/// `size` is the size of the legs: long legs take longer strides.
fn gait(spec: &ResolvedActor, frame: f32, shot_start: f32, yaw: f32, size: f32) -> Option<Gait> {
    let pts: Vec<(f32, [f32; 3])> = spec
        .poses
        .iter()
        .filter_map(|(k, p)| p.loc.map(|l| (*k as f32, l.map(|v| v as f32))))
        .collect();
    if pts.len() < 2 {
        return None;
    }
    let at = |f: f32| Vec3::from(eval_spline_vec3(&pts, f, [0.0; 3])).truncate();
    let unit_speed = |d: Vec2, frames: f32| d.length() * spec.fps as f32 / frames / size;
    let run_of = |v: f32| smootherstep((v - 1.8) / 2.4);
    let block = crate::unido::wants(spec) == Joints::Block;

    // The stride opens with speed, so count steps along the path instead of dividing by one length.
    let tick = spec.fps as f32 / 30.0;
    let stride = |f: f32| if spec.mood.is_empty() { 1.0 } else { style(&spec.mood, f, tick).stride };
    let mut phase = name_phase(&spec.name) / TAU;
    let mut f = shot_start;
    let mut prev = at(f);
    while f < frame - 1e-3 {
        let step = (frame - f).min(1.0);
        let cur = at(f + step);
        let v = unit_speed(cur - prev, step);
        if v < 14.0 {
            phase += (cur - prev).length() / size / (cycle_length(run_of(v), block) * stride(f + step));
        }
        prev = cur;
        f += step;
    }

    // Centred, slightly wide window: starts and stops ease in.
    let (fa, fb) = ((frame - 1.5).max(shot_start), frame + 1.5);
    let d = at(fb) - at(fa);
    let v = unit_speed(d, fb - fa);
    if v >= 14.0 {
        return None;
    }
    let facing = Vec2::new(yaw.to_radians().sin(), -yaw.to_radians().cos());
    Some(Gait { phase, weight: smootherstep((v - 0.12) / 0.75), run: run_of(v), along: d.normalize_or_zero().dot(facing), block, stride: stride(frame), lift: if spec.mood.is_empty() { 0.0 } else { style(&spec.mood, frame, tick).knee } })
}

/// One leg of the cycle: planted and moving back with the ground, then lifted through.
fn gait_leg(phase: f32, g: &Gait, pelvis: f32, shoe: (f32, f32)) -> (f32, f32) {
    let stance = 0.60 - 0.24 * g.run;
    let half = cycle_length(g.run, false) * g.stride * stance * 0.5;
    let p = phase.rem_euclid(1.0);
    let (fwd, lift) = if p < stance {
        (half * (1.0 - 2.0 * p / stance), 0.0)
    } else {
        let u = (p - stance) / (1.0 - stance);
        // Leaves and lands at ground speed: no visible kick at either end.
        let v = -2.0 * half * (1.0 - stance) / stance;
        let (u2, u3) = (u * u, u * u * u);
        let x = (2.0 * u3 - 3.0 * u2 + 1.0) * -half + (u3 - 2.0 * u2 + u) * v + (3.0 * u2 - 2.0 * u3) * half + (u3 - u2) * v;
        (x, (0.13 + 0.27 * g.run) * (PI * u.powf(0.82)).sin().max(0.0))
    };
    let fwd = fwd * g.along;
    // Rigid ankles: the shoe rolls with the shin, so raise the sole until its lowest edge touches.
    let mut rise = 0.0;
    let mut out = (0.0, 0.0);
    for _ in 0..4 {
        out = solve_leg(fwd, pelvis - lift - rise);
        let s = (out.0 + out.1).to_radians().sin();
        rise = (shoe.0 * s).max(-shoe.1 * s);
    }
    out
}

/// Hip angle of a straight leg whose rigid sole, rolling over its toe or heel, is `fwd` ahead of the hip.
fn rolling_hip(fwd: f32, (toe, heel): (f32, f32)) -> f32 {
    let edge = if fwd > 0.0 { heel } else { toe };
    let mut a = 0.0_f32;
    for _ in 0..6 {
        a = ((fwd.abs() - edge * (1.0 - a.cos())) / HIP).clamp(-0.9, 0.9).asin();
    }
    -a.to_degrees() * fwd.signum()
}

/// Share of a walking cycle each foot spends on the ground.
const STANCE: f32 = 0.60;

/// One leg of a walk. The planted leg stays straight and rolls over the shoe; only the leg that
/// swings through bends. Keeping the sole flat instead would need a permanent crouch, because
/// the ankles are rigid. `ground` sets the height of the body.
fn walk_leg(phase: f32, along: f32, (stride, lift): (f32, f32), shoe: (f32, f32)) -> (f32, f32) {
    let stance = STANCE;
    let half = cycle_length(0.0, false) * stride * stance * 0.5;
    let p = phase.rem_euclid(1.0);
    if p < stance {
        return (rolling_hip(half * (1.0 - 2.0 * p / stance) * along, shoe), 0.0);
    }
    let u = (p - stance) / (1.0 - stance);
    let (back, front) = (rolling_hip(-half * along, shoe), rolling_hip(half * along, shoe));
    // Long shoes need more knee so the tip does not scrape.
    let most = 40.0 + ((shoe.0 - 0.152) * 120.0).clamp(0.0, 14.0) + lift;
    let bend = (PI * u.powf(0.70)).sin().max(0.0).powf(1.5);
    let knee = most * bend;
    let lead = 10.0 * (PI * u).sin().max(0.0).powf(1.2);
    (back + (front - back) * u * u * (3.0 - 2.0 * u) - lead - knee * 0.35, knee)
}

/// Share of a running cycle each foot of the square body spends on the ground.
const BLOCK_STANCE: f32 = 0.38;

/// One leg of the upright run of the square body: like a walk with a longer swing, so the hips never sink.
fn block_run_leg(phase: f32, along: f32, stride: f32, shoe: (f32, f32)) -> (f32, f32) {
    let half = cycle_length(1.0, true) * stride * BLOCK_STANCE * 0.5;
    let p = phase.rem_euclid(1.0);
    if p < BLOCK_STANCE {
        return (rolling_hip(half * (1.0 - 2.0 * p / BLOCK_STANCE) * along, shoe), 0.0);
    }
    let u = (p - BLOCK_STANCE) / (1.0 - BLOCK_STANCE);
    let (back, front) = (rolling_hip(-half * along, shoe), rolling_hip(half * along, shoe));
    let knee = 68.0 * (PI * u.powf(0.74)).sin().max(0.0).powf(1.3);
    let lead = 16.0 * (PI * u).sin().max(0.0).powf(1.2) * along.max(0.0);
    (back + (front - back) * u * u * (3.0 - 2.0 * u) - lead - knee * 0.30, knee)
}

/// Add the walk/run cycle, natural joint flexion and actions on top of the keyed pose.
pub fn animate(p: &mut EvalActorPose, spec: &ResolvedActor, frame: f32, shot_start: f32) {
    let leg = p.build.leg;
    let shoe = shoe(spec);
    let shoe = (shoe.0 / leg, shoe.1 / leg);
    // Elbows trail the shoulders, which already trail the torso.
    let lagged = (frame - 3.2).max(shot_start);
    let keyed_elbows = spec.poses.iter().any(|(_, k)| k.elbows.is_some());
    if spec.flow == 0.0 {
        p.elbows = eval_pose_vec2(&spec.poses, lagged, [9.0; 2], |k: &ActorPose| k.elbows).map(|v| v.clamp(0.0, 150.0));
        p.knees = eval_pose_vec2(&spec.poses, frame, [0.0; 2], |k: &ActorPose| k.knees).map(|v| v.clamp(0.0, 150.0));
    }

    let kneel = |side: Side| -> f32 { action_weight(spec, frame, ActionKind::Kneel, Some(side), 10.0) };
    let (kneel_l, kneel_r) = (kneel(Side::L), kneel(Side::R));
    let down = kneel_l.max(kneel_r);

    let upright = 1.0 - smootherstep((p.root_rot[0].abs().max(p.root_rot[1].abs()) - 12.0) / 25.0);
    let keyed = p.legs.iter().chain(&p.knees).fold(0.0_f32, |m, v| m.max(v.abs()));
    let free = upright * (1.0 - smootherstep((keyed - 3.0) / 12.0)) * (1.0 - smootherstep((p.loc.z.abs() - 0.03) / 0.2)) * (1.0 - down);

    let mood = (!spec.mood.is_empty()).then(|| style(&spec.mood, frame, spec.fps as f32 / 30.0));
    if let Some(g) = gait(spec, frame, shot_start, p.yaw, p.size * leg).filter(|g| g.weight * free > 1e-3) {
        let w = g.weight * free;
        // Running sinks into the standing leg and springs off it; walking height comes from `ground`.
        let bob = (2.0 * TAU * (g.phase - 0.30 + 0.12 * g.run)).cos();
        let pelvis = HIP - 0.060 - 0.035 * g.run - bob * (0.014 + 0.030 * g.run);
        for (i, off) in [0.0, 0.5].into_iter().enumerate() {
            let walk = walk_leg(g.phase + off, g.along, (g.stride, g.lift), shoe);
            let run = if g.block { block_run_leg(g.phase + off, g.along, g.stride, shoe) } else { gait_leg(g.phase + off, &g, pelvis, shoe) };
            let hip = walk.0 + (run.0 - walk.0) * g.run;
            let knee = walk.1 + (run.1 - walk.1) * g.run;
            p.legs[i] += (hip - p.legs[i]) * w;
            p.knees[i] += (knee - p.knees[i]) * w;
        }
        // The swinging foot is raised from the hip as well, so it clears the floor with little knee.
        let low = [0, 1].map(|i| leg_low_point(p.legs[i], p.knees[i], shoe, KNEE_RADIUS / leg));
        for (i, off) in [0.0, 0.5].into_iter().enumerate() {
            let p01 = (g.phase + off).rem_euclid(1.0);
            if p01 > STANCE {
                let u = (p01 - STANCE) / (1.0 - STANCE);
                let ramp = smootherstep(u / 0.12) * smootherstep((1.0 - u) / 0.12);
                p.foot_lift[i] += (low[1 - i] - low[i] + 0.012).clamp(0.0, 0.07) * ramp * leg * w * (1.0 - g.run);
            }
        }
        p.gait_drop = if g.block {
            // Both feet are in the air half way between supports.
            0.055 * (0.5 + 0.5 * (2.0 * TAU * (g.phase - (0.5 + BLOCK_STANCE) * 0.5)).cos()).powi(3)
        } else { pelvis - HIP } * g.run * w * p.size * leg;
        p.loc.z += p.gait_drop;
        p.gait = w;

        let swing = (TAU * (g.phase - 0.03)).cos() * g.along;
        let loose = mood.map_or(1.0, |m| m.swing);
        p.torso[0] += if g.block { 1.0 + 3.0 * g.run } else { 3.0 + 9.0 * g.run } * g.along.max(0.0) * w;
        p.torso[1] += (TAU * (g.phase - 0.3)).cos() * 1.8 * w;
        p.torso[2] -= (5.0 + 5.0 * g.run) * swing * w;
        p.head[0] -= if g.block { 3.0 } else { 5.0 } * g.run * g.along.max(0.0) * w;
        p.head[2] += (4.0 + 3.6 * g.run) * swing * w;
        for (i, sign) in [(0, 1.0), (1, -1.0)] {
            let arm = if i == 0 { &mut p.arm_l } else { &mut p.arm_r };
            let arm_free = smootherstep((58.0 - arm[0].abs()) / 30.0) * w;
            let forward = -sign * swing;
            arm[0] += arm_free * (sign * swing * (24.0 + 20.0 * g.run) * loose + 6.0 * g.run);
            if !keyed_elbows {
                p.elbows[i] += arm_free * (6.0 + 66.0 * g.run + forward * (7.0 + 12.0 * g.run));
            }
        }
        if let Some(m) = mood {
            let side = (TAU * (g.phase - 0.3)).cos();
            p.torso[1] += m.sway * side * w;
            p.head[1] -= m.sway * 0.7 * side * w;
            p.loc.z += m.bounce * (0.5 - 0.5 * (2.0 * TAU * (g.phase - 0.3)).cos()) * w * p.size;
            // The bad leg takes the weight for a moment only, and the body drops over it.
            let bad = smootherstep((TAU * (g.phase - 0.05)).sin() * 1.4) * m.limp * w;
            p.torso[1] -= 8.0 * bad;
            p.torso[0] += 5.0 * bad;
            p.legs[0] -= 13.0 * bad;
            p.knees[0] += 24.0 * bad;
        }
    }
    if let Some(m) = mood {
        for i in 0..2 {
            p.legs[i] -= m.sag * 1.02 * free;
            p.knees[i] += m.sag * 2.0 * free;
        }
    }

    if down > 0.0 {
        for (w, i) in [(kneel_l, 0), (kneel_r, 1)] {
            for (leg, hip, knee) in [(i, 2.0, 98.0), (1 - i, -61.6, 61.6)] {
                p.legs[leg] += (hip - p.legs[leg]) * w;
                p.knees[leg] += (knee - p.knees[leg]) * w;
            }
        }
        p.torso[0] += 6.0 * down;
    }
}

/// Rest the lowest point of the body on the floor. `loc.z` then means height above the ground.
pub fn ground(p: &mut EvalActorPose, spec: &ResolvedActor, stage: &[String]) {
    let w = 1.0 - smootherstep((p.root_rot[0].abs().max(p.root_rot[1].abs()) - 12.0) / 25.0);
    let before = p.loc.z;
    let rest = (p.settle > 0.0).then(|| before - lowest(p, spec) + stage_ground_height(stage, p.loc.x, p.loc.y));
    stand(p, spec, stage, w);
    if let Some(z) = rest {
        p.loc.z += (z - p.loc.z) * p.settle;
    }
    if let Some((z, k)) = p.seat {
        p.loc.z += (z + before - p.loc.z) * k;
    }
}

/// Lowest point of the whole body, measured from its root.
fn lowest(p: &EvalActorPose, spec: &ResolvedActor) -> f32 {
    let b = crate::cast::compute_bones(-p.loc, p, Default::default());
    let k = p.build;
    let (toe, heel) = shoe(spec);
    let mut low = f32::MAX;
    let mut touch = |m: &Mat4, v: Vec3| low = low.min(m.transform_point3(v).z);
    for x in [-1.0, 1.0] {
        for y in [-0.21, 0.21] {
            touch(&b.torso, Vec3::new(0.42 * x, y, 0.04));
            touch(&b.torso, Vec3::new(0.42 * x, y, 0.82 * k.torso));
            touch(&b.head, Vec3::new(0.24 * x, y * 1.25, 0.10));
            touch(&b.head, Vec3::new(0.24 * x, y * 1.25, 0.50));
        }
    }
    for (thigh, shin) in [(&b.leg_l, &b.shin_l), (&b.leg_r, &b.shin_r)] {
        for y in [-toe, heel] {
            touch(shin, Vec3::new(0.0, y, -SHIN * k.leg));
        }
        for y in [-0.20, 0.20] {
            touch(thigh, Vec3::new(0.0, y, -0.02));
            touch(shin, Vec3::new(0.0, y, 0.0));
        }
    }
    low
}

fn stand(p: &mut EvalActorPose, spec: &ResolvedActor, stage: &[String], w: f32) {
    if w <= 0.0 {
        return;
    }
    let leg = p.build.leg;
    let shoe = shoe(spec);
    let low = [0, 1]
        .map(|i| leg_low_point(p.legs[i], p.knees[i], (shoe.0 / leg, shoe.1 / leg), KNEE_RADIUS / leg) + p.gait * p.foot_lift[i] / leg)
        .into_iter()
        .fold(f32::MAX, f32::min);
    // The run cycle leaves the floor on purpose: its height is relative to the lowered pelvis.
    let designed = low * p.size * leg + p.gait_drop;
    let fix = if designed > 0.0 { -designed * (1.0 - p.gait) } else {
        // A few millimetres of give round off the step from heel to toe.
        let (d, give) = (-designed, 0.008 * p.gait);
        if give > 1e-6 { d - give * (1.0 - (-d / give).exp()) } else { d }
    };
    let mut floor = 0.0;
    for (dx, dy) in [(0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.12), (0.0, -0.12)] {
        floor += stage_ground_height(stage, p.loc.x + dx, p.loc.y + dy) / 5.0;
    }
    p.loc.z += (fix + floor) * w;
}

// ---------- Actions and hands ----------

fn action_weight(spec: &ResolvedActor, frame: f32, kind: ActionKind, side: Option<Side>, ramp: f32) -> f32 {
    spec.actions
        .iter()
        .filter(|a| a.kind == kind && side.is_none_or(|s| s == a.side))
        .map(|a| {
            let (t0, t1) = (a.at as f32, a.end() as f32);
            let r = ramp.min((t1 - t0) * 0.45);
            smootherstep((frame - t0) / r) * smootherstep((t1 - frame) / r)
        })
        .fold(0.0, f32::max)
}

/// Hand goal from the keyframes: eases in before the first key, moves between keys and lets go
/// when a later pose keys that arm again (or three seconds after the last one).
fn hand_goal(spec: &ResolvedActor, frame: f32, right: bool) -> Option<(Vec3, f32)> {
    let target = |p: &ActorPose| if right { p.hand_r_target } else { p.hand_l_target };
    let keys: Vec<(f32, Vec3)> = spec
        .poses
        .iter()
        .filter_map(|(k, p)| target(p).map(|v| (*k as f32, Vec3::from(v.map(|x| x as f32)))))
        .collect();
    let i = keys.iter().rposition(|(k, _)| *k <= frame);
    let next = keys.get(i.map_or(0, |i| i + 1));
    let approach = next.map_or(0.0, |(k, _)| smootherstep(1.0 - (k - frame) / 8.0));
    let Some(i) = i else {
        return next.filter(|_| approach > 0.0).map(|(_, v)| (*v, approach));
    };
    let (f0, v0) = keys[i];
    let release = spec
        .poses
        .iter()
        .find(|(k, p)| *k as f32 > f0 && target(p).is_none() && (if right { p.arm_r } else { p.arm_l }).is_some())
        .map(|(k, _)| *k as f32);
    if let Some((f1, v1)) = next {
        if release.is_none_or(|r| r > *f1) && f1 - f0 <= 120.0 {
            if spec.flow > 0.0 {
                let path = keys.iter().map(|(k, v)| (*k, v.to_array())).collect();
                return Some((crate::flow::curve(&path, frame, v0.to_array(), (f32::MIN, f32::MAX)).into(), 1.0));
            }
            return Some((v0.lerp(*v1, smootherstep((frame - f0) / (f1 - f0))), 1.0));
        }
    }
    let end = release.unwrap_or(f0 + 100.0);
    let hold = smootherstep((end - frame) / 10.0_f32.min(end - f0));
    if approach > hold {
        return next.map(|(_, v)| (*v, approach));
    }
    (hold > 0.0).then_some((v0, hold))
}

/// Subtle clavicle lift when a joined (`bloque` / `ball`) arm reaches above horizontal.
fn clavicle_lift(arm: [f32; 3], right: bool) -> Vec3 {
    let side = if right { 1.0 } else { -1.0 };
    let dir = euler_xyz_deg(arm).transform_vector3(Vec3::NEG_Z);
    let up = smootherstep((dir.z - 0.05) / 0.85);
    if up <= 0.0 {
        return Vec3::ZERO;
    }
    Vec3::new(-0.022 * side, 0.0, 0.048) * up
}

/// The arm hinges on the middle of its flat top, so opening or raising it would leave a gap beside
/// the torso. Slide that end into the torso the way a real shoulder turns inside the sleeve.
fn shoulder_slide(arm: [f32; 3], right: bool) -> Vec3 {
    let side = if right { 1.0 } else { -1.0 };
    let dir = euler_xyz_deg(arm).transform_vector3(Vec3::NEG_Z);
    let out = (dir.x * side).max(0.0);
    let w = smootherstep((out + dir.z.max(0.0)) / 0.75);
    Vec3::new(-0.21 * out * side, 0.0, -0.19) * w
}

/// Torso space to stage space.
fn torso_matrix(p: &EvalActorPose) -> Mat4 {
    Mat4::from_translation(p.loc)
        * Mat4::from_rotation_z(p.yaw.to_radians())
        * Mat4::from_rotation_x(p.root_rot[0].to_radians())
        * Mat4::from_rotation_y(p.root_rot[1].to_radians())
        * Mat4::from_scale(Vec3::new(1.0 - p.squash * 0.5, 1.0 - p.squash * 0.5, 1.0 + p.squash) * p.size)
        * Mat4::from_translation(Vec3::new(0.0, 0.0, p.build.hip()))
        * euler_xyz_deg(p.torso)
}

fn reach(p: &mut EvalActorPose, right: bool, goal: Vec3, weight: f32, lower: f32) {
    let p_joined = p.build.joined();
    let arm_len = p.build.arm;
    let slide = |arm| if p_joined { Vec3::ZERO } else { shoulder_slide(arm, right) };
    let shoulder = p.build.shoulder(right) + p.shoulders[right as usize];
    let local = |p: &EvalActorPose| torso_matrix(p).inverse().transform_point3(goal) - shoulder;
    // Lean and turn into targets just beyond the arm.
    let v = local(p);
    let missing = (v.length() - (UPPER_ARM + lower) * arm_len * 0.97).clamp(0.0, 0.45);
    let dir = v.normalize_or_zero();
    p.torso[0] += (-dir.y).max(0.0) * missing * 38.0 * weight;
    p.torso[2] += (if right { -1.0 } else { 1.0 }) * (-dir.y).max(0.0) * missing * 45.0 * weight;
    let goal = local(p);
    let (mut arm, mut elbow) = solve_arm(goal / arm_len, right, lower);
    for _ in 0..6 {
        (arm, elbow) = solve_arm((goal - slide(arm)) / arm_len, right, lower);
    }
    let (a, e) = if right { (&mut p.arm_r, &mut p.elbows[1]) } else { (&mut p.arm_l, &mut p.elbows[0]) };
    *a = blend_euler(*a, arm, weight);
    *e += (elbow - *e) * weight;
}

/// Hand targets first, then knocks, which win over anything the arm was doing.
pub fn hands(p: &mut EvalActorPose, spec: &ResolvedActor, frame: f32) {
    for right in [false, true] {
        if let Some((goal, w)) = hand_goal(spec, frame, right) {
            reach(p, right, goal, w, FOREARM);
        }
    }
    // A named contact target is in stage coordinates. A carried object uses the
    // actor's torso space so the grip survives turns and adjoining actions.
    use ActionKind as K;
    let holds=|kind|matches!(kind,K::Carry|K::Lift|K::PickUp|K::Push|K::Pull);
    let half=spec.opts.get("grip_width").and_then(|v|v.as_f64()).map(|x|(x*0.5).clamp(0.06,0.65) as f32);
    for a in &spec.actions {
        let start=a.at as f32;
        let end=a.end() as f32;
        if frame<start || frame>=end {continue}
        let ease=((end-start)*0.27).min(9.0*spec.fps as f32/30.0);
        let mut enter=smootherstep((frame-start)/ease);
        let mut leave=smootherstep((end-frame)/ease);
        if let Some(target)=a.target.filter(|_|holds(a.kind)||matches!(a.kind,K::Hug|K::Climb)){
            let center=Vec3::from(target.map(|v|v as f32));
            let across=torso_matrix(p).transform_vector3(Vec3::X).normalize_or_zero();
            for right in [false,true] {
                let sign=if right{1.0}else{-1.0};
                let offset=if a.kind==K::Climb{Vec3::Z*sign*0.22*((frame-start)*TAU/(end-start)*a.reps as f32).sin()}else{Vec3::ZERO};
                reach(p,right,center+across*sign*half.unwrap_or(0.3)*p.size+offset,enter*leave,FOREARM);
            }
        } else if let Some(span)=half.filter(|_|holds(a.kind)){
            if spec.actions.iter().any(|b|holds(b.kind)&&b.end()==a.at){enter=1.0;}
            if spec.actions.iter().any(|b|holds(b.kind)&&b.at==a.end()){leave=1.0;}
            let t=(frame-start)/(end-start);
            let lift=if a.kind==K::Lift {smootherstep(t/0.32)*smootherstep((1.0-t)/0.28)}else{0.0};
            let low=if a.kind==K::PickUp {smootherstep(t/0.36)*smootherstep((1.0-t)/0.5)}else{0.0};
            let height=if matches!(a.kind,K::Push|K::Pull){0.62}else{0.30+lift*1.08-low*0.19};
            let front=0.6+low*0.06-lift*0.34;
            let torso=torso_matrix(p);
            for right in [false,true] {
                let goal=torso.transform_point3(Vec3::new(if right{span}else{-span},-front,height*p.build.torso));
                reach(p,right,goal,enter*leave,FOREARM);
            }
        }
    }
    for a in spec.actions.iter().filter(|a| a.kind == ActionKind::Point) {
        let (Some(target), right) = (a.target, a.side == Side::R) else { continue };
        let w = action_weight(spec, frame, ActionKind::Point, Some(a.side), 7.0);
        if w > 0.0 {
            // Stretch towards it without trying to touch it.
            let shoulder = torso_matrix(p).transform_point3(p.build.shoulder(right) + p.shoulders[right as usize]);
            let dir = (Vec3::from(target.map(|v| v as f32)) - shoulder).normalize_or_zero();
            reach(p, right, shoulder + dir * (UPPER_ARM + FOREARM) * p.build.arm * p.size * 0.97, w, FOREARM);
        }
    }
    for a in spec.actions.iter().filter(|a| a.kind == ActionKind::Knock) {
        let (t0, t1) = (a.at as f32, a.end() as f32);
        let Some(target) = a.target.filter(|_| frame > t0 && frame < t1) else { continue };
        let ramp = 8.0_f32.min((t1 - t0) * 0.3);
        let w = smootherstep((frame - t0) / ramp) * smootherstep((t1 - frame) / ramp);
        let target = Vec3::from(target.map(|v| v as f32));
        let chest = torso_matrix(p).transform_point3(Vec3::new(0.0, 0.0, 0.7 * p.build.torso));
        let away = (chest - target).with_z(0.0).normalize_or_zero();
        // Sharp contact, slower recoil.
        let beat = ((frame - t0 - ramp) / (t1 - t0 - 2.0 * ramp)).clamp(0.0, 1.0) * a.reps as f32;
        let hit = (0.5 - 0.5 * (beat * TAU).cos()).powf(1.7);
        let goal = target + away * (1.0 - hit) * 0.17 * p.size + Vec3::Z * (1.0 - hit) * 0.03 * p.size;
        reach(p, a.side == Side::R, goal, w, KNUCKLES);
        p.head[0] += 2.0 * hit * w;
    }
    if !p.build.joined() {
        p.shoulders[0] += shoulder_slide(p.arm_l, false);
        p.shoulders[1] += shoulder_slide(p.arm_r, true);
    } else {
        p.shoulders[0] += clavicle_lift(p.arm_l, false);
        p.shoulders[1] += clavicle_lift(p.arm_r, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{eval_actor_pose_ik, test_actor};
    use crate::cast::compute_bones;
    use crate::mesh::r6_uv_box;
    use crate::physics::SecondaryPose;
    use xrust3d_core::motion::Action;
    use xrust3d_core::plan::Rig;

    fn bones_at(a: &ResolvedActor, f: f32) -> crate::cast::BoneTransforms {
        compute_bones(Vec3::ZERO, &eval_actor_pose_ik(a, &[], f, 0.0, true), SecondaryPose::default())
    }

    fn sole_corners(m: Mat4, a: &ResolvedActor) -> [Vec3; 2] {
        let (toe, heel) = shoe(a);
        [-toe, heel].map(|y| m.transform_point3(Vec3::new(0.0, y, -SHIN * Build::of_actor(a).leg)))
    }

    fn runner(speed: f64) -> ResolvedActor {
        let mut a = test_actor();
        a.rig = Rig::Articulated;
        a.poses = vec![
            (0, ActorPose { loc: Some([0.0; 3]), ..Default::default() }),
            (60, ActorPose { loc: Some([0.0, -speed * 2.0, 0.0]), ..Default::default() }),
        ];
        a
    }

    #[test]
    fn arm_reaches_every_reachable_target() {
        for right in [false, true] {
            for i in 0..200 {
                let f = i as f32;
                let dir = Vec3::new((f * 1.7).sin(), (f * 2.3).cos(), (f * 0.9).sin()).normalize();
                let goal = dir * (0.16 + 0.58 * ((f * 0.37).sin() * 0.5 + 0.5));
                let (arm, elbow) = solve_arm(goal, right, FOREARM);
                let m = euler_xyz_deg(arm)
                    * Mat4::from_translation(Vec3::new(0.0, 0.0, -UPPER_ARM))
                    * Mat4::from_rotation_x(-elbow.to_radians());
                let hand = m.transform_point3(Vec3::new(0.0, 0.0, -FOREARM));
                assert!((hand - goal).length() < 1e-3, "{goal:?} -> {hand:?}");
                assert!((0.0..=165.0).contains(&elbow));
            }
        }
    }

    #[test]
    fn raised_hands_still_reach_and_stay_attached() {
        let mut a = test_actor();
        a.rig = Rig::Articulated;
        for goal in [[0.75, -0.1, 2.0], [1.05, -0.2, 1.75], [0.5, -0.5, 1.5], [0.95, -0.35, 1.45]] {
            a.poses = vec![(0, ActorPose { hand_r_target: Some(goal), ..Default::default() })];
            let b = bones_at(&a, 30.0);
            let hand = b.palm_r.w_axis.truncate();
            assert!((hand - Vec3::from(goal.map(|v| v as f32))).length() < 0.02, "{goal:?} -> {hand:?}");
        }
        for arm in [[-150.0, 38.0, 0.0], [0.0, -88.0, 0.0], [-179.0, 0.0, 0.0]] {
            let s = Vec3::new(0.635, 0.0, 0.82) + shoulder_slide(arm, true);
            let top = euler_xyz_deg(arm);
            // Some corner of the sleeve's top must be inside the torso's side.
            let inner = [-0.2, 0.2].map(|x| (s + top.transform_vector3(Vec3::new(x, 0.0, 0.0))).x);
            assert!(inner[0].min(inner[1]) < 0.44, "{arm:?}: {inner:?}");
        }
    }

    #[test]
    fn feet_never_sink_and_planted_feet_do_not_slide() {
        for (speed, kind, body) in [1.0, 2.0, 4.5].into_iter().flat_map(|v| [(v, "", ""), (v, crate::isco::KIND, ""), (v, crate::isco::KIND, "bloque")]) {
            let mut a = runner(speed);
            if !kind.is_empty() {
                a.kind = kind.into();
                a.opts.insert("body".into(), body.into());
            }
            let (mut slide, mut contact) = (0.0_f32, 0.0_f32);
            for step in 0..120 {
                let f = 10.0 + step as f32 * 0.33;
                let (b0, b1) = (bones_at(&a, f), bones_at(&a, f + 0.33));
                for (m0, m1) in [(b0.shin_l, b1.shin_l), (b0.shin_r, b1.shin_r)] {
                    let (c0, c1) = (sole_corners(m0, &a), sole_corners(m1, &a));
                    for k in 0..2 {
                        assert!(c0[k].z > -0.012, "speed {speed}: foot at {} in f{f}", c0[k].z);
                        if c0[k].z < 0.004 && c1[k].z < 0.004 {
                            slide += (c1[k] - c0[k]).truncate().length();
                            contact += speed as f32 * 0.33 / 30.0;
                        }
                    }
                }
            }
            assert!(contact > 0.3, "speed {speed}: the feet must touch the ground");
            assert!(slide < contact * 0.35, "speed {speed}: slides {slide} over {contact}");
        }
    }

    #[test]
    fn walking_keeps_the_legs_almost_straight() {
        for kind in ["", crate::isco::KIND] {
            for (speed, most, middle) in [(1.0, 50.0, 4.0), (1.4, 50.0, 4.0), (2.0, 54.0, 10.0)] {
                let mut a = runner(speed);
                if !kind.is_empty() {
                    a.kind = kind.into();
                }
                let mut knees: Vec<f32> = (40..240).map(|i| eval_actor_pose_ik(&a, &[], 10.0 + i as f32 * 0.2, 0.0, true).knees[0]).collect();
                knees.sort_by(f32::total_cmp);
                let (top, mid) = (knees[knees.len() - 1], knees[knees.len() / 2]);
                assert!(top < most && mid < middle, "{kind} speed {speed}: knee up to {top}, usually {mid}");
            }
        }
    }

    #[test]
    fn running_bends_knees_and_elbows_and_standing_does_not_float() {
        let a = runner(4.5);
        let max = |g: fn(&EvalActorPose) -> f32| {
            (20..50).map(|f| g(&eval_actor_pose_ik(&a, &[], f as f32, 0.0, true))).fold(0.0, f32::max)
        };
        assert!(max(|p| p.knees[0]) > 60.0);
        assert!(max(|p| p.elbows[0]) > 60.0);
        let mut still = test_actor();
        still.rig = Rig::Articulated;
        still.poses = vec![(0, ActorPose { legs: Some([-50.0, -50.0]), knees: Some([100.0, 100.0]), ..Default::default() })];
        let b = bones_at(&still, 5.0);
        let low = sole_corners(b.shin_l, &still).iter().fold(f32::MAX, |m, c| m.min(c.z));
        assert!(low.abs() < 0.01, "a squat must rest on the floor, got {low}");
    }

    #[test]
    fn knock_touches_the_door_and_kneel_rests_the_knee() {
        let mut a = test_actor();
        a.rig = Rig::Articulated;
        a.size = 0.8;
        let door = Vec3::new(0.35, -0.62, 1.35);
        a.actions = vec![Action { kind: ActionKind::Knock, at: 0, frames: 60, side: Side::R, target: Some([0.35, -0.62, 1.35]), reps: 3, until: None }];
        let closest = (0..240)
            .map(|i| bones_at(&a, i as f32 * 0.25).forearm_r.transform_point3(Vec3::new(0.0, 0.0, -KNUCKLES)).distance(door))
            .fold(f32::MAX, f32::min);
        assert!(closest < 0.02, "knuckles stay {closest} m away");

        a.actions = vec![Action { kind: ActionKind::Kneel, at: 0, frames: 60, side: Side::L, target: None, reps: 1, until: None }];
        let b = bones_at(&a, 30.0);
        let knee = b.shin_l.transform_point3(Vec3::ZERO).z / 0.8 - KNEE_RADIUS;
        let foot = sole_corners(b.shin_r, &a)[0].z;
        assert!(knee.abs() < 0.03 && foot.abs() < 0.03, "knee {knee}, front foot {foot}");
    }

    #[test]
    fn splitting_a_limb_keeps_its_surface() {
        let piece = MeshPiece {
            mesh: r6_uv_box([0.43, 0.45, 0.86], 0.009),
            mat: crate::materials::MaterialSpec::ropa2d("x"),
            local_mat: Mat4::from_translation(Vec3::new(0.0, 0.0, -0.39)),
        };
        let area = |m: &CpuMesh| -> f32 {
            m.indices
                .chunks_exact(3)
                .map(|t| {
                    let p: [Vec3; 3] = std::array::from_fn(|i| Vec3::from(m.vertices[t[i] as usize].pos));
                    (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5
                })
                .sum()
        };
        let (parts, joint) = split_piece(BoneId::ArmL, &piece, Build::of(""));
        assert_eq!(parts.len(), 2);
        assert!(joint.is_some());
        let total: f32 = parts.iter().map(|(_, p)| area(&p.mesh)).sum();
        assert!((total - area(&piece.mesh)).abs() < 1e-3);
    }
}
