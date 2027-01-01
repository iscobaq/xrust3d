use crate::rig;
use crate::ik::{solve_foot_grounding, solve_hand_aim_ik, solve_head_look_at};
use glam::{Mat4, Vec3, Vec4};
use xrust3d_core::plan::{ActorPose, EaseKind, ResolvedActor, ResolvedShot, ResolvedStageProp, Rig, StagePropPose};
use std::f32::consts::PI;

/// Quintic S-curve `t³(t(6t - 15) + 10)` — silky zero-jerk acceleration & settle.
#[inline]
pub(crate) fn smootherstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Moon-Animator / Custerk-Blox snappy elastic settle (`OutBack`, ~4.6% overshoot).
#[inline]
fn ease_out_back(t: f32, overshoot: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    let x = u - 1.0;
    let c3 = overshoot + 1.0;
    1.0 + c3 * x * x * x + overshoot * x * x
}

/// Adaptive pose easing: snappy Moon-Animator `OutBack` on fast acting beats (`<= 14f`),
/// smooth quintic `EaseInOut` on longer emotional holds/transitions.
#[inline]
fn pose_ease(u: f32, dt: f32) -> f32 {
    if dt <= 2.1 {
        // Hard cut teleport — snap cleanly
        if u >= 0.5 { 1.0 } else { 0.0 }
    } else if dt <= 14.5 {
        // Snappy Moon-Animator elastic settle (like Custerk Blox)
        ease_out_back(u, 0.82)
    } else {
        smootherstep(u)
    }
}

/// Apply an explicit easing profile (`None` preserves the adaptive default `pose_ease`).
#[inline]
pub fn apply_ease(u: f32, dt: f32, ease: Option<EaseKind>) -> f32 {
    if dt <= 2.1 {
        return if u >= 0.5 { 1.0 } else { 0.0 };
    }
    let u = u.clamp(0.0, 1.0);
    match ease {
        None => pose_ease(u, dt),
        Some(EaseKind::Linear) => u,
        Some(EaseKind::Smooth) => smootherstep(u),
        Some(EaseKind::Snap) => {
            // Fast explosive launch + crisp Moon-Animator hit settle
            let fast = 1.0 - (1.0 - u).powi(4);
            let back = ease_out_back(u.powf(0.58), 0.52);
            fast * 0.45 + back * 0.55
        }
        Some(EaseKind::Bounce) => ease_out_back(u, 1.45),
        Some(EaseKind::Heavy) => u.powf(2.6),
    }
}

pub(crate) trait HasEase {
    fn ease_kind(&self) -> Option<EaseKind>;
}
impl HasEase for ActorPose {
    fn ease_kind(&self) -> Option<EaseKind> { self.ease }
}
impl HasEase for StagePropPose {
    fn ease_kind(&self) -> Option<EaseKind> { self.ease }
}

/// Deterministic actor phase offset in `[0, 2π)` from actor name.
pub(crate) fn name_phase(name: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    ((h % 1024) as f32 / 1024.0) * std::f32::consts::TAU
}

/// Shortest angular delta in degrees within `[-180, 180]`.
#[inline]
fn shortest_deg_delta(from: f32, to: f32) -> f32 {
    let d = (to - from + 180.0).rem_euclid(360.0) - 180.0;
    if d < -180.0 { d + 360.0 } else { d }
}

/// Monotone-clamped cubic Hermite spline for continuous 3D paths (`loc`, camera `eye`/`target`).
/// Maintains continuous velocity across middle keyframes (no robotic stop-and-go!) while
/// guaranteeing zero rubber-banding overshoot at holds, reversals, or cut teleports (`dt <= 2`).
pub(crate) fn eval_spline_vec3(pts: &[(f32, [f32; 3])], frame_f: f32, default: [f32; 3]) -> [f32; 3] {
    let n = pts.len();
    if n == 0 {
        return default;
    }
    if frame_f <= pts[0].0 {
        return pts[0].1;
    }
    if frame_f >= pts[n - 1].0 {
        return pts[n - 1].1;
    }

    // Locate segment [i, i+1]
    let mut i = 0usize;
    while i + 1 < n && frame_f > pts[i + 1].0 {
        i += 1;
    }
    let (f0, p0) = pts[i];
    let (f1, p1) = pts[i + 1];
    let dt = f1 - f0;
    if dt <= 1e-4 {
        return p1;
    }
    if dt <= 2.05 {
        // Cut teleport inside actor pose track — never interpolate across a cut
        return if frame_f - f0 >= dt * 0.5 { p1 } else { p0 };
    }

    let u = ((frame_f - f0) / dt).clamp(0.0, 1.0);

    // Monotone Hermite tangents (per-axis) so paths flow smoothly without overshooting walls
    let tangent_at = |idx: usize| -> [f32; 3] {
        if idx == 0 || idx + 1 >= n {
            // Enter and exit on movement. A held key still has a zero tangent.
            let i0 = idx.saturating_sub(1);
            let (a, v0) = pts[i0];
            let (b, v1) = pts[i0 + 1];
            return std::array::from_fn(|axis| (v1[axis] - v0[axis]) / (b - a).max(1.0));
        }
        let (fp, pp) = pts[idx - 1];
        let (fc, pc) = pts[idx];
        let (fn_, pn) = pts[idx + 1];
        let dt_prev = fc - fp;
        let dt_next = fn_ - fc;
        if dt_prev <= 2.05 || dt_next <= 2.05 {
            return [0.0; 3];
        }
        let mut m = [0.0; 3];
        for a in 0..3 {
            let s0 = (pc[a] - pp[a]) / dt_prev;
            let s1 = (pn[a] - pc[a]) / dt_next;
            if s0 * s1 <= 0.0 {
                m[a] = 0.0; // Reversal or hold -> crisp settle, zero bounce
            } else {
                // Harmonic-like monotone tangent (Fritsch-Carlson)
                let avg = 2.0 * s0 * s1 / (s0 + s1);
                m[a] = avg;
            }
        }
        m
    };

    let m0 = tangent_at(i);
    let m1 = tangent_at(i + 1);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    let mut out = [0.0; 3];
    for a in 0..3 {
        out[a] = h00 * p0[a] + h10 * (m0[a] * dt) + h01 * p1[a] + h11 * (m1[a] * dt);
    }
    out
}

fn eval_pose_vec3<T: HasEase, F>(keys: &[(u32, T)], frame_f: f32, default: [f32; 3], extract: F) -> [f32; 3]
where
    F: Fn(&T) -> Option<[f64; 3]>,
{
    let mut prev: Option<(f32, [f32; 3], Option<EaseKind>)> = None;
    let mut next: Option<(f32, [f32; 3], Option<EaseKind>)> = None;
    for (kf, val) in keys {
        if let Some(v) = extract(val) {
            let kff = *kf as f32;
            let vf = [v[0] as f32, v[1] as f32, v[2] as f32];
            if kff <= frame_f {
                prev = Some((kff, vf, val.ease_kind()));
            } else {
                next = Some((kff, vf, val.ease_kind()));
                break;
            }
        }
    }
    match (prev, next) {
        (Some((f0, v0, e0)), Some((f1, v1, e1))) if f1 > f0 => {
            let dt = f1 - f0;
            let u = apply_ease((frame_f - f0) / dt, dt, e1.or(e0));
            [
                v0[0] + (v1[0] - v0[0]) * u,
                v0[1] + (v1[1] - v0[1]) * u,
                v0[2] + (v1[2] - v0[2]) * u,
            ]
        }
        (Some((_, v0, _)), _) => v0,
        (None, Some((_, v1, _))) => v1,
        (None, None) => default,
    }
}

pub(crate) fn eval_pose_vec2<T: HasEase, F>(keys: &[(u32, T)], frame_f: f32, default: [f32; 2], extract: F) -> [f32; 2]
where
    F: Fn(&T) -> Option<[f64; 2]>,
{
    let mut prev: Option<(f32, [f32; 2], Option<EaseKind>)> = None;
    let mut next: Option<(f32, [f32; 2], Option<EaseKind>)> = None;
    for (kf, val) in keys {
        if let Some(v) = extract(val) {
            let kff = *kf as f32;
            let vf = [v[0] as f32, v[1] as f32];
            if kff <= frame_f {
                prev = Some((kff, vf, val.ease_kind()));
            } else {
                next = Some((kff, vf, val.ease_kind()));
                break;
            }
        }
    }
    match (prev, next) {
        (Some((f0, v0, e0)), Some((f1, v1, e1))) if f1 > f0 => {
            let dt = f1 - f0;
            let u = apply_ease((frame_f - f0) / dt, dt, e1.or(e0));
            [v0[0] + (v1[0] - v0[0]) * u, v0[1] + (v1[1] - v0[1]) * u]
        }
        (Some((_, v0, _)), _) => v0,
        (None, Some((_, v1, _))) => v1,
        (None, None) => default,
    }
}

fn eval_track_yaw<T: HasEase, F>(keys: &[(u32, T)], frame_f: f32, default: f32, extract: F) -> f32
where
    F: Fn(&T) -> Option<f64>,
{
    let mut prev: Option<(f32, f32, Option<EaseKind>)> = None;
    let mut next: Option<(f32, f32, Option<EaseKind>)> = None;
    for (kf, val) in keys {
        if let Some(v) = extract(val) {
            let kff = *kf as f32;
            let vf = v as f32;
            if kff <= frame_f {
                prev = Some((kff, vf, val.ease_kind()));
            } else {
                next = Some((kff, vf, val.ease_kind()));
                break;
            }
        }
    }
    match (prev, next) {
        (Some((f0, v0, e0)), Some((f1, v1, e1))) if f1 > f0 => {
            let dt = f1 - f0;
            let u = apply_ease((frame_f - f0) / dt, dt, e1.or(e0));
            v0 + shortest_deg_delta(v0, v1) * u
        }
        (Some((_, v0, _)), _) => v0,
        (None, Some((_, v1, _))) => v1,
        (None, None) => default,
    }
}

fn eval_track_f32<T: HasEase, F>(keys: &[(u32, T)], frame_f: f32, default: f32, extract: F) -> f32
where
    F: Fn(&T) -> Option<f64>,
{
    let mut prev: Option<(f32, f32, Option<EaseKind>)> = None;
    let mut next: Option<(f32, f32, Option<EaseKind>)> = None;
    for (kf, val) in keys {
        if let Some(v) = extract(val) {
            let kff = *kf as f32;
            let vf = v as f32;
            if kff <= frame_f {
                prev = Some((kff, vf, val.ease_kind()));
            } else {
                next = Some((kff, vf, val.ease_kind()));
                break;
            }
        }
    }
    match (prev, next) {
        (Some((f0, v0, e0)), Some((f1, v1, e1))) if f1 > f0 => {
            let dt = f1 - f0;
            let u = match e1.or(e0) {
                Some(k) => apply_ease((frame_f - f0) / dt, dt, Some(k)),
                None => smootherstep((frame_f - f0) / dt),
            };
            v0 + (v1 - v0) * u
        }
        (Some((_, v0, _)), _) => v0,
        (None, Some((_, v1, _))) => v1,
        (None, None) => default,
    }
}

/// Evaluate a 3D position track: uses the monotone Hermite spline by default, or explicit `ease`
/// when either endpoint of the active segment requests a specific curve (`snap`, `heavy`, `bounce`, etc.).
fn eval_loc_vec3<T: HasEase, F>(keys: &[(u32, T)], pts: &[(f32, [f32; 3])], frame_f: f32, default: [f32; 3], extract: F) -> [f32; 3]
where
    F: Fn(&T) -> Option<[f64; 3]>,
{
    let mut prev: Option<(f32, [f32; 3], Option<EaseKind>)> = None;
    let mut next: Option<(f32, [f32; 3], Option<EaseKind>)> = None;
    for (kf, val) in keys {
        if let Some(v) = extract(val) {
            let kff = *kf as f32;
            let vf = [v[0] as f32, v[1] as f32, v[2] as f32];
            if kff <= frame_f {
                prev = Some((kff, vf, val.ease_kind()));
            } else {
                next = Some((kff, vf, val.ease_kind()));
                break;
            }
        }
    }
    if let (Some((f0, v0, e0)), Some((f1, v1, e1))) = (prev, next) {
        if f1 > f0 {
            if let Some(kind) = e1.or(e0) {
                let dt = f1 - f0;
                let u = apply_ease((frame_f - f0) / dt, dt, Some(kind));
                return [
                    v0[0] + (v1[0] - v0[0]) * u,
                    v0[1] + (v1[1] - v0[1]) * u,
                    v0[2] + (v1[2] - v0[2]) * u,
                ];
            }
        }
    }
    eval_spline_vec3(pts, frame_f, default)
}

pub struct EvalActorPose {
    pub loc: Vec3,
    pub yaw: f32,
    pub root_rot: [f32; 2],
    pub torso: [f32; 3],
    pub head: [f32; 3],
    pub head_scale: [f32; 3],
    pub arm_l: [f32; 3],
    pub arm_r: [f32; 3],
    pub wrist_l: [f32; 3],
    pub wrist_r: [f32; 3],
    pub legs: [f32; 2],
    pub foot_lift: [f32; 2],
    /// `size` of the actor times its animated `scale`.
    pub size: f32,
    /// Flexion in degrees `[L, R]`; always zero on the one-piece rig.
    pub elbows: [f32; 2],
    pub knees: [f32; 2],
    /// How much of the pose is the articulated walk/run cycle, and how far it lowers the hips (m).
    pub gait: f32,
    pub gait_drop: f32,
    /// Offset of each shoulder `[L, R]`: slim torsos bring it in and raised articulated arms slide it.
    pub shoulders: [Vec3; 2],
    pub build: rig::Build,
    /// Taller and thinner above zero, flattened below. Zero without `flow`.
    pub squash: f32,
    /// How much the thighs tuck in under a bent or twisted waist, 0..0.15.
    pub tuck: f32,
    /// Lying, crawling, falling: rest on whatever touches the floor first, 0..1.
    pub settle: f32,
    /// Height of the root on a seat, and how much it counts.
    pub seat: Option<(f32, f32)>,
    /// Where the eyes look inside the face: right and up, -1..1.
    pub gaze: [f32; 2],
}

/// Actor size at `frame_f`, including the animated `scale` track.
pub fn eval_actor_size(spec: &ResolvedActor, frame_f: f32) -> f32 {
    let base = spec.size as f32;
    if spec.poses.iter().all(|(_, p)| p.scale.is_none()) {
        return base;
    }
    let k = eval_pose_vec3(&spec.poses, frame_f, [1.0; 3], |p: &ActorPose| p.scale.map(|s| [s; 3]));
    base * k[0].max(1e-3)
}

/// Evaluate base kinematic actor pose without terrain IK (used internally by secondary physics).
pub fn eval_actor_pose_raw(spec: &ResolvedActor, frame_f: f32, shot_start_f: f32) -> EvalActorPose {
    eval_actor_pose(spec, frame_f, shot_start_f)
}

/// Evaluate V38 actor pose with full Analytic Inverse Kinematics:
/// - Grounded foot-planting over doorsteps, rugs, bridge camber & plazas
/// - Explicit Hand-Reach Aim IK (`hand_l_target`, `hand_r_target`)
/// - Explicit Head Look-At IK (`look_at`)
pub fn eval_actor_pose_ik(
    spec: &ResolvedActor,
    stage_components: &[String],
    frame_f: f32,
    shot_start_f: f32,
    ik_enabled: bool,
) -> EvalActorPose {
    let mut p = eval_actor_pose(spec, frame_f, shot_start_f);
    if spec.rig == Rig::Articulated {
        // Floor contact is part of this rig, not an optional extra.
        rig::ground(&mut p, spec, stage_components);
    }
    if !ik_enabled {
        return p;
    }

    // 1) Terrain-aware Grounded Foot IK (locks shoes cleanly onto thresholds, rugs, bridge camber!)
    // Skipped automatically while actor is tumbling or lying flat on the floor (`root_rot > 25 deg`).
    let size = p.size;
    if spec.rig == Rig::R6 && p.root_rot[0].abs() < 25.0 && p.root_rot[1].abs() < 25.0 {
        let foot = solve_foot_grounding(
            stage_components,
            p.loc,
            p.yaw,
            p.legs,
            p.foot_lift,
            size * p.build.leg,
        );
        p.loc.z += foot.pelvis_z_delta;
        p.torso[1] += foot.hip_roll_deg * 0.55;
        p.foot_lift[0] += foot.foot_clearance[0];
        p.foot_lift[1] += foot.foot_clearance[1];
    }

    // Helper to interpolate optional IK target track
    let eval_opt_target = |extract: fn(&ActorPose) -> Option<[f64; 3]>| -> Option<Vec3> {
        let mut prev: Option<(f32, Vec3)> = None;
        let mut next: Option<(f32, Vec3)> = None;
        for (kf, pose) in &spec.poses {
            if let Some(v) = extract(pose) {
                let kff = *kf as f32;
                let vf = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
                if kff <= frame_f {
                    prev = Some((kff, vf));
                } else {
                    next = Some((kff, vf));
                    break;
                }
            }
        }
        match (prev, next) {
            (Some((f0, v0)), Some((f1, v1))) if f1 > f0 && (f1 - f0) <= 120.0 => {
                let u = smootherstep((frame_f - f0) / (f1 - f0));
                Some(v0.lerp(v1, u))
            }
            (Some((f0, v0)), _) if (frame_f - f0) <= 90.0 => Some(v0),
            _ => None,
        }
    };

    // 2) Hand-Reach Aim IK (left & right)
    if spec.rig == Rig::Articulated {
        rig::hands(&mut p, spec, frame_f);
    } else {
        if let Some(tgt_r) = eval_opt_target(|ap| ap.hand_r_target) {
            let ik_r = solve_hand_aim_ik(p.loc, p.yaw, p.torso, size, p.build, true, tgt_r, 0.92);
            p.arm_r = ik_r.arm_rot;
            p.torso[0] += ik_r.torso_assist[0];
            p.torso[2] += ik_r.torso_assist[2];
        }
        if let Some(tgt_l) = eval_opt_target(|ap| ap.hand_l_target) {
            let ik_l = solve_hand_aim_ik(p.loc, p.yaw, p.torso, size, p.build, false, tgt_l, 0.92);
            p.arm_l = ik_l.arm_rot;
            p.torso[0] += ik_l.torso_assist[0] * 0.5;
            p.torso[2] += ik_l.torso_assist[2] * 0.5;
        }
    }

    // 3) Head Look-At IK
    if let Some(look_tgt) = eval_opt_target(|ap| ap.look_at) {
        let look_rot = solve_head_look_at(p.loc, p.yaw, p.torso, size, p.build, look_tgt);
        p.head[0] = p.head[0] * 0.25 + look_rot[0] * 0.75;
        p.head[2] = p.head[2] * 0.25 + look_rot[2] * 0.75;
    }

    p
}

/// Evaluate actor pose at exact continuous sub-frame `frame_f` inside a shot starting at `shot_start_f`.
/// Includes monotone Catmull-Rom locomotion, Moon-Animator elastic acting, Disney kinematic follow-through,
/// grounded living presence, automatic distance-locked stride when translating, and face-swap head pop!
pub fn eval_actor_pose(spec: &ResolvedActor, frame_f: f32, shot_start_f: f32) -> EvalActorPose {
    let base_loc = [spec.loc[0] as f32, spec.loc[1] as f32, spec.loc[2] as f32];
    let loc_pts: Vec<(f32, [f32; 3])> = spec
        .poses
        .iter()
        .filter_map(|(kf, p)| p.loc.map(|l| (*kf as f32, [l[0] as f32, l[1] as f32, l[2] as f32])))
        .collect();
    let fluid = (spec.flow > 0.0).then(|| crate::flow::body(spec, frame_f));
    // Fluid bodies do not start over at a cut.
    let shot_start_f = fluid.as_ref().map_or(shot_start_f, |b| b.since);

    let mut loc = Vec3::from(eval_loc_vec3(&spec.poses, &loc_pts, frame_f, base_loc, |p: &ActorPose| p.loc));
    let mut yaw = eval_track_yaw(&spec.poses, frame_f, spec.yaw as f32, |p: &ActorPose| p.yaw);
    let mut root_rot = eval_pose_vec2(&spec.poses, frame_f, [0.0; 2], |p: &ActorPose| p.root_rot);

    // Disney kinematic overlap (follow-through): head lags 1.4f and arms lag 2.1f behind torso,
    // strictly clamped at `shot_start_f` so cut-ins never inherit stale poses from the previous shot!
    let head_f = (frame_f - 1.4).max(shot_start_f);
    let arm_f = (frame_f - 2.1).max(shot_start_f);

    let mut torso = eval_pose_vec3(&spec.poses, frame_f, [0.0; 3], |p: &ActorPose| p.torso);
    let mut head = eval_pose_vec3(&spec.poses, head_f, [0.0; 3], |p: &ActorPose| p.head);
    let mut arm_l = eval_pose_vec3(&spec.poses, arm_f, [0.0; 3], |p: &ActorPose| p.arm_l);
    let mut arm_r = eval_pose_vec3(&spec.poses, arm_f, [0.0; 3], |p: &ActorPose| p.arm_r);
    let wrist_l = eval_pose_vec3(&spec.poses, arm_f, [0.0; 3], |p: &ActorPose| p.wrist_l);
    let wrist_r = eval_pose_vec3(&spec.poses, arm_f, [0.0; 3], |p: &ActorPose| p.wrist_r);
    let mut legs = eval_pose_vec2(&spec.poses, frame_f, [0.0; 2], |p: &ActorPose| p.legs);

    if let Some(b) = &fluid {
        (loc, yaw, root_rot) = (b.loc, b.yaw, b.root_rot);
        (torso, head, arm_l, arm_r, legs) = (b.torso, b.head, b.arm_l, b.arm_r, b.legs);
    }

    // 1) Grounded Living Presence (subtle breathing + natural micro-awareness, ZERO pogo/floating)
    let phi = name_phase(&spec.name);
    let t = frame_f / spec.fps as f32;
    let breath = (t * 2.35 + phi).sin();
    let shift = (t * 1.18 + phi * 1.73).sin();
    let look_micro = (t * 1.55 + phi * 2.11).sin();

    // Damp living micro-motion during extreme knockback/airborne/lying-down poses
    let upright_w = 1.0 - (root_rot[0].abs().max(root_rot[1].abs()) / 35.0).clamp(0.0, 1.0);
    let grounded_w = if fluid.is_some() { 0.0 } else { 1.0 } * upright_w * (1.0 - (loc.z.abs() / 0.35).clamp(0.0, 1.0)) * (1.0 - (torso[0].abs() / 55.0).clamp(0.0, 0.85));
    torso[0] += breath * 1.05 * grounded_w;
    torso[1] += shift * 0.55 * grounded_w;
    arm_l[0] -= (t * 2.35 + phi - 0.35).sin() * 1.15 * grounded_w;
    arm_r[0] -= (t * 2.35 + phi - 0.35).sin() * 1.15 * grounded_w;
    head[2] += look_micro * 1.35 * grounded_w;
    head[0] += (t * 2.35 + phi - 0.50).sin() * 0.70 * grounded_w;

    let mut foot_lift = fluid.as_ref().map_or([0.0; 2], |b| b.foot_lift);
    // Keep an explicit kick, crouch, or knockdown tumble intact without triggering walk cycle.
    let size = eval_actor_size(spec, frame_f);
    if spec.rig == Rig::R6 && upright_w > 0.5 && loc_pts.len() >= 2 && loc.z.abs() < 0.08 && legs[0].abs() < 8.0 && legs[1].abs() < 8.0 {
        let fa = (frame_f - 0.5).max(shot_start_f);
        let fb = frame_f + 0.5;
        let dtf = (fb - fa).max(0.25);
        let pa = Vec3::from(eval_spline_vec3(&loc_pts, fa, base_loc));
        let pb = Vec3::from(eval_spline_vec3(&loc_pts, fb, base_loc));
        let horiz_speed = ((pb.x - pa.x).powi(2) + (pb.y - pa.y).powi(2)).sqrt() * (spec.fps as f32 / dtf);

        if horiz_speed > 0.38 && horiz_speed < 14.0 {
            // Distance-locked stride phase so feet NEVER ice-skate or vibrate
            let mut dist = 0.0_f32;
            for w in loc_pts.windows(2) {
                let (f0, p0) = w[0];
                let (f1, p1) = w[1];
                if f1 <= f0 || f1 - f0 <= 2.05 || frame_f <= f0 {
                    continue;
                }
                let seg_len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
                if frame_f >= f1 {
                    dist += seg_len;
                } else {
                    let cur = eval_spline_vec3(&loc_pts, frame_f, base_loc);
                    dist += ((cur[0] - p0[0]).powi(2) + (cur[1] - p0[1]).powi(2)).sqrt();
                    break;
                }
            }
            let blend = smootherstep((horiz_speed - 0.38) / 0.72)
                * smootherstep(1.0 - legs[0].abs().max(legs[1].abs()) / 8.0)
                * smootherstep(1.0 - loc.z.abs() / 0.08);
            let run = smootherstep((horiz_speed - 1.8) / 2.0);
            let size = size.max(0.1);
            let phase = dist * (2.0 * PI / (2.02 * size)) + phi;
            let facing = Vec3::new(yaw.to_radians().sin(), -yaw.to_radians().cos(), 0.0);
            let along = (pb - pa).normalize_or_zero().dot(facing);
            // Stance travels linearly backwards over the sole. Round off the direction
            // change at toe-off, with a shorter swing leg on the recovery half-cycle.
            let stride = ((phase.sin() * 0.97).asin() / 1.325) * along * blend;
            let swing = (stride * (0.57 + 0.13 * run)).asin().to_degrees();
            legs[0] += swing;
            legs[1] -= swing;
            let lift = (0.075 + 0.108 * run) * blend;
            foot_lift = [(-phase.cos()).max(0.0) * lift, phase.cos().max(0.0) * lift];
            // Match the supporting corner of the rigid, chamfered R6 shoe to the ground.
            let support = if phase.cos() >= 0.0 { legs[0] } else { legs[1] };
            let a = support.to_radians();
            let corner = if a > 0.0 { 0.258 } else { 0.178 };
            let drop = 0.803 * (a.cos() - 1.0) + corner * a.sin().abs();
            loc.z += (drop + 0.035 * run * phase.cos().powi(2)) * blend * size;
            torso[0] += (2.0 + 4.0 * run) * blend;
            torso[2] += 5.2 * stride;
            torso[1] += 2.2 * phase.cos() * blend;
            head[2] -= 3.9 * stride;
            for (arm, sign) in [(&mut arm_l, -1.0), (&mut arm_r, 1.0)] {
                let free = smootherstep((58.0 - arm[0].abs()) / 30.0);
                arm[0] += sign * free * (phase - 0.23).sin() * along * blend * (24.0 + run * 19.0);
            }
        }
    }

    // 3) Expression Squash-Pop (Disney 5-frame head pop on motivated mid-shot face swaps!)
    let mut head_scale = [1.0_f32; 3];
    if let Some(&(kf, _)) = spec.faces.iter().rev().find(|(kf, _)| (*kf as f32) <= frame_f) {
        let kff = kf as f32;
        let age = frame_f - kff;
        if kf > 0 && (kff - shot_start_f).abs() > 1.0 && age >= 0.0 && age < 5.5 {
            let pop = (age * PI / 2.8).sin() * (-age * 0.58).exp();
            head[0] += pop * 3.8;
            head_scale = [1.0 + pop * 0.042, 1.0 + pop * 0.042, 1.0 - pop * 0.036];
        }
    }

    let mut pose = EvalActorPose {
        loc,
        yaw,
        root_rot,
        torso,
        head,
        head_scale,
        arm_l,
        arm_r,
        wrist_l,
        wrist_r,
        legs,
        foot_lift,
        size,
        elbows: fluid.as_ref().map_or([0.0; 2], |b| b.elbows),
        knees: fluid.as_ref().map_or([0.0; 2], |b| b.knees),
        gait: 0.0,
        gait_drop: 0.0,
        shoulders: [1.0, -1.0].map(|s| if crate::unido::wants(spec) != rig::Joints::Loose { Vec3::ZERO } else { Vec3::X * s * crate::isco::shoulder_inset(&spec.kind) }),
        build: rig::Build::of_actor(spec),
        squash: fluid.as_ref().map_or(0.0, |b| b.squash),
        tuck: fluid.as_ref().map_or(0.0, |b| b.tuck),
        settle: fluid.as_ref().map_or(0.0, |b| b.settle),
        seat: fluid.as_ref().and_then(|b| b.seat),
        gaze: fluid.as_ref().map_or([0.0; 2], |b| b.gaze),
    };
    if spec.rig == Rig::Articulated {
        rig::animate(&mut pose, spec, frame_f, shot_start_f);
    }
    pose
}

pub fn eval_stage_prop_pose(spec: &ResolvedStageProp, frame_f: f32) -> (Vec3, [f32; 3], f32) {
    let base_loc = [spec.loc[0] as f32, spec.loc[1] as f32, spec.loc[2] as f32];
    let base_rot = [spec.rot[0] as f32, spec.rot[1] as f32, spec.rot[2] as f32];
    let loc_pts: Vec<(f32, [f32; 3])> = spec
        .poses
        .iter()
        .filter_map(|(kf, p)| p.loc.map(|l| (*kf as f32, [l[0] as f32, l[1] as f32, l[2] as f32])))
        .collect();
    let loc = eval_loc_vec3(&spec.poses, &loc_pts, frame_f, base_loc, |p: &StagePropPose| p.loc);
    // `"opts": {"smooth": true}`: turns flow through their keys like positions do, for things that fly.
    if spec.flow {
        let span = spec.window.map_or((0.0, f32::MAX), |[a, b]| (a as f32, b as f32));
        let f3 = |get: fn(&StagePropPose) -> Option<[f64; 3]>| spec.poses.iter().filter_map(|(k, p)| get(p).map(|v| (*k as f32, v.map(|x| x as f32)))).collect();
        let sizes = spec.poses.iter().filter_map(|(k, p)| p.scale.map(|s| (*k as f32, [s as f32]))).collect();
        return (
            crate::flow::curve(&f3(|p| p.loc), frame_f, base_loc, span).into(),
            crate::flow::curve(&f3(|p| p.rot), frame_f, base_rot, span),
            crate::flow::curve(&sizes, frame_f, [spec.scale as f32], span)[0],
        );
    }
    let rot = if spec.opts.get("smooth").is_some_and(|v| v == true) {
        let keys: Vec<(f32, [f32; 3])> =
            spec.poses.iter().filter_map(|(kf, p)| p.rot.map(|r| (*kf as f32, r.map(|v| v as f32)))).collect();
        eval_spline_vec3(&keys, frame_f, base_rot)
    } else {
        eval_pose_vec3(&spec.poses, frame_f, base_rot, |p: &StagePropPose| p.rot)
    };
    let sc = eval_track_f32(&spec.poses, frame_f, spec.scale as f32, |p: &StagePropPose| p.scale);
    (Vec3::from(loc), rot, sc)
}

pub struct EvalCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub lens_mm: f32,
    pub roll_deg: f32,
    pub view: Mat4,
    pub proj: Mat4,
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
}

/// Low-discrepancy Halton(2, 3) sub-pixel jitter in `[-0.5, +0.5]` pixels for Temporal Anti-Aliasing (TAA).
pub fn halton_jitter(frame_idx: u32) -> (f32, f32) {
    let halton = |mut idx: u32, base: u32| -> f32 {
        let mut f = 1.0_f32;
        let mut r = 0.0_f32;
        let b = base as f32;
        while idx > 0 {
            f /= b;
            r += f * (idx % base) as f32;
            idx /= base;
        }
        r
    };
    let i = (frame_idx % 16) + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// Evaluate shot camera with optional sub-pixel TAA projection jitter (`jitter_px = (jx, jy)`).
pub fn eval_camera_jittered(
    shot: &ResolvedShot,
    stage_origin: Vec3,
    frame_f: f32,
    width: u32,
    height: u32,
    jitter_px: (f32, f32),
) -> EvalCamera {
    let mut cam = eval_camera(shot, stage_origin, frame_f, width, height);
    if jitter_px.0.abs() > 1e-6 || jitter_px.1.abs() > 1e-6 {
        let mut p = cam.proj;
        p.z_axis.x += jitter_px.0 * 2.0 / width.max(1) as f32;
        p.z_axis.y += jitter_px.1 * 2.0 / height.max(1) as f32;
        cam.proj = p;
        cam.view_proj = p * cam.view;
        cam.inv_view_proj = cam.view_proj.inverse();
    }
    cam
}

/// Evaluate shot camera at exact continuous sub-frame `frame_f` (36mm sensor, monotone smooth splines,
/// and subtle organic handheld micro-drift so shots breathe like real cinema!).
pub fn eval_camera(
    shot: &ResolvedShot,
    stage_origin: Vec3,
    frame_f: f32,
    width: u32,
    height: u32,
) -> EvalCamera {
    let ks = &shot.camera;
    let eye_pts: Vec<(f32, [f32; 3])> = ks
        .iter()
        .map(|k| (k.frame as f32, [k.eye[0] as f32, k.eye[1] as f32, k.eye[2] as f32]))
        .collect();
    let tgt_pts: Vec<(f32, [f32; 3])> = ks
        .iter()
        .map(|k| (k.frame as f32, [k.target[0] as f32, k.target[1] as f32, k.target[2] as f32]))
        .collect();

    let eye_l = Vec3::from(eval_spline_vec3(&eye_pts, frame_f, eye_pts[0].1));
    let tgt_l = Vec3::from(eval_spline_vec3(&tgt_pts, frame_f, tgt_pts[0].1));

    let (lens, roll) = if shot.flow {
        let ends = (shot.start as f32, shot.end as f32);
        let [l, r] = crate::flow::curve(&ks.iter().map(|k| (k.frame as f32, [k.lens_mm as f32, k.roll_deg as f32])).collect(), frame_f, [35.0, 0.0], ends);
        (l, r)
    } else if frame_f <= ks[0].frame as f32 {
        (ks[0].lens_mm as f32, ks[0].roll_deg as f32)
    } else if let Some(last) = ks.last().filter(|k| frame_f >= k.frame as f32) {
        (last.lens_mm as f32, last.roll_deg as f32)
    } else {
        let mut res = (35.0_f32, 0.0_f32);
        for w in ks.windows(2) {
            let f0 = w[0].frame as f32;
            let f1 = w[1].frame as f32;
            if frame_f >= f0 && frame_f <= f1 {
                let t = if f1 > f0 { smootherstep((frame_f - f0) / (f1 - f0)) } else { 0.0 };
                res = (
                    w[0].lens_mm as f32 + (w[1].lens_mm - w[0].lens_mm) as f32 * t,
                    w[0].roll_deg as f32 + (w[1].roll_deg - w[0].roll_deg) as f32 * t,
                );
                break;
            }
        }
        res
    };

    // Subtle organic cinema handheld breath (damped on tight macro close-ups!)
    let dist = (tgt_l - eye_l).length();
    let drift_amp = if shot.camera_drift {
        0.0085 * ((dist - 1.4) / 3.0).clamp(0.15, 1.0)
    } else {
        0.0
    };
    let t = frame_f / shot.fps as f32;
    let drift = Vec3::new(
        (t * 1.12 + 0.4).sin() * drift_amp,
        0.0,
        (t * 1.68 + 1.9).cos() * drift_amp * 0.72,
    );

    let mut eye = stage_origin + eye_l + drift;
    let mut target = stage_origin + tgt_l;
    let mut roll = roll;
    if !shot.shake.is_empty() {
        // Several unrelated swings read as a hand, not as a vibration.
        let amp = crate::weather::number(&shot.shake, frame_f, 0.0);
        let wave = |k: f32| (t * 11.3 + k * 2.1).sin() * 0.45 + (t * 19.7 + k * 4.7).sin() * 0.33 + (t * 31.1 + k * 7.9).sin() * 0.22;
        let push = Vec3::new(wave(1.0), wave(2.0) * 0.4, wave(3.0)) * amp;
        eye += push * 0.012 * dist.min(8.0);
        target -= push * 0.007 * dist.min(8.0);
        roll += wave(5.0) * amp * 0.7;
    }
    let fwd = (target - eye).normalize_or_zero();
    let right0 = fwd.cross(Vec3::Z).normalize_or_zero();
    let up0 = right0.cross(fwd).normalize_or_zero();
    let rr = roll.to_radians();
    let up = up0 * rr.cos() - right0 * rr.sin();

    let view = Mat4::look_at_rh(eye, target, up);
    let aspect = width as f32 / height.max(1) as f32;
    let tan_half_sensor = 18.0_f32 / lens.max(8.0); // 36mm sensor
    let fov_y = if height > width {
        2.0 * tan_half_sensor.atan()
    } else {
        2.0 * (tan_half_sensor / aspect).atan()
    };
    let proj = Mat4::perspective_rh(fov_y, aspect, 0.05, 180.0);
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();

    EvalCamera {
        eye,
        target,
        lens_mm: lens,
        roll_deg: roll,
        view,
        proj,
        view_proj,
        inv_view_proj,
    }
}

/// Estimate shutter samples from the displacement over one delivery exposure.
/// Strictly clamped inside `[shot.start, shot.end - 1]` so blur NEVER bleeds across hard cuts!
pub fn estimate_shutter_samples(
    shot: &ResolvedShot,
    stage_origin: Vec3,
    actors: &[ResolvedActor],
    f: f32,
    span: f32,
    width: u32,
    height: u32,
    enabled: bool,
) -> usize {
    if !enabled || shot.end <= shot.start + 1 {
        return 1;
    }
    let frame = f.round().max(0.0) as u32;
    let f_min = shot.start as f32;
    let f_max = (shot.end - 1) as f32;
    let fa = (f - 0.24 * span).max(f_min);
    let fb = (f + 0.24 * span).min(f_max);
    if fb - fa < 0.05 {
        return 1;
    }

    let c0 = eval_camera(shot, stage_origin, fa, width, height);
    let c1 = eval_camera(shot, stage_origin, fb, width, height);
    let cam_move = (c1.eye - c0.eye).length()
        + (c1.target - c0.target).length() * 1.15
        + (c1.lens_mm - c0.lens_mm).abs() * 0.04;

    let mut actor_move = 0.0_f32;
    for a in actors {
        if a.set != shot.set {
            continue;
        }
        if let Some([ws, we]) = a.window {
            if frame < ws || frame >= we {
                continue;
            }
        }
        let p0 = eval_actor_pose(a, fa, f_min);
        let p1 = eval_actor_pose(a, fb, f_min);
        let loc_d = (p1.loc - p0.loc).length() * 2.2;
        let yaw_d = shortest_deg_delta(p0.yaw, p1.yaw).abs() * 0.022;
        let limb_d = ((p1.arm_l[0] - p0.arm_l[0]).abs()
            + (p1.arm_r[0] - p0.arm_r[0]).abs()
            + (p1.torso[0] - p0.torso[0]).abs()
            + (p1.legs[0] - p0.legs[0]).abs())
            * 0.012;
        let joint_d = (0..2)
            .map(|i| (p1.elbows[i] - p0.elbows[i]).abs() + (p1.knees[i] - p0.knees[i]).abs())
            .sum::<f32>()
            * 0.008
            + (p1.size - p0.size).abs() * 3.0;
        actor_move = actor_move.max(loc_d + yaw_d + limb_d + joint_d);
    }

    shutter_samples_for(cam_move.max(actor_move))
}

/// Shutter samples for a displacement (metres) during one exposure.
pub fn shutter_samples_for(activity: f32) -> usize {
    if activity > 0.28 {
        9
    } else if activity > 0.12 {
        5
    } else if activity > 0.042 {
        3
    } else {
        1
    }
}

/// Project a 3D world point to 2D overlay canvas coordinates `[u_px, v_px]`.
pub fn project_world_to_canvas(
    view_proj: Mat4,
    world_pt: Vec3,
    canvas_w: f32,
    canvas_h: f32,
) -> Option<[f64; 2]> {
    let clip: Vec4 = view_proj * world_pt.extend(1.0);
    if clip.w <= 0.035 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    let u = ((ndc.x * 0.5 + 0.5) * canvas_w) as f64;
    let v = ((0.5 - ndc.y * 0.5) * canvas_h) as f64;
    Some([(u * 100.0).round() / 100.0, (v * 100.0).round() / 100.0])
}

#[cfg(test)]
pub(crate) fn test_actor() -> ResolvedActor {
    ResolvedActor {
        fps: 30,
        name: "Isco".into(),
        kind: "isco_2d".into(),
        set: "Arena".into(),
        loc: [0.0; 3],
        yaw: 0.0,
        size: 1.0,
        window: None,
        opts: Default::default(),
        anchors: Default::default(),
        speech: None,
        faces: vec![(0, "isco_v2_smile".into())],
        poses: vec![],
        props: vec![],
        rig: Rig::R6,
        actions: vec![],
        solid: false,
        auras: Vec::new(),
        flow: 0.0,
        who: String::new(),
        carry: None,
        sketch: Vec::new(),
        flat: Vec::new(),
        hat: Vec::new(),
        erase: Vec::new(),
        mood: Vec::new(),
        alive: 0.0,
        energy: 1.0,
        gaze: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xrust3d_core::plan::ResolvedCameraKey;

    #[test]
    fn spline_is_continuous_and_monotone_through_middle_waypoints() {
        let pts = vec![
            (0.0, [0.0, 0.0, 0.0]),
            (15.0, [3.0, 0.0, 0.0]),
            (30.0, [6.0, 0.0, 0.0]),
        ];
        // Velocity at middle waypoint should remain positive & smooth (no stop-and-go!)
        let v_before = eval_spline_vec3(&pts, 14.5, [0.0; 3])[0] - eval_spline_vec3(&pts, 13.5, [0.0; 3])[0];
        let v_mid = eval_spline_vec3(&pts, 15.5, [0.0; 3])[0] - eval_spline_vec3(&pts, 14.5, [0.0; 3])[0];
        assert!(v_before > 0.15 && v_mid > 0.15, "v_before={v_before}, v_mid={v_mid}");
        assert!((eval_spline_vec3(&pts, 15.0, [0.0; 3])[0] - 3.0).abs() < 1e-4);
    }

    #[test]
    fn auto_locomotion_drives_legs_and_shutter_blur_when_running() {
        let mut actor = test_actor();
        actor.yaw = 90.0;
        actor.poses = vec![
            (0, ActorPose { loc: Some([0.0, 0.0, 0.0]), ..Default::default() }),
            (30, ActorPose { loc: Some([4.5, 0.0, 0.0]), ..Default::default() }),
        ];
        let shot = ResolvedShot {
            camera_drift: false,
            fps: 30,
            style: None,
            name: "Run".into(),
            set: "Arena".into(),
            start: 0,
            end: 31,
            transition: None,
            camera: vec![
                ResolvedCameraKey { frame: 0, eye: [0.0, -5.0, 1.7], target: [0.0, 0.0, 1.4], lens_mm: 35.0, roll_deg: 0.0 },
                ResolvedCameraKey { frame: 30, eye: [4.5, -5.0, 1.7], target: [4.5, 0.0, 1.4], lens_mm: 35.0, roll_deg: 0.0 },
            ],
            shake: vec![],
            flow: false,
            cutaway: None,
            bg_blur: None,
        };
        let p = eval_actor_pose(&actor, 15.0, 0.0);
        assert!(p.legs[0].abs() > 5.0 || p.legs[1].abs() > 5.0, "auto stride should animate legs: {:?}", p.legs);
        let samples = estimate_shutter_samples(&shot, Vec3::ZERO, &[actor], 15.0, 1.0, 1920, 1080, true);
        assert!(samples >= 3, "fast running shot must trigger multi-sample shutter motion blur: {samples}");
    }

    #[test]
    fn shortest_yaw_wraps_cleanly() {
        let d = shortest_deg_delta(170.0, -170.0);
        assert!((d - 20.0).abs() < 1e-4, "expected +20 deg, got {d}");
    }

    #[test]
    fn explicit_ease_profiles_and_wrists_work() {
        assert!((apply_ease(0.5, 20.0, Some(EaseKind::Linear)) - 0.5).abs() < 1e-4);
        assert!(apply_ease(0.25, 20.0, Some(EaseKind::Snap)) > 0.55, "snap must burst early");
        assert!(apply_ease(0.5, 20.0, Some(EaseKind::Heavy)) < 0.25, "heavy must accelerate late");
        assert!(apply_ease(0.75, 20.0, Some(EaseKind::Bounce)) > 1.0, "bounce must overshoot");
        let mut a = test_actor();
        a.poses = vec![
            (0, ActorPose { wrist_r: Some([0.0, 0.0, 0.0]), ..Default::default() }),
            (20, ActorPose { wrist_r: Some([0.0, 45.0, -30.0]), ease: Some(EaseKind::Linear), ..Default::default() }),
        ];
        // Note arms lag by 2.1f (`arm_f = 10.0` at `frame_f = 12.1`)
        let p = eval_actor_pose(&a, 12.1, 0.0);
        assert!((p.wrist_r[1] - 22.5).abs() < 0.5 && (p.wrist_r[2] + 15.0).abs() < 0.5, "wrist_r={:?}", p.wrist_r);
    }
}
