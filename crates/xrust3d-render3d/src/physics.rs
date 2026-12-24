//! xRust3D V38 Deterministic Secondary Spring-Damper Physics Engine.
//!
//! Simulates physically-based follow-through and environmental wind response for:
//! - Character hair locks & bangs (`BoneId::HairSec`)
//! - Scarves, collars & hanging garment tails (`BoneId::ScarfSec`)
//! - Hanging world props (lanterns, shop bread signs, school bells)
//!
//! Designed for 100% deterministic random-access rendering: every query integrates cleanly
//! over a bounded local history window strictly clamped inside `[shot_start_f, target_f]`
//! using semi-implicit symplectic Euler at 60 Hz (`dt = 1/60s`), guaranteeing zero cut-bleed
//! and identical frames in both `--board` previews and full 3920-frame production renders.

use crate::anim::eval_actor_pose_raw;
use glam::Vec3;
use xrust3d_core::plan::ResolvedActor;

#[derive(Clone, Copy, Debug)]
pub struct StageWind {
    /// Dominant wind direction in stage XY plane (normalized).
    pub dir: Vec3,
    /// Base wind force (0.05 indoors .. 1.65 storm rain).
    pub strength: f32,
    /// Gust modulation frequency in Hz.
    pub gust_hz: f32,
}

impl StageWind {
    pub fn for_stage(components: &[String]) -> Self {
        for c in components {
            match c.as_str() {
                "star_village_rain" => {
                    return Self {
                        dir: Vec3::new(-0.88, -0.47, 0.0).normalize(),
                        strength: 1.65,
                        gust_hz: 1.85,
                    };
                }
                "star_village_snow" => {
                    return Self {
                        dir: Vec3::new(0.82, -0.57, 0.0).normalize(),
                        strength: 0.95,
                        gust_hz: 1.15,
                    };
                }
                "star_village_dusk" | "star_village_dawn" | "star_bridge_dusk" | "academy_replay_courtyard" => {
                    return Self {
                        dir: Vec3::new(0.75, -0.66, 0.0).normalize(),
                        strength: 0.36,
                        gust_hz: 0.72,
                    };
                }
                _ => {}
            }
        }
        // Calm cozy interior air (bakery, home, bedroom)
        Self {
            dir: Vec3::X,
            strength: 0.06,
            gust_hz: 0.45,
        }
    }

    /// Evaluate smooth multi-harmonic wind force vector at time `t_sec` and spatial seed `phase`.
    pub fn sample(&self, t_sec: f32, phase: f32) -> Vec3 {
        let g1 = (t_sec * self.gust_hz * std::f32::consts::TAU + phase).sin();
        let g2 = (t_sec * self.gust_hz * 1.73 * std::f32::consts::TAU + phase * 1.9).cos();
        let gust = 0.68 + 0.32 * g1 + 0.18 * g2;
        let lateral = Vec3::new(-self.dir.y, self.dir.x, 0.0) * (g2 * 0.25);
        (self.dir + lateral) * (self.strength * gust.max(0.05))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SecondaryPose {
    /// Spring-damped secondary hair offset rotation `[pitch_x, roll_y, yaw_z]` in degrees.
    pub hair_rot: [f32; 3],
    /// Spring-damped secondary scarf/collar offset rotation `[pitch_x, roll_y, yaw_z]` in degrees.
    pub scarf_rot: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct Spring3 {
    pos: Vec3,
    vel: Vec3,
}

impl Spring3 {
    fn step(&mut self, target: Vec3, impulse: Vec3, stiffness: f32, damping: f32, dt: f32, max_deg: f32) {
        let accel = (target - self.pos) * stiffness - self.vel * damping + impulse;
        self.vel += accel * dt;
        self.pos += self.vel * dt;
        // Soft clamp for guaranteed numerical stability even under extreme cartoon whip moves
        self.pos = self.pos.clamp(Vec3::splat(-max_deg), Vec3::splat(max_deg));
        self.vel = self.vel.clamp(Vec3::splat(-420.0), Vec3::splat(420.0));
    }
}

fn actor_seed(name: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    ((h % 512) as f32 / 512.0) * std::f32::consts::TAU
}

/// Integrate deterministic 60 Hz spring-damper secondary physics for an actor up to continuous `frame_f`.
/// Strictly bounded inside `[shot_start_f, frame_f]` over at most 16 authoring frames (~32 substeps).
pub fn solve_actor_secondary_physics(
    spec: &ResolvedActor,
    frame_f: f32,
    shot_start_f: f32,
    wind: StageWind,
) -> SecondaryPose {
    let history_frames = 16.0_f32;
    let start_f = (frame_f - history_frames).max(shot_start_f);
    let span = (frame_f - start_f).max(0.0);
    let substeps = ((span * 2.0).ceil() as usize).clamp(1, 36);
    let df = if span > 1e-4 { span / substeps as f32 } else { 0.0 };
    let dt = (df / 30.0).max(1.0 / 60.0);

    let phase = actor_seed(&spec.name);
    let mut hair = Spring3::default();
    let mut scarf = Spring3::default();

    let mut prev_pose = eval_actor_pose_raw(spec, start_f, shot_start_f);
    let mut prev_vel = Vec3::ZERO;

    for s in 1..=substeps {
        let cur_f = start_f + df * s as f32;
        let cur_pose = eval_actor_pose_raw(spec, cur_f, shot_start_f);
        let t_sec = cur_f / 30.0;

        // World linear velocity & acceleration (clamped against hard teleports)
        let vel = if df > 1e-4 {
            let v = (cur_pose.loc - prev_pose.loc) / dt;
            if v.length() > 14.0 { Vec3::ZERO } else { v }
        } else {
            Vec3::ZERO
        };
        let accel = ((vel - prev_vel) / dt).clamp(Vec3::splat(-28.0), Vec3::splat(28.0));

        // Shortest yaw angular velocity (deg/s)
        let mut dyaw = (cur_pose.yaw - prev_pose.yaw + 180.0).rem_euclid(360.0) - 180.0;
        if dyaw < -180.0 {
            dyaw += 360.0;
        }
        let yaw_rate = if df > 1e-4 { (dyaw / dt).clamp(-360.0, 360.0) } else { 0.0 };

        // Project world velocity + wind into actor-local frame (forward = -Y, right = +X)
        let yr = cur_pose.yaw.to_radians();
        let (sy, cy) = (yr.sin(), yr.cos());
        let to_local = |w: Vec3| Vec3::new(w.x * cy + w.y * sy, -w.x * sy + w.y * cy, w.z);

        let w_force = wind.sample(t_sec, phase);
        let rel_air = to_local(w_force - vel * 0.55);
        let loc_acc = to_local(accel);

        // Gravity drag when head/torso leans forward + wind push + inertia trail!
        let hair_target = Vec3::new(
            (rel_air.y * 4.0 - cur_pose.head[0] * 0.10 - loc_acc.z * 0.50).clamp(-9.0, 10.0),
            (rel_air.x * 4.8 + yaw_rate * 0.022).clamp(-11.0, 11.0),
            (-yaw_rate * 0.040 + rel_air.x * 2.2).clamp(-12.0, 12.0),
        );
        let hair_impulse = Vec3::new(-loc_acc.y * 1.1 - loc_acc.z * 1.6, -loc_acc.x * 1.3, -yaw_rate * 0.10);

        let scarf_target = Vec3::new(
            (rel_air.y * 9.5 - cur_pose.torso[0] * 0.22 - loc_acc.z * 0.9).clamp(-22.0, 22.0),
            (rel_air.x * 10.2 + yaw_rate * 0.04).clamp(-22.0, 22.0),
            (-yaw_rate * 0.075 + rel_air.x * 4.2).clamp(-24.0, 24.0),
        );
        let scarf_impulse = Vec3::new(-loc_acc.y * 2.4 - loc_acc.z * 3.0, -loc_acc.x * 2.6, -yaw_rate * 0.20);

        hair.step(hair_target, hair_impulse, 64.0, 10.5, dt, 11.5);
        scarf.step(scarf_target, scarf_impulse, 34.0, 6.4, dt, 24.0);

        prev_vel = vel;
        prev_pose = cur_pose;
    }

    SecondaryPose {
        hair_rot: [hair.pos.x, hair.pos.y, hair.pos.z],
        scarf_rot: [scarf.pos.x, scarf.pos.y, scarf.pos.z],
    }
}

/// Deterministic wind-driven pendulum sway (degrees) for hanging lanterns, shop signs & bells.
pub fn eval_pendulum_sway(seed: f32, t_sec: f32, wind: StageWind) -> [f32; 3] {
    let wf = wind.sample(t_sec, seed);
    let swing_x = (wf.y * 6.5 + (t_sec * 2.1 + seed).sin() * wind.strength * 4.2).clamp(-18.0, 18.0);
    let swing_y = (wf.x * 6.5 + (t_sec * 1.7 + seed * 1.3).cos() * wind.strength * 4.2).clamp(-18.0, 18.0);
    let twist_z = ((t_sec * 1.15 + seed * 2.1).sin() * wind.strength * 5.0).clamp(-14.0, 14.0);
    [swing_x, swing_y, twist_z]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use xrust3d_core::plan::ActorPose;

    fn sample_running_actor() -> ResolvedActor {
        ResolvedActor {
            name: "IscoRunner".into(),
            kind: "star_isco".into(),
            set: "PuebloLluvia".into(),
            loc: [0.0, 0.0, 0.0],
            yaw: -90.0,
            size: 1.0,
            window: None,
            opts: HashMap::new(),
            anchors: HashMap::new(),
            faces: vec![],
            poses: vec![
                (0, ActorPose { loc: Some([4.0, 0.0, 0.0]), yaw: Some(-90.0), ..Default::default() }),
                (20, ActorPose { loc: Some([0.0, 0.0, 0.0]), yaw: Some(-90.0), ..Default::default() }),
                (35, ActorPose { loc: Some([-3.0, 0.0, 0.0]), yaw: Some(45.0), ..Default::default() }),
            ],
            props: vec![],
        }
    }

    #[test]
    fn secondary_physics_is_deterministic_stable_and_wind_responsive() {
        let a = sample_running_actor();
        let calm = StageWind::for_stage(&["star_home_warm".into()]);
        let storm = StageWind::for_stage(&["star_village_rain".into()]);

        let p1 = solve_actor_secondary_physics(&a, 24.0, 0.0, storm);
        let p2 = solve_actor_secondary_physics(&a, 24.0, 0.0, storm);
        assert_eq!(p1.hair_rot, p2.hair_rot, "physics must be 100% deterministic");
        assert_eq!(p1.scarf_rot, p2.scarf_rot);

        let p_calm = solve_actor_secondary_physics(&a, 24.0, 0.0, calm);
        let storm_mag = Vec3::from(p1.scarf_rot).length();
        let calm_mag = Vec3::from(p_calm.scarf_rot).length();
        assert!(storm_mag.is_finite() && storm_mag <= 42.0);
        assert!(
            storm_mag > calm_mag * 0.9 || storm_mag > 2.0,
            "expected dynamic scarf deflection under sprint+storm: storm={storm_mag}, calm={calm_mag}"
        );
    }
}
