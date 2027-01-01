//! xRust3D V38 Deterministic Secondary Spring-Damper Physics Engine.
//!
//! Simulates physically-based follow-through and environmental wind response for:
//! - Character hair locks & bangs (`BoneId::HairSec`)
//! - Scarves, collars & hanging garment tails (`BoneId::ScarfSec`)
//! - Hanging world props (lanterns, shop bread signs, school bells)
//!
//! Fixed 60 Hz simulation. Keep the samples of the active take to make seeks and
//! fractional shutter samples deterministic without restarting a spring at each frame.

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

#[derive(Default)]
pub(crate) struct SecondaryTrack {
    since: f32,
    samples: Vec<SecondaryPose>,
    prev: Option<(Vec3, f32, Vec3)>,
    hair: Spring3,
    scarf: Spring3,
}

impl SecondaryTrack {
    pub fn at(&mut self, spec: &ResolvedActor, frame: f32, cut: f32, wind: StageWind) -> SecondaryPose {
        let start = spec.window.map_or(0.0, |w| w[0] as f32);
        let since = if spec.flow > 0.0 { start } else { start.max(cut) };
        let fps = spec.fps.max(1) as f32;
        let tick = ((frame - since) * 60.0 / fps).max(0.0);
        if self.since != since {
            *self = Self { since, ..Self::default() };
        }
        let dt = 1.0 / 60.0;
        let phase = actor_seed(if spec.who.is_empty() { &spec.name } else { &spec.who });
        let parameter=|key:&str|spec.opts.get(key).and_then(|v|v.as_f64()).unwrap_or(1.0).clamp(0.25,4.0) as f32;
        let hair=parameter("hair_stiffness");
        let cloth=parameter("cloth_stiffness");
        let wind_gain=parameter("wind_gain");
        while self.samples.len() <= tick.ceil() as usize {
            let cur_f = since + self.samples.len() as f32 * fps / 60.0;
            let cur_pose = eval_actor_pose_raw(spec, cur_f, since);
            let t_sec = cur_f / fps;
            let (loc, yaw, prev_vel) = self.prev.unwrap_or((cur_pose.loc, cur_pose.yaw, Vec3::ZERO));
            let mut vel = (cur_pose.loc - loc) / dt;
            let teleport = vel.length_squared() > 14.0 * 14.0;
            if teleport {
                vel = Vec3::ZERO;
                self.hair = Spring3::default();
                self.scarf = Spring3::default();
            }
            let accel = if teleport { Vec3::ZERO } else {
                ((vel - prev_vel) / dt).clamp(Vec3::splat(-28.0), Vec3::splat(28.0))
            };
            let dyaw = (cur_pose.yaw - yaw + 180.0).rem_euclid(360.0) - 180.0;
            let yaw_rate = if teleport { 0.0 } else { (dyaw / dt).clamp(-360.0, 360.0) };
            // Project world velocity + wind into actor-local frame (forward = -Y, right = +X)
            let yr = cur_pose.yaw.to_radians();
            let (sy, cy) = (yr.sin(), yr.cos());
            let to_local = |w: Vec3| Vec3::new(w.x * cy + w.y * sy, -w.x * sy + w.y * cy, w.z);

            let w_force = wind.sample(t_sec, phase)*wind_gain;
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

            self.hair.step(hair_target, hair_impulse, 64.0*hair, 10.5*hair.sqrt(), dt, 11.5);
            self.scarf.step(scarf_target, scarf_impulse, 34.0*cloth, 6.4*cloth.sqrt(), dt, 24.0);

            self.prev = Some((cur_pose.loc, cur_pose.yaw, vel));
            self.samples.push(SecondaryPose {
                hair_rot: self.hair.pos.to_array(),
                scarf_rot: self.scarf.pos.to_array(),
            });
        }
        let a = self.samples[tick as usize];
        let b = self.samples[tick.ceil() as usize];
        let mix = |x,y| Vec3::from_array(x).lerp(Vec3::from_array(y), tick.fract()).to_array();
        SecondaryPose { hair_rot: mix(a.hair_rot,b.hair_rot), scarf_rot: mix(a.scarf_rot,b.scarf_rot) }
    }
}

pub fn solve_actor_secondary_physics(spec: &ResolvedActor, frame: f32, cut: f32, wind: StageWind) -> SecondaryPose {
    SecondaryTrack::default().at(spec,frame,cut,wind)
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
    use xrust3d_core::plan::ActorPose;

    fn sample_running_actor() -> ResolvedActor {
        let at = |loc: [f64; 3], yaw: f64| ActorPose { loc: Some(loc), yaw: Some(yaw), ..Default::default() };
        let mut a = crate::anim::test_actor();
        a.name = "IscoRunner".into();
        a.kind = "star_isco".into();
        a.poses = vec![(0, at([4.0, 0.0, 0.0], -90.0)), (20, at([0.0; 3], -90.0)), (35, at([-3.0, 0.0, 0.0], 45.0))];
        a
    }

    #[test]
    fn seeks_reuse_physics_and_continuous_actors_cross_camera_cuts() {
        let mut a = sample_running_actor();
        a.flow = 1.0;
        let wind = StageWind::for_stage(&["star_village_rain".into()]);
        let mut cache = SecondaryTrack::default();
        let wanted = cache.at(&a, 20.25, 0.0, wind);
        let n = cache.samples.len();
        let earlier = cache.at(&a, 11.25, 0.0, wind);
        assert_eq!(earlier.hair_rot, solve_actor_secondary_physics(&a, 11.25, 0.0, wind).hair_rot);
        assert_eq!(wanted.scarf_rot, cache.at(&a, 20.25, 20.0, wind).scarf_rot);
        assert_eq!(cache.samples.len(), n);
        a.flow = 0.0;
        cache.at(&a,20.0,20.0,wind);
        assert_eq!(cache.samples.len(),1);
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
