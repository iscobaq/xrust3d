//! xRust3D V38 Analytic Inverse Kinematics (IK) Solver.
//!
//! Provides three commercial animation IK behaviors while preserving classic R6 silhouettes:
//! 1. Grounded Foot-Planting & Terrain Elevation IK (`solve_foot_grounding`): locks stance feet
//!    to cobblestones, stone doorway thresholds, woven rugs, and arched bridges with zero floating
//!    or floor clipping.
//! 2. Hand-Reach Aim IK (`solve_hand_aim_ik`): steers R6 shoulders + subtle torso lean so palms
//!    accurately touch 3D world targets (door knockers, props, crib rails, chest stars).
//! 3. Head Look-At IK (`solve_head_look_at`): anatomically clamped head/neck tracking toward
//!    target actors, props, or focal beats.

use crate::rig::Build;
use crate::mesh::euler_xyz_deg;
use glam::{Mat4, Vec3};

/// Query the exact floor surface height `z` (in stage-local meters) at `(x, y)` for the active stage.
pub fn stage_ground_height(stage_components: &[String], x: f32, y: f32) -> f32 {
    let mut h = 0.0_f32;
    for comp in stage_components {
        match comp.as_str() {
            "star_village_dusk"
            | "star_village_rain"
            | "star_village_snow"
            | "star_village_dawn" => {
                // Raised stone stepping thresholds in front of the 3 village doors (`x = -3.8, 0.0, +3.8`, `y in [2.98, 3.55]`)
                if y >= 2.98 && y <= 3.55 {
                    for &dx in &[-3.8_f32, 0.0, 3.8] {
                        if (x - dx).abs() <= 0.72 {
                            h = h.max(0.085);
                        }
                    }
                }
                // Warm cottage interior floors behind doorways (`y > 3.55`)
                if y > 3.55 && y < 5.2 {
                    h = h.max(0.075);
                }
                // Slight cobbled crown along center street
                let crown = (1.0 - (x / 9.0).powi(2)).clamp(0.0, 1.0) * 0.014;
                h = h.max(crown);
            }
            "star_home_warm" => {
                // Woven center rug (`x in [-2.25, 2.25], y in [-1.45, 1.85]`)
                if x.abs() <= 2.25 && y >= -1.45 && y <= 1.85 {
                    h = h.max(0.032);
                }
            }
            "star_bedroom_night" => {
                // Soft round nursery rug centered at `(0.3, 0.85)`, radius `1.85`
                if (x - 0.3).hypot(y - 0.85) <= 1.85 {
                    h = h.max(0.028);
                }
            }
            "star_bridge_dusk" => {
                // Gentle cobblestone arch camber across bridge span `x in [-5.5, 5.5]`
                let frac = (x / 5.5).clamp(-1.0, 1.0);
                let camber = (1.0 - frac * frac) * 0.035;
                h = h.max(camber);
            }
            _ => {}
        }
    }
    h
}

#[derive(Clone, Copy, Debug)]
pub struct FootIkResult {
    /// Pelvis Z adjustment (meters) to plant supporting sole cleanly onto terrain.
    pub pelvis_z_delta: f32,
    /// Subtle hip lateral tilt (degrees) matching uneven ground height between L/R feet.
    pub hip_roll_deg: f32,
    /// Per-leg additional hip elevation offset `[L, R]` to prevent swing-foot penetration on steps.
    pub foot_clearance: [f32; 2],
}

/// Solve terrain-aware grounded Foot IK for an R6 actor.
/// Skips airborne / intentional kneel poses (`loc.z < -0.10` or `loc.z > 0.14`).
pub fn solve_foot_grounding(
    stage_components: &[String],
    loc: Vec3,
    yaw_deg: f32,
    legs_deg: [f32; 2],
    foot_lift: [f32; 2],
    size: f32,
) -> FootIkResult {
    // Respect intentional kneeling/sitting (`loc.z < -0.10`) or jumps (`loc.z > 0.14`)
    if loc.z < -0.10 || loc.z > 0.14 {
        return FootIkResult {
            pelvis_z_delta: 0.0,
            hip_roll_deg: 0.0,
            foot_clearance: [0.0, 0.0],
        };
    }
    let size = size.max(0.1);
    let yr = yaw_deg.to_radians();
    let (sy, cy) = (yr.sin(), yr.cos());

    // Compute exact world XY of left & right shoes under hip offset + leg swing angle
    let shoe_world_xy = |side: f32, leg_deg: f32| -> (f32, f32, f32) {
        let a = leg_deg.to_radians();
        let lx = side * 0.215 * size;
        // Forward-facing is -Y; rotating leg around +X swings foot along +Y/-Y by `0.80 * sin(a)`
        let ly = 0.78 * a.sin() * size;
        let wx = loc.x + lx * cy - ly * sy;
        let wy = loc.y + lx * sy + ly * cy;
        // Lowest shoe corner height relative to root z=0 when rotated by `a`
        let corner = if a > 0.0 { 0.258 } else { 0.178 };
        let sole_z_rel = (0.86 - 0.803 * a.cos() - corner * a.sin().abs()) * size;
        (wx, wy, sole_z_rel)
    };

    let (lx, ly, l_rel) = shoe_world_xy(-1.0, legs_deg[0]);
    let (rx, ry, r_rel) = shoe_world_xy(1.0, legs_deg[1]);

    let ground_l = stage_ground_height(stage_components, lx, ly);
    let ground_r = stage_ground_height(stage_components, rx, ry);

    // Current world Z of each shoe sole (including existing foot_lift)
    let sole_l = loc.z + l_rel + foot_lift[0] * size;
    let sole_r = loc.z + r_rel + foot_lift[1] * size;

    // Determine which foot is stance (lower relative to its local ground)
    let err_l = ground_l - sole_l;
    let err_r = ground_r - sole_r;
    // Plant pelvis onto the higher ground contact so neither foot sinks into a stone threshold!
    let pelvis_z_delta = err_l.max(err_r).clamp(-0.08, 0.14);

    // Subtle hip roll matching ground height differential between left & right feet
    let hip_roll_deg = ((ground_r - ground_l) / (0.43 * size))
        .atan()
        .to_degrees()
        .clamp(-6.5, 6.5);

    // Lift non-supporting foot cleanly if it would graze a doorstep edge
    let new_l = sole_l + pelvis_z_delta;
    let new_r = sole_r + pelvis_z_delta;
    let clear_l = (ground_l - new_l).max(0.0).min(0.12) / size;
    let clear_r = (ground_r - new_r).max(0.0).min(0.12) / size;

    FootIkResult {
        pelvis_z_delta,
        hip_roll_deg,
        foot_clearance: [clear_l, clear_r],
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HandIkResult {
    /// Solved R6 shoulder Euler angles `[pitch_x, roll_y, yaw_z]` in degrees.
    pub arm_rot: [f32; 3],
    /// Gentle torso pitch/yaw contribution `[dx, dy, dz]` when reaching toward target.
    pub torso_assist: [f32; 3],
}

/// Solve analytic Hand-Reach Aim IK so an R6 palm (`length = 0.753 * size`) aims directly at `target_stage`!
pub fn solve_hand_aim_ik(
    actor_loc: Vec3,
    actor_yaw_deg: f32,
    torso_rot_deg: [f32; 3],
    size: f32,
    build: Build,
    is_right: bool,
    target_stage: Vec3,
    blend: f32,
) -> HandIkResult {
    let blend = blend.clamp(0.0, 1.0);
    let root = Mat4::from_translation(actor_loc)
        * Mat4::from_rotation_z(actor_yaw_deg.to_radians())
        * Mat4::from_scale(Vec3::splat(size.max(0.1)));
    let torso = root * Mat4::from_translation(Vec3::new(0.0, 0.0, build.hip())) * euler_xyz_deg(torso_rot_deg);
    let shoulder_local = build.shoulder(is_right);

    // Transform target into torso-local space, then relative to the shoulder pivot
    let target_torso = torso.inverse().transform_point3(target_stage);
    let dir = target_torso - shoulder_local;
    let dist = dir.length();
    if dist < 1e-4 {
        return HandIkResult { arm_rot: [0.0; 3], torso_assist: [0.0; 3] };
    }
    let u = dir / dist;

    // Rest R6 arm points straight DOWN `(0, 0, -1)`.
    // Exact closed-form spherical IK for `R_z(rz) * R_y(0) * R_x(rx) * (0, 0, -1) = u`:
    //   R_z(rz) * R_x(rx) * (0, 0, -1) = (-sin(rz)*sin(rx), cos(rz)*sin(rx), -cos(rx))
    let horiz = u.x.hypot(u.y);
    let (pitch_x, yaw_z) = if horiz < 1e-4 {
        if u.z > 0.0 { (-165.0, 0.0) } else { (0.0, 0.0) }
    } else if u.y <= 0.15 {
        // Forward / sideways / overhead hemisphere: negative pitch_x lifts arm forward (-Y) & up (+Z)!
        let rx = -horiz.atan2(-u.z).to_degrees();
        let rz = u.x.atan2(-u.y).to_degrees();
        (rx.clamp(-165.0, 0.0), rz.clamp(-65.0, 65.0))
    } else {
        // Rear reach hemisphere: positive pitch_x swings arm backward (+Y)!
        let rx = horiz.atan2(-u.z).to_degrees();
        let rz = (-u.x).atan2(u.y).to_degrees();
        (rx.clamp(0.0, 75.0), rz.clamp(-55.0, 55.0))
    };

    // Subtle torso lean assist when target is slightly beyond natural arm length (`0.75m`)
    let stretch = ((dist - 0.72) / 0.55).clamp(0.0, 1.0);
    let torso_pitch = (-u.y).clamp(0.0, 1.0) * stretch * 10.0 * blend;
    let torso_yaw = (-u.x).clamp(-1.0, 1.0) * stretch * 8.0 * blend;

    HandIkResult {
        arm_rot: [pitch_x * blend, 0.0, yaw_z * blend],
        torso_assist: [torso_pitch, 0.0, torso_yaw],
    }
}

/// Solve anatomically clamped Head Look-At IK (`[pitch_x, 0, yaw_z]` in degrees) toward `target_stage`.
pub fn solve_head_look_at(
    actor_loc: Vec3,
    actor_yaw_deg: f32,
    torso_rot_deg: [f32; 3],
    size: f32,
    build: Build,
    target_stage: Vec3,
) -> [f32; 3] {
    let root = Mat4::from_translation(actor_loc)
        * Mat4::from_rotation_z(actor_yaw_deg.to_radians())
        * Mat4::from_scale(Vec3::splat(size.max(0.1)));
    let torso = root * Mat4::from_translation(Vec3::new(0.0, 0.0, build.hip())) * euler_xyz_deg(torso_rot_deg);
    let head_origin = Vec3::new(0.0, 0.0, 1.18 + 0.855 * (build.torso - 1.0)); // eye center in torso-local coords
    let target_torso = torso.inverse().transform_point3(target_stage);
    let d = target_torso - head_origin;
    let horiz = d.x.hypot(d.y);
    if horiz < 1e-4 && d.z.abs() < 1e-4 {
        return [0.0; 3];
    }
    // Forward face points along `-Y`. Looking right (+X) is positive Z-yaw (`atan2(x, -y)`).
    let yaw_z = d.x.atan2(-d.y).to_degrees().clamp(-52.0, 52.0);
    // Looking down (-Z) tilts head forward (+X pitch in R6 coordinates).
    let pitch_x = (-d.z).atan2(horiz.max(0.05)).to_degrees().clamp(-28.0, 32.0);
    [pitch_x, 0.0, yaw_z]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foot_grounding_lifts_actor_onto_village_doorstep() {
        let comps = vec!["star_village_dusk".to_string()];
        // Standing on flat plaza -> near 0 adjustment
        let flat = solve_foot_grounding(&comps, Vec3::new(0.0, 0.0, 0.0), 0.0, [0.0, 0.0], [0.0, 0.0], 1.0);
        assert!(flat.pelvis_z_delta.abs() < 0.07);

        // Standing directly on the raised bakery stone threshold (`x = -3.8, y = 3.25`) -> lifts cleanly!
        let step = solve_foot_grounding(&comps, Vec3::new(-3.8, 3.25, 0.0), 0.0, [0.0, 0.0], [0.0, 0.0], 1.0);
        assert!(
            step.pelvis_z_delta > 0.025,
            "expected doorstep elevation lift, got {}",
            step.pelvis_z_delta
        );
    }

    #[test]
    fn hand_aim_ik_reaches_front_target_accurately() {
        let target = Vec3::new(0.635, -0.75, 1.68); // directly in front of right shoulder!
        let res = solve_hand_aim_ik(Vec3::ZERO, 0.0, [0.0; 3], 1.0, Build::of(""), true, target, 1.0);
        // Arm must pitch forward around -90° so palm `(0, 0, -0.753)` lands right on `target`!
        assert!(
            (res.arm_rot[0] - (-90.0)).abs() < 4.0,
            "expected ~-90 deg forward pitch, got {:?}",
            res.arm_rot
        );
        let m = Mat4::from_translation(Vec3::new(0.635, 0.0, 1.68)) * euler_xyz_deg(res.arm_rot);
        let palm = m.transform_point3(Vec3::new(0.0, 0.0, -0.753));
        let err = (palm - target).length();
        assert!(err < 0.02, "expected palm within 2cm of target, got {err:.4}m");

        // Also test overhead + cross-chest star-reaching target!
        let up_target = Vec3::new(0.35, -0.52, 2.15);
        let res_up = solve_hand_aim_ik(Vec3::ZERO, 0.0, [0.0; 3], 1.0, Build::of(""), true, up_target, 1.0);
        let m_up = Mat4::from_translation(Vec3::new(0.635, 0.0, 1.68)) * euler_xyz_deg(res_up.arm_rot);
        let palm_up = m_up.transform_point3(Vec3::new(0.0, 0.0, -0.753));
        let dir_got = (palm_up - Vec3::new(0.635, 0.0, 1.68)).normalize();
        let dir_exp = (up_target - Vec3::new(0.635, 0.0, 1.68)).normalize();
        assert!(dir_got.dot(dir_exp) > 0.999, "overhead reach alignment dot={}", dir_got.dot(dir_exp));
    }

    #[test]
    fn head_look_at_tracks_and_clamps_anatomically() {
        // Target directly ahead & slightly left
        let rot = solve_head_look_at(Vec3::ZERO, 0.0, [0.0; 3], 1.0, Build::of(""), Vec3::new(-1.0, -2.0, 2.04));
        assert!(rot[2] < -20.0 && rot[2] > -35.0, "expected left yaw, got {:?}", rot);
        // Extreme target behind actor must clamp within ±52 deg
        let behind = solve_head_look_at(Vec3::ZERO, 0.0, [0.0; 3], 1.0, Build::of(""), Vec3::new(1.0, 2.0, 2.04));
        assert!(behind[2].abs() <= 52.01);
    }
}
