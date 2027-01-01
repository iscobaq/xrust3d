//! `"opts": {"body": "unido"}` and `{"body": "bloque"}`: the joined bodies for `isco_v4` and `vecino`.
//!
//! The plain body hangs flat-topped arms beside the torso, so a gap opens as soon as they move. Here the
//! shoulder is a ball sunk into the torso, the hip another one inside it, and every box gets rounder
//! corners, a wrist and a foot. It reshapes the finished pieces, so any outfit works with it.
//!
//! `bloque` keeps the boxes: a square torso, and arms and legs half as wide as it, with crisp edges. Its hips
//! end in a half cylinder inside the torso and its arms lie against it, so nothing opens there either.

use crate::cast::{BoneId, MeshPiece};
use crate::isco::{smooth, soft_box, BUILD, TORSO};
use crate::materials::MaterialSpec;
use crate::mesh::{trs_deg, CpuMesh};
use crate::rig::{Build, Joints};
use glam::{Mat3, Mat4, Vec2, Vec3};
use xrust3d_core::plan::ResolvedActor;

/// Shoulder ball: centre in torso space and radius.
pub const SHOULDER: Vec3 = Vec3::new(0.512, 0.0, 0.742);
pub const FEM_SHOULDER: Vec3 = Vec3::new(0.422, 0.0, 0.742);
const BALL: f32 = 0.184;
/// Sideways distance of each hip.
pub const HIP_X: f32 = 0.180;
const HIP_BALL: f32 = 0.180;

/// The same for the square body. The arms go a little into the torso, so an open arm leaves no gap.
pub const BLOCK_SHOULDER: Vec3 = Vec3::new(0.630, 0.0, 0.742);
pub const BLOCK_HIP_X: f32 = 0.231;
/// Classic Roblox Woman / Girl body: iconic cinched-waist hourglass torso & slimmer arms on classic straight legs.
pub const FEM_BLOCK_SHOULDER: Vec3 = Vec3::new(0.492, 0.0, 0.742);
pub const FEM_BLOCK_HIP_X: f32 = BLOCK_HIP_X;
/// Half sizes of its torso, arms and legs.
const BLOCK_TORSO: Vec2 = Vec2::new(0.462, 0.234);
const BLOCK_ARM: Vec2 = Vec2::new(0.216, 0.219);
const BLOCK_LEG: Vec2 = Vec2::new(0.229, 0.222);

pub fn wants_fem(spec: &ResolvedActor) -> bool {
    if spec.opts.get("fem").and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    matches!(
        spec.opts.get("body").and_then(|v| v.as_str()),
        Some("bloque_mujer" | "unido_mujer" | "mujer" | "girl" | "woman")
    )
}

pub fn wants(spec: &ResolvedActor) -> Joints {
    if spec.rig != xrust3d_core::plan::Rig::Articulated || !crate::isco::slim(&spec.kind) {
        return Joints::Loose;
    }
    match spec.opts.get("body").and_then(|v| v.as_str()) {
        Some("unido" | "unido_mujer") => Joints::Ball,
        Some("bloque" | "bloque_mujer" | "mujer" | "girl" | "woman") => Joints::Block,
        _ => Joints::Loose,
    }
}

/// Piecewise linear curve through `(x, y)` points sorted by rising `x`.
fn curve(x: f32, pts: &[(f32, f32)]) -> f32 {
    let k = pts.windows(2).position(|w| x <= w[1].0).unwrap_or(pts.len() - 2);
    let ((x0, y0), (x1, y1)) = (pts[k], pts[k + 1]);
    let t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
    // Eased, so no ring shows where two stretches meet.
    y0 + (y1 - y0) * smooth(0.0, 1.0, t)
}

/// Turn a box outline of half sizes `h` into a rounder one, by `w`.
fn rounder(p: Vec2, h: Vec2, w: f32) -> Vec2 {
    let q = (p / h).abs();
    if q.max_element() < 1e-4 {
        return p;
    }
    // From the outline of the box, corners included, to a softer one. Both are smooth: no crease on the diagonal.
    let norm = |e: i32| (q.x.powi(e) + q.y.powi(e)).powf(1.0 / e as f32);
    p * (1.0 + (norm(12) / norm(5) - 1.0) * w)
}

/// Move every vertex with `f` and turn the normals with it, so sharp edges stay sharp.
pub(crate) fn reshape(m: &mut CpuMesh, f: impl Fn(Vec3) -> Vec3) {
    const E: f32 = 1.5e-3;
    for v in &mut m.vertices {
        let p = Vec3::from(v.pos);
        let d = |a: Vec3| (f(p + a * E) - f(p - a * E)) / (2.0 * E);
        let j = Mat3::from_cols(d(Vec3::X), d(Vec3::Y), d(Vec3::Z));
        // Cofactors: the inverse transpose without dividing, safe where the map flattens.
        let c = Mat3::from_cols(j.y_axis.cross(j.z_axis), j.z_axis.cross(j.x_axis), j.x_axis.cross(j.y_axis));
        let n = c * Vec3::from(v.normal);
        v.pos = f(p).to_array();
        v.normal = n.try_normalize().unwrap_or(Vec3::from(v.normal)).to_array();
    }
}

fn smooth_bell(x: f32, center: f32, radius: f32) -> f32 {
    let d = ((x - center) / radius).abs().clamp(0.0, 1.0);
    1.0 - smooth(0.0, 1.0, d)
}

/// Classic Roblox Girl / Woman hourglass torso deformation (operates on classic `bloque` torso space).
/// Slimmer shoulders (`0.78x`) & clearly cinched waist (`0.615x`) flaring cleanly back to `1.00x` hips
/// flush on top of classic straight Roblox legs!
pub(crate) fn fem_torso_point(p: Vec3) -> Vec3 {
    let t = (p.z / 0.924).clamp(0.0, 1.0);
    let sx = curve(
        t,
        &[
            (0.00, 1.000),
            (0.10, 0.955),
            (0.24, 0.735),
            (0.40, 0.615),
            (0.58, 0.740),
            (0.76, 0.805),
            (0.92, 0.790),
            (1.00, 0.780),
        ],
    );
    let sy = curve(
        t,
        &[
            (0.00, 1.000),
            (0.14, 0.960),
            (0.40, 0.770),
            (0.72, 0.915),
            (1.00, 0.840),
        ],
    );
    let nx_norm = (p.x / BLOCK_TORSO.x).abs().clamp(0.0, 1.2);
    let front_t = (-p.y / BLOCK_TORSO.y).clamp(0.0, 1.2);
    // Subtle classic Roblox Girl chest contour on front (-Y); bottom seam stays 100% flush with classic legs.
    let bust = -0.016 * smooth_bell(t, 0.70, 0.16) * front_t * (1.0 - 0.40 * nx_norm * nx_norm).max(0.25);
    Vec3::new(p.x * sx, p.y * sy + bust, p.z)
}

/// Loose / relaxed (`shirt_fit: "holgada"`) feminine torso drape: hangs straighter & breezier
/// around the waist (`0.885x`) over the curved bare skin waist (`0.615x`) underneath instead of clinging tight,
/// while preserving >= 2.5 cm clearance over the entire skin torso (including front chest) so skin NEVER
/// pokes through or Z-fights at any camera distance!
pub(crate) fn fem_torso_loose_point(p: Vec3) -> Vec3 {
    let t = (p.z / 0.924).clamp(0.0, 1.0);
    let sx = curve(
        t,
        &[
            (0.00, 1.035),
            (0.16, 0.985),
            (0.40, 0.885),
            (0.74, 0.870),
            (1.00, 0.835),
        ],
    );
    let sy = curve(
        t,
        &[
            (0.00, 1.045),
            (0.16, 1.020),
            (0.40, 0.975),
            (0.72, 0.985),
            (1.00, 0.920),
        ],
    );
    let nx_norm = (p.x / BLOCK_TORSO.x).abs().clamp(0.0, 1.2);
    let front_t = (-p.y / BLOCK_TORSO.y).clamp(0.0, 1.2);
    let bust = -0.022 * smooth_bell(t, 0.70, 0.20) * front_t * (1.0 - 0.35 * nx_norm * nx_norm).max(0.30);
    Vec3::new(p.x * sx, p.y * sy + bust, p.z)
}

/// Classic Roblox Girl / Woman slimmer rectangular arm matching the narrower female shoulders.
pub(crate) fn fem_arm_point(p: Vec3) -> Vec3 {
    let u = ((p.z + 0.825) / 1.009).clamp(0.0, 1.0);
    let sx = curve(u, &[(0.00, 0.74), (0.50, 0.76), (0.85, 0.78), (1.00, 0.78)]);
    let sy = curve(u, &[(0.00, 0.76), (0.50, 0.78), (0.85, 0.80), (1.00, 0.80)]);
    Vec3::new(p.x * sx, p.y * sy, p.z)
}

/// Slightly looser sleeve drape (`shirt_fit: "holgada"`) over the slimmer feminine skin arm.
pub(crate) fn fem_arm_loose_point(p: Vec3) -> Vec3 {
    let u = ((p.z + 0.825) / 1.009).clamp(0.0, 1.0);
    let sx = curve(u, &[(0.00, 0.79), (0.50, 0.81), (0.85, 0.83), (1.00, 0.82)]);
    let sy = curve(u, &[(0.00, 0.81), (0.50, 0.83), (0.85, 0.85), (1.00, 0.84)]);
    Vec3::new(p.x * sx, p.y * sy, p.z)
}

fn dome(z: f32, r: f32, e: f32) -> f32 {
    (1.0 - (z / r).clamp(0.0, 1.0).powf(e)).max(0.0).powf(1.0 / e)
}

fn arm(p: Vec3) -> Vec3 {
    const OLD: Vec2 = Vec2::new(0.1825, 0.200);
    let tip = -0.830 - 0.753 * (BUILD.arm - 1.0);
    // Flat top to ball, elbow to elbow, fist to fist.
    let z = if p.z > -0.44 { BALL + (p.z / -0.44) * (-0.40 - BALL) } else { -0.40 + (p.z + 0.44) / (tip + 0.44) * -0.425 };
    let q = rounder(Vec2::new(p.x, p.y), OLD, 0.85);
    let sx = curve(z, &[(-0.83, 0.86), (-0.76, 0.90), (-0.645, 0.80), (-0.40, 0.875), (0.0, 0.905)]);
    let sy = curve(z, &[(-0.83, 0.84), (-0.76, 0.88), (-0.645, 0.77), (-0.40, 0.875), (0.0, 0.920)]);
    // Fist and shoulder end round.
    let end = dome(-0.745 - z, 0.092, 2.6);
    Vec3::new(q.x * sx * dome(z, BALL, 2.6) * end, q.y * sy * dome(z, BALL, 2.0) * end, z)
}

fn torso(p: Vec3) -> Vec3 {
    let hem = p.z.clamp(0.0, 1.0);
    let half = Vec2::new(TORSO[0], TORSO[1]) * 0.5;
    let q = rounder(Vec2::new(p.x, p.y), half, 0.6);
    let waist = curve(hem, &[(0.0, 0.975), (0.16, 0.960), (0.60, 1.0), (1.0, 1.0)]);
    let slope = 0.060 * smooth(0.235, 0.385, p.x.abs()) * smooth(0.70, 0.92, p.z);
    Vec3::new(q.x * if p.z < 0.0 { 0.975 } else { waist }, q.y, p.z - slope)
}

fn leg(p: Vec3, hip: f32, bare: bool) -> Vec3 {
    // Shoes keep their shape; a bare leg narrows all the way into the foot.
    let ankle = if bare { 1.0 } else { smooth(-hip + 0.215, -hip + 0.300, p.z) };
    let z = p.z + HIP_BALL * 0.92 * smooth(-0.30, 0.0, p.z);
    let q = Vec2::new(p.x, p.y).lerp(rounder(Vec2::new(p.x, p.y), Vec2::new(0.175, 0.1925), 0.80), ankle);
    let up = ((z + hip) / hip).clamp(0.0, 1.0);
    let thin = 1.0 + (0.875 + 0.105 * smooth(0.10, 0.85, up) - 1.0) * ankle;
    Vec3::new(q.x * thin * dome(z, HIP_BALL, 2.6), q.y * thin * dome(z, HIP_BALL, 2.0), z)
}

/// Height along the limb of the joined bodies: flat top to `top`, elbow to elbow, fist to fist.
fn arm_height(z: f32, top: f32) -> f32 {
    let tip = -0.830 - 0.753 * (BUILD.arm - 1.0);
    if z > -0.44 { top + (z / -0.44) * (-0.40 - top) } else { -0.40 + (z + 0.44) / (tip + 0.44) * -0.425 }
}

fn block_arm(p: Vec3) -> Vec3 {
    let k = BLOCK_ARM / (Vec2::from(crate::isco::SLEEVE) * 0.5);
    Vec3::new(p.x * k.x, p.y * k.y, arm_height(p.z, BALL))
}

fn block_leg(p: Vec3, hip: f32, bare: bool) -> Vec3 {
    let k = BLOCK_LEG / (Vec2::from(crate::isco::TROUSER) * 0.5);
    // Shoes stick out of the trousers already: they grow less, so they do not run into each other.
    let up = if bare { 1.0 } else { smooth(-hip + 0.150, -hip + 0.230, p.z) };
    let (kx, ky) = (1.215 + (k.x - 1.215) * up, 1.08 + (k.y - 1.08) * up);
    // The top is a half cylinder across the hip, hidden in the torso at any angle.
    let r = BLOCK_LEG.y;
    let z = p.z + r * 0.92 * smooth(-0.30, 0.0, p.z);
    Vec3::new(p.x * kx, p.y * ky * dome(z, r, 2.0), z)
}

/// Widen a piece of the torso. Collars, ties, buttons, braces and buckles move with it and keep their shape.
fn block_torso(m: &mut CpuMesh) {
    let k = BLOCK_TORSO / (Vec2::from(TORSO) * 0.5);
    let (lo, hi) = m.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), v| (l.min(v.pos.into()), h.max(v.pos.into())));
    let mid = (lo.x + hi.x) * 0.5;
    let kx = if hi.x - lo.x < 0.06 { 1.0 } else if lo.z > 0.72 || mid.abs() > 0.10 { 1.08 } else { k.x };
    reshape(m, |p| Vec3::new(mid * k.x + (p.x - mid) * kx, p.y * k.y, p.z));
}

/// Bare foot, for a body without shoes.
fn foot(hip: f32) -> CpuMesh {
    let mut m = CpuMesh::new();
    m.append_transformed(&soft_box([0.345, 0.500], -hip, -hip + 0.185, 0.095, [110, 50], |_, _, _| 0.0), trs_deg([0.0, -0.062, 0.0], [0.0; 3], [1.0; 3]));
    reshape(&mut m, |p| {
        let toe = smooth(-0.10, -0.30, p.y);
        Vec3::new(p.x * (1.0 - 0.08 * toe * toe), p.y, -hip + (p.z + hip) * (1.0 - 0.36 * toe))
    });
    m
}

/// Reshape the pieces of a finished one-piece actor.
pub fn join(pieces: &mut Vec<(BoneId, MeshPiece)>, k: Build, bare: Option<MaterialSpec>) {
    let hip = k.hip();
    let naked = bare.is_some();
    for (bone, piece) in pieces.iter_mut() {
        let at = piece.local_mat;
        if at != Mat4::IDENTITY {
            let mut baked = CpuMesh::new();
            baked.append_transformed(&piece.mesh, at);
            (piece.mesh, piece.local_mat) = (baked, Mat4::IDENTITY);
        }
        if k.joints == Joints::Block {
            match bone {
                BoneId::ArmL | BoneId::ArmR => {
                    if k.fem {
                        reshape(&mut piece.mesh, |p| fem_arm_point(block_arm(p)));
                    } else {
                        reshape(&mut piece.mesh, block_arm);
                    }
                }
                BoneId::LegL | BoneId::LegR => {
                    // Classic Roblox Girl keeps authentic straight classic blocky legs!
                    reshape(&mut piece.mesh, |p| block_leg(p, hip, naked));
                }
                BoneId::Torso | BoneId::ScarfSec => {
                    block_torso(&mut piece.mesh);
                    if k.fem {
                        reshape(&mut piece.mesh, fem_torso_point);
                    }
                }
                _ => {}
            }
            continue;
        }
        match bone {
            BoneId::ArmL | BoneId::ArmR => {
                if k.fem {
                    reshape(&mut piece.mesh, |p| {
                        let a = arm(p);
                        Vec3::new(a.x * 0.80, a.y * 0.82, a.z)
                    });
                } else {
                    reshape(&mut piece.mesh, arm);
                }
            }
            BoneId::LegL | BoneId::LegR => reshape(&mut piece.mesh, |p| leg(p, hip, naked)),
            BoneId::Torso | BoneId::ScarfSec => {
                if k.fem {
                    reshape(&mut piece.mesh, |p| fem_torso_point(torso(p)));
                } else {
                    reshape(&mut piece.mesh, torso);
                }
            }
            _ => {}
        }
    }
    // The square body stands on the end of the leg, like the classic one.
    if let Some(mat) = bare.filter(|_| k.joints == Joints::Ball) {
        for bone in [BoneId::LegL, BoneId::LegR] {
            pieces.push((bone, MeshPiece { mesh: foot(hip), mat: mat.clone(), local_mat: Mat4::IDENTITY }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::euler_xyz_deg;

    #[test]
    fn the_square_body_has_no_gaps() {
        let mut m = soft_box(crate::isco::SLEEVE, -0.905, 0.0, 0.040, [120, 80], |_, _, _| 0.0);
        reshape(&mut m, block_arm);
        for (rx, ry) in [(0.0, 0.0), (-172.0, 0.0), (-90.0, 0.0), (0.0, -30.0), (0.0, -92.0), (-45.0, -40.0)] {
            let r = Mat4::from_translation(BLOCK_SHOULDER) * euler_xyz_deg([rx, ry, 0.0]);
            let sunk = m.vertices.iter().map(|v| r.transform_point3(Vec3::from(v.pos))).filter(|p| p.x < BLOCK_TORSO.x - 0.005 && p.z < 0.92 && p.z > 0.0 && p.y.abs() < 0.23).count();
            assert!(sunk > 20, "hombro con {rx} {ry}: {sunk}");
        }
        let hip = 0.968;
        let mut l = soft_box(crate::isco::TROUSER, -hip, 0.0, 0.040, [120, 80], |_, _, _| 0.0);
        reshape(&mut l, |p| block_leg(p, hip, true));
        // Around the hip the leg is a cylinder: it turns without leaving the torso open or poking through it.
        assert!(l.vertices.iter().filter(|v| v.pos[2] > 0.0).all(|v| Vec2::new(v.pos[1], v.pos[2]).length() < BLOCK_TORSO.y));
        assert!(BLOCK_HIP_X + BLOCK_LEG.x <= BLOCK_TORSO.x && BLOCK_LEG.x < BLOCK_HIP_X);
    }

    /// Whatever the arm does, its ball stays inside the torso side: no gap to see through.
    #[test]
    fn the_shoulder_never_leaves_the_torso() {
        let mut m = soft_box(crate::isco::SLEEVE, -0.905, 0.0, 0.040, [120, 80], |_, _, _| 0.0);
        reshape(&mut m, arm);
        for rx in [-172.0, -90.0, -45.0, 0.0, 40.0] {
            for ry in [-95.0, -40.0, -7.0, 0.0] {
                let r = Mat4::from_translation(SHOULDER) * euler_xyz_deg([rx, ry, 0.0]);
                // Points of the arm at the height of the chest that are inside the torso box.
                let sunk = m.vertices.iter().map(|v| r.transform_point3(Vec3::from(v.pos))).filter(|p| p.x < 0.368 && p.z < 0.90 && p.z > 0.5 && p.y.abs() < 0.2).count();
                assert!(sunk > 20, "hueco con {rx} {ry}: {sunk}");
            }
        }
        let (lo, hi) = m.vertices.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v.pos[2]), h.max(v.pos[2])));
        assert!((hi - BALL).abs() < 1e-3 && (lo + 0.825).abs() < 0.01, "{lo} {hi}");
    }

    #[test]
    fn feminine_block_body_has_cinched_waist_wide_hips_and_zero_shoulder_gaps() {
        // Torso hourglass check: waist (z=0.37) < shoulders (z=0.86) < hips (z=0.05)
        let waist_x = fem_torso_point(Vec3::new(BLOCK_TORSO.x, 0.0, 0.37)).x;
        let chest_x = fem_torso_point(Vec3::new(BLOCK_TORSO.x, 0.0, 0.68)).x;
        let hip_x = fem_torso_point(Vec3::new(BLOCK_TORSO.x, 0.0, 0.04)).x;
        assert!(waist_x < chest_x * 0.85, "waist {waist_x} must be visibly narrower than chest {chest_x}");
        assert!(hip_x > chest_x * 1.15, "hips {hip_x} must be visibly wider than chest {chest_x}");
        assert!(waist_x / hip_x < 0.68, "strong hourglass waist-to-hip ratio: {}", waist_x / hip_x);

        // Female arm stays seated inside slimmer female shoulder at all key poses!
        let mut m = soft_box(crate::isco::SLEEVE, -0.905, 0.0, 0.040, [80, 50], |_, _, _| 0.0);
        reshape(&mut m, |p| fem_arm_point(block_arm(p)));
        for (rx, ry) in [(0.0, 0.0), (-165.0, 0.0), (-90.0, 0.0), (0.0, -30.0), (-45.0, -35.0)] {
            let r = Mat4::from_translation(FEM_BLOCK_SHOULDER) * euler_xyz_deg([rx, ry, 0.0]);
            let sunk = m.vertices.iter()
                .map(|v| r.transform_point3(Vec3::from(v.pos)))
                .filter(|p| p.x < chest_x - 0.005 && p.z < 0.90 && p.z > 0.50 && p.y.abs() < 0.20)
                .count();
            assert!(sunk > 10, "hueco hombro femenino con {rx} {ry}: {sunk}");
        }
    }
}
