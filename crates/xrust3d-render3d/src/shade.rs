//! Light for large sets, only when the plan asks for it: sun shadows as far as `shadow_reach`
//! metres around the camera, and street lamps that light and cast shadows wherever they are.

use crate::batch::Frustum;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

/// Lamps lit at once, out of any number in the set.
pub const LAMPS: usize = 256;
/// Lamps casting shadows at once, and the side of each face of their maps.
pub const LAMP_SLOTS: usize = 6;
pub const LAMP_RES: u32 = 768;
pub const LAMP_NEAR: f32 = 0.1;
/// Maps beyond the sharp one around the subject.
pub const CASCADES: usize = 2;
/// Side, in metres, of half the sharp map.
pub const SHARP: f32 = 15.0;
const HALOS: usize = 10;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LampGpu {
    pos_range: [f32; 4],
    color_energy: [f32; 4],
    /// Shadow slot (-1 none), shadow strength, halo strength.
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct WideUniform {
    lamps: [LampGpu; LAMPS],
    cascades: [[[f32; 4]; 4]; CASCADES],
    /// Lamp count, halo count, 1 with far sun shadows.
    info: [f32; 4],
    /// Metres per texel of each cascade.
    texel: [f32; 4],
}

impl Default for WideUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    pub pos: Vec3,
    pub range: f32,
    pub color: [f32; 3],
    pub energy: f32,
    pub shadows: bool,
    /// Prop and copy that carry it: it does not shade its own light.
    pub owner: (usize, usize),
}

/// A shadow map to fill: which one, from where, and what may be left out.
pub struct ShadowView {
    pub view_proj: Mat4,
    pub frustum: Frustum,
    pub target: Target,
    pub skip: Option<(usize, usize)>,
    /// Only casters touching this sphere matter.
    pub around: Option<(Vec3, f32)>,
    /// Metres per texel of a wide map, 0 for the rest: it sets the detail of the casters.
    pub texel: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Target {
    Sharp,
    Cascade(usize),
    Lamp { slot: usize, face: usize },
}

/// Square sun view centred on `center`, moved in whole texels so that edges do not crawl.
fn sun_box(center: Vec3, sun: Vec3, half: f32, res: u32, behind: f32, depth: f32) -> Mat4 {
    let up = if sun.z.abs() > 0.999 { Vec3::Y } else { Vec3::Z };
    let turn = Mat4::look_at_rh(sun, Vec3::ZERO, up);
    let step = 2.0 * half / res as f32;
    let mut c = turn.transform_vector3(center);
    c.x = (c.x / step).round() * step;
    c.y = (c.y / step).round() * step;
    let center = turn.inverse().transform_vector3(c);
    Mat4::orthographic_rh(-half, half, -half, half, 1.0, depth) * Mat4::look_at_rh(center + sun * behind, center, up)
}

/// Sun views for a set with far shadows: the sharp one follows the camera, the rest go further.
pub fn sun_views(eye: Vec3, target: Vec3, sun: Vec3, reach: f32, res: u32, wide: &mut WideUniform) -> Vec<ShadowView> {
    let look = (target - eye).normalize_or(Vec3::Y);
    let flat = Vec3::new(look.x, look.y, 0.0).normalize_or(Vec3::Y);
    let near = eye + look * (target - eye).length().clamp(7.0, 13.0);
    let view = |view_proj: Mat4, target, texel| ShadowView {
        view_proj,
        frustum: Frustum::new(&view_proj, true),
        target,
        skip: None,
        around: None,
        texel,
    };
    let mut out = vec![view(sun_box(near, sun, SHARP, res, 26.0, 56.0), Target::Sharp, 0.0)];
    let halves = [(reach * 0.28).clamp(32.0, 70.0), reach.max(40.0)];
    for (i, half) in halves.into_iter().enumerate() {
        // Most of the map lies ahead of the camera, where it is seen.
        let c = Vec3::new(eye.x, eye.y, target.z.min(eye.z).max(eye.z - 30.0)) + flat * half * 0.72;
        let vp = sun_box(c, sun, half, res, half * 1.2 + 40.0, half * 2.6 + 90.0);
        let texel = 2.0 * half / res as f32;
        wide.cascades[i] = vp.to_cols_array_2d();
        wide.texel[i] = texel;
        out.push(view(vp, Target::Cascade(i), texel));
    }
    wide.info[2] = 1.0;
    out
}

/// 1 well inside the cut distance, 0 at it: whatever takes the place of a lamp enters unseen.
fn fade(d: f32, cut: Option<f32>) -> f32 {
    cut.map_or(1.0, |c| {
        let u = ((c - d) / (c * 0.3).max(0.01)).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    })
}

/// Pick the lamps this view needs, nearest to the action first, and the shadow maps they ask for.
pub fn lamp_views(mut lamps: Vec<Lamp>, eye: Vec3, target: Vec3, seen: &Frustum, wide: &mut WideUniform) -> Vec<ShadowView> {
    let near = eye + (target - eye).normalize_or(Vec3::Y) * (target - eye).length().min(8.0);
    lamps.retain(|l| l.energy > 1e-4 && l.range > 0.01 && seen.sees((l.pos, l.range)));
    let mut lamps: Vec<(f32, Lamp)> = lamps.into_iter().map(|l| (l.pos.distance(near), l)).collect();
    lamps.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.owner.cmp(&b.1.owner)));
    let cut = |k: usize| lamps.get(k).map(|l| l.0);
    let (last, halo_cut) = (cut(LAMPS), cut(HALOS));
    let shadow_cut = lamps.iter().filter(|l| l.1.shadows).nth(LAMP_SLOTS).map(|l| l.0);
    let mut out = Vec::new();
    let mut slots = 0;
    for (i, (d, l)) in lamps.iter().take(LAMPS).enumerate() {
        let mut extra = [-1.0, 0.0, if i < HALOS { fade(*d, halo_cut) } else { 0.0 }, 0.0];
        if l.shadows && slots < LAMP_SLOTS {
            (extra[0], extra[1]) = (slots as f32, fade(*d, shadow_cut));
            for face in 0..6 {
                let view_proj = cube_face(l.pos, l.range, face);
                out.push(ShadowView {
                    view_proj,
                    frustum: Frustum::new(&view_proj, false),
                    target: Target::Lamp { slot: slots, face },
                    skip: Some(l.owner),
                    around: Some((l.pos, l.range)),
                    texel: 0.0,
                });
            }
            slots += 1;
        }
        wide.lamps[i] = LampGpu {
            pos_range: l.pos.extend(l.range).to_array(),
            color_energy: [l.color[0], l.color[1], l.color[2], l.energy * fade(*d, last)],
            extra,
        };
    }
    wide.info[0] = lamps.len().min(LAMPS) as f32;
    wide.info[1] = lamps.len().min(HALOS) as f32;
    out
}

/// Faces in the order and orientation the GPU expects: +X -X +Y -Y +Z -Z.
fn cube_face(at: Vec3, range: f32, face: usize) -> Mat4 {
    let (dir, up) = [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::Z),
        (Vec3::Z, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y),
    ][face];
    Mat4::perspective_lh(std::f32::consts::FRAC_PI_2, 1.0, LAMP_NEAR, range.max(LAMP_NEAR * 2.0)) * Mat4::look_to_lh(at, dir, up)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lamp(i: usize, x: f32) -> Lamp {
        Lamp { pos: Vec3::new(x, 0.0, 3.0), range: 9.0, color: [1.0; 3], energy: 2.0, shadows: true, owner: (0, i) }
    }

    fn everything() -> Frustum {
        Frustum::new(&Mat4::orthographic_rh(-1e4, 1e4, -1e4, 1e4, -1e4, 1e4), false)
    }

    #[test]
    fn walking_down_a_street_never_switches_a_shadow_abruptly() {
        let street: Vec<Lamp> = (0..60).map(|i| lamp(i, i as f32 * 8.0)).collect();
        // Largest change of any lamp when the camera advances by `pace` metres.
        let jump = |pace: f32| {
            let mut before: Option<Vec<(f32, f32)>> = None;
            let mut most = 0.0f32;
            for step in 0..(360.0 / pace) as usize {
                let eye = Vec3::new(20.0 + step as f32 * pace, -6.0, 2.0);
                let mut w = WideUniform::default();
                let views = lamp_views(street.clone(), eye, eye + Vec3::X * 5.0, &everything(), &mut w);
                assert_eq!(views.len(), LAMP_SLOTS * 6);
                let mut now = vec![(0.0, 0.0); 60];
                for l in &w.lamps[..60] {
                    now[(l.pos_range[0] / 8.0).round() as usize] = (l.extra[1], l.extra[2]);
                }
                for (n, b) in now.iter().zip(before.iter().flatten()) {
                    most = most.max((n.0 - b.0).abs()).max((n.1 - b.1).abs());
                }
                before = Some(now);
            }
            most
        };
        // A sudden switch would stay as large however slowly the camera moves.
        let (fast, slow) = (jump(0.4), jump(0.05));
        assert!(fast < 0.2 && slow < fast / 6.0, "{fast} {slow}");
    }

    #[test]
    fn cube_faces_cover_every_direction_once() {
        for i in 0..300 {
            let h = |k| crate::models::hash01(4, i, k) * 2.0 - 1.0;
            let d = Vec3::new(h(0), h(1), h(2)).normalize_or(Vec3::X) * 3.0;
            let hit: Vec<usize> = (0..6)
                .filter(|&f| {
                    let q = cube_face(Vec3::ONE, 9.0, f) * (Vec3::ONE + d).extend(1.0);
                    q.w > 0.0 && q.x.abs() <= q.w && q.y.abs() <= q.w && (0.0..=q.w).contains(&q.z)
                })
                .collect();
            let axis = crate::batch::main_axis(d);
            assert_eq!(hit, [axis * 2 + usize::from(d[axis] < 0.0)]);
        }
    }

    #[test]
    fn sun_views_hold_what_the_camera_looks_at_and_move_by_whole_texels() {
        let sun = Vec3::new(-0.4, -0.5, 0.7).normalize();
        let (a, b) = (Vec3::new(120.0, -300.0, 3.0), Vec3::new(120.0, -290.0, 1.0));
        let mut w = WideUniform::default();
        let views = sun_views(a, b, sun, 150.0, 4096, &mut w);
        let inside = |v: &ShadowView, p: Vec3| v.view_proj.project_point3(p).abs().max_element() < 1.0;
        assert!(views.iter().all(|v| inside(v, b)));
        assert!(inside(&views[2], b + Vec3::Y * 140.0));
        let moved = sun_views(a + Vec3::X * 0.37, b + Vec3::X * 0.37, sun, 150.0, 4096, &mut w);
        for (v, m) in views.iter().zip(&moved) {
            let shift = (v.view_proj.project_point3(b) - m.view_proj.project_point3(b)) * 2048.0;
            assert!((shift.x - shift.x.round()).abs() < 0.06 && (shift.y - shift.y.round()).abs() < 0.06, "{shift}");
        }
    }
}
