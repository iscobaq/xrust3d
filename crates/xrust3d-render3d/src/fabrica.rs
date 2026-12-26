//! What the engine draws when a studio has no `cast/*.glb` heads or no `faces` folder of its own, so a fresh
//! download renders characters out of the box. Studio files always win over these.

use crate::mesh::{CpuMesh, RigHeadMeshes, Vertex};
use std::f32::consts::TAU;

/// Lathe outline of the head, from the chin up: radius, height, and the normal's outward and upward parts.
const OUTLINE: [[f32; 4]; 10] = [
    [0.001, 0.000, 0.000, -1.000],
    [0.185, 0.000, 0.132, -0.991],
    [0.242, 0.032, 0.734, -0.679],
    [0.270, 0.092, 0.960, -0.280],
    [0.275, 0.145, 1.000, -0.015],
    [0.275, 0.415, 1.000, 0.015],
    [0.270, 0.468, 0.960, 0.280],
    [0.242, 0.528, 0.734, 0.679],
    [0.185, 0.560, 0.132, 0.991],
    [0.001, 0.560, 0.000, 1.000],
];

/// A grid of `cols` x `rows` quads whose outside is the side the normals point to.
fn grid(cols: u32, rows: u32, at: impl Fn(u32, u32) -> Vertex) -> CpuMesh {
    let mut m = CpuMesh::new();
    for i in 0..=cols {
        for j in 0..=rows {
            m.vertices.push(at(i, j));
        }
    }
    for i in 0..cols {
        for j in 0..rows {
            let a = i * (rows + 1) + j;
            let b = a + rows + 1;
            m.indices.extend([a, b, b + 1, a, b + 1, a + 1]);
        }
    }
    m
}

/// Classic rounded head with its face decal, in head bone space (front is -Y).
pub fn head() -> RigHeadMeshes {
    let head_mesh = grid(36, 9, |i, j| {
        let ([r, z, out, up], (s, c)) = (OUTLINE[j as usize], (i as f32 / 36.0 * TAU).sin_cos());
        Vertex { pos: [r * s, -r * c, z], normal: [out * s, -out * c, up], uv: [i as f32 / 36.0, j as f32 / 9.0] }
    });
    let face_mesh = grid(32, 1, |i, j| {
        let (u, up) = (i as f32 / 32.0, j as f32);
        let (s, c) = ((u - 0.5) * TAU / 3.0).sin_cos();
        Vertex { pos: [0.279 * s, -0.279 * c, 0.0625 + 0.425 * up], normal: [s, -c, 0.0], uv: [u, 1.0 - up] }
    });
    RigHeadMeshes { head_mesh, head_color: [0.644, 0.680, 0.716, 1.0], face_mesh, blush_mesh: None }
}

/// A plain drawn face for a face name: the mood is read from its words (`happy`, `angry`, `eyes_closed`...).
pub fn face_svg(name: &str) -> String {
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    let closed = has(&["closed", "sleep", "peaceful", "tired", "serene", "laugh"]);
    let angry = has(&["angry", "fierce", "grumpy", "annoyed", "strict", "glare"]);
    let sad = has(&["sad", "cry", "worried", "fear", "sweat", "stressed", "dead"]);
    let wide = has(&["shock", "scream", "panic", "surprised", "jawdrop", "wtf"]);
    let happy = has(&["happy", "smile", "laugh", "excited", "cute", "proud", "wink", "sweet", "gremlin", "cool"]);
    let sly = has(&["smug", "smirk", "sly", "suspicious", "squint"]);

    let mut parts = String::new();
    for (x, side) in [(146.0_f32, -1.0_f32), (366.0, 1.0)] {
        // Brows: `slant` lowers the inner end (anger) or lifts it (worry).
        let slant = if angry { 26.0 } else if sad { -24.0 } else { 0.0 };
        let y = if wide { 88.0 } else { 116.0 };
        let (outer, inner) = (x + side * 58.0, x - side * 58.0);
        parts += &format!(r#"<path d="M{outer} {} Q{x} {} {inner} {}" class="line"/>"#, y - slant * 0.5, y - 12.0, y + slant * 0.5);
        parts += &if closed {
            format!(r#"<path d="M{} 208 Q{x} 250 {} 208" class="line"/>"#, x - 50.0, x + 50.0)
        } else {
            let tall = if wide { 72.0 } else if sly || angry { 40.0 } else { 58.0 };
            format!(
                r##"<ellipse cx="{x}" cy="206" rx="35" ry="{tall}" fill="#15181d"/><circle cx="{}" cy="{}" r="12" fill="#fff"/>"##,
                x + 11.0,
                206.0 - tall * 0.42
            )
        };
    }
    parts += if wide {
        r##"<ellipse cx="256" cy="378" rx="46" ry="58" fill="#5b1f28" stroke="#15181d" stroke-width="14"/>"##
    } else if happy {
        r##"<path d="M160 330 Q256 356 352 330 Q340 432 256 432 Q172 432 160 330Z" fill="#fff" stroke="#15181d" stroke-width="15" stroke-linejoin="round"/>"##
    } else if sad || angry {
        r#"<path d="M190 392 Q256 346 322 392" class="line"/>"#
    } else if sly {
        r#"<path d="M194 378 Q276 398 330 346" class="line"/>"#
    } else {
        r#"<path d="M200 372 H312" class="line"/>"#
    };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><style>.line{{fill:none;stroke:#15181d;stroke-width:15;stroke-linecap:round}}</style>{parts}</svg>"##
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn built_in_head_is_closed_and_faces_outwards() {
        let h = head();
        for m in [&h.head_mesh, &h.face_mesh] {
            for t in m.indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|k| &m.vertices[t[k] as usize]);
                let [pa, pb, pc] = [a, b, c].map(|v| Vec3::from(v.pos));
                let n = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                assert!((pb - pa).cross(pc - pa).dot(n) >= -1e-9);
            }
        }
        // The decal sits just in front of the head, looking at -Y, right side up.
        let front = h.face_mesh.vertices.iter().map(|v| v.pos[1]).fold(0.0, f32::min);
        assert!(front < -0.275 && front > -0.29);
        assert!(h.face_mesh.vertices.iter().all(|v| (v.uv[1] == 0.0) == (v.pos[2] > 0.3)));
    }

    #[test]
    fn moods_look_different() {
        let all = ["baam_classic_happy", "baam_angry_teeth", "baam_eyes_closed", "baam_shock_jawdrop", "baam_smug_side", "baam_serious_mute", "baam_ugc_worried_soft"].map(face_svg);
        for (i, a) in all.iter().enumerate() {
            assert!(all[i + 1..].iter().all(|b| a != b));
        }
    }
}
