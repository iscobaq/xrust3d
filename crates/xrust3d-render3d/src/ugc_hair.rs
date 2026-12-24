//! xRust3D V40 Authentic Roblox UGC Anime Hair System.
//!
//! Models every hairstyle using the Blender Roblox UGC Anime Hair workflow:
//! - Bulletproof fitted beanie scalp liner (`r = 0.296` across the beveled head cylinder corner
//!   `z = 0.42..0.58`) + outward-clearing Bezier bang arches (`y = -0.31..-0.35` above `z = 0.56`)
//!   so ZERO forehead skin ever clips through the hairline!
//! - Full-bodied, lush sharp-creased kite/chevron V-blade ribbons (`ugc_hair_blade`, width 0.072–0.102,
//!   thickness 0.022–0.030) with razor edges, light-catching central spine, and tapered feathered tips!
//! - Dedicated `512x512` silky painted Roblox UGC hair-strand textures (`acad_hair:*`) mapped cleanly
//!   `U = across blade` and `V = root -> tip` with subtle silky fibers, halo shine band, and Ryu's
//!   seamless jet-black-crown-to-ruby-crimson gradient!
//! - True continuous 3-strand Lissajous interwoven helical side-braid for Sora (zero floating beads!)
//!   and curved S-hook curl ribbons for `curly_blonde` (zero spheres/marbles!).

use crate::cast::{BoneId, MeshPiece};
use crate::materials::{surface, MaterialSpec};
use crate::mesh::{beveled_box, cylinder, trs_deg, uv_sphere, CpuMesh, Vertex};
use glam::{Mat4, Vec3};
use std::f32::consts::{PI, TAU};
use std::path::PathBuf;

/// Build a lush, sharp-creased Blender-style Roblox UGC anime hair V-blade along a cubic Bezier spine.
///
/// Cross-section has 6 crisp points around a folded kite/chevron profile with razor side edges,
/// a softly domed light-catching central ridge, and a cupped inner back that hugs the head cleanly.
pub fn ugc_hair_blade(
    ctrl: [[f32; 3]; 4],
    width: f32,
    thickness: f32,
    out_hint: [f32; 3],
    twist_rad: f32,
    tip_sharpness: f32,
) -> CpuMesh {
    let [a, b, c, d] = ctrl.map(Vec3::from);
    let hint = Vec3::from(out_hint).normalize_or_zero();
    let n_seg = 12usize;
    const M: usize = 6;

    const PROF: [(f32, f32, f32, f32, f32); M] = [
        (-1.00, -0.10, 0.00, -0.90, 0.30),
        (-0.50,  0.68, 0.25, -0.42, 0.90),
        ( 0.00,  1.00, 0.50,  0.00, 1.00),
        ( 0.50,  0.68, 0.75,  0.42, 0.90),
        ( 1.00, -0.10, 1.00,  0.90, 0.30),
        ( 0.00, -0.32, 0.50,  0.00, -1.00),
    ];

    let mut positions: Vec<Vec3> = Vec::with_capacity((n_seg + 1) * M);
    let mut normals: Vec<Vec3> = Vec::with_capacity((n_seg + 1) * M);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity((n_seg + 1) * M);

    let mut prev_w = Vec3::ZERO;
    for i in 0..=n_seg {
        let t = i as f32 / n_seg as f32;
        let u = 1.0 - t;
        let pos = a * (u * u * u)
            + b * (3.0 * u * u * t)
            + c * (3.0 * u * t * t)
            + d * (t * t * t);
        let mut tang = (b - a) * (3.0 * u * u) + (c - b) * (6.0 * u * t) + (d - c) * (3.0 * t * t);
        if tang.length_squared() < 1e-8 {
            tang = d - a;
        }
        let v_dir = tang.normalize_or_zero();

        let mut h_dir = hint - v_dir * hint.dot(v_dir);
        if h_dir.length_squared() < 1e-4 {
            let alt = if v_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
            h_dir = alt - v_dir * alt.dot(v_dir);
        }
        h_dir = h_dir.normalize_or_zero();
        let mut w_dir = h_dir.cross(v_dir).normalize_or_zero();
        if prev_w.length_squared() > 0.1 && w_dir.dot(prev_w) < 0.0 {
            w_dir = -w_dir;
            h_dir = v_dir.cross(w_dir).normalize_or_zero();
        }
        prev_w = w_dir;

        let ang = twist_rad * t;
        let (ca, sa) = (ang.cos(), ang.sin());
        let w1 = w_dir * ca + h_dir * sa;
        let h1 = h_dir * ca - w_dir * sa;

        // Lush broad anime body across root & mid (`t=0.05..0.60`), crisp feathered point at `t=1.0`!
        let root_swell = 0.68 + 0.38 * (t * PI * 0.85).sin().max(0.0).powf(0.42);
        let tip_taper = (1.0 - t.powf(tip_sharpness)).max(0.0).powf(0.76);
        let w_env = (root_swell * tip_taper).max(0.015);
        let d_env = (root_swell * (1.0 - t.powf(tip_sharpness * 0.94)).max(0.0).powf(0.84)).max(0.014);

        for &(pw, ph, pu, nw, nh) in &PROF {
            let off = w1 * (width * w_env * pw) + h1 * (thickness * d_env * ph);
            let nrm = (w1 * nw + h1 * nh).normalize_or_zero();
            positions.push(pos + off);
            normals.push(nrm);
            uvs.push([pu, t]);
        }
    }

    let mut m = CpuMesh::new();
    for idx in 0..positions.len() {
        let n = normals[idx];
        m.vertices.push(Vertex {
            pos: positions[idx].to_array(),
            normal: if n.length_squared() > 0.0001 { n.to_array() } else { [0.0, -1.0, 0.0] },
            uv: uvs[idx],
        });
    }
    for i in 1..=n_seg {
        for j in 0..M {
            let x = ((i - 1) * M + j) as u32;
            let y = ((i - 1) * M + (j + 1) % M) as u32;
            let xm = (i * M + j) as u32;
            let ym = (i * M + (j + 1) % M) as u32;
            m.indices.extend_from_slice(&[x, y, ym, x, ym, xm]);
        }
    }
    for j in 1..(M - 1) {
        m.indices.extend_from_slice(&[0, j as u32, (j + 1) as u32]);
        let base = (n_seg * M) as u32;
        m.indices.extend_from_slice(&[base, base + (j + 1) as u32, base + j as u32]);
    }
    m
}

/// True continuous 3-strand interwoven Lissajous helical braid (`phase_k = 2πk/3`)!
fn build_helical_3strand_braid(
    spine: [[f32; 3]; 4],
    braid_width: f32,
    braid_depth: f32,
    turns: f32,
) -> CpuMesh {
    let [a, b, c, d] = spine.map(Vec3::from);
    let n_seg = 42usize;
    const M: usize = 6;
    let mut combined = CpuMesh::new();

    for strand_k in 0..3 {
        let phase0 = strand_k as f32 * (TAU / 3.0);
        let mut pts = Vec::with_capacity(n_seg + 1);
        let mut fwd_dirs = Vec::with_capacity(n_seg + 1);

        for i in 0..=n_seg {
            let t = i as f32 / n_seg as f32;
            let u = 1.0 - t;
            let center = a * (u * u * u)
                + b * (3.0 * u * u * t)
                + c * (3.0 * u * t * t)
                + d * (t * t * t);
            let mut tang = (b - a) * (3.0 * u * u) + (c - b) * (6.0 * u * t) + (d - c) * (3.0 * t * t);
            if tang.length_squared() < 1e-8 {
                tang = d - a;
            }
            let v_dir = tang.normalize_or_zero();
            let fwd = (Vec3::NEG_Y - v_dir * Vec3::NEG_Y.dot(v_dir)).normalize_or_zero();
            let right = v_dir.cross(fwd).normalize_or_zero();

            let env = 1.0 - 0.40 * t.powf(1.2);
            let phi = turns * TAU * t + phase0;
            let ox = braid_width * env * phi.sin();
            let oy = braid_depth * env * (2.0 * phi).cos();
            pts.push(center + right * ox + fwd * oy);
            fwd_dirs.push(fwd);
        }

        let mut sm = CpuMesh::new();
        let rad_base = braid_width * 0.78;
        for i in 0..=n_seg {
            let t = i as f32 / n_seg as f32;
            let p = pts[i];
            let tang = if i == 0 {
                (pts[1] - pts[0]).normalize_or_zero()
            } else if i == n_seg {
                (pts[n_seg] - pts[n_seg - 1]).normalize_or_zero()
            } else {
                (pts[i + 1] - pts[i - 1]).normalize_or_zero()
            };
            let n1 = (fwd_dirs[i] - tang * fwd_dirs[i].dot(tang)).normalize_or_zero();
            let n2 = tang.cross(n1).normalize_or_zero();
            let env = (1.0 - 0.42 * t.powf(1.15)) * (0.76 + 0.24 * (t * PI).sin().max(0.0).powf(0.3));

            for j in 0..M {
                let frac = j as f32 / M as f32;
                let ang = TAU * frac;
                let off = n2 * (rad_base * env * 1.18 * ang.cos()) + n1 * (rad_base * env * 0.74 * ang.sin());
                sm.vertices.push(Vertex {
                    pos: (p + off).to_array(),
                    normal: off.normalize_or_zero().to_array(),
                    uv: [(frac * 2.0).min(2.0 - frac * 2.0), t],
                });
            }
        }
        for i in 1..=n_seg {
            for j in 0..M {
                let x = ((i - 1) * M + j) as u32;
                let y = ((i - 1) * M + (j + 1) % M) as u32;
                let xm = (i * M + j) as u32;
                let ym = (i * M + (j + 1) % M) as u32;
                sm.indices.extend_from_slice(&[x, y, ym, x, ym, xm]);
            }
        }
        combined.append_transformed(&sm, Mat4::IDENTITY);
    }
    combined
}

fn textured_hair_mat(tex_key: &str, tint_hex: &str, clearcoat: f32) -> MaterialSpec {
    MaterialSpec::textured(tint_hex, tex_key, 0.02, 0.44)
        .with_surface(surface::HAIR, 1.0, 0.0)
        .with_clearcoat(clearcoat)
}

fn push_merged_hair(out: &mut Vec<(BoneId, MeshPiece)>, bone: BoneId, items: Vec<(CpuMesh, MaterialSpec, Mat4)>) {
    let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
    for (mesh, mat, lm) in items {
        if let Some((_, ex)) = grouped.iter_mut().find(|(m, _)| {
            m.texture == mat.texture
                && m.surface == mat.surface
                && (m.base_color[0] - mat.base_color[0]).abs() < 1e-4
                && (m.base_color[1] - mat.base_color[1]).abs() < 1e-4
                && (m.base_color[2] - mat.base_color[2]).abs() < 1e-4
                && (m.roughness - mat.roughness).abs() < 1e-3
        }) {
            ex.append_transformed(&mesh, lm);
        } else {
            let mut m = CpuMesh::new();
            m.append_transformed(&mesh, lm);
            grouped.push((mat, m));
        }
    }
    for (mat, mesh) in grouped {
        out.push((bone, MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY }));
    }
}

/// Bulletproof fitted scalp beanie liner (`r = 0.294` across the beveled head top corner `z = 0.40..0.58`)
/// so ZERO forehead skin ever pokes through between layered bangs, while staying completely hidden
/// underneath the lush sculpted V-blade silhouette!
fn fitted_scalp_liner(mat: &MaterialSpec) -> Vec<(CpuMesh, MaterialSpec, Mat4)> {
    vec![
        // Upper crown band covering the beveled cylinder forehead corner (`r = 0.296`, `z = 0.415..0.555`)!
        (cylinder(0.296, 0.145, 24), mat.clone(), trs_deg([0.0, 0.008, 0.488], [0.0; 3], [1.0; 3])),
        // Smooth crown cap sealing top cleanly (`z = 0.50..0.605`)
        (uv_sphere(0.300, [1.01, 1.01, 0.42], 20, 10, false), mat.clone(), trs_deg([0.0, 0.008, 0.548], [0.0; 3], [1.0; 3])),
        // Back/occipital liner (`y > 0`, never enters face zone)
        (uv_sphere(0.292, [1.00, 0.96, 0.84], 18, 10, false), mat.clone(), trs_deg([0.0, 0.055, 0.340], [0.0; 3], [1.0; 3])),
    ]
}

/// Build any of the 9 authentic sculpted & textured Roblox UGC Anime hairstyles!
pub fn build_ugc_anime_hair(
    out: &mut Vec<(BoneId, MeshPiece)>,
    style: &str,
    needed_textures: &mut Vec<(String, PathBuf, bool)>,
) {
    let reg = |k: &str, nt: &mut Vec<(String, PathBuf, bool)>| -> String {
        let key = format!("acad_hair:{k}");
        nt.push((key.clone(), PathBuf::new(), false));
        key
    };

    match style {
        "swept_silver" => {
            let tk = reg("silver", needed_textures);
            build_mc_swept_silver(out, &tk);
        }
        "crimson_spiky" => {
            let tk_main = reg("ryu_black_red", needed_textures);
            let tk_blk = reg("ryu_black_spike", needed_textures);
            build_ryu_crimson_spiky(out, &tk_main, &tk_blk);
        }
        "blue_braid" => {
            let tk = reg("sky_blue", needed_textures);
            build_sora_blue_braid(out, &tk);
        }
        "long_wave_silver" => {
            let tk = reg("silver_long", needed_textures);
            build_long_silky_waves(out, &tk, -0.48);
        }
        "long_wave_purple" => {
            let tk = reg("purple", needed_textures);
            build_long_silky_waves(out, &tk, -0.44);
        }
        "messy_green" => {
            let tk = reg("emerald", needed_textures);
            build_messy_anime_boy(out, &tk, 0.05);
        }
        "bob_orange" => {
            let tk = reg("orange", needed_textures);
            build_sleek_shaggy_bob(out, &tk);
        }
        "curly_blonde" => {
            let tk = reg("blonde", needed_textures);
            build_curly_anime_tufts(out, &tk);
        }
        "ponytail_black" => {
            let tk = reg("jet_black", needed_textures);
            build_anime_ponytail(out, &tk);
        }
        _ => {
            let tk = reg("silver", needed_textures);
            build_mc_swept_silver(out, &tk);
        }
    }
}

/// MC (`swept_silver` — matches `0:00`, `0:03`, `0:16`, `0:17` reference!):
/// Lush, full-bodied pearl-silver swept anime hair with wide feathered overlapping bangs,
/// windswept lifted crown volume, pointed jaw sideburns, and crisp layered back feathers!
fn build_mc_swept_silver(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.24);
    let m_hi = textured_hair_mat(tex_key, "f7faff", 0.30);
    let m_sh = textured_hair_mat(tex_key, "e2eaf6", 0.16);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();
    let part = [0.095_f32, -0.02, 0.625];

    // 1) 13 Lush overlapping swept forehead bangs arching cleanly OUTSIDE the forehead corner!
    let bangs: [(f32, f32, f32, f32, f32); 13] = [
        // (mid_x, tip_x, tip_z, y_out, width)
        (-0.275, -0.310, 0.165, -0.265, 0.078),
        (-0.222, -0.262, 0.255, -0.312, 0.084),
        (-0.160, -0.206, 0.310, -0.332, 0.088),
        (-0.096, -0.145, 0.352, -0.340, 0.086),
        (-0.032, -0.086, 0.372, -0.344, 0.082),
        ( 0.025, -0.028, 0.338, -0.346, 0.066), // Center swept brow wisp!
        ( 0.078,  0.030, 0.378, -0.342, 0.078),
        ( 0.135,  0.115, 0.348, -0.336, 0.078),
        ( 0.195,  0.212, 0.295, -0.320, 0.082),
        ( 0.262,  0.298, 0.180, -0.265, 0.078),
        // Upper swept feather accent bangs overlapping cleanly above brow!
        (-0.175, -0.232, 0.325, -0.358, 0.062),
        (-0.048, -0.108, 0.382, -0.362, 0.064),
        ( 0.148,  0.178, 0.338, -0.354, 0.060),
    ];
    for (idx, &(mx, tx, tz, yo, w)) in bangs.iter().enumerate() {
        let lift = if idx >= 10 { 0.035 } else { 0.014 };
        let m = ugc_hair_blade(
            [
                [part[0] * 0.55 + mx * 0.30, part[1] - 0.02, part[2] + lift],
                [mx * 0.84, yo * 0.90, 0.618 + lift],
                [mx * 1.02, yo, 0.458],
                [tx, yo + 0.028, tz],
            ],
            w,
            0.025,
            [tx * 0.35, -1.0, 0.30],
            if tx < 0.0 { -0.15 } else { 0.15 },
            2.25,
        );
        head_items.push((m, if idx >= 10 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 2) Full inward-curving cheek sideburns (`left & right`)
    for side in [-1.0_f32, 1.0] {
        let m = ugc_hair_blade(
            [
                [side * 0.20, -0.02, 0.59],
                [side * 0.335, -0.12, 0.45],
                [side * 0.338, -0.19, 0.23],
                [side * 0.292, -0.22, 0.055],
            ],
            0.072,
            0.022,
            [side * 0.9, -0.45, 0.08],
            side * 0.12,
            2.2,
        );
        head_items.push((m, m_main.clone(), Mat4::IDENTITY));
    }

    // 3) 24 Wide shingled crown & nape feather blades (matches `0:00` top & `0:17` back!)
    for i in 0..24 {
        let frac = i as f32 / 23.0;
        let theta = (-120.0_f32 + frac * 240.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let sweep_x = -0.055;
        let drop_z = 0.015 + 0.055 * (i % 3) as f32 + if y < 0.0 { 0.06 } else { 0.0 };
        let r_mid = 0.334 + 0.016 * (i % 2) as f32;
        let m = ugc_hair_blade(
            [
                [part[0] * 0.40 + 0.05 * x, part[1] + 0.05 * y, 0.628],
                [r_mid * 0.88 * x + sweep_x * 0.3, r_mid * 0.88 * y + 0.02, 0.595],
                [r_mid * x + sweep_x * 0.6, r_mid * y + 0.03, 0.31],
                [(r_mid - 0.028) * x + sweep_x * 0.4, (r_mid - 0.015) * y + 0.04, drop_z],
            ],
            0.092,
            0.026,
            [x, y, 0.24],
            if i % 2 == 0 { 0.10 } else { -0.10 },
            2.35,
        );
        sec_items.push((m, if i % 3 == 0 { m_sh.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 4) 16 Lush lifted outer feathered layers sweeping cleanly around crown & sides (`0:00`, `0:16`, `0:17`!)
    for i in 0..16 {
        let frac = i as f32 / 15.0;
        let theta = (-126.0_f32 + frac * 252.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let flare = 0.388 + 0.036 * ((i * 5) % 3) as f32;
        let peak_z = 0.665 + 0.040 * (i % 3) as f32;
        let tip_z = 0.18 + 0.08 * (i % 3) as f32;
        let sw = -0.075;
        let m = ugc_hair_blade(
            [
                [part[0] * 0.50 + 0.05 * x, part[1] + 0.05 * y, 0.630],
                [0.26 * x + sw * 0.4, 0.24 * y, peak_z],
                [flare * x + sw * 0.8, flare * y + 0.02, 0.44 + 0.04 * (i % 2) as f32],
                [(flare + 0.025) * x + sw, (flare + 0.015) * y + 0.04, tip_z],
            ],
            0.078,
            0.024,
            [x, y, 0.58],
            if i % 2 == 0 { 0.18 } else { -0.18 },
            2.05,
        );
        sec_items.push((m, if i % 2 == 0 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 5) 6 Sweeping windswept crown plumes (`0:16` full anime top lift!)
    for i in 0..6 {
        let ang = (-60.0_f32 + i as f32 * 24.0).to_radians();
        let (sx, sy) = (ang.sin(), ang.cos());
        let m = ugc_hair_blade(
            [
                [part[0], part[1], 0.625],
                [part[0] - 0.11 + sx * 0.14, sy * 0.10 - 0.06, 0.705 + 0.028 * (i % 2) as f32],
                [part[0] - 0.26 + sx * 0.22, sy * 0.18 - 0.08, 0.680],
                [part[0] - 0.36 + sx * 0.26, sy * 0.22 - 0.04, 0.525 + 0.04 * (i % 2) as f32],
            ],
            0.068,
            0.021,
            [-0.25 + sx * 0.5, sy * 0.5, 0.90],
            -0.22,
            1.95,
        );
        head_items.push((m, m_hi.clone(), Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Ryu (`crimson_spiky` — matches `0:04`–`0:08` reference!):
/// Lush, full-bodied, messy spiky anime hair: deep jet-black tousled crown & upper spikes
/// flowing seamlessly into vibrant ruby-crimson layered bangs & jagged side spikes (zero thin spider strands!).
fn build_ryu_crimson_spiky(out: &mut Vec<(BoneId, MeshPiece)>, main_tex: &str, blk_tex: &str) {
    let m_red = textured_hair_mat(main_tex, "ffffff", 0.30);
    let m_blk = textured_hair_mat(blk_tex, "ffffff", 0.20);

    let mut head_items = fitted_scalp_liner(&m_blk);
    let mut sec_items = Vec::new();

    // 1) 13 Lush, full-bodied black-to-crimson forehead bangs framing his sharp eyes cleanly!
    let bangs: [(f32, f32, f32, f32, f32); 13] = [
        // (mid_x, tip_x, tip_z, y_out, width)
        (-0.285, -0.335, 0.175, -0.258, 0.082),
        (-0.232, -0.272, 0.270, -0.310, 0.086),
        (-0.172, -0.208, 0.332, -0.334, 0.086),
        (-0.112, -0.138, 0.322, -0.342, 0.078),
        (-0.055, -0.072, 0.362, -0.346, 0.080),
        ( 0.002, -0.015, 0.328, -0.348, 0.068),
        ( 0.058,  0.048, 0.365, -0.346, 0.078),
        ( 0.118,  0.145, 0.328, -0.342, 0.080),
        ( 0.180,  0.214, 0.336, -0.332, 0.084),
        ( 0.238,  0.282, 0.268, -0.308, 0.086),
        ( 0.288,  0.340, 0.175, -0.258, 0.082),
        // 2 Upper forehead layered crimson/black accent locks (full width, clean arch!)
        (-0.142, -0.182, 0.372, -0.362, 0.066),
        ( 0.135,  0.176, 0.370, -0.360, 0.066),
    ];
    for (idx, &(mx, tx, tz, yo, w)) in bangs.iter().enumerate() {
        let lift = if idx >= 11 { 0.038 } else { 0.014 };
        let m = ugc_hair_blade(
            [
                [mx * 0.22, -0.02, 0.630 + lift],
                [mx * 0.84, yo * 0.92, 0.620 + lift],
                [mx * 1.02, yo, 0.455],
                [tx, yo + 0.026, tz],
            ],
            w,
            0.026,
            [tx * 0.38, -1.0, 0.26],
            if tx < 0.0 { -0.18 } else { 0.18 },
            2.10,
        );
        head_items.push((m, m_red.clone(), Mat4::IDENTITY));
    }

    // 2) 24 Full-bodied shingled crown-to-nape blades (jet-black roots -> fiery crimson lower spikes!)
    for i in 0..24 {
        let frac = i as f32 / 23.0;
        let theta = (-118.0_f32 + frac * 236.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let drop_z = 0.005 + 0.055 * (i % 3) as f32;
        let r_mid = 0.340 + 0.016 * (i % 2) as f32;
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.628],
                [r_mid * 0.88 * x, r_mid * 0.88 * y + 0.01, 0.595],
                [r_mid * x, r_mid * y + 0.02, 0.30],
                [(r_mid + 0.015) * x, (r_mid + 0.025) * y + 0.03, drop_z],
            ],
            0.094,
            0.027,
            [x, y, 0.22],
            if i % 2 == 0 { 0.14 } else { -0.14 },
            2.15,
        );
        sec_items.push((m, m_red.clone(), Mat4::IDENTITY));
    }

    // 3) 20 Bold spiky anime silhouette spikes fanning dynamically around upper crown & sides!
    //    Upper crown spikes are glossy jet-black (`m_blk`) overlapping the ruby-crimson flare (`m_red`)!
    for i in 0..20 {
        let frac = i as f32 / 19.0;
        let theta = (-142.0_f32 + frac * 284.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let h_hash = ((i * 37 + 7) % 10) as f32 / 10.0;
        let flare = 0.405 + h_hash * 0.075;
        let apex_z = 0.675 + h_hash * 0.075;
        let tip_z = 0.26 + (1.0 - h_hash) * 0.24;
        let is_top_blk = i % 2 == 0;
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.628],
                [0.25 * x, 0.24 * y, apex_z],
                [flare * 0.90 * x, flare * 0.88 * y, (apex_z + tip_z) * 0.54],
                [flare * x, flare * y, tip_z],
            ],
            if is_top_blk { 0.076 } else { 0.084 },
            0.024,
            [x, y, 0.68],
            if i % 2 == 0 { 0.22 } else { -0.22 },
            1.85,
        );
        let mat = if is_top_blk { m_blk.clone() } else { m_red.clone() };
        if y < -0.18 {
            head_items.push((m, mat, Mat4::IDENTITY));
        } else {
            sec_items.push((m, mat, Mat4::IDENTITY));
        }
    }

    // 4) 6 Tousled jet-black spiky top crown tufts (`0:06-0:08` wild dark top silhouette!)
    for i in 0..6 {
        let a = (-100.0_f32 + i as f32 * 40.0).to_radians();
        let (sx, sy) = (a.sin(), a.cos());
        let m = ugc_hair_blade(
            [
                [0.0, 0.0, 0.625],
                [sx * 0.16, sy * 0.14 - 0.04, 0.735 + 0.03 * (i % 2) as f32],
                [sx * 0.30, sy * 0.26 - 0.06, 0.705],
                [sx * 0.40, sy * 0.34 - 0.06, 0.560 + 0.04 * (i % 2) as f32],
            ],
            0.074,
            0.022,
            [sx, sy, 0.90],
            if i % 2 == 0 { 0.20 } else { -0.20 },
            1.85,
        );
        head_items.push((m, m_blk.clone(), Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Sora (`blue_braid` — matches `0:12`–`0:15` reference!):
/// Lush silky baby-sky-blue anime hair, full arched forehead bangs (ZERO skin clipping!),
/// thick continuous 3-strand interwoven side-braid draping over her left chest, and 6-point snowflake clip!
fn build_sora_blue_braid(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.28);
    let m_hi = textured_hair_mat(tex_key, "f5fcff", 0.34);
    let m_sh = textured_hair_mat(tex_key, "def0ff", 0.20);
    let m_band = MaterialSpec::cloth("141d38");
    let m_snow = MaterialSpec::solid("f7fcff", 0.14, 0.20).with_clearcoat(0.65);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();
    let part = [-0.035_f32, -0.02, 0.628];

    // 1) 14 Lush silky sky-blue curved forehead bangs + cheek-framing hime locks (clear eyes & ZERO poke!)
    let bangs: [(f32, f32, f32, f32, f32); 14] = [
        (-0.285, -0.295, -0.055, -0.252, 0.084), // Full left hime cheek lock
        (-0.242, -0.264,  0.175, -0.305, 0.078),
        (-0.188, -0.212,  0.310, -0.330, 0.074),
        (-0.130, -0.148,  0.362, -0.340, 0.070),
        (-0.072, -0.088,  0.386, -0.344, 0.068),
        (-0.018, -0.032,  0.348, -0.348, 0.054), // Delicate center eyebrow wisp
        ( 0.035,  0.030,  0.388, -0.346, 0.066),
        ( 0.092,  0.106,  0.368, -0.342, 0.070),
        ( 0.150,  0.172,  0.338, -0.334, 0.074),
        ( 0.212,  0.238,  0.235, -0.312, 0.078),
        ( 0.278,  0.290, -0.035, -0.252, 0.084), // Full right hime cheek lock
        // Silky upper feather accents!
        (-0.158, -0.188,  0.365, -0.356, 0.056),
        (-0.038, -0.055,  0.390, -0.358, 0.052),
        ( 0.128,  0.156,  0.362, -0.354, 0.056),
    ];
    for (idx, &(mx, tx, tz, yo, w)) in bangs.iter().enumerate() {
        let lift = if idx >= 11 { 0.026 } else { 0.010 };
        let m = ugc_hair_blade(
            [
                [part[0] * 0.45 + mx * 0.30, part[1] - 0.02, part[2] + lift],
                [mx * 0.85, yo * 0.92, 0.614 + lift],
                [mx * 1.02, yo, 0.435],
                [tx, yo + 0.024, tz],
            ],
            w,
            0.023,
            [tx * 0.30, -1.0, 0.22],
            if tx < 0.0 { -0.08 } else { 0.08 },
            2.35,
        );
        head_items.push((m, if idx >= 11 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 2) 28 Lush silky cascading long back & side V-blades draping past shoulders!
    for i in 0..28 {
        let frac = i as f32 / 27.0;
        let theta = (-116.0_f32 + frac * 232.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let is_outer = i % 2 == 1;
        let r_mid = if is_outer { 0.362 } else { 0.332 };
        let r_bot = if is_outer { 0.425 } else { 0.382 };
        let z_end = if is_outer { -0.36 - 0.10 * y.max(0.0) } else { -0.54 - 0.08 * y.max(0.0) };
        let wave = 0.030 * (i as f32 * 1.4).sin();
        let m = ugc_hair_blade(
            [
                [part[0] * 0.35 + 0.05 * x, part[1] + 0.05 * y, 0.630],
                [r_mid * 0.88 * x, r_mid * 0.88 * y + 0.01, 0.585],
                [r_mid * x + wave, r_mid * y + 0.04, 0.14],
                [r_bot * x - wave, r_bot * y + 0.08, z_end],
            ],
            if is_outer { 0.092 } else { 0.102 },
            0.025,
            [x, y, 0.12],
            if i % 2 == 0 { 0.09 } else { -0.09 },
            2.40,
        );
        sec_items.push((m, if is_outer { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 3) TRUE CONTINUOUS 3-STRAND INTERWOVEN HELICAL SIDE-BRAID draping gracefully over left chest!
    let braid_spine = [
        [0.275, -0.08,  0.22],
        [0.310, -0.26,  0.01],
        [0.275, -0.35, -0.24],
        [0.245, -0.36, -0.47],
    ];
    let braid_mesh = build_helical_3strand_braid(braid_spine, 0.052, 0.028, 3.6);
    sec_items.push((braid_mesh, m_main.clone(), Mat4::IDENTITY));

    // Midnight-navy hairband + cute ribbon tails + feathered sky-blue tassel blades!
    sec_items.push((cylinder(0.046, 0.032, 14), m_band.clone(), trs_deg([0.245, -0.36, -0.475], [6.0, -8.0, 0.0], [1.0; 3])));
    for side in [-1.0_f32, 1.0] {
        sec_items.push((
            beveled_box([0.028, 0.012, 0.090], 0.002, 1.0),
            m_band.clone(),
            trs_deg([0.245 + side * 0.025, -0.378, -0.520], [14.0, side * 18.0, 0.0], [1.0; 3]),
        ));
    }
    for k in 0..5 {
        let a = (k as f32 / 5.0) * TAU + 0.4;
        let (dx, dy) = (a.cos() * 0.042, a.sin() * 0.032);
        let tassel = ugc_hair_blade(
            [
                [0.245, -0.36, -0.47],
                [0.245 + dx * 0.8, -0.36 + dy * 0.8, -0.52],
                [0.245 + dx * 1.18, -0.36 + dy * 1.18, -0.59],
                [0.245 + dx * 0.42, -0.36 + dy * 0.42, -0.68],
            ],
            0.038,
            0.013,
            [dx, -1.0, 0.0],
            0.12,
            2.15,
        );
        sec_items.push((tassel, m_hi.clone(), Mat4::IDENTITY));
    }

    // 4) Delicate 6-point white/ice-blue snowflake hairclip nestled flush on right temple bangs (`0:13-0:15`!)
    let clip_xf = trs_deg([-0.312, -0.235, 0.308], [12.0, -48.0, 22.0], [1.0; 3]);
    for k in 0..3 {
        let rot_z = k as f32 * 60.0;
        head_items.push((
            beveled_box([0.132, 0.016, 0.014], 0.002, 1.0),
            m_snow.clone(),
            clip_xf * trs_deg([0.0; 3], [0.0, rot_z, 0.0], [1.0; 3]),
        ));
    }
    head_items.push((uv_sphere(0.022, [1.0, 0.45, 1.0], 10, 8, false), m_snow, clip_xf));

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Long Silky Wavy Anime Hair (`long_wave_silver`, `long_wave_purple` — matches `0:05`, `0:12`, `0:17`!)
fn build_long_silky_waves(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str, length_z: f32) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.26);
    let m_hi = textured_hair_mat(tex_key, "f7f4ff", 0.32);
    let m_sh = textured_hair_mat(tex_key, "ddd6ee", 0.18);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();

    // 12 Full silky center-parted curtain bangs (zero forehead clipping!)
    let bangs: [(f32, f32, f32, f32, f32); 12] = [
        (-0.285, -0.310, -0.14, -0.248, 0.084),
        (-0.232, -0.266,  0.14, -0.304, 0.078),
        (-0.172, -0.204,  0.26, -0.330, 0.078),
        (-0.106, -0.136,  0.31, -0.340, 0.076),
        (-0.046, -0.076,  0.34, -0.344, 0.072),
        ( 0.046,  0.076,  0.34, -0.344, 0.072),
        ( 0.106,  0.136,  0.31, -0.340, 0.076),
        ( 0.172,  0.204,  0.26, -0.330, 0.078),
        ( 0.232,  0.266,  0.14, -0.304, 0.078),
        ( 0.285,  0.310, -0.14, -0.248, 0.084),
        (-0.018, -0.042,  0.32, -0.354, 0.052),
        ( 0.018,  0.042,  0.32, -0.354, 0.052),
    ];
    for (idx, &(mx, tx, tz, yo, w)) in bangs.iter().enumerate() {
        let lift = if idx >= 10 { 0.022 } else { 0.010 };
        let m = ugc_hair_blade(
            [
                [mx * 0.22, -0.02, 0.628 + lift],
                [mx * 0.85, yo * 0.92, 0.614 + lift],
                [mx * 1.02, yo, 0.425],
                [tx, yo + 0.024, tz],
            ],
            w,
            0.023,
            [tx * 0.35, -1.0, 0.22],
            if tx < 0.0 { -0.09 } else { 0.09 },
            2.35,
        );
        head_items.push((m, if idx >= 10 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 28 Lush flowing layered wavy back & side V-blades cascading below shoulders!
    for i in 0..28 {
        let frac = i as f32 / 27.0;
        let theta = (-116.0_f32 + frac * 232.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let is_outer = i % 2 == 1;
        let r_mid = if is_outer { 0.362 } else { 0.332 };
        let r_end = if is_outer { 0.430 } else { 0.386 };
        let wave = 0.044 * (i as f32 * 1.5).sin();
        let z_end = length_z + if is_outer { 0.11 } else { 0.0 } + 0.05 * (i % 3) as f32;
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.630],
                [r_mid * 0.88 * x, r_mid * 0.88 * y + 0.01, 0.585],
                [r_mid * x + wave, r_mid * y + 0.04, 0.14],
                [r_end * x - wave, r_end * y + 0.09, z_end],
            ],
            if is_outer { 0.094 } else { 0.104 },
            0.025,
            [x, y, 0.12],
            if i % 2 == 0 { 0.12 } else { -0.12 },
            2.35,
        );
        sec_items.push((m, if is_outer { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Tousled Full-Bodied Anime Boy Hair (`messy_green` — matches `0:05`, `0:17` GreenBoy!)
fn build_messy_anime_boy(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str, sweep: f32) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.22);
    let m_hi = textured_hair_mat(tex_key, "eefff7", 0.28);
    let m_sh = textured_hair_mat(tex_key, "d2ede0", 0.16);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();

    // 12 Full staggered forehead bangs clearing the forehead corner cleanly!
    for i in 0..12 {
        let frac = i as f32 / 11.0;
        let mx = -0.265 + frac * 0.530;
        let tx = mx + sweep + if i % 2 == 0 { -0.026 } else { 0.028 };
        let tz = 0.265 + 0.068 * ((i * 3) % 4) as f32 / 3.0 - 0.06 * mx.abs();
        let yo = -0.340 + 0.068 * (mx / 0.28).powi(2);
        let m = ugc_hair_blade(
            [
                [mx * 0.26, -0.02, 0.628],
                [mx * 0.84, yo * 0.92, 0.615],
                [mx * 1.02, yo, 0.455],
                [tx, yo + 0.024, tz],
            ],
            0.080,
            0.024,
            [tx * 0.38, -1.0, 0.26],
            if i % 2 == 0 { -0.15 } else { 0.15 },
            2.15,
        );
        head_items.push((m, if i % 3 == 1 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 24 Full shingled back/side + 16 tousled outer silhouette tufts
    for i in 0..24 {
        let theta = (-118.0_f32 + (i as f32 / 23.0) * 236.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let drop_z = 0.03 + 0.05 * (i % 3) as f32;
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.628],
                [0.30 * x, 0.30 * y + 0.01, 0.592],
                [0.340 * x, 0.340 * y + 0.02, 0.30],
                [0.328 * x, 0.335 * y + 0.03, drop_z],
            ],
            0.090,
            0.025,
            [x, y, 0.22],
            if i % 2 == 0 { 0.12 } else { -0.12 },
            2.25,
        );
        sec_items.push((m, m_main.clone(), Mat4::IDENTITY));
    }
    for i in 0..16 {
        let theta = (-132.0_f32 + (i as f32 / 15.0) * 264.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let flare = 0.392 + 0.044 * (i % 3) as f32;
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.628],
                [0.25 * x, 0.24 * y, 0.680 + 0.032 * (i % 2) as f32],
                [flare * 0.92 * x, flare * 0.90 * y, 0.44],
                [flare * x, flare * y, 0.20 + 0.09 * (i % 3) as f32],
            ],
            0.078,
            0.023,
            [x, y, 0.65],
            if i % 2 == 0 { 0.18 } else { -0.18 },
            1.95,
        );
        sec_items.push((m, if i % 2 == 0 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Glossy Copper-Orange Shaggy Anime Bob (`bob_orange` — matches `0:12` OrangeBoy!)
fn build_sleek_shaggy_bob(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.30);
    let m_hi = textured_hair_mat(tex_key, "fff7ec", 0.36);
    let m_sh = textured_hair_mat(tex_key, "ebd8c6", 0.18);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();

    // 12 Full glossy straight-feathered bangs (clearing forehead corner cleanly!)
    for i in 0..12 {
        let frac = i as f32 / 11.0;
        let bx = -0.255 + frac * 0.510;
        let yo = -0.338 + 0.062 * (bx / 0.27).powi(2);
        let tz = 0.278 + 0.030 * (i % 2) as f32 - 0.05 * bx.abs();
        let m = ugc_hair_blade(
            [
                [bx * 0.28, -0.02, 0.628],
                [bx * 0.86, yo * 0.92, 0.614],
                [bx * 1.02, yo, 0.440],
                [bx * 0.99, yo + 0.022, tz],
            ],
            0.076,
            0.023,
            [bx * 0.25, -1.0, 0.20],
            0.04,
            2.40,
        );
        head_items.push((m, if i % 3 == 1 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 26 Glossy curved-inward anime bob blades hugging jawline cleanly!
    for i in 0..26 {
        let theta = (-118.0_f32 + (i as f32 / 25.0) * 236.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let is_outer = i % 2 == 1;
        let r_mid = if is_outer { 0.362 } else { 0.334 };
        let m = ugc_hair_blade(
            [
                [0.05 * x, 0.05 * y, 0.628],
                [r_mid * 0.90 * x, r_mid * 0.90 * y + 0.01, 0.585],
                [r_mid * x, r_mid * y + 0.02, 0.24],
                [(r_mid - 0.048) * x, (r_mid - 0.03) * y + 0.02, -0.04 + 0.04 * (i % 2) as f32],
            ],
            0.092,
            0.025,
            [x, y, 0.16],
            0.05,
            2.45,
        );
        sec_items.push((m, if is_outer { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Stylized Golden-Blonde Anime Curly Hair (`curly_blonde` — matches `0:12` BlondeBoy, ZERO marbles!)
fn build_curly_anime_tufts(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.26);
    let m_hi = textured_hair_mat(tex_key, "fffceb", 0.32);
    let m_sh = textured_hair_mat(tex_key, "efe0bb", 0.18);

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();

    for ring in 0..3 {
        let count = match ring { 0 => 18, 1 => 16, _ => 10 };
        let z0 = match ring { 0 => 0.49, 1 => 0.58, _ => 0.625 };
        let rad = match ring { 0 => 0.326, 1 => 0.295, _ => 0.165 };
        for i in 0..count {
            let frac = i as f32 / count as f32;
            let theta = frac * TAU + ring as f32 * 0.38;
            let (x, y) = (theta.sin(), theta.cos());
            let front_lift = if ring == 0 && y < -0.35 { 0.13 * (-y - 0.35) } else { 0.0 };
            let curl_dir = if i % 2 == 0 { 1.0_f32 } else { -1.0 };
            let tx = -y * curl_dir;
            let ty = x * curl_dir;
            let drop = if ring == 0 { 0.20 - front_lift * 0.6 } else if ring == 1 { 0.16 } else { 0.10 };
            let m = ugc_hair_blade(
                [
                    [x * (rad * 0.72), y * (rad * 0.72), z0 + 0.05 + front_lift],
                    [x * (rad + 0.048) + tx * 0.080, y * (rad + 0.048) + ty * 0.080, z0 + 0.07 + front_lift],
                    [x * (rad + 0.072) - tx * 0.058, y * (rad + 0.072) - ty * 0.058, z0 - drop * 0.45 + front_lift],
                    [x * (rad + 0.018) + tx * 0.048, y * (rad + 0.018) + ty * 0.048, z0 - drop + front_lift],
                ],
                0.082,
                0.026,
                [x, y, 0.48],
                curl_dir * 0.85,
                2.05,
            );
            let mat = if (i + ring) % 2 == 0 { &m_hi } else { &m_main };
            if y < -0.25 {
                head_items.push((m, mat.clone(), Mat4::IDENTITY));
            } else {
                sec_items.push((m, mat.clone(), Mat4::IDENTITY));
            }
        }
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

/// Sleek Jet-Black Anime Ponytail (`ponytail_black` — matches `0:05`, `0:12` PlaidGirl!)
fn build_anime_ponytail(out: &mut Vec<(BoneId, MeshPiece)>, tex_key: &str) {
    let m_main = textured_hair_mat(tex_key, "ffffff", 0.34);
    let m_hi = textured_hair_mat(tex_key, "eaefff", 0.40);
    let m_sh = textured_hair_mat(tex_key, "ccd2e0", 0.24);
    let m_tie = MaterialSpec::cloth("dc2626");

    let mut head_items = fitted_scalp_liner(&m_sh);
    let mut sec_items = Vec::new();

    // 10 Lush side-parted jet-black forehead bangs (zero forehead clipping!)
    let bangs: [(f32, f32, f32, f32, f32); 10] = [
        (-0.275, -0.290,  0.04, -0.252, 0.080),
        (-0.215, -0.244,  0.22, -0.308, 0.078),
        (-0.148, -0.180,  0.28, -0.334, 0.078),
        (-0.080, -0.112,  0.32, -0.342, 0.074),
        (-0.015, -0.046,  0.34, -0.344, 0.070),
        ( 0.048,  0.032,  0.32, -0.342, 0.070),
        ( 0.115,  0.118,  0.33, -0.338, 0.074),
        ( 0.175,  0.198,  0.28, -0.328, 0.078),
        ( 0.228,  0.256,  0.20, -0.304, 0.078),
        ( 0.275,  0.290,  0.04, -0.252, 0.080),
    ];
    for (idx, &(mx, tx, tz, yo, w)) in bangs.iter().enumerate() {
        let m = ugc_hair_blade(
            [
                [mx * 0.25, -0.02, 0.628],
                [mx * 0.85, yo * 0.92, 0.614],
                [mx * 1.02, yo, 0.440],
                [tx, yo + 0.022, tz],
            ],
            w,
            0.023,
            [tx * 0.35, -1.0, 0.22],
            if tx < 0.0 { -0.08 } else { 0.08 },
            2.35,
        );
        head_items.push((m, if idx == 4 || idx == 5 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    // 18 Tight swept-up back blades converging smoothly into the high ponytail knot `[0, 0.32, 0.45]`!
    for i in 0..18 {
        let theta = (-105.0_f32 + (i as f32 / 17.0) * 210.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let m = ugc_hair_blade(
            [
                [0.25 * x, 0.24 * y, 0.16 + 0.26 * (1.0 - y.abs())],
                [0.32 * x, 0.32 * y, 0.38],
                [0.14 * x, 0.325, 0.46],
                [0.0, 0.33, 0.455],
            ],
            0.084,
            0.022,
            [x, y, 0.20],
            0.0,
            2.4,
        );
        head_items.push((m, m_main.clone(), Mat4::IDENTITY));
    }

    // Crimson hairband + 18 lush sweeping cascading ponytail V-blades routed to `BoneId::HairSec`!
    head_items.push((cylinder(0.074, 0.044, 16), m_tie, trs_deg([0.0, 0.33, 0.45], [62.0, 0.0, 0.0], [1.0; 3])));
    for i in 0..18 {
        let a = (i as f32 / 18.0) * TAU;
        let (dx, dz) = (a.cos(), a.sin());
        let spread = 0.095 + 0.055 * (i % 3) as f32;
        let m = ugc_hair_blade(
            [
                [dx * 0.028, 0.33, 0.45 + dz * 0.028],
                [dx * spread * 0.9, 0.54 + dz * 0.05, 0.51 + dz * 0.05],
                [dx * spread * 1.48, 0.59 + dz * 0.07, 0.04],
                [dx * spread * 1.18, 0.50 + dz * 0.06, -0.46 - 0.08 * (i % 2) as f32],
            ],
            0.084,
            0.023,
            [dx * 0.6, 1.0, 0.25],
            if i % 2 == 0 { 0.16 } else { -0.16 },
            2.20,
        );
        sec_items.push((m, if i % 3 == 0 { m_hi.clone() } else { m_main.clone() }, Mat4::IDENTITY));
    }

    push_merged_hair(out, BoneId::Head, head_items);
    push_merged_hair(out, BoneId::HairSec, sec_items);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ugc_hair_builds_non_empty_head_and_secondary_physics_meshes() {
        for style in [
            "swept_silver",
            "crimson_spiky",
            "blue_braid",
            "long_wave_silver",
            "long_wave_purple",
            "messy_green",
            "bob_orange",
            "curly_blonde",
            "ponytail_black",
        ] {
            let mut pieces = Vec::new();
            let mut needed = Vec::new();
            build_ugc_anime_hair(&mut pieces, style, &mut needed);
            assert!(pieces.iter().any(|(b, p)| *b == BoneId::Head && !p.mesh.vertices.is_empty()), "{style} missing Head hair");
            assert!(pieces.iter().any(|(b, p)| *b == BoneId::HairSec && !p.mesh.vertices.is_empty()), "{style} missing HairSec hair");
            assert!(needed.iter().any(|(k, _, _)| k.starts_with("acad_hair:")), "{style} missing painted acad_hair texture");
        }
    }
}
