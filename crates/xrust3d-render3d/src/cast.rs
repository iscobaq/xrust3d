use crate::anim::EvalActorPose;
use crate::materials::MaterialSpec;
use crate::mesh::{
    beveled_box, cylinder, digit_mesh, euler_xyz_deg, hair_lock, r6_uv_box, torus, trs_deg,
    uv_sphere, CpuMesh, RigHeadMeshes,
};
use crate::models::{anchor_surface, build_model};
use crate::physics::SecondaryPose;
use crate::rig::{FOREARM, THIGH, UPPER_ARM};
use glam::{Mat4, Vec3};
use xrust3d_core::motion::Models;
use xrust3d_core::plan::{ResolvedActor, Rig};
use std::collections::HashMap;
use std::path::Path;

/// A single static mesh piece attached to a specific bone (or animated sub-node) with a material.
#[derive(Clone, Debug)]
pub struct MeshPiece {
    pub mesh: CpuMesh,
    pub mat: MaterialSpec,
    pub local_mat: Mat4,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub enum BoneId {
    Root,
    Torso,
    Head,
    /// V38 spring-damped secondary hair locks & bangs (child of `Head`).
    HairSec,
    /// V38 spring-damped secondary scarf / collar / garment tail (child of `Torso`).
    ScarfSec,
    ArmL,
    ArmR,
    LegL,
    LegR,
    PalmL,
    PalmR,
    /// Below the elbow (articulated rig; follows the arm rigidly otherwise).
    ForearmL,
    ForearmR,
    /// Below the knee.
    ShinL,
    ShinR,
}

impl BoneId {
    pub fn from_name(s: &str) -> Self {
        match s {
            "torso" => Self::Torso,
            "head" => Self::Head,
            "hairSec" => Self::HairSec,
            "scarfSec" => Self::ScarfSec,
            "armL" => Self::ArmL,
            "armR" => Self::ArmR,
            "legL" => Self::LegL,
            "legR" => Self::LegR,
            "palmL" => Self::PalmL,
            "palmR" => Self::PalmR,
            "forearmL" => Self::ForearmL,
            "forearmR" => Self::ForearmR,
            "shinL" => Self::ShinL,
            "shinR" => Self::ShinR,
            _ => Self::Root,
        }
    }
}

/// Complete pure-Rust procedural R6 `ropa2d` actor definition ready for GPU upload & per-frame pose animation.
#[derive(Clone, Debug)]
pub struct BuiltActor {
    pub name: String,
    pub stage_origin: Vec3,
    pub base_loc: Vec3,
    pub base_yaw: f32,
    pub size: f32,
    pub window: Option<[u32; 2]>,
    pub pieces: Vec<(BoneId, MeshPiece)>,
    /// Optional swap for Yuna's burned arm -> clean arm at `burned_until` frame!
    pub arm_r_burn_swap: Option<(u32, MeshPiece, MeshPiece)>,
    /// Timed cosmetic attachments (`spiky_window`, `arm_bandage_window`, `arrow_window`, `wounds_window`, `chain_window`, `flour_window`, `soup_hair_window`, `finger_cut_window`)
    pub timed_pieces: Vec<(BoneId, Option<[u32; 2]>, MeshPiece)>,
    /// Optional dynamic 3D glowing chest star (`star_*` village cast).
    pub chest_star: Option<crate::star_village::ChestStarSpec>,
    /// Face decal mesh + timeline of `(frame, texture_key)` (always attached to `Head`).
    pub face_mesh: CpuMesh,
    pub face_keys: Vec<(u32, String)>,
    /// Optional neon wrist digit (rotates 0 -> 90 deg at `flip_at` for `8 -> ∞` reveal!).
    pub wrist_digit: Option<WristDigitAnim>,
    /// Optional held hand props (attached to `PalmL` or `PalmR`, with optional frame window).
    pub hand_props: Vec<(BoneId, Option<[u32; 2]>, Vec<MeshPiece>)>,
    /// Named 2D anchors (`name -> (bone, local_offset)`).
    pub anchors: HashMap<String, (BoneId, Vec3)>,
}

#[derive(Clone, Debug)]
pub struct WristDigitAnim {
    pub bone: BoneId,
    pub base_local: Mat4,
    pub piece: MeshPiece,
    pub flip_at: Option<u32>,
    pub crack_piece: Option<MeshPiece>,
    pub cracked_at: Option<u32>,
}

/// Map `isco_v2_*` face names to official Baam faces (matching `ropa2d.py:_ISCO_BAAM_MAP`).
fn map_isco_baam_face(name: &str) -> &str {
    match name {
        "isco_v2_smile" => "baam_classic_happy",
        "isco_v2_smug" => "baam_smug_side",
        "isco_v2_happy_laugh" => "baam_holding_laugh",
        "isco_v2_serious_glare" => "baam_serious_mute",
        "isco_v2_shock" => "baam_shock_jawdrop",
        "isco_v2_worried_sweat" => "baam_sweat_awkward",
        "isco_v2_eyes_closed" => "baam_eyes_closed",
        other => other,
    }
}

/// Map Baam face names to Anime UGC face suffix (matching `ropa2d.py:_FACE_EXPR_MAP`).
fn map_anime_expr(name: &str) -> &str {
    match name {
        "baam_smug_side" | "baam_ugc_sly_smirk" => "smug",
        "baam_classic_happy" | "baam_fem_warm_smile" | "baam_ugc_serene_smile" => "smile",
        "baam_holding_laugh" | "baam_fem_soft_laugh" => "laugh",
        "baam_serious_mute" | "baam_fem_serious_mute" | "baam_fem_strict_calm" => "serious",
        "baam_sweat_awkward" | "baam_ugc_worried_soft" => "worried",
        "baam_angry_teeth" => "angry",
        "baam_ugc_glare_fierce" | "diva_lashes_rage" => "fierce",
        "baam_shock_jawdrop" | "baam_fem_surprised_soft" | "diva_lashes_shock" => "shock",
        "baam_panic_scream" => "panic",
        "baam_crying_flood" => "cry",
        _ => "serious",
    }
}

fn hair_mat(hex: &str) -> MaterialSpec {
    MaterialSpec::hair(hex)
}

/// Merge multiple `(CpuMesh, MaterialSpec)` pieces by material key for minimal GPU draw calls!
fn push_merged_by_hex(out: &mut Vec<(BoneId, MeshPiece)>, bone: BoneId, items: Vec<(CpuMesh, MaterialSpec, Mat4)>) {
    let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
    for (mesh, mat, lm) in items {
        if let Some((_, existing)) = grouped.iter_mut().find(|(m, _)| {
            m.texture == mat.texture
                && m.is_decal == mat.is_decal
                && m.surface == mat.surface
                && (m.wetness - mat.wetness).abs() < 1e-3
                && (m.base_color[0] - mat.base_color[0]).abs() < 1e-4
                && (m.base_color[1] - mat.base_color[1]).abs() < 1e-4
                && (m.base_color[2] - mat.base_color[2]).abs() < 1e-4
                && (m.emissive[3] - mat.emissive[3]).abs() < 1e-3
                && (m.roughness - mat.roughness).abs() < 1e-3
                && (m.metallic - mat.metallic).abs() < 1e-3
        }) {
            existing.append_transformed(&mesh, lm);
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

/// Exact port of `ropa2d.py:hair_green_flame` (ISCO iconic emerald-lime flame hair + floating sparks!).
fn build_hair_green_flame(out: &mut Vec<(BoneId, MeshPiece)>) {
    let m_root = MaterialSpec::emissive("087a3d", 0.01, 0.44, 0.35);
    let m_em = MaterialSpec::emissive("0bc760", 0.01, 0.35, 0.90);
    let m_bright = MaterialSpec::emissive("2bff88", 0.01, 0.26, 1.75);
    let m_core = MaterialSpec::emissive("c8ff6e", 0.01, 0.20, 2.70);
    let m_spark = MaterialSpec::emissive("8effa8", 0.01, 0.18, 3.80);

    let mut items = Vec::new();
    items.push((uv_sphere(0.324, [1.02, 0.94, 0.73], 16, 12, false), m_root.clone(), trs_deg([0.0, 0.035, 0.485], [0.0; 3], [1.0; 3])));
    items.push((uv_sphere(0.294, [1.00, 0.82, 0.92], 16, 12, false), m_root.clone(), trs_deg([0.0, 0.112, 0.365], [0.0; 3], [1.0; 3])));

    // 1) Side & back rising flame locks
    let pal4 = [&m_root, &m_em, &m_em, &m_bright];
    for i in 0..18 {
        let theta = (-118.0_f32 + i as f32 * 13.8).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let wind = 0.08_f32;
        let swirl = if i % 2 == 0 { 0.13_f32 } else { -0.13 };
        let h_tip = 0.56 + 0.22 * (theta * 1.4).cos().abs() + if i % 2 == 0 { 0.07 } else { 0.0 };
        let m = hair_lock(
            [
                [0.22 * x, 0.22 * y, 0.46],
                [0.38 * x, 0.36 * y, 0.42],
                [0.44 * x + swirl * y + wind * 0.4, 0.40 * y - swirl * x, 0.52],
                [0.38 * x - swirl * 0.4 * y + wind, 0.38 * y + swirl * 0.4 * x, h_tip],
            ],
            0.092,
            0.054,
            [x, y, 0.35],
            if i % 2 == 1 { -0.32 } else { 0.32 },
        );
        items.push((m, pal4[i % 4].clone(), Mat4::IDENTITY));
    }

    // 2) Outer S-curve flame crown (16 tongues)
    for i in 0..16 {
        let theta = (i as f32 * (360.0 / 16.0) + 10.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let wind = 0.09_f32;
        let lean = 0.12 * (i as f32 * 2.1).sin();
        let top_z = 0.84 + 0.18 * (i as f32 * 1.9 + 0.5).sin().abs() + if y < 0.0 { 0.06 } else { 0.02 };
        let mat = if i % 2 == 0 { m_em.clone() } else { m_bright.clone() };
        let m = hair_lock(
            [
                [0.22 * x, 0.22 * y, 0.54],
                [0.35 * x + lean, 0.33 * y - lean * 0.4, 0.65],
                [0.22 * x - lean * 1.1 + wind * 0.6, 0.22 * y + lean * 0.5, 0.78],
                [0.15 * x + lean * 0.6 + wind * 1.2, 0.14 * y, top_z],
            ],
            0.094,
            0.052,
            [x, y, 0.20],
            if i % 2 == 1 { 0.42 } else { -0.42 },
        );
        items.push((m, mat, Mat4::IDENTITY));
    }

    // 3) Lime-bright central flame core
    let cores = [
        (0.02, 0.02, 1.04, 0.098, 0.12, &m_core),
        (-0.10, -0.04, 0.94, 0.086, -0.14, &m_bright),
        (0.12, -0.02, 0.98, 0.088, 0.14, &m_core),
        (-0.14, 0.10, 0.92, 0.084, 0.11, &m_bright),
        (0.15, 0.09, 0.96, 0.086, -0.11, &m_bright),
        (-0.02, 0.13, 1.00, 0.090, -0.07, &m_core),
        (0.06, -0.10, 0.90, 0.080, 0.11, &m_bright),
    ];
    for (fx, fy, fz, fw, sw, mf) in cores {
        let m = hair_lock(
            [
                [fx * 0.8, fy * 0.8, 0.58],
                [fx * 1.3 + sw, fy * 1.1, 0.71],
                [fx * 1.0 - sw * 0.7 + 0.05, fy * 1.0 + sw * 0.3, 0.86],
                [fx * 0.8 + sw * 0.5 + 0.11, fy * 0.9, fz],
            ],
            fw,
            fw * 0.54,
            [fx, -1.0, 0.2],
            if sw > 0.0 { 0.46 } else { -0.46 },
        );
        items.push((m, mf.clone(), Mat4::IDENTITY));
    }

    // 4) Clean anime emerald fringe leaving Baam faces 100% clear
    let bangs = [
        (-0.28, -0.16, -0.37, -0.21, 0.28, 0.070, &m_root),
        (-0.20, -0.26, -0.28, -0.28, 0.35, 0.064, &m_em),
        (-0.08, -0.30, -0.14, -0.31, 0.41, 0.058, &m_em),
        (0.03, -0.31, -0.02, -0.32, 0.44, 0.056, &m_bright),
        (0.13, -0.29, 0.18, -0.31, 0.39, 0.062, &m_em),
        (0.24, -0.24, 0.34, -0.25, 0.30, 0.070, &m_root),
    ];
    for (x1, y1, x2, y2, z2, w, mf) in bangs {
        let m = hair_lock(
            [
                [x1 * 0.3, -0.08, 0.61],
                [x1, y1, 0.55],
                [(x1 + x2) * 0.5, y2 - 0.02, 0.46],
                [x2, y2, z2],
            ],
            w,
            0.038,
            [x2, -1.0, 0.35],
            0.22,
        );
        items.push((m, mf.clone(), Mat4::IDENTITY));
    }

    // 5) Floating emerald embers
    for (sx, sy, sz, sr) in [
        (-0.32, -0.10, 0.92, 0.024),
        (0.42, -0.06, 0.98, 0.028),
        (-0.12, -0.18, 1.09, 0.022),
        (0.26, 0.10, 1.12, 0.024),
        (0.10, -0.12, 1.17, 0.020),
        (0.46, 0.06, 0.80, 0.022),
    ] {
        items.push((uv_sphere(sr, [0.72, 0.72, 1.45], 6, 4, true), m_spark.clone(), trs_deg([sx, sy, sz], [0.0; 3], [1.0; 3])));
    }

    push_merged_by_hex(out, BoneId::Head, items);
}

/// Exact port of `ropa2d.py:hair_long_silky` (Yuna silver-blue & General obsidian silky 2-layer hair!).
fn build_hair_long_silky(out: &mut Vec<(BoneId, MeshPiece)>, colors: &[&str; 5], length: f32, part_center: bool) {
    let pal = colors.map(hair_mat);
    let mut items = Vec::new();
    items.push((uv_sphere(0.332, [1.03, 0.95, 0.74], 16, 12, false), pal[0].clone(), trs_deg([0.0, 0.038, 0.488], [0.0; 3], [1.0; 3])));
    items.push((uv_sphere(0.304, [1.02, 0.85, 0.98], 16, 12, false), pal[0].clone(), trs_deg([0.0, 0.122, 0.358], [0.0; 3], [1.0; 3])));

    let c1 = [0, 1, 2, 1, 3];
    let c2 = [2, 1, 4, 2, 3];
    for i in 0..22 {
        let theta = (-116.0_f32 + i as f32 * 11.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let z_end = length + 0.18 * x.abs().powf(1.3) + 0.04 * (i as f32 * 2.1).sin();
        let flare = if y > 0.0 { 1.18 } else { 1.06 };
        let wsign = if x < 0.0 { -1.0 } else { 1.0 };
        items.push((
            hair_lock(
                [
                    [0.05 * x, 0.05 * y, 0.635],
                    [0.31 * x, 0.30 * y, 0.565],
                    [0.35 * x * flare, 0.35 * y * flare, 0.16],
                    [0.38 * x * flare, 0.39 * y * flare + if y > 0.0 { 0.05 } else { -0.01 }, z_end],
                ],
                0.106,
                0.064,
                [x, y, 0.08],
                0.14 * wsign,
            ),
            pal[c1[i % 5]].clone(),
            Mat4::IDENTITY,
        ));
        if i % 2 == 0 {
            items.push((
                hair_lock(
                    [
                        [0.04 * x, 0.04 * y, 0.655],
                        [0.26 * x, 0.25 * y, 0.650],
                        [0.37 * x * flare, 0.36 * y * flare, 0.30],
                        [0.42 * x * flare, 0.41 * y * flare, z_end + 0.22],
                    ],
                    0.094,
                    0.056,
                    [x, y, 0.24],
                    -0.16 * wsign,
                ),
                pal[c2[i % 5]].clone(),
                Mat4::IDENTITY,
            ));
        }
    }

    if part_center {
        for side in [-1.0_f32, 1.0] {
            let locks: [([[f32; 3]; 4], f32, f32, usize, [f32; 3], f32); 5] = [
                ([[side * 0.012, -0.05, 0.658], [side * 0.15, -0.28, 0.630], [side * 0.31, -0.29, 0.38], [side * 0.38, -0.20, -0.04]], 0.104, 0.056, 1, [side * 0.5, -1.0, 0.30], side * 0.20),
                ([[side * 0.018, -0.08, 0.648], [side * 0.12, -0.32, 0.575], [side * 0.26, -0.31, 0.36], [side * 0.34, -0.24, 0.06]], 0.088, 0.048, 2, [side * 0.4, -1.0, 0.35], side * 0.16),
                ([[side * 0.015, -0.09, 0.640], [side * 0.08, -0.33, 0.545], [side * 0.19, -0.32, 0.41], [side * 0.25, -0.27, 0.24]], 0.058, 0.034, 4, [side * 0.3, -1.0, 0.38], side * 0.12),
                ([[side * 0.08, -0.06, 0.645], [side * 0.30, -0.24, 0.52], [side * 0.33, -0.275, 0.14], [side * 0.31, -0.272, -0.26]], 0.092, 0.052, 3, [side * 0.6, -1.0, 0.15], side * 0.16),
                ([[side * 0.14, 0.00, 0.630], [side * 0.36, -0.12, 0.48], [side * 0.41, -0.18, 0.10], [side * 0.39, -0.18, -0.28]], 0.092, 0.054, 1, [side, -0.4, 0.10], -side * 0.14),
            ];
            for (pts, w, d, ci, n, wave) in locks {
                items.push((hair_lock(pts, w, d, n, wave), pal[ci].clone(), Mat4::IDENTITY));
            }
        }
    } else {
        let strands: [([[f32; 3]; 4], f32, usize); 6] = [
            ([[-0.12, -0.05, 0.658], [-0.26, -0.28, 0.58], [-0.34, -0.275, 0.18], [-0.32, -0.270, -0.26]], 0.096, 1),
            ([[-0.10, -0.08, 0.650], [-0.18, -0.32, 0.56], [-0.27, -0.31, 0.32], [-0.34, -0.25, 0.02]], 0.086, 2),
            ([[-0.08, -0.09, 0.648], [0.02, -0.34, 0.56], [0.16, -0.33, 0.38], [0.29, -0.25, 0.14]], 0.092, 1),
            ([[-0.06, -0.08, 0.654], [0.14, -0.31, 0.60], [0.28, -0.29, 0.36], [0.35, -0.26, -0.10]], 0.094, 3),
            ([[0.04, -0.06, 0.645], [0.28, -0.24, 0.52], [0.34, -0.275, 0.14], [0.32, -0.272, -0.28]], 0.092, 2),
            ([[-0.04, -0.09, 0.640], [-0.06, -0.34, 0.52], [-0.01, -0.33, 0.39], [0.05, -0.30, 0.28]], 0.056, 4),
        ];
        for (pts, w, ci) in strands {
            items.push((hair_lock(pts, w, 0.052, [pts[3][0], -1.0, 0.30], 0.18), pal[ci].clone(), Mat4::IDENTITY));
        }
    }

    push_merged_by_hex(out, BoneId::Head, items);
}

/// Exact port of `urbano.py:hairstyle` + `ropa2d.py:hair_anime_layered` (Kade, Juez, Finn, Soldados, Alumnos!).
fn build_hair_anime_layered(out: &mut Vec<(BoneId, MeshPiece)>, colors: &[&str; 5], mirror: bool, long_temples: bool) {
    let pal = colors.map(hair_mat);
    let mut items = Vec::new();
    let s = if mirror { -1.0_f32 } else { 1.0 };

    items.push((uv_sphere(0.33, [1.0, 0.9, 0.70], 16, 12, false), pal[0].clone(), trs_deg([0.0, 0.042, 0.483], [0.0; 3], [1.0; 3])));
    if !mirror {
        items.push((uv_sphere(0.294, [0.98, 0.758, 0.90], 16, 12, false), pal[0].clone(), trs_deg([0.0, 0.103, 0.362], [0.0; 3], [1.0; 3])));
    } else {
        items.push((uv_sphere(0.302, [1.0, 0.81, 1.0], 16, 12, false), pal[0].clone(), trs_deg([0.0, 0.126, 0.343], [0.0; 3], [1.0; 3])));
    }

    let mut add_strand = |pts: [[f32; 3]; 4], w: f32, d: f32, ci: usize, normal: [f32; 3], twist: f32| {
        let mp = pts.map(|p| [s * p[0], p[1], p[2]]);
        items.push((
            hair_lock(mp, w, d, [s * normal[0], normal[1], normal[2]], twist * s),
            pal[ci].clone(),
            Mat4::IDENTITY,
        ));
    };

    let c_back1 = [0, 3, 1, 1];
    let c_back2 = [1, 2, 1, 3, 2];
    for i in 0..17 {
        let theta = (-116.0_f32 + i as f32 * 14.5).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let z = 0.097 + if i % 2 == 1 { 0.045 } else { 0.0 } + 0.075 * x.abs();
        let bend = 0.11 + 0.06 * (i as f32 * 7.0).sin();
        add_strand(
            [
                [0.055 * x, 0.055 * y, 0.617],
                [0.31 * x - 0.06 * y, 0.29 * y, 0.586],
                [0.33 * x, 0.326 * y, 0.29],
                [0.348 * x + bend * y, 0.368 * y - bend * x, z],
            ],
            0.093,
            0.068,
            c_back1[i % 4],
            [x, y, 0.04],
            0.26,
        );
        add_strand(
            [
                [0.04 * x, 0.04 * y, 0.638],
                [0.205 * x, 0.222 * y, 0.721],
                [0.324 * x, 0.34 * y, 0.424],
                [(0.411 + 0.029 * (i as f32).sin()) * x + 0.073 * y, 0.393 * y - 0.08 * x, 0.32 + 0.068 * (i % 3) as f32],
            ],
            0.092,
            0.061,
            c_back2[i % 5],
            [x, y, 0.35],
            -0.32,
        );
    }

    let fringe: [[[f32; 3]; 4]; 12] = [
        [[-0.05, 0.006, 0.642], [-0.272, -0.09, 0.73], [-0.29, -0.205, 0.416], [-0.426, -0.128, 0.391]],
        [[-0.04, -0.034, 0.63], [-0.314, -0.119, 0.61], [-0.313, -0.156, 0.305], [-0.348, -0.149, 0.201]],
        [[0.007, -0.009, 0.631], [-0.183, -0.205, 0.725], [-0.294, -0.186, 0.437], [-0.291, -0.22, 0.263]],
        [[0.022, -0.005, 0.63], [-0.163, -0.18, 0.717], [-0.185, -0.321, 0.537], [-0.30, -0.249, 0.435]],
        [[0.019, -0.046, 0.65], [-0.18, -0.247, 0.622], [-0.114, -0.34, 0.418], [-0.231, -0.266, 0.326]],
        [[0.017, -0.015, 0.658], [-0.144, -0.203, 0.659], [-0.02, -0.355, 0.511], [-0.127, -0.346, 0.355]],
        [[0.03, -0.014, 0.646], [0.092, -0.302, 0.749], [0.047, -0.386, 0.425], [-0.016, -0.338, 0.314]],
        [[0.033, -0.006, 0.655], [0.227, -0.206, 0.665], [0.068, -0.313, 0.484], [0.139, -0.308, 0.355]],
        [[0.056, -0.035, 0.662], [0.294, -0.229, 0.662], [0.176, -0.297, 0.448], [0.269, -0.219, 0.278]],
        [[0.078, -0.01, 0.653], [0.321, -0.084, 0.625], [0.253, -0.219, 0.406], [0.382, -0.165, 0.356]],
        [[0.041, -0.015, 0.649], [0.276, -0.06, 0.649], [0.365, -0.082, 0.418], [0.31, -0.183, 0.175]],
        [[0.04, 0.0, 0.652], [0.234, 0.007, 0.768], [0.3, -0.085, 0.479], [0.437, -0.058, 0.508]],
    ];
    let fw = [0.069, 0.072, 0.077, 0.064, 0.082, 0.068, 0.091, 0.077, 0.079, 0.063, 0.071, 0.061];
    let fc = [1, 0, 3, 2, 1, 2, 2, 1, 2, 1, 3, 2];
    for (i, mut coords) in fringe.into_iter().enumerate() {
        if mirror {
            for (j, c) in coords.iter_mut().enumerate() {
                if j == 2 {
                    c[0] += 0.09;
                }
                if i == 4 || i == 5 || i == 7 {
                    c[2] += 0.027 * j as f32;
                }
            }
        }
        let d = if i == 0 || i == 5 || i == 9 { 0.047 } else { 0.055 };
        let twist = if i % 2 == 0 { 0.55 } else { -0.55 };
        add_strand(coords, fw[i], d, fc[i], [coords[3][0] * 2.0, -1.0, 0.44], twist);
    }

    for i in 0..4 {
        let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0 };
        let len = 0.185 + 0.044 * i as f32;
        add_strand(
            [
                [0.016, 0.0, 0.621],
                [0.016 * sign, -0.015, 0.771],
                [0.107 * sign, 0.035 * i as f32, 0.76 - i as f32 * 0.013],
                [len * sign, 0.033 * (i as f32 + 1.0), 0.796 - 0.036 * i as f32],
            ],
            0.041 + 0.01 * i as f32,
            0.031,
            [2, 1, 3, 2][i],
            [0.0, -1.0, 0.3],
            0.26,
        );
    }

    if long_temples {
        for side in [-1.0_f32, 1.0] {
            items.push((
                hair_lock(
                    [
                        [side * 0.12, -0.04, 0.63],
                        [side * 0.31, -0.18, 0.48],
                        [side * 0.34, -0.21, 0.26],
                        [side * 0.31, -0.22, 0.08],
                    ],
                    0.068,
                    0.042,
                    [side, -0.8, 0.2],
                    side * 0.20,
                ),
                pal[2].clone(),
                Mat4::IDENTITY,
            ));
        }
    }

    push_merged_by_hex(out, BoneId::Head, items);
}

fn build_forehead_goggles(out: &mut Vec<(BoneId, MeshPiece)>, accent: &str) {
    let blk = MaterialSpec::solid("11151f", 0.20, 0.35);
    let lens = MaterialSpec::emissive(accent, 0.12, 0.16, 1.85);
    let gg = trs_deg([0.0, -0.325, 0.565], [-16.0, 0.0, 0.0], [1.0; 3]);
    let mut items = Vec::new();
    items.push((torus(0.355, 0.036, 24, 10), blk.clone(), trs_deg([0.0, 0.01, 0.525], [-16.0, 0.0, 0.0], [1.06, 1.06, 1.0])));
    for sx in [-1.0_f32, 1.0] {
        items.push((cylinder(0.122, 0.088, 20), blk.clone(), gg * trs_deg([sx * 0.145, 0.0, 0.0], [90.0, 0.0, 0.0], [1.0; 3])));
        items.push((cylinder(0.094, 0.018, 20), lens.clone(), gg * trs_deg([sx * 0.145, -0.042, 0.0], [90.0, 0.0, 0.0], [1.0; 3])));
    }
    items.push((beveled_box([0.09, 0.05, 0.048], 0.01, 1.0), blk, gg * trs_deg([0.0, -0.01, 0.0], [0.0; 3], [1.0; 3])));
    push_merged_by_hex(out, BoneId::Head, items);
}

fn build_beard(out: &mut Vec<(BoneId, MeshPiece)>, color: &str) {
    let m1 = hair_mat(color);
    let m2 = hair_mat("cfd8e8");
    let root = trs_deg([0.0, -0.235, 0.06], [0.0; 3], [1.0; 3]);
    let mut items = Vec::new();
    for (k, (sx, zend, w)) in [(-0.12_f32, -0.13_f32, 0.058_f32), (-0.055, -0.20, 0.066), (0.0, -0.24, 0.072), (0.055, -0.20, 0.066), (0.12, -0.13, 0.058)].into_iter().enumerate() {
        items.push((
            hair_lock([[sx, 0.02, 0.05], [sx * 1.04, -0.06, -0.02], [sx * 0.82, -0.07, zend * 0.6], [sx * 0.42, -0.04, zend]], w, 0.038, [sx, -1.0, 0.2], if sx < 0.0 { -0.08 } else { 0.08 }),
            if k % 2 == 0 { m1.clone() } else { m2.clone() },
            root,
        ));
    }
    for side in [-1.0_f32, 1.0] {
        items.push((
            hair_lock([[0.0, -0.04, 0.08], [side * 0.09, -0.07, 0.09], [side * 0.18, -0.05, 0.05], [side * 0.22, -0.02, 0.01]], 0.042, 0.028, [0.0, -1.0, 0.2], side * 0.15),
            m1.clone(),
            root,
        ));
    }
    push_merged_by_hex(out, BoneId::Head, items);
}

fn build_helmet(out: &mut Vec<(BoneId, MeshPiece)>, color: &str, scale: f32) {
    let m = MaterialSpec::solid(color, 0.42, 0.40);
    let root = trs_deg([0.0, 0.02, 0.44], [0.0; 3], [scale; 3]);
    let mut items = Vec::new();
    items.push((uv_sphere(0.39, [1.05, 1.08, 0.66], 18, 12, false), m.clone(), root * trs_deg([0.0, 0.0, 0.12], [0.0; 3], [1.0; 3])));
    items.push((cylinder(0.49, 0.042, 24), m, root * trs_deg([0.0, 0.0, 0.02], [0.0; 3], [1.0; 3])));
    push_merged_by_hex(out, BoneId::Head, items);
}

fn build_glasses(out: &mut Vec<(BoneId, MeshPiece)>) {
    let fm = MaterialSpec::solid("1a1e2e", 0.30, 0.35);
    let root = trs_deg([0.0, -0.285, 0.28], [0.0; 3], [1.0; 3]);
    let mut items = Vec::new();
    for sx in [-1.0_f32, 1.0] {
        items.push((torus(0.088, 0.011, 24, 8), fm.clone(), root * trs_deg([sx * 0.115, 0.0, 0.0], [90.0, 0.0, 0.0], [1.0; 3])));
    }
    items.push((beveled_box([0.06, 0.012, 0.012], 0.002, 1.0), fm, root));
    push_merged_by_hex(out, BoneId::Head, items);
}

fn build_wrist_band(
    out: &mut Vec<(BoneId, MeshPiece)>,
    side: char,
    text: &str,
    color: &str,
    flip_at: Option<u32>,
    cracked_at: Option<u32>,
) -> WristDigitAnim {
    let bone = if side == 'L' { BoneId::ArmL } else { BoneId::ArmR };
    let band_mat = trs_deg([0.0, 0.0, -0.49], [0.0; 3], [1.0; 3]);
    let dark = MaterialSpec::solid("070912", 0.0, 0.72);
    let rim = MaterialSpec::emissive(color, 0.05, 0.20, 2.2);
    let glow = MaterialSpec::emissive(color, 0.05, 0.18, 3.0);

    let mut items = Vec::new();
    items.push((beveled_box([0.436, 0.456, 0.255], 0.003, 1.0), dark, band_mat));
    for z in [-0.125_f32, 0.125] {
        items.push((beveled_box([0.442, 0.462, 0.014], 0.002, 1.0), rim.clone(), band_mat * trs_deg([0.0, 0.0, z], [0.0; 3], [1.0; 3])));
    }
    for sx in [-0.212_f32, 0.212] {
        items.push((beveled_box([0.012, 0.012, 0.254], 0.002, 1.0), rim.clone(), band_mat * trs_deg([sx, -0.224, 0.0], [0.0; 3], [1.0; 3])));
    }
    push_merged_by_hex(out, bone, items);

    let mut dmesh = CpuMesh::new();
    if text == "8" {
        for sgn in [-1.0_f32, 1.0] {
            let r = torus(0.050, 0.016, 28, 10);
            dmesh.append_transformed(&r, trs_deg([0.0, 0.0, 0.052 * sgn], [90.0, 0.0, 0.0], [1.0; 3]));
        }
    } else {
        dmesh = digit_mesh(text, 0.19);
    }

    let crack_piece = cracked_at.map(|_| MeshPiece {
        mesh: beveled_box([0.014, 0.010, 0.21], 0.001, 1.0),
        mat: MaterialSpec::solid("05070e", 0.0, 0.8),
        local_mat: trs_deg([0.0, -0.016, 0.0], [0.0, 24.0, 0.0], [1.0; 3]),
    });

    WristDigitAnim {
        bone,
        base_local: band_mat * trs_deg([0.0, -0.234, 0.0], [0.0; 3], [1.0; 3]),
        piece: MeshPiece { mesh: dmesh, mat: glow, local_mat: Mat4::IDENTITY },
        flip_at,
        crack_piece,
        cracked_at,
    }
}

/// Build a hand-held hero prop mesh list (sword, firstaid, bread8, backpack, boot, scroll, bandage).
pub fn build_hand_prop_pieces(model: &str, offset: [f32; 3], rot: [f32; 3], size: f32) -> Vec<MeshPiece> {
    let base = trs_deg(offset, rot, [size; 3]);
    let mut raw: Vec<(CpuMesh, MaterialSpec, Mat4)> = Vec::new();
    match model {
        "sword" | "espada" => {
            let steel = MaterialSpec::solid("dce4f2", 0.78, 0.22);
            let gold = MaterialSpec::solid("d9a844", 0.65, 0.26);
            raw.push((beveled_box([0.11, 0.035, 1.25], 0.008, 1.0), steel.clone(), base * trs_deg([0.0, 0.0, 0.72], [0.0; 3], [1.0; 3])));
            raw.push((beveled_box([0.07, 0.030, 0.18], 0.006, 1.0), steel, base * trs_deg([0.0, 0.0, 1.40], [0.0; 3], [1.0; 3])));
            raw.push((beveled_box([0.42, 0.07, 0.07], 0.012, 1.0), gold.clone(), base * trs_deg([0.0, 0.0, 0.08], [0.0; 3], [1.0; 3])));
            raw.push((cylinder(0.036, 0.34, 10), MaterialSpec::solid("3a2418", 0.05, 0.6), base * trs_deg([0.0, 0.0, -0.12], [0.0; 3], [1.0; 3])));
            raw.push((uv_sphere(0.055, [1.0; 3], 10, 8, false), gold, base * trs_deg([0.0, 0.0, -0.30], [0.0; 3], [1.0; 3])));
        }
        "firstaid" | "botiquin" => {
            raw.push((beveled_box([0.52, 0.22, 0.38], 0.03, 1.0), MaterialSpec::solid("f7f9fc", 0.02, 0.45), base));
            raw.push((beveled_box([0.22, 0.06, 0.08], 0.015, 1.0), MaterialSpec::solid("2d3648", 0.1, 0.4), base * trs_deg([0.0, 0.0, 0.22], [0.0; 3], [1.0; 3])));
            let red = MaterialSpec::solid("e62e3d", 0.02, 0.45);
            raw.push((beveled_box([0.20, 0.02, 0.065], 0.003, 1.0), red.clone(), base * trs_deg([0.0, -0.115, 0.0], [0.0; 3], [1.0; 3])));
            raw.push((beveled_box([0.065, 0.02, 0.20], 0.003, 1.0), red, base * trs_deg([0.0, -0.115, 0.0], [0.0; 3], [1.0; 3])));
        }
        "bread8" | "pan8" => {
            let crust = MaterialSpec::solid("d98a36", 0.02, 0.54);
            for sz in [-0.14_f32, 0.14] {
                raw.push((torus(0.14, 0.068, 22, 10), crust.clone(), base * trs_deg([0.0, 0.0, sz], [90.0, 0.0, 0.0], [1.0; 3])));
            }
        }
        "backpack" | "mochila" => {
            raw.push((beveled_box([0.46, 0.28, 0.54], 0.05, 1.0), MaterialSpec::solid("2952b8", 0.02, 0.65), base));
            raw.push((beveled_box([0.34, 0.08, 0.26], 0.03, 1.0), MaterialSpec::solid("1f3e8c", 0.02, 0.65), base * trs_deg([0.0, -0.14, -0.08], [0.0; 3], [1.0; 3])));
        }
        "boot" | "bota" => {
            let leather = MaterialSpec::solid("5e3a20", 0.04, 0.62);
            raw.push((beveled_box([0.22, 0.22, 0.36], 0.03, 1.0), leather.clone(), base * trs_deg([0.0, 0.0, 0.12], [0.0; 3], [1.0; 3])));
            raw.push((beveled_box([0.24, 0.38, 0.14], 0.03, 1.0), leather, base * trs_deg([0.0, -0.09, -0.06], [0.0; 3], [1.0; 3])));
        }
        "scroll" | "pergamino" | "carta" => {
            raw.push((beveled_box([0.42, 0.02, 0.52], 0.004, 1.0), MaterialSpec::solid("f7ecd0", 0.0, 0.72), base));
            raw.push((cylinder(0.025, 0.45, 10), MaterialSpec::solid("c99638", 0.4, 0.35), base * trs_deg([0.0, 0.0, 0.26], [0.0, 90.0, 0.0], [1.0; 3])));
        }
        "shield" | "escudo" => {
            raw.push((beveled_box([0.62, 0.08, 0.92], 0.03, 1.0), MaterialSpec::solid("8c242b", 0.45, 0.36), base));
            raw.push((beveled_box([0.52, 0.09, 0.82], 0.02, 1.0), MaterialSpec::solid("d9a844", 0.65, 0.28), base));
        }
        "vase" | "florero" => {
            raw.push((cylinder(0.13, 0.34, 16), MaterialSpec::solid("8fd8ff", 0.05, 0.18), base));
        }
        "flour" | "harina" => {
            raw.push((uv_sphere(0.24, [1.0, 0.85, 1.25], 12, 10, false), MaterialSpec::solid("f2e8d5", 0.0, 0.78), base));
        }
        _ => {
            raw.push((beveled_box([0.26, 0.26, 0.26], 0.03, 1.0), MaterialSpec::solid("d9a844", 0.3, 0.4), base));
        }
    }
    let mut grouped = Vec::new();
    push_merged_by_hex(&mut grouped, BoneId::Root, raw);
    grouped.into_iter().map(|(_, p)| p).collect()
}

/// Build an actor with the body its plan asks for.
pub fn build_actor(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    ropa2d_dir: &Path,
    faces_dir: &Path,
    needed_textures: &mut Vec<(String, std::path::PathBuf, bool)>,
    models: &Models,
) -> BuiltActor {
    let mut built = build_actor_2d(spec, stage_origin, rig_heads, ropa2d_dir, faces_dir, needed_textures);
    if spec.rig == Rig::Articulated {
        let k = crate::rig::Build::of_actor(spec);
        if k.joined() {
            let bare = (!crate::isco::wears_shoes(spec)).then(crate::isco::skin);
            crate::unido::join(&mut built.pieces, k, bare);
        }
        crate::rig::articulate(&mut built, k);
        let limbs = built.pieces.iter_mut().map(|(_, p)| p).chain(built.timed_pieces.iter_mut().map(|(.., p)| p));
        limbs.for_each(|p| anchor_surface(&mut p.mat));
    }
    for (pr, held) in spec.props.iter().zip(&mut built.hand_props) {
        if let Some(parts) = pr.model.strip_prefix("model:").and_then(|m| models.get(m)) {
            let grip = trs_deg(pr.offset.map(|v| v as f32), pr.rotation.map(|v| v as f32), [pr.size as f32; 3]);
            held.2 = build_model(parts);
            for p in &mut held.2 {
                p.local_mat = grip * p.local_mat;
                anchor_surface(&mut p.mat);
            }
        }
    }
    built
}

/// Build any `*_2d` Roblox character natively in pure Rust (`ropa2d.py` 1:1 port!).
fn build_actor_2d(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    ropa2d_dir: &Path,
    faces_dir: &Path,
    needed_textures: &mut Vec<(String, std::path::PathBuf, bool)>,
) -> BuiltActor {
    if let Some(isco) = crate::isco::try_build(spec, stage_origin, rig_heads, faces_dir, needed_textures) {
        return isco;
    }
    if let Some(v) = crate::vecino::try_build(spec, stage_origin, rig_heads, faces_dir, needed_textures) {
        return v;
    }
    if let Some(star_actor) = crate::star_village::try_build_star_actor(
        spec,
        stage_origin,
        rig_heads,
        faces_dir,
        needed_textures,
    ) {
        return star_actor;
    }
    if let Some(acad_actor) = crate::academy_world::try_build_academy_actor(
        spec,
        stage_origin,
        rig_heads,
        faces_dir,
        needed_textures,
    ) {
        return acad_actor;
    }
    let role = spec.kind.strip_suffix("_2d").unwrap_or(&spec.kind);
    let opts = &spec.opts;
    let opt_bool = |k: &str, def: bool| opts.get(k).and_then(|v| v.as_bool()).unwrap_or(def);
    let opt_u32 = |k: &str| opts.get(k).and_then(|v| v.as_u64()).map(|x| x as u32);
    let opt_str = |k: &str| opts.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());

    let is_fem_alumno = role == "alumno" && opt_str("base").as_deref() == Some("girl_ugc");
    let rig_key = match role {
        "isco" => "isco_v2",
        "yuna" | "general" | "nina_final" => "girl_ugc",
        "alumno" if is_fem_alumno => "girl_ugc",
        _ => "dante_blue",
    };

    let head_data = rig_heads
        .get(rig_key)
        .or_else(|| rig_heads.values().next())
        .expect("Al menos un rig head cargado");

    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();

    // 1) Roblox rounded head mesh from GLB
    pieces.push((
        BoneId::Head,
        MeshPiece {
            mesh: head_data.head_mesh.clone(),
            mat: MaterialSpec {
                base_color: head_data.head_color,
                roughness: 0.54,
                ..MaterialSpec::skin("ffffff")
            },
            local_mat: Mat4::IDENTITY,
        },
    ));
    let _ = &head_data.blush_mesh; // Anime UGC face PNGs already include soft painted blush!

    // 2) R6 clean 2D-textured body (`r6_uv_box` exact dimensions from `ropa2d.py:dress_2d`)
    let mut reg_ropa = |name: &str| -> String {
        let key = format!("ropa2d:{name}");
        needed_textures.push((key.clone(), ropa2d_dir.join(format!("{name}.png")), false));
        key
    };

    let (t_tex, a_tex, ar_tex, ll_tex, lr_tex) = match role {
        "isco" => ("isco_torso", "isco_arm", "isco_arm", "isco_leg_l", "isco_leg_r"),
        "kade" => ("kade_torso", "kade_arm", "kade_arm", "kade_leg", "kade_leg"),
        "yuna" => {
            let burn = opt_bool("burned", false) || opt_u32("burned_until").is_some();
            ("yuna_torso", "yuna_arm", if burn { "yuna_arm_burn" } else { "yuna_arm" }, "yuna_leg", "yuna_leg")
        }
        "general" => ("general_torso", "general_arm", "general_arm", "general_leg", "general_leg"),
        "juez" => ("juez_torso", "juez_arm", "juez_arm", "juez_leg", "juez_leg"),
        "finn" | "rojo" => ("rojo_torso", "rojo_arm", "rojo_arm", "rojo_leg", "rojo_leg"),
        "azul" => ("azul_torso", "azul_arm", "azul_arm", "azul_leg", "azul_leg"),
        "panadero" => ("panadero_torso", "panadero_arm", "panadero_arm", "kade_leg", "kade_leg"),
        "nina_final" => ("alumno_torso", "alumno_arm", "alumno_arm", "yuna_leg", "yuna_leg"),
        _ => {
            if opt_bool("alt", false) {
                ("alumno2_torso", "alumno2_arm", "alumno2_arm", "kade_leg", "kade_leg")
            } else {
                ("alumno_torso", "alumno_arm", "alumno_arm", "kade_leg", "kade_leg")
            }
        }
    };

    let torso_mesh = r6_uv_box([0.88, 0.46, 0.86], 0.009);
    let arm_mesh = r6_uv_box([0.43, 0.45, 0.86], 0.009);
    let leg_mesh = r6_uv_box([0.43, 0.44, 0.86], 0.009);

    let t_key = reg_ropa(t_tex);
    let al_key = reg_ropa(a_tex);
    let ar_key = reg_ropa(ar_tex);
    let ll_key = reg_ropa(ll_tex);
    let lr_key = reg_ropa(lr_tex);

    pieces.push((BoneId::Torso, MeshPiece { mesh: torso_mesh, mat: MaterialSpec::ropa2d(&t_key), local_mat: trs_deg([0.0, 0.0, 0.43], [0.0; 3], [1.0; 3]) }));
    pieces.push((BoneId::ArmL, MeshPiece { mesh: arm_mesh.clone(), mat: MaterialSpec::ropa2d(&al_key), local_mat: trs_deg([0.0, 0.0, -0.39], [0.0; 3], [1.0; 3]) }));
    pieces.push((BoneId::LegL, MeshPiece { mesh: leg_mesh.clone(), mat: MaterialSpec::ropa2d(&ll_key), local_mat: trs_deg([0.0, 0.0, -0.42], [0.0; 3], [1.0; 3]) }));
    pieces.push((BoneId::LegR, MeshPiece { mesh: leg_mesh, mat: MaterialSpec::ropa2d(&lr_key), local_mat: trs_deg([0.0, 0.0, -0.42], [0.0; 3], [1.0; 3]) }));

    let arm_r_burn_swap = if role == "yuna" {
        if let Some(until_f) = opt_u32("burned_until") {
            let clean_key = reg_ropa("yuna_arm");
            let burn_key = reg_ropa("yuna_arm_burn");
            Some((
                until_f,
                MeshPiece { mesh: arm_mesh.clone(), mat: MaterialSpec::ropa2d(&burn_key), local_mat: trs_deg([0.0, 0.0, -0.39], [0.0; 3], [1.0; 3]) },
                MeshPiece { mesh: arm_mesh.clone(), mat: MaterialSpec::ropa2d(&clean_key), local_mat: trs_deg([0.0, 0.0, -0.39], [0.0; 3], [1.0; 3]) },
            ))
        } else {
            pieces.push((BoneId::ArmR, MeshPiece { mesh: arm_mesh.clone(), mat: MaterialSpec::ropa2d(&ar_key), local_mat: trs_deg([0.0, 0.0, -0.39], [0.0; 3], [1.0; 3]) }));
            None
        }
    } else {
        pieces.push((BoneId::ArmR, MeshPiece { mesh: arm_mesh.clone(), mat: MaterialSpec::ropa2d(&ar_key), local_mat: trs_deg([0.0, 0.0, -0.39], [0.0; 3], [1.0; 3]) }));
        None
    };

    let opt_window = |k: &str| -> Option<[u32; 2]> {
        let arr = opts.get(k)?.as_array()?;
        if arr.len() == 2 {
            Some([arr[0].as_u64()? as u32, arr[1].as_u64()? as u32])
        } else {
            None
        }
    };
    let mut timed_pieces: Vec<(BoneId, Option<[u32; 2]>, MeshPiece)> = Vec::new();

    // Optional giant comedy arm bandage (static or timed!)
    if opt_bool("arm_bandage", false) || opt_window("arm_bandage_window").is_some() {
        let b_side = if opt_str("arm_bandage_side").as_deref() == Some("L") { BoneId::ArmL } else { BoneId::ArmR };
        let b_col = opt_str("arm_bandage_color").unwrap_or_else(|| "fafaf5".to_string());
        timed_pieces.push((
            b_side,
            opt_window("arm_bandage_window"),
            MeshPiece {
                mesh: beveled_box([0.62, 0.64, 0.78], 0.08, 1.0),
                mat: MaterialSpec::solid(&b_col, 0.0, 0.78),
                local_mat: trs_deg([0.0, 0.0, -0.40], [0.0; 3], [1.0; 3]),
            },
        ));
    }

    // Optional shocked spiky hair gag (Azotea Cap 2, Rio/Carpa Cap 5!)
    if let Some(sw) = opt_window("spiky_window") {
        let scol = opt_str("spiky_color").unwrap_or_else(|| "eef4ff".to_string());
        let mut sm = CpuMesh::new();
        for kx in [-0.22_f32, -0.08, 0.08, 0.22] {
            sm.append_transformed(&beveled_box([0.13, 0.14, 0.88], 0.03, 1.0), trs_deg([kx, 0.0, 1.00], [0.0, kx * 45.0, 0.0], [1.0; 3]));
        }
        timed_pieces.push((BoneId::Head, Some(sw), MeshPiece { mesh: sm, mat: MaterialSpec::solid(&scol, 0.02, 0.52), local_mat: Mat4::IDENTITY }));
    }

    // Optional arrow embedded in shoulder (Finn Cap 4, ISCO Cap 7 & 8!)
    if let Some(aw) = opt_window("arrow_window") {
        let mut am = CpuMesh::new();
        am.append_transformed(&cylinder(0.025, 0.75, 10), trs_deg([0.44, -0.12, 0.72], [48.0, 22.0, 0.0], [1.0; 3]));
        timed_pieces.push((BoneId::Torso, Some(aw), MeshPiece { mesh: am, mat: MaterialSpec::solid("7a4c28", 0.05, 0.65), local_mat: Mat4::IDENTITY }));
    }

    // Optional battle wound cuts on chest (ISCO Cap 7 & 8!)
    if let Some(ww) = opt_window("wounds_window") {
        let mut wm = CpuMesh::new();
        for (wx, wz, rot_y) in [(-0.22_f32, 0.52_f32, 28.0_f32), (0.18, 0.35, -24.0), (0.0, 0.62, 16.0), (-0.14, 0.22, 26.0)] {
            wm.append_transformed(&beveled_box([0.20, 0.026, 0.048], 0.004, 1.0), trs_deg([wx, -0.255, wz], [0.0, rot_y, 0.0], [1.0; 3]));
        }
        timed_pieces.push((BoneId::Torso, Some(ww), MeshPiece { mesh: wm, mat: MaterialSpec::solid("d92638", 0.05, 0.45), local_mat: Mat4::IDENTITY }));
    }

    // Optional tiny red finger cut (ISCO Cap 8!)
    if let Some(fcw) = opt_window("finger_cut_window") {
        timed_pieces.push((
            BoneId::PalmR,
            Some(fcw),
            MeshPiece {
                mesh: beveled_box([0.08, 0.03, 0.03], 0.005, 1.0),
                mat: MaterialSpec::solid("e62e3d", 0.05, 0.40),
                local_mat: trs_deg([0.0, -0.22, -0.05], [0.0; 3], [1.0; 3]),
            },
        ));
    }

    // Optional flour-covered palms (Finn Cap 4!)
    if let Some(flw) = opt_window("flour_window") {
        let fl_mesh = beveled_box([0.46, 0.48, 0.22], 0.04, 1.0);
        let fl_mat = MaterialSpec::solid("fcfaf2", 0.0, 0.80);
        timed_pieces.push((BoneId::PalmL, Some(flw), MeshPiece { mesh: fl_mesh.clone(), mat: fl_mat.clone(), local_mat: trs_deg([0.0, -0.04, -0.04], [0.0; 3], [1.0; 3]) }));
        timed_pieces.push((BoneId::PalmR, Some(flw), MeshPiece { mesh: fl_mesh, mat: fl_mat, local_mat: trs_deg([0.0, -0.04, -0.04], [0.0; 3], [1.0; 3]) }));
    }

    // Optional iron ankle chain (ISCO Cap 4!)
    if let Some(chw) = opt_window("chain_window") {
        let mut cm = CpuMesh::new();
        cm.append_transformed(&torus(0.24, 0.04, 20, 8), trs_deg([0.0, 0.0, -0.74], [0.0; 3], [1.0; 3]));
        for k in 0..5 {
            cm.append_transformed(&torus(0.09, 0.022, 12, 6), trs_deg([0.0, 0.26 + k as f32 * 0.22, -0.78], [0.0, if k % 2 == 1 { 90.0 } else { 0.0 }, 0.0], [1.0; 3]));
        }
        timed_pieces.push((BoneId::LegL, Some(chw), MeshPiece { mesh: cm, mat: MaterialSpec::solid("4a505c", 0.70, 0.35), local_mat: Mat4::IDENTITY }));
    }

    // Optional strawberry jam spots on chest (Kade Cap 5!)
    if opt_bool("jam_spots", false) {
        let mut jm = CpuMesh::new();
        for (jx, jz) in [(-0.14_f32, 0.45_f32), (0.16, 0.35), (0.0, 0.55)] {
            jm.append_transformed(&uv_sphere(0.11, [1.0, 0.45, 1.0], 12, 8, false), trs_deg([jx, -0.24, jz], [0.0; 3], [1.0; 3]));
        }
        pieces.push((BoneId::Torso, MeshPiece { mesh: jm, mat: MaterialSpec::solid("b81428", 0.08, 0.22), local_mat: Mat4::IDENTITY }));
    }

    // Optional soup splash on head (General Cap 6!)
    if let Some(shw) = opt_window("soup_hair_window") {
        timed_pieces.push((
            BoneId::Head,
            Some(shw),
            MeshPiece {
                mesh: beveled_box([0.48, 0.44, 0.10], 0.04, 1.0),
                mat: MaterialSpec::solid("e8b03c", 0.05, 0.35),
                local_mat: trs_deg([0.0, -0.12, 0.56], [0.0; 3], [1.0; 3]),
            },
        ));
    }

    // Optional tower shield on left arm (4 shield soldiers in Cap 3!)
    if opt_bool("shield_l", false) {
        pieces.push((
            BoneId::ArmL,
            MeshPiece {
                mesh: beveled_box([0.68, 0.10, 1.08], 0.02, 1.0),
                mat: MaterialSpec::solid("788294", 0.65, 0.30),
                local_mat: trs_deg([0.0, -0.32, -0.38], [0.0; 3], [1.0; 3]),
            },
        ));
    }

    // 3) Role-specific Hair, Goggles, Wrist Band, Helmets, Cape, Beard, Bandage
    let mut wrist_digit: Option<WristDigitAnim> = None;
    match role {
        "isco" => {
            build_hair_green_flame(&mut pieces);
            build_forehead_goggles(&mut pieces, "3cff92");
            if opt_bool("wrist", true) {
                wrist_digit = Some(build_wrist_band(
                    &mut pieces,
                    'R',
                    "8",
                    "3cff92",
                    opt_u32("flip_at"),
                    opt_u32("cracked_at"),
                ));
            }
        }
        "kade" => {
            build_hair_anime_layered(&mut pieces, &["5c0810", "9e101c", "e01b24", "bd121e", "ff4538"], true, true);
            if opt_bool("wrist", true) {
                let cnt = opt_str("count").unwrap_or_else(|| "50".to_string());
                wrist_digit = Some(build_wrist_band(&mut pieces, 'R', &cnt, "ff9b38", None, None));
            }
            if opt_bool("nose_bandage", false) {
                pieces.push((
                    BoneId::Head,
                    MeshPiece {
                        mesh: beveled_box([0.15, 0.022, 0.052], 0.006, 1.0),
                        mat: MaterialSpec::solid("f7f3e8", 0.0, 0.72),
                        local_mat: trs_deg([0.0, -0.285, 0.24], [0.0; 3], [1.0; 3]),
                    },
                ));
            }
        }
        "yuna" => {
            build_hair_long_silky(&mut pieces, &["72a2cc", "9bc4e6", "cfe9fc", "85b4db", "ebf7ff"], -0.36, true);
            if opt_bool("wrist", true) {
                wrist_digit = Some(build_wrist_band(&mut pieces, 'L', "30", "4cd6ff", None, None));
            }
            if opt_bool("big_helmet", false) {
                build_helmet(&mut pieces, "525966", 1.35);
            }
        }
        "general" => {
            build_hair_long_silky(&mut pieces, &["0b0c12", "141722", "252a3d", "1a1e2e", "363e59"], -0.40, false);
            // Iconic white general cape
            pieces.push((
                BoneId::Torso,
                MeshPiece {
                    mesh: beveled_box([0.82, 0.04, 1.18], 0.012, 1.0),
                    mat: MaterialSpec::solid("ece8df", 0.02, 0.65),
                    local_mat: trs_deg([0.0, 0.258, 0.24], [7.0, 0.0, 0.0], [1.0; 3]),
                },
            ));
        }
        "juez" => {
            build_hair_anime_layered(&mut pieces, &["9aa7bd", "c4cfe0", "edf3fc", "b0bdd1", "ffffff"], false, false);
            build_beard(&mut pieces, "e6ecf5");
        }
        "finn" => {
            build_hair_anime_layered(&mut pieces, &["472612", "73401f", "a35e30", "5e3318", "b87342"], true, false);
            if opt_bool("helmet", false) {
                build_helmet(&mut pieces, "525966", 1.0);
            }
        }
        "rojo" | "azul" => {
            build_hair_anime_layered(&mut pieces, &["241812", "3b2920", "523b2f", "30211a", "614739"], true, false);
            build_helmet(&mut pieces, if role == "rojo" { "4d5460" } else { "334361" }, 1.0);
        }
        "panadero" => {
            build_hair_anime_layered(&mut pieces, &["241810", "3d291c", "593d2b", "332116", "6b4b36"], false, false);
            build_beard(&mut pieces, "3d291c");
        }
        "nina_final" => {
            build_hair_long_silky(&mut pieces, &["1d1829", "2f2742", "4a3e66", "39304f", "5e5080"], -0.28, true);
            build_glasses(&mut pieces);
            wrist_digit = Some(build_wrist_band(&mut pieces, 'R', "8", "41ffbe", Some(0), None));
        }
        _ => {
            if is_fem_alumno {
                build_hair_long_silky(&mut pieces, &["632d18", "964927", "c76c40", "7d3b1f", "db8458"], -0.28, true);
            } else {
                build_hair_anime_layered(&mut pieces, &["261d17", "3f3026", "594538", "33261e", "6e5748"], opt_bool("alt", false), false);
            }
        }
    }

    // 4) Face decal timeline (ISCO uses Baam official PNGs; everyone else uses Anime UGC 1024x1024 PNGs!)
    let anime_pal = match role {
        "isco" => None,
        "kade" => Some("kade"),
        "yuna" => Some("yuna"),
        "general" => Some("gen"),
        "nina_final" => Some("girl"),
        "alumno" if is_fem_alumno => Some("girl"),
        _ => Some("warm"),
    };

    let mut face_keys: Vec<(u32, String)> = Vec::new();
    let raw_faces: Vec<(u32, String)> = if spec.faces.is_empty() {
        vec![(0, "baam_serious_mute".to_string())]
    } else {
        spec.faces.clone()
    };
    for (f, fname) in raw_faces {
        let (key, path) = if let Some(pal) = anime_pal {
            let expr = map_anime_expr(&fname);
            let stem = format!("anime_{pal}_{expr}");
            (format!("aface:{stem}"), ropa2d_dir.join("faces").join(format!("{stem}.png")))
        } else {
            let mapped = map_isco_baam_face(&fname);
            (format!("bface:{mapped}"), faces_dir.join(format!("{mapped}.png")))
        };
        needed_textures.push((key.clone(), path, false));
        face_keys.push((f, key));
    }

    // 5) Hand-held props
    let mut hand_props = Vec::new();
    for pr in &spec.props {
        let bone = if pr.side == "L" { BoneId::PalmL } else { BoneId::PalmR };
        let pcs = build_hand_prop_pieces(
            &pr.model,
            [pr.offset[0] as f32, pr.offset[1] as f32, pr.offset[2] as f32],
            [pr.rotation[0] as f32, pr.rotation[1] as f32, pr.rotation[2] as f32],
            pr.size as f32,
        );
        hand_props.push((bone, pr.window, pcs));
    }

    // 6) Anchors
    let mut anchors = HashMap::new();
    for (aname, aspec) in &spec.anchors {
        anchors.insert(
            aname.clone(),
            (
                BoneId::from_name(&aspec.bone),
                Vec3::new(aspec.offset[0] as f32, aspec.offset[1] as f32, aspec.offset[2] as f32),
            ),
        );
    }

    BuiltActor {
        name: spec.name.clone(),
        stage_origin,
        base_loc: Vec3::new(spec.loc[0] as f32, spec.loc[1] as f32, spec.loc[2] as f32),
        base_yaw: spec.yaw as f32,
        size: spec.size as f32,
        window: spec.window,
        pieces,
        arm_r_burn_swap,
        timed_pieces,
        chest_star: None,
        face_mesh: head_data.face_mesh.clone(),
        face_keys,
        wrist_digit,
        hand_props,
        anchors,
    }
}

/// Evaluate the world-space transform of every bone of an R6 actor at frame `f`!
pub struct BoneTransforms {
    pub root: Mat4,
    pub torso: Mat4,
    pub head: Mat4,
    pub hair_sec: Mat4,
    pub scarf_sec: Mat4,
    pub arm_l: Mat4,
    pub arm_r: Mat4,
    pub leg_l: Mat4,
    pub leg_r: Mat4,
    pub palm_l: Mat4,
    pub palm_r: Mat4,
    pub forearm_l: Mat4,
    pub forearm_r: Mat4,
    pub shin_l: Mat4,
    pub shin_r: Mat4,
}

impl BoneTransforms {
    pub fn get(&self, b: BoneId) -> Mat4 {
        match b {
            BoneId::Root => self.root,
            BoneId::Torso => self.torso,
            BoneId::Head => self.head,
            BoneId::HairSec => self.hair_sec,
            BoneId::ScarfSec => self.scarf_sec,
            BoneId::ArmL => self.arm_l,
            BoneId::ArmR => self.arm_r,
            BoneId::LegL => self.leg_l,
            BoneId::LegR => self.leg_r,
            BoneId::PalmL => self.palm_l,
            BoneId::PalmR => self.palm_r,
            BoneId::ForearmL => self.forearm_l,
            BoneId::ForearmR => self.forearm_r,
            BoneId::ShinL => self.shin_l,
            BoneId::ShinR => self.shin_r,
        }
    }
}

/// World transform of every bone for an evaluated pose.
pub fn compute_bones(stage_origin: Vec3, pose: &EvalActorPose, sec: SecondaryPose) -> BoneTransforms {
    let EvalActorPose { loc, yaw: yaw_deg, root_rot: root_rot_deg, size, .. } = *pose;
    let (torso_rot, head_rot, head_scale) = (pose.torso, pose.head, pose.head_scale);
    let (arm_l_rot, arm_r_rot, legs_rot, foot_lift) = (pose.arm_l, pose.arm_r, pose.legs, pose.foot_lift);
    let (hair_sec_rot, scarf_sec_rot) = (sec.hair_rot, sec.scarf_rot);
    let root = Mat4::from_translation(stage_origin + loc)
        * Mat4::from_rotation_z(yaw_deg.to_radians())
        * Mat4::from_rotation_x(root_rot_deg[0].to_radians())
        * Mat4::from_rotation_y(root_rot_deg[1].to_radians())
        * Mat4::from_scale(Vec3::new(1.0 - pose.squash * 0.5, 1.0 - pose.squash * 0.5, 1.0 + pose.squash) * size);

    let k = pose.build;
    let torso = root * Mat4::from_translation(Vec3::new(0.0, 0.0, k.hip())) * euler_xyz_deg(torso_rot);
    let head = torso
        * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.855 * k.torso))
        * euler_xyz_deg(head_rot)
        * Mat4::from_scale(Vec3::from(head_scale));
    // Secondary hair bone pivots cleanly at the scalp crown root `(0, 0.02, 0.545)` so roots never separate!
    let hair_pivot = Vec3::new(0.0, 0.02, 0.545);
    let hair_sec = head
        * Mat4::from_translation(hair_pivot)
        * euler_xyz_deg(hair_sec_rot)
        * Mat4::from_translation(-hair_pivot);
    // Secondary scarf/collar bone pivots cleanly around neck base `(0, -0.04, 0.80)` in torso-local coords!
    let scarf_pivot = Vec3::new(0.0, -0.04, 0.80 * k.torso);
    let scarf_sec = torso
        * Mat4::from_translation(scarf_pivot)
        * euler_xyz_deg(scarf_sec_rot)
        * Mat4::from_translation(-scarf_pivot);

    let arm_l = torso * Mat4::from_translation(k.shoulder(false) + pose.shoulders[0]) * euler_xyz_deg(arm_l_rot);
    let arm_r = torso * Mat4::from_translation(k.shoulder(true) + pose.shoulders[1]) * euler_xyz_deg(arm_r_rot);
    let bend = |upper: Mat4, joint: f32, deg: f32| {
        upper * Mat4::from_translation(Vec3::new(0.0, 0.0, -joint)) * Mat4::from_rotation_x(deg.to_radians())
    };
    let forearm_l = bend(arm_l, UPPER_ARM * k.arm, -pose.elbows[0]);
    let forearm_r = bend(arm_r, UPPER_ARM * k.arm, -pose.elbows[1]);
    let palm = |arm: Mat4, forearm: Mat4, elbow: f32, wrist: [f32; 3]| {
        let base = if elbow == 0.0 {
            arm * Mat4::from_translation(Vec3::new(0.0, 0.0, -0.753 * k.arm))
        } else {
            forearm * Mat4::from_translation(Vec3::new(0.0, 0.0, -FOREARM * k.arm))
        };
        if wrist == [0.0; 3] {
            base
        } else {
            base * euler_xyz_deg(wrist)
        }
    };
    let palm_l = palm(arm_l, forearm_l, pose.elbows[0], pose.wrist_l);
    let palm_r = palm(arm_r, forearm_r, pose.elbows[1], pose.wrist_r);
    let leg = |side: f32, i: usize| {
        root * Mat4::from_translation(Vec3::new(side * k.hip_x(), 0.0, k.hip() + foot_lift[i]))
            * Mat4::from_rotation_x(legs_rot[i].to_radians())
    };
    let leg_l = leg(-1.0, 0);
    let leg_r = leg(1.0, 1);
    let shin_l = bend(leg_l, THIGH * k.leg, pose.knees[0]);
    let shin_r = bend(leg_r, THIGH * k.leg, pose.knees[1]);
    let thigh = Mat4::from_scale(Vec3::new(1.0 - pose.tuck, 1.0 - pose.tuck, 1.0));
    let (leg_l, leg_r) = (leg_l * thigh, leg_r * thigh);

    BoneTransforms {
        root,
        torso,
        head,
        hair_sec,
        scarf_sec,
        arm_l,
        arm_r,
        leg_l,
        leg_r,
        palm_l,
        palm_r,
        forearm_l,
        forearm_r,
        shin_l,
        shin_r,
    }
}
