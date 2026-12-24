//! Custerk-Grade Storybook 3D Village Worlds, Dynamic 3D Chest Stars, Weather & Warm Village Cast.
//! Pure-Rust procedural PBR geometry with normal-mapped cobblestones, scalloped shingles, arched
//! doorways, stone lighthouse, curved river bridge, lantern garlands & subsurface-shaded R6 cast.

use crate::cast::{BoneId, BuiltActor, MeshPiece};
use crate::materials::{hex_linear, surface, MaterialSpec};
use crate::mesh::{beveled_box, cylinder, hair_lock, torus, trs_deg, uv_sphere, CpuMesh, RigHeadMeshes};
use crate::worlds::{StageLight, StageLighting};
use glam::{Mat4, Vec2, Vec3};
use xrust3d_core::plan::{ResolvedActor, ResolvedStageProp};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherKind {
    Rain,
    Snow,
    Sparks,
}

/// Dynamic 3D glowing chest star attached to an actor's torso (`y = -0.32, z = 0.46`).
#[derive(Clone, Debug)]
pub struct ChestStarSpec {
    pub main_pieces: Vec<MeshPiece>,
    /// Optional separate detachable blue shard on ISCO's patchwork star!
    pub blue_shard_piece: Option<MeshPiece>,
    pub blue_off_at: Option<u32>,
    pub blue_back_at: Option<u32>,
    /// Optional revived radiant star that replaces a cracked/dim star at `revive_at`!
    pub revived_pieces: Vec<MeshPiece>,
    pub revive_at: Option<u32>,
    /// Optional fade-to-zero window `[f0, f1]` (star flickers and shrinks out!).
    pub fade_window: Option<[u32; 2]>,
    /// Optional anxious flicker/tremble window `[f0, f1]`.
    pub tremble_window: Option<[u32; 2]>,
    pub base_scale: f32,
}

/// Faceted low-poly cone (for pine trees, peaked tower roofs, lantern cupolas, etc.).
pub fn cone_mesh(radius_bottom: f32, radius_top: f32, height: f32, segs: u32) -> CpuMesh {
    let mut m = CpuMesh::new();
    let hz = height * 0.5;
    let segs = segs.max(4);
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let b0 = Vec3::new(radius_bottom * a0.cos(), radius_bottom * a0.sin(), -hz);
        let b1 = Vec3::new(radius_bottom * a1.cos(), radius_bottom * a1.sin(), -hz);
        if radius_top <= 0.001 {
            let apex = Vec3::new(0.0, 0.0, hz);
            m.push_tri_flat(b0, b1, apex, Vec2::ZERO, Vec2::X, Vec2::Y);
        } else {
            let t0 = Vec3::new(radius_top * a0.cos(), radius_top * a0.sin(), hz);
            let t1 = Vec3::new(radius_top * a1.cos(), radius_top * a1.sin(), hz);
            m.push_quad_flat(b0, b1, t1, t0, Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y);
        }
        let bc = Vec3::new(0.0, 0.0, -hz);
        m.push_tri_flat(b1, b0, bc, Vec2::ZERO, Vec2::X, Vec2::Y);
    }
    m
}

/// Crisp 3D faceted 5-point glowing crystalline star (or 4-point) oriented in XZ plane facing `-Y`!
pub fn star3d_mesh(outer_r: f32, inner_r: f32, depth: f32, points: usize, missing_quad: bool) -> CpuMesh {
    let mut m = CpuMesh::new();
    let n = points.max(4) * 2;
    let front = Vec3::new(0.0, -depth * 0.5, 0.0);
    let back = Vec3::new(0.0, depth * 0.5, 0.0);
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let ang = std::f32::consts::FRAC_PI_2 - (i as f32 / n as f32) * TAU;
        let mut r = if i % 2 == 0 { outer_r } else { inner_r };
        if missing_quad && (i == 3 || i == 4 || i == 5) {
            r *= 0.24;
        }
        ring.push(Vec3::new(r * ang.cos(), 0.0, r * ang.sin()));
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        m.push_tri_flat(front, b, a, Vec2::ZERO, Vec2::X, Vec2::Y);
        m.push_tri_flat(back, a, b, Vec2::ZERO, Vec2::X, Vec2::Y);
    }
    m
}

/// Each piece has the same outline. Five of these fit around the white core.
fn jewel_point(hex: &str, index: usize) -> MeshPiece {
    let mut mesh = CpuMesh::new();
    let peak = Vec3::new(0.0, -0.035, 0.102);
    let back = Vec3::new(0.0, 0.016, 0.092);
    let rim = [
        Vec3::new(0.0, 0.0, 0.013), Vec3::new(0.068, 0.0, 0.098),
        Vec3::new(0.0, 0.0, 0.255), Vec3::new(-0.068, 0.0, 0.098)
    ];
    for i in 0..4 {
        let (a,b) = (rim[i],rim[(i+1)%4]);
        mesh.push_tri_flat(peak,a,b,Vec2::ZERO,Vec2::X,Vec2::Y);
        mesh.push_tri_flat(back,b,a,Vec2::ZERO,Vec2::X,Vec2::Y);
    }
    MeshPiece {
        mesh, mat: MaterialSpec::emissive(hex,0.18,0.32,1.42),
        local_mat: Mat4::from_rotation_y(index as f32 * TAU / 5.0),
    }
}

/// Pie-wedge sector mesh in XZ plane (for the 3D 5-minute bedroom wall clock!).
pub fn clock_wedge_mesh(radius: f32, angle_deg: f32, thickness: f32) -> CpuMesh {
    let mut m = CpuMesh::new();
    let segs = 12usize;
    let start_rad = std::f32::consts::FRAC_PI_2;
    let sweep = angle_deg.to_radians();
    let fz = -thickness * 0.5;
    let c = Vec3::new(0.0, fz, 0.0);
    for i in 0..segs {
        let a0 = start_rad - sweep * (i as f32 / segs as f32);
        let a1 = start_rad - sweep * ((i + 1) as f32 / segs as f32);
        let p0 = Vec3::new(radius * a0.cos(), fz, radius * a0.sin());
        let p1 = Vec3::new(radius * a1.cos(), fz, radius * a1.sin());
        m.push_tri_flat(c, p0, p1, Vec2::ZERO, Vec2::X, Vec2::Y);
    }
    m
}

struct SvBuilder<'a> {
    origin: Vec3,
    items: Vec<(CpuMesh, MaterialSpec, Mat4)>,
    _assets_dir: &'a Path,
    _needed_textures: &'a mut Vec<(String, PathBuf, bool)>,
}

impl<'a> SvBuilder<'a> {
    fn push(&mut self, mesh: CpuMesh, mat: MaterialSpec, local: Mat4) {
        self.items.push((mesh, mat, Mat4::from_translation(self.origin) * local));
    }

    fn block(&mut self, parent: Mat4, loc: [f32; 3], dims: [f32; 3], mat: MaterialSpec, bevel: f32, rot: [f32; 3], freq: f32) {
        self.push(beveled_box(dims, bevel, freq), mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn ball(&mut self, parent: Mat4, loc: [f32; 3], r: f32, mat: MaterialSpec, scale: [f32; 3]) {
        self.push(uv_sphere(r, scale, 14, 10, false), mat, parent * trs_deg(loc, [0.0; 3], [1.0; 3]));
    }

    fn col(&mut self, parent: Mat4, loc: [f32; 3], r: f32, h: f32, mat: MaterialSpec, rot: [f32; 3], segs: u32) {
        self.push(cylinder(r, h, segs), mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn cone(&mut self, parent: Mat4, loc: [f32; 3], r_bot: f32, r_top: f32, h: f32, mat: MaterialSpec, segs: u32) {
        self.push(cone_mesh(r_bot, r_top, h, segs), mat, parent * trs_deg(loc, [0.0; 3], [1.0; 3]));
    }

    fn into_merged(self) -> Vec<MeshPiece> {
        let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
        for (mesh, mat, lm) in self.items {
            if let Some((_, ex)) = grouped.iter_mut().find(|(m, _)| {
                m.texture == mat.texture
                    && m.surface == mat.surface
                    && (m.wetness - mat.wetness).abs() < 1e-3
                    && (m.detail_scale - mat.detail_scale).abs() < 1e-3
                    && (m.base_color[0] - mat.base_color[0]).abs() < 1e-4
                    && (m.base_color[1] - mat.base_color[1]).abs() < 1e-4
                    && (m.base_color[2] - mat.base_color[2]).abs() < 1e-4
                    && (m.emissive[3] - mat.emissive[3]).abs() < 1e-3
                    && (m.roughness - mat.roughness).abs() < 1e-3
                    && (m.metallic - mat.metallic).abs() < 1e-3
            }) {
                ex.append_transformed(&mesh, lm);
            } else {
                let mut m = CpuMesh::new();
                m.append_transformed(&mesh, lm);
                grouped.push((mat, m));
            }
        }
        grouped
            .into_iter()
            .map(|(mat, mesh)| MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY })
            .collect()
    }
}

fn sv_light(origin: Vec3, loc: [f32; 3], hex: &str, energy: f32, radius: f32) -> StageLight {
    let c = hex_linear(hex);
    StageLight {
        pos: origin + Vec3::from(loc),
        radius,
        color: [c[0], c[1], c[2]],
        energy,
    }
}

/// Lush multi-tiered pine tree with procedural foliage bump & optional glistening snow caps!
fn add_pine_tree(wb: &mut SvBuilder, x: f32, y: f32, scale: f32, snowy: bool) {
    let base = trs_deg([x, y, 0.0], [0.0; 3], [scale; 3]);
    let trunk = MaterialSpec::wood("4e301b");
    let leaf1 = MaterialSpec::foliage(if snowy { "234a3e" } else { "1f5236" });
    let leaf2 = MaterialSpec::foliage(if snowy { "2e5e4e" } else { "2b6944" });
    let leaf3 = MaterialSpec::foliage(if snowy { "38705e" } else { "377c50" });
    let snow = MaterialSpec::snow("eef5ff");
    wb.col(base, [0.0, 0.0, 1.0], 0.24, 2.0, trunk, [0.0; 3], 8);
    wb.cone(base, [0.0, 0.0, 2.15], 1.65, 0.20, 1.95, leaf1.clone(), 8);
    wb.cone(base, [0.0, 0.0, 3.30], 1.35, 0.16, 1.85, leaf2.clone(), 8);
    wb.cone(base, [0.0, 0.0, 4.45], 1.05, 0.12, 1.70, leaf3, 8);
    wb.cone(base, [0.0, 0.0, 5.55], 0.72, 0.0, 1.55, leaf1, 8);
    if snowy {
        wb.cone(base, [0.0, 0.0, 5.80], 0.52, 0.0, 0.98, snow.clone(), 8);
        wb.cone(base, [0.0, 0.0, 4.70], 0.78, 0.36, 0.48, snow.clone(), 8);
        wb.cone(base, [0.0, 0.0, 3.55], 1.02, 0.52, 0.44, snow, 8);
    }
}

/// Hanging festive twilight lantern garland strung between two posts!
fn add_lantern_garland(wb: &mut SvBuilder, p0: Vec3, p1: Vec3, sag: f32, count: usize) {
    let wire = MaterialSpec::solid("232530", 0.65, 0.35);
    let cap = MaterialSpec::solid("2e2824", 0.5, 0.42);
    let cols = ["ffcf66", "ffb65e", "ffd980", "ffaa6b"];
    let segs = count.max(4) + 1;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 / segs as f32;
        let p = p0.lerp(p1, t) - Vec3::Z * (4.0 * t * (1.0 - t) * sag);
        let mid = (prev + p) * 0.5;
        let diff = p - prev;
        let len = diff.length().max(0.05);
        let yaw = diff.y.atan2(diff.x).to_degrees();
        let pitch = (-diff.z).atan2(diff.x.hypot(diff.y)).to_degrees();
        wb.block(Mat4::IDENTITY, [mid.x, mid.y, mid.z], [len, 0.025, 0.025], wire.clone(), 0.003, [0.0, pitch, yaw], 1.0);
        if i < segs {
            let l_col = cols[i % cols.len()];
            let bulb = MaterialSpec::emissive(l_col, 0.0, 0.16, 3.6);
            wb.col(Mat4::IDENTITY, [p.x, p.y, p.z - 0.12], 0.015, 0.22, wire.clone(), [0.0; 3], 6);
            wb.ball(Mat4::IDENTITY, [p.x, p.y, p.z - 0.28], 0.145, bulb, [0.92, 0.92, 1.25]);
            wb.col(Mat4::IDENTITY, [p.x, p.y, p.z - 0.16], 0.095, 0.04, cap.clone(), [0.0; 3], 10);
            wb.col(Mat4::IDENTITY, [p.x, p.y, p.z - 0.40], 0.075, 0.03, cap.clone(), [0.0; 3], 10);
        }
        prev = p;
    }
}

/// Fairytale European storybook cottage with varied architecture (`style`: 0=Bakery, 1=Schoolhouse Cupola, 2=Post Balcony, 3=Side House),
/// arched glowing windows with bloom, shutters, scalloped shingles, stone chimney & custom shop signs!
#[allow(clippy::too_many_arguments)]
fn add_cottage(
    wb: &mut SvBuilder,
    x: f32,
    y: f32,
    wall_hex: &str,
    roof_hex: &str,
    awning_hex: &str,
    snowy: bool,
    lantern_lit: bool,
    style: u8,
) {
    let base = trs_deg([x, y, 0.0], [0.0; 3], [1.0; 3]);
    let wall = MaterialSpec::stucco(wall_hex);
    let stone_base = MaterialSpec::stone("7a7682");
    let wood = MaterialSpec::wood("5e361c");
    let wood_lt = MaterialSpec::wood("85512b");
    let roof = MaterialSpec::shingles(roof_hex);
    let cream = MaterialSpec::stucco("faf0de");
    let shutter_m = MaterialSpec::wood(awning_hex);
    let win_glow = MaterialSpec::emissive("ffb64f", 0.0, 0.48, 0.83);
    let warm_in = MaterialSpec::emissive("f7be6a", 0.0, 0.40, 0.95);
    let iron = MaterialSpec::solid("202533", 0.72, 0.30);
    let brass = MaterialSpec::solid("f0be42", 0.75, 0.24);

    // Varied heights so skyline feels organic & hand-crafted instead of flat boxes!
    let h_body = match style {
        1 => 5.55_f32, // Tall central schoolhouse with cupola!
        2 => 5.20_f32,
        3 => 4.85_f32,
        _ => 5.05_f32,
    };

    // Main body with real recessed glowing doorway cutout (x in [-0.62, +0.62], z in [0, 2.38])
    wb.block(base, [-1.22, 1.65, h_body * 0.5], [1.20, 3.4, h_body], wall.clone(), 0.04, [0.0; 3], 1.0);
    wb.block(base, [1.22, 1.65, h_body * 0.5], [1.20, 3.4, h_body], wall.clone(), 0.04, [0.0; 3], 1.0);
    wb.block(base, [0.0, 1.65, 2.38 + (h_body - 2.38) * 0.5], [1.30, 3.4, h_body - 2.38], wall.clone(), 0.04, [0.0; 3], 1.0);
    // Warm cozy interior room visible behind swinging hinged doors!
    wb.block(base, [0.0, 1.65, 1.28], [1.50, 0.16, 2.55], warm_in, 0.0, [0.0; 3], 1.0);
    wb.block(base, [0.0, 0.75, 0.04], [1.44, 1.65, 0.08], wood_lt.clone(), 0.01, [0.0; 3], 1.0);

    // Weathered stone masonry base plinth & stepping stone threshold
    wb.block(base, [-1.22, -0.09, 0.30], [1.26, 0.20, 0.60], stone_base.clone(), 0.03, [0.0; 3], 1.0);
    wb.block(base, [1.22, -0.09, 0.30], [1.26, 0.20, 0.60], stone_base.clone(), 0.03, [0.0; 3], 1.0);
    wb.block(base, [0.0, -0.18, 0.05], [1.46, 0.42, 0.10], stone_base.clone(), 0.025, [0.0; 3], 1.0);

    // Ornate carved oak timber doorway frame + decorative sculpted keystone ABOVE lintel (100% clear opening!)
    wb.block(base, [-0.67, -0.09, 1.22], [0.15, 0.24, 2.44], wood.clone(), 0.025, [0.0; 3], 1.0);
    wb.block(base, [0.67, -0.09, 1.22], [0.15, 0.24, 2.44], wood.clone(), 0.025, [0.0; 3], 1.0);
    wb.block(base, [0.0, -0.09, 2.46], [1.56, 0.26, 0.17], wood.clone(), 0.025, [0.0; 3], 1.0);
    wb.block(base, [0.0, -0.14, 2.58], [0.34, 0.14, 0.20], stone_base.clone(), 0.025, [0.0; 3], 1.0);

    // Half-timbered storybook crossbeams, diagonal Tudor braces & corbels!
    for sx in [-1.76_f32, 1.76] {
        wb.block(base, [sx, -0.03, h_body * 0.5], [0.19, 0.20, h_body], wood.clone(), 0.02, [0.0; 3], 1.0);
        // Diagonal timber braces on 2nd story
        wb.block(base, [sx * 0.72, -0.04, 3.25], [0.12, 0.14, 1.15], wood.clone(), 0.015, [0.0, if sx < 0.0 { 32.0 } else { -32.0 }, 0.0], 1.0);
    }
    wb.block(base, [0.0, -0.06, 2.84], [3.74, 0.22, 0.18], wood.clone(), 0.025, [0.0; 3], 1.0);
    wb.block(base, [0.0, -0.05, h_body - 0.06], [3.74, 0.24, 0.18], wood.clone(), 0.025, [0.0; 3], 1.0);
    // Decorative corbel brackets under 2nd-story beam
    for cx in [-1.45_f32, -0.75, 0.75, 1.45] {
        wb.block(base, [cx, -0.18, 2.66], [0.14, 0.26, 0.24], wood.clone(), 0.02, [0.0; 3], 1.0);
    }

    // Crisp striped storybook awning over doorway with sleek angled scalloped valance!
    for k in 0..5 {
        let ax = -0.64 + k as f32 * 0.32;
        let am = if k % 2 == 0 { MaterialSpec::cloth(awning_hex) } else { cream.clone() };
        wb.block(base, [ax, -0.48, 2.74], [0.31, 0.90, 0.09], am.clone(), 0.02, [-24.0, 0.0, 0.0], 1.0);
        wb.block(base, [ax, -0.89, 2.52], [0.30, 0.05, 0.16], am, 0.025, [0.0; 3], 1.0);
    }

    // Upper ORNATE ARCHED GLOWING WINDOWS + Wooden Shutters + Flower Boxes!
    let wz = 3.95 + (h_body - 5.05) * 0.35;
    for wx in [-0.94_f32, 0.94] {
        wb.block(base, [wx, -0.06, wz], [0.98, 0.16, 1.24], wood.clone(), 0.025, [0.0; 3], 1.0);
        wb.block(base, [wx, -0.115, wz], [0.78, 0.08, 1.02], win_glow.clone(), 0.015, [0.0; 3], 1.0);
        // Ornate wrought-iron arched window tracery (like ref_4s / ref_17s!)
        wb.block(base, [wx, -0.16, wz], [0.055, 0.04, 1.04], iron.clone(), 0.0, [0.0; 3], 1.0);
        wb.block(base, [wx, -0.16, wz + 0.08], [0.80, 0.04, 0.055], iron.clone(), 0.0, [0.0; 3], 1.0);
        wb.push(torus(0.32, 0.028, 16, 6), iron.clone(), base * trs_deg([wx, -0.16, wz + 0.12], [90.0, 0.0, 0.0], [1.0, 1.0, 0.85]));
        // Flanked painted wooden shutters!
        for sd in [-0.62_f32, 0.62] {
            wb.block(base, [wx + sd, -0.10, wz], [0.24, 0.06, 1.18], shutter_m.clone(), 0.015, [0.0, 0.0, sd * -12.0], 1.0);
        }
        // Flower box with blooming flowers!
        wb.block(base, [wx, -0.22, wz - 0.66], [1.02, 0.24, 0.19], wood_lt.clone(), 0.02, [0.0; 3], 1.0);
        let f_cols = ["ff758f", "ffd455", "f7f2ff"];
        for (fi, fx) in [-0.30_f32, 0.0, 0.30].iter().enumerate() {
            wb.ball(base, [wx + fx, -0.22, wz - 0.50], 0.11, MaterialSpec::foliage("2d8242"), [1.1, 1.0, 0.85]);
            wb.ball(base, [wx + fx, -0.28, wz - 0.44], 0.055, MaterialSpec::solid(f_cols[fi], 0.0, 0.55), [1.0; 3]);
        }
    }

    // Steep sloped SCALLOPED-SHINGLE gable roof + protruding timber rafters & ridge finial!
    let rz = h_body + 0.90;
    wb.block(base, [-1.10, 1.65, rz], [2.62, 4.30, 0.24], roof.clone(), 0.04, [0.0, -39.0, 0.0], 1.0);
    wb.block(base, [1.10, 1.65, rz], [2.62, 4.30, 0.24], roof.clone(), 0.04, [0.0, 39.0, 0.0], 1.0);
    wb.block(base, [0.0, 1.65, rz + 0.82], [0.30, 4.42, 0.26], wood.clone(), 0.03, [0.0; 3], 1.0);
    // Scalloped decorative tile trim along front roof gable eaves
    for k in 0..6 {
        let frac = k as f32 / 5.0;
        let ex = 0.22 + frac * 1.68;
        let ez = rz + 0.72 - frac * 1.40;
        wb.ball(base, [-ex, -0.45, ez], 0.13, roof.clone(), [1.0, 0.7, 0.9]);
        wb.ball(base, [ex, -0.45, ez], 0.13, roof.clone(), [1.0, 0.7, 0.9]);
    }
    // Gable front stucco triangle fill + decorative round attic window!
    wb.block(base, [0.0, 0.10, h_body + 0.58], [2.44, 0.26, 1.28], wall.clone(), 0.03, [0.0; 3], 1.0);
    wb.block(base, [0.0, 0.10, h_body + 1.12], [1.28, 0.26, 0.68], wall, 0.03, [0.0; 3], 1.0);
    wb.push(torus(0.32, 0.05, 16, 6), wood.clone(), base * trs_deg([0.0, -0.08, h_body + 0.68], [90.0, 0.0, 0.0], [1.0; 3]));
    wb.col(base, [0.0, -0.06, h_body + 0.68], 0.28, 0.06, win_glow.clone(), [90.0, 0.0, 0.0], 14);

    if snowy {
        let snow_m = MaterialSpec::snow("f0f6ff");
        wb.block(base, [-1.10, 1.65, rz + 0.16], [2.60, 4.32, 0.16], snow_m.clone(), 0.05, [0.0, -39.0, 0.0], 1.0);
        wb.block(base, [1.10, 1.65, rz + 0.16], [2.60, 4.32, 0.16], snow_m, 0.05, [0.0, 39.0, 0.0], 1.0);
    }

    // Ornate wall iron lantern bracket beside doorway (`x = +1.05, y = -0.38, z = 2.08`)
    wb.block(base, [1.05, -0.22, 2.38], [0.075, 0.46, 0.075], iron.clone(), 0.01, [0.0; 3], 1.0);
    wb.block(base, [1.05, -0.38, 2.24], [0.24, 0.24, 0.06], iron.clone(), 0.01, [0.0; 3], 1.0);
    let bulb_mat = if lantern_lit {
        MaterialSpec::emissive("ffd466", 0.0, 0.16, 3.8)
    } else {
        MaterialSpec::solid("3e4554", 0.25, 0.52)
    };
    wb.block(base, [1.05, -0.38, 2.08], [0.16, 0.16, 0.25], bulb_mat, 0.025, [0.0; 3], 1.0);
    wb.block(base, [1.05, -0.38, 1.94], [0.22, 0.22, 0.05], iron.clone(), 0.01, [0.0; 3], 1.0);

    // House-specific iconic storytelling silhouettes!
    match style {
        0 => {
            // BAKERY: Stone chimney + hanging golden bread loaf shop sign (just like ref_45s!) + oak barrels!
            wb.block(base, [-1.35, 2.2, rz + 0.95], [0.68, 0.68, 1.9], stone_base, 0.04, [0.0; 3], 1.0);
            wb.block(base, [-1.35, 2.2, rz + 1.92], [0.80, 0.80, 0.16], wood.clone(), 0.02, [0.0; 3], 1.0);
            // Hanging wrought-iron bracket & golden bread loaf sign (`x = -1.45, y = -0.58, z = 2.15`)
            wb.block(base, [-1.25, -0.48, 2.34], [0.07, 0.64, 0.07], iron.clone(), 0.01, [0.0; 3], 1.0);
            wb.ball(base, [-1.25, -0.68, 2.04], 0.22, MaterialSpec::solid("eba43c", 0.04, 0.48), [1.35, 0.68, 0.72]);
            // Oak barrel & potted bush
            wb.col(base, [-1.38, -0.48, 0.44], 0.30, 0.88, wood_lt, [0.0; 3], 14);
            wb.block(base, [-1.38, -0.48, 0.66], [0.64, 0.64, 0.055], iron.clone(), 0.01, [0.0; 3], 1.0);
            wb.block(base, [-1.38, -0.48, 0.22], [0.64, 0.64, 0.055], iron, 0.01, [0.0; 3], 1.0);
            wb.col(base, [1.38, -0.44, 0.24], 0.24, 0.46, MaterialSpec::stone("9c5230"), [0.0; 3], 12);
            wb.ball(base, [1.38, -0.44, 0.64], 0.36, MaterialSpec::foliage("2d8242"), [1.0; 3]);
        }
        1 => {
            // SCHOOLHOUSE: Iconic Custerk glowing peaked lantern cupola atop the roof + golden hanging bell!
            let cup_z = rz + 1.05;
            wb.col(base, [0.0, 1.4, cup_z + 0.45], 0.78, 1.05, win_glow, [0.0; 3], 8);
            for k in 0..8 {
                let a = (k as f32 / 8.0) * TAU;
                wb.block(base, [0.80 * a.cos(), 1.4 + 0.80 * a.sin(), cup_z + 0.45], [0.09, 0.09, 1.12], wood.clone(), 0.01, [0.0; 3], 1.0);
            }
            wb.cone(base, [0.0, 1.4, cup_z + 1.55], 1.18, 0.0, 1.35, roof, 8);
            wb.col(base, [0.0, 1.4, cup_z + 2.38], 0.04, 0.42, brass.clone(), [0.0; 3], 8);
            // Hanging school bell outside front
            wb.block(base, [-1.25, -0.48, 2.28], [0.08, 0.54, 0.08], wood, 0.01, [0.0; 3], 1.0);
            wb.cone(base, [-1.25, -0.66, 1.98], 0.22, 0.08, 0.30, brass.clone(), 14);
            wb.ball(base, [-1.25, -0.66, 1.80], 0.065, brass, [1.0; 3]);
        }
        2 => {
            // POST OFFICE: Cozy wooden flower balcony + red village mailbox!
            wb.block(base, [0.0, -0.34, 2.95], [2.45, 0.56, 0.12], wood_lt.clone(), 0.02, [0.0; 3], 1.0);
            wb.block(base, [0.0, -0.58, 3.42], [2.45, 0.08, 0.08], wood.clone(), 0.01, [0.0; 3], 1.0);
            for bx in -4..=4 {
                wb.block(base, [bx as f32 * 0.28, -0.58, 3.18], [0.06, 0.06, 0.46], wood.clone(), 0.01, [0.0; 3], 1.0);
            }
            wb.block(base, [-1.34, -0.58, 0.55], [0.12, 0.12, 1.10], wood, 0.01, [0.0; 3], 1.0);
            wb.block(base, [-1.34, -0.58, 1.24], [0.44, 0.56, 0.40], MaterialSpec::solid("d9323b", 0.18, 0.38), 0.07, [0.0; 3], 1.0);
            wb.block(base, [-1.34, -0.87, 1.28], [0.28, 0.04, 0.06], iron, 0.0, [0.0; 3], 1.0);
        }
        _ => {
            wb.block(base, [1.25, 2.2, rz + 0.85], [0.64, 0.64, 1.75], stone_base, 0.04, [0.0; 3], 1.0);
        }
    }
}

/// Iconic tall weathered stone lantern lighthouse/clocktower rising behind the village (ref_4s.jpg!).
fn add_stone_lighthouse(wb: &mut SvBuilder, x: f32, y: f32, snowy: bool) {
    let base = trs_deg([x, y, 0.0], [0.0; 3], [1.0; 3]);
    let stone = MaterialSpec::stone("8c8794");
    let wood = MaterialSpec::wood("4a2e1d");
    let iron = MaterialSpec::solid("202533", 0.72, 0.30);
    let roof = MaterialSpec::shingles(if snowy { "dce8fa" } else { "344166" });
    let win_glow = MaterialSpec::emissive("ffd068", 0.0, 0.16, 3.4);
    let beacon = MaterialSpec::emissive("ffe28a", 0.0, 0.12, 4.6);

    // Tapered weathered stone tower shaft
    wb.cone(base, [0.0, 0.0, 6.2], 2.55, 1.82, 12.4, stone.clone(), 12);
    // Stone ring ledges
    wb.col(base, [0.0, 0.0, 12.4], 2.15, 0.38, stone, [0.0; 3], 12);
    // Glowing vertical amber lancet windows rising up the stone tower!
    for tz in [4.2_f32, 6.9, 9.6] {
        let y_f = -2.25 + (tz / 12.4) * 0.55;
        wb.block(base, [0.0, y_f, tz], [0.68, 0.16, 1.18], wood.clone(), 0.03, [0.0; 3], 1.0);
        wb.block(base, [0.0, y_f - 0.06, tz], [0.50, 0.10, 0.96], win_glow.clone(), 0.02, [0.0; 3], 1.0);
    }
    // Blazing lantern gallery at top with iron pillars & peaked fairytale shingle roof!
    wb.col(base, [0.0, 0.0, 13.7], 1.50, 2.25, beacon, [0.0; 3], 12);
    for k in 0..8 {
        let a = (k as f32 / 8.0) * TAU;
        wb.block(base, [1.62 * a.cos(), 1.62 * a.sin(), 13.7], [0.14, 0.14, 2.35], iron.clone(), 0.015, [0.0; 3], 1.0);
    }
    wb.push(torus(2.05, 0.07, 20, 8), iron, base * trs_deg([0.0, 0.0, 13.05], [0.0; 3], [1.0; 3]));
    wb.cone(base, [0.0, 0.0, 16.35], 2.48, 0.0, 3.25, roof, 12);
}

/// Ornate Victorian wrought-iron street lamp post casting warm golden light!
fn add_street_lamp(wb: &mut SvBuilder, x: f32, y: f32, lit: bool) {
    let base = trs_deg([x, y, 0.0], [0.0; 3], [1.0; 3]);
    let iron = MaterialSpec::solid("1f2430", 0.72, 0.32);
    let stone = MaterialSpec::stone("7a7682");
    wb.col(base, [0.0, 0.0, 0.25], 0.24, 0.50, stone, [0.0; 3], 8);
    wb.col(base, [0.0, 0.0, 1.95], 0.075, 3.20, iron.clone(), [0.0; 3], 10);
    wb.block(base, [0.0, 0.0, 3.55], [0.34, 0.34, 0.07], iron.clone(), 0.015, [0.0; 3], 1.0);
    let bulb = if lit {
        MaterialSpec::emissive("ffd468", 0.0, 0.15, 4.0)
    } else {
        MaterialSpec::solid("444b5c", 0.2, 0.5)
    };
    wb.col(base, [0.0, 0.0, 3.82], 0.17, 0.44, bulb, [0.0; 3], 8);
    wb.cone(base, [0.0, 0.0, 4.18], 0.28, 0.04, 0.26, iron, 8);
}

/// Build any `star_*` world stage. Returns `Some((pieces, lighting, weather))` if handled!
pub fn try_build_star_stage(
    kind: &str,
    origin: Vec3,
    assets_dir: &Path,
    needed_textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<(Vec<MeshPiece>, StageLighting, Option<WeatherKind>)> {
    if !kind.starts_with("star_") {
        return None;
    }

    let mut wb = SvBuilder {
        origin,
        items: Vec::new(),
        _assets_dir: assets_dir,
        _needed_textures: needed_textures,
    };
    let mut lighting = StageLighting::default();
    let mut weather = None;

    match kind {
        "star_village_dusk" | "star_village_rain" | "star_village_snow" | "star_village_dawn" => {
            let snowy = kind == "star_village_snow";
            let rainy = kind == "star_village_rain";
            let dawn = kind == "star_village_dawn";

            // 1) Ground: Procedural beveled wet cobblestones (with raindrop ripples in storm!) OR sparkling snow!
            let ground = if snowy {
                MaterialSpec::snow("e6f0ff")
            } else if rainy {
                MaterialSpec::cobble("666a82", 0.94)
            } else if dawn {
                MaterialSpec::cobble("bfa896", 0.18)
            } else {
                MaterialSpec::cobble("a6968e", 0.26)
            };
            wb.block(Mat4::IDENTITY, [0.0, 2.0, -0.15], [42.0, 38.0, 0.30], ground, 0.0, [0.0; 3], 1.0);

            // Grass / snowy meadows framing plaza edges + weathered stone curbs
            let verge = if snowy {
                MaterialSpec::snow("dce9fa")
            } else {
                MaterialSpec::foliage(if rainy { "204032" } else { "326b3f" })
            };
            let curb = MaterialSpec::stone("847e88");
            wb.block(Mat4::IDENTITY, [-14.0, 4.0, -0.04], [11.5, 30.0, 0.18], verge.clone(), 0.05, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [14.0, 4.0, -0.04], [11.5, 30.0, 0.18], verge, 0.05, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-8.25, -2.5, 0.06], [0.35, 16.0, 0.16], curb.clone(), 0.03, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [8.25, -2.5, 0.06], [0.35, 16.0, 0.16], curb, 0.03, [0.0; 3], 1.0);

            // 2) 3 HERO STORYBOOK VILLAGE COTTAGES (exact doorway anchors x=-3.8, 0.0, +3.8 at y=3.4!)
            if dawn {
                // The walk home opens onto a meadow beyond the last row of shops.
                for side in [-1.0,1.0] {
                    wb.block(Mat4::IDENTITY,[side*6.95,6.1,-0.05],[8.6,11.0,0.17], MaterialSpec::foliage("84994e"),0.08,[0.0;3],1.0);
                    for i in 0..55 {
                        let t = i as f32;
                        let x = side*(2.84+0.38*(t*2.83).sin().abs()+0.64*(t*0.49).sin().abs());
                        let y = 0.75+t*0.17;
                        let h = 0.15+0.065*(t*2.14).cos();
                        wb.cone(Mat4::IDENTITY,[x,y,h],0.085,0.01,h*2.0,MaterialSpec::foliage("578143"),5);
                        if i%3==0 {
                            wb.ball(Mat4::IDENTITY,[x,y,2.0*h],0.065,MaterialSpec::cloth(if i%2==0 {"ffdea1"} else {"eb9595"}),[1.1,1.0,0.75]);
                        }
                    }
                    for i in 0..7 {
                        let y = 3.35+i as f32*1.35;
                        wb.block(Mat4::IDENTITY,[side*3.82,y,0.56],[0.14,0.14,1.12],MaterialSpec::wood("9c6649"),0.02,[0.0;3],1.0);
                        wb.ball(Mat4::IDENTITY,[side*3.82,y,1.13],0.115,MaterialSpec::solid("e9be78",0.48,0.34),[1.0;3]);
                    }
                    for z in [0.46,0.90] {
                        wb.block(Mat4::IDENTITY,[side*3.82,7.40,z],[0.1,8.10,0.12],MaterialSpec::wood("aa7651"),0.02,[0.0;3],1.0);
                    }
                }
                wb.ball(Mat4::IDENTITY,[-3.4,20.0,5.88],1.73,MaterialSpec::emissive("ffcd73",0.0,0.5,2.8),[1.0;3]);
            } else {
                add_cottage(&mut wb, -3.8, 3.4, "f2dfc6", "2c5fa8", "2b74d1", snowy, !rainy, 0);
                add_cottage(&mut wb, 0.0, 3.4, "f7debe", "c78524", "e8aa2c", snowy, true, 1);
                add_cottage(&mut wb, 3.8, 3.4, "f0d3c2", "a8333a", "d63842", snowy, true, 2);
            }

            // 3) Flanking village cottages & background neighborhood rooftops for deep 3D town feel!
            add_cottage(&mut wb, -8.5, 5.2, "e8d4c4", "347056", "348c62", snowy, true, 3);
            add_cottage(&mut wb, 8.5, 5.2, "edd6cf", "5c428c", "7c59b8", snowy, true, 3);
            add_cottage(&mut wb, -6.4, 10.6, "f0d9c0", "a3483b", "c75842", snowy, true, 1);
            add_cottage(&mut wb, 7.6, 11.2, "e6d4cc", "2f6694", "3a7db8", snowy, true, 0);

            // 4) Majestic weathered stone lighthouse rising behind right-center (`ref_4s.jpg`!)
            add_stone_lighthouse(&mut wb, 2.4, 13.8, snowy);

            // 5) Ornate street lamp posts + glowing overhead fairy-lantern garlands!
            add_street_lamp(&mut wb, -9.1, -1.2, true);
            add_street_lamp(&mut wb, 6.2, -1.2, true);
            add_street_lamp(&mut wb, -6.2, 3.0, !rainy);
            add_street_lamp(&mut wb, 6.2, 3.0, true);
            if !dawn {
                add_lantern_garland(&mut wb, Vec3::new(-6.2, 2.9, 3.95), Vec3::new(0.0, 2.8, 4.35), 0.42, 4);
                add_lantern_garland(&mut wb, Vec3::new(0.0, 2.8, 4.35), Vec3::new(6.2, 2.9, 3.95), 0.42, 4);
            }

            // 6) Multi-layered mountain pine forest silhouettes fading softly into twilight mist!
            let pines = [
                (-13.2, 10.5, 1.75), (-9.8, 12.8, 2.05), (-5.2, 15.2, 2.25),
                (-1.8, 16.5, 2.45), (5.8, 15.8, 2.35), (9.8, 13.2, 2.10), (13.4, 10.2, 1.80),
                (-15.0, 17.5, 2.85), (-10.5, 19.8, 3.10), (-6.2, 21.5, 3.25),
                (-1.0, 22.8, 3.40), (4.6, 22.0, 3.20), (9.4, 20.2, 3.00), (14.8, 17.5, 2.80),
                (-12.8, 2.2, 1.35), (12.8, 2.2, 1.35),
                (-10.8, -5.8, 1.30), (10.8, -5.8, 1.30),
                (-6.5, -10.0, 1.45), (0.0, -11.0, 1.50), (6.5, -10.0, 1.45),
            ];
            for &(px, py, ps) in &pines {
                let height = if dawn && px < 1.0 && px > -8.0 { ps * 0.18 } else if dawn { ps * 0.50 } else { ps };
                add_pine_tree(&mut wb, px, py, height, snowy);
            }

            // 7) Rich Twilight / Storm / Winter / Golden Dawn Lighting + Weather
            if rainy {
                lighting.sun_dir = Vec3::new(-0.32, -0.50, 0.80).normalize();
                lighting.sun_color = [0.64, 0.78, 1.0];
                lighting.sun_energy = 1.05;
                lighting.sky_color = [0.22, 0.30, 0.56];
                lighting.sky_strength = 0.82;
                lighting.ground_color = [0.20, 0.24, 0.38];
                lighting.shadow_strength = 0.55;
                lighting.lights.push(sv_light(origin, [0.0, 2.2, 2.7], "ffbd59", 2.4, 10.0));
                lighting.lights.push(sv_light(origin, [3.8, 2.2, 2.7], "ffbd59", 2.2, 9.5));
                lighting.lights.push(sv_light(origin, [-6.2, -1.2, 3.8], "ffca6b", 1.8, 10.0));
                lighting.lights.push(sv_light(origin, [6.2, -1.2, 3.8], "ffca6b", 1.8, 10.0));
                lighting.lights.push(sv_light(origin, [0.0, -2.8, 4.6], "88b0f0", 1.4, 16.0));
                weather = Some(WeatherKind::Rain);
            } else if snowy {
                lighting.sun_dir = Vec3::new(-0.28, -0.52, 0.80).normalize();
                lighting.sun_color = [0.78, 0.88, 1.0];
                lighting.sun_energy = 1.18;
                lighting.sky_color = [0.24, 0.34, 0.64];
                lighting.sky_strength = 0.88;
                lighting.ground_color = [0.40, 0.48, 0.68];
                lighting.shadow_strength = 0.58;
                lighting.lights.push(sv_light(origin, [-3.8, 2.2, 2.7], "ffc266", 2.6, 10.0));
                lighting.lights.push(sv_light(origin, [0.0, 2.2, 2.7], "ffc266", 2.6, 10.0));
                lighting.lights.push(sv_light(origin, [3.8, 2.2, 2.7], "ffc266", 2.3, 10.0));
                lighting.lights.push(sv_light(origin, [0.0, -3.2, 4.8], "9bc0f5", 1.4, 16.0));
                weather = Some(WeatherKind::Snow);
            } else if dawn {
                lighting.sun_dir = Vec3::new(-0.15, 1.0, 0.20).normalize();
                lighting.sun_color = [1.0, 0.82, 0.56];
                lighting.sun_energy = 2.35;
                lighting.sky_color = [1.0, 0.57, 0.48];
                lighting.sky_strength = 0.96;
                lighting.ground_color = [0.64, 0.48, 0.38];
                lighting.shadow_strength = 0.72;
                lighting.lights.push(sv_light(origin, [0.0, -4.5, 4.8], "ffe6c2", 1.8, 16.0));
                lighting.lights.push(sv_light(origin, [0.0, 2.8, 3.6], "ffca78", 1.6, 13.0));
                weather = Some(WeatherKind::Sparks);
            } else {
                // Iconic Custerk Blox dreamy peach-violet twilight dusk!
                lighting.sun_dir = Vec3::new(-0.42, -0.58, 0.60).normalize();
                lighting.sun_color = [1.0, 0.84, 0.64];
                lighting.sun_energy = 1.85;
                lighting.sky_color = [0.58, 0.48, 0.82];
                lighting.sky_strength = 0.92;
                lighting.ground_color = [0.44, 0.34, 0.44];
                lighting.shadow_strength = 0.68;
                lighting.lights.push(sv_light(origin, [-3.8, 2.2, 2.8], "ffc266", 2.3, 10.0));
                lighting.lights.push(sv_light(origin, [0.0, 2.2, 2.8], "ffc266", 2.3, 10.0));
                lighting.lights.push(sv_light(origin, [3.8, 2.2, 2.8], "ffc266", 2.2, 10.0));
                lighting.lights.push(sv_light(origin, [0.0, -4.5, 5.2], "ffe8cc", 1.5, 16.0));
                lighting.lights.push(sv_light(origin, [0.0, 0.5, 4.2], "ffd17a", 1.4, 12.0));
            }
        }

        "star_bridge_dusk" => {
            // Iconic Custerk Arched Stone River Bridge with glowing lantern boats & reflections (`ref_17s.jpg`!)
            let water = MaterialSpec::water("132756");
            let cobble = MaterialSpec::cobble("9c949c", 0.32);
            let stone = MaterialSpec::stone("847e8c");
            let iron = MaterialSpec::solid("1e2330", 0.72, 0.30);
            let brass = MaterialSpec::solid("f0be42", 0.75, 0.24);
            let lantern = MaterialSpec::emissive("ffd466", 0.0, 0.14, 4.0);

            // Shimmering reflective twilight river
            wb.block(Mat4::IDENTITY, [0.0, 2.0, -1.72], [44.0, 42.0, 0.22], water, 0.0, [0.0; 3], 1.0);
            // Weathered stone canal quay walls flanking the river (`x < -5.2` and `x > +5.2`)
            wb.block(Mat4::IDENTITY, [-10.0, 2.0, -0.52], [9.6, 28.0, 2.3], stone.clone(), 0.08, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [10.0, 2.0, -0.52], [9.6, 28.0, 2.3], stone.clone(), 0.08, [0.0; 3], 1.0);
            // Cobblestone canal embankments
            wb.block(Mat4::IDENTITY, [-10.0, 2.0, 0.64], [9.5, 28.0, 0.14], cobble.clone(), 0.03, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [10.0, 2.0, 0.64], [9.5, 28.0, 0.14], cobble.clone(), 0.03, [0.0; 3], 1.0);

            // Graceful Arched Stone Bridge (`x in [-5.6, +5.6]`, flat top at z=0.0 for clean walking + curved stone arch below!)
            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.14], [11.6, 3.05, 0.28], cobble, 0.04, [0.0; 3], 1.0);
            for k in 0..11 {
                let frac = (k as f32 / 10.0) * 2.0 - 1.0; // -1..+1
                let bx = frac * 4.85;
                let arch_drop = (1.0 - frac * frac) * 0.85; // highest clearance in center!
                let arch_z = -0.95 + arch_drop * 0.55;
                let h_seg = 1.65 - arch_drop;
                wb.block(Mat4::IDENTITY, [bx, 0.0, arch_z - h_seg * 0.35], [1.08, 3.16, h_seg.max(0.32)], stone.clone(), 0.05, [0.0; 3], 1.0);
            }
            // Sculpted stone bridge arch rim trim facing camera & back
            for sy in [-1.52_f32, 1.52] {
                for k in 0..13 {
                    let frac = (k as f32 / 12.0) * 2.0 - 1.0;
                    let bx = frac * 5.0;
                    let bz = -0.35 - frac * frac * 0.95;
                    let tilt = frac * 22.0;
                    wb.block(Mat4::IDENTITY, [bx, sy, bz], [0.96, 0.22, 0.42], stone.clone(), 0.05, [0.0, tilt, 0.0], 1.0);
                }
                // Curved black wrought-iron railings + ornate brass posts + glowing bridge lamps!
                wb.block(Mat4::IDENTITY, [0.0, sy * 0.92, 0.96], [11.4, 0.08, 0.08], iron.clone(), 0.01, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, sy * 0.92, 0.78], [11.4, 0.05, 0.05], iron.clone(), 0.01, [0.0; 3], 1.0);
                for bx in -5..=5 {
                    let px = bx as f32 * 1.08;
                    wb.block(Mat4::IDENTITY, [px, sy * 0.92, 0.48], [0.07, 0.07, 0.96], iron.clone(), 0.01, [0.0; 3], 1.0);
                    if bx % 2 == 0 {
                        wb.ball(Mat4::IDENTITY, [px, sy * 0.92, 1.03], 0.065, brass.clone(), [1.0; 3]);
                    }
                }
                for lx in [-4.94_f32, 4.94] {
                    wb.col(Mat4::IDENTITY, [lx, sy * 0.92, 1.48], 0.085, 2.95, iron.clone(), [0.0; 3], 10);
                    wb.col(Mat4::IDENTITY, [lx, sy * 0.92, 3.05], 0.18, 0.36, lantern.clone(), [0.0; 3], 8);
                    wb.cone(Mat4::IDENTITY, [lx, sy * 0.92, 3.34], 0.26, 0.03, 0.24, iron.clone(), 8);
                }
            }

            // 10 Sculpted Curved Wooden Lantern Boats floating on the shimmering river below (`ref_17s.jpg`!)
            for &(fx, fy, yaw, boat_hex) in &[
                (-2.1, -3.1, 24.0, "d96846"), (0.5, -4.3, -18.0, "3d7ec4"), (2.6, -2.7, 32.0, "e8ad38"),
                (-1.0, -2.1, -12.0, "8d5ac4"), (1.9, -4.8, 16.0, "d96846"),
                (-1.4, 3.4, 15.0, "8d5ac4"), (1.6, 4.4, -22.0, "3d7ec4"), (-3.0, 5.4, 28.0, "d96846"),
                (0.2, 2.6, -8.0, "e8ad38"), (3.1, 3.8, 20.0, "38a368"),
            ] {
                let bmat = MaterialSpec::wood(boat_hex);
                let bt = trs_deg([fx, fy, -1.52], [0.0, 0.0, yaw], [1.0; 3]);
                // Tapered sculpted wooden boat hull
                wb.ball(bt, [0.0, 0.0, 0.0], 0.32, bmat, [1.65, 0.88, 0.42]);
                wb.col(bt, [0.0, 0.0, 0.32], 0.028, 0.56, iron.clone(), [0.0; 3], 8);
                wb.col(bt, [0.0, 0.0, 0.62], 0.14, 0.26, lantern.clone(), [0.0; 3], 8);
                wb.cone(bt, [0.0, 0.0, 0.80], 0.19, 0.02, 0.14, iron.clone(), 8);
            }

            // Half-timbered lakeside fairytale houses on BOTH canal banks + stone lighthouse + misty pine mountain ridge!
            add_cottage(&mut wb, -7.8, 2.2, "f2dfc6", "2c5fa8", "2b74d1", false, true, 1);
            add_cottage(&mut wb, 7.8, 2.2, "f5d9b8", "a8333a", "d63842", false, true, 2);
            add_cottage(&mut wb, -8.4, 7.8, "ead4c4", "c78524", "e8aa2c", false, true, 0);
            add_cottage(&mut wb, 8.4, 7.8, "edd6cf", "5c428c", "7c59b8", false, true, 3);
            add_stone_lighthouse(&mut wb, -4.6, 14.5, false);

            for &(px, py, ps) in &[
                (-6.5, 13.5, 2.1), (-2.2, 15.0, 2.3), (1.8, 15.8, 2.5), (6.2, 14.2, 2.2),
                (-10.5, 17.5, 2.8), (-4.5, 19.5, 3.1), (0.0, 20.5, 3.3), (4.8, 19.5, 3.0), (10.5, 17.5, 2.8),
            ] {
                add_pine_tree(&mut wb, px, py, ps, false);
            }

            lighting.sun_dir = Vec3::new(-0.35, -0.55, 0.62).normalize();
            lighting.sun_color = [1.0, 0.84, 0.64];
            lighting.sun_energy = 1.75;
            lighting.sky_color = [0.56, 0.48, 0.82];
            lighting.sky_strength = 0.92;
            lighting.ground_color = [0.36, 0.36, 0.54];
            lighting.shadow_strength = 0.65;
            lighting.lights.push(sv_light(origin, [-3.4, -1.35, 3.0], "ffc66b", 2.4, 11.0));
            lighting.lights.push(sv_light(origin, [3.4, -1.35, 3.0], "ffc66b", 2.4, 11.0));
            lighting.lights.push(sv_light(origin, [-2.1, -3.1, -0.6], "ffd266", 1.8, 7.0));
            lighting.lights.push(sv_light(origin, [0.5, -4.3, -0.6], "ffd266", 1.8, 7.0));
            lighting.lights.push(sv_light(origin, [2.6, -2.7, -0.6], "ffd266", 1.8, 7.0));
            lighting.lights.push(sv_light(origin, [0.0, -4.0, 3.8], "ffe6c4", 1.5, 15.0));
        }

        "star_bakery_warm" | "star_bakery_dim" => {
            let dim = kind == "star_bakery_dim";
            let floor = MaterialSpec::wood("b8804e");
            let wall = MaterialSpec::stucco("f2dec2");
            let beam = MaterialSpec::wood("5e351a");
            let brick = MaterialSpec::stone("b56045");
            let blue_tile = MaterialSpec::stucco("2e6cb0");
            let bread = MaterialSpec::solid("e69c38", 0.02, 0.52);
            let sack = MaterialSpec::cloth("ebe0cc");
            let ember = MaterialSpec::emissive("ffa536", 0.0, 0.20, if dim { 1.1 } else { 3.2 })
                .with_surface(surface::FIRE,1.0,0.0);

            // Warm oak floor, hand-plastered walls & rustic exposed rafters!
            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [12.0, 12.0, 0.30], floor, 0.0, [0.0; 3], 1.0);
            // Back wall with open arched village doorway on left (`x in [-3.1, -1.7], z in [0..2.45]`)
            wb.block(Mat4::IDENTITY, [-4.55, 3.8, 2.7], [2.9, 0.32, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [2.15, 3.8, 2.7], [7.7, 0.32, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-2.40, 3.8, 3.92], [1.6, 0.32, 2.95], wall.clone(), 0.0, [0.0; 3], 1.0);
            // Wood wainscoting along lower walls
            wb.block(Mat4::IDENTITY, [2.15, 3.60, 0.52], [7.5, 0.08, 1.04], beam.clone(), 0.02, [0.0; 3], 1.0);
            // Arched doorway trim + outside twilight/rain view
            wb.block(Mat4::IDENTITY, [-3.15, 3.74, 1.24], [0.15, 0.38, 2.48], beam.clone(), 0.025, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-1.65, 3.74, 1.24], [0.15, 0.38, 2.48], beam.clone(), 0.025, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-2.40, 3.74, 2.48], [1.72, 0.38, 0.17], beam.clone(), 0.025, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-2.4, 7.8, 2.2], [6.2, 0.20, 5.4], MaterialSpec::emissive(if dim { "213257" } else { "62528a" }, 0.0, 0.6, 0.90), 0.0, [0.0; 3], 1.0);
            add_pine_tree(&mut wb, -2.5, 6.4, 0.85, false);

            // Side walls & timber rafters
            wb.block(Mat4::IDENTITY, [-5.4, 0.0, 2.7], [0.30, 12.0, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [5.4, 0.0, 2.7], [0.30, 12.0, 5.4], wall, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 5.15], [12.0, 12.0, 0.24], MaterialSpec::stucco("ead5b7"), 0.0, [0.0; 3], 1.0);
            for by in [-2.6_f32, -0.4, 1.8, 3.4] {
                wb.block(Mat4::IDENTITY, [0.0, by, 4.92], [11.2, 0.25, 0.25], beam.clone(), 0.025, [0.0; 3], 1.0);
            }

            // Hero rustic stone/brick bread oven on back-right (`x = +1.4, y = 3.1`) with blazing arch!
            wb.block(Mat4::IDENTITY, [1.4, 3.1, 1.55], [2.45, 1.28, 3.1], brick.clone(), 0.07, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [1.4, 3.2, 3.65], [1.12, 0.96, 2.1], brick, 0.05, [0.0; 3], 1.0);
            // Firebox with a brick arch, dark reveal, glowing coals and split logs.
            wb.block(Mat4::IDENTITY, [1.4, 2.44, 1.20], [1.15, 0.14, 0.65], ember.clone(), 0.06, [0.0; 3], 1.0);
            wb.col(Mat4::IDENTITY, [1.4, 2.44, 1.50], 0.575, 0.14, ember, [90.0,0.0,0.0], 24);
            let surround = MaterialSpec::stone("78442e");
            for i in 0..13 {
                let angle = (i as f32 - 6.0) * std::f32::consts::PI / 13.0;
                wb.block(Mat4::IDENTITY, [1.4+0.69*angle.sin(),2.36,1.50+0.69*angle.cos()],
                    [0.16,0.28,0.26],surround.clone(),0.016,[0.0,angle.to_degrees(),0.0],1.0);
            }
            for sign in [-1.0,1.0] {
                wb.block(Mat4::IDENTITY,[1.4+sign*0.68,2.36,1.21],[0.24,0.29,0.60],surround.clone(),0.018,[0.0;3],1.0);
                wb.col(Mat4::IDENTITY,[1.4+sign*0.18,2.30,1.07],0.09,0.74,beam.clone(),[0.0,90.0+sign*12.0,0.0],10);
            }
            for z in [1.64,2.31,2.98] {
                wb.block(Mat4::IDENTITY,[-0.74,3.36,z],[1.68,0.48,0.10],beam.clone(),0.015,[0.0;3],1.0);
                for x in [-1.27,-0.75,-0.23] {
                    wb.ball(Mat4::IDENTITY,[x,3.33,z+0.18],0.21,bread.clone(),[1.13,0.91,0.70]);
                    for cut in [-0.08,0.04] {
                        wb.ball(Mat4::IDENTITY,[x+cut,3.24,z+0.295],0.038,MaterialSpec::cloth("ffe19c"),[0.48,2.48,0.7]);
                    }
                }
            }
            wb.block(Mat4::IDENTITY, [1.4, 2.40, 0.88], [1.62, 0.40, 0.16], MaterialSpec::stone("7a736e"), 0.03, [0.0; 3], 1.0);
            // Cozy flour sacks beside oven
            wb.ball(Mat4::IDENTITY, [-0.15, 3.05, 0.34], 0.32, sack.clone(), [1.0, 0.9, 1.25]);
            wb.ball(Mat4::IDENTITY, [-0.62, 3.20, 0.28], 0.26, sack, [1.0, 0.9, 1.15]);

            // Bread shelves on right wall (`x = +4.65`)
            for sz in [1.45_f32, 2.25, 3.05] {
                wb.block(Mat4::IDENTITY, [4.65, 1.0, sz], [0.65, 4.6, 0.09], beam.clone(), 0.015, [0.0; 3], 1.0);
                for ly in [-0.7_f32, 0.3, 1.3, 2.3] {
                    wb.ball(Mat4::IDENTITY, [4.58, ly, sz + 0.18], 0.22, bread.clone(), [1.0, 1.25, 0.72]);
                }
            }

            // Blue baker counter along RIGHT wall (`x = +3.15`) leaving center floor 100% open!
            wb.block(Mat4::IDENTITY, [3.15, 0.85, 0.54], [1.05, 3.40, 1.08], blue_tile, 0.035, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [3.15, 0.85, 1.12], [1.18, 3.55, 0.12], MaterialSpec::wood("a86b36"), 0.025, [0.0; 3], 1.0);
            for by in [-0.25_f32, 1.85] {
                wb.ball(Mat4::IDENTITY, [3.15, by, 1.30], 0.22, bread.clone(), [0.95, 1.2, 0.72]);
            }
            // Hanging copper-iron pendant lamps casting dreamy golden bloom!
            for lx in [-1.2_f32, 1.6] {
                wb.col(Mat4::IDENTITY, [lx, 0.6, 4.15], 0.03, 1.5, MaterialSpec::solid("22252e", 0.65, 0.35), [0.0; 3], 8);
                wb.cone(Mat4::IDENTITY, [lx, 0.6, 3.38], 0.32, 0.12, 0.24, MaterialSpec::solid("b86f3b", 0.55, 0.32), 12);
                wb.ball(Mat4::IDENTITY, [lx, 0.6, 3.22], 0.14, MaterialSpec::emissive("ffd470", 0.0, 0.15, if dim { 1.35 } else { 3.6 }), [1.0; 3]);
            }

            if dim {
                lighting.sun_energy = 0.38;
                lighting.sky_color = [0.24, 0.32, 0.56];
                lighting.sky_strength = 0.58;
                lighting.ground_color = [0.22, 0.20, 0.28];
                lighting.shadow_strength = 0.58;
                lighting.lights.push(sv_light(origin, [1.4, 2.0, 2.2], "ff8e3c", 2.0, 9.5));
                lighting.lights.push(sv_light(origin, [-0.5, -2.5, 3.6], "94b8f2", 1.55, 13.0));
                lighting.lights.push(sv_light(origin, [0.5, 0.2, 2.2], "ffe1b8", 1.45, 10.5));
            } else {
                lighting.sun_energy = 0.95;
                lighting.sky_color = [0.70, 0.58, 0.76];
                lighting.sky_strength = 0.68;
                lighting.ground_color = [0.48, 0.36, 0.28];
                lighting.shadow_strength = 0.62;
                lighting.lights.push(sv_light(origin, [1.4, 2.0, 2.2], "ffa84c", 2.6, 10.5));
                lighting.lights.push(sv_light(origin, [0.0, -2.6, 3.8], "fff0d8", 2.15, 14.0));
                lighting.lights.push(sv_light(origin, [-1.5, 1.0, 3.0], "ffd896", 1.55, 11.5));
            }
        }

        "star_home_warm" => {
            let floor = MaterialSpec::wood("b8804e");
            let wall = MaterialSpec::stucco("d8e3dc");
            let beam = MaterialSpec::wood("5e361c");
            let counter = MaterialSpec::stucco("467067");
            let curtain = MaterialSpec::cloth("ebd7c2");

            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [12.0, 12.0, 0.30], floor, 0.0, [0.0; 3], 1.0);
            // Back wall with cozy twilight window + soft curtains + framed family picture!
            wb.block(Mat4::IDENTITY, [-3.6, 3.4, 2.7], [5.0, 0.30, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [3.6, 3.4, 2.7], [5.0, 0.30, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 3.4, 0.68], [2.4, 0.30, 1.38], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 3.4, 4.38], [2.4, 0.30, 2.05], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 3.32, 2.35], [0.08, 0.14, 2.02], beam.clone(), 0.015, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 3.32, 2.35], [2.22, 0.14, 0.08], beam.clone(), 0.015, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 3.30, 1.36], [2.36, 0.24, 0.10], beam.clone(), 0.02, [0.0; 3], 1.0);
            // Draped curtains flanking window
            for cx in [-1.22_f32, 1.22] {
                wb.block(Mat4::IDENTITY, [cx, 3.16, 2.35], [0.36, 0.14, 2.25], curtain.clone(), 0.05, [0.0; 3], 1.0);
            }
            // Framed warm family portrait on left wall (`x = -2.3, y = 3.22, z = 2.35`)
            wb.block(Mat4::IDENTITY, [-2.3, 3.22, 2.35], [0.92, 0.08, 0.74], beam.clone(), 0.02, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-2.3, 3.18, 2.35], [0.76, 0.04, 0.58], MaterialSpec::stucco("f2d4b8"), 0.01, [0.0; 3], 1.0);
            wb.ball(Mat4::IDENTITY, [-2.3, 3.15, 2.35], 0.12, MaterialSpec::emissive("ffe285", 0.0, 0.2, 1.2), [1.0, 0.3, 1.0]);

            // Small everyday objects give the kitchen a scale behind the dialogue.
            for (x, h, color) in [(-1.88,0.40,"d37d4d"),(-1.54,0.28,"efc287"),(1.40,0.32,"69a4a2"),(1.79,0.46,"e9ae51")] {
                wb.col(Mat4::IDENTITY,[x,2.74,1.08+h*0.5],0.14,h,MaterialSpec::solid(color,0.03,0.34),[0.0;3],18);
                wb.col(Mat4::IDENTITY,[x,2.74,1.095+h],0.15,0.045,beam.clone(),[0.0;3],18);
                wb.ball(Mat4::IDENTITY,[x,2.74,1.14+h],0.046,beam.clone(),[1.0;3]);
            }
            for x in [-1.62,1.62] {
                for z in [1.86,2.47,3.08] {
                    wb.block(Mat4::IDENTITY,[x,3.15,z],[0.46,0.31,0.055],beam.clone(),0.012,[0.0;3],1.0);
                    wb.col(Mat4::IDENTITY,[x,3.1,z+0.21],0.18,0.065,MaterialSpec::solid("fff1ca",0.0,0.32),[86.0,0.0,0.0],20);
                    wb.push(torus(0.145,0.011,20,6),MaterialSpec::cloth("39877e"),trs_deg([x,3.06,z+0.21],[86.0,0.0,0.0],[1.0;3]));
                }
            }
            // Night sky + moon + pines outside window
            wb.block(Mat4::IDENTITY, [0.0, 6.4, 2.4], [5.8, 0.2, 4.8], MaterialSpec::emissive("363d73", 0.0, 0.6, 1.05), 0.0, [0.0; 3], 1.0);
            wb.ball(Mat4::IDENTITY, [0.55, 5.8, 3.05], 0.26, MaterialSpec::emissive("fff4d6", 0.0, 0.15, 3.2), [1.0; 3]);
            add_pine_tree(&mut wb, -0.75, 5.2, 0.70, false);
            add_pine_tree(&mut wb, 0.85, 5.4, 0.62, false);

            wb.block(Mat4::IDENTITY, [-5.2, 0.0, 2.7], [0.30, 12.0, 5.4], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [5.2, 0.0, 2.7], [0.30, 12.0, 5.4], wall, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 5.15], [12.0, 12.0, 0.24], MaterialSpec::stucco("f0e0c8"), 0.0, [0.0; 3], 1.0);
            for by in [-2.2_f32, 0.2, 2.6] {
                wb.block(Mat4::IDENTITY, [0.0, by, 4.92], [10.6, 0.22, 0.22], beam.clone(), 0.02, [0.0; 3], 1.0);
            }
            // Kitchen sideboard counter + woven cozy rug + warm glowing pendant!
            wb.block(Mat4::IDENTITY, [0.0, 2.82, 0.50], [4.6, 0.82, 1.00], counter, 0.03, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 2.82, 1.03], [4.75, 0.90, 0.09], MaterialSpec::wood("b0733e"), 0.02, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.2, 0.018], [4.5, 3.3, 0.036], MaterialSpec::cloth("b55947"), 0.015, [0.0; 3], 1.0);
            wb.col(Mat4::IDENTITY, [0.0, 0.5, 4.2], 0.03, 1.4, MaterialSpec::solid("262933", 0.5, 0.35), [0.0; 3], 8);
            wb.ball(Mat4::IDENTITY, [0.0, 0.5, 3.45], 0.20, MaterialSpec::emissive("ffdc85", 0.0, 0.16, 3.4), [1.0; 3]);

            lighting.sun_energy = 0.85;
            lighting.sky_color = [0.64, 0.58, 0.78];
            lighting.sky_strength = 0.66;
            lighting.ground_color = [0.46, 0.36, 0.28];
            lighting.shadow_strength = 0.58;
            lighting.lights.push(sv_light(origin, [0.0, -2.0, 3.6], "fff0d8", 2.2, 13.5));
            lighting.lights.push(sv_light(origin, [0.0, 1.5, 3.2], "ffcf82", 1.9, 11.5));
        }

        "star_bedroom_night" => {
            // Intimate winter nursery bedroom for Dad's 5-minute farewell flashback!
            let floor = MaterialSpec::wood("8f623b");
            let wall = MaterialSpec::stucco("354770");
            let wainscot = MaterialSpec::wood("4d3121");
            let wood = MaterialSpec::wood("7a4a24");
            let cream = MaterialSpec::cloth("f5ecdc");
            let quilt = MaterialSpec::cloth("206b4e");
            let curtain = MaterialSpec::cloth("9ea8cc");

            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [10.0, 10.0, 0.30], floor, 0.0, [0.0; 3], 1.0);
            // Back wall with wainscot paneling + snowy moonlit window on left + wall space for 3D 5-minute clock!
            wb.block(Mat4::IDENTITY, [-3.6, 3.0, 2.6], [2.4, 0.30, 5.2], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [2.2, 3.0, 2.6], [5.8, 0.30, 5.2], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-1.55, 3.0, 0.70], [1.8, 0.30, 1.42], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-1.55, 3.0, 4.25], [1.8, 0.30, 1.90], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 2.83, 0.54], [9.2, 0.06, 1.08], wainscot, 0.015, [0.0; 3], 1.0);
            // Moonlit snowy window frame + draped curtains + glowing moon & snow pines outside!
            wb.block(Mat4::IDENTITY, [-1.55, 2.92, 2.35], [0.07, 0.14, 1.90], wood.clone(), 0.01, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-1.55, 2.92, 2.35], [1.72, 0.14, 0.07], wood.clone(), 0.01, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-2.52, 2.78, 2.35], [0.34, 0.14, 2.15], curtain.clone(), 0.05, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-0.58, 2.78, 2.35], [0.34, 0.14, 2.15], curtain, 0.05, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-1.55, 5.8, 2.4], [4.5, 0.2, 4.5], MaterialSpec::emissive("223666", 0.0, 0.6, 1.05), 0.0, [0.0; 3], 1.0);
            add_pine_tree(&mut wb, -1.65, 4.8, 0.70, true);
            wb.ball(Mat4::IDENTITY, [-1.05, 5.4, 3.22], 0.30, MaterialSpec::emissive("f2f7ff", 0.0, 0.14, 3.8), [1.0; 3]);

            wb.block(Mat4::IDENTITY, [-4.6, 0.0, 2.6], [0.30, 10.0, 5.2], wall.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [4.6, 0.0, 2.6], [0.30, 10.0, 5.2], wall, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 5.0], [10.0, 10.0, 0.24], MaterialSpec::stucco("293654"), 0.0, [0.0; 3], 1.0);

            // 3D Wooden Slatted Baby Crib at `(0.75, 1.35, 0.0)`
            let crib = trs_deg([0.75, 1.35, 0.0], [0.0; 3], [1.0; 3]);
            for (cx, cy) in [(-0.62_f32, -0.38_f32), (0.62, -0.38), (-0.62, 0.38), (0.62, 0.38)] {
                wb.block(crib, [cx, cy, 0.56], [0.09, 0.09, 1.12], wood.clone(), 0.015, [0.0; 3], 1.0);
                wb.ball(crib, [cx, cy, 1.15], 0.06, wood.clone(), [1.0; 3]);
            }
            wb.block(crib, [0.0, 0.0, 0.42], [1.24, 0.76, 0.14], cream, 0.03, [0.0; 3], 1.0);
            wb.block(crib, [0.10, 0.0, 0.50], [0.82, 0.68, 0.12], quilt, 0.04, [0.0; 3], 1.0);
            for sy in [-0.38_f32, 0.38] {
                wb.block(crib, [0.0, sy, 1.04], [1.28, 0.07, 0.07], wood.clone(), 0.01, [0.0; 3], 1.0);
                wb.block(crib, [0.0, sy, 0.38], [1.28, 0.07, 0.07], wood.clone(), 0.01, [0.0; 3], 1.0);
                for s in -4..=4 {
                    wb.block(crib, [s as f32 * 0.13, sy, 0.71], [0.035, 0.035, 0.64], wood.clone(), 0.005, [0.0; 3], 1.0);
                }
            }
            for sx in [-0.62_f32, 0.62] {
                wb.block(crib, [sx, 0.0, 1.04], [0.07, 0.76, 0.07], wood.clone(), 0.01, [0.0; 3], 1.0);
                wb.block(crib, [sx, 0.0, 0.68], [0.05, 0.72, 0.60], wood.clone(), 0.01, [0.0; 3], 1.0);
            }

            // Bedside nightstand & warm amber glowing lamp (`x = 2.05, y = 2.15`) + soft round nursery rug!
            wb.block(Mat4::IDENTITY, [2.05, 2.15, 0.38], [0.68, 0.58, 0.76], wood, 0.03, [0.0; 3], 1.0);
            wb.col(Mat4::IDENTITY, [2.05, 2.15, 0.92], 0.17, 0.30, MaterialSpec::emissive("ffd275", 0.0, 0.18, 3.6), [0.0; 3], 14);
            wb.col(Mat4::IDENTITY, [0.3, 0.85, 0.016], 1.85, 0.03, MaterialSpec::cloth("4d5c85"), [0.0; 3], 24);

            lighting.sun_energy = 0.50;
            lighting.sun_color = [0.68, 0.80, 1.0];
            lighting.sky_color = [0.24, 0.36, 0.62];
            lighting.sky_strength = 0.66;
            lighting.ground_color = [0.26, 0.24, 0.32];
            lighting.shadow_strength = 0.56;
            lighting.lights.push(sv_light(origin, [1.9, 1.6, 1.4], "ffca72", 2.4, 9.0));
            lighting.lights.push(sv_light(origin, [0.0, -2.2, 3.0], "c7d9ff", 1.55, 11.5));
            lighting.lights.push(sv_light(origin, [0.4, 1.4, 2.4], "fff2db", 1.35, 9.5));
            weather = Some(WeatherKind::Sparks);
        }

        _ => return None,
    }

    // Keep distinct light ratios for the storm, indoor warmth and the final sunrise.
    let storm = kind == "star_village_rain" || kind == "star_bakery_dim";
    let winter = kind == "star_village_snow";
    lighting.sky_strength *= if winter || storm { 0.60 } else { 0.75 };
    lighting.shadow_strength = 0.94;
    for light in &mut lighting.lights {
        light.energy *= if storm { 0.59 } else if winter { 0.64 } else { 0.80 };
    }
    if kind.starts_with("star_village_") {
        let rim = if storm || winter { "7ca8ff" } else if kind.ends_with("dawn") { "ffb95e" } else { "ffb989" };
        lighting.lights.push(sv_light(origin,[1.8,3.55,3.28],rim,3.4,4.0));
        for (_,mat,_) in &mut wb.items {
            if mat.surface == surface::STUCCO {
                let tint = if storm { [0.22,0.24,0.45] } else if winter { [0.32,0.41,0.62] }
                    else if kind.ends_with("dawn") { [0.95,0.72,0.61] } else { [0.53,0.47,0.44] };
                for (c,t) in mat.base_color.iter_mut().zip(tint) { *c *= t; }
            }
        }
    }
    Some((wb.into_merged(), lighting, weather))
}

/// Build any custom `star_*` animated stage prop. Returns `Some(pieces)` if handled!
pub fn try_build_star_stage_prop(spec: &ResolvedStageProp) -> Option<Vec<MeshPiece>> {
    let dummy_path = Path::new("");
    let mut dummy_tex = Vec::new();
    let mut wb = SvBuilder {
        origin: Vec3::ZERO,
        items: Vec::new(),
        _assets_dir: dummy_path,
        _needed_textures: &mut dummy_tex,
    };

    match spec.kind.as_str() {
        "hinged_door" => {
            let col = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("2b74d1");
            let door_m = MaterialSpec::wood(col);
            let trim_m = MaterialSpec::wood("3b281c");
            let brass = MaterialSpec::solid("f0c246", 0.78, 0.22);
            wb.block(Mat4::IDENTITY, [0.62, 0.0, 1.19], [1.24, 0.12, 2.38], door_m, 0.025, [0.0; 3], 1.0);
            for sz in [0.55_f32, 1.80] {
                wb.block(Mat4::IDENTITY, [0.62, -0.068, sz], [1.16, 0.03, 0.10], trim_m.clone(), 0.01, [0.0; 3], 1.0);
            }
            wb.push(torus(0.11, 0.024, 18, 8), brass.clone(), trs_deg([0.62, -0.09, 1.42], [90.0, 0.0, 0.0], [1.0; 3]));
            wb.ball(Mat4::IDENTITY, [1.04, -0.10, 1.08], 0.062, brass, [1.0; 3]);
        }
        "loaf" => {
            wb.ball(Mat4::IDENTITY,[0.0;3],0.21,MaterialSpec::solid("d2832d",0.0,0.65),[1.52,0.84,0.93]);
            for x in [-0.13,0.0,0.13] {
                wb.ball(Mat4::IDENTITY,[x,-0.086,0.133],0.048,MaterialSpec::cloth("ffe4a3"),[0.55,1.98,1.0]);
            }
        }
        "school_book" => {
            let cover = MaterialSpec::cloth("165e66");
            for y in [-0.07,0.07] {
                wb.block(Mat4::IDENTITY,[0.0,y,0.0],[0.44,0.028,0.55],cover.clone(),0.012,[0.0;3],1.0);
            }
            wb.block(Mat4::IDENTITY,[0.0;3],[0.405,0.12,0.52],MaterialSpec::cloth("fff3db"),0.01,[0.0;3],1.0);
            wb.block(Mat4::IDENTITY,[-0.20,0.0,0.0],[0.052,0.16,0.55],cover,0.015,[0.0;3],1.0);
            wb.push(star3d_mesh(0.115,0.051,0.03,5,false), MaterialSpec::solid("ffc756",0.35,0.32),trs_deg([0.0,-0.09,0.04],[0.0;3],[1.0;3]));
        }
        "letter" => {
            wb.block(Mat4::IDENTITY,[0.0;3],[0.55,0.068,0.38],MaterialSpec::cloth("fff5d9"),0.019,[0.0;3],1.0);
            for s in [-1.0,1.0] {
                wb.block(Mat4::IDENTITY,[s*0.13,-0.042,0.078],[0.31,0.012,0.016],MaterialSpec::wood("b18c68"),0.004,[0.0,-s*36.0,0.0],1.0);
            }
            wb.col(Mat4::IDENTITY,[0.0,-0.057,0.0],0.065,0.022,MaterialSpec::solid("d92a35",0.12,0.41),[90.0,0.0,0.0],14);
        }
        "gold_shard" => {
            let piece = jewel_point("ffb20e",0);
            wb.push(piece.mesh,piece.mat,Mat4::from_translation(Vec3::new(0.0,0.0,-0.10)));
        }
        "star_shard" => {
            let col = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("38a8ff");
            let glow = spec.opts.get("glow").and_then(|v| v.as_f64()).unwrap_or(3.6) as f32;
            let sm = MaterialSpec::emissive(col, 0.05, 0.15, glow);
            if col == "38a8ff" {
                let blue = jewel_point("1295ff",1);
                wb.push(blue.mesh,blue.mat,Mat4::from_translation(Vec3::new(-0.104,0.0,-0.034))*blue.local_mat);
            } else {
                wb.push(star3d_mesh(0.18, 0.08, 0.07, 5, false), sm, Mat4::IDENTITY);
            }
        }
        "ceramic_mug" => {
            let mug = MaterialSpec::solid("f5eef8", 0.08, 0.22).with_clearcoat(0.75);
            let stripe = MaterialSpec::solid("7c4dbf", 0.06, 0.26).with_clearcoat(0.70);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.11], 0.085, 0.20, mug.clone(), [0.0; 3], 14);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.11], 0.088, 0.05, stripe, [0.0; 3], 14);
            wb.push(torus(0.055, 0.016, 12, 6), mug, trs_deg([0.09, 0.0, 0.11], [90.0, 0.0, 0.0], [1.0; 3]));
        }
        "broken_shards" => {
            let mug = MaterialSpec::solid("f5eef8", 0.08, 0.24);
            let coffee = MaterialSpec::solid("4a2e1d", 0.10, 0.18);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.01], 0.34, 0.015, coffee, [0.0; 3], 16);
            for &(sx, sy, rz) in &[(-0.18, -0.08, 22.0), (0.15, 0.12, -35.0), (-0.06, 0.18, 60.0), (0.22, -0.10, 12.0)] {
                wb.block(Mat4::IDENTITY, [sx, sy, 0.03], [0.14, 0.09, 0.03], mug.clone(), 0.006, [8.0, 12.0, rz], 1.0);
            }
        }
        "baby_bundle" => {
            let blanket = MaterialSpec::cloth("1d754e");
            let trim = MaterialSpec::cloth("eef5f0");
            let skin = MaterialSpec::skin("d2d7dc");
            let hair = MaterialSpec::hair("eff3fa");
            let eye = MaterialSpec::solid("1a1e29", 0.0, 0.35);
            wb.ball(Mat4::IDENTITY, [0.0, 0.0, 0.0], 0.20, blanket, [1.45, 0.92, 0.86]);
            wb.ball(Mat4::IDENTITY, [-0.14, 0.0, 0.04], 0.14, trim, [1.05, 1.05, 0.95]);
            wb.ball(Mat4::IDENTITY, [-0.18, -0.04, 0.08], 0.135, skin, [1.0, 0.95, 1.0]);
            wb.ball(Mat4::IDENTITY, [-0.18, -0.03, 0.20], 0.085, hair, [1.2, 0.9, 0.65]);
            for sx in [-0.045_f32, 0.045] {
                wb.block(Mat4::IDENTITY, [-0.18 + sx, -0.17, 0.08], [0.042, 0.015, 0.012], eye.clone(), 0.002, [0.0; 3], 1.0);
            }
        }
        "wall_clock_5m" => {
            let rim = MaterialSpec::wood("5e381d");
            let face = MaterialSpec::solid("faf4e6", 0.02, 0.56);
            let ink = MaterialSpec::solid("1c2230", 0.1, 0.35);
            let gold = MaterialSpec::solid("f0be42", 0.72, 0.24);
            wb.push(torus(0.56, 0.065, 28, 10), rim, trs_deg([0.0; 3], [90.0, 0.0, 0.0], [1.0; 3]));
            wb.col(Mat4::IDENTITY, [0.0, 0.02, 0.0], 0.53, 0.06, face, [90.0, 0.0, 0.0], 28);
            for h in 0..12 {
                let ang = (h as f32 / 12.0) * TAU;
                let major = h % 3 == 0;
                wb.block(
                    Mat4::IDENTITY,
                    [0.44 * ang.sin(), -0.02, 0.44 * ang.cos()],
                    [if major { 0.04 } else { 0.024 }, 0.02, if major { 0.095 } else { 0.055 }],
                    ink.clone(),
                    0.004,
                    [0.0, (h as f32) * 30.0, 0.0],
                    1.0,
                );
            }
            wb.block(Mat4::IDENTITY, [-0.08, -0.045, 0.14], [0.036, 0.02, 0.30], ink, 0.005, [0.0, -28.0, 0.0], 1.0);
            wb.ball(Mat4::IDENTITY, [0.0, -0.055, 0.0], 0.045, gold, [1.0; 3]);
        }
        "clock_wedge_5m" => {
            let glow_gold = MaterialSpec::emissive("ffd24a", 0.05, 0.18, 2.9);
            let hand = MaterialSpec::solid("d93838", 0.1, 0.32);
            wb.push(clock_wedge_mesh(0.42, 32.0, 0.02), glow_gold, trs_deg([0.0, -0.032, 0.0], [0.0; 3], [1.0; 3]));
            wb.block(Mat4::IDENTITY, [0.0, -0.05, 0.20], [0.026, 0.02, 0.40], hand, 0.004, [0.0; 3], 1.0);
        }
        "star_spark_ring" => {
            let col = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("ffe066");
            let sm = MaterialSpec::emissive(col, 0.0, 0.15, 4.0);
            for i in 0..12 {
                let a = (i as f32 / 12.0) * TAU;
                let r = 0.52 + (i % 2) as f32 * 0.24;
                let z = (i % 3) as f32 * 0.18 - 0.15;
                let size = [0.046, 0.069, 0.032, 0.053, 0.038][i % 5];
                wb.push(star3d_mesh(size, size * 0.31, size * 0.28, 4, false), sm.clone(),
                    trs_deg([r * a.cos(), r * a.sin() * 0.4, z], [0.0, 0.0, a.to_degrees()], [1.0, 1.0, 1.22]));
            }
        }
        "umbrella_prop" => {
            let stick = MaterialSpec::wood("3a2920");
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.55], 0.025, 1.10, stick, [0.0; 3], 8);
            for i in 0..12 {
                let edge = |j| {
                    let a = j as f32 * TAU / 12.0;
                    Vec3::new(a.sin()*0.95,a.cos()*0.95,1.08)
                };
                let mut panel = CpuMesh::new();
                panel.push_tri_flat(Vec3::new(0.0,0.0,1.49),edge(i+1),edge(i),Vec2::ZERO,Vec2::X,Vec2::Y);
                wb.push(panel, MaterialSpec::cloth(if i%2==0 {"c687e6"} else {"793ab1"}), Mat4::IDENTITY);
                wb.ball(Mat4::IDENTITY,edge(i).to_array(),0.032,MaterialSpec::solid("fac891",0.2,0.4),[1.0;3]);
            }
        }
        "apron_drop" => {
            let white = MaterialSpec::cloth("f7f5f0");
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 0.03], [0.68, 0.58, 0.05], white, 0.02, [0.0; 3], 1.0);
        }
        "bread_tray" => {
            let wood = MaterialSpec::wood("855128");
            let bread = MaterialSpec::solid("e69c38", 0.02, 0.50);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 0.03], [0.78, 0.48, 0.05], wood, 0.015, [0.0; 3], 1.0);
            for bx in [-0.22_f32, 0.0, 0.22] {
                wb.ball(Mat4::IDENTITY, [bx, 0.0, 0.15], 0.14, bread.clone(), [1.0, 1.15, 0.72]);
            }
        }
        "lantern_bulb" => {
            let col = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("ffd466");
            let glow = spec.opts.get("glow").and_then(|v| v.as_f64()).unwrap_or(3.8) as f32;
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.19, 0.19, 0.27], MaterialSpec::emissive(col, 0.0, 0.16, glow), 0.025, [0.0; 3], 1.0);
        }
        _ => return None,
    }
    Some(wb.into_merged())
}

fn push_merged(out: &mut Vec<(BoneId, MeshPiece)>, bone: BoneId, items: Vec<(CpuMesh, MaterialSpec, Mat4)>) {
    let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
    for (mesh, mat, lm) in items {
        if let Some((_, ex)) = grouped.iter_mut().find(|(m, _)| {
            m.texture == mat.texture
                && m.surface == mat.surface
                && (m.base_color[0] - mat.base_color[0]).abs() < 1e-4
                && (m.base_color[1] - mat.base_color[1]).abs() < 1e-4
                && (m.base_color[2] - mat.base_color[2]).abs() < 1e-4
                && (m.emissive[3] - mat.emissive[3]).abs() < 1e-3
                && (m.roughness - mat.roughness).abs() < 1e-3
                && (m.metallic - mat.metallic).abs() < 1e-3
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

/// Sculpted layered hair helper for village cast with V38 secondary physics bone (`BoneId::HairSec`)!
fn build_village_hair(out: &mut Vec<(BoneId, MeshPiece)>, pal: &[&str; 4], long_silky: bool, with_beanie: bool, with_cap: Option<&str>) {
    let mut head_items = Vec::new();
    let mut dynamic_locks = Vec::new();
    let m0 = MaterialSpec::hair(pal[0]);
    let m1 = MaterialSpec::hair(pal[1]);
    let m2 = MaterialSpec::hair(pal[2]);
    let m3 = MaterialSpec::hair(pal[3]);
    let ms = [&m0, &m1, &m2, &m3];

    // Scalp crown stays snugly anchored to `BoneId::Head`
    head_items.push((uv_sphere(0.326, [1.03, 0.96, 0.78], 16, 12, false), m0.clone(), trs_deg([0.0, 0.035, 0.455], [0.0; 3], [1.0; 3])));
    head_items.push((uv_sphere(0.300, [1.01, 0.85, 0.95], 16, 12, false), m0.clone(), trs_deg([0.0, 0.110, 0.335], [0.0; 3], [1.0; 3])));

    // Front bangs stay cleanly anchored to `BoneId::Head` so expressions & forehead hairline are always spotless!
    for i in 0..7 {
        let frac = (i as f32 - 3.0) / 3.0;
        let x = frac * 0.25;
        // Part the fringe over the eyes and keep the temples layered.
        let tip_z = [0.245,0.364,0.388,0.331,0.401,0.374,0.256][i];
        let m = hair_lock(
            [
                [x * 0.45, -0.06, 0.56],
                [x * 0.85, -0.26, 0.52],
                [x * 1.04 + 0.025, -0.34, 0.45],
                [x * 1.12 + frac * 0.032 - 0.012, -0.328, tip_z],
            ],
            0.072,
            0.044,
            [frac * 0.4, -1.0, 0.2],
            frac * 0.18,
        );
        head_items.push((m, ms[(i + 1) % 4].clone(), Mat4::IDENTITY));
    }

    // Flowing side & back hair locks attach to `BoneId::HairSec` for live spring-damper inertia & wind physics!
    let count = if long_silky { 16 } else { 14 };
    for i in 0..count {
        let theta = (-105.0_f32 + (i as f32 / (count - 1) as f32) * 210.0).to_radians();
        let (x, y) = (theta.sin(), theta.cos());
        let drop_z = if long_silky { -0.28 + 0.06 * (i % 2) as f32 } else { 0.08 + 0.05 * (i % 2) as f32 };
        let m = hair_lock(
            [
                [0.18 * x, 0.18 * y + 0.03, 0.54],
                [0.36 * x, 0.34 * y + 0.03, 0.44],
                [0.39 * x, 0.36 * y + 0.04, (0.44 + drop_z) * 0.5],
                [0.37 * x, 0.35 * y + 0.05, drop_z],
            ],
            if long_silky { 0.088 } else { 0.078 },
            0.048,
            [x, y, 0.12],
            if i % 2 == 0 { 0.12 } else { -0.12 },
        );
        dynamic_locks.push((m, ms[i % 4].clone(), Mat4::IDENTITY));
    }

    if with_beanie {
        let bk = MaterialSpec::cloth("191c24");
        let rib = MaterialSpec::cloth("252a36");
        head_items.push((uv_sphere(0.352, [1.02, 1.00, 0.76], 18, 12, false), bk, trs_deg([0.0, 0.085, 0.545], [-20.0, 0.0, 0.0], [1.0; 3])));
        head_items.push((torus(0.342, 0.062, 22, 8), rib, trs_deg([0.0, 0.062, 0.490], [-20.0, 0.0, 0.0], [1.0; 3])));
    }

    if let Some(cap_hex) = with_cap {
        let cap = MaterialSpec::cloth(cap_hex);
        let gold = MaterialSpec::solid("f2c444", 0.72, 0.24);
        head_items.push((cylinder(0.35, 0.24, 18), cap, trs_deg([0.0, 0.02, 0.61], [-8.0, 0.0, 0.0], [1.0; 3])));
        head_items.push((beveled_box([0.46, 0.30, 0.05], 0.015, 1.0), MaterialSpec::solid("1e222b", 0.12, 0.38), trs_deg([0.0, -0.32, 0.50], [8.0, 0.0, 0.0], [1.0; 3])));
        head_items.push((beveled_box([0.16, 0.04, 0.10], 0.01, 1.0), gold, trs_deg([0.0, -0.35, 0.61], [-8.0, 0.0, 0.0], [1.0; 3])));
    }

    push_merged(out, BoneId::Head, head_items);
    push_merged(out, BoneId::HairSec, dynamic_locks);
}

/// Build any `star_*` village actor with Pixar skin wrap, woven cloth hoodies, glossy hair & radiant glowing chest stars!
pub fn try_build_star_actor(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    faces_dir: &Path,
    needed_textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<BuiltActor> {
    let role = spec.kind.strip_prefix("star_")?;
    let opts = &spec.opts;
    let opt_str = |k: &str| opts.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
    let opt_u32 = |k: &str| opts.get(k).and_then(|v| v.as_u64()).map(|x| x as u32);
    let opt_win = |k: &str| -> Option<[u32; 2]> {
        let arr = opts.get(k)?.as_array()?;
        if arr.len() == 2 {
            Some([arr[0].as_u64()? as u32, arr[1].as_u64()? as u32])
        } else {
            None
        }
    };

    let is_fem = matches!(role, "mom" | "teacher");
    let rig_key = if role == "isco" {
        "isco_v2"
    } else if is_fem {
        "girl_ugc"
    } else {
        "dante_blue"
    };
    let head_data = rig_heads.get(rig_key).or_else(|| rig_heads.values().next())?;

    let (skin_hex, shirt_hex, sleeve_hex, cuff_hex, pants_hex, shoe_hex) = match role {
        "isco" => ("d2d7dc", "126341", "126341", "0a3627", "1b1e26", "f0f3f7"),
        "baker" => ("f0c29e", "2b7cd3", "2b7cd3", "1c5596", "283854", "4a3121"),
        "teacher" => ("f3c7a6", "e6b22e", "e6b22e", "fff6e3", "404b69", "6e4228"),
        "mailman" => ("eebb96", "d13640", "d13640", "9e212a", "2b344a", "222630"),
        "mom" => ("f4c8a8", "7a4ec2", "7a4ec2", "5a3499", "2e3b5c", "f2eef7"),
        "dad" => ("ebba96", "8d9db5", "8d9db5", "69788f", "283142", "3d2b1f"),
        _ => ("e8b794", "2c8c72", "2c8c72", "1e6652", "333d4f", "453224"),
    };

    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();

    // 1) Clean Roblox beveled rounded head mesh with soft Pixar skin wrap!
    let skin_lin = hex_linear(skin_hex);
    pieces.push((
        BoneId::Head,
        MeshPiece {
            mesh: head_data.head_mesh.clone(),
            mat: MaterialSpec {
                base_color: [skin_lin[0], skin_lin[1], skin_lin[2], 1.0],
                emissive: [0.0; 4],
                roughness: 0.54,
                metallic: 0.0,
                texture: None,
                is_decal: false,
                surface: surface::SKIN,
                detail_scale: 1.0,
                wetness: 0.0,
                clearcoat: 0.0,
            },
            local_mat: Mat4::IDENTITY,
        },
    ));

    // 2) Crisp sculpted beveled R6 body with woven cloth fabric shading!
    let shirt_m = MaterialSpec::cloth(shirt_hex);
    let sleeve_m = MaterialSpec::cloth(sleeve_hex);
    let cuff_m = MaterialSpec::cloth(cuff_hex);
    let pants_m = MaterialSpec::cloth(pants_hex);
    let shoe_m = MaterialSpec::solid(shoe_hex, 0.05, 0.46);
    let hand_m = MaterialSpec::skin(skin_hex);

    let mut torso_items = vec![(
        beveled_box([0.88, 0.46, 0.84], 0.045, 1.0),
        shirt_m,
        trs_deg([0.0, 0.0, 0.43], [0.0; 3], [1.0; 3]),
    )];

    let mut scarf_sec_items: Vec<(CpuMesh, MaterialSpec, Mat4)> = Vec::new();
    match role {
        "isco" => {
            torso_items.push((beveled_box([0.74, 0.34, 0.16], 0.05, 1.0), cuff_m.clone(), trs_deg([0.0, 0.14, 0.83], [-14.0, 0.0, 0.0], [1.0; 3])));
            // Dynamic hoodie drawstrings driven by V38 spring-damper physics (`BoneId::ScarfSec`)!
            for sx in [-0.11_f32, 0.11] {
                scarf_sec_items.push((cylinder(0.016, 0.28, 8), MaterialSpec::cloth("f5f7fa"), trs_deg([sx, -0.24, 0.68], [0.0; 3], [1.0; 3])));
            }
            torso_items.push((beveled_box([0.90, 0.48, 0.09], 0.02, 1.0), cuff_m.clone(), trs_deg([0.0, 0.0, 0.05], [0.0; 3], [1.0; 3])));
        }
        "baker" => {
            if opt_u32("apron_off_at").is_none() {
                let ap = MaterialSpec::cloth("faf7f0");
                torso_items.push((beveled_box([0.76, 0.04, 0.74], 0.015, 1.0), ap.clone(), trs_deg([0.0, -0.245, 0.36], [0.0; 3], [1.0; 3])));
                for sx in [-0.24_f32, 0.24] {
                    torso_items.push((beveled_box([0.09, 0.05, 0.24], 0.01, 1.0), ap.clone(), trs_deg([sx, -0.24, 0.74], [0.0; 3], [1.0; 3])));
                }
            }
        }
        "teacher" | "mom" => {
            let sc = MaterialSpec::cloth(if role == "teacher" { "fff5de" } else { "e8d4fa" });
            torso_items.push((torus(0.24, 0.075, 18, 8), sc.clone(), trs_deg([0.0, -0.02, 0.82], [0.0; 3], [1.0; 3])));
            // Hanging scarf tail swings dynamically with locomotion & village wind (`BoneId::ScarfSec`)!
            scarf_sec_items.push((beveled_box([0.16, 0.06, 0.34], 0.02, 1.0), sc, trs_deg([0.18, -0.24, 0.64], [0.0, 0.0, -8.0], [1.0; 3])));
        }
        "mailman" => {
            let leather = MaterialSpec::wood("6e3f1f");
            torso_items.push((beveled_box([0.11, 0.50, 1.06], 0.015, 1.0), leather.clone(), trs_deg([0.0, 0.0, 0.44], [0.0, 38.0, 0.0], [1.0; 3])));
            torso_items.push((beveled_box([0.28, 0.36, 0.34], 0.03, 1.0), leather, trs_deg([-0.50, 0.06, 0.14], [0.0; 3], [1.0; 3])));
        }
        _ => {}
    }
    push_merged(&mut pieces, BoneId::Torso, torso_items);
    if !scarf_sec_items.is_empty() {
        push_merged(&mut pieces, BoneId::ScarfSec, scarf_sec_items);
    }

    for bone in [BoneId::ArmL, BoneId::ArmR] {
        let mut arm_items = vec![
            (beveled_box([0.41, 0.43, 0.58], 0.038, 1.0), sleeve_m.clone(), trs_deg([0.0, 0.0, -0.29], [0.0; 3], [1.0; 3])),
            (beveled_box([0.42, 0.44, 0.09], 0.018, 1.0), cuff_m.clone(), trs_deg([0.0, 0.0, -0.59], [0.0; 3], [1.0; 3])),
            (beveled_box([0.38, 0.39, 0.22], 0.035, 1.0), hand_m.clone(), trs_deg([0.0, 0.0, -0.72], [0.0; 3], [1.0; 3])),
        ];
        if role == "isco" {
            arm_items.push((beveled_box([0.426, 0.446, 0.045], 0.008, 1.0), MaterialSpec::cloth("f0f4f8"), trs_deg([0.0, 0.0, -0.44], [0.0; 3], [1.0; 3])));
        }
        push_merged(&mut pieces, bone, arm_items);
    }

    for bone in [BoneId::LegL, BoneId::LegR] {
        let mut leg_items = vec![
            (beveled_box([0.41, 0.43, 0.70], 0.034, 1.0), pants_m.clone(), trs_deg([0.0, 0.0, -0.35], [0.0; 3], [1.0; 3])),
            (beveled_box([0.42, 0.52, 0.17], 0.042, 1.0), shoe_m.clone(), trs_deg([0.0, -0.04, -0.76], [0.0; 3], [1.0; 3])),
        ];
        leg_items.push((beveled_box([0.425,0.528,0.053],0.016,1.0),
            MaterialSpec::solid(if role == "isco" { "14332d" } else { "292637" },0.02,0.62),
            trs_deg([0.0,-0.04,-0.832],[0.0;3],[1.0;3])));
        if role == "isco" {
            leg_items.push((beveled_box([0.285,0.032,0.044],0.01,1.0),cuff_m.clone(),
                trs_deg([0.0,-0.292,-0.738],[0.0;3],[1.0;3])));
        }
        push_merged(&mut pieces, bone, leg_items);
    }

    match role {
        "isco" => build_village_hair(&mut pieces, &["cdd6e3", "e2e8f2", "f2f6fc", "d9e0ec"], false, true, None),
        "baker" => build_village_hair(&mut pieces, &["21528c", "2d6eb8", "468ad6", "2861a3"], false, false, None),
        "teacher" => build_village_hair(&mut pieces, &["b87d1c", "de9f2a", "f5c147", "cc8c22"], true, false, None),
        "mailman" => build_village_hair(&mut pieces, &["8a2228", "b52d36", "d9414b", "9e262e"], false, false, Some("c92e38")),
        "mom" => build_village_hair(&mut pieces, &["4c2d73", "6a419e", "8a5cc4", "5b378a"], true, false, None),
        "dad" => build_village_hair(&mut pieces, &["2b211c", "42332c", "59463c", "362a24"], false, false, None),
        _ => build_village_hair(&mut pieces, &["1f6652", "2b856b", "3ea688", "24755e"], false, false, None),
    }

    let mut timed_pieces: Vec<(BoneId, Option<[u32; 2]>, MeshPiece)> = Vec::new();
    if role == "baker" {
        if let Some(off_f) = opt_u32("apron_off_at") {
            let ap = MaterialSpec::cloth("faf7f0");
            let mut am = CpuMesh::new();
            am.append_transformed(&beveled_box([0.76, 0.04, 0.74], 0.015, 1.0), trs_deg([0.0, -0.245, 0.36], [0.0; 3], [1.0; 3]));
            timed_pieces.push((BoneId::Torso, Some([0, off_f]), MeshPiece { mesh: am, mat: ap, local_mat: Mat4::IDENTITY }));
        }
    }
    if let Some(twin) = opt_win("tears_window") {
        let tear_m = MaterialSpec::emissive("86e8ff", 0.0, 0.12, 1.25);
        let mut tm = CpuMesh::new();
        for sx in [-0.14_f32, 0.14] {
            tm.append_transformed(&uv_sphere(0.032, [0.85, 0.55, 1.45], 10, 8, false), trs_deg([sx, -0.312, 0.21], [0.0; 3], [1.0; 3]));
            tm.append_transformed(&uv_sphere(0.022, [0.85, 0.55, 1.35], 10, 8, false), trs_deg([sx * 1.04, -0.314, 0.13], [0.0; 3], [1.0; 3]));
        }
        timed_pieces.push((BoneId::Head, Some(twin), MeshPiece { mesh: tm, mat: tear_m, local_mat: Mat4::IDENTITY }));
    }

    // 5) Radiant Glowing 3D Chest Stars (bloom cleanly with our 3-tier wide creamy bloom!)
    let star_mode = opt_str("star_mode").unwrap_or_else(|| if role == "isco" { "patchwork".into() } else { "solid".into() });
    let chest_star = if star_mode == "none" {
        None
    } else {
        let scol = opt_str("star_color").unwrap_or_else(|| match role {
            "baker" => "38a8ff",
            "teacher" => "ffd038",
            "mailman" => "ff4a55",
            "mom" => "b178ff",
            "dad" => "f5fbff",
            _ => "3ce896",
        }.to_string());
        let base_scale = opts.get("star_scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;

        if star_mode == "patchwork" {
            let mut main_p = Vec::new();
            main_p.push(jewel_point("ffb20e",0));
            main_p.push(jewel_point("ff223e",4));
            main_p.push(jewel_point("11df79",3));
            main_p.push(jewel_point("b244ff",2));
            main_p.push(MeshPiece {
                mesh: star3d_mesh(0.058, 0.029, 0.042, 5, false),
                mat: MaterialSpec::emissive("ffffff", 0.0, 0.10, 4.6),
                local_mat: trs_deg([0.0, -0.044, 0.0], [0.0; 3], [1.0; 3]),
            });
            let blue_piece = jewel_point("1295ff",1);
            Some(ChestStarSpec {
                main_pieces: main_p,
                blue_shard_piece: Some(blue_piece),
                blue_off_at: opt_u32("star_blue_off_at"),
                blue_back_at: opt_u32("star_blue_back_at"),
                revived_pieces: Vec::new(),
                revive_at: None,
                fade_window: opt_win("star_fade_window"),
                tremble_window: opt_win("star_tremble_window"),
                base_scale,
            })
        } else {
            let cracked = star_mode == "cracked";
            let glow = if cracked { 0.92 } else { 2.45 };
            let r_out = if cracked { 0.208 } else { 0.22 };
            let mut main_p = vec![MeshPiece {
                mesh: star3d_mesh(r_out, r_out * 0.45, 0.065, 5, cracked),
                mat: MaterialSpec::emissive(&scol, 0.05, 0.16, glow),
                local_mat: Mat4::IDENTITY,
            }];
            if cracked {
                // A missing ray must match the fragment visibly carried by Isco.
                let missing = match role { "teacher" => 0, "mailman" => 4, "mom" => 2, _ => 1 };
                main_p = (0..5).filter(|i| *i != missing).map(|i| {
                    let mut jewel = jewel_point(&scol,i);
                    jewel.mat = MaterialSpec::emissive(&scol,0.10,0.42,0.73);
                    jewel.local_mat *= Mat4::from_scale(Vec3::splat(0.88));
                    jewel
                }).collect();
            }
            let revived_p = if opt_u32("star_revive_at").is_some() {
                vec![MeshPiece {
                    mesh: star3d_mesh(0.24, 0.11, 0.075, 5, false),
                    mat: MaterialSpec::emissive(&scol, 0.05, 0.14, 4.2),
                    local_mat: Mat4::IDENTITY,
                }]
            } else {
                Vec::new()
            };
            Some(ChestStarSpec {
                main_pieces: main_p,
                blue_shard_piece: None,
                blue_off_at: None,
                blue_back_at: None,
                revived_pieces: revived_p,
                revive_at: opt_u32("star_revive_at"),
                fade_window: opt_win("star_fade_window"),
                tremble_window: opt_win("star_tremble_window"),
                base_scale,
            })
        }
    };

    let mut face_keys: Vec<(u32, String)> = Vec::new();
    let raw_faces: Vec<(u32, String)> = if spec.faces.is_empty() {
        vec![(0, if role == "isco" { "isco_v2_smile" } else if is_fem { "baam_fem_warm_smile" } else { "baam_classic_happy" }.to_string())]
    } else {
        spec.faces.clone()
    };
    for (f, fname) in raw_faces {
        let key = format!("bface:{fname}");
        let path = faces_dir.join(format!("{fname}.png"));
        needed_textures.push((key.clone(), path, false));
        face_keys.push((f, key));
    }

    let mut hand_props = Vec::new();
    for pr in &spec.props {
        let bone = if pr.side == "L" { BoneId::PalmL } else { BoneId::PalmR };
        let dummy_sp = ResolvedStageProp {
            name: pr.model.clone(),
            kind: pr.model.clone(),
            set: spec.set.clone(),
            loc: [0.0; 3],
            rot: [0.0; 3],
            scale: 1.0,
            window: None,
            opts: HashMap::new(),
            anchors: HashMap::new(),
            poses: Vec::new(),
        };
        let mut pcs = try_build_star_stage_prop(&dummy_sp).unwrap_or_else(|| {
            crate::cast::build_hand_prop_pieces(
                &pr.model,
                [0.0; 3],
                [0.0; 3],
                1.0,
            )
        });
        let xf = trs_deg(
            [pr.offset[0] as f32, pr.offset[1] as f32, pr.offset[2] as f32],
            [pr.rotation[0] as f32, pr.rotation[1] as f32, pr.rotation[2] as f32],
            [pr.size as f32; 3],
        );
        for p in &mut pcs {
            p.local_mat = xf * p.local_mat;
        }
        hand_props.push((bone, pr.window, pcs));
    }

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

    Some(BuiltActor {
        name: spec.name.clone(),
        stage_origin,
        base_loc: Vec3::new(spec.loc[0] as f32, spec.loc[1] as f32, spec.loc[2] as f32),
        base_yaw: spec.yaw as f32,
        size: spec.size as f32,
        window: spec.window,
        pieces,
        arm_r_burn_swap: None,
        timed_pieces,
        chest_star,
        face_mesh: head_data.face_mesh.clone(),
        face_keys,
        wrist_digit: None,
        hand_props,
        anchors,
    })
}
