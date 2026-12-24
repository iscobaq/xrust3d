//! xRust3D V39 Anime Academy Worlds, Cast & Props (`academy_*` / `acad_*`).
//!
//! Bright, crisp anime-Roblox production environments inspired by modern Roblox animation cinema:
//! - `academy_practice_hall`: Sunlit "PRACTICE HALL" indoor training arena with cream ceramic tiles,
//!   royal-blue dado + gold trim + sunlit yellow walls, arched sky-blue windows, gold-star banners,
//!   mahogany benches, and classical entrance archway with procedural SVG signage.
//! - `academy_replay_courtyard`: Bright outdoor stone sparring stage with stepped stairs, white
//!   marble colonnade arches, and stylized blocky emerald-green & cherry-blossom pink anime trees.
//! - `acad_*` cast: Sculpted Roblox UGC anime hair (`ugc_hair.rs`) + crisp 512x512 procedural SVG
//!   Roblox Classic R6 outfits (`academy_textures.rs`) + 3D rubber sneaker soles + crisp anime faces.
//! - Action props: `katana_cyan`, `training_block`, `dust_puff`, `cyan_shards`.

use crate::cast::{BoneId, BuiltActor, MeshPiece};
use crate::materials::{hex_linear, surface, MaterialSpec};
use crate::mesh::{beveled_box, cylinder, r6_uv_box, torus, trs_deg, uv_sphere, CpuMesh, RigHeadMeshes};
use crate::star_village::{star3d_mesh, WeatherKind};
use crate::ugc_hair::build_ugc_anime_hair;
use crate::worlds::{StageLight, StageLighting};
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use xrust3d_core::plan::{ResolvedActor, ResolvedStageProp};

struct AcadBuilder<'a> {
    origin: Vec3,
    items: Vec<(CpuMesh, MaterialSpec, Mat4)>,
    needed_textures: &'a mut Vec<(String, PathBuf, bool)>,
}

impl<'a> AcadBuilder<'a> {
    fn push(&mut self, mesh: CpuMesh, mat: MaterialSpec, local: Mat4) {
        self.items.push((mesh, mat, Mat4::from_translation(self.origin) * local));
    }

    fn block(&mut self, parent: Mat4, loc: [f32; 3], dims: [f32; 3], mat: MaterialSpec, bevel: f32, rot: [f32; 3], freq: f32) {
        self.push(beveled_box(dims, bevel, freq), mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn ball(&mut self, parent: Mat4, loc: [f32; 3], r: f32, mat: MaterialSpec, scale: [f32; 3]) {
        self.push(uv_sphere(r, scale, 16, 10, false), mat, parent * trs_deg(loc, [0.0; 3], [1.0; 3]));
    }

    fn col(&mut self, parent: Mat4, loc: [f32; 3], r: f32, h: f32, mat: MaterialSpec, rot: [f32; 3], segs: u32) {
        self.push(cylinder(r, h, segs), mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn into_merged(self) -> Vec<MeshPiece> {
        let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
        for (mesh, mat, lm) in self.items {
            if let Some((_, ex)) = grouped.iter_mut().find(|(m, _)| {
                m.texture == mat.texture
                    && m.surface == mat.surface
                    && (m.wetness - mat.wetness).abs() < 1e-3
                    && (m.clearcoat - mat.clearcoat).abs() < 1e-3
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

fn ac_light(origin: Vec3, loc: [f32; 3], hex: &str, energy: f32, radius: f32) -> StageLight {
    let c = hex_linear(hex);
    StageLight {
        pos: origin + Vec3::from(loc),
        radius,
        color: [c[0], c[1], c[2]],
        energy,
    }
}

/// Crisp front-facing UV quad (`-Y` normal) for procedural architectural signs (`PRACTICE HALL`).
fn front_sign_quad(width: f32, height: f32) -> CpuMesh {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let mut m = CpuMesh::new();
    m.push_quad_flat(
        Vec3::new(-hw, 0.0, -hh),
        Vec3::new(hw, 0.0, -hh),
        Vec3::new(hw, 0.0, hh),
        Vec3::new(-hw, 0.0, hh),
        Vec2::new(0.0, 1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 0.0),
    );
    m
}

/// Royal-blue gold-trimmed hanging academy banner with 3D 4-point golden star emblem!
fn add_star_banner(wb: &mut AcadBuilder, loc: [f32; 3], yaw: f32) {
    let xf = trs_deg(loc, [0.0, 0.0, yaw], [1.0; 3]);
    let blue = MaterialSpec::cloth("1941b0");
    let gold = MaterialSpec::solid("e6b63c", 0.55, 0.28).with_clearcoat(0.35);
    wb.block(xf, [0.0, 0.0, 0.0], [1.24, 0.07, 2.38], blue, 0.015, [0.0; 3], 1.0);
    // Gold top rod & vertical border stripes
    wb.block(xf, [0.0, -0.02, 1.24], [1.42, 0.11, 0.11], gold.clone(), 0.02, [0.0; 3], 1.0);
    for sx in [-0.54_f32, 0.54] {
        wb.block(xf, [sx, -0.045, 0.0], [0.055, 0.02, 2.26], gold.clone(), 0.005, [0.0; 3], 1.0);
    }
    wb.block(xf, [0.0, -0.045, -1.12], [1.14, 0.02, 0.06], gold.clone(), 0.005, [0.0; 3], 1.0);
    // Iconic 4-point golden academy sparkle star!
    wb.push(
        star3d_mesh(0.42, 0.13, 0.045, 4, false),
        gold,
        xf * trs_deg([0.0, -0.06, 0.08], [0.0; 3], [1.0; 3]),
    );
}

/// Tall sunlit arched sky-blue academy window with crisp white/cream mullions!
fn add_arched_window(wb: &mut AcadBuilder, loc: [f32; 3], yaw: f32) {
    let xf = trs_deg(loc, [0.0, 0.0, yaw], [1.0; 3]);
    let frame = MaterialSpec::solid("f5ecd5", 0.02, 0.56);
    let glass = MaterialSpec::emissive("8ed8ff", 0.05, 0.12, 1.18);
    // Glowing sky-blue glass pane
    wb.block(xf, [0.0, 0.04, 0.0], [1.76, 0.08, 3.20], glass, 0.01, [0.0; 3], 1.0);
    // Outer frame + 2x3 mullion grid
    for sx in [-0.88_f32, 0.88] {
        wb.block(xf, [sx, -0.02, 0.0], [0.14, 0.18, 3.36], frame.clone(), 0.015, [0.0; 3], 1.0);
    }
    for sz in [-1.60_f32, -0.52, 0.52, 1.60] {
        wb.block(xf, [0.0, -0.01, sz], [1.86, 0.16, 0.11], frame.clone(), 0.012, [0.0; 3], 1.0);
    }
    wb.block(xf, [0.0, -0.01, 0.0], [0.10, 0.15, 3.20], frame, 0.01, [0.0; 3], 1.0);
}

/// Warm mahogany wooden academy training bench.
fn add_wooden_bench(wb: &mut AcadBuilder, loc: [f32; 3], yaw: f32) {
    let xf = trs_deg(loc, [0.0, 0.0, yaw], [1.0; 3]);
    let wood = MaterialSpec::wood("7c3a1d");
    let leg = MaterialSpec::wood("572611");
    wb.block(xf, [0.0, 0.0, 0.56], [2.45, 0.62, 0.10], wood, 0.02, [0.0; 3], 1.0);
    for sx in [-0.95_f32, 0.95] {
        wb.block(xf, [sx, 0.0, 0.27], [0.14, 0.52, 0.54], leg.clone(), 0.015, [0.0; 3], 1.0);
    }
}

/// Stylized blocky anime tree (emerald green OR cherry-blossom sakura pink) — zero cone pines!
fn add_anime_blocky_tree(wb: &mut AcadBuilder, loc: [f32; 3], scale: f32, sakura: bool) {
    let xf = trs_deg(loc, [0.0; 3], [scale; 3]);
    let bark = MaterialSpec::wood("4f3626");
    let (c0, c1, c2) = if sakura {
        ("d47488", "e692a3", "f2b1be")
    } else {
        ("2e753e", "3f914f", "52a862")
    };
    let m0 = MaterialSpec::foliage(c0);
    let m1 = MaterialSpec::foliage(c1);
    let m2 = MaterialSpec::foliage(c2);

    // Sculpted slightly angled blocky trunk + twin upper boughs
    wb.block(xf, [0.0, 0.0, 1.35], [0.48, 0.48, 2.70], bark.clone(), 0.04, [3.0, -2.0, 8.0], 1.0);
    wb.block(xf, [-0.52, 0.12, 2.55], [0.30, 0.30, 1.15], bark.clone(), 0.03, [8.0, 32.0, 12.0], 1.0);
    wb.block(xf, [0.48, -0.10, 2.65], [0.28, 0.28, 1.10], bark, 0.03, [-6.0, -28.0, -10.0], 1.0);

    // Clustered rotated beveled anime canopy cubes (matches `0:17` reference courtyard!)
    let puffs: [([f32; 3], [f32; 3], [f32; 3], usize); 8] = [
        ([0.0, 0.0, 3.65], [2.20, 2.10, 1.65], [4.0, -5.0, 14.0], 1),
        ([-1.15, 0.30, 3.15], [1.65, 1.60, 1.35], [-8.0, 12.0, -22.0], 0),
        ([1.12, -0.22, 3.25], [1.70, 1.55, 1.35], [10.0, -10.0, 28.0], 2),
        ([0.15, 0.95, 3.35], [1.65, 1.55, 1.30], [12.0, 6.0, 38.0], 0),
        ([-0.25, -0.92, 3.20], [1.55, 1.50, 1.25], [-10.0, -8.0, -16.0], 2),
        ([0.05, 0.08, 4.55], [1.55, 1.50, 1.20], [6.0, 9.0, 44.0], 2),
        ([-0.75, -0.55, 4.05], [1.25, 1.20, 1.05], [-6.0, 14.0, 18.0], 1),
        ([0.78, 0.58, 4.10], [1.20, 1.25, 1.00], [8.0, -12.0, -30.0], 1),
    ];
    let ms = [m0, m1, m2];
    for (p, d, r, ci) in puffs {
        wb.block(xf, p, d, ms[ci].clone(), 0.09, r, 1.0);
    }
}

/// Build any `academy_*` world stage. Returns `Some((pieces, lighting, weather))` if handled!
pub fn try_build_academy_stage(
    kind: &str,
    origin: Vec3,
    needed_textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<(Vec<MeshPiece>, StageLighting, Option<WeatherKind>)> {
    if !kind.starts_with("academy_") {
        return None;
    }
    let mut wb = AcadBuilder { origin, items: Vec::new(), needed_textures };
    let mut lighting = StageLighting::default();

    match kind {
        "academy_practice_hall" => {
            // 1) Warm sunlit honey-cream ceramic tile floor (`surface::TILE`)
            let tile_floor = MaterialSpec::tile("dfd0a3");
            wb.block(Mat4::IDENTITY, [0.0, 1.5, -0.15], [26.0, 22.0, 0.30], tile_floor, 0.0, [0.0; 3], 1.0);

            let blue_dado = MaterialSpec::solid("1842b2", 0.02, 0.52);
            let gold_trim = MaterialSpec::solid("dfa934", 0.35, 0.34).with_clearcoat(0.28);
            let yellow_wall = MaterialSpec::stucco("e8ca74");
            let pillar_cream = MaterialSpec::solid("ebe0c4", 0.02, 0.54);
            let ceiling = MaterialSpec::solid("ede4c8", 0.0, 0.72);

            // 2) Back wall (`y = 6.2 m`) with Grand Central Archway (`x in [-2.6, +2.6]`, height 2.86m!)
            for side in [-1.0_f32, 1.0] {
                let wx = side * 7.6;
                wb.block(Mat4::IDENTITY, [wx, 6.25, 0.62], [9.6, 0.36, 1.24], blue_dado.clone(), 0.01, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [wx, 6.20, 1.30], [9.6, 0.44, 0.16], gold_trim.clone(), 0.015, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [wx, 6.25, 4.15], [9.6, 0.36, 5.70], yellow_wall.clone(), 0.01, [0.0; 3], 1.0);
                // Classical cream pilasters with stepped gold base & capital aligned cleanly with archway lintel!
                for px in [2.85_f32, 6.55, 10.6] {
                    let x = side * px;
                    wb.block(Mat4::IDENTITY, [x, 6.02, 3.25], [0.68, 0.62, 6.50], pillar_cream.clone(), 0.025, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [x, 5.98, 0.18], [0.84, 0.74, 0.36], gold_trim.clone(), 0.02, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [x, 5.98, 2.94], [0.86, 0.76, 0.22], gold_trim.clone(), 0.02, [0.0; 3], 1.0);
                }
                // Royal-blue gold-star banners hanging at hero-shot eye level between pilasters!
                add_star_banner(&mut wb, [side * 4.70, 6.00, 2.68], 0.0);
                add_star_banner(&mut wb, [side * 8.55, 6.00, 2.68], 0.0);
                // Warm mahogany wooden spectator bench along lower blue dado
                add_wooden_bench(&mut wb, [side * 4.75, 5.38, 0.0], 0.0);
                add_wooden_bench(&mut wb, [side * 8.45, 5.38, 0.0], 0.0);
            }

            // Overhead archway lintel + procedural SVG "PRACTICE HALL" signboard framed RIGHT above actors!
            wb.block(Mat4::IDENTITY, [0.0, 6.22, 5.02], [6.2, 0.42, 4.16], yellow_wall.clone(), 0.01, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 5.98, 2.94], [6.2, 0.56, 0.22], gold_trim.clone(), 0.02, [0.0; 3], 1.0);
            let sign_key = "acad_tex:sign_practice_hall".to_string();
            wb.needed_textures.push((sign_key.clone(), PathBuf::new(), false));
            wb.block(Mat4::IDENTITY, [0.0, 5.96, 3.56], [4.98, 0.14, 0.98], gold_trim.clone(), 0.02, [0.0; 3], 1.0);
            wb.push(
                front_sign_quad(4.88, 0.92),
                MaterialSpec::textured("ffffff", &sign_key, 0.05, 0.36),
                trs_deg([0.0, 5.88, 3.56], [0.0; 3], [1.0; 3]),
            );

            // Bright sunlit hallway + skylight alcove behind the open central archway!
            wb.block(Mat4::IDENTITY, [0.0, 10.6, 3.2], [8.4, 0.30, 6.6], MaterialSpec::solid("dce8fa", 0.0, 0.65), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 10.4, 0.62], [8.2, 0.32, 1.24], blue_dado.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 10.35, 1.30], [8.2, 0.36, 0.14], gold_trim.clone(), 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 8.6, 4.2], [6.6, 4.2, 0.18], MaterialSpec::emissive("cde9ff", 0.0, 0.3, 0.78), 0.0, [0.0; 3], 1.0);

            // 3) Left & Right Sunlit Side Walls (`x = ±10.6 m`) with Tall Arched Sky-Blue Windows!
            for side in [-1.0_f32, 1.0] {
                let x = side * 10.6;
                let yaw = if side < 0.0 { -90.0 } else { 90.0 };
                wb.block(Mat4::IDENTITY, [x, 0.5, 0.62], [0.36, 15.0, 1.24], blue_dado.clone(), 0.01, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [x - side * 0.05, 0.5, 1.30], [0.44, 15.0, 0.16], gold_trim.clone(), 0.015, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [x, 0.5, 4.15], [0.36, 15.0, 5.70], yellow_wall.clone(), 0.01, [0.0; 3], 1.0);
                for wy in [-2.8_f32, 0.5, 3.6] {
                    add_arched_window(&mut wb, [x - side * 0.18, wy, 2.88], yaw);
                }
                add_wooden_bench(&mut wb, [x - side * 0.88, 1.2, 0.0], yaw);
                add_wooden_bench(&mut wb, [x - side * 0.88, -2.2, 0.0], yaw);
            }
            // High sunlit ceiling + front wall behind camera for clean GI enclosure
            wb.block(Mat4::IDENTITY, [0.0, 1.5, 7.10], [26.0, 22.0, 0.25], ceiling, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, -7.8, 3.5], [24.0, 0.36, 7.2], yellow_wall, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, -7.75, 0.66], [24.0, 0.40, 1.32], blue_dado, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, -7.72, 1.38], [24.0, 0.44, 0.16], gold_trim, 0.0, [0.0; 3], 1.0);
            for bx in [-4.5_f32, 0.0, 4.5] {
                add_arched_window(&mut wb, [bx, -7.55, 3.35], 180.0);
            }

            // 4) Scattered beveled tan wooden/foam training blocks framing perimeter (center stage stays clean!)
            let tan = MaterialSpec::solid("d8b17b", 0.02, 0.56);
            let tan_dk = MaterialSpec::solid("c89c62", 0.02, 0.60);
            let blocks: [([f32; 3], [f32; 3], [f32; 3], bool); 14] = [
                ([-3.8, 2.4, 0.20], [0.68, 0.42, 0.40], [0.0, 0.0, 18.0], false),
                ([-3.2, 2.8, 0.18], [0.56, 0.36, 0.36], [0.0, 0.0, -24.0], true),
                ([-3.5, 2.6, 0.56], [0.54, 0.34, 0.34], [0.0, 0.0, 42.0], false),
                ([3.6, 2.2, 0.20], [0.72, 0.44, 0.40], [0.0, 0.0, -14.0], false),
                ([4.1, 2.6, 0.19], [0.58, 0.38, 0.38], [0.0, 0.0, 32.0], true),
                ([3.8, 2.4, 0.56], [0.52, 0.34, 0.34], [0.0, 0.0, -38.0], false),
                ([2.5, 3.6, 0.18], [0.60, 0.38, 0.36], [0.0, 0.0, 12.0], true),
                ([-2.6, 3.7, 0.18], [0.62, 0.38, 0.36], [0.0, 0.0, -22.0], false),
                ([-4.8, -0.8, 0.19], [0.62, 0.40, 0.38], [0.0, 0.0, 52.0], true),
                ([4.6, -0.6, 0.19], [0.64, 0.40, 0.38], [0.0, 0.0, -48.0], false),
                ([-3.9, -2.5, 0.16], [0.46, 0.30, 0.32], [0.0, 0.0, 26.0], true),
                ([3.4, -2.4, 0.16], [0.50, 0.32, 0.32], [0.0, 0.0, -16.0], false),
                ([-1.8, -3.3, 0.14], [0.36, 0.24, 0.28], [0.0, 0.0, 34.0], true),
                ([2.2, 0.8, 0.14], [0.38, 0.26, 0.28], [0.0, 0.0, -64.0], false),
            ];
            for (p, d, r, dk) in blocks {
                wb.block(Mat4::IDENTITY, p, d, if dk { tan_dk.clone() } else { tan.clone() }, 0.035, r, 1.0);
            }

            // 5) Crisp, Warm, Richly-Balanced Anime Daylight Lighting (zero washout!)
            lighting.sun_dir = Vec3::new(0.32, -0.52, 0.79).normalize();
            lighting.sun_color = [1.0, 0.97, 0.91];
            lighting.sun_energy = 1.72;
            lighting.sky_color = [0.72, 0.87, 1.0];
            lighting.sky_strength = 0.92;
            lighting.ground_color = [0.72, 0.66, 0.50];
            lighting.shadow_strength = 0.56;
            lighting.lights.push(ac_light(origin, [0.0, -1.0, 5.4], "fffdf5", 1.55, 15.0));
            lighting.lights.push(ac_light(origin, [-5.5, 1.5, 4.4], "d8f1ff", 1.25, 13.0));
            lighting.lights.push(ac_light(origin, [5.5, 1.5, 4.4], "d8f1ff", 1.25, 13.0));
            lighting.lights.push(ac_light(origin, [0.0, 5.2, 3.8], "eef7ff", 1.30, 11.0));
        }

        "academy_replay_courtyard" => {
            // Bright Outdoor Anime Courtyard ("REPLAY" scene `0:17-0:18`!)
            let grass = MaterialSpec::foliage("3e8b47");
            let stone_light = MaterialSpec::solid("d4dbe6", 0.02, 0.52);
            let stone_trim = MaterialSpec::solid("bfc7d6", 0.02, 0.58);
            let marble = MaterialSpec::solid("eaeff8", 0.02, 0.42).with_clearcoat(0.24);
            let gold = MaterialSpec::solid("e2b440", 0.45, 0.28);

            // Lush green lawn + stone plaza floor
            wb.block(Mat4::IDENTITY, [0.0, 2.0, -0.25], [46.0, 42.0, 0.50], grass, 0.0, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.5, -0.02], [13.5, 11.5, 0.12], stone_trim.clone(), 0.04, [0.0; 3], 1.0);

            // Raised Stone Sparring Stage (`z = 0.0` top surface at stage origin, with stepped apron below)
            wb.col(Mat4::IDENTITY, [0.0, 0.4, -0.16], 4.8, 0.34, stone_light.clone(), [0.0; 3], 16);
            wb.col(Mat4::IDENTITY, [0.0, 0.4, -0.26], 5.35, 0.22, stone_trim.clone(), [0.0; 3], 16);

            // Curved White Classical Marble Colonnade behind the sparring arena (`y = +4.4..+6.8`)
            for i in 0..7 {
                let a = (-60.0_f32 + i as f32 * 20.0).to_radians();
                let cx = a.sin() * 6.4;
                let cy = a.cos() * 6.4 - 0.5;
                wb.col(Mat4::IDENTITY, [cx, cy, 1.95], 0.28, 3.90, marble.clone(), [0.0; 3], 14);
                wb.block(Mat4::IDENTITY, [cx, cy, 0.14], [0.76, 0.76, 0.28], marble.clone(), 0.02, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [cx, cy, 3.88], [0.78, 0.78, 0.24], gold.clone(), 0.02, [0.0; 3], 1.0);
                if i < 6 {
                    let a2 = (-60.0_f32 + (i + 1) as f32 * 20.0).to_radians();
                    let mx = (a.sin() + a2.sin()) * 3.2;
                    let my = (a.cos() + a2.cos()) * 3.2 - 0.5;
                    let yaw = -((a + a2) * 0.5).to_degrees();
                    wb.block(Mat4::IDENTITY, [mx, my, 4.18], [2.45, 0.54, 0.44], marble.clone(), 0.03, [0.0, 0.0, yaw], 1.0);
                    wb.block(Mat4::IDENTITY, [mx, my, 0.42], [2.15, 0.26, 0.84], stone_light.clone(), 0.02, [0.0, 0.0, yaw], 1.0);
                }
            }

            // Stylized Blocky Emerald-Green & Cherry-Blossom Sakura Pink Anime Trees!
            let trees: [([f32; 3], f32, bool); 10] = [
                ([-6.2, 4.8, -0.05], 1.25, false),
                ([5.8, 4.6, -0.05], 1.32, true),
                ([8.2, 2.4, -0.05], 1.18, true),
                ([-8.5, 2.2, -0.05], 1.20, false),
                ([-3.2, 8.8, -0.05], 1.45, true),
                ([3.4, 9.0, -0.05], 1.40, false),
                ([0.2, 10.6, -0.05], 1.55, true),
                ([-9.8, 7.6, -0.05], 1.38, false),
                ([9.6, 7.2, -0.05], 1.35, true),
                ([-7.4, -4.5, -0.05], 1.10, false),
            ];
            for (p, sc, sakura) in trees {
                add_anime_blocky_tree(&mut wb, p, sc, sakura);
            }

            // Bright Cerulean Blue Daytime Sky Lighting!
            lighting.sun_dir = Vec3::new(-0.38, -0.46, 0.80).normalize();
            lighting.sun_color = [1.0, 0.97, 0.90];
            lighting.sun_energy = 1.88;
            lighting.sky_color = [0.54, 0.82, 1.0];
            lighting.sky_strength = 0.96;
            lighting.ground_color = [0.54, 0.64, 0.50];
            lighting.shadow_strength = 0.58;
            lighting.lights.push(ac_light(origin, [0.0, -3.5, 6.2], "fff9eb", 1.35, 16.0));
        }
        _ => return None,
    }

    Some((wb.into_merged(), lighting, None))
}

/// Build any `acad_*` Anime Academy 3D action prop (`katana_cyan`, `training_block`, `dust_puff`, `cyan_shards`).
pub fn try_build_academy_prop(spec: &ResolvedStageProp) -> Option<Vec<MeshPiece>> {
    let mut dummy = Vec::new();
    let mut wb = AcadBuilder { origin: Vec3::ZERO, items: Vec::new(), needed_textures: &mut dummy };
    match spec.kind.as_str() {
        "katana_cyan" => {
            // Iconic Ryu Katana: dark metallic spine + luminous cyan energy edge + gold guard + red pommel tassel!
            let blade_dk = MaterialSpec::solid("1d2330", 0.72, 0.24).with_clearcoat(0.65);
            let blade_cyan = MaterialSpec::emissive("38e8ff", 0.15, 0.14, 2.55);
            let gold = MaterialSpec::solid("f0be42", 0.78, 0.22);
            let hilt = MaterialSpec::cloth("151720");
            let crimson = MaterialSpec::cloth("dc2626");

            // Hilt (tsuka) centered at hand grip `(0,0,0)` extending toward `-Z`, blade extending toward `+Z`!
            wb.col(Mat4::IDENTITY, [0.0, 0.0, -0.10], 0.038, 0.38, hilt, [0.0; 3], 10);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.10], 0.108, 0.036, gold.clone(), [0.0; 3], 14);
            // Katana blade body + wider luminous cyan cutting edge + tapered tip!
            wb.block(Mat4::IDENTITY, [0.016, 0.0, 0.76], [0.056, 0.026, 1.30], blade_dk.clone(), 0.004, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [-0.028, 0.0, 0.76], [0.036, 0.022, 1.32], blade_cyan.clone(), 0.003, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 1.46], [0.068, 0.022, 0.18], blade_cyan, 0.003, [0.0, -14.0, 0.0], 1.0);
            // Pommel cap + dangling crimson silk tassel
            wb.ball(Mat4::IDENTITY, [0.0, 0.0, -0.30], 0.046, gold, [1.0; 3]);
            wb.push(torus(0.044, 0.013, 12, 6), crimson.clone(), trs_deg([0.0, 0.0, -0.35], [90.0, 0.0, 0.0], [1.0; 3]));
            wb.col(Mat4::IDENTITY, [0.0, -0.02, -0.46], 0.024, 0.20, crimson, [12.0, 0.0, 0.0], 8);
        }
        "training_block" => {
            let hex = spec.opts.get("color").and_then(|v| v.as_str()).unwrap_or("d8b17b");
            let mat = MaterialSpec::solid(hex, 0.02, 0.56);
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.56, 0.36, 0.28], mat, 0.032, [0.0; 3], 1.0);
        }
        "dust_puff" => {
            // Slimmer stylized vertical cartoon impact dust plume (`0:00`, never obscures MC!)
            let d0 = MaterialSpec::solid("d4cebd", 0.0, 0.90);
            let d1 = MaterialSpec::solid("c1baaa", 0.0, 0.92);
            let puffs: [([f32; 3], f32, bool); 7] = [
                ([0.0, 0.0, 0.34], 0.38, false),
                ([-0.30, -0.08, 0.24], 0.30, true),
                ([0.32, 0.08, 0.26], 0.32, false),
                ([0.08, 0.12, 0.78], 0.34, false),
                ([-0.14, -0.10, 1.08], 0.30, true),
                ([0.14, 0.04, 1.44], 0.28, false),
                ([-0.06, 0.06, 1.78], 0.24, true),
            ];
            for (p, r, dk) in puffs {
                wb.ball(Mat4::IDENTITY, p, r, if dk { d1.clone() } else { d0.clone() }, [1.05, 0.96, 0.92]);
            }
        }
        "cyan_shards" => {
            // Scattered glowing sky-blue stick/crystal debris shards on the floor (`0:11`!)
            let sh = MaterialSpec::solid("70c4ff", 0.18, 0.28).with_clearcoat(0.65);
            let sh_glow = MaterialSpec::emissive("58b8ff", 0.10, 0.22, 0.85);
            for i in 0..10 {
                let a = (i as f32 / 10.0) * TAU + 0.3;
                let r = 0.14 + (i % 3) as f32 * 0.16;
                let mat = if i % 3 == 0 { sh_glow.clone() } else { sh.clone() };
                wb.block(
                    Mat4::IDENTITY,
                    [r * a.cos(), r * a.sin(), 0.045 + (i % 2) as f32 * 0.02],
                    [0.055, 0.36 + (i % 3) as f32 * 0.06, 0.055],
                    mat,
                    0.01,
                    [12.0 * ((i % 3) as f32 - 1.0), 18.0, a.to_degrees() + 35.0],
                    1.0,
                );
            }
        }
        _ => return None,
    }
    Some(wb.into_merged())
}

/// Build any `acad_*` Anime Academy actor with sculpted UGC anime hair, crisp 512x512 procedural SVG
/// Roblox Classic R6 outfits, beveled sneaker soles, and crisp anime expression decals!
pub fn try_build_academy_actor(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    faces_dir: &Path,
    needed_textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<BuiltActor> {
    let role = spec.kind.strip_prefix("acad_")?;
    let opts = &spec.opts;
    let opt_str = |k: &str| opts.get(k).and_then(|v| v.as_str()).map(String::from);

    let is_fem = matches!(role, "blue_girl" | "silver_girl" | "purple_girl" | "plaid_girl");
    let rig_key = if is_fem { "girl_ugc" } else { "dante_blue" };
    let head_data = rig_heads.get(rig_key).or_else(|| rig_heads.values().next())?;

    let (def_skin, def_hair, def_torso, def_arm, def_leg, sole_hex, satin_cc) = match role {
        "mc" => ("f4cdb0", "swept_silver", "mc_torso", "mc_arm", "mc_leg", "d1d5db", 0.25),
        "ryu" => ("f3c6a3", "crimson_spiky", "ryu_torso", "ryu_arm", "ryu_leg", "991b1b", 0.38),
        "blue_girl" => ("f7d3b8", "blue_braid", "sailor_torso", "sailor_arm", "sailor_leg", "1e1b24", 0.14),
        "silver_girl" => ("f5d0b5", "long_wave_silver", "goth_purple_torso", "goth_purple_arm", "dark_jeans", "e5e7eb", 0.18),
        "purple_girl" => ("f3ccb0", "long_wave_purple", "goth_purple_torso", "goth_purple_arm", "dark_jeans", "d8b4fe", 0.20),
        "green_boy" => ("f2c6a2", "messy_green", "plaid_blue_torso", "plaid_blue_arm", "dark_jeans", "cbd5e1", 0.10),
        "orange_boy" => ("f1c5a4", "bob_orange", "varsity_torso", "varsity_arm", "dark_jeans", "e2e8f0", 0.14),
        "blonde_boy" => ("e8b994", "curly_blonde", "orange_hoodie_torso", "orange_hoodie_arm", "dark_jeans", "f8fafc", 0.12),
        "plaid_girl" => ("f3c7a6", "ponytail_black", "plaid_red_torso", "plaid_red_arm", "dark_jeans", "1e293b", 0.12),
        _ => ("f1c5a4", "swept_silver", "varsity_torso", "varsity_arm", "dark_jeans", "d1d5db", 0.14),
    };

    let skin_hex = opt_str("skin").unwrap_or_else(|| def_skin.to_string());
    let hair_style = opt_str("hair").unwrap_or_else(|| def_hair.to_string());
    let torso_key = format!("acad_tex:{}", opt_str("torso_tex").unwrap_or_else(|| def_torso.to_string()));
    let arm_key = format!("acad_tex:{}", opt_str("arm_tex").unwrap_or_else(|| def_arm.to_string()));
    let leg_key = format!("acad_tex:{}", opt_str("leg_tex").unwrap_or_else(|| def_leg.to_string()));

    for k in [&torso_key, &arm_key, &leg_key] {
        needed_textures.push((k.clone(), PathBuf::new(), false));
    }

    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();

    // 1) Crisp Roblox beveled head with soft RGB subsurface anime skin!
    let skin_lin = hex_linear(&skin_hex);
    pieces.push((
        BoneId::Head,
        MeshPiece {
            mesh: head_data.head_mesh.clone(),
            mat: MaterialSpec {
                base_color: [skin_lin[0], skin_lin[1], skin_lin[2], 1.0],
                emissive: [0.0; 4],
                roughness: 0.50,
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

    // 2) Crisp UV-mapped Classic Roblox R6 Body (`r6_uv_box` + 512x512 procedural SVG outfits!)
    let mut mat_torso = MaterialSpec::ropa2d(&torso_key).with_clearcoat(satin_cc);
    mat_torso.roughness = if satin_cc > 0.28 { 0.48 } else { 0.64 };
    let mut mat_arm = MaterialSpec::ropa2d(&arm_key).with_clearcoat(satin_cc);
    mat_arm.roughness = mat_torso.roughness;
    let mat_leg = MaterialSpec::ropa2d(&leg_key);

    pieces.push((
        BoneId::Torso,
        MeshPiece {
            mesh: r6_uv_box([0.88, 0.46, 0.86], 0.028),
            mat: mat_torso,
            local_mat: trs_deg([0.0, 0.0, 0.43], [0.0; 3], [1.0; 3]),
        },
    ));
    for bone in [BoneId::ArmL, BoneId::ArmR] {
        pieces.push((
            bone,
            MeshPiece {
                mesh: r6_uv_box([0.42, 0.43, 0.84], 0.026),
                mat: mat_arm.clone(),
                local_mat: trs_deg([0.0, 0.0, -0.42], [0.0; 3], [1.0; 3]),
            },
        ));
    }
    let sole_mat = MaterialSpec::solid(sole_hex, 0.04, 0.56);
    let tread_mat = MaterialSpec::solid("6b7280", 0.02, 0.74);
    for bone in [BoneId::LegL, BoneId::LegR] {
        pieces.push((
            bone,
            MeshPiece {
                mesh: r6_uv_box([0.42, 0.44, 0.84], 0.026),
                mat: mat_leg.clone(),
                local_mat: trs_deg([0.0, 0.0, -0.42], [0.0; 3], [1.0; 3]),
            },
        ));
        // Sculpted 3D sneaker sole plate + recessed tread detail (visible when knocked onto back at 0:01!)
        let mut sole = CpuMesh::new();
        sole.append_transformed(&beveled_box([0.425, 0.46, 0.055], 0.012, 1.0), trs_deg([0.0, -0.01, -0.835], [0.0; 3], [1.0; 3]));
        pieces.push((bone, MeshPiece { mesh: sole, mat: sole_mat.clone(), local_mat: Mat4::IDENTITY }));
        let mut tread = CpuMesh::new();
        for ty in [-0.12_f32, 0.0, 0.12] {
            tread.append_transformed(&beveled_box([0.32, 0.05, 0.012], 0.003, 1.0), trs_deg([0.0, ty, -0.862], [0.0; 3], [1.0; 3]));
        }
        pieces.push((bone, MeshPiece { mesh: tread, mat: tread_mat.clone(), local_mat: Mat4::IDENTITY }));
    }

    // 3) Sculpted & Textured Roblox UGC Anime Hair with `BoneId::HairSec` secondary physics!
    build_ugc_anime_hair(&mut pieces, &hair_style, needed_textures);

    // 4) Crisp Anime Expression Face Decals (procedural `acad_face:*` OR studio `faces/*.png`!)
    let mut face_keys: Vec<(u32, String)> = Vec::new();
    let default_face = match role {
        "ryu" => "acad_face:ryu_smirk",
        "blue_girl" => "acad_face:girl_cheerful",
        _ => "acad_face:crowd_smile",
    };
    let raw_faces: Vec<(u32, String)> = if spec.faces.is_empty() {
        vec![(0, default_face.to_string())]
    } else {
        spec.faces.clone()
    };
    for (f, fname) in raw_faces {
        if fname.starts_with("acad_face:") {
            needed_textures.push((fname.clone(), PathBuf::new(), false));
            face_keys.push((f, fname));
        } else {
            let key = format!("bface:{fname}");
            let path = faces_dir.join(format!("{fname}.png"));
            needed_textures.push((key.clone(), path, false));
            face_keys.push((f, key));
        }
    }

    // 5) Hand props (e.g., Ryu's glowing cyan katana resting on right shoulder!)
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
        let mut pcs = try_build_academy_prop(&dummy_sp).unwrap_or_else(|| {
            crate::cast::build_hand_prop_pieces(&pr.model, [0.0; 3], [0.0; 3], 1.0)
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
        timed_pieces: Vec::new(),
        chest_star: None,
        face_mesh: head_data.face_mesh.clone(),
        face_keys,
        wrist_digit: None,
        hand_props,
        anchors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn practice_hall_and_replay_courtyard_build_cleanly() {
        let mut tex = Vec::new();
        let (hall_pieces, hall_light, _) =
            try_build_academy_stage("academy_practice_hall", Vec3::ZERO, &mut tex)
                .expect("academy_practice_hall must build");
        assert!(hall_pieces.len() >= 6, "Practice hall needs rich multi-material architecture");
        assert!(tex.iter().any(|(k, _, _)| k == "acad_tex:sign_practice_hall"));
        assert!(hall_light.sun_energy > 1.5);

        let (court_pieces, court_light, _) =
            try_build_academy_stage("academy_replay_courtyard", Vec3::new(40.0, 0.0, 0.0), &mut tex)
                .expect("academy_replay_courtyard must build");
        assert!(court_pieces.len() >= 5, "Replay courtyard needs stage, colonnade & sakura/green trees");
        assert!(court_light.sky_color[2] > 0.9);
    }
}
