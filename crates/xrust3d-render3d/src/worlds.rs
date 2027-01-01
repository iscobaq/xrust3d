use crate::models::{anchor_surface, build_model};
use anyhow::{bail, Result};
use xrust3d_core::motion::Models;
use crate::cast::MeshPiece;
use crate::materials::{hex_linear, MaterialSpec};
use crate::mesh::{beveled_box, cylinder, torus, trs_deg, uv_sphere, CpuMesh};
use glam::{Mat4, Vec3};
use xrust3d_core::plan::ResolvedStageProp;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct StageLight {
    pub pos: Vec3,
    pub radius: f32,
    pub color: [f32; 3],
    pub energy: f32,
}

#[derive(Clone, Debug)]
pub struct StageLighting {
    pub sun_dir: Vec3,     // normalized direction TO sun
    pub sun_color: [f32; 3],
    pub sun_energy: f32,
    pub sky_color: [f32; 3],
    pub sky_strength: f32,
    pub ground_color: [f32; 3],
    pub shadow_strength: f32,
    pub lights: Vec<StageLight>,
    /// Clear blue daytime sky with white clouds and no stars.
    pub day: bool,
}

impl Default for StageLighting {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.45, -0.55, 0.70).normalize(),
            sun_color: [1.0, 0.96, 0.88],
            sun_energy: 2.0,
            sky_color: [0.58, 0.72, 0.96],
            sky_strength: 0.75,
            ground_color: [0.42, 0.36, 0.28],
            shadow_strength: 0.80,
            lights: Vec::new(),
            day: false,
        }
    }
}

/// Animated 6-eyed stone statue state (for Gran Salón & Arena!)
#[derive(Clone, Debug)]
pub struct AnimatedStatue {
    pub origin: Vec3,
    pub eye_pieces: Vec<MeshPiece>,
    pub lid_pieces: Vec<(MeshPiece, Vec3)>,
    pub eye_keys: Vec<(u32, f32)>, // (frame, n_open: 0.0, 0.5, 1.0..6.0)
}

/// Animated tally lines on the infirmary wall (appear 1..8 across frames!)
#[derive(Clone, Debug)]
pub struct AnimatedTallies {
    pub lines: Vec<MeshPiece>,
    pub reveal_start: Option<u32>,
    pub reveal_step: u32,
}

#[derive(Clone, Debug)]
pub struct BuiltStage {
    pub name: String,
    pub origin: Vec3,
    pub static_pieces: Vec<MeshPiece>,
    pub lighting: StageLighting,
    pub statue: Option<AnimatedStatue>,
    pub tallies: Option<AnimatedTallies>,
    pub weather: Option<crate::star_village::WeatherKind>,
}

struct WorldBuilder<'a> {
    origin: Vec3,
    items: Vec<(CpuMesh, MaterialSpec, Mat4)>,
    assets_dir: &'a Path,
    needed_textures: &'a mut Vec<(String, std::path::PathBuf, bool)>,
}

impl<'a> WorldBuilder<'a> {
    fn tex_mat(&mut self, hex: &str, tex_name: &str, metallic: f32, rough: f32) -> MaterialSpec {
        let path = self.assets_dir.join("baam_ugc").join(format!("{tex_name}.png"));
        if path.is_file() {
            let key = format!("ugc:{tex_name}");
            self.needed_textures.push((key.clone(), path, true));
            MaterialSpec::textured(hex, &key, metallic, rough)
        } else {
            MaterialSpec::solid(hex, metallic, rough)
        }
    }

    fn push(&mut self, mesh: CpuMesh, mat: MaterialSpec, local: Mat4) {
        self.items.push((mesh, mat, Mat4::from_translation(self.origin) * local));
    }

    fn block(&mut self, parent: Mat4, loc: [f32; 3], dims: [f32; 3], mat: MaterialSpec, bevel: f32, rot: [f32; 3], freq: f32) {
        let m = beveled_box(dims, bevel, freq);
        self.push(m, mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn ball(&mut self, parent: Mat4, loc: [f32; 3], r: f32, mat: MaterialSpec, scale: [f32; 3]) {
        let m = uv_sphere(r, scale, 16, 10, false);
        self.push(m, mat, parent * trs_deg(loc, [0.0; 3], [1.0; 3]));
    }

    fn col(&mut self, parent: Mat4, loc: [f32; 3], r: f32, h: f32, mat: MaterialSpec, rot: [f32; 3], segs: u32) {
        let m = cylinder(r, h, segs);
        self.push(m, mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn ring(&mut self, parent: Mat4, loc: [f32; 3], r: f32, tube: f32, mat: MaterialSpec, rot: [f32; 3], segs: u32) {
        let m = torus(r, tube, segs, 10);
        self.push(m, mat, parent * trs_deg(loc, rot, [1.0; 3]));
    }

    fn into_merged(self) -> Vec<MeshPiece> {
        let mut grouped: Vec<(MaterialSpec, CpuMesh)> = Vec::new();
        for (mesh, mat, lm) in self.items {
            if let Some((_, ex)) = grouped.iter_mut().find(|(m, _)| {
                m.texture == mat.texture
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

fn banner_6eyes(wb: &mut WorldBuilder, parent: Mat4, loc: [f32; 3], rot: [f32; 3], scale: f32, cloth_hex: &str) {
    let f = parent * trs_deg(loc, rot, [scale; 3]);
    let gold = MaterialSpec::solid("e8b84b", 0.55, 0.30);
    let cloth = MaterialSpec::solid(cloth_hex, 0.02, 0.72);
    wb.block(f, [0.0; 3], [1.35, 0.07, 3.4], cloth, 0.015, [0.0; 3], 1.0);
    for sx in [-1.0_f32, 1.0] {
        wb.block(f, [sx * 0.60, -0.045, 0.0], [0.045, 0.02, 3.25], gold.clone(), 0.0, [0.0; 3], 1.0);
    }
    wb.ring(f, [0.0, -0.05, 0.35], 0.42, 0.03, gold.clone(), [90.0, 0.0, 0.0], 24);
    for row in [-1.0_f32, 0.0, 1.0] {
        for col_s in [-1.0_f32, 1.0] {
            wb.block(f, [col_s * 0.16, -0.058, 0.35 + row * 0.16], [0.18, 0.016, 0.06], gold.clone(), 0.01, [0.0; 3], 1.0);
        }
    }
}

fn build_bread8_at(wb: &mut WorldBuilder, parent: Mat4, loc: [f32; 3], rot: [f32; 3], scale: f32) {
    let r = parent * trs_deg(loc, rot, [scale; 3]);
    let crust = MaterialSpec::solid("d98a36", 0.02, 0.54);
    for sz in [-0.14_f32, 0.14] {
        wb.ring(r, [0.0, 0.0, sz], 0.14, 0.068, crust.clone(), [90.0, 0.0, 0.0], 20);
    }
}

/// Exact port of `mundos_ocho.py:make_statue` (colossal 6-eyed stone statue with animated glowing gold eyes!).
#[allow(clippy::too_many_arguments)]
fn build_statue(
    wb: &mut WorldBuilder,
    loc: [f32; 3],
    yaw: f32,
    kneeling: bool,
    cracked: bool,
    arm_broken: bool,
    eye_keys: Vec<(u32, f32)>,
) -> AnimatedStatue {
    let r = trs_deg(loc, [0.0, 0.0, yaw], [1.0; 3]);
    let stone = wb.tex_mat("a8a397", "v32_cellar_stone_plaster", 0.02, 0.74);
    let stone_dk = MaterialSpec::solid("7f7a6f", 0.02, 0.78);
    let crack_m = MaterialSpec::solid("1c1b18", 0.05, 0.82);

    let body_z = if kneeling { 1.55 } else { 2.15 };
    let body_pitch = if kneeling { 14.0 } else { 0.0 };
    let body = r * trs_deg([0.0, 0.0, body_z], [body_pitch, 0.0, 0.0], [1.0; 3]);

    if !kneeling {
        wb.block(r, [0.0, 0.0, 0.42], [2.8, 2.2, 0.84], stone_dk.clone(), 0.06, [0.0; 3], 0.35);
        for sx in [-1.0_f32, 1.0] {
            wb.block(r, [sx * 0.52, 0.0, 1.35], [0.78, 0.82, 1.25], stone.clone(), 0.06, [0.0; 3], 0.35);
        }
    } else {
        wb.block(r, [-0.50, 0.15, 0.52], [0.78, 1.15, 0.92], stone.clone(), 0.06, [0.0; 3], 0.35);
        wb.block(r, [0.52, -0.45, 0.52], [0.78, 0.82, 1.05], stone.clone(), 0.06, [0.0; 3], 0.35);
        for ang in (0..360).step_by(45) {
            let rad = (ang as f32).to_radians();
            wb.block(r, [-0.45 + 0.7 * rad.cos(), 0.15 + 0.7 * rad.sin(), 0.02], [0.95, 0.07, 0.04], crack_m.clone(), 0.0, [0.0, 0.0, ang as f32], 1.0);
        }
    }

    // Colossal torso + pauldrons
    wb.block(body, [0.0, 0.0, 0.55], [1.95, 1.12, 1.75], stone.clone(), 0.08, [0.0; 3], 0.35);
    for sx in [-1.0_f32, 1.0] {
        wb.block(body, [sx * 1.15, 0.0, 1.18], [0.68, 0.92, 0.56], stone_dk.clone(), 0.08, [0.0; 3], 0.35);
    }

    // Arms (right arm optionally broken off on the arena floor in Cap 7-8!)
    let arm_l = body * trs_deg([-1.22, -0.05, 0.95], [-42.0, 0.0, 18.0], [1.0; 3]);
    wb.block(arm_l, [0.0, 0.0, -0.58], [0.62, 0.66, 1.35], stone.clone(), 0.06, [0.0; 3], 0.35);
    let arm_r = if arm_broken {
        body * trs_deg([1.95, -0.95, -1.25], [84.0, 24.0, -40.0], [1.0; 3])
    } else {
        body * trs_deg([1.22, -0.05, 0.95], [-42.0, 0.0, -18.0], [1.0; 3])
    };
    wb.block(arm_r, [0.0, 0.0, -0.58], [0.62, 0.66, 1.35], stone.clone(), 0.06, [0.0; 3], 0.35);

    // Giant stone greatsword resting in front
    wb.block(body, [0.0, -0.85, -0.25], [0.28, 0.12, 3.1], stone_dk.clone(), 0.03, [0.0; 3], 0.35);
    wb.block(body, [0.0, -0.85, 0.75], [1.25, 0.18, 0.22], stone_dk.clone(), 0.03, [0.0; 3], 0.35);

    // Monumental sculpted head + mane + beard + crown
    let head = body * trs_deg([0.0, -0.04, 1.85], [0.0; 3], [1.0; 3]);
    wb.col(head, [0.0, 0.0, 0.54], 0.66, 1.24, stone.clone(), [0.0; 3], 24);
    for ang_d in (-120..=120).step_by(24) {
        let a = (ang_d as f32).to_radians();
        wb.block(head, [a.sin() * 0.62, a.cos() * 0.56, 0.42], [0.26, 0.24, 1.12], stone_dk.clone(), 0.07, [0.0, 0.0, -(ang_d as f32)], 1.0);
    }
    for (bx, bh) in [(-0.26_f32, 0.58_f32), (0.0, 0.74), (0.26, 0.58)] {
        wb.block(head, [bx, -0.52, -0.06], [0.26, 0.28, bh], stone_dk.clone(), 0.07, [0.0; 3], 1.0);
    }
    wb.col(head, [0.0, 0.0, 1.18], 0.68, 0.20, stone_dk.clone(), [0.0; 3], 22);
    for (cx, cy, ch) in [(-0.52_f32, -0.42_f32, 0.48_f32), (0.0, -0.52, 0.62), (0.52, -0.42, 0.48), (-0.52, 0.35, 0.42), (0.52, 0.35, 0.42)] {
        wb.block(head, [cx, cy, 1.25 + ch * 0.4], [0.16, 0.16, ch], stone_dk.clone(), 0.03, [0.0; 3], 1.0);
    }

    if cracked {
        for (gx, gy, gz, gr) in [
            (0.0_f32, 0.57_f32, 0.95_f32, 16.0_f32),
            (0.18, 0.57, 0.55, -22.0),
            (-0.12, 0.57, 0.15, 18.0),
            (-0.55, -0.58, 0.75, -35.0),
            (0.42, -0.58, 0.32, 28.0),
        ] {
            wb.block(body, [gx, gy, gz], [0.07, 0.05, 0.58], crack_m.clone(), 0.0, [0.0, gr, 0.0], 1.0);
        }
        let bolt_m = MaterialSpec::emissive("38bdf8", 0.1, 0.3, 1.2);
        wb.block(arm_l, [0.0, -0.34, -0.35], [0.06, 0.04, 0.42], bolt_m.clone(), 0.0, [0.0, 28.0, 0.0], 1.0);
        wb.block(arm_l, [0.08, -0.34, -0.65], [0.06, 0.04, 0.38], bolt_m, 0.0, [0.0, -24.0, 0.0], 1.0);
        wb.col(body, [1.12, -0.38, 1.38], 0.03, 0.95, MaterialSpec::solid("7a4c28", 0.05, 0.65), [55.0, 22.0, 0.0], 8);
        wb.block(body, [1.28, -0.68, 1.62], [0.12, 0.02, 0.18], MaterialSpec::solid("e83b3b", 0.05, 0.6), 0.0, [55.0, 22.0, 0.0], 1.0);
    }

    // 6 Animated Eyes + Lids in stage-world coordinates
    let head_world = Mat4::from_translation(wb.origin) * head;
    let gold_eye = MaterialSpec::emissive("ffe454", 0.2, 0.18, 3.2);
    let mut eye_pieces = Vec::with_capacity(6);
    let mut lid_pieces = Vec::with_capacity(6);

    for idx in 0..6 {
        let row = idx / 2;
        let col_s = if idx % 2 == 0 { -1.0_f32 } else { 1.0 };
        let ex = col_s * 0.28;
        let ez = 0.88 - row as f32 * 0.24;

        let mut em = beveled_box([0.26, 0.04, 0.11], 0.015, 1.0);
        em.append_transformed(&beveled_box([0.05, 0.01, 0.09], 0.0, 1.0), trs_deg([0.0, -0.022, 0.0], [0.0; 3], [1.0; 3]));
        let ey_mat = head_world * trs_deg([ex, -0.592, ez], [0.0; 3], [1.0; 3]);
        eye_pieces.push(MeshPiece { mesh: em, mat: gold_eye.clone(), local_mat: ey_mat });

        let mut lm = beveled_box([0.30, 0.05, 0.14], 0.012, 1.0);
        lm.append_transformed(&beveled_box([0.26, 0.012, 0.024], 0.0, 1.0), trs_deg([0.0, -0.028, 0.0], [0.0; 3], [1.0; 3]));
        let lid_mat = head_world * trs_deg([ex, -0.605, ez], [0.0; 3], [1.0; 3]);
        lid_pieces.push((
            MeshPiece { mesh: lm, mat: stone_dk.clone(), local_mat: lid_mat },
            head_world.transform_point3(Vec3::new(ex, -0.605, ez + 0.045)),
        ));
    }

    AnimatedStatue {
        origin: wb.origin,
        eye_pieces,
        lid_pieces,
        eye_keys,
    }
}

fn parse_params(spec: &str) -> (&str, HashMap<String, String>) {
    let mut map = HashMap::new();
    let Some((name, rest)) = spec.split_once(':') else {
        return (spec, map);
    };
    for pair in rest.split(',') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    (name.trim(), map)
}

fn parse_eye_keys(s: Option<&String>) -> Vec<(u32, f32)> {
    let Some(raw) = s else { return vec![(0, 0.0)] };
    let mut out = Vec::new();
    for tok in raw.split(';') {
        if let Some((f_s, v_s)) = tok.split_once(':') {
            if let (Ok(f), Ok(v)) = (f_s.trim().parse::<u32>(), v_s.trim().parse::<f32>()) {
                out.push((f, v));
            }
        }
    }
    out.sort_by_key(|(f, _)| *f);
    if out.is_empty() {
        out.push((0, 0.0));
    }
    out
}

fn make_light(origin: Vec3, loc: [f32; 3], hex: &str, energy: f32, radius: f32) -> StageLight {
    let c = hex_linear(hex);
    StageLight {
        pos: origin + Vec3::from(loc),
        radius,
        color: [c[0], c[1], c[2]],
        energy,
    }
}

/// Deterministic lightweight PRNG matching Blender arena crowd variety without external deps.
struct SimpleRng(u64);
impl SimpleRng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[(self.next_u32() as usize) % slice.len()]
    }
}

/// Build an entire world stage from `SceneIr` stage component strings (`ocho_arena`, `ocho_salon`, `ocho_enfermeria`, etc.).
pub fn build_stage(
    name: &str,
    origin: Vec3,
    components: &[String],
    sky_color_hex: &str,
    sky_strength: f32,
    assets_dir: &Path,
    needed_textures: &mut Vec<(String, std::path::PathBuf, bool)>,
    models: &Models,
) -> Result<BuiltStage> {
    let mut wb = WorldBuilder {
        origin,
        items: Vec::new(),
        assets_dir,
        needed_textures,
    };
    let sky_lin = hex_linear(sky_color_hex);
    let mut lighting = StageLighting {
        sky_color: [sky_lin[0], sky_lin[1], sky_lin[2]],
        sky_strength,
        ..StageLighting::default()
    };
    let mut statue: Option<AnimatedStatue> = None;
    let mut tallies: Option<AnimatedTallies> = None;
    let mut weather: Option<crate::star_village::WeatherKind> = None;
    let mut extra_star_pieces: Vec<MeshPiece> = Vec::new();

    for comp in components {
        let (kind, params) = parse_params(comp);
        if let Some((pcs, l, w)) = crate::star_village::try_build_star_stage(
            kind,
            origin,
            wb.assets_dir,
            wb.needed_textures,
        ) {
            extra_star_pieces.extend(pcs);
            lighting = l;
            weather = w;
            continue;
        }
        if let Some((pcs, l, w)) = crate::academy_world::try_build_academy_stage(
            kind,
            origin,
            wb.needed_textures,
        ) {
            extra_star_pieces.extend(pcs);
            lighting = l;
            weather = w;
            continue;
        }
        let p_bool = |k: &str, def: bool| params.get(k).map(|v| v == "true" || v == "1").unwrap_or(def);
        let p_u32 = |k: &str, def: u32| params.get(k).and_then(|v| v.parse().ok()).unwrap_or(def);
        let p_f32 = |k: &str, def: f32| params.get(k).and_then(|v| v.parse().ok()).unwrap_or(def);

        match kind {
            "ocho_arena" => {
                let holes = p_u32("holes", 0);
                let patched = p_bool("patched", false);
                let statue_kneeling = p_bool("statue_kneeling", false);
                let cracked = p_bool("cracked", false);
                let arm_broken = p_bool("arm_broken", false);
                let night = p_bool("night", false);
                let crowd = p_bool("crowd", true);
                let doors_static = p_bool("doors", true);
                let stairs = p_bool("stairs", false);
                let statue_x = p_f32("statue_x", 0.0);
                let statue_y = p_f32("statue_y", 2.2);

                let gold = MaterialSpec::solid("e8a342", 0.55, 0.29);
                let chalk = wb.tex_mat("f7efe2", "v32_cellar_stone_plaster", 0.03, 0.66);
                let marble = wb.tex_mat("f7e5c8", "v33_cathedral_marble_floor", 0.04, 0.56);
                let ink = MaterialSpec::solid("233357", 0.04, 0.55);

                // Sky backdrop + Arena stone floor + central gold/navy rings
                let sky_m = MaterialSpec::emissive(if night { "101b3d" } else { "74aef0" }, 0.0, 0.9, if night { 0.60 } else { 0.85 });
                wb.block(Mat4::IDENTITY, [0.0, 26.0, 12.0], [70.0, 0.3, 32.0], sky_m, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.18], [34.0, 30.0, 0.36], marble, 0.02, [0.0; 3], 0.18);
                wb.ring(Mat4::IDENTITY, [0.0, 0.0, 0.01], 5.6, 0.06, gold.clone(), [0.0; 3], 64);
                wb.ring(Mat4::IDENTITY, [0.0, 0.0, 0.01], 5.4, 0.05, ink, [0.0; 3], 64);

                // Side colonnade & 6-eye banners
                for sx in [-1.0_f32, 1.0] {
                    for iy in (-6..=8).step_by(3) {
                        wb.col(Mat4::IDENTITY, [sx * 10.5, iy as f32, 3.6], 0.42, 7.2, chalk.clone(), [0.0; 3], 14);
                    }
                    wb.block(Mat4::IDENTITY, [sx * 10.5, 1.0, 7.3], [0.95, 18.0, 0.85], chalk.clone(), 0.03, [0.0; 3], 0.16);
                    wb.block(Mat4::IDENTITY, [sx * 10.5, 1.0, 7.0], [1.05, 18.0, 0.12], gold.clone(), 0.0, [0.0; 3], 1.0);
                    for iy in [-3.0_f32, 3.0] {
                        banner_6eyes(&mut wb, Mat4::IDENTITY, [sx * 10.0, iy, 4.6], [0.0, 0.0, sx * 90.0], 0.92, "26438f");
                    }
                }

                // Back wall + central metallic doors
                wb.block(Mat4::IDENTITY, [0.0, 9.2, 3.6], [22.0, 0.65, 7.2], chalk.clone(), 0.03, [0.0; 3], 0.16);
                wb.block(Mat4::IDENTITY, [0.0, 9.2, 7.3], [22.4, 0.95, 0.75], chalk.clone(), 0.03, [0.0; 3], 0.16);
                wb.block(Mat4::IDENTITY, [0.0, 8.85, 7.0], [22.4, 0.18, 0.14], gold.clone(), 0.0, [0.0; 3], 1.0);
                if doors_static {
                    let door_m = MaterialSpec::solid("4a5366", 0.6, 0.35);
                    for sx in [-1.0_f32, 1.0] {
                        wb.block(Mat4::IDENTITY, [sx * 0.95, 8.82, 2.2], [1.85, 0.24, 4.3], door_m.clone(), 0.02, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [sx * 0.95, 8.68, 2.2], [1.45, 0.04, 3.7], gold.clone(), 0.01, [0.0; 3], 1.0);
                    }
                }
                if stairs {
                    let stair_m = MaterialSpec::solid("dfd0b8", 0.02, 0.68);
                    for stp in 0..4 {
                        wb.block(Mat4::IDENTITY, [-6.2, -3.5 + stp as f32 * 0.7, 0.25 + stp as f32 * 0.45], [3.2, 0.72, 0.50], stair_m.clone(), 0.02, [0.0; 3], 1.0);
                    }
                }

                // Comic wall holes 1..3 (or Kade's patched brick + red "window" curtain!)
                let hole_xs = [4.4_f32, 6.8, -5.2];
                let hz = if crowd { 2.85 } else { 1.65 };
                for h_idx in 0..(holes.min(3) as usize) {
                    let hx = hole_xs[h_idx];
                    if patched && h_idx < 2 {
                        wb.block(Mat4::IDENTITY, [hx, 8.82, hz], [1.55, 0.18, 2.25], MaterialSpec::solid("d6c9b4", 0.02, 0.72), 0.02, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [hx, 8.74, hz], [1.32, 0.05, 2.02], MaterialSpec::solid("c2b59f", 0.02, 0.74), 0.01, [0.0; 3], 1.0);
                    } else if patched && h_idx == 2 {
                        wb.block(Mat4::IDENTITY, [hx, 8.84, hz], [1.55, 0.12, 2.25], MaterialSpec::solid("101624", 0.0, 0.9), 0.0, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [hx, 8.66, hz + 1.20], [1.85, 0.10, 0.10], MaterialSpec::solid("5c3c24", 0.04, 0.58), 0.02, [0.0; 3], 1.0);
                        for cx in [-0.52_f32, 0.52] {
                            wb.block(Mat4::IDENTITY, [hx + cx, 8.68, hz + 0.03], [0.52, 0.14, 2.28], MaterialSpec::solid("c9364a", 0.02, 0.72), 0.04, [0.0; 3], 1.0);
                        }
                    } else {
                        wb.block(Mat4::IDENTITY, [hx, 8.82, hz], [1.28, 0.22, 1.95], MaterialSpec::solid("0b0e17", 0.0, 0.92), 0.08, [0.0; 3], 1.0);
                        for ang in (0..360).step_by(45) {
                            let rad = (ang as f32).to_radians();
                            wb.block(Mat4::IDENTITY, [hx + 0.85 * rad.cos(), 8.82, hz + 1.05 * rad.sin()], [0.45, 0.08, 0.08], MaterialSpec::solid("2e2b26", 0.0, 0.85), 0.0, [0.0, ang as f32, 0.0], 1.0);
                        }
                    }
                }

                // Bleachers & Stylized Roblox Audience
                if crowd {
                    let bleacher = MaterialSpec::solid("dfd0b8", 0.02, 0.68);
                    for row_i in 0..3 {
                        let gy = 5.0 + row_i as f32 * 1.15;
                        let gz = 0.42 + row_i as f32 * 0.65;
                        for sx in [-1.0_f32, 1.0] {
                            wb.block(Mat4::IDENTITY, [sx * 6.2, gy, gz * 0.5], [7.6, 1.12, gz], bleacher.clone(), 0.02, [0.0; 3], 1.0);
                        }
                    }
                    let mut rng = SimpleRng(424242);
                    let suits = ["162138", "1e2c4a", "2e1a2e", "183040", "221e3b"];
                    let hairs = ["2e1b11", "8f5124", "14161f", "7d1d1a", "423063", "c4793d", "241812", "8c3b52"];
                    let skins = ["f0c8ab", "dca986", "8a5c3c", "f5d9c6"];
                    let ties = ["d9a43b", "c9364a", "3b82d6", "38a878"];
                    let shirt_w = MaterialSpec::solid("f2f5fa", 0.01, 0.62);
                    let eye_dk = MaterialSpec::solid("161924", 0.01, 0.40);
                    let eye_hi = MaterialSpec::solid("f5f8ff", 0.0, 0.30);

                    for row_i in 0..3 {
                        let gy = 5.0 + row_i as f32 * 1.15;
                        let gz = 0.42 + row_i as f32 * 0.65;
                        for sx in [-1.0_f32, 1.0] {
                            for ix in 0..5 {
                                let px = sx * (3.2 + ix as f32 * 1.45) + (rng.f32() * 0.30 - 0.15);
                                let suit = MaterialSpec::solid(rng.pick(&suits), 0.01, 0.68);
                                let hair_c = MaterialSpec::solid(rng.pick(&hairs), 0.01, 0.56);
                                let skin = MaterialSpec::solid(rng.pick(&skins), 0.01, 0.55);
                                let tie_c = MaterialSpec::solid(rng.pick(&ties), 0.01, 0.55);
                                let is_girl = (row_i + ix + if sx > 0.0 { 1 } else { 0 }) % 2 == 0;

                                wb.block(Mat4::IDENTITY, [px, gy, gz + 0.38], [0.74, 0.36, 0.74], suit.clone(), 0.012, [0.0; 3], 1.0);
                                wb.block(Mat4::IDENTITY, [px, gy - 0.184, gz + 0.59], [0.24, 0.012, 0.26], shirt_w.clone(), 0.004, [0.0; 3], 1.0);
                                wb.block(Mat4::IDENTITY, [px, gy - 0.192, gz + 0.54], [0.06, 0.012, 0.18], tie_c, 0.003, [0.0; 3], 1.0);
                                for ax in [-0.49_f32, 0.49] {
                                    wb.block(Mat4::IDENTITY, [px + ax, gy, gz + 0.38], [0.24, 0.33, 0.70], suit.clone(), 0.012, [0.0; 3], 1.0);
                                }
                                wb.col(Mat4::IDENTITY, [px, gy, gz + 0.96], 0.245, 0.44, skin, [0.0; 3], 14);
                                for ex in [-0.092_f32, 0.092] {
                                    wb.block(Mat4::IDENTITY, [px + ex, gy - 0.242, gz + 0.97], [0.064, 0.010, 0.062], eye_dk.clone(), 0.004, [0.0; 3], 1.0);
                                    wb.block(Mat4::IDENTITY, [px + ex - 0.014, gy - 0.248, gz + 0.986], [0.020, 0.008, 0.020], eye_hi.clone(), 0.002, [0.0; 3], 1.0);
                                }
                                wb.ball(Mat4::IDENTITY, [px, gy + 0.035, gz + 1.14], 0.275, hair_c.clone(), [1.06, 1.02, 0.76]);
                                wb.ball(Mat4::IDENTITY, [px, gy + 0.13, gz + 0.96], 0.265, hair_c.clone(), [1.06, 0.85, 1.02]);
                                for (bx, bz, bw) in [(-0.13_f32, 1.10_f32, 0.13_f32), (0.0, 1.13, 0.14), (0.13, 1.10, 0.13)] {
                                    wb.ball(Mat4::IDENTITY, [px + bx, gy - 0.17, gz + bz], bw, hair_c.clone(), [0.92, 0.62, 0.78]);
                                }
                                if is_girl {
                                    for lsx in [-0.245_f32, 0.245] {
                                        wb.ball(Mat4::IDENTITY, [px + lsx, gy - 0.01, gz + 0.78], 0.105, hair_c.clone(), [0.75, 1.05, 2.35]);
                                    }
                                }
                            }
                        }
                    }
                }

                if statue_kneeling {
                    let eks = parse_eye_keys(params.get("eyes"));
                    statue = Some(build_statue(&mut wb, [statue_x, statue_y, 0.0], 0.0, true, cracked, arm_broken, eks));
                }

                if !night {
                    let sc = hex_linear("fff3d6");
                    lighting.sun_dir = Vec3::new(-0.46, -0.52, 0.72).normalize();
                    lighting.sun_color = [sc[0], sc[1], sc[2]];
                    lighting.sun_energy = 2.45;
                    lighting.sky_color = [0.62, 0.78, 0.99];
                    lighting.sky_strength = 0.85;
                    lighting.ground_color = [0.56, 0.48, 0.38];
                    lighting.shadow_strength = 0.72;
                    lighting.lights.push(make_light(origin, [0.0, -6.5, 7.2], "fff4df", 2.15, 18.0));
                    lighting.lights.push(make_light(origin, [6.0, -3.5, 5.0], "d8eaff", 0.90, 16.0));
                } else {
                    let mc = hex_linear("729ef0");
                    lighting.sun_dir = Vec3::new(-0.35, -0.55, 0.76).normalize();
                    lighting.sun_color = [mc[0], mc[1], mc[2]];
                    lighting.sun_energy = 1.05;
                    lighting.sky_color = [0.16, 0.26, 0.52];
                    lighting.sky_strength = 0.65;
                    lighting.ground_color = [0.12, 0.14, 0.22];
                    lighting.shadow_strength = 0.65;
                    lighting.lights.push(make_light(origin, [0.0, -4.5, 7.5], "5c86d9", 1.6, 18.0));
                    lighting.lights.push(make_light(origin, [2.5, -1.5, 4.5], "ffcf75", 1.35, 12.0));
                }
            }

            "ocho_salon" => {
                let night = p_bool("night", false);
                let statue_present = p_bool("statue", true);
                let cream = wb.tex_mat("efe6d4", "v32_cellar_stone_plaster", 0.02, 0.68);
                let marble_w = MaterialSpec::solid("f2eee6", 0.04, 0.42);
                let marble_b = MaterialSpec::solid("253d70", 0.04, 0.46);
                let gold = MaterialSpec::solid("e0aa3e", 0.55, 0.28);
                let carpet = MaterialSpec::solid("1e3f8f", 0.02, 0.76);
                let wood = MaterialSpec::solid("754624", 0.04, 0.56);

                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [22.0, 28.0, 0.3], marble_w.clone(), 0.0, [0.0; 3], 1.0);
                for ix in -5..=5 {
                    for iy in -6..=6 {
                        if (ix + iy) % 2 == 0 {
                            wb.block(Mat4::IDENTITY, [ix as f32 * 1.8, iy as f32 * 1.8, 0.003], [1.78, 1.78, 0.008], marble_b.clone(), 0.0, [0.0; 3], 1.0);
                        }
                    }
                }
                wb.block(Mat4::IDENTITY, [0.0, -0.5, 0.012], [2.7, 22.0, 0.02], carpet, 0.0, [0.0; 3], 1.0);
                for sx in [-1.0_f32, 1.0] {
                    wb.block(Mat4::IDENTITY, [sx * 1.32, -0.5, 0.016], [0.12, 22.0, 0.02], gold.clone(), 0.0, [0.0; 3], 1.0);
                }

                // Walls & vaulted ceiling & back doors
                wb.block(Mat4::IDENTITY, [0.0, 10.2, 5.2], [22.0, 0.4, 11.0], cream.clone(), 0.0, [0.0; 3], 0.18);
                wb.block(Mat4::IDENTITY, [-9.8, 0.0, 5.2], [0.4, 26.0, 11.0], cream.clone(), 0.0, [0.0; 3], 0.18);
                wb.block(Mat4::IDENTITY, [9.8, 0.0, 5.2], [0.4, 26.0, 11.0], cream.clone(), 0.0, [0.0; 3], 0.18);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, 10.4], [22.0, 26.0, 0.4], MaterialSpec::solid("d9cebc", 0.02, 0.72), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, -11.5, 4.5], [22.0, 0.4, 10.0], cream.clone(), 0.0, [0.0; 3], 0.18);
                wb.block(Mat4::IDENTITY, [0.0, -11.2, 2.8], [4.2, 0.25, 5.6], MaterialSpec::solid("5c3418", 0.04, 0.55), 0.04, [0.0; 3], 1.0);
                for sx in [-1.0_f32, 1.0] {
                    wb.ring(Mat4::IDENTITY, [sx * 0.65, -11.02, 2.6], 0.28, 0.04, gold.clone(), [90.0, 0.0, 0.0], 18);
                }

                // Columns & Banners
                for iy in [-7.0_f32, -3.0, 1.0, 5.0, 9.0] {
                    for sx in [-1.0_f32, 1.0] {
                        wb.col(Mat4::IDENTITY, [sx * 8.6, iy, 5.0], 0.48, 10.0, cream.clone(), [0.0; 3], 16);
                        wb.col(Mat4::IDENTITY, [sx * 8.6, iy, 0.35], 0.62, 0.70, gold.clone(), [0.0; 3], 12);
                    }
                }
                for sx in [-1.0_f32, 1.0] {
                    banner_6eyes(&mut wb, Mat4::IDENTITY, [sx * 3.8, 9.85, 5.4], [0.0; 3], 1.15, "26438f");
                    banner_6eyes(&mut wb, Mat4::IDENTITY, [sx * 9.45, 2.0, 5.6], [0.0, 0.0, sx * 90.0], 1.05, "26438f");
                }

                // Stained-glass rose window behind statue
                wb.ring(Mat4::IDENTITY, [0.0, 9.92, 5.4], 2.55, 0.18, gold.clone(), [90.0, 0.0, 0.0], 32);
                wb.col(
                    Mat4::IDENTITY,
                    [0.0, 9.96, 5.4],
                    2.45,
                    0.06,
                    MaterialSpec::emissive(if night { "142c66" } else { "2e62c7" }, 0.0, 0.4, if night { 0.9 } else { 1.6 }),
                    [90.0, 0.0, 0.0],
                    28,
                );
                wb.ring(
                    Mat4::IDENTITY,
                    [0.0, 9.90, 5.4],
                    1.45,
                    0.10,
                    MaterialSpec::emissive("ffd966", 0.2, 0.3, if night { 0.5 } else { 1.2 }),
                    [90.0, 0.0, 0.0],
                    24,
                );
                for spk in 0..8 {
                    wb.block(Mat4::IDENTITY, [0.0, 9.90, 5.4], [4.8, 0.06, 0.08], MaterialSpec::solid("212838", 0.2, 0.5), 0.0, [0.0, spk as f32 * 22.5, 0.0], 1.0);
                }

                // Altar, Judge Podium, Candelabras, Wooden Benches
                wb.block(Mat4::IDENTITY, [0.0, 7.2, 0.35], [8.2, 4.4, 0.70], marble_w.clone(), 0.05, [0.0; 3], 1.0);
                let pod = trs_deg([3.2, 4.8, 0.0], [0.0, 0.0, 22.0], [1.0; 3]);
                wb.block(pod, [0.0, 0.0, 0.65], [1.35, 0.82, 1.30], wood.clone(), 0.03, [0.0; 3], 1.0);
                wb.block(pod, [0.0, -0.05, 1.36], [0.72, 0.48, 0.08], MaterialSpec::emissive("fff4c4", 0.0, 0.5, 1.0), 0.01, [14.0, 0.0, 0.0], 1.0);
                wb.col(pod, [0.48, -0.05, 1.44], 0.10, 0.24, gold.clone(), [0.0; 3], 12);

                let flame = MaterialSpec::emissive("ffcf52", 0.0, 0.2, 2.8);
                let wax = MaterialSpec::solid("fffaf0", 0.0, 0.6);
                for cx in [-4.8_f32, 4.8] {
                    wb.col(Mat4::IDENTITY, [cx, 6.4, 1.35], 0.07, 2.7, gold.clone(), [0.0; 3], 10);
                    for dx in [-0.28_f32, 0.0, 0.28] {
                        wb.col(Mat4::IDENTITY, [cx + dx, 6.4, 2.82], 0.045, 0.36, wax.clone(), [0.0; 3], 8);
                        wb.ball(Mat4::IDENTITY, [cx + dx, 6.4, 3.06], 0.07, flame.clone(), [1.0; 3]);
                    }
                }
                for row_y in [-5.0_f32, -2.5, 0.0, 2.5] {
                    for sx in [-1.0_f32, 1.0] {
                        wb.block(Mat4::IDENTITY, [sx * 4.5, row_y, 0.45], [5.0, 0.62, 0.12], wood.clone(), 0.02, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [sx * 4.5, row_y + 0.28, 0.88], [5.0, 0.12, 0.76], wood.clone(), 0.02, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [sx * 2.2, row_y, 0.25], [0.16, 0.58, 0.50], wood.clone(), 0.01, [0.0; 3], 1.0);
                        wb.block(Mat4::IDENTITY, [sx * 6.8, row_y, 0.25], [0.16, 0.58, 0.50], wood.clone(), 0.01, [0.0; 3], 1.0);
                    }
                }

                if statue_present {
                    let eks = parse_eye_keys(params.get("eyes"));
                    statue = Some(build_statue(&mut wb, [0.0, 7.2, 0.70], 0.0, false, false, false, eks));
                }

                if !night {
                    lighting.sun_dir = Vec3::new(-0.25, -0.45, 0.85).normalize();
                    lighting.sun_color = [1.0, 0.96, 0.88];
                    lighting.sun_energy = 1.65;
                    lighting.sky_color = [0.68, 0.78, 0.94];
                    lighting.sky_strength = 0.68;
                    lighting.ground_color = [0.42, 0.38, 0.34];
                    lighting.shadow_strength = 0.55;
                    lighting.lights.push(make_light(origin, [0.0, -2.5, 8.2], "fff4dc", 2.4, 22.0));
                    lighting.lights.push(make_light(origin, [-4.5, 3.0, 6.5], "cce2ff", 1.3, 18.0));
                    lighting.lights.push(make_light(origin, [4.5, 3.0, 6.5], "ffe4b5", 1.3, 18.0));
                } else {
                    lighting.sun_dir = Vec3::new(0.0, -0.5, 0.86).normalize();
                    lighting.sun_color = [0.48, 0.65, 0.98];
                    lighting.sun_energy = 0.85;
                    lighting.sky_color = [0.18, 0.28, 0.56];
                    lighting.sky_strength = 0.62;
                    lighting.ground_color = [0.10, 0.14, 0.24];
                    lighting.shadow_strength = 0.45;
                    lighting.lights.push(make_light(origin, [0.0, -4.5, 7.8], "7aa4f5", 1.8, 20.0));
                    lighting.lights.push(make_light(origin, [-3.2, -5.2, 4.5], "8cb4ff", 1.4, 14.0));
                    lighting.lights.push(make_light(origin, [0.0, 4.5, 5.4], "ffd966", 1.5, 14.0));
                }
            }

            "ocho_enfermeria" => {
                let night = p_bool("night", false);
                let max_lines = p_u32("lines", 8).min(12);
                let cream = MaterialSpec::solid("efe8d5", 0.02, 0.68);
                let sage = MaterialSpec::solid("587a5f", 0.02, 0.68);
                let wood = wb.tex_mat("b88450", "v32_wood_planks_warm", 0.04, 0.56);
                let bed_w = MaterialSpec::solid("f5f7fa", 0.02, 0.72);
                let bed_b = MaterialSpec::solid("3e78c4", 0.02, 0.70);

                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [14.0, 12.0, 0.3], wood, 0.0, [0.0; 3], 0.35);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, 4.95], [14.0, 12.0, 0.25], MaterialSpec::solid("f2ecde", 0.0, 0.75), 0.0, [0.0; 3], 1.0);
                // Back wall with window cutout
                wb.block(Mat4::IDENTITY, [-4.2, 3.6, 2.5], [4.8, 0.3, 5.2], cream.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [4.2, 3.6, 2.5], [4.8, 0.3, 5.2], cream.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 3.6, 0.85], [3.8, 0.3, 1.7], cream.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 3.6, 4.35], [3.8, 0.3, 1.7], cream.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 3.44, 0.65], [13.4, 0.06, 1.30], sage.clone(), 0.0, [0.0; 3], 1.0);
                // Side walls
                wb.block(Mat4::IDENTITY, [-5.8, 0.0, 2.5], [0.3, 12.0, 5.2], cream.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [-5.62, 0.0, 0.65], [0.06, 11.6, 1.30], sage.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [5.8, 0.0, 2.5], [0.3, 12.0, 5.2], cream, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [5.62, 0.0, 0.65], [0.06, 11.6, 1.30], sage, 0.0, [0.0; 3], 1.0);

                // Exterior window sky + white frame
                let sky_m = MaterialSpec::emissive(if night { "12204a" } else { "7cc2f7" }, 0.0, 0.9, if night { 0.7 } else { 0.95 });
                wb.block(Mat4::IDENTITY, [0.0, 5.4, 2.6], [8.0, 0.15, 5.0], sky_m, 0.0, [0.0; 3], 1.0);
                let white = MaterialSpec::solid("ffffff", 0.0, 0.55);
                for (fx, fz, fw, fh) in [(-1.85_f32, 2.6_f32, 0.12_f32, 1.9_f32), (1.85, 2.6, 0.12, 1.9), (0.0, 3.55, 3.8, 0.12), (0.0, 1.70, 3.8, 0.12), (0.0, 2.6, 0.08, 1.85)] {
                    wb.block(Mat4::IDENTITY, [fx, 3.50, fz], [fw, 0.12, fh], white.clone(), 0.0, [0.0; 3], 1.0);
                }

                // Wooden door on left wall
                let door = trs_deg([-5.58, 0.2, 1.45], [0.0, 0.0, 90.0], [1.0; 3]);
                wb.block(door, [0.0; 3], [1.65, 0.14, 2.85], MaterialSpec::solid("7a4a24", 0.04, 0.55), 0.025, [0.0; 3], 1.0);
                wb.ball(door, [0.58, -0.12, -0.08], 0.085, MaterialSpec::solid("f2c249", 0.7, 0.22), [1.0; 3]);

                // 4 infirmary beds
                let headboard = MaterialSpec::solid("8a5c34", 0.04, 0.55);
                for (bx, by) in [(-3.6_f32, 2.2_f32), (3.6, 2.2), (-3.6, -1.2), (3.6, -1.2)] {
                    let s = if bx < 0.0 { 1.0_f32 } else { -1.0 };
                    wb.block(Mat4::IDENTITY, [bx, by, 0.42], [2.2, 1.15, 0.42], bed_w.clone(), 0.05, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [bx + s * 0.25, by, 0.46], [1.55, 1.17, 0.38], bed_b.clone(), 0.04, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [bx - s * 0.78, by, 0.70], [0.45, 0.86, 0.18], white.clone(), 0.04, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [bx - s * 1.08, by, 0.55], [0.12, 1.18, 1.10], headboard.clone(), 0.02, [0.0; 3], 1.0);
                }

                // Nightstand + flower vase
                wb.block(Mat4::IDENTITY, [-1.4, 2.65, 0.45], [0.78, 0.65, 0.90], MaterialSpec::solid("9c6838", 0.04, 0.55), 0.02, [0.0; 3], 1.0);
                wb.col(Mat4::IDENTITY, [-1.4, 2.65, 1.08], 0.13, 0.34, MaterialSpec::solid("8fd8ff", 0.05, 0.18), [0.0; 3], 16);
                for (fx, fz, fc) in [(-0.08_f32, 1.36_f32, "ff5978"), (0.08, 1.38, "ffd452"), (0.0, 1.44, "ffffff")] {
                    wb.ball(Mat4::IDENTITY, [-1.4 + fx, 2.65, fz], 0.09, MaterialSpec::solid(fc, 0.0, 0.65), [1.0; 3]);
                }

                // Chalk tally board on right wall (5.58, 0.5, 2.15)
                wb.block(Mat4::IDENTITY, [5.58, 0.5, 2.15], [0.06, 2.4, 1.25], MaterialSpec::solid("dfd6c3", 0.02, 0.72), 0.02, [0.0; 3], 1.0);
                let mut tlines = Vec::new();
                for k in 0..max_lines {
                    let ty = -0.30 + k as f32 * 0.18 + if k >= 5 { 0.16 } else { 0.0 };
                    let m = beveled_box([0.03, 0.055, 0.62], 0.005, 1.0);
                    tlines.push(MeshPiece {
                        mesh: m,
                        mat: MaterialSpec::solid("2e2d2b", 0.0, 0.8),
                        local_mat: Mat4::from_translation(origin + Vec3::new(5.52, ty, 2.15)),
                    });
                }
                let reveal_start = params.get("tally_start").and_then(|v| v.parse::<u32>().ok());
                let reveal_step = p_u32("tally_step", 6);
                tallies = Some(AnimatedTallies { lines: tlines, reveal_start, reveal_step });

                if !night {
                    lighting.sun_dir = Vec3::new(-0.2, 0.4, 0.88).normalize();
                    lighting.sun_color = [1.0, 0.96, 0.90];
                    lighting.sun_energy = 1.4;
                    lighting.sky_color = [0.76, 0.84, 0.95];
                    lighting.sky_strength = 0.78;
                    lighting.ground_color = [0.46, 0.36, 0.25];
                    lighting.shadow_strength = 0.40;
                    lighting.lights.push(make_light(origin, [0.0, -1.5, 4.2], "fff4e0", 1.9, 14.0));
                    lighting.lights.push(make_light(origin, [0.0, 3.0, 3.2], "cbe6ff", 1.2, 12.0));
                } else {
                    lighting.sun_dir = Vec3::new(-0.15, 0.45, 0.88).normalize();
                    lighting.sun_color = [0.95, 0.78, 0.55];
                    lighting.sun_energy = 0.85;
                    lighting.sky_color = [0.24, 0.34, 0.58];
                    lighting.sky_strength = 0.68;
                    lighting.ground_color = [0.22, 0.17, 0.12];
                    lighting.shadow_strength = 0.38;
                    lighting.lights.push(make_light(origin, [0.0, -1.0, 4.2], "ffd294", 1.75, 13.0));
                    lighting.lights.push(make_light(origin, [-2.8, -2.0, 3.6], "ffe2b5", 1.20, 11.0));
                    lighting.lights.push(make_light(origin, [0.0, 3.0, 3.0], "4f79cc", 1.10, 11.0));
                }
            }

            "ocho_cafeteria" => {
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [12.0, 10.0, 0.3], MaterialSpec::solid("e8dac2", 0.02, 0.68), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 3.5, 2.5], [12.0, 0.3, 5.2], MaterialSpec::solid("f5ebd8", 0.02, 0.70), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 0.8, 0.55], [6.5, 1.1, 1.1], MaterialSpec::solid("b87d4b", 0.04, 0.56), 0.03, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 0.8, 1.14], [6.7, 1.2, 0.10], MaterialSpec::solid("f5f2eb", 0.02, 0.45), 0.02, [0.0; 3], 1.0);
                for (cx, c1, c2) in [(-1.35_f32, "ff7aa8", "fff0f5"), (-0.45, "72e0a8", "e6fff2"), (0.45, "ffd452", "fff9db"), (1.35, "8f5634", "f5d8b8")] {
                    wb.col(Mat4::IDENTITY, [cx, 0.72, 1.36], 0.24, 0.32, MaterialSpec::solid(c1, 0.02, 0.55), [0.0; 3], 18);
                    wb.col(Mat4::IDENTITY, [cx, 0.72, 1.54], 0.25, 0.07, MaterialSpec::solid(c2, 0.02, 0.48), [0.0; 3], 18);
                    wb.ball(Mat4::IDENTITY, [cx, 0.72, 1.62], 0.05, MaterialSpec::solid("e83848", 0.05, 0.35), [1.0; 3]);
                }
                lighting.sun_energy = 1.6;
                lighting.lights.push(make_light(origin, [0.0, -2.5, 4.2], "fff4e0", 1.9, 14.0));
            }

            "ocho_azotea" => {
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.25], [14.0, 12.0, 0.5], MaterialSpec::solid("3f65b5", 0.05, 0.58), 0.02, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 18.0, 9.0], [48.0, 0.2, 24.0], MaterialSpec::emissive("f7b277", 0.0, 0.9, 0.82), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [2.2, 1.6, 1.25], [1.35, 1.35, 2.5], MaterialSpec::solid("b54838", 0.02, 0.72), 0.04, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [2.2, 1.6, 2.58], [1.55, 1.55, 0.24], MaterialSpec::solid("8f3528", 0.02, 0.72), 0.03, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 4.8, 0.55], [14.0, 0.42, 1.1], MaterialSpec::solid("d9ccb6", 0.02, 0.68), 0.03, [0.0; 3], 1.0);
                let sunset = hex_linear("ffd699");
                lighting.sun_dir = Vec3::new(-0.55, -0.45, 0.62).normalize();
                lighting.sun_color = [sunset[0], sunset[1], sunset[2]];
                lighting.sun_energy = 2.0;
                lighting.sky_color = [0.95, 0.66, 0.48];
                lighting.sky_strength = 0.72;
                lighting.lights.push(make_light(origin, [-3.0, -4.5, 5.2], "ffd699", 1.8, 16.0));
                lighting.lights.push(make_light(origin, [4.0, 2.0, 4.5], "a8d2ff", 1.1, 14.0));
            }

            "ocho_batalla" => {
                let sand = MaterialSpec::solid("cfb482", 0.02, 0.78);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.2], [54.0, 48.0, 0.4], sand, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 26.0, 11.0], [80.0, 0.3, 28.0], MaterialSpec::emissive("9ec0e0", 0.0, 0.9, 0.75), 0.0, [0.0; 3], 1.0);
                let hill = MaterialSpec::solid("b59968", 0.02, 0.80);
                for (hx, hy, hr) in [(-14.0_f32, 16.0_f32, 8.0_f32), (0.0, 19.0, 10.0), (15.0, 16.0, 9.0)] {
                    wb.ball(Mat4::IDENTITY, [hx, hy, 0.2], hr, hill.clone(), [1.4, 0.9, 0.45]);
                }
                let pole = MaterialSpec::solid("4d321c", 0.04, 0.68);
                for (bx, by, bc) in [(-6.0_f32, 5.0_f32, "b51e28"), (-2.0, 8.0, "b51e28"), (6.0, 5.0, "1f4e9e"), (10.0, 8.0, "1f4e9e")] {
                    wb.col(Mat4::IDENTITY, [bx, by, 2.2], 0.07, 4.4, pole.clone(), [0.0; 3], 8);
                    wb.block(Mat4::IDENTITY, [bx + 0.7, by, 3.6], [1.4, 0.06, 0.95], MaterialSpec::solid(bc, 0.02, 0.70), 0.01, [0.0; 3], 1.0);
                }
                let smoke_m = MaterialSpec::solid("a8a49c", 0.02, 0.85);
                for (sx, sy, sz, sr) in [(-5.0_f32, 7.0_f32, 2.4_f32, 1.3_f32), (-4.2, 7.2, 3.8, 1.6), (5.5, 8.0, 2.6, 1.4), (6.4, 8.2, 4.1, 1.8)] {
                    wb.ball(Mat4::IDENTITY, [sx, sy, sz], sr, smoke_m.clone(), [1.0; 3]);
                }
                let cart = trs_deg([1.2, 1.4, 0.65], [18.0, -28.0, 14.0], [1.0; 3]);
                wb.block(cart, [0.0; 3], [2.2, 1.45, 0.20], MaterialSpec::solid("6e4424", 0.04, 0.65), 0.02, [0.0; 3], 1.0);
                wb.block(cart, [0.0, 0.68, 0.35], [2.2, 0.12, 0.62], MaterialSpec::solid("5c381d", 0.04, 0.65), 0.02, [0.0; 3], 1.0);
                wb.ring(cart, [-1.15, 0.0, -0.12], 0.55, 0.07, MaterialSpec::solid("3a2414", 0.04, 0.68), [0.0, 90.0, 0.0], 18);

                let sc = hex_linear("ffe8c2");
                lighting.sun_dir = Vec3::new(-0.42, -0.52, 0.74).normalize();
                lighting.sun_color = [sc[0], sc[1], sc[2]];
                lighting.sun_energy = 2.15;
                lighting.lights.push(make_light(origin, [0.0, -7.0, 7.5], "fff0d6", 1.7, 20.0));
            }

            "ocho_carpa" => {
                let night = p_bool("night", false);
                let red_t = MaterialSpec::solid("a82028", 0.02, 0.72);
                let wht_t = MaterialSpec::solid("f2eadc", 0.02, 0.72);
                let floor = wb.tex_mat("8f6842", "v32_wood_planks_warm", 0.03, 0.72);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [22.0, 26.0, 0.3], floor, 0.0, [0.0; 3], 0.30);
                for k in -9..=9 {
                    let c = if k % 2 == 0 { red_t.clone() } else { wht_t.clone() };
                    wb.block(Mat4::IDENTITY, [k as f32 * 1.1, 10.5, 3.0], [1.08, 0.18, 6.0], c.clone(), 0.0, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [-9.8, k as f32 * 1.2, 3.0], [0.18, 1.18, 6.0], c.clone(), 0.0, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [9.8, k as f32 * 1.2, 3.0], [0.18, 1.18, 6.0], c.clone(), 0.0, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [-4.9, k as f32 * 1.2, 6.8], [11.0, 1.18, 0.16], c.clone(), 0.0, [0.0, -24.0, 0.0], 1.0);
                    wb.block(Mat4::IDENTITY, [4.9, k as f32 * 1.2, 6.8], [11.0, 1.18, 0.16], c, 0.0, [0.0, 24.0, 0.0], 1.0);
                }
                let cot = MaterialSpec::solid("e8e4da", 0.02, 0.74);
                let blanket = MaterialSpec::solid("6b2226", 0.02, 0.74);
                for row_y in [-4.5_f32, -1.8, 0.9, 3.6, 6.3, 8.6] {
                    for sx in [-1.0_f32, 1.0] {
                        for col_x in [3.0_f32, 6.4] {
                            let bx = sx * col_x;
                            wb.block(Mat4::IDENTITY, [bx, row_y, 0.38], [2.1, 1.05, 0.36], cot.clone(), 0.04, [0.0; 3], 1.0);
                            wb.block(Mat4::IDENTITY, [bx, row_y, 0.42], [1.45, 1.07, 0.32], blanket.clone(), 0.03, [0.0; 3], 1.0);
                        }
                    }
                }
                let lantern = MaterialSpec::emissive("ffd466", 0.0, 0.2, 2.8);
                for ly in [-3.0_f32, 1.5, 6.0] {
                    wb.ball(Mat4::IDENTITY, [0.0, ly, 5.2], 0.22, lantern.clone(), [1.0; 3]);
                    lighting.lights.push(make_light(origin, [0.0, ly, 4.8], "ffcf7d", if night { 1.4 } else { 1.6 }, 12.0));
                }
                lighting.sun_energy = if night { 0.65 } else { 1.35 };
                lighting.sky_color = if night { [0.22, 0.26, 0.45] } else { [0.85, 0.78, 0.72] };
                lighting.sky_strength = 0.65;
                lighting.shadow_strength = 0.42;
                lighting.lights.push(make_light(origin, [0.0, -5.5, 4.5], if night { "8eb2ff" } else { "ffe2b8" }, if night { 1.3 } else { 1.6 }, 16.0));
            }

            "ocho_bosque" => {
                let night = p_bool("night", false);
                let long_bridge = p_bool("long_bridge", false);
                let grass = MaterialSpec::solid("48a842", 0.02, 0.72);
                let water = MaterialSpec::emissive(if night { "1d4680" } else { "3ca4e8" }, 0.08, 0.22, 0.18);
                let sky = MaterialSpec::emissive(if night { "0d1636" } else { "7ec4fa" }, 0.0, 0.9, if night { 0.55 } else { 0.85 });
                wb.block(Mat4::IDENTITY, [0.0, 28.0, 12.0], [80.0, 0.3, 30.0], sky, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, -6.0, -0.2], [48.0, 15.0, 0.4], grass.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 14.0, -0.2], [48.0, 16.0, 0.4], grass, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 4.0, -0.32], [48.0, 6.5, 0.2], water, 0.0, [0.0; 3], 1.0);
                let trunk = MaterialSpec::solid("6b4222", 0.02, 0.74);
                let f1 = MaterialSpec::solid("2d8236", 0.02, 0.72);
                let f2 = MaterialSpec::solid("3da344", 0.02, 0.72);
                let f3 = MaterialSpec::solid("52bd54", 0.02, 0.72);
                for (tx, ty) in [(-8.0_f32, -3.0_f32), (-5.5, 9.0), (-2.0, 10.0), (3.0, 9.5), (7.0, 8.5), (9.0, -2.5), (-9.0, 8.5)] {
                    wb.block(Mat4::IDENTITY, [tx, ty, 1.1], [0.55, 0.55, 2.2], trunk.clone(), 0.03, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [tx, ty, 2.6], [2.2, 2.2, 1.3], f1.clone(), 0.08, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [tx, ty, 3.7], [1.5, 1.5, 1.1], f2.clone(), 0.08, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [tx, ty, 4.6], [0.85, 0.85, 0.85], f3.clone(), 0.08, [0.0; 3], 1.0);
                }
                let bridge_w = MaterialSpec::solid("7a4c28", 0.04, 0.65);
                if long_bridge {
                    wb.block(Mat4::IDENTITY, [0.0, 4.0, 0.18], [3.8, 9.5, 0.28], bridge_w, 0.02, [0.0; 3], 1.0);
                    let post = MaterialSpec::solid("5c381d", 0.04, 0.68);
                    let glow = MaterialSpec::emissive("ffcf52", 0.0, 0.2, 2.8);
                    for sx in [-1.0_f32, 1.0] {
                        for py in [0.0_f32, 2.6, 5.2, 7.8] {
                            wb.block(Mat4::IDENTITY, [sx * 1.8, py, 0.78], [0.18, 0.18, 1.1], post.clone(), 0.0, [0.0; 3], 1.0);
                            wb.ball(Mat4::IDENTITY, [sx * 1.8, py, 1.42], 0.14, glow.clone(), [1.0; 3]);
                        }
                    }
                } else {
                    for (rx, ry, rz) in [(-1.8_f32, 3.2_f32, 0.0_f32), (0.4, 4.4, 24.0), (2.1, 3.6, -18.0), (-0.6, 5.2, 12.0)] {
                        wb.block(Mat4::IDENTITY, [rx, ry, -0.18], [1.3, 0.38, 0.12], bridge_w.clone(), 0.02, [0.0, 0.0, rz], 1.0);
                    }
                }
                if !night {
                    lighting.sun_energy = 2.05;
                    lighting.lights.push(make_light(origin, [0.0, -6.0, 6.5], "fff7e6", 1.7, 18.0));
                } else {
                    lighting.sun_color = [0.42, 0.60, 0.95];
                    lighting.sun_energy = 0.85;
                    lighting.sky_color = [0.14, 0.22, 0.48];
                    lighting.sky_strength = 0.60;
                    lighting.lights.push(make_light(origin, [0.0, -5.0, 6.5], "628ae0", 1.5, 18.0));
                    lighting.lights.push(make_light(origin, [0.0, 2.5, 2.2], "ff9638", 1.8, 12.0));
                }
            }

            "ocho_granja" => {
                // Warm blue-soldier farmhouse (Cap 6!)
                let wood = wb.tex_mat("b58252", "v32_wood_planks_warm", 0.04, 0.58);
                let wall = MaterialSpec::solid("f2e4cc", 0.02, 0.70);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [14.0, 12.0, 0.3], wood, 0.0, [0.0; 3], 0.35);
                wb.block(Mat4::IDENTITY, [0.0, 4.2, 2.5], [14.0, 0.3, 5.2], wall.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [-6.0, 0.0, 2.5], [0.3, 12.0, 5.2], wall.clone(), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [6.0, 0.0, 2.5], [0.3, 12.0, 5.2], wall, 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, 4.95], [14.0, 12.0, 0.25], MaterialSpec::solid("e8d2b2", 0.02, 0.72), 0.0, [0.0; 3], 1.0);
                // Wooden dining table + steaming soup pot + cozy beds
                wb.block(Mat4::IDENTITY, [0.0, 0.8, 0.82], [3.0, 1.4, 0.12], MaterialSpec::solid("7d4c24", 0.04, 0.56), 0.02, [0.0; 3], 1.0);
                for (lx, ly) in [(-1.3_f32, 0.25_f32), (1.3, 0.25), (-1.3, 1.35), (1.3, 1.35)] {
                    wb.block(Mat4::IDENTITY, [lx, ly, 0.40], [0.14, 0.14, 0.80], MaterialSpec::solid("6b3f1d", 0.04, 0.58), 0.01, [0.0; 3], 1.0);
                }
                wb.col(Mat4::IDENTITY, [0.0, 0.8, 1.08], 0.34, 0.36, MaterialSpec::solid("333842", 0.65, 0.35), [0.0; 3], 18);
                wb.col(Mat4::IDENTITY, [0.0, 0.8, 1.24], 0.30, 0.04, MaterialSpec::emissive("ffb042", 0.0, 0.3, 0.6), [0.0; 3], 18);
                for (bx, by) in [(-4.2_f32, 2.2_f32), (4.2, 2.2), (-4.2, -1.2), (4.2, -1.2)] {
                    wb.block(Mat4::IDENTITY, [bx, by, 0.40], [2.0, 1.05, 0.38], MaterialSpec::solid("f0ece1", 0.02, 0.72), 0.04, [0.0; 3], 1.0);
                    wb.block(Mat4::IDENTITY, [bx, by, 0.44], [1.4, 1.07, 0.34], MaterialSpec::solid("3566a8", 0.02, 0.72), 0.03, [0.0; 3], 1.0);
                }
                lighting.sun_energy = 1.2;
                lighting.lights.push(make_light(origin, [0.0, -1.5, 4.0], "ffe0b0", 1.9, 14.0));
                lighting.lights.push(make_light(origin, [2.5, 2.0, 3.2], "ffb866", 1.2, 10.0));
            }

            "ocho_panaderia" => {
                let floor = wb.tex_mat("d9a36a", "v32_wood_planks_warm", 0.04, 0.58);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [14.0, 12.0, 0.3], floor, 0.0, [0.0; 3], 0.35);
                wb.block(Mat4::IDENTITY, [0.0, 3.6, 2.6], [14.0, 0.3, 5.4], MaterialSpec::solid("fae6c5", 0.02, 0.70), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [-5.8, 0.0, 2.6], [0.3, 12.0, 5.4], MaterialSpec::solid("f2d9b1", 0.02, 0.70), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [5.8, 0.0, 2.6], [0.3, 12.0, 5.4], MaterialSpec::solid("f2d9b1", 0.02, 0.70), 0.0, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 0.0, 4.95], [14.0, 12.0, 0.25], MaterialSpec::solid("fff2db", 0.02, 0.72), 0.0, [0.0; 3], 1.0);
                let shelf = MaterialSpec::solid("8a5228", 0.04, 0.56);
                for sz in [1.5_f32, 2.45, 3.4] {
                    wb.block(Mat4::IDENTITY, [0.0, 3.2, sz], [10.5, 0.55, 0.10], shelf.clone(), 0.015, [0.0; 3], 1.0);
                    for bx in -4..=4 {
                        build_bread8_at(&mut wb, Mat4::IDENTITY, [bx as f32 * 1.05, 3.12, sz + 0.34], [0.0; 3], 1.05);
                    }
                }
                wb.block(Mat4::IDENTITY, [0.0, 0.4, 0.55], [7.6, 1.2, 1.1], MaterialSpec::solid("9c6032", 0.04, 0.56), 0.03, [0.0; 3], 1.0);
                for bx in [-2.4_f32, -1.2, 0.0, 1.2, 2.4] {
                    build_bread8_at(&mut wb, Mat4::IDENTITY, [bx, 0.32, 1.22], [78.0, 0.0, 0.0], 1.15);
                }
                lighting.sun_energy = 1.4;
                lighting.lights.push(make_light(origin, [0.0, -3.5, 4.2], "ffeed4", 2.0, 14.0));
                lighting.lights.push(make_light(origin, [2.5, 1.5, 3.8], "ffd58a", 1.3, 12.0));
            }

            "sky" => {} // Open air: the sky dome alone.
            "day" => {
                lighting.day = true;
                lighting.sun_energy = 2.6;
                lighting.sun_dir = Vec3::new(-0.42, -0.62, 0.66).normalize();
            }
            "studio" => {
                // Minimal neutral set
                wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.15], [18.0, 18.0, 0.3], MaterialSpec::solid("b9c2d0", 0.02, 0.62), 0.02, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [0.0, 6.0, 2.4], [18.0, 0.4, 5.0], MaterialSpec::solid("273554", 0.02, 0.72), 0.02, [0.0; 3], 1.0);
                lighting.lights.push(make_light(origin, [0.0, -5.5, 6.5], "ffe8c8", 1.8, 16.0));
            }
            _ => {
                let Some(parts) = comp.strip_prefix("model:").and_then(|m| models.get(m)) else {
                    bail!("El escenario '{name}' usa un componente desconocido: '{comp}'");
                };
                extra_star_pieces.extend(build_model(parts).into_iter().map(|mut p| {
                    p.local_mat = Mat4::from_translation(origin) * p.local_mat;
                    p
                }));
            }
        }
    }

    let mut static_pieces = wb.into_merged();
    static_pieces.extend(extra_star_pieces);
    Ok(BuiltStage {
        name: name.to_string(),
        origin,
        static_pieces,
        lighting,
        statue,
        tallies,
        weather,
    })
}

/// Build an independent stage-level animated hero prop (`cat`, `horse`, `carriage`, `sword`, `bread8`, `backpack`, `ladder`, `bucket`, `boot`).
pub fn build_stage_prop_meshes(spec: &ResolvedStageProp, models: &Models) -> Result<Vec<MeshPiece>> {
    if let Some(parts) = spec.kind.strip_prefix("model:").and_then(|m| models.get(m)) {
        let mut pieces = build_model(parts);
        for p in &mut pieces {
            anchor_surface(&mut p.mat);
        }
        return Ok(pieces);
    }
    if matches!(spec.kind.as_str(), "rain" | "label" | "critter" | "drawing" | "accent" | "puff" | "trail" | "cape" | "motes") {
        return Ok(Vec::new()); // Built with its motion or dynamic VFX pass.
    }
    if spec.kind == "bolt" {
        return Ok(crate::weather::bolt(spec));
    }
    if spec.kind == "spark" {
        return Ok(vec![MeshPiece {
            mesh: crate::mesh::uv_sphere(0.035, [1.0, 1.0, 1.7], 6, 4, true),
            mat: MaterialSpec::emissive("ffd27a", 0.0, 0.3, 2.6),
            local_mat: Mat4::IDENTITY,
        }]);
    }
    if let Some(pcs) = crate::star_village::try_build_star_stage_prop(spec) {
        return Ok(pcs);
    }
    if let Some(pcs) = crate::academy_world::try_build_academy_prop(spec) {
        return Ok(pcs);
    }
    let dummy_path = Path::new("");
    let mut dummy_tex = Vec::new();
    let mut wb = WorldBuilder {
        origin: Vec3::ZERO,
        items: Vec::new(),
        assets_dir: dummy_path,
        needed_textures: &mut dummy_tex,
    };

    match spec.kind.as_str() {
        "cat" | "gata" => {
            let fur = MaterialSpec::solid("e6d7be", 0.02, 0.62);
            let pat = MaterialSpec::solid("8f6845", 0.02, 0.62);
            let b = trs_deg([0.0, 0.0, 0.20], [0.0; 3], [1.0; 3]);
            wb.block(b, [0.0; 3], [0.24, 0.44, 0.20], fur.clone(), 0.04, [0.0; 3], 1.0);
            wb.block(b, [0.0, 0.06, 0.08], [0.245, 0.18, 0.08], pat.clone(), 0.02, [0.0; 3], 1.0);
            for (lx, ly) in [(-0.08_f32, -0.15_f32), (0.08, -0.15), (-0.08, 0.15), (0.08, 0.15)] {
                wb.block(b, [lx, ly, -0.14], [0.07, 0.07, 0.16], fur.clone(), 0.02, [0.0; 3], 1.0);
            }
            wb.block(b, [0.0, 0.30, 0.16], [0.05, 0.18, 0.05], pat.clone(), 0.02, [42.0, 0.0, 0.0], 1.0);
            wb.block(b, [0.0, -0.20, 0.05], [0.26, 0.06, 0.06], MaterialSpec::solid("d92e3a", 0.05, 0.45), 0.015, [0.0; 3], 1.0);
            let h = b * trs_deg([0.0, -0.22, 0.14], [0.0; 3], [1.0; 3]);
            wb.block(h, [0.0, 0.0, 0.06], [0.26, 0.24, 0.22], fur, 0.04, [0.0; 3], 1.0);
            for sx in [-1.0_f32, 1.0] {
                wb.block(h, [sx * 0.09, 0.0, 0.19], [0.07, 0.06, 0.09], pat.clone(), 0.015, [0.0, sx * 12.0, 0.0], 1.0);
                wb.ball(h, [sx * 0.065, -0.12, 0.08], 0.024, MaterialSpec::solid("1a1a22", 0.0, 0.35), [1.0; 3]);
            }
            wb.ball(h, [0.0, -0.128, 0.045], 0.018, MaterialSpec::solid("f58c9b", 0.0, 0.5), [1.0; 3]);
        }
        "horse" | "caballo" => {
            let coat = spec.opts.get("coat").and_then(|v| v.as_str()).unwrap_or("7a4424");
            let cm = MaterialSpec::solid(coat, 0.03, 0.58);
            let mane = MaterialSpec::solid("26170e", 0.02, 0.64);
            let sad = MaterialSpec::solid("3d2214", 0.08, 0.48);
            let b = trs_deg([0.0, 0.0, 1.15], [0.0; 3], [1.0; 3]);
            wb.block(b, [0.0; 3], [0.86, 1.85, 0.74], cm.clone(), 0.08, [0.0; 3], 1.0);
            wb.block(b, [0.0, 0.05, 0.36], [0.90, 0.82, 0.14], sad, 0.04, [0.0; 3], 1.0);
            for (lx, ly) in [(-0.28_f32, -0.68_f32), (0.28, -0.68), (-0.28, 0.68), (0.28, 0.68)] {
                wb.block(b, [lx, ly, -0.70], [0.22, 0.22, 0.84], cm.clone(), 0.03, [0.0; 3], 1.0);
                wb.block(b, [lx, ly, -1.12], [0.24, 0.24, 0.14], mane.clone(), 0.02, [0.0; 3], 1.0);
            }
            let neck = b * trs_deg([0.0, -0.82, 0.28], [-28.0, 0.0, 0.0], [1.0; 3]);
            wb.block(neck, [0.0, 0.0, 0.42], [0.42, 0.44, 0.88], cm.clone(), 0.06, [0.0; 3], 1.0);
            wb.block(neck, [0.0, 0.24, 0.42], [0.14, 0.16, 0.84], mane.clone(), 0.03, [0.0; 3], 1.0);
            wb.block(neck, [0.0, -0.26, 0.84], [0.40, 0.74, 0.38], cm.clone(), 0.05, [28.0, 0.0, 0.0], 1.0);
            for sx in [-1.0_f32, 1.0] {
                wb.block(neck, [sx * 0.14, 0.02, 1.02], [0.09, 0.09, 0.18], cm.clone(), 0.02, [0.0; 3], 1.0);
                wb.ball(neck, [sx * 0.20, -0.36, 0.88], 0.04, MaterialSpec::solid("121218", 0.0, 0.35), [1.0; 3]);
            }
            wb.block(b, [0.0, 1.02, 0.05], [0.16, 0.20, 0.72], mane, 0.04, [22.0, 0.0, 0.0], 1.0);
        }
        "carriage" | "carruaje" => {
            let wood = MaterialSpec::solid("6b2024", 0.08, 0.48);
            let gold = MaterialSpec::solid("d9a844", 0.6, 0.28);
            let dark = MaterialSpec::solid("241b16", 0.05, 0.58);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 1.05], [2.4, 3.2, 0.22], dark.clone(), 0.03, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 2.92], [2.5, 3.3, 0.22], wood.clone(), 0.04, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 1.55, 1.98], [2.4, 0.16, 1.75], wood.clone(), 0.03, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, -1.55, 1.98], [2.4, 0.16, 1.75], wood.clone(), 0.03, [0.0; 3], 1.0);
            for sx in [-1.0_f32, 1.0] {
                wb.block(Mat4::IDENTITY, [sx * 1.15, 0.0, 1.48], [0.16, 3.1, 0.82], wood.clone(), 0.03, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [sx * 1.15, -0.95, 2.35], [0.16, 1.15, 0.95], wood.clone(), 0.03, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [sx * 1.15, 0.95, 2.35], [0.16, 1.15, 0.95], wood.clone(), 0.03, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [sx * 1.18, 0.0, 1.92], [0.08, 0.92, 0.08], gold.clone(), 0.0, [0.0; 3], 1.0);
                for wy in [-1.05_f32, 1.05] {
                    wb.ring(Mat4::IDENTITY, [sx * 1.32, wy, 0.72], 0.68, 0.08, dark.clone(), [0.0, 90.0, 0.0], 20);
                    for spk in 0..4 {
                        wb.block(Mat4::IDENTITY, [sx * 1.32, wy, 0.72], [0.06, 1.28, 0.07], gold.clone(), 0.0, [spk as f32 * 45.0, 0.0, 0.0], 1.0);
                    }
                }
            }
        }
        "ladder" | "escalera" => {
            let wood = MaterialSpec::solid("8f5c30", 0.04, 0.62);
            for sx in [-0.32_f32, 0.32] {
                wb.block(Mat4::IDENTITY, [sx, 0.0, 1.6], [0.08, 0.08, 3.2], wood.clone(), 0.01, [0.0; 3], 1.0);
            }
            for rz in 0..9 {
                wb.block(Mat4::IDENTITY, [0.0, 0.0, 0.3 + rz as f32 * 0.34], [0.64, 0.06, 0.06], wood.clone(), 0.01, [0.0; 3], 1.0);
            }
        }
        "bucket" | "balde" => {
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.22], 0.22, 0.42, MaterialSpec::solid("78808c", 0.55, 0.38), [0.0; 3], 16);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.38], 0.20, 0.05, MaterialSpec::solid("c9c0ad", 0.0, 0.65), [0.0; 3], 16);
        }
        "campfire" | "fogata" => {
            let log = MaterialSpec::solid("59361c", 0.04, 0.72);
            for ang in [0.0_f32, 60.0, 120.0] {
                wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.14], 0.10, 1.1, log.clone(), [90.0, 0.0, ang], 10);
            }
            wb.ball(Mat4::IDENTITY, [0.0, 0.0, 0.35], 0.32, MaterialSpec::emissive("ff7a22", 0.0, 0.2, 3.2), [0.8, 0.8, 1.4]);
            wb.ball(Mat4::IDENTITY, [0.0, 0.0, 0.48], 0.18, MaterialSpec::emissive("ffe252", 0.0, 0.2, 3.8), [0.7, 0.7, 1.5]);
        }
        "lightning_bird" | "pajarito" => {
            let cyan = MaterialSpec::emissive("66e0ff", 0.0, 0.15, 3.8);
            wb.ball(Mat4::IDENTITY, [0.0; 3], 0.10, cyan.clone(), [0.8, 1.3, 0.9]);
            for sx in [-1.0_f32, 1.0] {
                wb.block(Mat4::IDENTITY, [sx * 0.14, 0.02, 0.04], [0.22, 0.10, 0.025], cyan.clone(), 0.005, [0.0, sx * 24.0, 0.0], 1.0);
            }
        }
        "cake15" => {
            wb.col(Mat4::IDENTITY, [0.0; 3], 0.22, 0.22, MaterialSpec::solid("ff7aa8", 0.02, 0.55), [0.0; 3], 18);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.16], 0.18, 0.10, MaterialSpec::solid("fff5f8", 0.02, 0.50), [0.0; 3], 18);
            let dm = crate::mesh::digit_mesh("15", 0.22);
            wb.push(dm, MaterialSpec::emissive("46c8ff", 0.05, 0.2, 2.6), trs_deg([0.0, -0.06, 0.34], [0.0; 3], [1.0; 3]));
        }
        "paper" => {
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.65, 0.45, 0.03], MaterialSpec::solid("fffef5", 0.0, 0.75), 0.005, [0.0; 3], 1.0);
        }
        "fence" => {
            let wood = MaterialSpec::solid("8f5c30", 0.04, 0.62);
            for sx in [-1.0_f32, 1.0] {
                wb.block(Mat4::IDENTITY, [sx * 2.2, 2.2, 0.45], [0.12, 3.8, 0.90], wood.clone(), 0.02, [0.0; 3], 1.0);
            }
            for sy in [0.3_f32, 4.1] {
                wb.block(Mat4::IDENTITY, [0.0, sy, 0.45], [4.4, 0.12, 0.90], wood.clone(), 0.02, [0.0; 3], 1.0);
            }
        }
        "statue_mobile" => {
            let kneeling = spec.opts.get("kneeling").and_then(|v| v.as_bool()).unwrap_or(true);
            let cracked = spec.opts.get("cracked").and_then(|v| v.as_bool()).unwrap_or(true);
            let arm_broken = spec.opts.get("arm_broken").and_then(|v| v.as_bool()).unwrap_or(false);
            let eyes_open = spec.opts.get("eyes_open").and_then(|v| v.as_bool()).unwrap_or(false);
            let st = build_statue(&mut wb, [0.0; 3], 0.0, kneeling, cracked, arm_broken, vec![(0, if eyes_open { 6.0 } else { 0.0 })]);
            if eyes_open {
                for ep in st.eye_pieces {
                    wb.push(ep.mesh, ep.mat, ep.local_mat);
                }
            } else {
                for (lp, _) in st.lid_pieces {
                    wb.push(lp.mesh, lp.mat, lp.local_mat);
                }
            }
        }
        "stone_arm" => {
            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.58], [0.62, 0.66, 1.35], MaterialSpec::solid("a8a397", 0.02, 0.74), 0.06, [0.0; 3], 0.35);
        }
        "arena_doors" => {
            let door_m = MaterialSpec::solid("4a5366", 0.6, 0.35);
            let gold = MaterialSpec::solid("e8a342", 0.55, 0.29);
            for sx in [-1.0_f32, 1.0] {
                wb.block(Mat4::IDENTITY, [sx * 0.95, 0.0, 0.0], [1.85, 0.24, 4.3], door_m.clone(), 0.02, [0.0; 3], 1.0);
                wb.block(Mat4::IDENTITY, [sx * 0.95, -0.14, 0.0], [1.45, 0.04, 3.7], gold.clone(), 0.01, [0.0; 3], 1.0);
            }
        }
        "cart_wounded" => {
            wb.block(Mat4::IDENTITY, [0.0, 0.0, 0.65], [3.4, 2.2, 0.18], MaterialSpec::solid("6e4424", 0.04, 0.65), 0.02, [0.0; 3], 1.0);
            wb.block(Mat4::IDENTITY, [0.0, 1.05, 1.05], [3.4, 0.12, 0.72], MaterialSpec::solid("5c381d", 0.04, 0.65), 0.02, [0.0; 3], 1.0);
        }
        "bandage_roll" => {
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.55, 0.28, 0.28], MaterialSpec::solid("fafaf5", 0.0, 0.76), 0.04, [0.0; 3], 1.0);
        }
        "padlock" => {
            wb.block(Mat4::IDENTITY, [0.0, 0.0, -0.06], [0.22, 0.10, 0.20], MaterialSpec::solid("e0aa3e", 0.65, 0.25), 0.02, [0.0; 3], 1.0);
            wb.ring(Mat4::IDENTITY, [0.0, 0.0, 0.06], 0.07, 0.022, MaterialSpec::solid("8a94a6", 0.75, 0.25), [90.0, 0.0, 0.0], 16);
        }
        "coat_kitten" => {
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.95, 0.72, 0.22], MaterialSpec::solid("7d2228", 0.02, 0.72), 0.05, [0.0; 3], 1.0);
            let fur = MaterialSpec::solid("e6d7be", 0.02, 0.62);
            let pat = MaterialSpec::solid("8f6845", 0.02, 0.62);
            let k = trs_deg([0.0, -0.08, 0.22], [0.0, 0.0, 12.0], [0.48; 3]);
            wb.block(k, [0.0; 3], [0.26, 0.44, 0.20], fur.clone(), 0.04, [0.0; 3], 1.0);
            wb.block(k, [0.0, -0.22, 0.14], [0.26, 0.24, 0.22], fur, 0.04, [0.0; 3], 1.0);
            for sx in [-1.0_f32, 1.0] {
                wb.block(k, [sx * 0.09, -0.22, 0.28], [0.07, 0.06, 0.09], pat.clone(), 0.015, [0.0; 3], 1.0);
            }
        }
        "steam_cloud" => {
            let st_m = MaterialSpec::solid("edf5ff", 0.0, 0.90);
            for (vx, vy, vz, vr) in [(-2.2_f32, 0.0_f32, 0.1_f32, 0.72_f32), (0.0, -0.3, 0.15, 0.82), (2.2, 0.1, 0.1, 0.72), (-1.1, 0.7, 0.2, 0.65), (1.2, 0.6, 0.2, 0.68)] {
                wb.ball(Mat4::IDENTITY, [vx, vy, vz], vr, st_m.clone(), [1.0; 3]);
            }
        }
        "blanket_mound" => {
            wb.block(Mat4::IDENTITY, [0.0; 3], [0.95, 0.85, 0.65], MaterialSpec::solid("e8e4da", 0.02, 0.75), 0.08, [0.0; 3], 1.0);
        }
        "swords_rain" => {
            let cnt = spec.opts.get("count").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
            let steel = MaterialSpec::solid("dce4f2", 0.78, 0.22);
            let gold = MaterialSpec::solid("d9a844", 0.65, 0.26);
            for k in 0..cnt {
                let ang = (k as f32 - (cnt as f32 * 0.5)) * 14.0;
                let sx = ((k % 5) as f32 - 2.0) * 1.15;
                let sz = (k / 5) as f32 * 0.62;
                let sm = trs_deg([sx, (k % 3) as f32 * 0.55, sz], [105.0, ang * 0.3, 0.0], [0.95; 3]);
                wb.block(sm, [0.0, 0.0, 0.72], [0.11, 0.035, 1.25], steel.clone(), 0.008, [0.0; 3], 1.0);
                wb.block(sm, [0.0, 0.0, 0.08], [0.42, 0.07, 0.07], gold.clone(), 0.012, [0.0; 3], 1.0);
            }
        }
        "soup_cart" => {
            wb.block(Mat4::IDENTITY, [0.0; 3], [2.4, 1.4, 0.18], MaterialSpec::solid("6e4424", 0.04, 0.65), 0.02, [0.0; 3], 1.0);
            wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.48], 0.52, 0.68, MaterialSpec::solid("474d59", 0.55, 0.35), [0.0; 3], 16);
            wb.ball(Mat4::IDENTITY, [0.0, -0.55, 0.42], 0.48, MaterialSpec::solid("e8b03c", 0.05, 0.35), [1.0; 3]);
        }
        "bridge_fire" => {
            let fm = MaterialSpec::emissive("ff6e1f", 0.0, 0.2, 3.6);
            let ym = MaterialSpec::emissive("ffe252", 0.0, 0.2, 3.8);
            for (fx, fy, fr) in [(-1.3_f32, 0.0_f32, 0.75_f32), (0.0, -0.2, 0.95), (1.3, 0.0, 0.78), (-0.8, 0.9, 0.85), (0.8, 0.9, 0.85), (0.0, 1.8, 0.92)] {
                wb.ball(Mat4::IDENTITY, [fx, fy, fr * 0.6], fr, fm.clone(), [0.9, 0.9, 1.35]);
                wb.ball(Mat4::IDENTITY, [fx, fy, fr * 0.85], fr * 0.55, ym.clone(), [0.7, 0.7, 1.4]);
            }
        }
        "campfire_burnt" => {
            let log = MaterialSpec::solid("59361c", 0.04, 0.72);
            for ang in [0.0_f32, 60.0, 120.0] {
                wb.col(Mat4::IDENTITY, [0.0, 0.0, 0.12], 0.08, 0.95, log.clone(), [90.0, 0.0, ang], 8);
            }
            wb.ball(Mat4::IDENTITY, [0.0, 0.0, 0.36], 0.28, MaterialSpec::emissive("ff8c2e", 0.0, 0.2, 3.2), [0.85, 0.85, 1.35]);
            let char_m = MaterialSpec::solid("1c1a18", 0.02, 0.85);
            for sx in [-0.35_f32, 0.0, 0.35] {
                wb.block(Mat4::IDENTITY, [sx, -0.55, 0.14], [0.22, 0.22, 0.10], char_m.clone(), 0.02, [0.0; 3], 1.0);
            }
        }
        "anchor" => {
            // Invisible world-space 2D anchor carrier!
            return Ok(Vec::new());
        }
        "sword" | "espada" | "firstaid" | "botiquin" | "bread8" | "pan8" | "backpack" | "mochila" | "boot" | "bota" => {
            return Ok(crate::cast::build_hand_prop_pieces(&spec.kind, [0.0; 3], [0.0; 3], 1.0));
        }
        other => bail!("El objeto '{}' es de un tipo desconocido: '{other}'. Descríbelo en `models` y usa \"model:nombre\"", spec.name),
    }
    Ok(wb.into_merged())
}
