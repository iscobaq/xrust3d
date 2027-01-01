//! Classic Roblox R6 UV clothing (585x559 shirts/pants, square T-shirts), BodyColors,
//! and rigid Attachment accessories (plan models or direct GLB files).
use crate::{
    cast::{BoneId as Bone, BuiltActor, MeshPiece},
    materials::{hex_linear, surface, MaterialSpec},
    mesh::{r6_uv_box, trs_deg},
    models, rig,
};
use anyhow::{bail, ensure, Context, Result};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use xrust3d_core::{
    motion::{ModelPart, Models, PartMaterial, PartShape},
    plan::ResolvedActor,
};

/// CPU-composited R6 classic clothing texture ready to upload to `TextureCache` (sRGB, mipmapped).
pub(crate) struct BuiltTexture {
    pub key: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

const R6_SCALE: u32 = 2;
const R6_W: u32 = 585 * R6_SCALE;
const R6_H: u32 = 559 * R6_SCALE;

/// Exact `[x0, y0, w, h]` UV islands of a classic R6 shirt/pants sheet (scaled by `R6_SCALE`).
const R6_TORSO_RECTS: [[u32; 4]; 6] = [
    [231 * R6_SCALE, 8 * R6_SCALE, 128 * R6_SCALE, 64 * R6_SCALE],   // Top
    [165 * R6_SCALE, 74 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE],  // Left
    [231 * R6_SCALE, 74 * R6_SCALE, 128 * R6_SCALE, 128 * R6_SCALE], // Front
    [361 * R6_SCALE, 74 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE],  // Right
    [427 * R6_SCALE, 74 * R6_SCALE, 128 * R6_SCALE, 128 * R6_SCALE], // Back
    [231 * R6_SCALE, 204 * R6_SCALE, 128 * R6_SCALE, 64 * R6_SCALE], // Bottom
];
const R6_RIGHT_LIMB_RECTS: [[u32; 4]; 6] = [
    [217 * R6_SCALE, 289 * R6_SCALE, 64 * R6_SCALE, 64 * R6_SCALE],  // Top
    [19 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE],  // Right
    [85 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE],  // Back
    [151 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Left
    [217 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Front
    [217 * R6_SCALE, 485 * R6_SCALE, 64 * R6_SCALE, 64 * R6_SCALE],  // Bottom
];
const R6_LEFT_LIMB_RECTS: [[u32; 4]; 6] = [
    [308 * R6_SCALE, 289 * R6_SCALE, 64 * R6_SCALE, 64 * R6_SCALE],  // Top
    [308 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Front
    [374 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Right
    [440 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Back
    [506 * R6_SCALE, 355 * R6_SCALE, 64 * R6_SCALE, 128 * R6_SCALE], // Left
    [308 * R6_SCALE, 485 * R6_SCALE, 64 * R6_SCALE, 64 * R6_SCALE],  // Bottom
];

fn hex_srgb_u8(hex: &str) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    let v = u32::from_str_radix(s, 16).unwrap_or(0xffffff);
    [((v >> 16) & 0xff) as u8, ((v >> 8) & 0xff) as u8, (v & 0xff) as u8]
}

fn srgb_to_lin(u: u8) -> f32 {
    let c = u as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn lin_to_srgb(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn blend_over_opaque(dst: &mut [u8], src: &[u8], y_start: u32, y_end: u32) {
    let w = R6_W as usize;
    for y in (y_start as usize)..(y_end.min(R6_H) as usize) {
        let row = y * w * 4;
        for x in 0..w {
            let i = row + x * 4;
            let a = src[i + 3];
            if a == 0 {
                continue;
            }
            if a == 255 {
                dst[i..i + 3].copy_from_slice(&src[i..i + 3]);
                dst[i + 3] = 255;
            } else {
                let af = a as f32 / 255.0;
                for c in 0..3 {
                    let dl = srgb_to_lin(dst[i + c]);
                    let sl = srgb_to_lin(src[i + c]);
                    dst[i + c] = lin_to_srgb(sl * af + dl * (1.0 - af));
                }
                dst[i + 3] = 255;
            }
        }
    }
}

fn blend_tshirt_onto_torso_front(dst: &mut [u8], ts_w: u32, ts_h: u32, ts: &[u8], preserve_alpha: bool) {
    let (fx0, fy0, fw, fh) = (
        (231 * R6_SCALE) as usize,
        (74 * R6_SCALE) as usize,
        (128 * R6_SCALE) as usize,
        (128 * R6_SCALE) as usize,
    );
    for dy in 0..fh {
        let sy = ((dy as f32 + 0.5) * ts_h as f32 / fh as f32).floor().clamp(0.0, (ts_h - 1) as f32) as usize;
        for dx in 0..fw {
            let sx = ((dx as f32 + 0.5) * ts_w as f32 / fw as f32).floor().clamp(0.0, (ts_w - 1) as f32) as usize;
            let si = (sy * ts_w as usize + sx) * 4;
            let sa = ts[si + 3];
            if sa == 0 {
                continue;
            }
            let di = ((fy0 + dy) * R6_W as usize + (fx0 + dx)) * 4;
            let saf = sa as f32 / 255.0;
            if preserve_alpha {
                let daf = dst[di + 3] as f32 / 255.0;
                let out_a = saf + daf * (1.0 - saf);
                if out_a > 1e-4 {
                    for c in 0..3 {
                        let sl = srgb_to_lin(ts[si + c]);
                        let dl = srgb_to_lin(dst[di + c]);
                        dst[di + c] = lin_to_srgb((sl * saf + dl * daf * (1.0 - saf)) / out_a);
                    }
                }
                dst[di + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                for c in 0..3 {
                    let dl = srgb_to_lin(dst[di + c]);
                    let sl = srgb_to_lin(ts[si + c]);
                    dst[di + c] = lin_to_srgb(sl * saf + dl * (1.0 - saf));
                }
                dst[di + 3] = 255;
            }
        }
    }
}

/// Dilates pixels on the outer perimeter of active R6 UV islands outward into unused template gutters.
/// Prevents mipmap levels 1..5 at far camera distances from bleeding background/skin or `alpha=0`
/// into clothing edges, while leaving every pixel *inside* the UV islands untouched!
fn pad_r6_uv_gutters(rgba: &mut [u8], rects: &[[u32; 4]], passes: usize) {
    let w = R6_W as usize;
    let h = R6_H as usize;
    let mut filled = vec![false; w * h];
    for &[rx, ry, rw, rh] in rects {
        for y in (ry as usize)..((ry + rh).min(R6_H) as usize) {
            for x in (rx as usize)..((rx + rw).min(R6_W) as usize) {
                filled[y * w + x] = true;
            }
        }
    }
    let mut next_filled = filled.clone();
    let mut next_rgba = rgba.to_vec();
    for _ in 0..passes {
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] {
                    continue;
                }
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < w && ny < h && filled[ny * w + nx] {
                        let ni = (ny * w + nx) * 4;
                        for c in 0..4 {
                            sum[c] += rgba[ni + c] as u32;
                        }
                        count += 1;
                    }
                }
                if count > 0 {
                    let oi = idx * 4;
                    for c in 0..4 {
                        next_rgba[oi + c] = ((sum[c] + count / 2) / count) as u8;
                    }
                    next_filled[idx] = true;
                    any = true;
                }
            }
        }
        rgba.copy_from_slice(&next_rgba);
        filled.copy_from_slice(&next_filled);
        if !any {
            break;
        }
    }
}

fn load_r6_png(root: &Path, file: &str) -> Result<Option<(u32, u32, Vec<u8>)>> {
    let full = root.join(file);
    if !full.is_file() {
        return Ok(None);
    }
    let img = image::open(&full)
        .with_context(|| format!("No se pudo cargar PNG de vestuario {}", full.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    Ok(Some((w, h, img.into_raw())))
}

/// Loads an R6 shirt/pants PNG (`585x559` classic OR `1170x1118` 2x HD) normalized to `(R6_W, R6_H)`.
fn load_r6_sheet(root: &Path, file: &str) -> Result<Option<Vec<u8>>> {
    let full = root.join(file);
    if !full.is_file() {
        return Ok(None);
    }
    let img = image::open(&full)
        .with_context(|| format!("No se pudo cargar PNG de vestuario {}", full.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    if (w, h) == (R6_W, R6_H) {
        return Ok(Some(img.into_raw()));
    }
    if (w, h) == (585, 559) || (w % 585 == 0 && h % 559 == 0 && w / 585 == h / 559) {
        let resized = image::imageops::resize(&img, R6_W, R6_H, image::imageops::FilterType::CatmullRom);
        return Ok(Some(resized.into_raw()));
    }
    Ok(None)
}

/// Composites skin `body_colors` + optional classic R6 `pants` + `shirt` + `tshirt` into ONE
/// single 100% opaque 2x HD (1170x1118) texture so limbs & fitted torsos need only ONE mesh
/// (0% Z-fighting at any camera distance, double crispness!).
fn build_opaque_r6_sheet(
    root: &Path,
    torso_hex: &str,
    right_hex: &str,
    left_hex: &str,
    pants: Option<&str>,
    shirt: Option<&str>,
    tshirt: Option<&str>,
    shirt_torso_only: bool,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; (R6_W * R6_H * 4) as usize];
    let tc = hex_srgb_u8(torso_hex);
    let rc = hex_srgb_u8(right_hex);
    let lc = hex_srgb_u8(left_hex);
    let w = R6_W as usize;
    let torso_cut_y = (275 * R6_SCALE) as usize;
    let limb_split_x = (294 * R6_SCALE) as usize;
    for y in 0..R6_H as usize {
        for x in 0..w {
            let c = if y < torso_cut_y {
                tc
            } else if x < limb_split_x {
                rc
            } else {
                lc
            };
            let i = (y * w + x) * 4;
            out[i] = c[0];
            out[i + 1] = c[1];
            out[i + 2] = c[2];
            out[i + 3] = 255;
        }
    }
    if let Some(p) = pants {
        if let Some(raw) = load_r6_sheet(root, p)? {
            blend_over_opaque(&mut out, &raw, 0, R6_H);
        }
    }
    if let Some(s) = shirt {
        if let Some(raw) = load_r6_sheet(root, s)? {
            let y_end = if shirt_torso_only { 275 * R6_SCALE } else { R6_H };
            blend_over_opaque(&mut out, &raw, 0, y_end);
        }
    }
    if let Some(ts) = tshirt {
        if let Some((tw, th, raw)) = load_r6_png(root, ts)? {
            if tw > 0 && th > 0 {
                blend_tshirt_onto_torso_front(&mut out, tw, th, &raw, false);
            }
        }
    }
    let mut all_rects = Vec::with_capacity(18);
    all_rects.extend_from_slice(&R6_TORSO_RECTS);
    all_rects.extend_from_slice(&R6_RIGHT_LIMB_RECTS);
    all_rects.extend_from_slice(&R6_LEFT_LIMB_RECTS);
    pad_r6_uv_gutters(&mut out, &all_rects, 16);
    Ok(out)
}

/// Builds a UV-gutter-padded cutout torso texture for `shirt_fit: "holgada"` loose/cropped female tops.
/// Keeps intentional transparent cropped waist pixels inside the UV rects intact while preventing
/// mipmap alpha-erosion holes along shoulders/neck/sides at far distances.
fn build_loose_cutout_shirt_sheet(root: &Path, shirt: &str, tshirt: Option<&str>) -> Result<Vec<u8>> {
    let mut out = if let Some(raw) = load_r6_sheet(root, shirt)? {
        raw
    } else {
        vec![0u8; (R6_W * R6_H * 4) as usize]
    };
    if let Some(ts) = tshirt {
        if let Some((tw, th, raw)) = load_r6_png(root, ts)? {
            if tw > 0 && th > 0 {
                blend_tshirt_onto_torso_front(&mut out, tw, th, &raw, true);
            }
        }
    }
    pad_r6_uv_gutters(&mut out, &R6_TORSO_RECTS, 16);
    Ok(out)
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct BodyColors {
    head: Option<String>,
    torso: Option<String>,
    #[serde(rename = "armL", alias = "right_arm", alias = "arm_l")]
    arm_l: Option<String>,
    #[serde(rename = "armR", alias = "left_arm", alias = "arm_r")]
    arm_r: Option<String>,
    #[serde(rename = "legL", alias = "right_leg", alias = "leg_l")]
    leg_l: Option<String>,
    #[serde(rename = "legR", alias = "left_leg", alias = "leg_r")]
    leg_r: Option<String>,
}

impl BodyColors {
    fn any_limb(&self) -> bool {
        self.torso.is_some()
            || self.arm_l.is_some()
            || self.arm_r.is_some()
            || self.leg_l.is_some()
            || self.leg_r.is_some()
    }
    fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("head", &self.head),
            ("torso", &self.torso),
            ("armL", &self.arm_l),
            ("armR", &self.arm_r),
            ("legL", &self.leg_l),
            ("legR", &self.leg_r),
        ] {
            if let Some(hex) = val {
                validate_hex(hex, &format!("body_colors.{name}"))?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Pivot {
    Origin,
    Center,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum ShirtFit {
    #[default]
    #[serde(alias = "fitted", alias = "tight")]
    Pegada,
    #[serde(alias = "suelta", alias = "loose", alias = "oversize")]
    Holgada,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct Wardrobe {
    shirt: Option<String>,
    pants: Option<String>,
    tshirt: Option<String>,
    shirt_fit: ShirtFit,
    body_colors: Option<BodyColors>,
    hide_hair: bool,
    hide_hat: bool,
    keep_hair: bool,
    keep_hat: bool,
    accessories: Vec<Accessory>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Accessory {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    file: Option<String>,
    slot: String,
    #[serde(default)]
    pivot: Option<Pivot>,
    #[serde(default)]
    offset: [f32; 3],
    #[serde(default)]
    rotation: [f32; 3],
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    width: Option<f32>,
    #[serde(default)]
    tint: Option<String>,
    #[serde(default)]
    window: Option<[u32; 2]>,
}

fn validate_hex(hex: &str, label: &str) -> Result<()> {
    let s = hex.trim().trim_start_matches('#');
    ensure!(
        s.len() == 6 && s.bytes().all(|b| b.is_ascii_hexdigit()),
        "Color hex inválido en {label}: '{hex}' (usa 6 dígitos hex, p.ej. ff9933)"
    );
    Ok(())
}

fn validate_asset_path(root: &Path, file: &str, ext: &str, label: &str) -> Result<PathBuf> {
    let path = Path::new(file);
    ensure!(
        path.starts_with("assets")
            && path.components().all(|c| matches!(c, Component::Normal(_)))
            && path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case(ext)),
        "{label} debe ser un .{ext} dentro de assets/: {file}"
    );
    let full = root
        .join(path)
        .canonicalize()
        .with_context(|| format!("{label} no encontrado: {file}"))?;
    let assets_root = root
        .join("assets")
        .canonicalize()
        .context("No existe la carpeta assets/")?;
    ensure!(full.starts_with(assets_root), "{label} fuera de assets/: {file}");
    Ok(full)
}

fn is_hair_slot(slot: &str) -> bool {
    matches!(slot, "hair" | "HairAttachment")
}

fn is_hat_slot(slot: &str) -> bool {
    matches!(slot, "hat" | "HatAttachment")
}

fn socket(name: &str) -> Result<(Bone, [f32; 3])> {
    use Bone::*;
    Ok(match name {
        "hair" | "HairAttachment" => (Head, [0., 0.035, 0.465]),
        "hat" | "HatAttachment" => (Head, [0., 0., 0.605]),
        "head" | "FaceCenterAttachment" => (Head, [0., 0., 0.300]),
        "face" | "FaceFrontAttachment" => (Head, [0., -0.315, 0.306]),
        "neck" | "NeckAttachment" => (Torso, [0., 0., 0.856]),
        "back" | "BodyBackAttachment" => (Torso, [0., 0.245, 0.51]),
        "front" | "BodyFrontAttachment" => (Torso, [0., -0.245, 0.49]),
        "waist" | "WaistCenterAttachment" => (Torso, [0., 0., 0.09]),
        "shoulderL" | "RightShoulderAttachment" => (ArmL, [0., 0., 0.20]),
        "shoulderR" | "LeftShoulderAttachment" => (ArmR, [0., 0., 0.20]),
        "palmL" | "RightGripAttachment" => (PalmL, [0., 0., 0.]),
        "palmR" | "LeftGripAttachment" => (PalmR, [0., 0., 0.]),
        "torso" | "armL" | "armR" | "legL" | "legR" | "forearmL" | "forearmR" | "shinL"
        | "shinR" => (Bone::from_name(name), [0., 0., 0.]),
        _ => bail!("Anclaje de vestuario desconocido: {name}"),
    })
}

fn glb_part(file: &str) -> ModelPart {
    ModelPart {
        shape: PartShape::Glb,
        file: Some(file.to_string()),
        playback: Vec::new(),
        size: [0.0, 0.0, 0.0],
        loc: [0.0, 0.0, 0.0],
        rot: [0.0, 0.0, 0.0],
        color: String::new(),
        material: PartMaterial::Plain,
        bevel: None,
        glow: 0.0,
        taper: 0.0,
        curl: 0.0,
        density: None,
    }
}

impl Wardrobe {
    pub(crate) fn read(
        actor: &ResolvedActor,
        root: &Path,
        models: &Models,
    ) -> Result<Option<Self>> {
        let Some(value) = actor.opts.get("wardrobe") else {
            return Ok(None);
        };
        let w: Self = serde_json::from_value(value.clone())
            .with_context(|| format!("Vestuario de {}", actor.name))?;
        let needs_block = w.shirt.is_some()
            || w.pants.is_some()
            || w.tshirt.is_some()
            || w.body_colors.as_ref().is_some_and(BodyColors::any_limb);
        if needs_block {
            ensure!(
                rig::Build::of_actor(actor).joints == rig::Joints::Block,
                "La ropa clásica y body_colors de {} requieren rig articulated y body bloque",
                actor.name
            );
        }
        if let Some(bc) = &w.body_colors {
            bc.validate()?;
        }
        for file in [&w.shirt, &w.pants, &w.tshirt].into_iter().flatten() {
            let full = validate_asset_path(root, file, "png", "PNG de vestuario")?;
            let (x, y) = image::image_dimensions(full)?;
            let classic = w.shirt.as_ref() == Some(file) || w.pants.as_ref() == Some(file);
            ensure!(
                if classic {
                    (x, y) == (585, 559)
                        || (x % 585 == 0 && y % 559 == 0 && x / 585 == y / 559 && x / 585 <= 4)
                } else {
                    x == y && x <= 4096 && x > 0
                },
                "Tamaño incorrecto en {file}: camisa y pantalón 585x559 (o 2x HD 1170x1118), camiseta cuadrada hasta 4096"
            );
        }
        for a in &w.accessories {
            socket(&a.slot)?;
            match (&a.model, &a.file) {
                (Some(m), None) => {
                    ensure!(
                        models.get(m).is_some_and(|p| !p.is_empty()),
                        "Accesorio no declarado en models: {m}"
                    );
                }
                (None, Some(f)) => {
                    validate_asset_path(root, f, "glb", "GLB de accesorio")?;
                }
                (Some(_), Some(_)) => {
                    bail!("Accesorio en slot '{}' no puede llevar `model` y `file` a la vez", a.slot);
                }
                (None, None) => {
                    bail!("Accesorio en slot '{}' necesita `model` o `file`", a.slot);
                }
            }
            ensure!(
                a.width.is_none_or(|n| n > 0. && n.is_finite())
                    && a.scale.is_none_or(|n| n > 0. && n.is_finite())
                    && a.offset.iter().chain(&a.rotation).all(|v| v.is_finite()),
                "Medidas inválidas en accesorio de slot '{}'",
                a.slot
            );
            if let Some(hex) = &a.tint {
                validate_hex(hex, &format!("tint del accesorio {}", a.slot))?;
            }
            ensure!(
                a.window.is_none_or(|[i, f]| i < f),
                "Ventana inválida en accesorio de slot '{}'",
                a.slot
            );
        }
        Ok(Some(w))
    }

    pub(crate) fn models(&self) -> impl Iterator<Item = &str> {
        self.accessories
            .iter()
            .filter_map(|a| a.model.as_deref())
    }

    /// Direct `.glb` files referenced by accessories (`file: "assets/.../*.glb"`), wrapped as synthetic `ModelPart`s
    /// so `glb::load` uploads their meshes and PBR textures automatically.
    pub(crate) fn direct_glbs(&self) -> impl Iterator<Item = (String, Vec<ModelPart>)> + '_ {
        self.accessories.iter().filter_map(|a| {
            let f = a.file.as_deref()?;
            Some((format!("__wardrobe_glb:{f}"), vec![glb_part(f)]))
        })
    }

    pub(crate) fn dress(
        &self,
        actor: &ResolvedActor,
        built: &mut BuiltActor,
        root: &Path,
        models: &Models,
        built_textures: &mut Vec<BuiltTexture>,
        built_keys: &mut HashSet<String>,
    ) -> Result<()> {
        let k = rig::Build::of_actor(actor);
        let default_skin = actor
            .opts
            .get("skin")
            .and_then(|x| x.as_str())
            .unwrap_or(if actor.kind == crate::isco::KIND {
                "cdd0d3"
            } else {
                "f6c693"
            });
        let bc = self.body_colors.as_ref();

        let equips_hair = self.accessories.iter().any(|a| is_hair_slot(&a.slot));
        let equips_hat = self.accessories.iter().any(|a| is_hat_slot(&a.slot));
        if self.hide_hair || (equips_hair && !self.keep_hair) {
            built.pieces.retain(|(b, p)| *b != Bone::HairSec && !p.mat.hair);
        }
        if self.hide_hat || (equips_hat && !self.keep_hat) {
            built.pieces.retain(|(_, p)| !p.mat.hat);
        }
        if let Some(head_hex) = bc.and_then(|c| c.head.as_deref()) {
            let tint = hex_linear(head_hex);
            for (b, p) in &mut built.pieces {
                if *b == Bone::Head
                    && !p.mat.hair
                    && !p.mat.hat
                    && p.mat.texture.is_none()
                    && p.mat.surface == surface::SKIN
                {
                    p.mat.base_color = tint;
                }
            }
        }

        let replace_torso = self.shirt.is_some()
            || self.pants.is_some()
            || self.tshirt.is_some()
            || bc.and_then(|c| c.torso.as_deref()).is_some();
        let replace_arms = self.shirt.is_some()
            || bc.and_then(|c| c.arm_l.as_deref()).is_some()
            || bc.and_then(|c| c.arm_r.as_deref()).is_some();
        let replace_legs = self.pants.is_some()
            || bc.and_then(|c| c.leg_l.as_deref()).is_some()
            || bc.and_then(|c| c.leg_r.as_deref()).is_some();

        if replace_torso || replace_arms || replace_legs {
            // Only divide the new clothing/limbs at the joints. Existing pieces are already articulated.
            let mut original = std::mem::take(&mut built.pieces);
            let timed = std::mem::take(&mut built.timed_pieces);

            let loose_fem_shirt = k.fem && self.shirt_fit == ShirtFit::Holgada && self.shirt.is_some();
            let torso_dims = [0.924, 0.468, 0.924];
            let torso_col = bc.and_then(|c| c.torso.as_deref()).unwrap_or(default_skin);
            let arm_l_col = bc.and_then(|c| c.arm_l.as_deref()).unwrap_or(default_skin);
            let arm_r_col = bc.and_then(|c| c.arm_r.as_deref()).unwrap_or(default_skin);
            let leg_l_col = bc.and_then(|c| c.leg_l.as_deref()).unwrap_or(default_skin);
            let leg_r_col = bc.and_then(|c| c.leg_r.as_deref()).unwrap_or(default_skin);

            let mut push_piece = |bone: Bone, dims, z, part, mat_tex: Option<(&str, f32)>, fallback_skin: &str, margin: f32, loose: bool| {
                let mut mat = if let Some((key, cutoff)) = mat_tex {
                    let mut m = MaterialSpec::textured("ffffff", key, 0., 0.72);
                    m.alpha_cutoff = cutoff;
                    m
                } else {
                    MaterialSpec::skin(fallback_skin)
                };
                models::anchor_surface(&mut mat);
                let mesh = block_shaped(dims, z, part, margin, k, bone, loose);
                built.pieces.push((
                    bone,
                    MeshPiece {
                        mesh,
                        mat,
                        local_mat: Mat4::IDENTITY,
                    },
                ));
            };

            // 1. Torso + Legs: ONE opaque composited 585x559 R6 texture (zero coplanar skin/pants/shirt
            // Z-fighting at ANY distance!). For `bloque_mujer` + `shirt_fit: Holgada`, we leave the
            // shirt off the inner torso sheet so the curved bare skin waist shows beneath the loose shell.
            let bake_shirt_on_torso = !loose_fem_shirt;
            let torso_has_tex = self.pants.is_some()
                || (bake_shirt_on_torso && (self.shirt.is_some() || self.tshirt.is_some()));
            let legs_has_tex = self.pants.is_some();

            let tl_key = if (replace_torso && torso_has_tex) || (replace_legs && legs_has_tex) {
                let s_key = if bake_shirt_on_torso { self.shirt.as_deref().unwrap_or("") } else { "" };
                let t_key = if bake_shirt_on_torso { self.tshirt.as_deref().unwrap_or("") } else { "" };
                let p_key = self.pants.as_deref().unwrap_or("");
                let key = format!("wardrobe_comp:tl:{torso_col}:{leg_l_col}:{leg_r_col}:{p_key}:{s_key}:{t_key}");
                if built_keys.insert(key.clone()) {
                    let rgba = build_opaque_r6_sheet(
                        root,
                        torso_col,
                        leg_l_col,
                        leg_r_col,
                        self.pants.as_deref(),
                        if bake_shirt_on_torso { self.shirt.as_deref() } else { None },
                        if bake_shirt_on_torso { self.tshirt.as_deref() } else { None },
                        true, // shirt paints ONLY torso region on this sheet; legs keep pants+skin!
                    )?;
                    built_textures.push(BuiltTexture { key: key.clone(), width: R6_W, height: R6_H, rgba });
                }
                Some(key)
            } else {
                None
            };

            if replace_torso {
                original.retain(|(b, _)| !matches!(b, Bone::Torso | Bone::ScarfSec));
                if let Some(ref key) = tl_key.as_ref().filter(|_| torso_has_tex) {
                    push_piece(Bone::Torso, torso_dims, 0.462, Part::Body, Some((key, 0.0)), torso_col, 0.0, false);
                } else {
                    push_piece(Bone::Torso, torso_dims, 0.462, Part::Body, None, torso_col, 0.0, false);
                }
                // Loose / cropped feminine top drapes physically outside the curved skin waist (>= 2.7 cm gap!).
                if loose_fem_shirt {
                    let s_file = self.shirt.as_deref().unwrap();
                    let t_file = self.tshirt.as_deref().unwrap_or("");
                    let l_key = format!("wardrobe_loose:{s_file}:{t_file}");
                    if built_keys.insert(l_key.clone()) {
                        let rgba = build_loose_cutout_shirt_sheet(root, s_file, self.tshirt.as_deref())?;
                        built_textures.push(BuiltTexture { key: l_key.clone(), width: R6_W, height: R6_H, rgba });
                    }
                    push_piece(Bone::Torso, torso_dims, 0.462, Part::Body, Some((&l_key, 0.42)), torso_col, 0.016, true);
                }
            }

            if replace_legs {
                original.retain(|(b, _)| {
                    !matches!(b, Bone::LegL | Bone::LegR | Bone::ShinL | Bone::ShinR)
                });
                let dims = [0.453, 0.445, k.hip()];
                for (bone, part, col) in [
                    (Bone::LegL, Part::Right, leg_l_col),
                    (Bone::LegR, Part::Left, leg_r_col),
                ] {
                    if let Some(ref key) = tl_key.as_ref().filter(|_| legs_has_tex) {
                        push_piece(bone, dims, -k.hip() / 2., part, Some((key, 0.0)), col, 0.0, false);
                    } else {
                        push_piece(bone, dims, -k.hip() / 2., part, None, col, 0.0, false);
                    }
                }
            }

            // 2. Arms: ALWAYS ONE opaque composited mesh per arm (skin + shirt sleeves baked together).
            // Eliminates 100% of sleeve/elbow Z-fighting and skin flashing at every distance!
            if replace_arms {
                original.retain(|(b, _)| {
                    !matches!(
                        b,
                        Bone::ArmL | Bone::ArmR | Bone::ForearmL | Bone::ForearmR
                    )
                });
                let arm_key = if let Some(s_file) = self.shirt.as_deref() {
                    let key = format!("wardrobe_comp:arms:{arm_l_col}:{arm_r_col}:{s_file}");
                    if built_keys.insert(key.clone()) {
                        let rgba = build_opaque_r6_sheet(
                            root,
                            arm_l_col,
                            arm_l_col,
                            arm_r_col,
                            None,
                            Some(s_file),
                            None,
                            false,
                        )?;
                        built_textures.push(BuiltTexture { key: key.clone(), width: R6_W, height: R6_H, rgba });
                    }
                    Some(key)
                } else {
                    None
                };
                let dims = [0.432, 0.438, 1.009];
                for (bone, part, col) in [
                    (Bone::ArmL, Part::Right, arm_l_col),
                    (Bone::ArmR, Part::Left, arm_r_col),
                ] {
                    if let Some(ref key) = arm_key {
                        push_piece(bone, dims, -0.3205, part, Some((key, 0.0)), col, 0.0, loose_fem_shirt);
                    } else {
                        push_piece(bone, dims, -0.3205, part, None, col, 0.0, false);
                    }
                }
            }

            rig::articulate(built, k);
            built.pieces.extend(original);
            built.timed_pieces = timed;
        }

        for a in &self.accessories {
            let (bone, mut at) = socket(&a.slot)?;
            let mut fem_scale = 1.0_f32;
            if matches!(a.slot.as_str(), "neck" | "NeckAttachment") {
                at[2] = 0.855 * k.torso;
                if k.fem {
                    fem_scale = 0.90;
                }
            } else if k.fem && matches!(a.slot.as_str(), "back" | "BodyBackAttachment") {
                at[1] = 0.205;
                fem_scale = 0.84;
            } else if k.fem && matches!(a.slot.as_str(), "front" | "BodyFrontAttachment") {
                at[1] = -0.205;
                fem_scale = 0.84;
            }
            let parts = if let Some(m) = &a.model {
                models::build_model(&models[m])
            } else {
                let f = a.file.as_deref().unwrap();
                models::build_model(&[glb_part(f)])
            };
            let (lo, hi) = models::bounds(&parts);
            let span_x = (hi.x - lo.x).max(0.0);
            ensure!(
                span_x > 1e-6 || (hi - lo).length() > 1e-6,
                "Accesorio vacío en slot '{}'",
                a.slot
            );
            let base_scale = if let Some(w) = a.width {
                ensure!(span_x > 1e-6, "Accesorio sin ancho X en slot '{}'", a.slot);
                w / span_x
            } else {
                1.0
            };
            let scale = base_scale * a.scale.unwrap_or(1.0) * fem_scale;
            let pivot = a.pivot.unwrap_or(if a.width.is_some() {
                Pivot::Center
            } else {
                Pivot::Origin
            });
            let anchor_shift = match pivot {
                Pivot::Origin => Vec3::ZERO,
                Pivot::Center => -(lo + hi) * 0.5,
                Pivot::Bottom => Vec3::new(-(lo.x + hi.x) * 0.5, -(lo.y + hi.y) * 0.5, -lo.z),
            };
            let mat = trs_deg(
                (Vec3::from(at) + Vec3::from(a.offset)).to_array(),
                a.rotation,
                [scale; 3],
            ) * Mat4::from_translation(anchor_shift);
            let tint = a.tint.as_deref().map(hex_linear);
            let as_hat = is_hat_slot(&a.slot);
            let as_hair = is_hair_slot(&a.slot);

            for mut piece in parts {
                piece.local_mat = mat * piece.local_mat;
                if let Some(t) = tint {
                    for c in 0..3 {
                        piece.mat.base_color[c] *= t[c];
                    }
                }
                if as_hat {
                    piece.mat.hat = true;
                }
                if as_hair {
                    piece.mat.hair = true;
                }
                models::anchor_surface(&mut piece.mat);
                if a.window.is_some() {
                    built.timed_pieces.push((bone, a.window, piece));
                } else {
                    built.pieces.push((bone, piece));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Part {
    Body,
    Right,
    Left,
}

fn r6_atlas_uv(pos: Vec3, dom_n: Vec3, sizes: [f32; 3], part: Part) -> [f32; 2] {
    let [x, y, h] = [pos.x / sizes[0], pos.y / sizes[1], pos.z / sizes[2]];
    let [nx, ny, nz] = dom_n.to_array();
    let (i, u, q) = if ny.abs() >= nx.abs().max(nz.abs()) {
        if ny < 0. { (0, x, -h) } else { (1, -x, -h) }
    } else if nx.abs() >= nz.abs() {
        if nx < 0. { (2, -y, -h) } else { (3, y, -h) }
    } else if nz > 0. {
        (4, x, -y)
    } else {
        (5, x, y)
    };
    let xs = match part {
        Part::Right => [217., 85., 151., 19., 217., 217.],
        Part::Left => [308., 440., 506., 374., 308., 308.],
        Part::Body => [231., 427., 165., 361., 231., 231.],
    };
    let limb = matches!(part, Part::Right | Part::Left);
    let width = if limb || i == 2 || i == 3 { 64. } else { 128. };
    let height = if i >= 4 { 64. } else { 128. };
    let top = if limb { 355. } else { 74. };
    let y0 = match i {
        4 => top - 66.,
        5 => top + 130.,
        _ => top,
    };
    [
        (xs[i] + width * 0.5 + u * (width - 2.)) / 585.,
        (y0 + height * 0.5 + q * (height - 2.)) / 559.,
    ]
}

/// Watertight subdivided R6 beveled box so feminine hourglass curves deform classic 585x559
/// clothing cleanly without faceted rings or T-junctions.
fn r6_subdiv_box(sizes: [f32; 3], bevel: f32, part: Part) -> crate::mesh::CpuMesh {
    use crate::mesh::{CpuMesh, Vertex};
    let [dx, dy, dz] = sizes;
    let (hx, hy, hz) = (dx * 0.5, dy * 0.5, dz * 0.5);
    let b = bevel.min(hx * 0.30).min(hy * 0.30).min(hz * 0.30);
    let (ix, iy, iz) = (hx - b, hy - b, hz - b);
    let (xs, ys, zs) = (8usize, 6usize, 20usize);
    let mut m = CpuMesh::new();

    let push_grid = |m: &mut CpuMesh, p00: Vec3, p10: Vec3, p11: Vec3, p01: Vec3, nu: usize, nv: usize, dom_n: Vec3| {
        let geom_n = (p10 - p00).cross(p01 - p00).normalize_or(dom_n);
        let base = m.vertices.len() as u32;
        for j in 0..=nv {
            let v = j as f32 / nv as f32;
            let a = p00.lerp(p01, v);
            let b_pt = p10.lerp(p11, v);
            for i in 0..=nu {
                let u = i as f32 / nu as f32;
                let pos = a.lerp(b_pt, u);
                m.vertices.push(Vertex {
                    pos: pos.to_array(),
                    normal: geom_n.to_array(),
                    uv: r6_atlas_uv(pos, dom_n, sizes, part),
                });
            }
        }
        let stride = (nu + 1) as u32;
        for j in 0..nv as u32 {
            for i in 0..nu as u32 {
                let a = base + j * stride + i;
                m.indices.extend_from_slice(&[a, a + 1, a + stride + 1, a, a + stride + 1, a + stride]);
            }
        }
    };

    // Front (-Y)
    push_grid(&mut m, Vec3::new(-ix, -hy, -iz), Vec3::new(ix, -hy, -iz), Vec3::new(ix, -hy, iz), Vec3::new(-ix, -hy, iz), xs, zs, Vec3::NEG_Y);
    // Back (+Y), Left (-X), Right (+X), Top (+Z), Bottom (-Z)
    push_grid(&mut m, Vec3::new(ix, hy, -iz), Vec3::new(-ix, hy, -iz), Vec3::new(-ix, hy, iz), Vec3::new(ix, hy, iz), xs, zs, Vec3::Y);
    push_grid(&mut m, Vec3::new(-hx, iy, -iz), Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, -iy, iz), Vec3::new(-hx, iy, iz), ys, zs, Vec3::NEG_X);
    push_grid(&mut m, Vec3::new(hx, -iy, -iz), Vec3::new(hx, iy, -iz), Vec3::new(hx, iy, iz), Vec3::new(hx, -iy, iz), ys, zs, Vec3::X);
    push_grid(&mut m, Vec3::new(-ix, -iy, hz), Vec3::new(ix, -iy, hz), Vec3::new(ix, iy, hz), Vec3::new(-ix, iy, hz), xs, ys, Vec3::Z);
    push_grid(&mut m, Vec3::new(-ix, iy, -hz), Vec3::new(ix, iy, -hz), Vec3::new(ix, -iy, -hz), Vec3::new(-ix, -iy, -hz), xs, ys, Vec3::NEG_Z);

    if b > 0.0002 {
        // 4 vertical bevel strips (subdivided by zs to stay watertight!)
        push_grid(&mut m, Vec3::new(-hx, -iy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -hy, iz), Vec3::new(-hx, -iy, iz), 1, zs, Vec3::NEG_Y);
        push_grid(&mut m, Vec3::new(ix, -hy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(hx, -iy, iz), Vec3::new(ix, -hy, iz), 1, zs, Vec3::NEG_Y);
        push_grid(&mut m, Vec3::new(hx, iy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, hy, iz), Vec3::new(hx, iy, iz), 1, zs, Vec3::Y);
        push_grid(&mut m, Vec3::new(-ix, hy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-hx, iy, iz), Vec3::new(-ix, hy, iz), 1, zs, Vec3::Y);
        // 4 top horizontal bevel strips
        push_grid(&mut m, Vec3::new(-ix, -hy, iz), Vec3::new(ix, -hy, iz), Vec3::new(ix, -iy, hz), Vec3::new(-ix, -iy, hz), xs, 1, Vec3::NEG_Y);
        push_grid(&mut m, Vec3::new(ix, hy, iz), Vec3::new(-ix, hy, iz), Vec3::new(-ix, iy, hz), Vec3::new(ix, iy, hz), xs, 1, Vec3::Y);
        push_grid(&mut m, Vec3::new(-hx, iy, iz), Vec3::new(-hx, -iy, iz), Vec3::new(-ix, -iy, hz), Vec3::new(-ix, iy, hz), ys, 1, Vec3::NEG_X);
        push_grid(&mut m, Vec3::new(hx, -iy, iz), Vec3::new(hx, iy, iz), Vec3::new(ix, iy, hz), Vec3::new(ix, -iy, hz), ys, 1, Vec3::X);
        // 4 bottom horizontal bevel strips
        push_grid(&mut m, Vec3::new(ix, -hy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -iy, -hz), Vec3::new(ix, -iy, -hz), xs, 1, Vec3::NEG_Y);
        push_grid(&mut m, Vec3::new(-ix, hy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, iy, -hz), Vec3::new(-ix, iy, -hz), xs, 1, Vec3::Y);
        push_grid(&mut m, Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-ix, iy, -hz), Vec3::new(-ix, -iy, -hz), ys, 1, Vec3::NEG_X);
        push_grid(&mut m, Vec3::new(hx, iy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(ix, -iy, -hz), Vec3::new(ix, iy, -hz), ys, 1, Vec3::X);
        // 8 corner triangles
        for &sx in &[-1.0_f32, 1.0] {
            for &sy in &[-1.0_f32, 1.0] {
                for &sz in &[-1.0_f32, 1.0] {
                    let px = Vec3::new(sx * hx, sy * iy, sz * iz);
                    let py = Vec3::new(sx * ix, sy * hy, sz * iz);
                    let pz = Vec3::new(sx * ix, sy * iy, sz * hz);
                    let dom = if sy < 0.0 { Vec3::NEG_Y } else { Vec3::Y };
                    let ux = glam::Vec2::from(r6_atlas_uv(px, dom, sizes, part));
                    let uy = glam::Vec2::from(r6_atlas_uv(py, dom, sizes, part));
                    let uz = glam::Vec2::from(r6_atlas_uv(pz, dom, sizes, part));
                    if sx * sy * sz > 0.0 {
                        m.push_tri_flat(px, py, pz, ux, uy, uz);
                    } else {
                        m.push_tri_flat(px, pz, py, ux, uz, uy);
                    }
                }
            }
        }
    }
    m
}

fn block_shaped(dims: [f32; 3], z: f32, part: Part, margin: f32, k: rig::Build, bone: Bone, loose: bool) -> crate::mesh::CpuMesh {
    // Classic Roblox Girl (`bloque_mujer`) shapes ONLY the hourglass torso (cinched waist + full hips)
    // and slimmer arms, keeping authentic straight classic Roblox blocky legs!
    if !k.fem || !matches!(bone, Bone::Torso | Bone::ArmL | Bone::ArmR) {
        return block(dims, z, part, margin);
    }
    let sizes = dims.map(|d| d + margin * 2.);
    let mut mesh = r6_subdiv_box(sizes, 0.022, part);
    for v in &mut mesh.vertices {
        v.pos[2] += z;
    }
    match bone {
        Bone::Torso => {
            if loose {
                crate::unido::reshape(&mut mesh, crate::unido::fem_torso_loose_point);
            } else {
                crate::unido::reshape(&mut mesh, crate::unido::fem_torso_point);
            }
        }
        Bone::ArmL | Bone::ArmR => {
            if loose {
                crate::unido::reshape(&mut mesh, crate::unido::fem_arm_loose_point);
            } else {
                crate::unido::reshape(&mut mesh, crate::unido::fem_arm_point);
            }
        }
        _ => {}
    }
    mesh
}

// Faces in -Y,+Y,-X,+X,+Z,-Z order. Rig labels are screen-relative at yaw zero.
fn block(dims: [f32; 3], z: f32, part: Part, margin: f32) -> crate::mesh::CpuMesh {
    let sizes = dims.map(|d| d + margin * 2.);
    let mut mesh = r6_uv_box(sizes, 0.022);
    let xs = match part {
        Part::Right => [217., 85., 151., 19., 217., 217.],
        Part::Left => [308., 440., 506., 374., 308., 308.],
        Part::Body => [231., 427., 165., 361., 231., 231.],
    };
    let limb = matches!(part, Part::Right | Part::Left);
    for v in &mut mesh.vertices {
        let [x, y, h] = std::array::from_fn(|i| v.pos[i] / sizes[i]);
        let [nx, ny, nz] = v.normal;
        let (i, u, q) = if ny.abs() >= nx.abs().max(nz.abs()) {
            if ny < 0. {
                (0, x, -h)
            } else {
                (1, -x, -h)
            }
        } else if nx.abs() >= nz.abs() {
            if nx < 0. {
                (2, -y, -h)
            } else {
                (3, y, -h)
            }
        } else if nz > 0. {
            (4, x, -y)
        } else {
            (5, x, y)
        };
        let width = if limb || i == 2 || i == 3 { 64. } else { 128. };
        let height = if i >= 4 { 64. } else { 128. };
        let top = if limb { 355. } else { 74. };
        let y0 = match i {
            4 => top - 66.,
            5 => top + 130.,
            _ => top,
        };
        v.uv = [
            (xs[i] + width * 0.5 + u * (width - 2.)) / 585.,
            (y0 + height * 0.5 + q * (height - 2.)) / 559.,
        ];
        v.pos[2] += z;
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use xrust3d_core::plan::Rig;

    fn dummy_actor(opts: serde_json::Value) -> ResolvedActor {
        let mut map = HashMap::new();
        if let Some(obj) = opts.as_object() {
            for (k, v) in obj {
                map.insert(k.clone(), v.clone());
            }
        }
        ResolvedActor {
            fps: 30,
            name: "Tester".into(),
            kind: "vecino".into(),
            set: "P".into(),
            loc: [0.0; 3],
            yaw: 0.0,
            size: 1.0,
            window: None,
            opts: map,
            anchors: HashMap::new(),
            faces: vec![],
            speech: None,
            poses: vec![],
            props: vec![],
            rig: Rig::Articulated,
            actions: vec![],
            solid: false,
            auras: vec![],
            flow: 1.0,
            who: "Tester".into(),
            carry: None,
            sketch: vec![],
            flat: vec![],
            hat: vec![],
            erase: vec![],
            mood: vec![],
            alive: 0.0,
            energy: 1.0,
            gaze: vec![],
        }
    }

    fn dummy_built() -> BuiltActor {
        let box_piece = |mat: MaterialSpec| MeshPiece {
            mesh: r6_uv_box([0.4, 0.4, 0.8], 0.01),
            mat,
            local_mat: Mat4::IDENTITY,
        };
        BuiltActor {
            name: "Tester".into(),
            stage_origin: Vec3::ZERO,
            base_loc: Vec3::ZERO,
            base_yaw: 0.0,
            size: 1.0,
            window: None,
            pieces: vec![
                (Bone::Head, box_piece(MaterialSpec::skin("f6c693"))),
                (Bone::Head, box_piece(MaterialSpec::hair("222222").worn_as_hair())),
                (Bone::HairSec, box_piece(MaterialSpec::hair("222222").worn_as_hair())),
                (Bone::Head, box_piece(MaterialSpec::cloth("116633").worn_as_hat())),
                (Bone::Torso, box_piece(MaterialSpec::cloth("cc3333"))),
                (Bone::ScarfSec, box_piece(MaterialSpec::cloth("cc3333"))),
                (Bone::ArmL, box_piece(MaterialSpec::cloth("cc3333"))),
                (Bone::ArmR, box_piece(MaterialSpec::cloth("cc3333"))),
                (Bone::LegL, box_piece(MaterialSpec::cloth("223344"))),
                (Bone::LegR, box_piece(MaterialSpec::cloth("223344"))),
            ],
            arm_r_burn_swap: None,
            timed_pieces: vec![],
            chest_star: None,
            face_mesh: crate::mesh::CpuMesh::new(),
            face_keys: vec![],
            wrist_digit: None,
            hand_props: vec![],
            anchors: HashMap::new(),
        }
    }

    fn box_model() -> Models {
        let mut models = Models::new();
        models.insert(
            "cubo".into(),
            vec![ModelPart {
                shape: PartShape::Box,
                file: None,
                playback: vec![],
                size: [0.4, 0.4, 0.4],
                loc: [0.0, 0.0, 0.2],
                rot: [0.0; 3],
                color: "ffffff".into(),
                material: PartMaterial::Plain,
                bevel: None,
                glow: 0.0,
                taper: 0.0,
                curl: 0.0,
                density: None,
            }],
        );
        models
    }

    #[test]
    fn atlas_faces_stay_inside() {
        for p in [Part::Body, Part::Left, Part::Right] {
            let m = block([0.924, 0.468, 0.924], 0.462, p, 0.004);
            assert!(m
                .vertices
                .iter()
                .all(|v| v.uv.iter().all(|x| (0.0..=1.0).contains(x))));
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        }
    }

    #[test]
    fn attachments_have_specific_bones() {
        assert_eq!(socket("HairAttachment").unwrap().0, Bone::Head);
        assert_eq!(socket("BodyBackAttachment").unwrap().0, Bone::Torso);
        assert!(socket("oops").is_err());
    }

    #[test]
    fn classic_clothing_uses_single_opaque_composited_mesh_per_limb_without_z_fighting() {
        let actor = dummy_actor(serde_json::json!({
            "body": "bloque",
            "skin": "f0c4a0",
            "wardrobe": {
                "body_colors": {"torso": "3366aa", "armL": "f0c4a0", "armR": "f0c4a0"}
            }
        }));
        let mut built = dummy_built();
        let w = Wardrobe {
            shirt: Some("assets/fake_shirt.png".into()),
            pants: Some("assets/fake_pants.png".into()),
            ..Default::default()
        };
        let mut tex = vec![];
        let mut keys = HashSet::new();
        w.dress(&actor, &mut built, Path::new("."), &Models::new(), &mut tex, &mut keys).unwrap();
        let arm_l_opaque = built.pieces.iter().filter(|(b, p)| *b == Bone::ArmL && p.mat.alpha_cutoff == 0.0).count();
        let arm_l_cutout = built.pieces.iter().filter(|(b, p)| *b == Bone::ArmL && p.mat.alpha_cutoff > 0.0).count();
        assert_eq!(arm_l_opaque, 2, "must have single opaque upper arm + single opaque elbow cap");
        assert_eq!(arm_l_cutout, 0, "must have zero coplanar cutout arm overlay");
        let leg_l_opaque = built.pieces.iter().filter(|(b, p)| *b == Bone::LegL && p.mat.alpha_cutoff == 0.0).count();
        let leg_l_cutout = built.pieces.iter().filter(|(b, p)| *b == Bone::LegL && p.mat.alpha_cutoff > 0.0).count();
        assert_eq!(leg_l_opaque, 2, "must have single opaque thigh + single opaque knee cap");
        assert_eq!(leg_l_cutout, 0, "must have zero coplanar cutout leg overlay");
        let torso_count = built.pieces.iter().filter(|(b, _)| *b == Bone::Torso).count();
        assert_eq!(torso_count, 1, "male/fitted torso must be single opaque composited mesh");
        assert!(tex.iter().all(|t| t.width == R6_W && t.height == R6_H && t.rgba.chunks_exact(4).all(|p| p[3] == 255)));
    }

    #[test]
    fn pants_without_shirt_replaces_old_torso_and_removes_scarf_strings() {
        let actor = dummy_actor(serde_json::json!({"body": "bloque", "skin": "f0c4a0"}));
        let mut built = dummy_built();
        let w = Wardrobe {
            pants: Some("assets/fake_pants.png".into()),
            ..Default::default()
        };
        let mut tex = vec![];
        let mut keys = HashSet::new();
        w.dress(&actor, &mut built, Path::new("."), &Models::new(), &mut tex, &mut keys).unwrap();
        assert!(!built.pieces.iter().any(|(b, _)| *b == Bone::ScarfSec));
        let torso_pieces: Vec<_> = built.pieces.iter().filter(|(b, _)| *b == Bone::Torso).collect();
        assert_eq!(torso_pieces.len(), 1);
        assert!(torso_pieces[0].1.mat.texture.as_deref().is_some_and(|k| k.starts_with("wardrobe_comp:tl:")));
        assert_eq!(torso_pieces[0].1.mat.alpha_cutoff, 0.0);
    }

    #[test]
    fn hair_and_hat_accessories_strip_builtin_and_apply_pivot_and_tint() {
        let models = box_model();
        let actor = dummy_actor(serde_json::json!({
            "body": "bloque",
            "wardrobe": {
                "body_colors": {"head": "ddaa88"},
                "accessories": [
                    {"model": "cubo", "slot": "HairAttachment", "pivot": "origin", "scale": 1.0, "tint": "ff0000"},
                    {"model": "cubo", "slot": "HatAttachment", "pivot": "bottom", "scale": 1.0}
                ]
            }
        }));
        let w = Wardrobe::read(&actor, Path::new("."), &models).unwrap().unwrap();
        let mut built = dummy_built();
        let mut tex = vec![];
        let mut keys = HashSet::new();
        w.dress(&actor, &mut built, Path::new("."), &models, &mut tex, &mut keys).unwrap();
        assert!(!built.pieces.iter().any(|(b, _)| *b == Bone::HairSec));
        let head_pieces: Vec<_> = built.pieces.iter().filter(|(b, _)| *b == Bone::Head).collect();
        assert_eq!(head_pieces.len(), 3);
        let new_hair = &head_pieces.iter().find(|(_, p)| p.mat.hair).unwrap().1;
        assert!(new_hair.mat.base_color[0] > 0.9 && new_hair.mat.base_color[1] < 0.01, "red tint applied");
        let new_hat = &head_pieces.iter().find(|(_, p)| p.mat.hat).unwrap().1;
        let hat_pos = new_hat.local_mat.transform_point3(Vec3::ZERO);
        assert!((hat_pos.z - 0.605).abs() < 1e-4, "bottom pivot aligned to HatAttachment z");
        let head_skin = &head_pieces.iter().find(|(_, p)| !p.mat.hair && !p.mat.hat).unwrap().1;
        assert!((head_skin.mat.base_color[0] - hex_linear("ddaa88")[0]).abs() < 1e-4);
    }

    #[test]
    fn bad_hex_or_missing_model_fails_validation() {
        let actor = dummy_actor(serde_json::json!({
            "body": "bloque",
            "wardrobe": {
                "body_colors": {"torso": "zzzzzz"}
            }
        }));
        assert!(Wardrobe::read(&actor, Path::new("."), &Models::new()).is_err());

        let actor2 = dummy_actor(serde_json::json!({
            "body": "bloque",
            "wardrobe": {
                "accessories": [{"slot": "HairAttachment"}]
            }
        }));
        assert!(Wardrobe::read(&actor2, Path::new("."), &Models::new()).is_err());
    }

    #[test]
    fn bloque_mujer_deforms_classic_clothing_and_loose_top_clears_skin_chest_everywhere() {
        let actor = dummy_actor(serde_json::json!({
            "body": "bloque_mujer",
            "skin": "f0c4a0"
        }));
        let k = rig::Build::of_actor(&actor);
        assert!(k.fem && k.joints == rig::Joints::Block);
        let mut built = dummy_built();
        let w = Wardrobe {
            shirt: Some("assets/fake_shirt.png".into()),
            pants: Some("assets/fake_pants.png".into()),
            tshirt: Some("assets/fake_tshirt.png".into()),
            ..Default::default()
        };
        let mut tex = vec![];
        let mut keys = HashSet::new();
        w.dress(&actor, &mut built, Path::new("."), &Models::new(), &mut tex, &mut keys).unwrap();
        let torso_pieces: Vec<_> = built.pieces.iter().filter(|(b, _)| *b == Bone::Torso).collect();
        assert_eq!(torso_pieces.len(), 1, "fitted female torso must be single opaque composited mesh");
        let shirt_mesh = &torso_pieces[0].1.mesh;
        assert!(shirt_mesh.vertices.iter().all(|v| v.uv.iter().all(|x| (0.0..=1.0).contains(x))));
        assert!(shirt_mesh.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
        let max_x_in_band = |z0: f32, z1: f32| {
            shirt_mesh
                .vertices
                .iter()
                .filter(|v| v.pos[2] >= z0 && v.pos[2] <= z1)
                .map(|v| v.pos[0].abs())
                .fold(0.0_f32, f32::max)
        };
        let hip_w = max_x_in_band(0.00, 0.12);
        let waist_w = max_x_in_band(0.32, 0.44);
        let chest_w = max_x_in_band(0.64, 0.78);
        assert!(waist_w < chest_w * 0.86, "fem shirt waist {waist_w} < chest {chest_w}");
        assert!(hip_w > chest_w * 1.15, "fem shirt hips {hip_w} > chest {chest_w}");

        let mut built_loose = dummy_built();
        let w_loose = Wardrobe {
            shirt: Some("assets/fake_shirt.png".into()),
            pants: Some("assets/fake_pants.png".into()),
            shirt_fit: ShirtFit::Holgada,
            ..Default::default()
        };
        let mut tex2 = vec![];
        let mut keys2 = HashSet::new();
        w_loose.dress(&actor, &mut built_loose, Path::new("."), &Models::new(), &mut tex2, &mut keys2).unwrap();
        let skin_mesh = &built_loose.pieces.iter().find(|(b, p)| *b == Bone::Torso && p.mat.alpha_cutoff == 0.0).unwrap().1.mesh;
        let loose_shirt = &built_loose.pieces.iter().find(|(b, p)| *b == Bone::Torso && p.mat.alpha_cutoff > 0.0).unwrap().1.mesh;
        let band_x = |m: &crate::mesh::CpuMesh, z0: f32, z1: f32| {
            m.vertices.iter().filter(|v| v.pos[2] >= z0 && v.pos[2] <= z1).map(|v| v.pos[0].abs()).fold(0.0_f32, f32::max)
        };
        let band_front_y = |m: &crate::mesh::CpuMesh, z0: f32, z1: f32| {
            m.vertices.iter().filter(|v| v.pos[2] >= z0 && v.pos[2] <= z1).map(|v| v.pos[1]).fold(f32::MAX, f32::min)
        };
        let skin_waist = band_x(skin_mesh, 0.34, 0.42);
        let loose_waist = band_x(loose_shirt, 0.34, 0.42);
        assert!(skin_waist < 0.32, "skin waist must stay curved/slim: {skin_waist}");
        assert!(loose_waist > skin_waist + 0.08, "holgada shirt {loose_waist} must hang visibly loose over curved skin waist {skin_waist}");
        for (z0, z1) in [(0.02, 0.14), (0.30, 0.46), (0.58, 0.78), (0.80, 0.90)] {
            let sy = band_front_y(skin_mesh, z0, z1);
            let ly = band_front_y(loose_shirt, z0, z1);
            assert!(
                ly < sy - 0.022,
                "loose front y ({ly:.4}) must sit >= 2.2cm in front of skin front y ({sy:.4}) in z=[{z0},{z1}]"
            );
        }
    }
}
