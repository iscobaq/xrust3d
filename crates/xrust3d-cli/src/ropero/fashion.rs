//! High-Fashion 2x HD (1170x1118) Stylized R6 Clothing Renderer (100% pure Rust).
//!
//! Renders tactile, modern streetwear & cozy indie garments with:
//! - True 2D cloth height-field normal-mapped drapery folds (warm key + cool crease shadows)
//! - Multi-octave organic fabric surfaces (stonewashed denim twill, heather fleece, braided
//!   cable knit, matte satin leather, fine corduroy, tactical cargo twill, quilted down puffer)
//! - Soft feathered cast drop-shadows under lapels, collars, pocket flaps, belts, cords & pleats
//! - 2x crisp double-needle topstitching, seam puckering, metal zippers, rivets & silver chains
//! - 100% shoeless full-length pants/joggers/trousers + clean bare-waist female cropped tops.

use image::{Rgba, RgbaImage};
use std::f32::consts::PI;

pub const W: u32 = 1170; // 585 * 2
pub const H: u32 = 1118; // 559 * 2

const TORSO_FRONT: (u32, u32, u32, u32) = (462, 148, 256, 256);
const TORSO_BACK: (u32, u32, u32, u32) = (854, 148, 256, 256);
const TORSO_RIGHT: (u32, u32, u32, u32) = (330, 148, 128, 256);
const TORSO_LEFT: (u32, u32, u32, u32) = (722, 148, 128, 256);
const TORSO_UP: (u32, u32, u32, u32) = (462, 16, 256, 128);
const TORSO_DOWN: (u32, u32, u32, u32) = (462, 408, 256, 128);

// Order: [Front, Back, Outer, Inner] for right; [Front, Back, Inner, Outer] for left
const LIMB_R_FACES: [(u32, u32, u32, u32); 4] = [
    (434, 710, 128, 256), // Front
    (170, 710, 128, 256), // Back
    (302, 710, 128, 256), // Outer (-X)
    (38, 710, 128, 256),  // Inner (+X)
];
const LIMB_R_TOP: (u32, u32, u32, u32) = (434, 578, 128, 128);
const LIMB_R_BOT: (u32, u32, u32, u32) = (434, 970, 128, 128);

const LIMB_L_FACES: [(u32, u32, u32, u32); 4] = [
    (616, 710, 128, 256),  // Front
    (880, 710, 128, 256),  // Back
    (1012, 710, 128, 256), // Inner (-X)
    (748, 710, 128, 256),  // Outer (+X)
];
const LIMB_L_TOP: (u32, u32, u32, u32) = (616, 578, 128, 128);
const LIMB_L_BOT: (u32, u32, u32, u32) = (616, 970, 128, 128);

#[derive(Clone, Copy)]
pub enum FabricKind {
    Denim,
    Fleece,
    CableKnit,
    Leather,
    Corduroy,
    TwillCargo,
    NylonBomber,
    WoolSuit,
    Flannel,
    JerseyMesh,
}

pub struct ShirtSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub tags: &'static [&'static str],
    pub fabric: FabricKind,
    pub seed: u32,
    pub painter: fn(&mut RgbaImage),
}

pub struct PantsSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub tags: &'static [&'static str],
    pub fabric: FabricKind,
    pub seed: u32,
    pub is_denim: bool,
    pub is_shorts_or_skirt: bool,
    pub painter: fn(&mut RgbaImage),
}

pub fn shirt_specs() -> Vec<ShirtSpec> {
    vec![
        ShirtSpec { id: "camiseta_rayas_azul", label: "Camiseta Breton rayas azul/crema", tags: &["ciudad", "verano", "mixto", "manga_corta"], fabric: FabricKind::Fleece, seed: 11, painter: paint_shirt_striped_navy },
        ShirtSpec { id: "camiseta_roja_urbana", label: "Camiseta skater capas carmesí/crema", tags: &["ciudad", "verano", "mixto"], fabric: FabricKind::Fleece, seed: 12, painter: paint_shirt_red_urban },
        ShirtSpec { id: "sudadera_gris_capucha", label: "Hoodie ceniza + chaleco puffer negro", tags: &["ciudad", "escuela", "mixto", "holgada"], fabric: FabricKind::Fleece, seed: 13, painter: paint_shirt_gray_puffer_hoodie },
        ShirtSpec { id: "sudadera_verde_esmeralda", label: "Hoodie boxy verde pino streetwear", tags: &["ciudad", "mixto", "holgada"], fabric: FabricKind::Fleece, seed: 14, painter: paint_shirt_green_hoodie },
        ShirtSpec { id: "chaqueta_varsity_roja", label: "Varsity burdeos/crema sobre hoodie", tags: &["ciudad", "escuela", "mixto", "holgada"], fabric: FabricKind::WoolSuit, seed: 15, painter: paint_shirt_varsity },
        ShirtSpec { id: "chaqueta_mezclilla", label: "Chaqueta mezclilla sherpa sobre tee", tags: &["ciudad", "mixto", "holgada"], fabric: FabricKind::Denim, seed: 16, painter: paint_shirt_denim_jacket },
        ShirtSpec { id: "camisa_cuadros_roja", label: "Sobrecamisa franela abierta sobre tee", tags: &["ciudad", "verano", "mixto", "holgada"], fabric: FabricKind::Flannel, seed: 17, painter: paint_shirt_plaid_overshirt },
        ShirtSpec { id: "uniforme_escolar", label: "Blazer marino + chaleco tejido y corbata", tags: &["escuela", "formal", "mixto", "holgada"], fabric: FabricKind::WoolSuit, seed: 18, painter: paint_shirt_school_blazer },
        ShirtSpec { id: "polo_amarillo", label: "Polo tejido ocre cuello abierto", tags: &["verano", "ciudad", "mixto", "manga_corta"], fabric: FabricKind::Fleece, seed: 19, painter: paint_shirt_yellow_polo },
        ShirtSpec { id: "camiseta_deportiva_azul", label: "Jersey urbano #7 sobre tee blanca", tags: &["verano", "ciudad", "mixto"], fabric: FabricKind::JerseyMesh, seed: 20, painter: paint_shirt_sport_jersey },
        ShirtSpec { id: "top_cardigan_rosa", label: "Cárdigan rosa empolvado sobre top crema", tags: &["fem", "ciudad", "escuela", "mixto"], fabric: FabricKind::CableKnit, seed: 21, painter: paint_shirt_pink_cardigan },
        ShirtSpec { id: "chaqueta_cuero_urbana", label: "Chaqueta biker cuero con cadena", tags: &["ciudad", "mixto", "fem", "masc", "holgada"], fabric: FabricKind::Leather, seed: 22, painter: paint_shirt_leather_jacket },
        ShirtSpec { id: "sueter_crema_chic", label: "Cárdigan crema trenzado sobre camisa", tags: &["fem", "formal", "ciudad", "mixto"], fabric: FabricKind::CableKnit, seed: 23, painter: paint_shirt_cream_sweater },
        ShirtSpec { id: "crop_sudadera_crema", label: "Crop zip-hoodie crema holgado (cintura libre)", tags: &["fem", "holgada", "ciudad", "escuela", "mixto"], fabric: FabricKind::Fleece, seed: 24, painter: paint_shirt_crop_hoodie_cream },
        ShirtSpec { id: "crop_camiseta_negra", label: "Crop top carbón lavado Y2K (cintura libre)", tags: &["fem", "holgada", "ciudad", "verano", "mixto"], fabric: FabricKind::Fleece, seed: 25, painter: paint_shirt_crop_tee_black },
        ShirtSpec { id: "crop_chaqueta_mezclilla", label: "Chaqueta mezclilla crop sobre top blanco", tags: &["fem", "holgada", "ciudad", "mixto"], fabric: FabricKind::Denim, seed: 26, painter: paint_shirt_crop_denim },
        // --- 4 New Editorial Streetwear / Cozy Pieces ---
        ShirtSpec { id: "sueter_rayas_vintage", label: "Suéter tejido rayas marino/avena vintage", tags: &["ciudad", "escuela", "mixto", "holgada"], fabric: FabricKind::CableKnit, seed: 27, painter: paint_shirt_vintage_striped_knit },
        ShirtSpec { id: "bomber_oliva_urbana", label: "Bomber oliva vuelo sobre hoodie crema", tags: &["ciudad", "mixto", "holgada"], fabric: FabricKind::NylonBomber, seed: 28, painter: paint_shirt_olive_bomber },
        ShirtSpec { id: "chaqueta_beige_trench", label: "Sobrecamisa pana camel sobre suéter crema", tags: &["ciudad", "formal", "mixto", "holgada"], fabric: FabricKind::Corduroy, seed: 29, painter: paint_shirt_camel_corduroy },
        ShirtSpec { id: "hoodie_grafito_street", label: "Zip-hoodie grafito con costura esmeralda", tags: &["ciudad", "mixto", "holgada"], fabric: FabricKind::Fleece, seed: 30, painter: paint_shirt_graphite_zip_hoodie },
    ]
}

pub fn pants_specs() -> Vec<PantsSpec> {
    vec![
        PantsSpec { id: "jeans_clasicos", label: "Jeans vintage azul lavado baggy", tags: &["ciudad", "escuela", "mixto"], fabric: FabricKind::Denim, seed: 41, is_denim: true, is_shorts_or_skirt: false, painter: paint_pants_classic_jeans },
        PantsSpec { id: "jeans_oscuros", label: "Jeans carbón-índigo lavado con cadena", tags: &["ciudad", "mixto"], fabric: FabricKind::Denim, seed: 42, is_denim: true, is_shorts_or_skirt: false, painter: paint_pants_dark_jeans },
        PantsSpec { id: "cargo_oliva", label: "Cargo táctico salvia-oliva con correas", tags: &["ciudad", "mixto"], fabric: FabricKind::TwillCargo, seed: 43, is_denim: false, is_shorts_or_skirt: false, painter: paint_pants_olive_cargo },
        PantsSpec { id: "shorts_deportivos", label: "Shorts urbanos malla marino con ribete", tags: &["verano", "ciudad", "mixto", "shorts"], fabric: FabricKind::JerseyMesh, seed: 44, is_denim: false, is_shorts_or_skirt: true, painter: paint_pants_sport_shorts },
        PantsSpec { id: "shorts_mezclilla", label: "Jorts mezclilla vintage con dobladillo", tags: &["verano", "mixto", "shorts"], fabric: FabricKind::Denim, seed: 45, is_denim: true, is_shorts_or_skirt: true, painter: paint_pants_denim_shorts },
        PantsSpec { id: "pantalon_formal_negro", label: "Pantalón pinzas grafito sastrería", tags: &["formal", "escuela", "mixto"], fabric: FabricKind::WoolSuit, seed: 46, is_denim: false, is_shorts_or_skirt: false, painter: paint_pants_formal_black },
        PantsSpec { id: "falda_cuadros_escuela", label: "Falda plisada tartán y mallas mate", tags: &["escuela", "fem", "mixto"], fabric: FabricKind::WoolSuit, seed: 47, is_denim: false, is_shorts_or_skirt: false, painter: paint_pants_school_skirt },
        PantsSpec { id: "falda_mezclilla_fem", label: "Minifalda mezclilla Y2K fleco fino", tags: &["ciudad", "verano", "fem", "mixto"], fabric: FabricKind::Denim, seed: 48, is_denim: true, is_shorts_or_skirt: true, painter: paint_pants_denim_skirt },
        PantsSpec { id: "joggers_gris", label: "Sweatpants ceniza jaspeados baggy", tags: &["ciudad", "verano", "mixto"], fabric: FabricKind::Fleece, seed: 49, is_denim: false, is_shorts_or_skirt: false, painter: paint_pants_gray_joggers },
        // --- 2 New Stylish Bottoms ---
        PantsSpec { id: "cargo_negro_street", label: "Cargo jeans negro lavado costura blanca", tags: &["ciudad", "mixto"], fabric: FabricKind::Denim, seed: 50, is_denim: true, is_shorts_or_skirt: false, painter: paint_pants_black_street_cargo },
        PantsSpec { id: "pantalon_beige_chino", label: "Chino arena relajado con cinturón café", tags: &["ciudad", "formal", "mixto"], fabric: FabricKind::TwillCargo, seed: 51, is_denim: false, is_shorts_or_skirt: false, painter: paint_pants_sand_chino },
    ]
}

pub fn render_shirt(spec: &ShirtSpec) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(W, H, Rgba([0, 0, 0, 0]));
    (spec.painter)(&mut img);
    shade_shirt_hd(&mut img, spec.fabric, spec.seed);
    bleed_panels_hd(&mut img);
    img
}

pub fn render_pants(spec: &PantsSpec) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(W, H, Rgba([0, 0, 0, 0]));
    (spec.painter)(&mut img);
    shade_pants_hd(&mut img, spec.fabric, spec.seed, spec.is_denim, spec.is_shorts_or_skirt);
    bleed_panels_hd(&mut img);
    img
}

// ============================================================================
// Core Color, Noise & Painterly Drawing Primitives (2x HD)
// ============================================================================

#[inline]
fn c(r: u8, g: u8, b: u8) -> Rgba<u8> { Rgba([r, g, b, 255]) }

#[inline]
fn shade(col: Rgba<u8>, f: f32) -> Rgba<u8> {
    Rgba([
        ((col[0] as f32 * f).clamp(0.0, 255.0)) as u8,
        ((col[1] as f32 * f).clamp(0.0, 255.0)) as u8,
        ((col[2] as f32 * f).clamp(0.0, 255.0)) as u8,
        col[3],
    ])
}

#[inline]
fn lerp_col(a: Rgba<u8>, b: Rgba<u8>, t: f32) -> Rgba<u8> {
    let t = t.clamp(0.0, 1.0);
    Rgba([
        (a[0] as f32 * (1.0 - t) + b[0] as f32 * t).round() as u8,
        (a[1] as f32 * (1.0 - t) + b[1] as f32 * t).round() as u8,
        (a[2] as f32 * (1.0 - t) + b[2] as f32 * t).round() as u8,
        255,
    ])
}

#[inline]
fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut n = (ix as u32).wrapping_mul(374761393)
        ^ (iy as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(1442695041);
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) & 0xffff) as f32 / 65535.0
}

#[inline]
fn vnoise(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c0 = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    (a + (b - a) * ux) + ((c0 + (d - c0) * ux) - (a + (b - a) * ux)) * uy
}

#[inline]
fn fbm(x: f32, y: f32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    for k in 0..4u32 {
        sum += amp * vnoise(x * freq, y * freq, seed.wrapping_add(k * 97));
        freq *= 2.03;
        amp *= 0.5;
    }
    sum
}

#[inline]
fn put_blend(img: &mut RgbaImage, x: i32, y: i32, col: Rgba<u8>, alpha: f32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 || alpha <= 0.002 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let p = img.get_pixel_mut(x as u32, y as u32);
    if p[3] < 8 {
        if a > 0.5 {
            *p = Rgba([col[0], col[1], col[2], (a * 255.0) as u8]);
        }
        return;
    }
    p[0] = (p[0] as f32 * (1.0 - a) + col[0] as f32 * a).round() as u8;
    p[1] = (p[1] as f32 * (1.0 - a) + col[1] as f32 * a).round() as u8;
    p[2] = (p[2] as f32 * (1.0 - a) + col[2] as f32 * a).round() as u8;
}

/// Applies painterly lighting modulation with warm-highlight / cool-shadow color shift.
#[inline]
fn light_pixel(img: &mut RgbaImage, x: u32, y: u32, lum: f32, sheen: f32, wash_desat: f32) {
    let p = img.get_pixel_mut(x, y);
    if p[3] < 12 {
        return;
    }
    let mut r = p[0] as f32;
    let mut g = p[1] as f32;
    let mut b = p[2] as f32;

    if wash_desat > 0.001 {
        let avg = (r + g + b) * 0.3333;
        let lift = wash_desat * 54.0;
        let t = (wash_desat * 0.42).clamp(0.0, 0.55);
        r = r * (1.0 - t) + (avg + lift) * t;
        g = g * (1.0 - t) + (avg + lift * 1.02) * t;
        b = b * (1.0 - t) + (avg + lift * 1.08) * t;
    }

    // Warm sunlit crests, subtly cool-rich crease valleys (never muddy grey!)
    let (wr, wg, wb) = if lum >= 1.0 {
        let hi = (lum - 1.0).min(0.45);
        (1.0 + hi * 1.04, 1.0 + hi * 1.00, 1.0 + hi * 0.92)
    } else {
        let sh = (1.0 - lum).min(0.65);
        (1.0 - sh * 1.06, 1.0 - sh * 1.01, 1.0 - sh * 0.90)
    };
    r = r * wr + sheen * 255.0;
    g = g * wg + sheen * 252.0;
    b = b * wb + sheen * 255.0;

    p[0] = r.clamp(0.0, 255.0) as u8;
    p[1] = g.clamp(0.0, 255.0) as u8;
    p[2] = b.clamp(0.0, 255.0) as u8;
}

fn fill_rect(img: &mut RgbaImage, r: (u32, u32, u32, u32), col: Rgba<u8>) {
    for y in r.1..(r.1 + r.3).min(img.height()) {
        for x in r.0..(r.0 + r.2).min(img.width()) {
            img.put_pixel(x, y, col);
        }
    }
}

fn fill_sub(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: u32, y0: u32, w: u32, h: u32, col: Rgba<u8>) {
    fill_rect(
        img,
        (r.0 + x0, r.1 + y0, w.min(r.2.saturating_sub(x0)), h.min(r.3.saturating_sub(y0))),
        col,
    );
}

fn shadow_sub(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: i32, y0: i32, w: i32, h: i32, blur: f32, strength: f32) {
    let pad = (blur * 2.2).ceil() as i32;
    let rx0 = (x0 - pad).max(0);
    let ry0 = (y0 - pad).max(0);
    let rx1 = (x0 + w + pad).min(r.2 as i32);
    let ry1 = (y0 + h + pad).min(r.3 as i32);
    for ly in ry0..ry1 {
        let dy = if ly < y0 { (y0 - ly) as f32 } else if ly >= y0 + h { (ly - (y0 + h - 1)) as f32 } else { 0.0 };
        for lx in rx0..rx1 {
            let dx = if lx < x0 { (x0 - lx) as f32 } else if lx >= x0 + w { (lx - (x0 + w - 1)) as f32 } else { 0.0 };
            let d = (dx * dx + dy * dy).sqrt();
            let fall = (-(d * d) / (2.0 * blur * blur + 1e-4)).exp();
            let s = 1.0 - strength * fall;
            if s < 0.996 {
                light_pixel(img, r.0 + lx as u32, r.1 + ly as u32, s, 0.0, 0.0);
            }
        }
    }
}

/// Crisp 2x dashed topstitching with subtle seam indentation & fabric pucker!
fn stitch_h(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: u32, y0: u32, len: u32, thread: Rgba<u8>) {
    let x1 = (x0 + len).min(r.2);
    for lx in x0..x1 {
        let px = (r.0 + lx) as i32;
        let py = (r.1 + y0) as i32;
        // Subtle seam groove shadow + micro pucker highlight
        if py > 0 { light_pixel(img, px as u32, (py - 1) as u32, 0.87, 0.0, 0.0); }
        let pucker = 0.045 * ((lx as f32 * 0.45).sin());
        if y0 + 2 < r.3 { light_pixel(img, px as u32, (py + 2) as u32, 1.02 + pucker, 0.0, 0.0); }
        if (lx % 7) < 4 {
            put_blend(img, px, py, thread, 0.88);
            put_blend(img, px, py + 1, shade(thread, 0.78), 0.55);
        }
    }
}

fn stitch_v(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: u32, y0: u32, len: u32, thread: Rgba<u8>) {
    let y1 = (y0 + len).min(r.3);
    for ly in y0..y1 {
        let px = (r.0 + x0) as i32;
        let py = (r.1 + ly) as i32;
        if x0 > 0 { light_pixel(img, (px - 1) as u32, py as u32, 0.87, 0.0, 0.0); }
        let pucker = 0.05 * ((ly as f32 * 0.42).sin());
        if x0 + 2 < r.2 { light_pixel(img, (px + 2) as u32, py as u32, 1.02 + pucker, 0.0, 0.0); }
        if (ly % 7) < 4 {
            put_blend(img, px, py, thread, 0.88);
            put_blend(img, px + 1, py, shade(thread, 0.78), 0.55);
        }
    }
}

/// 3D-lit knit ribbed waistband / cuff band (with subtle fabric gather right above it!).
fn draw_rib_band(img: &mut RgbaImage, r: (u32, u32, u32, u32), y0: u32, h: u32, base: Rgba<u8>, rib_step: u32) {
    shadow_sub(img, r, 0, y0 as i32 - 3, r.2 as i32, 4, 2.5, 0.24);
    for ly in y0..(y0 + h).min(r.3) {
        let v = (ly - y0) as f32 / h.max(1) as f32;
        let edge_ao = 1.0 - 0.16 * (1.0 - (v * PI).sin());
        for lx in 0..r.2 {
            let phase = (lx as f32 / rib_step as f32) * 2.0 * PI;
            let rib = 0.96 + 0.10 * phase.cos() + 0.04 * phase.sin();
            let col = shade(base, rib * edge_ao);
            img.put_pixel(r.0 + lx, r.1 + ly, col);
        }
    }
}

/// Sculpted 3D metallic / wood / pearl button or copper rivet with rim AO & specular glint!
fn draw_button(img: &mut RgbaImage, r: (u32, u32, u32, u32), cx: f32, cy: f32, rad: f32, col: Rgba<u8>) {
    let x0 = (cx - rad - 3.0).floor().max(0.0) as i32;
    let y0 = (cy - rad - 3.0).floor().max(0.0) as i32;
    let x1 = (cx + rad + 4.0).ceil().min(r.2 as f32) as i32;
    let y1 = (cy + rad + 4.0).ceil().min(r.3 as f32) as i32;
    for ly in y0..y1 {
        for lx in x0..x1 {
            // Soft cast shadow offset slightly down-right
            let sdx = lx as f32 - (cx + 1.2);
            let sdy = ly as f32 - (cy + 1.6);
            let sd = (sdx * sdx + sdy * sdy).sqrt();
            if sd < rad + 2.2 {
                let fall = (1.0 - (sd / (rad + 2.2)).powi(2)).max(0.0);
                light_pixel(img, r.0 + lx as u32, r.1 + ly as u32, 1.0 - 0.42 * fall, 0.0, 0.0);
            }
            let dx = (lx as f32 - cx) / rad;
            let dy = (ly as f32 - cy) / rad;
            let d2 = dx * dx + dy * dy;
            if d2 <= 1.0 {
                let nz = (1.0 - d2).sqrt();
                let ndl = (-0.42 * dx - 0.55 * dy + 0.72 * nz).max(0.18);
                let rim = if d2 > 0.66 { 0.78 } else { 1.0 };
                let spec = ((-((dx + 0.35).powi(2) + (dy + 0.38).powi(2)) * 9.0).exp()) * 0.55;
                let mut bc = shade(col, (0.55 + 0.65 * ndl) * rim);
                bc[0] = (bc[0] as f32 + spec * 255.0).min(255.0) as u8;
                bc[1] = (bc[1] as f32 + spec * 252.0).min(255.0) as u8;
                bc[2] = (bc[2] as f32 + spec * 248.0).min(255.0) as u8;
                put_blend(img, r.0 as i32 + lx, r.1 as i32 + ly, bc, ((1.0 - d2.sqrt()) * 4.5).clamp(0.0, 1.0));
            }
        }
    }
}

/// Sculpted vertical brushed metal zipper with fabric tape, interlocking teeth, slider & pull tab!
fn draw_zipper_v(img: &mut RgbaImage, r: (u32, u32, u32, u32), cx: u32, y0: u32, y1: u32, tape: Rgba<u8>, metal: Rgba<u8>, pull_y: u32) {
    let y1 = y1.min(r.3);
    shadow_sub(img, r, cx as i32 - 5, y0 as i32, 10, (y1 - y0) as i32, 3.0, 0.22);
    // Fabric tape on both sides
    fill_sub(img, r, cx.saturating_sub(5), y0, 10, y1 - y0, tape);
    fill_sub(img, r, cx.saturating_sub(2), y0, 4, y1 - y0, shade(tape, 0.45));
    // Interlocking metallic teeth
    for ly in y0..y1 {
        let tooth = (ly % 4) < 2;
        let side = ((ly / 2) % 2) as i32;
        if tooth {
            let tx = (r.0 + cx) as i32 - 2 + side;
            put_blend(img, tx, (r.1 + ly) as i32, metal, 0.92);
            put_blend(img, tx + 1, (r.1 + ly) as i32, shade(metal, 1.18), 0.85);
            put_blend(img, tx + 2, (r.1 + ly) as i32, shade(metal, 0.72), 0.75);
        }
    }
    // Slider + hanging brushed pull tab
    if pull_y >= y0 && pull_y + 16 < y1 {
        shadow_sub(img, r, cx as i32 - 4, pull_y as i32, 9, 18, 2.5, 0.35);
        fill_sub(img, r, cx.saturating_sub(4), pull_y, 8, 7, shade(metal, 1.12));
        fill_sub(img, r, cx.saturating_sub(3), pull_y + 7, 6, 10, metal);
        fill_sub(img, r, cx.saturating_sub(1), pull_y + 10, 2, 4, shade(tape, 0.45));
    }
}

/// Organic S-curved braided hoodie drawstrings with metal grommets, drop shadows & brushed aglets!
fn draw_hoodie_cords(img: &mut RgbaImage, r: (u32, u32, u32, u32), cord: Rgba<u8>, aglet: Rgba<u8>, len: u32) {
    for &side in &[-1.0_f32, 1.0] {
        let gx = 128.0 + side * 26.0;
        let gy = 20.0;
        draw_button(img, r, gx, gy, 4.2, shade(aglet, 0.82));
        // Dark grommet hole
        for dy in -2..=2i32 {
            for dx in -2..=2i32 {
                if dx * dx + dy * dy <= 4 {
                    put_blend(img, r.0 as i32 + gx as i32 + dx, r.1 as i32 + gy as i32 + dy, c(24, 26, 32), 0.9);
                }
            }
        }
        for step in 0..=len {
            let t = step as f32 / len.max(1) as f32;
            let x = gx + side * (5.0 * (t * 4.2).sin() + 4.0 * t * t);
            let y = gy + 2.0 + step as f32;
            // Drop shadow slightly down-right
            for dy in -3..=4i32 {
                for dx in -3..=4i32 {
                    let d = ((dx as f32 - 2.0).powi(2) + (dy as f32 - 2.0).powi(2)).sqrt();
                    if d < 4.5 {
                        let fall = (1.0 - d / 4.5).powi(2);
                        let px = (x.round() as i32 + dx).clamp(0, r.2 as i32 - 1) as u32;
                        let py = (y.round() as i32 + dy).clamp(0, r.3 as i32 - 1) as u32;
                        light_pixel(img, r.0 + px, r.1 + py, 1.0 - 0.24 * fall, 0.0, 0.0);
                    }
                }
            }
            let is_aglet = step + 13 >= len;
            let base = if is_aglet { aglet } else { cord };
            let braid = if is_aglet { 1.0 } else { 0.92 + 0.14 * ((step as f32 * 0.9).sin()) };
            for dx in -2..=2i32 {
                let edge = 1.0 - 0.22 * (dx as f32 / 2.2).powi(2);
                let px = (x.round() as i32 + dx).clamp(0, r.2 as i32 - 1);
                let py = (y.round() as i32).clamp(0, r.3 as i32 - 1);
                put_blend(img, r.0 as i32 + px, r.1 as i32 + py, shade(base, braid * edge), 0.96);
            }
        }
    }
}

/// Dainty catenary silver Y2K trouser/pocket chain draping cleanly across hip pocket!
fn draw_hip_chain(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: f32, y0: f32, x1: f32, y1: f32, sag: f32) {
    let steps = 46;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = x0 + (x1 - x0) * t;
        let y = y0 + (y1 - y0) * t + sag * 4.0 * t * (1.0 - t);
        // Cast shadow
        for dy in -1..=3i32 {
            for dx in -1..=3i32 {
                let px = (x as i32 + dx + 1).clamp(0, r.2 as i32 - 1) as u32;
                let py = (y as i32 + dy + 2).clamp(0, r.3 as i32 - 1) as u32;
                light_pixel(img, r.0 + px, r.1 + py, 0.80, 0.0, 0.0);
            }
        }
        let glint = if i % 3 == 0 { 1.25 } else if i % 3 == 1 { 0.92 } else { 0.72 };
        let col = shade(c(216, 222, 232), glint);
        for dy in -1..=1i32 {
            for dx in -1..=1i32 {
                if dx * dx + dy * dy <= 1 {
                    put_blend(img, r.0 as i32 + x as i32 + dx, r.1 as i32 + y as i32 + dy, col, 0.95);
                }
            }
        }
    }
}

/// Carves an organic curved crew / scoop neckline with ribbed collar band & soft inner shadow!
fn carve_crew_neck_hd(img: &mut RgbaImage, collar: Rgba<u8>, depth: f32) {
    let (fx, fy, fw, _) = TORSO_FRONT;
    let cx = fx as f32 + fw as f32 * 0.5;
    let cy = fy as f32;
    let rx = 46.0;
    let ry = depth;
    for y in fy..(fy + (ry * 1.45) as u32 + 12).min(fy + 100) {
        for x in (fx + 56)..(fx + fw - 56) {
            let dx = (x as f32 - cx) / rx;
            let dy = (y as f32 - cy) / ry;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 0.86 {
                img.put_pixel(x, y, Rgba([0, 0, 0, 0]));
            } else if d < 1.16 {
                let rib = 0.94 + 0.09 * ((dx.atan2(dy) * 32.0).sin());
                let bevel = 1.0 - 0.18 * ((d - 1.01) / 0.16).abs();
                img.put_pixel(x, y, shade(collar, rib * bevel));
            } else if d < 1.38 {
                let fall = 1.0 - (d - 1.16) / 0.22;
                light_pixel(img, x, y, 1.0 - 0.24 * fall * fall, 0.0, 0.0);
            }
        }
    }
    // Slight back-of-neck curve on TORSO_BACK too
    let (bx, by, bw, _) = TORSO_BACK;
    let bcx = bx as f32 + bw as f32 * 0.5;
    for y in by..(by + 28) {
        for x in (bx + 68)..(bx + bw - 68) {
            let dx = (x as f32 - bcx) / 42.0;
            let dy = (y as f32 - by as f32) / 14.0;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 0.82 {
                img.put_pixel(x, y, Rgba([0, 0, 0, 0]));
            } else if d < 1.16 {
                img.put_pixel(x, y, shade(collar, 0.94));
            } else if d < 1.40 {
                let fall = 1.0 - (d - 1.16) / 0.24;
                light_pixel(img, x, y, 1.0 - 0.18 * fall * fall, 0.0, 0.0);
            }
        }
    }
}

/// Paints full torso base + subtle side seams + hem ribbing/stitching.
fn paint_torso_base(img: &mut RgbaImage, base: Rgba<u8>, hem: Rgba<u8>, hem_h: u32, ribbed_hem: bool) {
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT, TORSO_UP, TORSO_DOWN] {
        fill_rect(img, face, base);
    }
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        if hem_h > 0 {
            if ribbed_hem {
                draw_rib_band(img, face, face.3 - hem_h, hem_h, hem, 6);
            } else {
                fill_sub(img, face, 0, face.3 - hem_h, face.2, hem_h, hem);
                stitch_h(img, face, 0, face.3 - hem_h + 2, face.2, shade(base, 0.72));
            }
        }
    }
}

fn paint_sleeves(img: &mut RgbaImage, base: Rgba<u8>, cuff: Rgba<u8>, len: u32, cuff_h: u32, ribbed: bool) {
    if len == 0 {
        return;
    }
    fill_rect(img, LIMB_R_TOP, base);
    fill_rect(img, LIMB_L_TOP, base);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        fill_sub(img, *face, 0, 0, face.2, len, base);
        if cuff_h > 0 && len > cuff_h {
            if ribbed {
                draw_rib_band(img, *face, len - cuff_h, cuff_h, cuff, 6);
            } else {
                fill_sub(img, *face, 0, len - cuff_h, face.2, cuff_h, cuff);
                stitch_h(img, *face, 0, len - cuff_h + 2, face.2, shade(base, 0.74));
            }
        }
    }
}

/// Sculpted folded back hood on `TORSO_BACK` with curved lip + deep cast shadow.
fn draw_back_hood(img: &mut RgbaImage, hood_col: Rgba<u8>) {
    let r = TORSO_BACK;
    for ly in 0..92u32 {
        for lx in 36..220u32 {
            let nx = (lx as f32 - 128.0) / 86.0;
            let curve_h = 74.0 * (1.0 - 0.34 * nx * nx);
            let y = ly as f32;
            if y < curve_h {
                let fold = 0.90 + 0.14 * ((nx * 3.5).cos() * (1.0 - y / 90.0))
                    - 0.12 * ((y / curve_h).powi(3));
                img.put_pixel(r.0 + lx, r.1 + ly, shade(hood_col, fold));
            } else if y < curve_h + 14.0 {
                let fall = 1.0 - (y - curve_h) / 14.0;
                light_pixel(img, r.0 + lx, r.1 + ly, 1.0 - 0.34 * fall * fall, 0.0, 0.0);
            }
        }
    }
    // Center hood seam
    stitch_v(img, r, 127, 0, 68, shade(hood_col, 0.72));
}

/// Draws folded pointed shirt/jacket collar lapels on top of TORSO_FRONT!
fn draw_folded_collar(img: &mut RgbaImage, collar: Rgba<u8>, stitch: Rgba<u8>, inner_half: f32) {
    let r = TORSO_FRONT;
    for &side in &[-1.0_f32, 1.0] {
        for ly in 0..56u32 {
            let t = ly as f32 / 56.0;
            let x_inner = 128.0 + side * (inner_half + t * 14.0);
            let x_outer = 128.0 + side * (inner_half + 42.0 - t * 24.0);
            let (xa, xb) = if x_inner < x_outer { (x_inner, x_outer) } else { (x_outer, x_inner) };
            for lx in (xa as i32 - 6).max(0)..=(xb as i32 + 6).min(255) {
                let xf = lx as f32;
                if xf >= xa && xf <= xb {
                    let u = (xf - xa) / (xb - xa).max(1.0);
                    let f = 1.04 - 0.14 * (1.0 - u) - 0.08 * t;
                    img.put_pixel(r.0 + lx as u32, r.1 + ly, shade(collar, f));
                } else {
                    let dist = if xf < xa { xa - xf } else { xf - xb };
                    let fall = (1.0 - dist / 6.0).max(0.0);
                    light_pixel(img, r.0 + lx as u32, r.1 + ly, 1.0 - 0.28 * fall * fall, 0.0, 0.0);
                }
            }
            if ly % 6 < 3 && ly < 48 {
                let sx = (x_outer - side * 4.0).clamp(0.0, 255.0) as i32;
                put_blend(img, r.0 as i32 + sx, (r.1 + ly) as i32, stitch, 0.85);
            }
        }
    }
}

/// Sculpted open jacket front over an inner tee/hoodie (with cast lapel shadows, seams & curved inner shading!).
fn draw_open_front(img: &mut RgbaImage, inner: Rgba<u8>, outer: Rgba<u8>, stitch: Rgba<u8>, half_w: u32, max_h: u32) {
    let r = TORSO_FRONT;
    let x0 = 128 - half_w;
    let x1 = 128 + half_w;
    // Inner tee/hoodie with soft vertical drape folds
    for ly in 0..max_h.min(r.3) {
        let v = ly as f32 / max_h.max(1) as f32;
        for lx in x0..x1 {
            let u = (lx - x0) as f32 / (2 * half_w) as f32;
            let edge_ao = 1.0 - 0.22 * ((-(u * 7.5).powi(2)).exp() + (-((1.0 - u) * 7.5).powi(2)).exp());
            let soft_drape = 1.0 + 0.05 * ((u * 9.0 + v * 4.0).sin()) * (1.0 - 0.5 * (u - 0.5).abs());
            img.put_pixel(r.0 + lx, r.1 + ly, shade(inner, edge_ao * soft_drape));
        }
    }
    // Crisp jacket placket edges with seam pucker + topstitching
    fill_sub(img, r, x0.saturating_sub(10), 0, 10, max_h, shade(outer, 0.88));
    fill_sub(img, r, x1, 0, 10, max_h, shade(outer, 0.88));
    stitch_v(img, r, x0.saturating_sub(12), 0, max_h, stitch);
    stitch_v(img, r, x1 + 11, 0, max_h, stitch);
}

// ============================================================================
// 20 High-Fashion 2x HD Shirts
// ============================================================================

/// 1. Breton Knit Striped Oversized Tee (warm oatmeal & muted navy, chest pocket, soft rib collar).
fn paint_shirt_striped_navy(img: &mut RgbaImage) {
    let cream = c(242, 236, 224);
    let navy = c(38, 56, 92);
    paint_torso_base(img, cream, shade(cream, 0.92), 14, false);
    paint_sleeves(img, cream, shade(cream, 0.92), 104, 12, false);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        for sy in (34..234).step_by(30) {
            fill_sub(img, face, 0, sy, face.2, 11, navy);
            fill_sub(img, face, 0, sy + 11, face.2, 2, shade(navy, 1.18));
        }
    }
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        for sy in (22..90).step_by(26) {
            fill_sub(img, *face, 0, sy, face.2, 9, navy);
        }
    }
    // Styled chest pocket on left breast with tiny woven tag
    shadow_sub(img, TORSO_FRONT, 162, 64, 48, 50, 4.0, 0.24);
    fill_sub(img, TORSO_FRONT, 162, 64, 48, 50, shade(cream, 0.96));
    for sy in (76..110).step_by(30) {
        fill_sub(img, TORSO_FRONT, 162, sy, 48, 11, navy);
    }
    stitch_h(img, TORSO_FRONT, 162, 68, 48, shade(navy, 0.85));
    stitch_v(img, TORSO_FRONT, 164, 66, 46, shade(navy, 0.85));
    stitch_v(img, TORSO_FRONT, 208, 66, 46, shade(navy, 0.85));
    fill_sub(img, TORSO_FRONT, 208, 76, 6, 12, c(198, 72, 64));
    carve_crew_neck_hd(img, navy, 32.0);
}

/// 2. Layered Skater Tee: Washed Crimson Short-Sleeve over Oatmeal Waffle-Knit Long-Sleeve!
fn paint_shirt_red_urban(img: &mut RgbaImage) {
    let crimson = c(164, 46, 54);
    let oat = c(236, 228, 214);
    let charc = c(44, 46, 56);
    paint_torso_base(img, crimson, shade(crimson, 0.86), 14, false);
    // Layered sleeves: oat thermal full sleeve (0..216) + crimson short-sleeve over top (0..108)!
    paint_sleeves(img, oat, shade(oat, 0.88), 214, 18, true);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        // Subtle waffle rib on thermal forearm
        for rx in (4..124).step_by(6) {
            fill_sub(img, *face, rx, 108, 2, 88, shade(oat, 0.93));
        }
        shadow_sub(img, *face, 0, 104, 128, 10, 4.0, 0.30);
        fill_sub(img, *face, 0, 0, 128, 106, crimson);
        stitch_h(img, *face, 0, 98, 128, shade(crimson, 0.72));
    }
    fill_rect(img, LIMB_R_TOP, crimson);
    fill_rect(img, LIMB_L_TOP, crimson);
    // Clean vintage streetwear twin chest stripes + geometric mountain badge
    fill_sub(img, TORSO_FRONT, 0, 88, 256, 22, oat);
    fill_sub(img, TORSO_FRONT, 0, 114, 256, 8, charc);
    fill_sub(img, TORSO_BACK, 0, 88, 256, 22, oat);
    fill_sub(img, TORSO_BACK, 0, 114, 256, 8, charc);
    // Small chest emblem
    fill_sub(img, TORSO_FRONT, 166, 52, 42, 24, charc);
    fill_sub(img, TORSO_FRONT, 170, 56, 34, 16, oat);
    fill_sub(img, TORSO_FRONT, 174, 60, 26, 8, crimson);
    carve_crew_neck_hd(img, oat, 32.0);
}

/// 3. Layered Ash-Grey Oversized Hoodie + Sleeveless Quilted Black Down Puffer Vest!
fn paint_shirt_gray_puffer_hoodie(img: &mut RgbaImage) {
    let ash = c(174, 178, 186);
    let ash_rib = c(138, 144, 154);
    let puffer = c(38, 42, 50);
    let cord = c(242, 240, 236);
    paint_torso_base(img, puffer, shade(puffer, 0.80), 14, false);
    paint_sleeves(img, ash, ash_rib, 214, 22, true);
    // Quilted horizontal down puffer baffles across torso front, back & sides!
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        let baffle_h = 46u32;
        for ly in 0..242u32 {
            let local = (ly % baffle_h) as f32 / baffle_h as f32;
            // Rounded puffy pillow profile: bright crest at 0.35, deep channel seam at 0 & 1
            let puff = (local * PI).sin();
            let grad = 0.62 + 0.56 * puff.powf(0.65) + 0.14 * ((1.0 - (local - 0.32).abs() * 3.0).max(0.0));
            let seam = if ly % baffle_h < 2 || ly % baffle_h >= baffle_h - 2 { 0.62 } else { 1.0 };
            for lx in 0..face.2 {
                let col = shade(puffer, grad * seam);
                img.put_pixel(face.0 + lx, face.1 + ly, col);
            }
        }
    }
    // Ash hoodie collar peeking out at neck + hood on back + center brushed silver zipper!
    fill_sub(img, TORSO_FRONT, 74, 0, 108, 34, ash);
    shadow_sub(img, TORSO_FRONT, 74, 30, 108, 8, 4.0, 0.32);
    draw_zipper_v(img, TORSO_FRONT, 128, 22, 246, c(28, 30, 36), c(208, 214, 224), 48);
    draw_hoodie_cords(img, TORSO_FRONT, cord, c(198, 204, 214), 76);
    // Side zip-pockets on vest
    for px in [28u32, 184u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 152, 44, 60, 4.0, 0.25);
        stitch_v(img, TORSO_FRONT, px + 6, 154, 54, c(88, 94, 106));
        stitch_v(img, TORSO_FRONT, px + 38, 154, 54, c(88, 94, 106));
    }
    draw_back_hood(img, ash);
}

/// 4. Heavyweight Boxy Forest-Emerald Streetwear Hoodie (double kangaroo pocket, curved braided cords, cuffs).
fn paint_shirt_green_hoodie(img: &mut RgbaImage) {
    let pine = c(44, 114, 78);
    let pine_rib = c(32, 86, 58);
    let cream = c(242, 236, 222);
    paint_torso_base(img, pine, pine_rib, 26, true);
    paint_sleeves(img, pine, pine_rib, 214, 24, true);
    // Layered hood collar fold
    shadow_sub(img, TORSO_FRONT, 72, 0, 112, 30, 5.0, 0.30);
    fill_sub(img, TORSO_FRONT, 78, 0, 100, 22, shade(pine, 0.88));
    // Sculpted trapezoidal kangaroo pocket with dark angled hand openings & double stitch!
    shadow_sub(img, TORSO_FRONT, 44, 154, 168, 74, 5.0, 0.28);
    for ly in 154..228u32 {
        let t = (ly - 154) as f32 / 74.0;
        let inset = ((1.0 - t) * 20.0) as u32;
        fill_sub(img, TORSO_FRONT, 44 + inset, ly, 168 - inset * 2, 1, shade(pine, 0.96 - 0.06 * t));
        // Dark pocket entry slit on both slanted edges
        if ly > 162 && ly < 220 {
            fill_sub(img, TORSO_FRONT, 44 + inset, ly, 4, 1, shade(pine, 0.52));
            fill_sub(img, TORSO_FRONT, 208 - inset, ly, 4, 1, shade(pine, 0.52));
        }
    }
    stitch_h(img, TORSO_FRONT, 64, 156, 128, shade(pine, 1.24));
    stitch_h(img, TORSO_FRONT, 46, 224, 164, shade(pine, 1.22));
    // Subtle minimalist cream chest stripe + micro emblem
    fill_sub(img, TORSO_FRONT, 166, 62, 42, 6, cream);
    fill_sub(img, TORSO_FRONT, 174, 72, 26, 4, shade(cream, 0.84));
    draw_hoodie_cords(img, TORSO_FRONT, cream, c(208, 212, 216), 86);
    draw_back_hood(img, shade(pine, 0.94));
}

/// 5. Vintage Burgundy & Cream Leather Streetwear Letterman Varsity Jacket over Grey Hoodie!
fn paint_shirt_varsity(img: &mut RgbaImage) {
    let burg = c(134, 34, 46);
    let cream = c(236, 228, 212);
    let navy = c(32, 40, 58);
    let hood_g = c(158, 162, 172);
    paint_torso_base(img, burg, navy, 28, true);
    paint_sleeves(img, cream, navy, 214, 26, true);
    // Double cream varsity knit stripes inside ribbed waistband & sleeve cuffs!
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 236, face.2, 5, cream);
        fill_sub(img, face, 0, 245, face.2, 4, cream);
    }
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        fill_sub(img, *face, 0, 196, face.2, 4, cream);
        fill_sub(img, *face, 0, 204, face.2, 4, cream);
    }
    // Snap button storm placket + brass/cream snaps
    shadow_sub(img, TORSO_FRONT, 120, 16, 16, 212, 3.0, 0.25);
    fill_sub(img, TORSO_FRONT, 121, 12, 14, 216, shade(burg, 0.88));
    stitch_v(img, TORSO_FRONT, 118, 12, 216, shade(burg, 0.72));
    stitch_v(img, TORSO_FRONT, 137, 12, 216, shade(burg, 0.72));
    for k in 0..5u32 {
        draw_button(img, TORSO_FRONT, 128.0, 42.0 + k as f32 * 40.0, 4.6, cream);
    }
    // Welt pockets with cream leather trim
    for &(px, dir) in &[(34i32, 1i32), (186i32, -1i32)] {
        for s in 0..38i32 {
            let x = px + s * dir;
            let y = 166 + (s / 2);
            fill_sub(img, TORSO_FRONT, x.clamp(4, 250) as u32, y as u32, 5, 6, cream);
            light_pixel(img, TORSO_FRONT.0 + x.clamp(4, 250) as u32, TORSO_FRONT.1 + (y + 6) as u32, 0.65, 0.0, 0.0);
        }
    }
    // Chenille varsity patch on left chest (clean layered shield + monogram)
    shadow_sub(img, TORSO_FRONT, 158, 52, 48, 58, 4.0, 0.30);
    fill_sub(img, TORSO_FRONT, 158, 52, 48, 58, cream);
    fill_sub(img, TORSO_FRONT, 163, 57, 38, 48, navy);
    fill_sub(img, TORSO_FRONT, 168, 62, 28, 38, burg);
    // Clean stylized "S" / varsity crest bar inside
    fill_sub(img, TORSO_FRONT, 173, 68, 18, 6, cream);
    fill_sub(img, TORSO_FRONT, 173, 78, 18, 6, cream);
    fill_sub(img, TORSO_FRONT, 173, 88, 18, 6, cream);
    fill_sub(img, TORSO_FRONT, 173, 72, 6, 8, cream);
    fill_sub(img, TORSO_FRONT, 185, 82, 6, 8, cream);
    // Grey inner hoodie peeking at collar + folded hood on back!
    fill_sub(img, TORSO_FRONT, 96, 0, 64, 26, hood_g);
    draw_back_hood(img, hood_g);
    carve_crew_neck_hd(img, navy, 26.0);
}

/// 6. Washed Vintage Indigo Sherpa-Collar Denim Trucker Jacket over Charcoal Graphic Tee!
fn paint_shirt_denim_jacket(img: &mut RgbaImage) {
    let denim = c(64, 96, 138);
    let sherpa = c(238, 232, 218);
    let tee = c(44, 48, 56);
    let stitch = c(208, 158, 86);
    let brass = c(204, 172, 98);
    paint_torso_base(img, denim, shade(denim, 0.84), 18, false);
    paint_sleeves(img, denim, shade(denim, 0.86), 212, 22, false);
    // Open front over washed charcoal tee with minimalist graphic
    draw_open_front(img, tee, denim, stitch, 42, 256);
    fill_sub(img, TORSO_FRONT, 102, 74, 52, 6, c(226, 222, 214));
    fill_sub(img, TORSO_FRONT, 110, 86, 36, 4, c(196, 152, 82));
    // Western V-yoke seams & vertical trucker princess seams
    stitch_h(img, TORSO_FRONT, 4, 56, 78, stitch);
    stitch_h(img, TORSO_FRONT, 174, 56, 78, stitch);
    stitch_h(img, TORSO_BACK, 0, 56, 256, stitch);
    stitch_v(img, TORSO_BACK, 62, 56, 182, stitch);
    stitch_v(img, TORSO_BACK, 194, 56, 182, stitch);
    // Chest flap pockets with brass buttons + cast shadows
    for px in [18u32, 188u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 60, 48, 52, 4.0, 0.28);
        fill_sub(img, TORSO_FRONT, px, 60, 48, 52, shade(denim, 0.94));
        shadow_sub(img, TORSO_FRONT, px as i32, 74, 48, 6, 3.0, 0.34);
        fill_sub(img, TORSO_FRONT, px, 60, 48, 17, shade(denim, 1.04));
        stitch_h(img, TORSO_FRONT, px + 2, 74, 44, stitch);
        stitch_h(img, TORSO_FRONT, px + 2, 109, 44, stitch);
        draw_button(img, TORSO_FRONT, px as f32 + 24.0, 70.0, 4.2, brass);
    }
    // Front brass buttons along open placket
    for k in 0..4u32 {
        draw_button(img, TORSO_FRONT, 79.0, 62.0 + k as f32 * 46.0, 4.2, brass);
    }
    // Cozy cream sherpa fleece collar!
    draw_folded_collar(img, sherpa, shade(sherpa, 0.85), 36.0);
    // Cuff buttons on sleeves
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        stitch_h(img, *face, 0, 192, 128, stitch);
        draw_button(img, *face, 64.0, 202.0, 4.0, brass);
    }
    carve_crew_neck_hd(img, shade(tee, 1.15), 26.0);
}

/// 7. Open Brushed-Flannel Overshirt (Warm Rust/Cream/Charcoal Heritage Tartan) over White Tee!
fn paint_shirt_plaid_overshirt(img: &mut RgbaImage) {
    let rust = c(148, 54, 46);
    let charc = c(44, 44, 52);
    let cream = c(232, 222, 204);
    let tee = c(242, 240, 234);
    paint_torso_base(img, rust, shade(rust, 0.88), 10, false);
    // Rolled-up 3/4 sleeves showing soft cuff fold!
    paint_sleeves(img, rust, shade(rust, 0.90), 156, 20, false);

    // Multi-thread woven brushed flannel pattern (soft interlaced yarns, NOT blocky MS-Paint checks!)
    let paint_tartan = |img: &mut RgbaImage, r: (u32, u32, u32, u32), max_h: u32| {
        for ly in 0..max_h.min(r.3) {
            for lx in 0..r.2 {
                let mx = lx % 44;
                let my = ly % 44;
                let mut base = rust;
                let dark_x = mx < 14;
                let dark_y = my < 14;
                let cream_x = mx == 28 || mx == 29;
                let cream_y = my == 28 || my == 29;
                let thin_x = mx == 6;
                let thin_y = my == 6;
                if dark_x && dark_y {
                    base = shade(charc, 0.82);
                } else if dark_x || dark_y {
                    // Woven twill interlacing between warp & weft
                    let weave = if ((lx + ly) % 4) < 2 { 0.62 } else { 0.42 };
                    base = lerp_col(rust, charc, weave);
                }
                if cream_x || cream_y {
                    base = lerp_col(base, cream, if cream_x && cream_y { 0.92 } else { 0.72 });
                } else if thin_x || thin_y {
                    base = lerp_col(base, c(198, 146, 78), 0.52);
                }
                img.put_pixel(r.0 + lx, r.1 + ly, base);
            }
        }
    };
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT, TORSO_UP] {
        paint_tartan(img, face, face.3);
    }
    paint_tartan(img, LIMB_R_TOP, 128);
    paint_tartan(img, LIMB_L_TOP, 128);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        paint_tartan(img, *face, 156);
        // Rolled sleeve cuff fold shadow
        shadow_sub(img, *face, 0, 132, 128, 6, 3.0, 0.30);
        stitch_h(img, *face, 0, 136, 128, shade(charc, 0.8));
    }
    // Worn OPEN over clean shaded white tee!
    draw_open_front(img, tee, charc, shade(charc, 0.85), 44, 256);
    // Subtle folded collar + chest pockets
    draw_folded_collar(img, shade(rust, 0.92), shade(charc, 0.8), 38.0);
    for px in [18u32, 190u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 64, 46, 48, 4.0, 0.25);
        stitch_h(img, TORSO_FRONT, px, 78, 46, shade(cream, 0.85));
        draw_button(img, TORSO_FRONT, px as f32 + 23.0, 72.0, 3.8, c(54, 46, 42));
    }
    carve_crew_neck_hd(img, shade(tee, 0.90), 28.0);
}

/// 8. Modern Anime-Preppy Navy Blazer + Cream Cable-Knit Vest + Crisp White Shirt & Striped Tie!
fn paint_shirt_school_blazer(img: &mut RgbaImage) {
    let navy = c(34, 44, 68);
    let vest = c(232, 224, 206);
    let white = c(248, 248, 250);
    let tie = c(138, 38, 48);
    let gold = c(212, 174, 82);
    paint_torso_base(img, navy, shade(navy, 0.84), 12, false);
    paint_sleeves(img, navy, shade(navy, 0.84), 214, 18, false);
    // Deep V opening revealing cream cable-knit sweater vest + white collared shirt!
    for ly in 0..176u32 {
        let half = (((176 - ly) as f32 / 176.0) * 56.0).max(4.0) as u32;
        fill_sub(img, TORSO_FRONT, 128 - half, ly, half * 2, 1, vest);
        // Sculpted blazer lapel highlight along V edge
        let lap = 16u32.min(half + 10);
        fill_sub(img, TORSO_FRONT, (128 - half).saturating_sub(lap), ly, lap, 1, shade(navy, 1.14));
        fill_sub(img, TORSO_FRONT, 128 + half, ly, lap, 1, shade(navy, 1.14));
    }
    // White shirt triangle inside vest
    for ly in 0..92u32 {
        let half = (((92 - ly) as f32 / 92.0) * 34.0).max(2.0) as u32;
        fill_sub(img, TORSO_FRONT, 128 - half, ly, half * 2, 1, white);
    }
    // Vest V-neck navy trim
    for ly in 0..94u32 {
        let half = (((94 - ly) as f32 / 94.0) * 36.0) as u32;
        fill_sub(img, TORSO_FRONT, 128 - half - 4, ly, 4, 2, navy);
        fill_sub(img, TORSO_FRONT, 128 + half, ly, 4, 2, navy);
    }
    // Crisp striped tie with drop shadow
    shadow_sub(img, TORSO_FRONT, 120, 14, 16, 108, 3.0, 0.25);
    fill_sub(img, TORSO_FRONT, 121, 14, 14, 106, tie);
    for s in (28..112).step_by(20) {
        fill_sub(img, TORSO_FRONT, 121, s, 14, 4, gold);
    }
    draw_button(img, TORSO_FRONT, 128.0, 186.0, 5.2, gold);
    draw_button(img, TORSO_FRONT, 128.0, 222.0, 5.2, gold);
    // Embroidered crest
    shadow_sub(img, TORSO_FRONT, 174, 76, 30, 34, 3.0, 0.26);
    fill_sub(img, TORSO_FRONT, 174, 76, 30, 34, gold);
    fill_sub(img, TORSO_FRONT, 178, 80, 22, 26, tie);
    fill_sub(img, TORSO_FRONT, 186, 86, 6, 14, gold);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        draw_button(img, *face, 64.0, 200.0, 3.6, gold);
    }
}

/// 9. Warm Ochre-Gold Knit Resort Polo (Open Ribbed Camp Collar + Cream Trim).
fn paint_shirt_yellow_polo(img: &mut RgbaImage) {
    let ochre = c(208, 158, 62);
    let cream = c(244, 238, 224);
    let espresso = c(74, 54, 40);
    paint_torso_base(img, ochre, shade(ochre, 0.86), 18, true);
    paint_sleeves(img, ochre, cream, 102, 12, true);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        fill_sub(img, *face, 0, 96, 128, 4, espresso);
    }
    // Open camp polo collar + placket
    fill_sub(img, TORSO_FRONT, 114, 18, 28, 70, shade(ochre, 0.90));
    shadow_sub(img, TORSO_FRONT, 114, 18, 28, 70, 3.0, 0.20);
    fill_sub(img, TORSO_FRONT, 120, 18, 16, 48, cream);
    draw_folded_collar(img, cream, shade(ochre, 0.78), 16.0);
    draw_button(img, TORSO_FRONT, 128.0, 44.0, 4.0, espresso);
    draw_button(img, TORSO_FRONT, 128.0, 68.0, 4.0, espresso);
    // Subtle chest piping detail
    fill_sub(img, TORSO_FRONT, 174, 62, 24, 6, espresso);
    fill_sub(img, TORSO_FRONT, 174, 70, 16, 4, cream);
    carve_crew_neck_hd(img, espresso, 26.0);
}

/// 10. Vintage Street-Mesh Basketball Jersey (#7) Layered Over Crisp White Short-Sleeve Tee!
fn paint_shirt_sport_jersey(img: &mut RgbaImage) {
    let cobalt = c(44, 88, 164);
    let cream = c(244, 240, 232);
    let gold = c(232, 184, 64);
    let tee = c(246, 246, 248);
    paint_torso_base(img, cobalt, shade(cobalt, 0.86), 14, false);
    // Layered clean white short-sleeve tee underneath (looks SO much more modern than bare blocky shoulders!)
    paint_sleeves(img, tee, shade(tee, 0.92), 96, 10, false);
    // Side athletic panels with gold piping
    for face in [TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 36, 0, 56, 256, cream);
        fill_sub(img, face, 30, 0, 6, 256, gold);
        fill_sub(img, face, 92, 0, 6, 256, gold);
    }
    // Crisp shadowed "#7" varsity numeral on front & back
    for face in [TORSO_FRONT, TORSO_BACK] {
        shadow_sub(img, face, 86, 70, 86, 118, 4.0, 0.25);
        fill_sub(img, face, 86, 68, 86, 20, cream);
        fill_sub(img, face, 84, 66, 90, 4, gold);
        for k in 0..96u32 {
            let x = 148u32.saturating_sub(k / 2);
            fill_sub(img, face, x, 88 + k, 22, 3, cream);
            fill_sub(img, face, x.saturating_sub(3), 88 + k, 3, 3, gold);
        }
    }
    carve_crew_neck_hd(img, gold, 36.0);
}

/// 11. Dusty-Rose Chunky Knit Cardigan over Ribbed Cream Camisole + Pearl Buttons!
fn paint_shirt_pink_cardigan(img: &mut RgbaImage) {
    let rose = c(206, 134, 152);
    let rose_rib = c(174, 106, 124);
    let cream = c(248, 244, 238);
    let pearl = c(252, 249, 246);
    paint_torso_base(img, rose, rose_rib, 22, true);
    paint_sleeves(img, rose, rose_rib, 208, 22, true);
    // Open soft V cardigan front revealing ribbed cream top
    for ly in 0..256u32 {
        let half = if ly < 110 { 34 + ly * 12 / 110 } else { 46 };
        fill_sub(img, TORSO_FRONT, 128 - half, ly, half * 2, 1, cream);
        // Cast shadow from cardigan edge onto cream inner top
        shadow_sub(img, TORSO_FRONT, (128 - half) as i32, ly as i32, 6, 1, 2.2, 0.22);
        shadow_sub(img, TORSO_FRONT, (128 + half - 6) as i32, ly as i32, 6, 1, 2.2, 0.22);
        // Knitted placket border
        fill_sub(img, TORSO_FRONT, 128 - half - 10, ly, 10, 1, rose_rib);
        fill_sub(img, TORSO_FRONT, 128 + half, ly, 10, 1, rose_rib);
    }
    // Fine vertical rib texture on inner camisole
    for rx in (86..170).step_by(6) {
        fill_sub(img, TORSO_FRONT, rx, 26, 2, 226, shade(cream, 0.92));
    }
    // Pearl buttons along left knit placket
    for k in 0..4u32 {
        draw_button(img, TORSO_FRONT, 77.0, 108.0 + k as f32 * 36.0, 4.4, pearl);
    }
    // Cozy ribbed patch pockets with drop shadows
    for px in [16u32, 192u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 158, 48, 56, 4.0, 0.24);
        fill_sub(img, TORSO_FRONT, px, 158, 48, 56, shade(rose, 0.94));
        draw_rib_band(img, TORSO_FRONT, 158, 10, rose_rib, 5);
    }
    carve_crew_neck_hd(img, shade(cream, 0.92), 34.0);
}

/// 12. Matte Espresso-Black Oversized Leather Moto Jacket over Washed Cream Tee + Silver Chain!
fn paint_shirt_leather_jacket(img: &mut RgbaImage) {
    let leather = c(34, 36, 44);
    let sheen = c(56, 60, 72);
    let silver = c(212, 218, 228);
    let tee = c(242, 238, 230);
    paint_torso_base(img, leather, c(24, 26, 32), 18, false);
    paint_sleeves(img, leather, c(24, 26, 32), 214, 20, false);
    // Open front over washed cream graphic tee
    draw_open_front(img, tee, leather, c(68, 72, 84), 42, 256);
    // Layered minimalist dark charcoal streetwear bar on inner tee
    fill_sub(img, TORSO_FRONT, 100, 74, 56, 10, c(40, 44, 54));
    fill_sub(img, TORSO_FRONT, 110, 90, 36, 5, c(178, 58, 62));
    // Sculpted asymmetrical biker lapels with silver snaps + cast shadows
    for ly in 0..108u32 {
        let w = ((108 - ly) / 3 + 12).min(46);
        shadow_sub(img, TORSO_FRONT, (86 - w) as i32 - 3, ly as i32, w as i32 + 6, 2, 3.0, 0.25);
        fill_sub(img, TORSO_FRONT, 86u32.saturating_sub(w), ly, w, 1, sheen);
        fill_sub(img, TORSO_FRONT, 170, ly, w, 1, sheen);
    }
    draw_button(img, TORSO_FRONT, 54.0, 26.0, 4.2, silver);
    draw_button(img, TORSO_FRONT, 202.0, 26.0, 4.2, silver);
    // Brushed metallic vertical front zips
    draw_zipper_v(img, TORSO_FRONT, 84, 2, 248, c(22, 24, 30), silver, 130);
    draw_zipper_v(img, TORSO_FRONT, 172, 2, 248, c(22, 24, 30), silver, 130);
    // Dainty silver pendant chain over the cream tee collar!
    draw_hip_chain(img, TORSO_FRONT, 98.0, 24.0, 158.0, 24.0, 26.0);
    // Sleeve cuff zippers
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        draw_zipper_v(img, *face, 64, 166, 206, c(22, 24, 30), silver, 172);
    }
    carve_crew_neck_hd(img, shade(tee, 0.90), 28.0);
}

/// 13. Cozy Chunky Cable-Knit Cream Cardigan over Collared Sage-Cream Shirt (Tía Chela signature!).
fn paint_shirt_cream_sweater(img: &mut RgbaImage) {
    let cream = c(236, 226, 208);
    let oat = c(210, 194, 172);
    let sage = c(146, 164, 144);
    let wood = c(116, 78, 52);
    paint_torso_base(img, cream, oat, 24, true);
    paint_sleeves(img, cream, oat, 210, 24, true);
    // Center ribbed button placket with warm wood buttons
    shadow_sub(img, TORSO_FRONT, 118, 48, 20, 184, 3.0, 0.18);
    fill_sub(img, TORSO_FRONT, 119, 48, 18, 184, oat);
    for k in 0..4u32 {
        draw_button(img, TORSO_FRONT, 128.0, 74.0 + k as f32 * 40.0, 5.2, wood);
    }
    // Cozy sage collared shirt peeking gracefully at the V neckline!
    for ly in 0..56u32 {
        let half = (((56 - ly) as f32 / 56.0) * 44.0).max(4.0) as u32;
        fill_sub(img, TORSO_FRONT, 128 - half, ly, half * 2, 1, sage);
    }
    draw_folded_collar(img, shade(sage, 1.08), shade(sage, 0.78), 14.0);
    // Mocha accent trim stripe on ribbed hem
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 232, face.2, 5, wood);
    }
    carve_crew_neck_hd(img, shade(sage, 0.85), 24.0);
}

/// 14. Oversized Cream Cropped Zip-Hoodie (Nela signature! Ends cleanly at y=150 revealing bare curved waist!).
fn paint_shirt_crop_hoodie_cream(img: &mut RgbaImage) {
    let cream = c(242, 234, 220);
    let rib = c(216, 204, 188);
    let silver = c(206, 212, 222);
    let mocha = c(96, 82, 70);
    let crop_h = 152u32;
    fill_rect(img, TORSO_UP, cream);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 0, face.2, crop_h, cream);
        draw_rib_band(img, face, crop_h - 20, 20, rib, 6);
    }
    paint_sleeves(img, cream, rib, 210, 24, true);
    // Subtle brushed silver center zipper (slightly unzipped at top showing soft ribbed collar!)
    draw_zipper_v(img, TORSO_FRONT, 128, 30, crop_h - 2, shade(rib, 0.88), silver, 46);
    // Cropped mini pocket welts on both sides of zipper
    for px in [30u32, 180u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 92, 46, 38, 4.0, 0.20);
        fill_sub(img, TORSO_FRONT, px, 92, 46, 38, shade(cream, 0.96));
        stitch_h(img, TORSO_FRONT, px + 2, 94, 42, shade(rib, 0.82));
    }
    draw_hoodie_cords(img, TORSO_FRONT, mocha, silver, 62);
    draw_back_hood(img, shade(cream, 0.94));
    carve_crew_neck_hd(img, rib, 28.0);
}

/// 15. Washed Charcoal Y2K Cropped Baby-Tee (ends cleanly at y=148 revealing bare curved waist!).
fn paint_shirt_crop_tee_black(img: &mut RgbaImage) {
    let charc = c(40, 42, 50);
    let cream = c(242, 236, 226);
    let blush = c(218, 114, 128);
    let crop_h = 148u32;
    fill_rect(img, TORSO_UP, charc);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 0, face.2, crop_h, charc);
        fill_sub(img, face, 0, crop_h - 12, face.2, 12, shade(charc, 0.84));
        stitch_h(img, face, 0, crop_h - 12, face.2, shade(charc, 1.38));
    }
    // Boxy short sleeves with contrast cream ringer cuffs!
    paint_sleeves(img, charc, cream, 98, 11, true);
    // Clean Y2K minimalist streetwear chest motif (soft off-white & blush twin bars + star dot)
    fill_sub(img, TORSO_FRONT, 54, 62, 148, 12, cream);
    fill_sub(img, TORSO_FRONT, 78, 80, 100, 7, blush);
    draw_button(img, TORSO_FRONT, 128.0, 106.0, 5.5, cream);
    // Contrast ringer collar
    carve_crew_neck_hd(img, cream, 30.0);
}

/// 16. Cropped Vintage Blue Denim Jacket over Ribbed White Crop Tank (ends at y=154, bare curved waist below!).
fn paint_shirt_crop_denim(img: &mut RgbaImage) {
    let denim = c(86, 126, 174);
    let stitch = c(218, 172, 98);
    let white = c(246, 244, 240);
    let brass = c(210, 176, 96);
    let crop_h = 154u32;
    fill_rect(img, TORSO_UP, denim);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 0, face.2, crop_h, denim);
        fill_sub(img, face, 0, crop_h - 16, face.2, 16, shade(denim, 0.86));
        stitch_h(img, face, 0, crop_h - 16, face.2, stitch);
    }
    draw_open_front(img, white, denim, stitch, 42, crop_h - 8);
    // Ribbed texture on inner white crop top
    for rx in (88..168).step_by(6) {
        fill_sub(img, TORSO_FRONT, rx, 24, 2, crop_h - 34, shade(white, 0.92));
    }
    // Chest pockets with brass buttons + folded denim collar!
    for px in [18u32, 188u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 54, 48, 46, 4.0, 0.26);
        fill_sub(img, TORSO_FRONT, px, 54, 48, 46, shade(denim, 0.95));
        fill_sub(img, TORSO_FRONT, px, 54, 48, 15, shade(denim, 1.05));
        stitch_h(img, TORSO_FRONT, px + 2, 68, 44, stitch);
        draw_button(img, TORSO_FRONT, px as f32 + 24.0, 64.0, 4.0, brass);
    }
    draw_folded_collar(img, shade(denim, 1.04), stitch, 36.0);
    paint_sleeves(img, denim, shade(denim, 0.86), 202, 20, false);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        stitch_h(img, *face, 0, 182, 128, stitch);
    }
    carve_crew_neck_hd(img, shade(white, 0.90), 28.0);
}

/// 17. NEW: Oversized Vintage Navy & Oatmeal Chunky Knit Striped Sweater (Beto & Betito signature!).
fn paint_shirt_vintage_striped_knit(img: &mut RgbaImage) {
    let oat = c(236, 228, 212);
    let navy = c(38, 52, 82);
    let rust_accent = c(164, 72, 56);
    paint_torso_base(img, oat, navy, 24, true);
    paint_sleeves(img, oat, navy, 214, 24, true);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        for sy in (30..226).step_by(36) {
            fill_sub(img, face, 0, sy, face.2, 16, navy);
            if sy == 102 {
                fill_sub(img, face, 0, sy + 18, face.2, 4, rust_accent);
            }
        }
    }
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        for sy in (26..184).step_by(34) {
            fill_sub(img, *face, 0, sy, face.2, 14, navy);
        }
    }
    // Cozy ribbed mock-neck collar
    carve_crew_neck_hd(img, navy, 30.0);
}

/// 18. NEW: Sage-Olive Flight Bomber Jacket over Cream Hoodie (modern streetwear silhouette!).
fn paint_shirt_olive_bomber(img: &mut RgbaImage) {
    let sage = c(84, 98, 74);
    let sage_rib = c(58, 68, 52);
    let cream = c(242, 236, 224);
    let orange = c(212, 92, 44);
    let silver = c(208, 214, 224);
    paint_torso_base(img, sage, sage_rib, 26, true);
    paint_sleeves(img, sage, sage_rib, 214, 26, true);
    // Open over cozy cream hoodie with subtle burnt-orange inner bomber lining peek!
    draw_open_front(img, cream, sage, shade(sage, 0.72), 38, 232);
    fill_sub(img, TORSO_FRONT, 86, 0, 5, 232, orange);
    fill_sub(img, TORSO_FRONT, 165, 0, 5, 232, orange);
    draw_zipper_v(img, TORSO_FRONT, 82, 4, 232, sage_rib, silver, 140);
    // Angled bomber flap pockets
    for px in [18u32, 186u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 144, 48, 54, 4.0, 0.25);
        fill_sub(img, TORSO_FRONT, px, 144, 48, 16, shade(sage, 0.90));
        draw_button(img, TORSO_FRONT, px as f32 + 24.0, 152.0, 4.0, silver);
    }
    // Signature flight-sleeve utility zip pocket + red "REMOVE" streamer tag on left outer sleeve!
    let l_out = LIMB_L_FACES[3];
    shadow_sub(img, l_out, 36, 48, 54, 62, 4.0, 0.26);
    fill_sub(img, l_out, 36, 48, 54, 62, shade(sage, 0.92));
    draw_zipper_v(img, l_out, 44, 52, 104, sage_rib, silver, 74);
    fill_sub(img, l_out, 38, 80, 12, 34, orange);
    draw_hoodie_cords(img, TORSO_FRONT, shade(cream, 0.86), silver, 72);
    draw_back_hood(img, cream);
}

/// 19. NEW: Warm Camel Corduroy Overshirt over Soft Ribbed Cream Turtleneck (warm editorial look!).
fn paint_shirt_camel_corduroy(img: &mut RgbaImage) {
    let camel = c(174, 134, 92);
    let stitch = c(128, 92, 58);
    let cream = c(244, 238, 226);
    let tort = c(74, 48, 32);
    paint_torso_base(img, camel, shade(camel, 0.88), 14, false);
    paint_sleeves(img, camel, shade(camel, 0.86), 212, 22, false);
    // Open camel corduroy overshirt over warm ribbed cream turtleneck
    draw_open_front(img, cream, camel, stitch, 40, 256);
    for rx in (92..164).step_by(6) {
        fill_sub(img, TORSO_FRONT, rx, 0, 2, 254, shade(cream, 0.92));
    }
    // Tortoiseshell buttons & chest patch pockets
    for k in 0..4u32 {
        draw_button(img, TORSO_FRONT, 83.0, 62.0 + k as f32 * 46.0, 4.4, tort);
    }
    for px in [18u32, 188u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 62, 48, 52, 4.0, 0.25);
        fill_sub(img, TORSO_FRONT, px, 62, 48, 52, shade(camel, 0.94));
        fill_sub(img, TORSO_FRONT, px, 62, 48, 16, shade(camel, 1.04));
        stitch_h(img, TORSO_FRONT, px + 2, 76, 44, stitch);
        draw_button(img, TORSO_FRONT, px as f32 + 24.0, 71.0, 3.8, tort);
    }
    draw_folded_collar(img, shade(camel, 1.05), stitch, 36.0);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        stitch_h(img, *face, 0, 190, 128, stitch);
        draw_button(img, *face, 64.0, 200.0, 3.8, tort);
    }
    carve_crew_neck_hd(img, shade(cream, 0.90), 22.0);
}

/// 20. NEW: Washed Graphite Streetwear Zip-Hoodie with Emerald Contrast Stitching & Layered White Hem Tee!
fn paint_shirt_graphite_zip_hoodie(img: &mut RgbaImage) {
    let graph = c(46, 50, 58);
    let rib = c(34, 38, 44);
    let emerald = c(64, 178, 118);
    let silver = c(212, 218, 228);
    let white = c(244, 244, 242);
    paint_torso_base(img, graph, rib, 24, true);
    // Layered crisp white tee peeking 14px cleanly below the ribbed hoodie hem!
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        shadow_sub(img, face, 0, 238, face.2 as i32, 6, 3.0, 0.30);
        fill_sub(img, face, 0, 242, face.2, 14, white);
    }
    paint_sleeves(img, graph, rib, 214, 24, true);
    // Emerald contrast architectural seam lines on chest & sleeves
    stitch_v(img, TORSO_FRONT, 66, 0, 222, emerald);
    stitch_v(img, TORSO_FRONT, 190, 0, 222, emerald);
    stitch_h(img, TORSO_FRONT, 4, 88, 62, emerald);
    stitch_h(img, TORSO_FRONT, 190, 88, 62, emerald);
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        stitch_h(img, *face, 0, 188, 128, emerald);
    }
    // Split kangaroo pockets + metallic zipper + braided drawstrings!
    for px in [24u32, 152u32] {
        shadow_sub(img, TORSO_FRONT, px as i32, 152, 78, 64, 4.0, 0.28);
        fill_sub(img, TORSO_FRONT, px, 152, 78, 64, shade(graph, 0.94));
        stitch_h(img, TORSO_FRONT, px + 2, 154, 74, emerald);
    }
    draw_zipper_v(img, TORSO_FRONT, 128, 22, 236, rib, silver, 44);
    draw_hoodie_cords(img, TORSO_FRONT, c(226, 230, 234), emerald, 80);
    draw_back_hood(img, shade(graph, 0.92));
}

// ============================================================================
// 11 High-Fashion 2x HD Shoeless Pants, Cargos, Chinos, Joggers, Shorts & Skirts
// ============================================================================

fn paint_waistband_hd(img: &mut RgbaImage, pant: Rgba<u8>, belt: Rgba<u8>, buckle: Rgba<u8>, stitch: Rgba<u8>) {
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 202, face.2, 54, pant);
        shadow_sub(img, face, 0, 220, face.2 as i32, 8, 3.0, 0.30);
        fill_sub(img, face, 0, 204, face.2, 20, belt);
        // Leather belt highlight line
        fill_sub(img, face, 0, 207, face.2, 3, shade(belt, 1.24));
        stitch_h(img, face, 0, 226, face.2, stitch);
        // Belt loops with cast shadows
        for lx in [28u32, face.2.saturating_sub(42)] {
            shadow_sub(img, face, lx as i32, 201, 12, 26, 2.5, 0.30);
            fill_sub(img, face, lx, 201, 11, 25, shade(pant, 0.92));
            stitch_v(img, face, lx + 2, 202, 23, stitch);
        }
    }
    fill_rect(img, TORSO_DOWN, pant);
    // Sculpted metallic belt buckle + prong
    shadow_sub(img, TORSO_FRONT, 108, 200, 40, 26, 3.0, 0.36);
    fill_sub(img, TORSO_FRONT, 108, 201, 40, 24, buckle);
    fill_sub(img, TORSO_FRONT, 114, 206, 28, 14, belt);
    fill_sub(img, TORSO_FRONT, 126, 206, 4, 14, shade(buckle, 1.15));
    // Curved denim fly J-stitch
    stitch_v(img, TORSO_FRONT, 126, 228, 26, stitch);
    stitch_v(img, TORSO_FRONT, 134, 228, 22, stitch);
}

/// Draws realistic curved front jeans pockets + copper rivets + stitched back pockets!
fn draw_jeans_pockets(img: &mut RgbaImage, denim: Rgba<u8>, stitch: Rgba<u8>, rivet: Rgba<u8>, hip_chain: bool) {
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        let is_front = idx % 4 == 0;
        let is_back = idx % 4 == 1;
        let is_right_leg = idx < 4;
        if is_front {
            // Curved diagonal scoop front pocket on the outer hip side
            for step in 0..76u32 {
                let t = step as f32 / 76.0;
                let lx = if is_right_leg { 4 + step } else { 123 - step };
                let ly = (42.0 * (1.0 - t * t)).round() as u32 + 4;
                if ly < 64 {
                    fill_sub(img, *face, lx, ly, 2, 3, shade(denim, 0.52));
                    if step % 6 < 4 {
                        put_blend(img, (face.0 + lx) as i32, (face.1 + ly + 4) as i32, stitch, 0.90);
                    }
                }
            }
            // Copper rivets at pocket corners
            let rx = if is_right_leg { 78.0 } else { 50.0 };
            draw_button(img, *face, rx, 10.0, 3.6, rivet);
            if hip_chain && is_right_leg {
                draw_hip_chain(img, *face, 6.0, 14.0, 92.0, 12.0, 44.0);
            }
        } else if is_back {
            // Classic pentagonal stitched back pocket with decorative arcuates + cast shadow
            shadow_sub(img, *face, 26, 20, 76, 62, 4.0, 0.28);
            fill_sub(img, *face, 26, 20, 76, 54, shade(denim, 0.93));
            for dy in 0..10u32 {
                let inset = dy * 3;
                fill_sub(img, *face, 26 + inset, 74 + dy, 76 - inset * 2, 1, shade(denim, 0.91));
            }
            stitch_h(img, *face, 28, 24, 72, stitch);
            stitch_v(img, *face, 28, 22, 52, stitch);
            stitch_v(img, *face, 99, 22, 52, stitch);
            // Subtle curved V-stitch detail across back pocket
            for s in 0..34u32 {
                let y = 44 + (s / 3);
                if s % 5 < 3 {
                    put_blend(img, (face.0 + 30 + s) as i32, (face.1 + y) as i32, stitch, 0.78);
                    put_blend(img, (face.0 + 98 - s) as i32, (face.1 + y) as i32, stitch, 0.78);
                }
            }
        }
        // Clean shoeless stitched bottom cuff hem (full-length!)
        shadow_sub(img, *face, 0, 236, 128, 5, 2.5, 0.26);
        fill_sub(img, *face, 0, 240, 128, 16, shade(denim, 0.86));
        stitch_h(img, *face, 0, 242, 128, stitch);
    }
}

/// 1. Vintage Light-Medium Washed Baggy Jeans (Nela & stylish crowd — shoeless!).
fn paint_pants_classic_jeans(img: &mut RgbaImage) {
    let denim = c(74, 114, 164);
    let stitch = c(212, 166, 94);
    let belt = c(96, 62, 38);
    let buckle = c(214, 182, 98);
    paint_waistband_hd(img, denim, belt, buckle, stitch);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(denim, 0.86));
    }
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        fill_rect(img, *face, denim);
        // Subtle outer side seam stitch
        stitch_v(img, *face, 4, 0, 240, stitch);
    }
    draw_jeans_pockets(img, denim, stitch, c(206, 144, 76), false);
}

/// 2. Washed Charcoal-Indigo Baggy Streetwear Jeans with Silver Hip Chain (ISCO signature — shoeless!).
fn paint_pants_dark_jeans(img: &mut RgbaImage) {
    let dark = c(48, 56, 72);
    let stitch = c(146, 158, 176);
    let belt = c(28, 30, 36);
    let buckle = c(210, 216, 226);
    paint_waistband_hd(img, dark, belt, buckle, stitch);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(dark, 0.84));
    }
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        fill_rect(img, *face, dark);
        stitch_v(img, *face, 4, 0, 240, stitch);
    }
    draw_jeans_pockets(img, dark, stitch, c(192, 198, 210), true);
}

/// 3. Tactical Sage-Olive Parachute Cargo Pants with 3D Bellows Pockets, Hanging Straps & Knee Darts!
fn paint_pants_olive_cargo(img: &mut RgbaImage) {
    let olive = c(96, 108, 76);
    let stitch = c(148, 158, 124);
    let strap = c(34, 38, 36);
    let buckle = c(192, 184, 152);
    paint_waistband_hd(img, olive, strap, buckle, stitch);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(olive, 0.84));
    }
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_rect(img, *face, olive);
        // Articulated knee dart panel seams on front!
        if idx % 4 == 0 {
            stitch_h(img, *face, 14, 104, 100, stitch);
            stitch_h(img, *face, 14, 148, 100, stitch);
            // Front angled pocket trim
            stitch_h(img, *face, 12, 24, 58, stitch);
        }
        // 3D Sculpted Side Cargo Bellows Pockets + Hanging Black Tech Straps on outer faces!
        if idx == 2 || idx == 7 {
            shadow_sub(img, *face, 18, 66, 92, 82, 5.0, 0.34);
            fill_sub(img, *face, 18, 66, 92, 82, shade(olive, 0.94));
            // Center expansion pleat
            fill_sub(img, *face, 60, 86, 8, 60, shade(olive, 0.78));
            // Flap with drop shadow & snap buttons
            shadow_sub(img, *face, 18, 86, 92, 8, 3.0, 0.36);
            fill_sub(img, *face, 18, 66, 92, 24, shade(olive, 1.05));
            stitch_h(img, *face, 20, 86, 88, stitch);
            stitch_h(img, *face, 20, 144, 88, stitch);
            draw_button(img, *face, 36.0, 78.0, 4.0, strap);
            draw_button(img, *face, 92.0, 78.0, 4.0, strap);
            // Hanging black cargo web strap
            shadow_sub(img, *face, 58, 148, 12, 46, 3.0, 0.28);
            fill_sub(img, *face, 58, 148, 12, 44, strap);
            fill_sub(img, *face, 56, 174, 16, 8, buckle);
        }
        // Tapered drawstring ankle cuff (shoeless!)
        shadow_sub(img, *face, 0, 232, 128, 6, 3.0, 0.28);
        fill_sub(img, *face, 0, 236, 128, 20, shade(olive, 0.84));
        stitch_h(img, *face, 0, 238, 128, stitch);
    }
}

/// 4. Modern Street-Mesh Athletic Shorts (shoeless, crisp double cream piping + drawstring!).
fn paint_pants_sport_shorts(img: &mut RgbaImage) {
    let navy = c(38, 52, 82);
    let cream = c(244, 240, 232);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 204, face.2, 52, navy);
        draw_rib_band(img, face, 204, 24, shade(navy, 0.86), 8);
    }
    fill_rect(img, TORSO_DOWN, navy);
    fill_rect(img, LIMB_R_TOP, navy);
    fill_rect(img, LIMB_L_TOP, navy);
    // White waist drawstrings on front
    fill_sub(img, TORSO_FRONT, 114, 214, 5, 34, cream);
    fill_sub(img, TORSO_FRONT, 137, 214, 5, 34, cream);
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_sub(img, *face, 0, 0, 128, 116, navy);
        // Double athletic piping along hem
        fill_sub(img, *face, 0, 102, 128, 4, cream);
        fill_sub(img, *face, 0, 110, 128, 6, shade(navy, 0.78));
        if idx == 2 || idx == 7 {
            fill_sub(img, *face, 50, 0, 10, 116, cream);
            fill_sub(img, *face, 68, 0, 10, 116, cream);
        }
    }
}

/// 5. Vintage Washed Baggy Denim Jorts (rolled lighter cuffs + stitched pockets — bare legs below!).
fn paint_pants_denim_shorts(img: &mut RgbaImage) {
    let denim = c(84, 126, 178);
    let stitch = c(216, 170, 96);
    paint_waistband_hd(img, denim, c(108, 70, 42), c(216, 184, 94), stitch);
    fill_rect(img, LIMB_R_TOP, denim);
    fill_rect(img, LIMB_L_TOP, denim);
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_sub(img, *face, 0, 0, 128, 118, denim);
        // Rolled denim cuff showing lighter weft underside
        shadow_sub(img, *face, 0, 96, 128, 6, 3.0, 0.28);
        fill_sub(img, *face, 0, 100, 128, 18, shade(denim, 1.24));
        stitch_h(img, *face, 0, 102, 128, stitch);
        if idx % 4 == 0 {
            let rx = if idx < 4 { 74.0 } else { 54.0 };
            draw_button(img, *face, rx, 10.0, 3.4, c(206, 146, 76));
        } else if idx % 4 == 1 {
            shadow_sub(img, *face, 28, 18, 72, 52, 4.0, 0.26);
            fill_sub(img, *face, 28, 18, 72, 52, shade(denim, 0.92));
            stitch_h(img, *face, 30, 22, 68, stitch);
        }
    }
}

/// 6. Tailored Charcoal Wide-Leg Pleated Trousers (rich matte charcoal, double waist pleats, crisp center crease!).
fn paint_pants_formal_black(img: &mut RgbaImage) {
    let charc = c(40, 44, 52);
    let belt = c(24, 24, 28);
    let buckle = c(208, 214, 222);
    paint_waistband_hd(img, charc, belt, buckle, shade(charc, 1.28));
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(charc, 0.86));
    }
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_rect(img, *face, charc);
        if idx % 4 == 0 {
            // Double tailored front pleats fading smoothly down the thigh + pressed center trouser crease!
            for ly in 0..244u32 {
                let v = ly as f32 / 244.0;
                // Center sharp pressed crease highlight
                for lx in 58..70u32 {
                    let d = (lx as f32 - 64.0).abs() / 6.0;
                    let f = 1.0 + 0.16 * (1.0 - d) * (1.0 - 0.3 * v);
                    light_pixel(img, face.0 + lx, face.1 + ly, f, 0.0, 0.0);
                }
                // Secondary waist pleat shadow fading out by mid-thigh
                if ly < 90 {
                    let fade = 1.0 - ly as f32 / 90.0;
                    for lx in 34..44u32 {
                        let d = (lx as f32 - 39.0).abs() / 5.0;
                        light_pixel(img, face.0 + lx, face.1 + ly, 1.0 - 0.24 * (1.0 - d) * fade, 0.0, 0.0);
                    }
                }
            }
        }
        fill_sub(img, *face, 0, 242, 128, 14, shade(charc, 0.84));
        stitch_h(img, *face, 0, 244, 128, shade(charc, 1.25));
    }
}

/// 7. Tailored Heritage Tartan Knife-Pleated Skirt & Matte Ribbed Charcoal Tights!
fn paint_pants_school_skirt(img: &mut RgbaImage) {
    let navy = c(34, 44, 72);
    let burg = c(132, 42, 54);
    let cream = c(226, 214, 192);
    let tight = c(44, 46, 54);
    paint_waistband_hd(img, navy, c(36, 30, 32), c(216, 184, 96), shade(navy, 1.25));
    fill_rect(img, LIMB_R_TOP, navy);
    fill_rect(img, LIMB_L_TOP, navy);
    fill_rect(img, LIMB_R_BOT, shade(tight, 0.88));
    fill_rect(img, LIMB_L_BOT, shade(tight, 0.88));

    let skirt_h = 104u32;
    for face in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()) {
        // Matte ribbed charcoal tights below skirt
        fill_sub(img, *face, 0, skirt_h, 128, 256 - skirt_h, tight);
        for rx in (2..126).step_by(6) {
            fill_sub(img, *face, rx, skirt_h, 2, 256 - skirt_h, shade(tight, 0.92));
        }
        // Cast shadow from skirt hem onto tights!
        shadow_sub(img, *face, 0, skirt_h as i32, 128, 14, 5.0, 0.42);
        // True 3D-lit knife-pleated heritage tartan skirt!
        let pleat_w = 21u32;
        for ly in 0..skirt_h {
            let v = ly as f32 / skirt_h as f32;
            for lx in 0..128u32 {
                let p_pos = (lx % pleat_w) as f32 / pleat_w as f32;
                // Heritage burgundy/navy/cream tartan
                let mut col = navy;
                if (lx % 42) < 12 || (ly % 36) < 10 {
                    col = lerp_col(navy, burg, 0.65);
                }
                if (lx % 42) == 20 || (ly % 36) == 18 {
                    col = lerp_col(col, cream, 0.78);
                }
                // Crisp 3D accordion knife-pleat shading (bright outer crest -> deep shadow tuck!)
                let pleat_shade = if p_pos < 0.16 {
                    0.56 + 1.8 * p_pos
                } else {
                    1.14 - 0.34 * ((p_pos - 0.16) / 0.84)
                };
                // Pleats flare slightly deeper toward the hem
                let flare = 1.0 - 0.10 * v * (1.0 - p_pos);
                img.put_pixel(face.0 + lx, face.1 + ly, shade(col, pleat_shade * flare));
            }
        }
        // Refined gold/cream hem pinstripe
        fill_sub(img, *face, 0, skirt_h - 6, 128, 3, shade(cream, 0.85));
    }
}

/// 8. Y2K High-Waisted Washed Denim Mini-Skirt (frayed micro-hem, pockets, braided belt — bare legs below!).
fn paint_pants_denim_skirt(img: &mut RgbaImage) {
    let denim = c(78, 120, 174);
    let stitch = c(218, 172, 98);
    paint_waistband_hd(img, denim, c(96, 62, 38), c(222, 188, 96), stitch);
    fill_rect(img, LIMB_R_TOP, denim);
    fill_rect(img, LIMB_L_TOP, denim);
    let skirt_h = 92u32;
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_sub(img, *face, 0, 0, 128, skirt_h, denim);
        // Subtle frayed Y2K white-weft micro-hem
        stitch_h(img, *face, 0, skirt_h - 10, 128, stitch);
        for lx in 0..128u32 {
            let fray_h = 4 + ((lx * 37 + idx as u32 * 13) % 5);
            for dy in 0..fray_h {
                let col = if (lx + dy) % 3 == 0 { c(222, 230, 238) } else { shade(denim, 1.24) };
                img.put_pixel(face.0 + lx, face.1 + skirt_h - fray_h + dy, col);
            }
        }
        if idx % 4 == 0 {
            let rx = if idx < 4 { 74.0 } else { 54.0 };
            draw_button(img, *face, rx, 10.0, 3.6, c(210, 148, 76));
            stitch_h(img, *face, 14, 22, 54, stitch);
        } else if idx % 4 == 1 {
            shadow_sub(img, *face, 28, 16, 72, 46, 4.0, 0.25);
            fill_sub(img, *face, 28, 16, 72, 46, shade(denim, 0.92));
            stitch_h(img, *face, 30, 20, 68, stitch);
        }
    }
}

/// 9. Heavy Heather-Ash Baggy Sweatpants (tonal cords, stitched seam piping, thick ribbed ankle cuffs!).
fn paint_pants_gray_joggers(img: &mut RgbaImage) {
    let ash = c(146, 152, 162);
    let rib = c(114, 120, 130);
    let cord = c(238, 236, 232);
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        fill_sub(img, face, 0, 204, face.2, 52, ash);
        draw_rib_band(img, face, 204, 22, rib, 7);
    }
    fill_rect(img, TORSO_DOWN, ash);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(rib, 0.90));
    }
    // Curved waist drawstrings on front
    fill_sub(img, TORSO_FRONT, 114, 214, 5, 36, cord);
    fill_sub(img, TORSO_FRONT, 137, 214, 5, 36, cord);
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_rect(img, *face, ash);
        // Pintuck center seam down front leg (super trendy modern sweatpants detail!)
        if idx % 4 == 0 {
            stitch_v(img, *face, 63, 18, 204, shade(ash, 0.78));
        }
        // Thick ribbed ankle cuffs (shoeless!)
        draw_rib_band(img, *face, 230, 26, rib, 6);
    }
}

/// 10. NEW: Washed Black Streetwear Cargo Jeans with Crisp White Contrast Double-Stitching & Chain!
fn paint_pants_black_street_cargo(img: &mut RgbaImage) {
    let blk = c(40, 42, 48);
    let white_st = c(222, 226, 232);
    let silver = c(214, 220, 230);
    paint_waistband_hd(img, blk, c(24, 24, 28), silver, white_st);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(blk, 0.85));
    }
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_rect(img, *face, blk);
        // Bold streetwear white contrast carpenter seams!
        stitch_v(img, *face, 6, 0, 240, white_st);
        stitch_v(img, *face, 12, 0, 240, white_st);
        if idx % 4 == 0 {
            // Double-knee carpenter reinforcement panel with contrast white stitches!
            fill_sub(img, *face, 18, 92, 92, 82, shade(blk, 1.07));
            stitch_h(img, *face, 18, 92, 92, white_st);
            stitch_h(img, *face, 18, 172, 92, white_st);
            stitch_v(img, *face, 18, 92, 82, white_st);
            stitch_v(img, *face, 108, 92, 82, white_st);
        }
        if idx == 2 || idx == 7 {
            shadow_sub(img, *face, 20, 74, 88, 72, 4.0, 0.34);
            fill_sub(img, *face, 20, 74, 88, 72, shade(blk, 0.94));
            fill_sub(img, *face, 20, 74, 88, 20, shade(blk, 1.08));
            stitch_h(img, *face, 22, 92, 84, white_st);
            stitch_h(img, *face, 22, 142, 84, white_st);
            draw_button(img, *face, 64.0, 84.0, 4.0, silver);
        }
    }
    draw_jeans_pockets(img, blk, white_st, silver, true);
}

/// 11. NEW: Warm Sand/Khaki Relaxed Pleated Chinos with Brown Leather Belt & Cuffed Hem!
fn paint_pants_sand_chino(img: &mut RgbaImage) {
    let sand = c(194, 174, 144);
    let belt = c(92, 58, 36);
    let brass = c(212, 180, 96);
    let stitch = shade(sand, 0.78);
    paint_waistband_hd(img, sand, belt, brass, stitch);
    for cap in [LIMB_R_TOP, LIMB_L_TOP, LIMB_R_BOT, LIMB_L_BOT] {
        fill_rect(img, cap, shade(sand, 0.86));
    }
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        fill_rect(img, *face, sand);
        if idx % 4 == 0 {
            // Soft waist pleat + subtle diagonal pocket opening
            shadow_sub(img, *face, 38, 6, 8, 62, 3.0, 0.18);
            stitch_h(img, *face, 14, 24, 52, stitch);
        } else if idx % 4 == 1 {
            // Clean welt back pocket with single button
            fill_sub(img, *face, 30, 32, 68, 5, shade(sand, 0.70));
            draw_button(img, *face, 64.0, 34.0, 3.8, belt);
        }
        // Clean folded trouser cuff (shoeless!)
        shadow_sub(img, *face, 0, 234, 128, 5, 2.5, 0.24);
        fill_sub(img, *face, 0, 238, 128, 18, shade(sand, 0.90));
        stitch_h(img, *face, 0, 240, 128, stitch);
    }
}

// ============================================================================
// 2x HD Height-Field Normal-Mapped Cloth Shading & Material Micro-Texture Engine
// ============================================================================

#[inline]
fn fabric_micro(kind: FabricKind, x: f32, y: f32, seed: u32) -> (f32, f32, f32) {
    // Returns: (lum_delta, sheen_boost, wash_desat)
    match kind {
        FabricKind::Denim => {
            let twill = (((x + y) * 1.15).sin()) * 0.032;
            let slub_v = (vnoise(x * 0.45, y * 0.06, seed + 1) - 0.5) * 0.09;
            let slub_h = (vnoise(x * 0.07, y * 0.42, seed + 2) - 0.5) * 0.05;
            let wash = (fbm(x * 0.032, y * 0.032, seed + 3) - 0.46) * 0.34;
            let desat = (wash * 1.1).max(0.0);
            (twill + slub_v + slub_h + wash * 0.65, 0.0, desat)
        }
        FabricKind::Fleece => {
            let heather = (vnoise(x * 0.65, y * 0.65, seed + 5) - 0.5) * 0.055;
            let soft_cloud = (fbm(x * 0.04, y * 0.04, seed + 6) - 0.5) * 0.08;
            (heather + soft_cloud, 0.0, 0.0)
        }
        FabricKind::CableKnit => {
            // Braided vertical cable ribs every 24px + alternating purl micro-texture
            let col = x % 24.0;
            let purl = ((x * 0.9).sin() * (y * 0.9).cos()) * 0.035;
            let cable = if col > 4.0 && col < 20.0 {
                let u = (col - 12.0) / 8.0;
                let twist = ((y * 0.24 + u * 1.8).sin()) * (1.0 - u * u);
                0.085 * twist
            } else {
                -0.045
            };
            (cable + purl, 0.0, 0.0)
        }
        FabricKind::Leather => {
            let grain = (vnoise(x * 0.9, y * 0.9, seed + 9) - 0.5) * 0.035;
            let mott = (fbm(x * 0.04, y * 0.04, seed + 10) - 0.5) * 0.09;
            (grain + mott, 0.06, 0.0)
        }
        FabricKind::Corduroy => {
            let wale = ((x * 1.05).cos()) * 0.085;
            let nap = (vnoise(x * 0.15, y * 0.55, seed + 11) - 0.5) * 0.04;
            (wale + nap, 0.015, 0.0)
        }
        FabricKind::TwillCargo => {
            let twill = (((x - y) * 1.2).sin()) * 0.025;
            let mott = (fbm(x * 0.04, y * 0.04, seed + 12) - 0.5) * 0.10;
            (twill + mott, 0.0, 0.0)
        }
        FabricKind::NylonBomber => {
            let weave = (vnoise(x * 0.8, y * 0.2, seed + 13) - 0.5) * 0.025;
            (weave, 0.055, 0.0)
        }
        FabricKind::WoolSuit => {
            let melange = (vnoise(x * 0.7, y * 0.7, seed + 14) - 0.5) * 0.04;
            (melange, 0.0, 0.0)
        }
        FabricKind::Flannel => {
            let brush = (vnoise(x * 0.5, y * 0.5, seed + 15) - 0.5) * 0.065;
            let fuzz = (fbm(x * 0.05, y * 0.05, seed + 16) - 0.5) * 0.06;
            (brush + fuzz, 0.0, 0.0)
        }
        FabricKind::JerseyMesh => {
            let hole = (((x * 1.3).cos() * (y * 1.3).cos()).max(0.0) - 0.25) * 0.08;
            (hole, 0.0, 0.0)
        }
    }
}

/// Helper: single smooth painterly airbrush crease (soft highlight crest + soft crease shadow valley)
/// along a gently curved line `v_center(u)`. Zero repeating zebra stripes!
#[inline]
fn soft_fold(u: f32, v: f32, u0: f32, u_rad: f32, v_center: f32, v_rad: f32) -> f32 {
    let du = (u - u0) / u_rad;
    let dv = (v - v_center) / v_rad;
    let env = (-(du * du + dv * dv)).exp();
    // Asymmetric smooth ridge: brighter slightly above the fold, darker right in the tuck below
    -dv * env * 1.45
}

/// Evaluates soft painterly torso cloth shading delta (NO sine-wave zebra stripes!).
#[inline]
fn torso_fold_shading(u: f32, v: f32, is_front: bool, seed: u32) -> f32 {
    let cx = (u - 0.5) * 2.0;
    let warp = (fbm(u * 2.8, v * 2.8, seed) - 0.5) * 0.045;
    // Soft anatomical chest/back volume
    let mut lum = 1.035 - 0.13 * cx * cx;
    if is_front {
        // Gentle chest fullness highlight
        lum += 0.055 * (-((cx.abs() - 0.34) / 0.36).powi(2) - ((v - 0.27) / 0.20).powi(2)).exp();
        // Armpit soft ambient occlusion
        lum -= 0.14 * (-((cx.abs() - 0.94) / 0.20).powi(2) - ((v - 0.18) / 0.16).powi(2)).exp();
        // 2 delicate diagonal tension folds sweeping down from each armpit
        let f_l1 = soft_fold(u, v, 0.22, 0.22, 0.34 + (u - 0.10) * 0.42 + warp, 0.055);
        let f_r1 = soft_fold(u, v, 0.78, 0.22, 0.34 + (0.90 - u) * 0.42 - warp, 0.055);
        let f_l2 = soft_fold(u, v, 0.26, 0.24, 0.56 + (u - 0.12) * 0.32 + warp, 0.065);
        let f_r2 = soft_fold(u, v, 0.74, 0.24, 0.56 + (0.88 - u) * 0.32 - warp, 0.065);
        // 1 soft gentle gather above the hem/waistband
        let hem_f = soft_fold(u, v, 0.50, 0.44, 0.81 - 0.04 * cx * cx + warp * 0.6, 0.055);
        lum += 0.068 * (f_l1 + f_r1) + 0.052 * (f_l2 + f_r2) + 0.055 * hem_f;
    } else {
        // Shoulder blade fullness + 2 gentle vertical back drapes
        lum += 0.045 * (-((cx.abs() - 0.38) / 0.34).powi(2) - ((v - 0.25) / 0.20).powi(2)).exp();
        lum -= 0.12 * (-((cx.abs() - 0.94) / 0.20).powi(2) - ((v - 0.18) / 0.16).powi(2)).exp();
        let b1 = soft_fold(u, v, 0.32, 0.22, 0.54 + warp, 0.075);
        let b2 = soft_fold(u, v, 0.68, 0.22, 0.58 - warp, 0.075);
        let hem_b = soft_fold(u, v, 0.50, 0.46, 0.82 + warp * 0.5, 0.055);
        lum += 0.048 * (b1 + b2) + 0.050 * hem_b;
    }
    if v > 0.88 {
        lum -= 0.08 * ((v - 0.88) / 0.12);
    }
    lum
}

/// Evaluates soft painterly sleeve cloth shading (deltoid highlight + 2 delicate elbow creases + wrist gather).
#[inline]
fn sleeve_fold_shading(u: f32, v: f32, seed: u32) -> f32 {
    let cx = (u - 0.5) * 2.0;
    let warp = (fbm(u * 3.0, v * 3.2, seed + 31) - 0.5) * 0.035;
    let mut lum = 1.03 - 0.12 * cx * cx;
    // Soft sunlit shoulder cap
    lum += 0.06 * (-(v / 0.22).powi(2)).exp();
    // 2 delicate curved elbow folds (never zebra stripes!)
    let e1 = soft_fold(u, v, 0.48, 0.44, 0.46 + 0.04 * cx + warp, 0.045);
    let e2 = soft_fold(u, v, 0.52, 0.42, 0.56 - 0.03 * cx - warp, 0.045);
    // 1 soft crease above the wrist cuff
    let w1 = soft_fold(u, v, 0.50, 0.48, 0.79 + warp * 0.6, 0.042);
    lum += 0.072 * e1 + 0.058 * e2 + 0.052 * w1;
    lum
}

/// Evaluates soft painterly pants leg shading (cylindrical thigh volume + 2 delicate knee bends + subtle ankle stack).
#[inline]
fn leg_fold_shading(u: f32, v: f32, is_front: bool, is_shorts: bool, seed: u32) -> f32 {
    let cx = (u - 0.5) * 2.0;
    let warp = (fbm(u * 2.8, v * 3.2, seed + 61) - 0.5) * 0.035;
    let mut lum = 1.035 - 0.12 * cx * cx;
    // Soft crotch/hip shadow at top
    lum -= 0.11 * (-(v / 0.13).powi(2)).exp();
    if is_front {
        // 2 delicate diagonal hip-pocket crease lines
        let w1 = soft_fold(u, v, 0.44, 0.36, 0.13 + 0.04 * cx + warp * 0.5, 0.032);
        let w2 = soft_fold(u, v, 0.52, 0.34, 0.21 + 0.03 * cx - warp * 0.5, 0.032);
        lum += 0.048 * w1 + 0.038 * w2;
    }
    if !is_shorts {
        // Soft kneecap roundness + 2 natural curved knee folds
        let k1 = soft_fold(u, v, 0.50, 0.44, 0.45 + 0.025 * cx * cx + warp, 0.042);
        let k2 = soft_fold(u, v, 0.50, 0.42, 0.55 - 0.025 * cx * cx - warp, 0.042);
        // 1 soft baggy hem drape right above the cuff
        let a1 = soft_fold(u, v, 0.50, 0.46, 0.85 + 0.03 * cx + warp * 0.6, 0.040);
        lum += 0.068 * k1 + 0.056 * k2 + 0.055 * a1;
        if v > 0.91 {
            lum -= 0.09 * ((v - 0.91) / 0.09);
        }
    }
    lum
}

fn shade_shirt_hd(img: &mut RgbaImage, fabric: FabricKind, seed: u32) {
    let sheen_gain = match fabric {
        FabricKind::Leather => 0.075,
        FabricKind::NylonBomber => 0.055,
        _ => 0.0,
    };
    // Torso Front & Back
    for (idx, face) in [TORSO_FRONT, TORSO_BACK].iter().enumerate() {
        let is_front = idx == 0;
        for ly in 0..face.3 {
            let v = ly as f32 / face.3 as f32;
            for lx in 0..face.2 {
                let px = face.0 + lx;
                let py = face.1 + ly;
                if img.get_pixel(px, py)[3] < 12 { continue; }
                let u = lx as f32 / face.2 as f32;
                let cx = (u - 0.5) * 2.0;
                let base_lum = torso_fold_shading(u, v, is_front, seed);
                let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, seed);
                let lum = base_lum + m_lum * 0.72;
                let sheen = if sheen_gain > 0.0 {
                    sheen_gain * ((base_lum - 0.96).max(0.0) * 4.5).min(1.0)
                } else { 0.0 };
                let chest_wash = if is_front && matches!(fabric, FabricKind::Denim) {
                    0.26 * (-(cx / 0.68).powi(2) - ((v - 0.36) / 0.32).powi(2)).exp()
                } else { 0.0 };
                light_pixel(img, px, py, lum, sheen, m_wash + chest_wash);
            }
        }
    }
    // Torso Sides
    for face in [TORSO_RIGHT, TORSO_LEFT] {
        for ly in 0..face.3 {
            let v = ly as f32 / face.3 as f32;
            for lx in 0..face.2 {
                let px = face.0 + lx;
                let py = face.1 + ly;
                if img.get_pixel(px, py)[3] < 12 { continue; }
                let cx = (lx as f32 / face.2 as f32 - 0.5) * 2.0;
                let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, seed + 7);
                let ao = 0.95 - 0.10 * cx * cx - 0.14 * (-((v - 0.14) / 0.16).powi(2)).exp();
                light_pixel(img, px, py, ao + m_lum * 0.65, sheen_gain * 0.25, m_wash);
            }
        }
    }
    // Torso Top (shoulder light)
    for ly in 0..TORSO_UP.3 {
        for lx in 0..TORSO_UP.2 {
            let px = TORSO_UP.0 + lx;
            let py = TORSO_UP.1 + ly;
            if img.get_pixel(px, py)[3] < 12 { continue; }
            let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, seed + 13);
            light_pixel(img, px, py, 1.04 + m_lum * 0.6, sheen_gain * 0.4, m_wash);
        }
    }
    // Sleeves
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        let s = seed + (idx as u32) * 19;
        for ly in 0..face.3 {
            let v = ly as f32 / face.3 as f32;
            for lx in 0..face.2 {
                let px = face.0 + lx;
                let py = face.1 + ly;
                if img.get_pixel(px, py)[3] < 12 { continue; }
                let u = lx as f32 / face.2 as f32;
                let base_lum = sleeve_fold_shading(u, v, s);
                let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, s);
                let sheen = if sheen_gain > 0.0 {
                    sheen_gain * ((base_lum - 0.97).max(0.0) * 4.5).min(1.0)
                } else { 0.0 };
                light_pixel(img, px, py, base_lum + m_lum * 0.72, sheen, m_wash);
            }
        }
    }
}

fn shade_pants_hd(img: &mut RgbaImage, fabric: FabricKind, seed: u32, is_denim: bool, is_shorts: bool) {
    // Waistband region on torso
    for face in [TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT] {
        for ly in 196..face.3 {
            let v = (ly - 196) as f32 / 60.0;
            for lx in 0..face.2 {
                let px = face.0 + lx;
                let py = face.1 + ly;
                if img.get_pixel(px, py)[3] < 12 { continue; }
                let cx = (lx as f32 / face.2 as f32 - 0.5) * 2.0;
                let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, seed);
                let lum = 1.00 - 0.11 * cx * cx - 0.07 * v + m_lum * 0.6;
                light_pixel(img, px, py, lum, 0.0, m_wash * 0.5);
            }
        }
    }
    // Legs
    for (idx, face) in LIMB_R_FACES.iter().chain(LIMB_L_FACES.iter()).enumerate() {
        let is_front = idx % 4 == 0;
        let is_inner = idx == 3 || idx == 6;
        let s = seed + (idx as u32) * 23;
        for ly in 0..face.3 {
            let v = ly as f32 / face.3 as f32;
            for lx in 0..face.2 {
                let px = face.0 + lx;
                let py = face.1 + ly;
                if img.get_pixel(px, py)[3] < 12 { continue; }
                let u = lx as f32 / face.2 as f32;
                let cx = (u - 0.5) * 2.0;
                let base_lum = leg_fold_shading(u, v, is_front, is_shorts, s);
                let (m_lum, _, m_wash) = fabric_micro(fabric, lx as f32, ly as f32, s);
                let inner_ao = if is_inner { 0.08 } else { 0.0 };
                let mut lum = base_lum - inner_ao + m_lum * 0.72;

                // Authentic vintage denim thigh/knee stonewash fade + soft upper thigh highlight!
                let mut wash = m_wash;
                if is_denim && is_front {
                    let thigh_fade = (-(cx / 0.64).powi(2) - ((v - 0.36) / 0.26).powi(2)).exp();
                    let knee_fade = if !is_shorts {
                        (-(cx / 0.54).powi(2) - ((v - 0.51) / 0.13).powi(2)).exp()
                    } else { 0.0 };
                    wash += 0.38 * thigh_fade + 0.24 * knee_fade;
                    lum += 0.09 * thigh_fade + 0.04 * knee_fade;
                }
                light_pixel(img, px, py, lum, 0.0, wash);
            }
        }
    }
}

/// 4px UV panel seam bleed for 2x HD (1170x1118) R6 templates.
fn bleed_panels_hd(img: &mut RgbaImage) {
    let all: [(u32, u32, u32, u32); 18] = [
        TORSO_FRONT, TORSO_BACK, TORSO_RIGHT, TORSO_LEFT, TORSO_UP, TORSO_DOWN,
        LIMB_R_TOP, LIMB_R_BOT, LIMB_R_FACES[0], LIMB_R_FACES[1], LIMB_R_FACES[2], LIMB_R_FACES[3],
        LIMB_L_TOP, LIMB_L_BOT, LIMB_L_FACES[0], LIMB_L_FACES[1], LIMB_L_FACES[2], LIMB_L_FACES[3],
    ];
    let snap = img.clone();
    for (x0, y0, w, h) in all {
        for pad in 1..=4u32 {
            if y0 >= pad {
                for x in x0..x0 + w {
                    let p = *snap.get_pixel(x, y0);
                    if p[3] > 0 && img.get_pixel(x, y0 - pad)[3] == 0 { img.put_pixel(x, y0 - pad, p); }
                }
            }
            if y0 + h - 1 + pad < img.height() {
                for x in x0..x0 + w {
                    let p = *snap.get_pixel(x, y0 + h - 1);
                    if p[3] > 0 && img.get_pixel(x, y0 + h - 1 + pad)[3] == 0 { img.put_pixel(x, y0 + h - 1 + pad, p); }
                }
            }
            if x0 >= pad {
                for y in y0..y0 + h {
                    let p = *snap.get_pixel(x0, y);
                    if p[3] > 0 && img.get_pixel(x0 - pad, y)[3] == 0 { img.put_pixel(x0 - pad, y, p); }
                }
            }
            if x0 + w - 1 + pad < img.width() {
                for y in y0..y0 + h {
                    let p = *snap.get_pixel(x0 + w - 1, y);
                    if p[3] > 0 && img.get_pixel(x0 + w - 1 + pad, y)[3] == 0 { img.put_pixel(x0 + w - 1 + pad, y, p); }
                }
            }
        }
    }
}
