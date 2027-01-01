//! Starter Authentic Classic Roblox Wardrobe Pack generator (100% pure Rust).
//!
//! Generates:
//! - 10 Classic 585x559 Roblox R6 PNG Shirts (short-sleeve, long-sleeve, sleeveless, jackets, uniforms)
//! - 8 Classic 585x559 Roblox R6 PNG Pants (jeans, cargo, athletic shorts, denim shorts, pleated skirt, formal, joggers)
//! - 5 Classic 512x512 Square PNG T-Shirt emblems
//! - 18 Sculpted 3D GLB Accessories aligned to exact Roblox Attachment pivots (`HairAttachment`,
//!   `HatAttachment`, `FaceFrontAttachment`, `BodyBackAttachment`, `NeckAttachment`).

use super::fashion;
use super::glb_writer::{
    box_mesh, cylinder, hair_lock, head_polar_to_hair, rounded_pill_box, sheet, smoothstep,
    sphere, strap_box, torus, trs_deg, GlbBuilder, GlbMaterial, PrimMesh,
};
use anyhow::Result;
use glam::{Mat4, Vec3};
use image::{Rgba, RgbaImage};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

pub struct PackItem {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: &'static str,
    pub slot: Option<&'static str>,
    pub rel_path: String,
    pub pivot: &'static str,
    pub tags: &'static [&'static str],
    pub tintable: bool,
}

pub fn generate_starter_pack(root: &Path, force: bool) -> Result<Vec<PackItem>> {
    let mut items = Vec::new();

    // --- 1. High-Fashion 2x HD (1170x1118) Classic R6 Shirts ---
    for spec in fashion::shirt_specs() {
        let rel = format!("assets/wardrobe/shirts/{}.png", spec.id);
        let full = root.join(&rel);
        if force || !full.is_file() {
            if let Some(p) = full.parent() { std::fs::create_dir_all(p)?; }
            let img = fashion::render_shirt(&spec);
            img.save(&full)?;
        }
        items.push(PackItem { id: spec.id, label: spec.label, kind: "shirt", slot: None, rel_path: rel, pivot: "origin", tags: spec.tags, tintable: false });
    }

    // --- 2. High-Fashion 2x HD (1170x1118) Shoeless Classic R6 Pants ---
    for spec in fashion::pants_specs() {
        let rel = format!("assets/wardrobe/pants/{}.png", spec.id);
        let full = root.join(&rel);
        if force || !full.is_file() {
            if let Some(p) = full.parent() { std::fs::create_dir_all(p)?; }
            let img = fashion::render_pants(&spec);
            img.save(&full)?;
        }
        items.push(PackItem { id: spec.id, label: spec.label, kind: "pants", slot: None, rel_path: rel, pivot: "origin", tags: spec.tags, tintable: false });
    }

    // --- 3. Classic 512x512 Square T-Shirts ---
    let tshirts: [(&str, &str, &[&str], fn(&mut RgbaImage)); 5] = [
        ("emblema_rayo", "Emblema rayo dorado", &["ciudad", "verano", "mixto"], paint_tshirt_lightning),
        ("emblema_estrella", "Estrella retro azul", &["ciudad", "escuela", "mixto"], paint_tshirt_star),
        ("emblema_corazon", "Corazón pixel rojo", &["ciudad", "verano", "fem", "mixto"], paint_tshirt_heart),
        ("emblema_isco", "Escudo ISCO verde", &["ciudad", "mixto"], paint_tshirt_isco),
        ("emblema_bloque", "Bloque clásico Roblox", &["ciudad", "escuela", "mixto"], paint_tshirt_block),
    ];
    for (id, label, tags, painter) in tshirts {
        let rel = format!("assets/wardrobe/tshirts/{id}.png");
        let full = root.join(&rel);
        if force || !full.is_file() {
            if let Some(p) = full.parent() { std::fs::create_dir_all(p)?; }
            let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
            painter(&mut img);
            img.save(&full)?;
        }
        items.push(PackItem { id, label, kind: "tshirt", slot: None, rel_path: rel, pivot: "origin", tags, tintable: false });
    }

    // --- 4. Sculpted 3D Hair GLBs (`HairAttachment`) ---
    let hairs: [(&str, &str, &[&str], fn() -> GlbBuilder); 7] = [
        ("pelo_corto_clasico", "Cabello corto clásico (apto para gorras)", &["masc", "fem", "hat_ok", "mixto", "ciudad", "escuela", "formal", "verano"], build_hair_classic_short),
        ("pelo_puntas_anime", "Cabello puntas anime", &["masc", "mixto", "ciudad", "escuela", "verano"], build_hair_spiky),
        ("pelo_copete_moderno", "Cabello copete moderno", &["masc", "mixto", "ciudad", "formal"], build_hair_quiff),
        ("pelo_afro_rizos", "Cabello afro rizado", &["masc", "fem", "mixto", "ciudad", "verano"], build_hair_afro),
        ("pelo_bob_suave", "Cabello bob suave", &["fem", "hat_ok", "mixto", "ciudad", "escuela", "formal"], build_hair_bob),
        ("pelo_largo_ondas", "Cabello largo ondulado", &["fem", "hat_ok", "mixto", "ciudad", "escuela", "verano"], build_hair_long_wavy),
        ("pelo_coletas", "Cabello dos coletas", &["fem", "mixto", "escuela", "verano"], build_hair_twintails),
    ];
    for (id, label, tags, builder) in hairs {
        let rel = format!("assets/wardrobe/hair/{id}.glb");
        let full = root.join(&rel);
        if force || !full.is_file() {
            builder().write(&full)?;
        }
        items.push(PackItem { id, label, kind: "hair", slot: Some("HairAttachment"), rel_path: rel, pivot: "origin", tags, tintable: true });
    }

    // --- 5. Sculpted 3D Hat GLBs (`HatAttachment`) ---
    let hats: [(&str, &str, &[&str], fn() -> GlbBuilder); 4] = [
        ("gorra_beisbol_roja", "Gorra béisbol roja clásica", &["ciudad", "verano", "mixto"], build_hat_baseball_cap),
        ("gorro_lana_azul", "Gorro de lana azul con pompón", &["ciudad", "escuela", "mixto"], build_hat_beanie),
        ("sombrero_pescador_beige", "Sombrero pescador beige", &["verano", "ciudad", "mixto"], build_hat_bucket),
        ("corona_dorada", "Corona dorada real", &["formal", "mixto"], build_hat_crown),
    ];
    for (id, label, tags, builder) in hats {
        let rel = format!("assets/wardrobe/hats/{id}.glb");
        let full = root.join(&rel);
        if force || !full.is_file() {
            builder().write(&full)?;
        }
        items.push(PackItem { id, label, kind: "hat", slot: Some("HatAttachment"), rel_path: rel, pivot: "origin", tags, tintable: false });
    }

    // --- 6. Sculpted 3D Face Accessories (`FaceFrontAttachment`) ---
    let faces: [(&str, &str, &[&str], fn() -> GlbBuilder); 3] = [
        ("lentes_cuadrados", "Lentes cuadrados oscuros", &["escuela", "formal", "ciudad", "mixto"], build_face_square_glasses),
        ("lentes_sol_oscuros", "Gafas de sol oscuras", &["verano", "ciudad", "mixto"], build_face_sunglasses),
        ("lentes_redondos_dorados", "Lentes redondos dorados", &["escuela", "formal", "fem", "mixto"], build_face_round_glasses),
    ];
    for (id, label, tags, builder) in faces {
        let rel = format!("assets/wardrobe/face/{id}.glb");
        let full = root.join(&rel);
        if force || !full.is_file() {
            builder().write(&full)?;
        }
        items.push(PackItem { id, label, kind: "face", slot: Some("FaceFrontAttachment"), rel_path: rel, pivot: "origin", tags, tintable: false });
    }

    // --- 7. Sculpted 3D Back Accessories (`BodyBackAttachment`) ---
    let backs: [(&str, &str, &[&str], fn() -> GlbBuilder); 3] = [
        ("mochila_escolar", "Mochila escolar azul", &["escuela", "ciudad", "mixto"], build_back_backpack),
        ("capa_roja", "Capa heroica roja", &["mixto", "ciudad"], build_back_cape),
        ("mochila_cohete", "Jetpack retro espacial", &["ciudad", "mixto"], build_back_jetpack),
    ];
    for (id, label, tags, builder) in backs {
        let rel = format!("assets/wardrobe/back/{id}.glb");
        let full = root.join(&rel);
        if force || !full.is_file() {
            builder().write(&full)?;
        }
        items.push(PackItem { id, label, kind: "back", slot: Some("BodyBackAttachment"), rel_path: rel, pivot: "origin", tags, tintable: false });
    }

    // --- 8. Sculpted 3D Neck Accessories (`NeckAttachment`) ---
    let necks: [(&str, &str, &[&str], fn() -> GlbBuilder); 2] = [
        ("audifonos_cuello", "Audífonos gamer al cuello", &["ciudad", "escuela", "mixto"], build_neck_headphones),
        ("bufanda_roja", "Bufanda roja tejida", &["ciudad", "formal", "mixto"], build_neck_scarf),
    ];
    for (id, label, tags, builder) in necks {
        let rel = format!("assets/wardrobe/neck/{id}.glb");
        let full = root.join(&rel);
        if force || !full.is_file() {
            builder().write(&full)?;
        }
        items.push(PackItem { id, label, kind: "neck", slot: Some("NeckAttachment"), rel_path: rel, pivot: "origin", tags, tintable: false });
    }

    // --- 9. Official Blank Roblox 585x559 Classic Clothing Guide Template ---
    let tpl_path = root.join("assets/wardrobe/templates/plantilla_roblox_585x559.png");
    if force || !tpl_path.is_file() {
        if let Some(p) = tpl_path.parent() { std::fs::create_dir_all(p)?; }
        let mut tpl = RgbaImage::from_pixel(585, 559, Rgba([244, 245, 248, 255]));
        paint_official_roblox_template(&mut tpl);
        tpl.save(&tpl_path)?;
    }

    Ok(items)
}

// ============================================================================
// Classic 585x559 Roblox R6 Clothing Template Painters
// ============================================================================

const TORSO_FRONT: (u32, u32, u32, u32) = (231, 74, 128, 128);
const TORSO_BACK: (u32, u32, u32, u32) = (427, 74, 128, 128);
const TORSO_RIGHT: (u32, u32, u32, u32) = (165, 74, 64, 128);
const TORSO_LEFT: (u32, u32, u32, u32) = (361, 74, 64, 128);
const TORSO_UP: (u32, u32, u32, u32) = (231, 8, 128, 64);
const TORSO_DOWN: (u32, u32, u32, u32) = (231, 204, 128, 64);

const LIMB_R_FACES: [(u32, u32, u32, u32); 4] = [
    (217, 355, 64, 128), // Front
    (85, 355, 64, 128),  // Back
    (151, 355, 64, 128), // Outer (-X)
    (19, 355, 64, 128),  // Inner (+X)
];
const LIMB_R_TOP: (u32, u32, u32, u32) = (217, 289, 64, 64);
const LIMB_R_BOT: (u32, u32, u32, u32) = (217, 485, 64, 64);

const LIMB_L_FACES: [(u32, u32, u32, u32); 4] = [
    (308, 355, 64, 128), // Front
    (440, 355, 64, 128), // Back
    (506, 355, 64, 128), // Inner (-X)
    (374, 355, 64, 128), // Outer (+X)
];
const LIMB_L_TOP: (u32, u32, u32, u32) = (308, 289, 64, 64);
const LIMB_L_BOT: (u32, u32, u32, u32) = (308, 485, 64, 64);

fn c(r: u8, g: u8, b: u8) -> Rgba<u8> { Rgba([r, g, b, 255]) }

fn fill_rect(img: &mut RgbaImage, r: (u32, u32, u32, u32), col: Rgba<u8>) {
    for y in r.1..(r.1 + r.3).min(img.height()) {
        for x in r.0..(r.0 + r.2).min(img.width()) {
            img.put_pixel(x, y, col);
        }
    }
}

fn fill_sub(img: &mut RgbaImage, r: (u32, u32, u32, u32), x0: u32, y0: u32, w: u32, h: u32, col: Rgba<u8>) {
    fill_rect(img, (r.0 + x0, r.1 + y0, w.min(r.2.saturating_sub(x0)), h.min(r.3.saturating_sub(y0))), col);
}

/// Official blank Roblox 585x559 Classic Clothing reference template matching Creator Hub docs.
fn paint_official_roblox_template(img: &mut RgbaImage) {
    let regions: [((u32, u32, u32, u32), Rgba<u8>); 18] = [
        (TORSO_UP, c(238, 134, 134)),
        (TORSO_DOWN, c(238, 134, 134)),
        (TORSO_FRONT, c(132, 186, 242)),
        (TORSO_BACK, c(154, 214, 162)),
        (TORSO_RIGHT, c(242, 206, 126)),
        (TORSO_LEFT, c(206, 162, 236)),
        (LIMB_R_TOP, c(238, 134, 134)),
        (LIMB_R_BOT, c(238, 134, 134)),
        (LIMB_R_FACES[0], c(132, 186, 242)),
        (LIMB_R_FACES[1], c(154, 214, 162)),
        (LIMB_R_FACES[2], c(242, 206, 126)),
        (LIMB_R_FACES[3], c(206, 162, 236)),
        (LIMB_L_TOP, c(238, 134, 134)),
        (LIMB_L_BOT, c(238, 134, 134)),
        (LIMB_L_FACES[0], c(132, 186, 242)),
        (LIMB_L_FACES[1], c(154, 214, 162)),
        (LIMB_L_FACES[2], c(206, 162, 236)),
        (LIMB_L_FACES[3], c(242, 206, 126)),
    ];
    let border = c(44, 48, 56);
    for (r, col) in regions {
        fill_rect(img, r, col);
        fill_sub(img, r, 0, 0, r.2, 2, border);
        fill_sub(img, r, 0, r.3 - 2, r.2, 2, border);
        fill_sub(img, r, 0, 0, 2, r.3, border);
        fill_sub(img, r, r.2 - 2, 0, 2, r.3, border);
    }
}

// --- Square 512x512 T-Shirt Decals ---

fn paint_tshirt_lightning(img: &mut RgbaImage) {
    let gold = c(250, 208, 42);
    let border = c(34, 38, 48);
    for y in 70..442u32 {
        let t = (y - 70) as f32 / 372.0;
        let (x0, x1) = if t < 0.48 {
            let cx = 290.0 - t * 180.0;
            (cx - 58.0, cx + 44.0)
        } else {
            let u = (t - 0.48) / 0.52;
            let cx = 310.0 - u * 160.0;
            let hw = 64.0 * (1.0 - u * 0.85);
            (cx - hw, cx + hw)
        };
        for x in (x0 as u32).saturating_sub(10)..=(x1 as u32 + 10).min(511) {
            let xf = x as f32;
            if xf >= x0 && xf <= x1 {
                img.put_pixel(x, y, gold);
            } else if xf >= x0 - 10.0 && xf <= x1 + 10.0 {
                img.put_pixel(x, y, border);
            }
        }
    }
}

fn paint_tshirt_star(img: &mut RgbaImage) {
    let cyan = c(48, 194, 232);
    let gold = c(252, 212, 58);
    let rim = c(26, 44, 72);
    for y in 0..512u32 {
        for x in 0..512u32 {
            let dx = x as f32 - 256.0;
            let dy = y as f32 - 256.0;
            let r = (dx * dx + dy * dy).sqrt();
            let a = dy.atan2(dx) + FRAC_PI_2;
            let star_r = 128.0 + 62.0 * (5.0 * a).cos();
            if r < star_r - 12.0 {
                img.put_pixel(x, y, gold);
            } else if r < star_r {
                img.put_pixel(x, y, rim);
            } else if r < 208.0 && r > 186.0 {
                img.put_pixel(x, y, cyan);
            }
        }
    }
}

fn paint_tshirt_heart(img: &mut RgbaImage) {
    let pattern = [
        "..XXX...XXX..",
        ".XXXXX.XXXXX.",
        "XXXXXXXXXXXXX",
        "XXXXXXXXXXXXX",
        "XXXXXXXXXXXXX",
        ".XXXXXXXXXXX.",
        "..XXXXXXXXX..",
        "...XXXXXXX...",
        "....XXXXX....",
        ".....XXX.....",
        "......X......",
    ];
    let cell = 30u32;
    let ox = (512 - 13 * cell) / 2;
    let oy = (512 - 11 * cell) / 2;
    for (ry, row) in pattern.iter().enumerate() {
        for (rx, ch) in row.chars().enumerate() {
            if ch == 'X' {
                let col = if ry <= 3 && (rx == 3 || rx == 4) { c(252, 146, 154) } else { c(226, 42, 68) };
                fill_rect(img, (ox + rx as u32 * cell, oy + ry as u32 * cell, cell, cell), col);
            }
        }
    }
}

fn paint_tshirt_isco(img: &mut RgbaImage) {
    let green = c(44, 148, 86);
    let gold = c(242, 198, 62);
    let dark = c(24, 58, 38);
    // Shield circle
    for y in 0..512u32 {
        for x in 0..512u32 {
            let d = ((x as f32 - 256.0).powi(2) + (y as f32 - 256.0).powi(2)).sqrt();
            if d < 176.0 {
                img.put_pixel(x, y, green);
            } else if d < 194.0 {
                img.put_pixel(x, y, gold);
            } else if d < 204.0 {
                img.put_pixel(x, y, dark);
            }
        }
    }
    // Classic bold "I"
    fill_rect(img, (176, 136, 160, 38), gold);
    fill_rect(img, (228, 174, 56, 164), gold);
    fill_rect(img, (176, 338, 160, 38), gold);
}

fn paint_tshirt_block(img: &mut RgbaImage) {
    let red = c(218, 48, 52);
    let silver = c(238, 240, 244);
    let ang = 16.0_f32.to_radians();
    let (s, cs) = ang.sin_cos();
    for y in 0..512u32 {
        for x in 0..512u32 {
            let dx = x as f32 - 256.0;
            let dy = y as f32 - 256.0;
            let rx = dx * cs + dy * s;
            let ry = -dx * s + dy * cs;
            let a = rx.abs().max(ry.abs());
            if a < 168.0 && a > 48.0 {
                img.put_pixel(x, y, if a > 150.0 { silver } else { red });
            }
        }
    }
}

// ============================================================================
// Sculpted 3D Starter Accessories (GLB 2.0, aligned to exact Roblox Attachments)
// ============================================================================

/// Base scalp dome fitted to the Roblox rounded head in `HairAttachment` space (`[0, 0.035, 0.465]`).
fn hair_scalp_cap(back_low_z: f32, top_z: f32, radius: f32) -> PrimMesh {
    sheet(48, 22, true, |u, v| {
        let deg = u * 360.0 - 180.0;
        let front = 1.0 - smoothstep(32.0, 88.0, deg.abs());
        let low = back_low_z + (0.47 - back_low_z) * front;
        let a = v * FRAC_PI_2;
        let r = (radius + 0.014 * (v * PI).sin()) * a.cos().max(0.0).powf(0.36);
        let z = low + (top_z - low) * a.sin().powf(0.88);
        head_polar_to_hair(deg, r, z)
    })
}

fn hair_mats() -> (GlbMaterial, GlbMaterial) {
    // Neutral light warm-silver so ANY `tint` produces vibrant, natural two-tone shaded hair!
    let main = GlbMaterial::linear("hair_main", [0.92, 0.91, 0.93, 1.0], 0.02, 0.56);
    let shade = GlbMaterial::linear("hair_shade", [0.74, 0.73, 0.78, 1.0], 0.02, 0.62);
    (main, shade)
}

fn build_hair_classic_short() -> GlbBuilder {
    // Sleek classic Roblox swept short hair (fits cleanly underneath ANY cap, beanie, or hat!)
    let mut main = hair_scalp_cap(0.14, 0.625, 0.318);
    let mut sub = PrimMesh::new();
    // Smooth side-swept front fringe curving neatly across forehead above eyebrows
    let fringe = sheet(24, 10, false, |u, v| {
        let deg = -58.0 + u * 116.0;
        let sweep = 0.03 * (u - 0.35);
        let z_top = 0.56;
        let z_bot = 0.44 + 0.035 * ((u - 0.62) * PI).cos().abs() + sweep;
        let z = z_top + (z_bot - z_top) * v;
        let r = 0.316 + 0.022 * (v * PI).sin() + 0.008 * v;
        head_polar_to_hair(deg, r, z)
    });
    main.append(&fringe, Mat4::IDENTITY);
    // Clean tapered sideburns
    for s in [-1.0_f32, 1.0] {
        let sb = hair_lock(
            &[
                head_polar_to_hair(s * 68.0, 0.318, 0.49),
                head_polar_to_hair(s * 70.0, 0.326, 0.34),
                head_polar_to_hair(s * 68.0, 0.318, 0.18),
            ],
            0.056, 0.024, 0.28,
        );
        sub.append(&sb, Mat4::IDENTITY);
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_spiky() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.12, 0.648, 0.324);
    let mut sub = PrimMesh::new();
    // Full overlapping swept anime bangs across forehead (no bald gaps!)
    for &(deg, dz, w) in &[
        (-52., 0.40, 0.072), (-30., 0.39, 0.082), (-8., 0.41, 0.084),
        (14., 0.39, 0.082), (34., 0.40, 0.078), (52., 0.41, 0.070),
    ] {
        let lock = hair_lock(
            &[
                head_polar_to_hair(deg * 0.6, 0.24, 0.63),
                head_polar_to_hair(deg * 0.85, 0.352, 0.56),
                head_polar_to_hair(deg, 0.366, 0.47),
                head_polar_to_hair(deg + 6.0, 0.348, dz),
            ],
            w, 0.038, 0.12,
        );
        main.append(&lock, Mat4::IDENTITY);
    }
    // Thick, sculpted Roblox UGC spiky tufts sweeping dynamically outward (chunky, not twiggy!)
    for &(deg, r_tip, z_tip) in &[
        (-62., 0.42, 0.72), (-25., 0.35, 0.77), (18., 0.36, 0.78), (56., 0.42, 0.72),
        (106., 0.44, 0.65), (156., 0.43, 0.64), (-150., 0.43, 0.64), (-104., 0.44, 0.65),
    ] {
        let lock = hair_lock(
            &[
                head_polar_to_hair(deg, 0.22, 0.60),
                head_polar_to_hair(deg, 0.34, 0.66),
                head_polar_to_hair(deg, r_tip, z_tip),
            ],
            0.095, 0.056, 0.14,
        );
        main.append(&lock, Mat4::IDENTITY);
    }
    // Full side & back lower layer
    for deg in [-82., -112., -144., 180., 144., 112., 82.] {
        let lock = hair_lock(
            &[
                head_polar_to_hair(deg, 0.32, 0.46),
                head_polar_to_hair(deg, 0.364, 0.26),
                head_polar_to_hair(deg, 0.342, 0.08),
            ],
            0.088, 0.042, 0.22,
        );
        sub.append(&lock, Mat4::IDENTITY);
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_quiff() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.16, 0.635, 0.320);
    let mut sub = PrimMesh::new();
    // Unified sleek swept Roblox pompadour / side-part wave (smooth continuous volume!)
    let wave = sheet(28, 18, false, |u, v| {
        // u sweeps left-to-right across the crown (-0.30 .. +0.30); v sweeps front-to-back (-0.36 .. +0.29)
        let x = -0.29 + u * 0.58;
        let y_head = -0.35 + v * 0.64;
        let arch_u = (u * PI).sin().powf(0.55);
        let arch_v = (v * PI).sin().powf(0.45);
        // Swept peak biased slightly toward the right-front for stylish side-part wave
        let crest = 0.145 * arch_u * arch_v * (1.0 - 0.32 * v) * (0.75 + 0.35 * u);
        let z_head = 0.55 + crest + 0.06 * (1.0 - v) * arch_u;
        Vec3::new(x, y_head - 0.035, z_head - 0.465)
    });
    main.append(&wave, Mat4::IDENTITY);
    // Side-part smooth fringe curl on front
    let curl = hair_lock(
        &[
            head_polar_to_hair(-38.0, 0.30, 0.58),
            head_polar_to_hair(-8.0, 0.365, 0.56),
            head_polar_to_hair(26.0, 0.360, 0.50),
            head_polar_to_hair(54.0, 0.335, 0.44),
        ],
        0.072, 0.044, 0.35,
    );
    main.append(&curl, Mat4::IDENTITY);
    for s in [-1.0_f32, 1.0] {
        let lock = hair_lock(
            &[
                head_polar_to_hair(s * 72.0, 0.318, 0.48),
                head_polar_to_hair(s * 74.0, 0.330, 0.33),
                head_polar_to_hair(s * 72.0, 0.320, 0.18),
            ],
            0.058, 0.026, 0.28,
        );
        sub.append(&lock, Mat4::IDENTITY);
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_afro() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.16, 0.640, 0.322);
    let mut sub = PrimMesh::new();
    // Lush cluster of soft curl puffs crowning top, sides, and back (keeping front face crisp!)
    let puffs: [(f32, f32, f32, f32, bool); 15] = [
        (0.0, 0.05, 0.72, 0.23, false),
        (-0.20, -0.02, 0.68, 0.20, false),
        (0.20, -0.02, 0.68, 0.20, false),
        (0.0, -0.17, 0.67, 0.19, false),
        (-0.27, 0.12, 0.56, 0.19, true),
        (0.27, 0.12, 0.56, 0.19, true),
        (-0.29, 0.10, 0.38, 0.18, true),
        (0.29, 0.10, 0.38, 0.18, true),
        (0.0, 0.26, 0.64, 0.21, false),
        (-0.18, 0.25, 0.52, 0.19, true),
        (0.18, 0.25, 0.52, 0.19, true),
        (0.0, 0.29, 0.42, 0.20, true),
        (-0.16, 0.27, 0.26, 0.17, true),
        (0.16, 0.27, 0.26, 0.17, true),
        (0.0, 0.28, 0.22, 0.18, true),
    ];
    for (x, y_head, z_head, r, dark) in puffs {
        let s = sphere(r, r * 0.96, r * 0.92, 16, 12);
        let m = trs_deg([x, y_head - 0.035, z_head - 0.465], [0.0; 3], [1.0; 3]);
        if dark { sub.append(&s, m); } else { main.append(&s, m); }
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_bob() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.06, 0.638, 0.322);
    let mut sub = PrimMesh::new();
    // Continuous smooth curved bob shell wrapping back & cheeks (no vertical strip gaps!)
    let bob_shell = sheet(44, 18, false, |u, v| {
        // Angle wraps from +54 deg (left cheek) around back (180 deg) to +306 deg (-54 deg right cheek)
        let deg = 54.0 + u * 252.0;
        let z = 0.56 - v * 0.54;
        let wave = 0.010 * (u * TAU * 4.0).sin() * (v * PI).sin();
        let belly = 0.068 * (v * PI * 0.85).sin() - 0.025 * v * v;
        head_polar_to_hair(deg, 0.322 + belly + wave, z)
    });
    main.append(&bob_shell, Mat4::IDENTITY);
    // Smooth, continuous curved curtain bangs across forehead (zero comb-teeth gaps!)
    let bangs = sheet(24, 10, false, |u, v| {
        let deg = -58.0 + u * 116.0;
        let notch = 0.022 * ((u - 0.5) * 2.0).abs().powf(0.8);
        let z = 0.56 - v * (0.125 + notch);
        let r = 0.320 + 0.030 * (v * PI * 0.85).sin();
        head_polar_to_hair(deg, r, z)
    });
    main.append(&bangs, Mat4::IDENTITY);
    // Soft cheek framing locks on left & right
    for s in [-1.0_f32, 1.0] {
        let lock = hair_lock(
            &[
                head_polar_to_hair(s * 58.0, 0.33, 0.50),
                head_polar_to_hair(s * 62.0, 0.375, 0.30),
                head_polar_to_hair(s * 56.0, 0.355, 0.06),
            ],
            0.072, 0.036, 0.35,
        );
        sub.append(&lock, Mat4::IDENTITY);
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_long_wavy() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.06, 0.640, 0.322);
    let mut sub = PrimMesh::new();
    // Smooth continuous wavy back & shoulder waterfall shell (zero gaps!)
    let long_shell = sheet(44, 24, false, |u, v| {
        let deg = 58.0 + u * 244.0;
        let z = 0.56 - v * 0.84;
        let ripple = 0.018 * (v * PI * 3.0).sin() + 0.010 * (u * TAU * 5.0).sin() * v;
        let flare = 0.075 * (v * PI * 0.65).sin() + 0.035 * v;
        head_polar_to_hair(deg, 0.322 + flare + ripple, z)
    });
    main.append(&long_shell, Mat4::IDENTITY);
    // Smooth parted curtain bangs framing forehead
    for s in [-1.0_f32, 1.0] {
        let curtain = sheet(14, 10, false, |u, v| {
            let deg = s * (4.0 + u * 56.0);
            let drop = 0.10 + 0.12 * u;
            let z = 0.57 - v * drop;
            let r = 0.322 + 0.034 * (v * PI * 0.8).sin() + 0.014 * u;
            head_polar_to_hair(deg, r, z)
        });
        main.append(&curtain, Mat4::IDENTITY);
        // Side flowing locks resting forward on shoulders
        let lock = hair_lock(
            &[
                head_polar_to_hair(s * 66.0, 0.34, 0.50),
                head_polar_to_hair(s * 70.0, 0.39, 0.22),
                head_polar_to_hair(s * 66.0, 0.40, -0.06),
                head_polar_to_hair(s * 62.0, 0.38, -0.28),
            ],
            0.084, 0.044, 0.26,
        );
        sub.append(&lock, Mat4::IDENTITY);
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb
}

fn build_hair_twintails() -> GlbBuilder {
    let mut main = hair_scalp_cap(0.10, 0.640, 0.322);
    let mut sub = PrimMesh::new();
    let mut ties = PrimMesh::new();
    // Smooth cute straight bangs (no comb gaps!)
    let bangs = sheet(24, 10, false, |u, v| {
        let deg = -54.0 + u * 108.0;
        let z = 0.56 - v * 0.135;
        let r = 0.320 + 0.028 * (v * PI * 0.85).sin();
        head_polar_to_hair(deg, r, z)
    });
    main.append(&bangs, Mat4::IDENTITY);
    // Twin side ponytails + hair ties
    for s in [-1.0_f32, 1.0] {
        let anchor = head_polar_to_hair(s * 96.0, 0.335, 0.50);
        ties.append(&torus(0.055, 0.020, 18, 10), trs_deg(anchor.to_array(), [0.0, s * 68.0, 0.0], [1.0; 3]));
        for &(dy, dz_end) in &[(-0.02, -0.18), (0.04, -0.22)] {
            let tail = hair_lock(
                &[
                    anchor,
                    anchor + Vec3::new(s * 0.14, dy + 0.04, 0.05),
                    anchor + Vec3::new(s * 0.22, dy + 0.08, -0.20),
                    anchor + Vec3::new(s * 0.19, dy + 0.06, dz_end - 0.34),
                ],
                0.080, 0.052, 0.18,
            );
            if dy > 0.0 { sub.append(&tail, Mat4::IDENTITY); } else { main.append(&tail, Mat4::IDENTITY); }
        }
    }
    let (m1, m2) = hair_mats();
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, m1);
    gb.add_zup(&sub, m2);
    gb.add_zup(&ties, GlbMaterial::matte("hair_ties", "e84664", 0.45));
    gb
}

// --- Hats (`HatAttachment` at head top `[0, 0, 0.605]`, calibrated to exact `R=0.275, Z=0.560` head!) ---

fn build_hat_baseball_cap() -> GlbBuilder {
    let mut crown = sheet(44, 18, true, |u, v| {
        let a = u * TAU;
        let phi = v * FRAC_PI_2;
        let r = 0.298 * phi.cos().max(0.0).powf(0.55);
        let z = -0.132 + 0.215 * phi.sin();
        Vec3::new(a.cos() * r, a.sin() * r, z)
    });
    crown.append(&torus(0.296, 0.012, 40, 10), trs_deg([0.0, 0.0, -0.132], [0.0; 3], [1.0; 3]));
    let mut accent = PrimMesh::new();
    accent.append(&sphere(0.024, 0.024, 0.016, 14, 10), trs_deg([0.0, 0.0, 0.088], [0.0; 3], [1.0; 3]));
    // Front curved visor sticking out towards -Y
    let visor_top = sheet(24, 8, false, |u, v| {
        let deg = (u - 0.5) * 130.0;
        let rad = deg.to_radians();
        let ext = 0.230 * v * (rad * 0.95).cos().max(0.0).powf(0.6);
        let r = 0.288 + ext;
        let droop = -0.020 * v - 0.024 * (deg / 65.0).powi(2) * v;
        Vec3::new(rad.sin() * r, -rad.cos() * r, -0.126 + droop)
    });
    let mut visor_bot = visor_top.clone();
    for p in &mut visor_bot.positions { p[2] -= 0.016; }
    for n in &mut visor_bot.normals { *n = [-n[0], -n[1], -n[2]]; }
    for t in visor_bot.indices.chunks_exact_mut(3) { t.swap(1, 2); }
    let mut visor = visor_top;
    visor.append(&visor_bot, Mat4::IDENTITY);
    accent.append(&cylinder(0.056, 0.056, 0.016, 20), trs_deg([0.0, -0.292, -0.024], [80.0, 0.0, 0.0], [1.0; 3]));

    let mut gb = GlbBuilder::new();
    gb.add_zup(&crown, GlbMaterial::matte("cap_red", "c82c36", 0.72));
    gb.add_zup(&visor, GlbMaterial::matte("cap_visor", "222836", 0.65));
    gb.add_zup(&accent, GlbMaterial::matte("cap_white", "f4f2ec", 0.65));
    gb
}

fn build_hat_beanie() -> GlbBuilder {
    let dome = sheet(44, 18, true, |u, v| {
        let a = u * TAU;
        let rib = 0.007 * (a * 18.0).sin() * (1.0 - v * 0.7);
        let phi = v * FRAC_PI_2;
        let r = (0.296 + rib) * phi.cos().max(0.0).powf(0.50);
        Vec3::new(a.cos() * r, a.sin() * r, -0.138 + 0.245 * phi.sin())
    });
    let cuff = sheet(44, 10, true, |u, v| {
        let a = u * TAU;
        let rib = 0.008 * (a * 22.0).sin();
        let bulge = 0.014 * (v * PI).sin();
        let r = 0.304 + rib + bulge;
        Vec3::new(a.cos() * r, a.sin() * r, -0.155 + 0.100 * v)
    });
    let mut pom = PrimMesh::new();
    pom.append(&sphere(0.064, 0.064, 0.060, 16, 12), trs_deg([0.0, 0.0, 0.138], [0.0; 3], [1.0; 3]));

    let mut gb = GlbBuilder::new();
    gb.add_zup(&dome, GlbMaterial::matte("beanie_navy", "2a4878", 0.86));
    gb.add_zup(&cuff, GlbMaterial::matte("beanie_cuff", "20365c", 0.88));
    gb.add_zup(&pom, GlbMaterial::matte("beanie_pom", "f2ece0", 0.90));
    gb
}

fn build_hat_bucket() -> GlbBuilder {
    let mut body = PrimMesh::new();
    body.append(&cylinder(0.298, 0.262, 0.185, 36), trs_deg([0.0, 0.0, -0.032], [0.0; 3], [1.0; 3]));
    let brim_top = sheet(44, 10, true, |u, v| {
        let a = u * TAU;
        let r = 0.292 + 0.175 * v;
        let z = -0.122 - 0.060 * v;
        Vec3::new(a.cos() * r, a.sin() * r, z)
    });
    let mut brim_bot = brim_top.clone();
    for p in &mut brim_bot.positions { p[2] -= 0.014; }
    for n in &mut brim_bot.normals { *n = [-n[0], -n[1], -n[2]]; }
    for t in brim_bot.indices.chunks_exact_mut(3) { t.swap(1, 2); }
    body.append(&brim_top, Mat4::IDENTITY);
    body.append(&brim_bot, Mat4::IDENTITY);

    let mut band = PrimMesh::new();
    band.append(&cylinder(0.302, 0.295, 0.040, 36), trs_deg([0.0, 0.0, -0.104], [0.0; 3], [1.0; 3]));

    let mut gb = GlbBuilder::new();
    gb.add_zup(&body, GlbMaterial::matte("bucket_khaki", "d8c298", 0.78));
    gb.add_zup(&band, GlbMaterial::matte("bucket_band", "3a4638", 0.72));
    gb
}

fn build_hat_crown() -> GlbBuilder {
    let mut gold = PrimMesh::new();
    gold.append(&cylinder(0.285, 0.292, 0.095, 36), trs_deg([0.0, 0.0, -0.045], [0.0; 3], [1.0; 3]));
    gold.append(&torus(0.290, 0.014, 36, 10), trs_deg([0.0, 0.0, -0.088], [0.0; 3], [1.0; 3]));
    let mut gems = PrimMesh::new();
    for k in 0..5 {
        let a = k as f32 / 5.0 * TAU - FRAC_PI_2;
        let x = a.cos() * 0.278;
        let y = a.sin() * 0.278;
        gold.append(&cylinder(0.046, 0.011, 0.130, 6), trs_deg([x, y, 0.056], [0.0; 3], [1.0; 3]));
        gold.append(&sphere(0.022, 0.022, 0.022, 12, 10), trs_deg([x, y, 0.128], [0.0; 3], [1.0; 3]));
        gems.append(&sphere(0.022, 0.022, 0.028, 12, 10), trs_deg([a.cos() * 0.296, a.sin() * 0.296, -0.045], [0.0; 3], [1.0; 3]));
    }
    let mut gb = GlbBuilder::new();
    gb.add_zup(&gold, GlbMaterial::linear("crown_gold", [0.95, 0.70, 0.16, 1.0], 0.86, 0.22));
    gb.add_zup(&gems, GlbMaterial::linear("crown_ruby", [0.85, 0.08, 0.14, 1.0], 0.10, 0.14));
    gb
}

// --- Face Glasses (`FaceFrontAttachment` at `[0, -0.315, 0.306]`; Head front is `y = -0.275`, eyes `z = 0.298`) ---

fn glasses_temples(frame: &mut PrimMesh, y_front: f32, z_eye: f32) {
    for s in [-1.0_f32, 1.0] {
        frame.append(&strap_box(Vec3::new(s * 0.205, y_front + 0.004, z_eye + 0.014), Vec3::new(s * 0.282, y_front + 0.068, z_eye + 0.014), 0.012, 0.016), Mat4::IDENTITY);
        frame.append(&strap_box(Vec3::new(s * 0.282, y_front + 0.068, z_eye + 0.014), Vec3::new(s * 0.280, y_front + 0.320, z_eye + 0.006), 0.011, 0.014), Mat4::IDENTITY);
    }
}

fn build_face_square_glasses() -> GlbBuilder {
    let z = -0.006;
    let y = 0.025; // -> y_head = -0.315 + 0.025 = -0.290 (snug 1.5 cm off nose bridge!)
    let mut frame = PrimMesh::new();
    frame.append(&box_mesh([0.058, 0.014, 0.013]), trs_deg([0.0, y, z + 0.010], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        let cx = s * 0.112;
        frame.append(&box_mesh([0.168, 0.014, 0.014]), trs_deg([cx, y, z + 0.054], [0.0; 3], [1.0; 3]));
        frame.append(&box_mesh([0.168, 0.014, 0.013]), trs_deg([cx, y, z - 0.054], [0.0; 3], [1.0; 3]));
        frame.append(&box_mesh([0.014, 0.014, 0.118]), trs_deg([cx - 0.077, y, z], [0.0; 3], [1.0; 3]));
        frame.append(&box_mesh([0.014, 0.014, 0.118]), trs_deg([cx + 0.077, y, z], [0.0; 3], [1.0; 3]));
    }
    glasses_temples(&mut frame, y, z);
    let mut gb = GlbBuilder::new();
    gb.add_zup(&frame, GlbMaterial::matte("glasses_frame", "1e222b", 0.28));
    gb
}

fn build_face_sunglasses() -> GlbBuilder {
    let z = -0.006;
    let y = 0.024;
    let mut frame = PrimMesh::new();
    let mut lens = PrimMesh::new();
    frame.append(&box_mesh([0.410, 0.018, 0.020]), trs_deg([0.0, y, z + 0.055], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        let cx = s * 0.114;
        frame.append(&box_mesh([0.174, 0.016, 0.015]), trs_deg([cx, y, z - 0.054], [0.0; 3], [1.0; 3]));
        frame.append(&box_mesh([0.016, 0.016, 0.118]), trs_deg([cx - 0.080, y, z], [0.0; 3], [1.0; 3]));
        frame.append(&box_mesh([0.016, 0.016, 0.118]), trs_deg([cx + 0.080, y, z], [0.0; 3], [1.0; 3]));
        lens.append(&box_mesh([0.148, 0.010, 0.098]), trs_deg([cx, y + 0.002, z], [0.0; 3], [1.0; 3]));
    }
    glasses_temples(&mut frame, y, z);
    let mut gb = GlbBuilder::new();
    gb.add_zup(&frame, GlbMaterial::matte("shades_frame", "16181f", 0.22));
    gb.add_zup(&lens, GlbMaterial::linear("shades_lens", [0.03, 0.04, 0.06, 0.90], 0.12, 0.06));
    gb
}

fn build_face_round_glasses() -> GlbBuilder {
    let z = -0.006;
    let y = 0.026;
    let mut frame = PrimMesh::new();
    frame.append(&box_mesh([0.056, 0.011, 0.011]), trs_deg([0.0, y, z + 0.008], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        let cx = s * 0.112;
        frame.append(&torus(0.072, 0.009, 28, 10), trs_deg([cx, y, z], [90.0, 0.0, 0.0], [1.0; 3]));
    }
    glasses_temples(&mut frame, y, z);
    let mut gb = GlbBuilder::new();
    gb.add_zup(&frame, GlbMaterial::linear("round_gold", [0.92, 0.72, 0.24, 1.0], 0.84, 0.22));
    gb
}

// --- Back Accessories (`BodyBackAttachment` at `[0, 0.245, 0.51]`) ---

fn build_back_backpack() -> GlbBuilder {
    let mut pack = PrimMesh::new();
    // Main bag sitting flush behind torso (y_rel = 0.0 .. +0.28)
    pack.append(&rounded_pill_box(0.32, 0.145, -0.34, 0.30, 0.45), trs_deg([0.0, 0.145, 0.0], [0.0; 3], [1.0; 3]));
    // Front zipped pocket
    let mut accent = PrimMesh::new();
    accent.append(&rounded_pill_box(0.24, 0.065, -0.30, 0.02, 0.48), trs_deg([0.0, 0.305, 0.0], [0.0; 3], [1.0; 3]));
    // Top flap + shoulder straps wrapping over torso front
    accent.append(&rounded_pill_box(0.325, 0.152, 0.20, 0.32, 0.45), trs_deg([0.0, 0.145, 0.0], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        let x = s * 0.27;
        accent.append(&strap_box(Vec3::new(x, 0.02, 0.36), Vec3::new(x, -0.49, 0.39), 0.075, 0.024), Mat4::IDENTITY);
        accent.append(&strap_box(Vec3::new(x, -0.495, 0.39), Vec3::new(x, -0.495, -0.34), 0.075, 0.024), Mat4::IDENTITY);
        accent.append(&strap_box(Vec3::new(x, -0.49, -0.34), Vec3::new(x, 0.02, -0.32), 0.075, 0.024), Mat4::IDENTITY);
    }
    let mut buckle = PrimMesh::new();
    buckle.append(&box_mesh([0.09, 0.03, 0.06]), trs_deg([0.0, 0.305, 0.18], [0.0; 3], [1.0; 3]));

    let mut gb = GlbBuilder::new();
    gb.add_zup(&pack, GlbMaterial::matte("pack_blue", "3662a4", 0.74));
    gb.add_zup(&accent, GlbMaterial::matte("pack_tan", "c89458", 0.72));
    gb.add_zup(&buckle, GlbMaterial::linear("pack_gold", [0.90, 0.72, 0.22, 1.0], 0.78, 0.26));
    gb
}

fn build_back_cape() -> GlbBuilder {
    let front_sheet = sheet(22, 18, false, |u, v| {
        let x = (u - 0.5) * (0.86 + 0.30 * v);
        let ripple = 0.030 * (u * PI * 3.0).sin() * v;
        let y = 0.015 + 0.175 * v + ripple;
        let z = 0.39 - 1.04 * v;
        Vec3::new(x, y, z)
    });
    let mut back_sheet = front_sheet.clone();
    for p in &mut back_sheet.positions { p[1] += 0.020; }
    for n in &mut back_sheet.normals { *n = [-n[0], -n[1], -n[2]]; }
    for t in back_sheet.indices.chunks_exact_mut(3) { t.swap(1, 2); }
    let mut cape = front_sheet;
    cape.append(&back_sheet, Mat4::IDENTITY);

    let mut clasp = PrimMesh::new();
    for s in [-1.0_f32, 1.0] {
        clasp.append(&strap_box(Vec3::new(s * 0.36, 0.01, 0.39), Vec3::new(s * 0.28, -0.49, 0.39), 0.055, 0.022), Mat4::IDENTITY);
    }
    clasp.append(&sphere(0.058, 0.026, 0.058, 14, 10), trs_deg([0.0, -0.495, 0.38], [0.0; 3], [1.0; 3]));

    let mut gb = GlbBuilder::new();
    gb.add_zup(&cape, GlbMaterial::matte("cape_crimson", "b8242e", 0.78));
    gb.add_zup(&clasp, GlbMaterial::linear("cape_gold", [0.94, 0.74, 0.22, 1.0], 0.80, 0.24));
    gb
}

fn build_back_jetpack() -> GlbBuilder {
    let mut silver = PrimMesh::new();
    let mut red = PrimMesh::new();
    let mut glow = PrimMesh::new();
    silver.append(&box_mesh([0.46, 0.14, 0.38]), trs_deg([0.0, 0.08, 0.02], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        let x = s * 0.22;
        silver.append(&cylinder(0.115, 0.115, 0.56, 20), trs_deg([x, 0.16, 0.02], [0.0; 3], [1.0; 3]));
        red.append(&sphere(0.116, 0.116, 0.11, 16, 10), trs_deg([x, 0.16, 0.30], [0.0; 3], [1.0; 3]));
        red.append(&cylinder(0.132, 0.095, 0.11, 20), trs_deg([x, 0.16, -0.30], [0.0; 3], [1.0; 3]));
        glow.append(&cylinder(0.085, 0.070, 0.05, 16), trs_deg([x, 0.16, -0.36], [0.0; 3], [1.0; 3]));
        red.append(&strap_box(Vec3::new(x, 0.02, 0.36), Vec3::new(x, -0.49, 0.38), 0.068, 0.022), Mat4::IDENTITY);
        red.append(&strap_box(Vec3::new(x, -0.495, 0.38), Vec3::new(x, -0.495, -0.30), 0.068, 0.022), Mat4::IDENTITY);
    }
    let mut gb = GlbBuilder::new();
    gb.add_zup(&silver, GlbMaterial::linear("jp_silver", [0.78, 0.80, 0.84, 1.0], 0.72, 0.28));
    gb.add_zup(&red, GlbMaterial::matte("jp_red", "c83034", 0.42));
    gb.add_zup(&glow, GlbMaterial::matte("jp_cyan", "38d8ff", 0.18));
    gb
}

// --- Neck Accessories (`NeckAttachment` at top of torso `[0, 0, 0.855 * k.torso]`) ---

fn build_neck_headphones() -> GlbBuilder {
    let mut band = PrimMesh::new();
    let mut cups = PrimMesh::new();
    // Band arching around back of neck just above the shoulders
    let arc = sheet(24, 10, false, |u, v| {
        let deg = -115.0 + u * 230.0; // back arc around +Y
        let rad = deg.to_radians();
        let a = v * TAU;
        let r_main = 0.245 + 0.020 * a.cos();
        let z = 0.032 + 0.022 * a.sin();
        Vec3::new(rad.sin() * r_main, rad.cos() * r_main, z)
    });
    band.append(&arc, Mat4::IDENTITY);
    for s in [-1.0_f32, 1.0] {
        // Earcup outer shell + padded cushion resting boldly on collarbones in front
        cups.append(&cylinder(0.095, 0.088, 0.072, 22), trs_deg([s * 0.235, -0.175, 0.058], [14.0, s * 64.0, s * -18.0], [1.0; 3]));
        band.append(&torus(0.076, 0.025, 20, 10), trs_deg([s * 0.205, -0.165, 0.058], [14.0, s * 64.0, s * -18.0], [1.0; 3]));
    }
    let mut gb = GlbBuilder::new();
    gb.add_zup(&band, GlbMaterial::matte("hp_dark", "222630", 0.48));
    gb.add_zup(&cups, GlbMaterial::matte("hp_red", "d43440", 0.36));
    gb
}

fn build_neck_scarf() -> GlbBuilder {
    let mut main = PrimMesh::new();
    let mut stripe = PrimMesh::new();
    // Thick knit ring around neck resting snugly on shoulders
    main.append(&torus(0.248, 0.078, 36, 14), trs_deg([0.0, 0.0, 0.048], [0.0; 3], [1.12, 1.02, 0.92]));
    stripe.append(&torus(0.252, 0.080, 36, 14), trs_deg([0.0, 0.0, 0.048], [0.0; 3], [1.13, 1.03, 0.32]));
    // Front hanging scarf tail over chest (-Y)
    main.append(&rounded_pill_box(0.085, 0.028, -0.44, 0.04, 0.45), trs_deg([0.11, -0.275, 0.0], [0.0, -6.0, 0.0], [1.0; 3]));
    stripe.append(&box_mesh([0.168, 0.058, 0.048]), trs_deg([0.125, -0.276, -0.34], [0.0, -6.0, 0.0], [1.0; 3]));
    let mut gb = GlbBuilder::new();
    gb.add_zup(&main, GlbMaterial::matte("scarf_red", "b82834", 0.86));
    gb.add_zup(&stripe, GlbMaterial::matte("scarf_cream", "f4ecd8", 0.86));
    gb
}
