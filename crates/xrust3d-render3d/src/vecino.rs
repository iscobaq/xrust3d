//! `vecino`: anybody else in ISCO's world. Same proportions and smooth clothes as his, dressed from `opts`:
//!
//! - `skin`: colour.
//! - `hair`: any `ugc_hair` style, `chongo` (bun), `corona` (bald on top) or `nada`; `hair_color`.
//! - `top`: `hoodie`, `sueter`, `camiseta`, `camisa`, `traje`, `vestido`, `overol`, `chaleco`, `armadura`, `capa`; `top_color`, `trim_color`.
//! - `traje` / `overol` / `chaleco` use `shirt` (and `tie`).
//! - Hats: `sombrero` (+ `banda`), `cap`, `beanie`, `gorro_panadero`, `gorra_policia`, `boina`, `sombrero_paja`, `corona`, `casco`.
//! - Accessories: `glasses`, `lentes_redondos`, `beard`, `bigote`, `mochila`, `cinturon`, `apron`, `shawl`.
//! - Narrative stains/marks: `palmas` (coloured hands), `mancha_cara`, `curita`, `mancha_ropa`.
//! - `wool`: true knits the top in thick stitches. `belly`: 0 to 1.
//! - `bottom_color`, `shoes`. The face `nada` leaves the head blank.

use crate::cast::{build_hand_prop_pieces, BoneId, BuiltActor, MeshPiece};
use crate::isco::{
    arm_items, around, beanie, cloth, crease, leg_items, lengthen, lock, ribs, sheet, smooth, soft_box, torso_items, ARM_ZONE, BUILD, LEG_ZONE,
    SLEEVE, TORSO, TORSO_ZONE, TROUSER,
};
use crate::materials::{hex_linear, surface, MaterialSpec};
use crate::mesh::{cylinder, torus, trs_deg, uv_sphere, CpuMesh, RigHeadMeshes};
use crate::models::hash01;
use crate::ugc_hair::build_ugc_anime_hair;
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::{Path, PathBuf};
use xrust3d_core::plan::ResolvedActor;

pub const KIND: &str = "vecino";
/// Name of the face that draws nothing.
pub const NO_FACE: &str = "nada";
const STRANDS: &str = "acad_hair:silver";

type Items = Vec<(CpuMesh, MaterialSpec)>;

fn put(m: &CpuMesh, loc: [f32; 3], rot: [f32; 3]) -> CpuMesh {
    let mut o = CpuMesh::new();
    o.append_transformed(m, trs_deg(loc, rot, [1.0; 3]));
    o
}

// The corona hairline ends at z=0.44 in head space. Seat the brim just
// below it, keeping the crown and ribbon relative to the same contact plane.
fn top_hat(felt: &str, ribbon: &str) -> Items {
    let seat = 0.425;
    let parts = [
        (0.480, 0.038, 0.000, felt),   // brim
        (0.338, 0.370, 0.025, felt),   // crown overlaps the brim
        (0.346, 0.065, 0.049, ribbon),
    ];
    parts.into_iter().map(|(radius, height, bottom, color)| {
        let center = seat + bottom + height * 0.5;
        let mesh = put(&cylinder(radius, height, 56), [0.0, 0.0, center], [0.0; 3]);
        (mesh, cloth(color).worn_as_hat())
    }).collect()
}

fn baker_hat(color: &str, band: &str) -> Items {
    let mut out = Vec::new();
    // Pleated headband resting snugly on the crown.
    out.push((put(&cylinder(0.326, 0.145, 48), [0.0, 0.0, 0.525], [0.0; 3]), cloth(band).worn_as_hat()));
    // Puffy gathered toque crown (organic multi-lobe pleats).
    let puff = sheet(96, 36, true, |u, v| {
        let a = u * TAU;
        let pleat = 0.022 * (a * 11.0).sin().abs() * (v * PI).sin().max(0.0);
        let profile = 0.305 + 0.125 * (v * PI).sin().max(0.0).powf(0.75) + pleat;
        let z = 0.575 + 0.325 * (v * FRAC_PI_2).sin();
        let top_close = (1.0 - smooth(0.84, 1.0, v)).max(0.015);
        Vec3::new(a.cos() * profile * top_close, a.sin() * profile * top_close, z)
    });
    out.push((puff, cloth(color).worn_as_hat()));
    out
}

fn police_cap(color: &str, badge: &str) -> Items {
    let mut out = Vec::new();
    // Band + flared peaked crown.
    out.push((put(&cylinder(0.325, 0.115, 48), [0.0, 0.0, 0.495], [0.0; 3]), cloth("1a2232").worn_as_hat()));
    let crown = sheet(72, 24, true, |u, v| {
        let a = u * TAU;
        let front_lift = (-a.sin()).max(0.0) * 0.065 * v;
        let flare = 0.322 + 0.072 * (v * 0.85 * PI).sin();
        let close = (1.0 - smooth(0.78, 1.0, v)).max(0.012);
        Vec3::new(a.cos() * flare * close, a.sin() * flare * close, 0.545 + 0.165 * v + front_lift)
    });
    out.push((crown, cloth(color).worn_as_hat()));
    // Glossy visor peak facing -Y.
    let visor = sheet(44, 12, false, |u, v| {
        let deg = (u - 0.5) * 136.0;
        let r = 0.315 + 0.220 * v * (deg.to_radians() * 1.1).cos().max(0.0).sqrt();
        around(deg, r, 0.460 - 0.048 * v - 0.025 * (deg / 68.0).powi(2))
    });
    out.push((visor, MaterialSpec::solid("15171c", 0.10, 0.22).with_clearcoat(0.85).worn_as_hat()));
    // Metallic badge & chin cord.
    out.push((put(&cylinder(0.044, 0.016, 20), [0.0, -0.342, 0.595], [78.0, 0.0, 0.0]), MaterialSpec::solid(badge, 0.80, 0.22).worn_as_hat()));
    out.push((put(&torus(0.330, 0.010, 42, 10), [0.0, 0.0, 0.482], [0.0; 3]), MaterialSpec::solid(badge, 0.72, 0.28).worn_as_hat()));
    out
}

fn beret_hat(color: &str) -> Items {
    let body = sheet(80, 32, true, |u, v| {
        let a = u * TAU;
        let b = (v - 0.5) * PI;
        let r = 0.395 * b.cos().max(0.0).powf(0.65);
        let z = 0.115 * b.sin() + 0.025 * (a * 3.0).sin() * b.cos();
        Vec3::new(a.cos() * r, a.sin() * r, z)
    });
    let mut tilted = put(&body, [0.035, 0.020, 0.605], [7.0, -14.0, 0.0]);
    tilted.append_transformed(&cylinder(0.014, 0.065, 10), trs_deg([0.055, 0.025, 0.725], [8.0, -15.0, 0.0], [1.0; 3]));
    vec![(tilted, cloth(color).worn_as_hat())]
}

fn straw_hat(straw: &str, ribbon: &str) -> Items {
    let brim = sheet(84, 16, true, |u, v| {
        let a = u * TAU;
        let r = 0.315 + 0.310 * v;
        let droop = -0.055 * v * v + 0.016 * (a * 2.0).cos() * v;
        Vec3::new(a.cos() * r, a.sin() * r, 0.480 + droop)
    });
    let mut brim_u = brim.clone();
    brim_u.vertices.iter_mut().for_each(|v| {
        v.pos[2] -= 0.016;
        v.normal = v.normal.map(|n| -n);
    });
    brim_u.indices.chunks_mut(3).for_each(|t| t.swap(1, 2));
    let crown = sheet(72, 24, true, |u, v| {
        let a = u * TAU;
        let r = (0.335 - 0.065 * v) * (1.0 - smooth(0.84, 1.0, v)).max(0.015);
        Vec3::new(a.cos() * r, a.sin() * r, 0.475 + 0.235 * v)
    });
    let band = put(&cylinder(0.338, 0.064, 52), [0.0, 0.0, 0.515], [0.0; 3]);
    let mat = || MaterialSpec::solid(straw, 0.0, 0.72).with_surface(surface::WOOD, 1.4, 0.0).worn_as_hat();
    vec![(brim, mat()), (brim_u, mat()), (crown, mat()), (band, cloth(ribbon).worn_as_hat())]
}

fn royal_crown(gold: &str, gem: &str) -> Items {
    let mut base = put(&cylinder(0.328, 0.110, 48), [0.0, 0.0, 0.560], [0.0; 3]);
    base.append_transformed(&torus(0.332, 0.016, 48, 10), trs_deg([0.0, 0.0, 0.510], [0.0; 3], [1.0; 3]));
    let mut gems = CpuMesh::new();
    for k in 0..5 {
        let a = k as f32 / 5.0 * TAU - FRAC_PI_2;
        let x = a.cos() * 0.312;
        let y = a.sin() * 0.312;
        let spike = put(&cylinder(0.048, 0.155, 6), [x, y, 0.675], [0.0, 0.0, a.to_degrees()]);
        base.append_transformed(&spike, Mat4::IDENTITY);
        base.append_transformed(&uv_sphere(0.028, [1.0; 3], 12, 10, false), trs_deg([x, y, 0.765], [0.0; 3], [1.0; 3]));
        gems.append_transformed(&uv_sphere(0.026, [1.0, 0.6, 1.2], 12, 10, false), trs_deg([a.cos() * 0.335, a.sin() * 0.335, 0.560], [0.0, 0.0, a.to_degrees()], [1.0; 3]));
    }
    vec![
        (base, MaterialSpec::solid(gold, 0.88, 0.20).with_clearcoat(0.4).worn_as_hat()),
        (gems, MaterialSpec::solid(gem, 0.15, 0.12).with_clearcoat(0.95).worn_as_hat()),
    ]
}

fn knight_helmet(steel: &str, plume: Option<&str>) -> Items {
    let dome = sheet(72, 28, true, |u, v| {
        let b = v * FRAC_PI_2;
        let r = 0.352 * b.cos().max(0.0).powf(0.62) + 0.002;
        around(u * 360.0, r, 0.355 + 0.365 * b.sin())
    });
    let mut armor = dome;
    // Brow rim + nasal guard + cheek guards.
    armor.append_transformed(&torus(0.354, 0.018, 48, 10), trs_deg([0.0, 0.0, 0.375], [0.0; 3], [1.0; 3]));
    armor.append_transformed(&soft_box([0.048, 0.030], 0.195, 0.420, 0.008, [16, 16], |_, _, _| 0.0), trs_deg([0.0, -0.355, 0.0], [0.0; 3], [1.0; 3]));
    for s in [-1.0_f32, 1.0] {
        armor.append_transformed(&soft_box([0.055, 0.180], 0.105, 0.375, 0.014, [18, 18], |_, _, _| 0.0), trs_deg([s * 0.338, -0.075, 0.0], [0.0, s * 10.0, 0.0], [1.0; 3]));
    }
    let mut out = vec![(armor, MaterialSpec::solid(steel, 0.44, 0.34).with_clearcoat(0.28).worn_as_hat())];
    if let Some(p_hex) = plume {
        // Thick, lush sculpted curved knight plume crest along the top ridge of the helmet.
        let crest = sheet(44, 24, true, |u, v| {
            let ang = (v - 0.44) * 126.0_f32.to_radians();
            let env = (v * PI).sin().max(0.0).powf(0.45);
            let a = u * TAU;
            let rad_r = 0.352 + (0.075 + 0.055 * a.sin()) * env;
            let half_w = (0.042 - 0.010 * a.sin().max(0.0)) * (0.35 + 0.65 * env);
            let x = a.cos() * half_w;
            let y = ang.sin() * rad_r;
            let z = 0.365 + ang.cos() * rad_r;
            Vec3::new(x, y, z)
        });
        out.push((crest, cloth(p_hex).worn_as_hat()));
    }
    out
}

fn backpack_items(color: &str, trim: &str) -> Items {
    let back = TORSO[1] * 0.5;
    let mut main = put(&soft_box([0.52, 0.24], 0.16, 0.72, 0.055, [60, 40], |_, _, _| 0.0), [0.0, back + 0.125, 0.0], [0.0; 3]);
    main.append_transformed(&soft_box([0.38, 0.10], 0.20, 0.44, 0.028, [36, 20], |_, _, _| 0.0), trs_deg([0.0, back + 0.255, 0.0], [0.0; 3], [1.0; 3]));
    let mut accent = put(&soft_box([0.53, 0.25], 0.62, 0.75, 0.045, [48, 16], |_, _, _| 0.0), [0.0, back + 0.125, 0.0], [0.0; 3]);
    for s in [-1.0_f32, 1.0] {
        accent.append_transformed(&soft_box([0.075, TORSO[1] + 0.055], 0.16, 0.875, 0.018, [28, 28], |_, _, _| 0.0), trs_deg([s * 0.245, 0.01, 0.0], [0.0; 3], [1.0; 3]));
    }
    let buckle = put(&soft_box([0.08, 0.03], 0.56, 0.64, 0.008, [16, 12], |_, _, _| 0.0), [0.0, back + 0.265, 0.0], [0.0; 3]);
    vec![(main, cloth(color)), (accent, cloth(trim)), (buckle, MaterialSpec::solid("d8aa4a", 0.75, 0.25))]
}

fn armor_sleeve(side: f32, steel: &str, trim: &str, under: &str, skin: &MaterialSpec) -> Items {
    let mut v = sleeve(side, true, under, trim, skin);
    let metal = || MaterialSpec::solid(steel, 0.44, 0.34).with_clearcoat(0.28);
    // Layered pauldron on upper shoulder + forearm vambrace.
    let pauldron = put(&uv_sphere(0.225, [1.02, 1.02, 0.78], 24, 16, false), [side * 0.025, 0.0, -0.055], [0.0, side * -12.0, 0.0]);
    let vambrace = soft_box([SLEEVE[0] + 0.024, SLEEVE[1] + 0.024], -0.665, -0.420, 0.032, [60, 22], |_, _, _| 0.0);
    let mut extras = vec![(pauldron, metal()), (vambrace, metal())];
    extras.iter_mut().for_each(|(m, _)| lengthen(m, ARM_ZONE, 0.753 * (BUILD.arm - 1.0)));
    v.extend(extras);
    v
}

/// Dip both hands/palms in organic wavy narrative paint, flour, soot, mud or glow (like SoyGelo!).
fn painted_palm(hex: &str) -> (CpuMesh, MaterialSpec) {
    let half_x = (SLEEVE[0] - 0.010) * 0.5;
    let half_y = (SLEEVE[1] - 0.010) * 0.5;
    let mut m = sheet(72, 22, true, |u, v| {
        let a = u * TAU;
        let sq = |x: f32| x.signum() * x.abs().powf(0.42);
        // Wavy hand-dipped drip line along the upper edge (`v = 1.0`).
        let wave = 0.024 * (a * 3.0 + 0.5).sin() + 0.014 * (a * 5.0 - 0.8).cos();
        let top_z = -0.685 + wave;
        let bot_z = -0.838;
        let z = bot_z + (top_z - bot_z) * v;
        let close = (1.0 - smooth(0.0, 0.08, 1.0 - v) * 0.0) * smooth(0.0, 0.06, v).max(0.04);
        let r_scale = if v < 0.06 { close } else { 1.0 };
        Vec3::new(sq(a.cos()) * half_x * r_scale, sq(a.sin()) * half_y * r_scale, z)
    });
    // Close bottom palm face cleanly.
    m.append_transformed(&soft_box([SLEEVE[0] - 0.014, SLEEVE[1] - 0.014], -0.838, -0.785, 0.032, [36, 12], |_, _, _| 0.0), Mat4::IDENTITY);
    lengthen(&mut m, ARM_ZONE, 0.753 * (BUILD.arm - 1.0));
    (m, MaterialSpec::solid(hex, 0.0, 0.62))
}

fn pattern_surface(name: Option<&str>) -> Option<u32> {
    match name? {
        "rayas" | "stripes" => Some(surface::STRIPES),
        "cuadros" | "plaid" | "gingham" => Some(surface::PLAID),
        "flores" | "floral" => Some(surface::FLORAL),
        _ => None,
    }
}

#[test]
fn top_hat_sits_on_the_hair_and_carries_its_ribbon() {
    let hat = top_hat("963516", "f7c45a");
    let span = |mesh: &CpuMesh| mesh.vertices.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| {
        (lo.min(v.pos[2]), hi.max(v.pos[2]))
    });
    let (base, top) = span(&hat[0].0);
    let hairline = span(&combed(true)).1;
    assert!(base < hairline && hairline < top, "brim must overlap the corona hairline");
    let (crown_base, crown_top) = span(&hat[1].0);
    let (band_base, band_top) = span(&hat[2].0);
    assert!(base < crown_base && crown_base < top);
    assert!(top < band_base && band_top < crown_top);
    assert!(hat.iter().all(|(_, material)| material.hat));
}

/// Hair combed back over the skull, from a hairline that is low behind and high in front.
fn combed(bald: bool) -> CpuMesh {
    sheet(240, 60, true, |u, v| {
        let deg = u * 360.0 - 180.0;
        let front = 1.0 - smooth(28.0, 86.0, deg.abs());
        let low = 0.10 + 0.38 * front + 0.05 * smooth(60.0, 95.0, deg.abs()) * (1.0 - smooth(95.0, 130.0, deg.abs()));
        let a = v * FRAC_PI_2;
        // Fine grooves that follow the comb.
        let comb = 0.0055 * ((deg * 0.62 + 4.0 * (v * 3.0).sin()).sin().abs().powf(0.6) - 0.5) * (1.0 - smooth(0.80, 1.0, v));
        let lift = 0.026 * (v * PI).sin() + 0.012;
        if bald {
            // Only a horseshoe of hair remains.
            let r = 0.302 + 0.030 * (v * PI).sin() * (1.0 - front) + comb * (1.0 - front);
            return around(deg, r, 0.08 + (0.36 - 0.30 * front) * v + 0.30 * front);
        }
        let r = (0.300 + lift + comb) * a.cos().max(0.0).powf(0.34);
        around(deg, r + 0.0015, low + (0.668 - low) * a.sin().powf(0.9))
    })
}

fn bun(out: &mut CpuMesh) {
    let ball = sheet(90, 40, true, |u, v| {
        let (a, b) = (u * TAU, (v - 0.5) * PI);
        // Coiled strand.
        let coil = 0.010 * ((v * 9.0 * PI + a).sin().abs().powf(0.7) - 0.5) * b.cos();
        let r = 0.150 + coil;
        Vec3::new(a.cos() * b.cos() * r, a.sin() * b.cos() * r, b.sin() * r * 0.92)
    });
    out.append_transformed(&ball, trs_deg([0.0, 0.10, 0.735], [-24.0, 0.0, 0.0], [1.0; 3]));
    // Loose locks by the ears and at the fringe.
    for s in [-1.0_f32, 1.0] {
        out.append_transformed(&lock([around(s * 62.0, 0.315, 0.50), around(s * 70.0, 0.352, 0.38), around(s * 72.0, 0.350, 0.22), around(s * 64.0, 0.335, 0.08)], 0.034, 0.016, 0.2), Mat4::IDENTITY);
        out.append_transformed(&lock([around(s * 5.0, 0.300, 0.610), around(s * 24.0, 0.338, 0.560), around(s * 44.0, 0.345, 0.490), around(s * 62.0, 0.338, 0.400)], 0.060, 0.024, 0.3), Mat4::IDENTITY);
    }
}

fn hair_items(out: &mut Vec<(BoneId, MeshPiece)>, style: &str, hex: &str, textures: &mut Vec<(String, PathBuf, bool)>) {
    let c = hex_linear(hex);
    textures.push((STRANDS.into(), PathBuf::new(), false));
    let strands = MaterialSpec::textured(hex, STRANDS, 0.0, 0.58).with_surface(surface::SKIN, 1.0, 0.0).worn_as_hair();
    match style {
        "nada" => {}
        "chongo" | "corona" => {
            let mut m = combed(style == "corona");
            if style == "chongo" {
                bun(&mut m);
            }
            out.push((BoneId::Head, MeshPiece { mesh: m, mat: strands, local_mat: Mat4::IDENTITY }));
        }
        _ => {
            let from = out.len();
            let mut own = Vec::new();
            build_ugc_anime_hair(out, style, &mut own);
            for (_, p) in &mut out[from..] {
                p.mat.hair = true;
                // Silver strands dyed in the colour asked for; the shading between layers stays.
                if p.mat.texture.is_some() {
                    p.mat.texture = Some(STRANDS.into());
                }
                for i in 0..3 {
                    p.mat.base_color[i] = c[i] * (0.35 + 0.65 * p.mat.base_color[i]);
                }
            }
        }
    }
}

pub(crate) fn body_folds(belly: f32) -> impl Fn(Vec3, Vec2, f32) -> f32 {
    move |p, n, _| {
        let (q, m) = (Vec2::new(p.x, p.z), Vec2::new(-p.x, p.z));
        let f = crease(q, [0.35, 0.68], [0.18, 0.55], 0.034) * 0.8
            + crease(m, [0.35, 0.60], [0.22, 0.48], 0.030) * 0.8
            + crease(q, [0.36, 0.26], [0.10, 0.20], 0.030) * 0.7
            + crease(m, [0.36, 0.20], [0.06, 0.13], 0.028) * 0.7;
        let round = belly * 0.17 * (-((p.z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (p.x / 0.40).powi(2)).max(0.0);
        f * 0.0055 * n.y.abs() + if n.y < 0.0 { round * n.y.abs() } else { 0.0 } + belly * 0.02 * n.x.abs()
    }
}

/// Short or long sleeve over a bare arm.
pub(crate) fn sleeve(side: f32, long: bool, main: &str, trim: &str, skin: &MaterialSpec) -> Items {
    let end = if long { -0.655 } else { -0.335 };
    let folds = move |p: Vec3, n: Vec2, _: f32| {
        let q = Vec2::new(p.x * side, p.z);
        let f = crease(q, [0.17, -0.10], [0.02, -0.22], 0.032) + crease(q, [-0.17, -0.42], [0.04, -0.50], 0.030) + crease(q, [0.17, -0.52], [-0.05, -0.58], 0.026);
        f * 0.005 * n.y.abs()
    };
    let mut v = vec![
        (soft_box(SLEEVE, end, 0.0, 0.036, [120, 70], folds), cloth(main)),
        (soft_box([SLEEVE[0] - 0.022, SLEEVE[1] - 0.022], -0.830, end + 0.03, 0.036, [90, 50], |_, _, _| 0.0), skin.clone()),
        (soft_box([SLEEVE[0] + 0.008, SLEEVE[1] + 0.008], end - 0.012, end + 0.055, 0.030, [300, 18], |_, _, arc| if long { 0.0035 * ribs(arc, 0.0225) } else { 0.0 }), cloth(trim)),
    ];
    v.iter_mut().for_each(|(m, _)| lengthen(m, ARM_ZONE, 0.753 * (BUILD.arm - 1.0)));
    v
}

/// Skirt hanging from the waist (torso space), flared with soft pleats.
fn skirt(hex: &str, trim: &str) -> Items {
    let shape = |z0: f32, z1: f32, out: f32| {
        sheet(220, 40, true, move |u, v| {
            let a = u * TAU;
            let z = z1 + (z0 - z1) * v;
            let t = (0.20 - z) / 0.78;
            let flare = 0.205 * t.max(0.0).powf(0.9);
            let pleat = 0.016 * (a * 11.0).sin() * smooth(0.10, 0.75, t);
            // Rounded box section that becomes rounder as it opens.
            let e = 0.42 + 0.36 * t.clamp(0.0, 1.0);
            let sq = |x: f32| x.signum() * x.abs().powf(e);
            let (hx, hy) = (TORSO[0] * 0.5 + 0.014 + flare + pleat + out, TORSO[1] * 0.5 + 0.014 + flare + pleat + out);
            Vec3::new(sq(a.cos()) * hx, sq(a.sin()) * hy, z)
        })
    };
    vec![(shape(-0.56, 0.22, 0.0), cloth(hex)), (shape(-0.575, -0.515, 0.006), cloth(trim))]
}

fn bare_leg(build: crate::rig::Build, hex: &str, shoes: &str) -> Items {
    let mut v = vec![(soft_box([TROUSER[0] - 0.02, TROUSER[1] - 0.02], -0.76, 0.0, 0.036, [100, 60], |_, _, _| 0.0), cloth(hex))];
    v.iter_mut().for_each(|(m, _)| lengthen(m, LEG_ZONE, build.hip() - 0.86));
    v.extend(leg_items(build, 1.0, ["ffffff", shoes]).into_iter().skip(1).take(2));
    v
}

pub fn try_build(
    spec: &ResolvedActor,
    stage_origin: Vec3,
    rig_heads: &HashMap<String, RigHeadMeshes>,
    faces_dir: &Path,
    textures: &mut Vec<(String, PathBuf, bool)>,
) -> Option<BuiltActor> {
    if spec.kind != KIND {
        return None;
    }
    let text = |k: &str, d: &str| spec.opts.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
    let maybe = |k: &str| spec.opts.get(k).and_then(|v| v.as_str()).map(String::from);
    let belly = spec.opts.get("belly").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let (skin_hex, top) = (text("skin", "f0c4a0"), text("top", "camiseta"));
    let (main, trim) = (text("top_color", "3f7fc4"), text("trim_color", "2b5c94"));
    let (bottom, shoes) = (text("bottom_color", "36404f"), text("shoes", "ece8e0"));
    let skin = MaterialSpec::skin(&skin_hex);
    let head = rig_heads.get("dante_blue").or_else(|| rig_heads.values().next())?;

    let wool = spec.opts.get("wool").and_then(|v| v.as_bool()).unwrap_or(false);
    let top_pat = pattern_surface(maybe("pattern").as_deref());
    let top_pat_col = text("pattern_color", "fffaf2");
    let bot_pat = pattern_surface(maybe("bottom_pattern").as_deref());
    let bot_pat_col = text("bottom_pattern_color", "d8e8f8");
    let main_cloth_hex = hex_linear(&main);
    let bot_cloth_hex = hex_linear(&bottom);
    let close_rgb = |a: [f32; 4], b: [f32; 4]| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 0.05;
    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();
    let mut add = |bone: BoneId, items: Items| {
        let knitted = wool && matches!(bone, BoneId::Torso | BoneId::ArmL | BoneId::ArmR);
        let is_top_bone = matches!(bone, BoneId::Torso | BoneId::ArmL | BoneId::ArmR);
        let is_leg_bone = matches!(bone, BoneId::LegL | BoneId::LegR);
        pieces.extend(items.into_iter().map(|(mesh, mut mat)| {
            if mat.surface == surface::CLOTH {
                if knitted {
                    (mat.surface, mat.detail_scale) = (surface::KNIT, 1.0);
                } else if is_top_bone && top_pat.is_some() && close_rgb(mat.base_color, main_cloth_hex) {
                    mat = MaterialSpec::patterned_cloth(&main, top_pat.unwrap(), &top_pat_col, 1.0);
                } else if is_leg_bone && bot_pat.is_some() && close_rgb(mat.base_color, bot_cloth_hex) {
                    mat = MaterialSpec::patterned_cloth(&bottom, bot_pat.unwrap(), &bot_pat_col, 1.0);
                }
            }
            crate::models::anchor_surface(&mut mat);
            (bone, MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY })
        }));
    };

    let (mut torso, mut strings): (Items, Items) = (Vec::new(), Vec::new());
    let front = -TORSO[1] * 0.5;
    if top == "hoodie" {
        torso_items(&mut torso, &mut strings, [&main, &trim]);
    } else {
        torso.push((soft_box(TORSO, 0.0, 0.850, 0.040, [180, 100], body_folds(belly)), cloth(&main)));
        torso.push((soft_box([0.27, 0.25], 0.80, 0.895, 0.10, [60, 20], |_, _, _| 0.0), skin.clone()));
        let neck = |r: f32| {
            let mut m = CpuMesh::new();
            m.append_transformed(&torus(0.205, r, 40, 12), trs_deg([0.0, 0.0, 0.853], [0.0; 3], [1.0, 0.86, 0.8]));
            m
        };
        match top.as_str() {
            "traje" => {
                // All pieces follow the belly of the jacket in torso space.
                let front_at = |x: f32, z: f32| {
                    let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
                    front - 0.012 - belly * 0.17 * round
                };
                let insert = sheet(30, 30, false, |u, v| {
                    let z = 0.845 - 0.52 * v;
                    let x = (u - 0.5) * (0.36 - 0.357 * v);
                    Vec3::new(x, front_at(x, z), z)
                });
                torso.push((insert, cloth(&text("shirt", "fffaf2"))));
                let tie = text("tie", "922c36");
                let silk = sheet(20, 32, false, |u, v| {
                    let x = (u - 0.5) * (0.049 + 0.058 * v);
                    let z = 0.815 - 0.37 * v - (0.046 - x.abs()) * v.powi(6);
                    Vec3::new(x, front_at(x, z) - 0.012, z)
                });
                torso.push((silk, cloth(&tie)));
                for side in [-1.0_f32, 1.0] {
                    let lapel = sheet(16, 40, false, |u, v| {
                        let z = 0.85 - 0.53 * v;
                        let notch = (1.0 - ((v - 0.2) * 20.0).abs()).max(0.0);
                        let x = side * (0.16 + u * (0.132 - 0.077 * notch)) * (1.0 - 0.98 * v);
                        Vec3::new(x, front_at(x, z) - 0.016 - 0.01 * (u * PI).sin(), z)
                    });
                    torso.push((lapel, cloth(&trim)));
                }
                if let Some(sash) = maybe("banda_alcalde") {
                    let side = if spec.opts.get("lado_banda").and_then(|v| v.as_i64()) == Some(-1) { -1.0 } else { 1.0 };
                    let edge = text("borde_banda", "f7cc55");
                    for (left, right, hue) in [(-0.085, -0.049, &edge), (-0.049, 0.049, &sash), (0.049, 0.085, &edge)] {
                        let band = sheet(10, 48, false, |u, v| {
                            let z = 0.854 - 0.798 * v;
                            let x = side * (-0.25 + 0.514 * v + left + (right-left)*u);
                            Vec3::new(x, front_at(x, z) - 0.035, z)
                        });
                        torso.push((band, cloth(hue)));
                    }
                    let (x, z) = (side * 0.237, 0.10);
                    for (r, d, tint) in [(0.081, 0.044, &edge), (0.052, 0.052, &main)] {
                        let medal = put(&cylinder(r, 0.014, 32), [x, front_at(x, z) - d, z], [90.0, 0.0, 0.0]);
                        torso.push((medal, MaterialSpec::solid(tint, 0.55, 0.32)));
                    }
                }
                for z in [0.12, 0.255] {
                    let button = put(&cylinder(0.021, 0.012, 16), [0.0, front_at(0.0, z), z], [90.0, 0.0, 0.0]);
                    torso.push((button, MaterialSpec::solid("d9a958", 0.62, 0.3)));
                }
            }
            "camisa" => {
                for s in [-1.0_f32, 1.0] {
                    // Collar points and button line.
                    let flap = sheet(20, 12, false, |u, v| {
                        let x = s * (0.02 + 0.19 * u);
                        Vec3::new(x, front - 0.020 - 0.006 * (v * PI).sin() + 0.09 * u * u, 0.872 - 0.02 * u - (0.12 - 0.07 * u) * v)
                    });
                    torso.push((flap, cloth(&trim)));
                }
                torso.push((put(&soft_box([0.075, 0.02], 0.02, 0.80, 0.008, [24, 30], |_, _, _| 0.0), [0.0, front - 0.002 - belly * 0.12, 0.0], [0.0; 3]), cloth(&trim)));
                let mut b = CpuMesh::new();
                for k in 0..4 {
                    let z = 0.17 + 0.17 * k as f32;
                    let out = belly * 0.17 * (-((z - 0.30_f32) / 0.26).powi(2)).exp();
                    b.append_transformed(&cylinder(0.017, 0.012, 16), trs_deg([0.0, front - 0.018 - out.max(belly * 0.12), z], [90.0, 0.0, 0.0], [1.0; 3]));
                }
                torso.push((b, MaterialSpec::solid("f6f1e6", 0.0, 0.35)));
            }
            "vestido" => {
                torso.push((neck(0.034), cloth(&trim)));
                // Cute rounded Peter Pan collar tabs + pearl buttons (SoyGelo storybook style!).
                for s in [-1.0_f32, 1.0] {
                    let tab = sheet(22, 12, false, |u, v| {
                        let a = u * PI;
                        let x = s * (0.015 + 0.195 * (0.5 - 0.5 * a.cos()));
                        let drop = 0.088 * a.sin() * v;
                        Vec3::new(x, front - 0.016 - 0.008 * v + 0.05 * u * u, 0.858 - drop)
                    });
                    torso.push((tab, cloth(&text("shirt", "fffaf2"))));
                }
                for k in 0..3 {
                    let z = 0.36 + 0.14 * k as f32;
                    torso.push((put(&cylinder(0.018, 0.012, 14), [0.0, front - 0.016, z], [90.0, 0.0, 0.0]), MaterialSpec::solid("fffaf2", 0.0, 0.36)));
                }
                torso.extend(skirt(&main, &trim));
                torso.push((soft_box([TORSO[0] + 0.024, TORSO[1] + 0.024], 0.17, 0.245, 0.045, [120, 16], |_, _, _| 0.0), cloth(&trim)));
            }
            "chef" => {
                // Iconic double-breasted chef/baker jacket with neckerchief & 6 buttons (SoyGelo style!).
                let front_at = |x: f32, z: f32| {
                    let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
                    front - 0.014 - belly * 0.17 * round
                };
                // Knotted neckerchief collar.
                torso.push((neck(0.042), cloth(&trim)));
                let knot = put(&uv_sphere(0.055, [1.2, 0.7, 0.9], 16, 12, false), [0.0, front_at(0.0, 0.79) - 0.020, 0.79], [0.0; 3]);
                let tail_l = put(&soft_box([0.058, 0.020], -0.14, 0.0, 0.008, [12, 12], |_, _, _| 0.0), [-0.04, front_at(-0.04, 0.72) - 0.018, 0.78], [0.0, -18.0, 0.0]);
                let tail_r = put(&soft_box([0.058, 0.020], -0.14, 0.0, 0.008, [12, 12], |_, _, _| 0.0), [0.04, front_at(0.04, 0.72) - 0.018, 0.78], [0.0, 18.0, 0.0]);
                torso.push((knot, cloth(&trim)));
                torso.push((tail_l, cloth(&trim)));
                torso.push((tail_r, cloth(&trim)));
                // Double-breasted flap + 2 columns x 3 buttons.
                let mut btns = CpuMesh::new();
                for s in [-0.11_f32, 0.11] {
                    for k in 0..3 {
                        let z = 0.24 + 0.16 * k as f32;
                        btns.append_transformed(&cylinder(0.020, 0.014, 16), trs_deg([s, front_at(s, z) - 0.010, z], [90.0, 0.0, 0.0], [1.0; 3]));
                    }
                }
                torso.push((btns, MaterialSpec::solid(&trim, 0.15, 0.35)));
            }
            "overol" => {
                // Inner shirt underneath + denim/canvas overall bib, straps, pocket and brass buttons.
                let inner = text("shirt", &trim);
                torso[0].1 = cloth(&inner);
                torso.push((neck(0.034), cloth(&inner)));
                let front_at = |x: f32, z: f32| {
                    let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
                    front - 0.014 - belly * 0.17 * round
                };
                // Lower waist wrap matching trousers/overalls.
                torso.push((soft_box([TORSO[0] + 0.022, TORSO[1] + 0.022], -0.01, 0.24, 0.042, [120, 24], body_folds(belly)), cloth(&main)));
                // Front bib & back bib.
                let bib = sheet(32, 26, false, |u, v| {
                    let x = (u - 0.5) * 0.54;
                    let z = 0.22 + 0.44 * v;
                    Vec3::new(x, front_at(x, z) - 0.008, z)
                });
                torso.push((bib, cloth(&main)));
                torso.push((put(&soft_box([0.52, 0.024], 0.22, 0.62, 0.010, [30, 20], |_, _, _| 0.0), [0.0, TORSO[1] * 0.5 + 0.012, 0.0], [0.0; 3]), cloth(&main)));
                // Front pocket.
                torso.push((put(&soft_box([0.28, 0.022], 0.34, 0.54, 0.010, [28, 18], |_, _, _| 0.0), [0.0, front_at(0.0, 0.44) - 0.018, 0.0], [0.0; 3]), cloth(&main)));
                // Shoulder straps + brass buttons.
                for s in [-1.0_f32, 1.0] {
                    torso.push((put(&soft_box([0.088, TORSO[1] + 0.048], 0.56, 0.876, 0.016, [24, 24], |_, _, _| 0.0), [s * 0.205, 0.0, 0.0], [0.0; 3]), cloth(&main)));
                    torso.push((put(&cylinder(0.024, 0.014, 16), [s * 0.205, front_at(s * 0.205, 0.62) - 0.022, 0.62], [90.0, 0.0, 0.0]), MaterialSpec::solid("e2b24c", 0.78, 0.24)));
                }
            }
            "chaleco" => {
                // Crisp collared shirt underneath + buttoned waistcoat vest.
                let inner = text("shirt", "f7f3eb");
                torso.push((neck(0.032), cloth(&inner)));
                let front_at = |x: f32, z: f32| {
                    let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
                    front - 0.012 - belly * 0.17 * round
                };
                let v_shirt = sheet(28, 28, false, |u, v| {
                    let z = 0.855 - 0.42 * v;
                    let x = (u - 0.5) * (0.34 - 0.33 * v);
                    Vec3::new(x, front_at(x, z), z)
                });
                torso.push((v_shirt, cloth(&inner)));
                for s in [-1.0_f32, 1.0] {
                    let collar = sheet(18, 12, false, |u, v| {
                        let x = s * (0.02 + 0.18 * u);
                        Vec3::new(x, front - 0.022 + 0.08 * u * u, 0.870 - 0.02 * u - (0.11 - 0.06 * u) * v)
                    });
                    torso.push((collar, cloth(&inner)));
                    torso.push((put(&soft_box([0.16, 0.016], 0.14, 0.21, 0.006, [18, 10], |_, _, _| 0.0), [s * 0.20, front_at(s * 0.20, 0.18) - 0.012, 0.0], [0.0; 3]), cloth(&trim)));
                }
                for k in 0..3 {
                    let z = 0.14 + 0.12 * k as f32;
                    torso.push((put(&cylinder(0.018, 0.012, 16), [0.0, front_at(0.0, z) - 0.014, z], [90.0, 0.0, 0.0]), MaterialSpec::solid("d8a94a", 0.65, 0.28)));
                }
            }
            "armadura" => {
                // Sculpted stylized steel breastplate + ridge + belt + gold clasp (readable even at night!).
                torso[0].1 = MaterialSpec::solid(&main, 0.44, 0.34).with_clearcoat(0.25);
                torso.push((neck(0.038), MaterialSpec::solid(&trim, 0.58, 0.28)));
                let plate = put(&soft_box([0.64, 0.06], 0.26, 0.78, 0.028, [44, 30], |p, _, _| 0.018 * (1.0 - (p.x / 0.34).powi(2)).max(0.0)), [0.0, front - 0.026 - belly * 0.14, 0.0], [0.0; 3]);
                torso.push((plate, MaterialSpec::solid(&main, 0.48, 0.30).with_clearcoat(0.32)));
                // Gold belt & buckle.
                torso.push((soft_box([TORSO[0] + 0.034, TORSO[1] + 0.034], 0.06, 0.16, 0.030, [96, 14], |_, _, _| 0.0), cloth("4a2e1e")));
                torso.push((put(&soft_box([0.13, 0.03], 0.055, 0.165, 0.010, [18, 12], |_, _, _| 0.0), [0.0, front - 0.030 - belly * 0.12, 0.0], [0.0; 3]), MaterialSpec::solid(&trim, 0.70, 0.24)));
            }
            "capa" => {
                // Tunic + high draped traveler mantle + metallic chest clasp (pairs with dynamic cape VFX!).
                torso.push((neck(0.042), cloth(&trim)));
                let mantle = sheet(180, 28, true, |u, v| {
                    let a = u * TAU;
                    let sq = |x: f32, e: f32| x.signum() * x.abs().powf(e);
                    let z = 0.875 - 0.275 * v;
                    let open = smooth(0.0, 0.55, v);
                    let wave = 0.012 * (a * 6.0).sin() * open;
                    let hx = 0.24 + (TORSO[0] * 0.5 + 0.065 - 0.24) * open + wave;
                    let hy = 0.21 + (TORSO[1] * 0.5 + 0.055 - 0.21) * open + wave;
                    Vec3::new(sq(a.cos(), 0.52) * hx, sq(a.sin(), 0.52) * hy, z)
                });
                torso.push((mantle, cloth(&trim)));
                torso.push((put(&cylinder(0.040, 0.016, 20), [0.0, front - 0.072, 0.725], [90.0, 0.0, 0.0]), MaterialSpec::solid("e6b84c", 0.82, 0.22)));
                torso.push((soft_box([TORSO[0] + 0.026, TORSO[1] + 0.026], 0.08, 0.165, 0.032, [96, 14], |_, _, _| 0.0), cloth("3e2a1e")));
            }
            _ => {
                torso.push((neck(0.036), cloth(&trim)));
                let hem = [TORSO[0] + 0.012 + belly * 0.05, TORSO[1] + 0.012 + belly * 0.05];
                let long = top == "sueter";
                torso.push((soft_box(hem, -0.004, 0.075, 0.048, [420, 20], move |_, _, arc| if long { 0.004 * ribs(arc, 0.0235) } else { 0.0 }), cloth(&trim)));
            }
        }
    }
    if let Some(hex) = maybe("cinturon") {
        torso.push((soft_box([TORSO[0] + 0.028, TORSO[1] + 0.028], 0.04, 0.135, 0.032, [96, 14], |_, _, _| 0.0), cloth(&hex)));
        torso.push((put(&soft_box([0.115, 0.026], 0.035, 0.140, 0.008, [16, 12], |_, _, _| 0.0), [0.0, front - 0.028 - belly * 0.12, 0.0], [0.0; 3]), MaterialSpec::solid("dfb14a", 0.78, 0.24)));
    }
    if let Some(hex) = maybe("mochila") {
        torso.extend(backpack_items(&hex, &trim));
    }
    if let Some(hex) = maybe("mancha_ropa") {
        // Organic splash/stain patch on chest (flour, soup, paint, soot) respecting belly curvature.
        let stain = sheet(32, 24, false, |u, v| {
            let a = u * TAU;
            let r = v * (0.14 + 0.038 * (a * 3.0 + 0.7).sin() + 0.022 * (a * 5.0 - 1.1).cos());
            let x = 0.06 + a.cos() * r * 1.15;
            let z = 0.44 + a.sin() * r * 0.95;
            let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
            let y = front - 0.017 - belly * 0.17 * round;
            Vec3::new(x, y, z)
        });
        torso.push((stain, MaterialSpec::solid(&hex, 0.0, 0.62)));
    }
    if let Some(hex) = maybe("apron") {
        // Fitted curved apron hugging the belly & waist cleanly (never floating flat!).
        let apron_mesh = sheet(44, 36, false, |u, v| {
            let x = (u - 0.5) * 0.56;
            let z = 0.62 - 0.88 * v;
            let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
            let y = front - 0.018 - belly * 0.17 * round - 0.008 * (u * PI).sin();
            Vec3::new(x, y, z)
        });
        let pocket = sheet(24, 16, false, |u, v| {
            let x = (u - 0.5) * 0.28;
            let z = 0.24 - 0.16 * v;
            let round = (-((z - 0.30) / 0.26).powi(2)).exp() * (1.0 - (x / 0.40).powi(2)).max(0.0);
            let y = front - 0.028 - belly * 0.17 * round;
            Vec3::new(x, y, z)
        });
        torso.push((apron_mesh, cloth(&hex)));
        torso.push((pocket, cloth(&trim)));
        torso.push((soft_box([TORSO[0] + 0.026, TORSO[1] + 0.026], 0.24, 0.30, 0.030, [96, 10], |_, _, _| 0.0), cloth(&hex)));
    }
    if let Some(hex) = maybe("shawl") {
        // Knitted shawl that ends in a point on the chest and on the back.
        let wrap = |lo: f32, grow: f32| {
            sheet(260, 40, true, move |u, v| {
                let a = u * TAU;
                let sq = |x: f32, e: f32| x.signum() * x.abs().powf(e);
                let point = a.sin().abs().powf(5.0);
                let bottom = 0.60 - 0.30 * point + lo;
                let z = 0.885 + (bottom - 0.885) * v;
                let open = smooth(0.0, 0.45, v);
                let knit = 0.006 * ((a * 60.0).sin() * (v * 70.0).sin()) + 0.012 * (a * 7.0 + v * 5.0).sin() * open;
                let (hx, hy) = (0.21 + (TORSO[0] * 0.5 + 0.075 - 0.21) * open + grow + knit, 0.19 + (TORSO[1] * 0.5 + 0.060 - 0.19) * open + grow + knit);
                Vec3::new(sq(a.cos(), 0.55) * hx, sq(a.sin(), 0.55) * hy, z + 0.02 * (1.0 - open))
            })
        };
        torso.push((wrap(0.0, 0.0), cloth(&hex)));
        // Fringe.
        let mut m = CpuMesh::new();
        for k in 0..46 {
            let a = (k as f32 + 0.5) / 46.0 * TAU;
            let sq = |x: f32| x.signum() * x.abs().powf(0.55);
            let z = 0.60 - 0.30 * a.sin().abs().powf(5.0);
            m.append_transformed(&cylinder(0.009, 0.085, 8), trs_deg([sq(a.cos()) * (TORSO[0] * 0.5 + 0.072), sq(a.sin()) * (TORSO[1] * 0.5 + 0.058), z - 0.035], [0.0; 3], [1.0; 3]));
        }
        torso.push((m, cloth("fff6ea")));
        torso.push((put(&uv_sphere(0.034, [1.0, 0.5, 1.0], 18, 12, false), [0.0, front - 0.085, 0.70], [0.0; 3]), MaterialSpec::solid("d9a93a", 0.3, 0.28).with_clearcoat(0.7)));
    }
    let extra = 0.855 * (BUILD.torso - 1.0);
    torso.iter_mut().for_each(|(m, _)| lengthen(m, TORSO_ZONE, extra));
    strings.iter_mut().flat_map(|(m, _)| &mut m.vertices).for_each(|v| v.pos[2] += extra);
    add(BoneId::Torso, torso);
    add(BoneId::ScarfSec, strings);
    for (bone, s) in [(BoneId::ArmL, -1.0), (BoneId::ArmR, 1.0)] {
        let mut arm = match top.as_str() {
            "hoodie" => arm_items(s, [&main, &trim], skin.clone()),
            "overol" => {
                let inner = text("shirt", &trim);
                sleeve(s, false, &inner, &inner, &skin)
            }
            "chaleco" => {
                let inner = text("shirt", "f7f3eb");
                sleeve(s, true, &inner, &inner, &skin)
            }
            "armadura" => armor_sleeve(s, &main, &trim, &text("shirt", "38404d"), &skin),
            "capa" => sleeve(s, true, &main, &trim, &skin),
            "chef" => sleeve(s, true, &main, &trim, &skin),
            _ => sleeve(s, matches!(top.as_str(), "sueter" | "camisa" | "traje") || maybe("shawl").is_some(), &main, &trim, &skin),
        };
        if let Some(hex) = maybe("palmas") {
            arm.push(painted_palm(&hex));
        }
        add(bone, arm);
    }
    let build = crate::rig::Build::of_actor(spec);
    for (bone, s) in [(BoneId::LegL, -1.0), (BoneId::LegR, 1.0)] {
        add(bone, if top == "vestido" { bare_leg(build, &bottom, &shoes) } else { leg_items(build, s, [&bottom, &shoes]) });
    }

    let mut on_head: Items = vec![(head.head_mesh.clone(), skin)];
    if let Some(hex) = maybe("glasses") {
        let mut m = CpuMesh::new();
        for s in [-1.0_f32, 1.0] {
            m.append_transformed(&torus(0.088, 0.0095, 36, 10), trs_deg([s * 0.122, -0.318, 0.300], [90.0, 0.0, s * 14.0], [1.0; 3]));
            m.append_transformed(&cylinder(0.008, 0.26, 10), trs_deg([s * 0.262, -0.190, 0.318], [84.0, 0.0, s * -24.0], [1.0; 3]));
        }
        m.append_transformed(&cylinder(0.008, 0.075, 10), trs_deg([0.0, -0.334, 0.312], [0.0, 90.0, 0.0], [1.0; 3]));
        on_head.push((m, MaterialSpec::solid(&hex, 0.25, 0.28).with_clearcoat(0.7)));
    }
    if let Some(hex) = maybe("lentes_redondos") {
        let mut frames = CpuMesh::new();
        let mut lenses = CpuMesh::new();
        for s in [-1.0_f32, 1.0] {
            frames.append_transformed(&torus(0.095, 0.013, 40, 12), trs_deg([s * 0.124, -0.320, 0.302], [90.0, 0.0, s * 12.0], [1.0; 3]));
            frames.append_transformed(&cylinder(0.009, 0.26, 10), trs_deg([s * 0.264, -0.192, 0.318], [84.0, 0.0, s * -24.0], [1.0; 3]));
            lenses.append_transformed(&cylinder(0.086, 0.008, 28), trs_deg([s * 0.124, -0.317, 0.302], [90.0, 0.0, s * 12.0], [1.0; 3]));
        }
        frames.append_transformed(&cylinder(0.010, 0.070, 10), trs_deg([0.0, -0.336, 0.312], [0.0, 90.0, 0.0], [1.0; 3]));
        on_head.push((frames, MaterialSpec::solid(&hex, 0.45, 0.24).with_clearcoat(0.8)));
        let mut glass = MaterialSpec::glass("d8f0ff");
        glass.is_transparent = true;
        glass.base_color[3] = 0.28;
        on_head.push((lenses, glass));
    }
    if let Some(hex) = maybe("bigote") {
        let mut m = CpuMesh::new();
        for s in [-1.0_f32, 1.0] {
            m.append_transformed(
                &lock(
                    [
                        around(s * 3.0, 0.318, 0.175),
                        around(s * 16.0, 0.342, 0.168),
                        around(s * 30.0, 0.348, 0.148),
                        around(s * 42.0, 0.336, 0.166),
                    ],
                    0.036,
                    0.014,
                    0.15,
                ),
                Mat4::IDENTITY,
            );
        }
        on_head.push((m, cloth(&hex)));
    }
    if let Some(hex) = maybe("mancha_cara") {
        let smudge = sheet(24, 18, false, |u, v| {
            let a = u * TAU;
            let r = v * (0.056 + 0.016 * (a * 3.0).sin() + 0.010 * (a * 5.0).cos());
            around(30.0 + a.cos() * r * 175.0, 0.313, 0.215 + a.sin() * r)
        });
        on_head.push((smudge, MaterialSpec::solid(&hex, 0.0, 0.65)));
    }
    if let Some(val) = spec.opts.get("curita") {
        let show = val.as_bool().unwrap_or(true);
        if show {
            let hex = val.as_str().unwrap_or("efc59b");
            let strip = sheet(20, 10, false, |u, v| {
                let lx = (u - 0.5) * 0.130;
                let lz = (v - 0.5) * 0.044;
                let ang = 0.28_f32;
                let rx = lx * ang.cos() - lz * ang.sin();
                let rz = lx * ang.sin() + lz * ang.cos();
                around(-32.0 + rx * 185.0, 0.315, 0.215 + rz)
            });
            let pad = sheet(12, 8, false, |u, v| {
                let lx = (u - 0.5) * 0.048;
                let lz = (v - 0.5) * 0.034;
                let ang = 0.28_f32;
                let rx = lx * ang.cos() - lz * ang.sin();
                let rz = lx * ang.sin() + lz * ang.cos();
                around(-32.0 + rx * 185.0, 0.319, 0.215 + rz)
            });
            on_head.push((strip, MaterialSpec::solid(hex, 0.0, 0.68)));
            on_head.push((pad, MaterialSpec::solid("f8e6d2", 0.0, 0.72)));
        }
    }
    let has_tall_hat = maybe("sombrero").is_some()
        || maybe("gorro_panadero").is_some()
        || maybe("gorra_policia").is_some()
        || maybe("boina").is_some()
        || maybe("sombrero_paja").is_some()
        || maybe("corona").is_some()
        || maybe("casco").is_some();
    if let Some(hex) = maybe("sombrero") {
        on_head.extend(top_hat(&hex, &text("banda", &trim)));
    } else if let Some(hex) = maybe("gorro_panadero") {
        on_head.extend(baker_hat(&hex, &text("banda", "ede8de")));
    } else if let Some(hex) = maybe("gorra_policia") {
        on_head.extend(police_cap(&hex, &text("banda", "f0c24b")));
    } else if let Some(hex) = maybe("boina") {
        on_head.extend(beret_hat(&hex));
    } else if let Some(hex) = maybe("sombrero_paja") {
        on_head.extend(straw_hat(&hex, &text("banda", &trim)));
    } else if let Some(hex) = maybe("corona") {
        on_head.extend(royal_crown(&hex, &text("banda", "d42838")));
    } else if let Some(hex) = maybe("casco") {
        on_head.extend(knight_helmet(&hex, maybe("banda").as_deref()));
    } else if let Some(hex) = maybe("cap") {
        let dome = sheet(90, 30, true, |u, v| {
            let a = v * FRAC_PI_2;
            let r = 0.342 * a.cos().max(0.0).powf(0.55) + 0.001;
            around(u * 360.0, r + 0.003 * ((u * TAU * 3.0).sin().abs().powf(0.15) - 1.0), 0.455 + 0.270 * a.sin())
        });
        let brim = sheet(50, 14, false, |u, v| {
            let deg = (u - 0.5) * 128.0;
            let r = 0.330 + 0.235 * v * (deg.to_radians() * 1.15).cos().max(0.0).sqrt();
            around(deg, r, 0.470 - 0.035 * v - 0.03 * (deg / 64.0).powi(2))
        });
        let mut under = brim.clone();
        under.vertices.iter_mut().for_each(|v| {
            v.pos[2] -= 0.014;
            v.normal = v.normal.map(|n| -n);
        });
        under.indices.chunks_mut(3).for_each(|t| t.swap(1, 2));
        on_head.extend([dome, brim, under].map(|m| (m, cloth(&hex).worn_as_hat())));
    }
    if let Some(hex) = maybe("beanie") {
        on_head.push((beanie(1.0), cloth(&hex).worn_as_hat()));
    }
    if let Some(hex) = maybe("beard") {
        let mut m = CpuMesh::new();
        for k in 0..15 {
            let deg = -84.0 + k as f32 * 12.0;
            let low = 0.055 * (1.0 - (deg / 84.0).powi(2));
            let j = hash01(3, k, 1) - 0.5;
            // Below the mouth in front, up to the ears at the sides.
            let up = 0.070 + 0.24 * (deg / 84.0).powi(2);
            m.append_transformed(&lock([around(deg, 0.300, up), around(deg + j * 8.0, 0.350, up * 0.6), around(deg + j * 12.0, 0.348, 0.0), around(deg + j * 20.0, 0.300, -0.045 - low)], 0.062, 0.030, j), Mat4::IDENTITY);
        }
        on_head.push((m, cloth(&hex)));
    }
    add(BoneId::Head, on_head);
    let mut locks = Vec::new();
    hair_items(&mut locks, &text("hair", if has_tall_hat { "corona" } else { "messy_green" }), &text("hair_color", "4a3020"), textures);
    pieces.extend(locks);

    let faces = if spec.faces.is_empty() { vec![(0, "baam_classic_happy".to_string())] } else { spec.faces.clone() };
    let face_keys = faces
        .into_iter()
        .map(|(f, file)| {
            let key = format!("bface:isco4:{file}");
            if file == NO_FACE {
                return (f, file);
            }
            textures.push((key.clone(), faces_dir.join(format!("{file}.png")), false));
            (f, key)
        })
        .collect();
    // Same framing as ISCO's face.
    let mut face_mesh = head.face_mesh.clone();
    face_mesh.vertices.iter_mut().for_each(|v| v.uv = [0.5 + (v.uv[0] - 0.5) * 1.20, v.uv[1] - 0.055]);

    let hand_props = spec
        .props
        .iter()
        .map(|p| {
            let bone = if p.side == "L" { BoneId::PalmL } else { BoneId::PalmR };
            (bone, p.window, build_hand_prop_pieces(&p.model, p.offset.map(|v| v as f32), p.rotation.map(|v| v as f32), p.size as f32))
        })
        .collect();
    let anchors = spec.anchors.iter().map(|(n, a)| (n.clone(), (BoneId::from_name(&a.bone), Vec3::from(a.offset.map(|v| v as f32))))).collect();
    Some(BuiltActor {
        name: spec.name.clone(),
        stage_origin,
        base_loc: Vec3::from(spec.loc.map(|v| v as f32)),
        base_yaw: spec.yaw as f32,
        size: spec.size as f32,
        window: spec.window,
        pieces,
        arm_r_burn_swap: None,
        timed_pieces: Vec::new(),
        chest_star: None,
        face_mesh,
        face_keys,
        wrist_digit: None,
        hand_props,
        anchors,
    })
}

#[cfg(test)]
mod wardrobe_tests {
    use super::*;
    use crate::fabrica;
    use serde_json::json;

    fn built_with(opts: serde_json::Value) -> BuiltActor {
        let mut map = serde_json::Map::new();
        if let serde_json::Value::Object(o) = opts {
            map = o;
        }
        let spec = ResolvedActor {
            fps: 30,
            name: "TestVecino".into(),
            kind: KIND.into(),
            set: "S".into(),
            loc: [0.0; 3],
            yaw: 0.0,
            size: 1.0,
            window: None,
            faces: vec![(0, NO_FACE.into())],
            speech: None,
            poses: vec![],
            props: vec![],
            anchors: HashMap::new(),
            opts: map.into_iter().collect(),
            rig: xrust3d_core::plan::Rig::Articulated,
            actions: vec![],
            solid: false,
            auras: vec![],
            flow: 0.0,
            who: String::new(),
            carry: None,
            sketch: vec![],
            flat: vec![],
            hat: vec![],
            erase: vec![],
            mood: vec![],
            alive: 0.0,
            energy: 1.0,
            gaze: vec![],
        };
        let mut heads = HashMap::new();
        heads.insert("dante_blue".into(), fabrica::head());
        let mut tex = Vec::new();
        try_build(&spec, Vec3::ZERO, &heads, Path::new("."), &mut tex).expect("vecino builds")
    }

    #[test]
    fn new_tops_hats_and_narrative_stains_produce_valid_geometry() {
        let cases = [
            json!({"top": "overol", "top_color": "3c6ca8", "shirt": "f4e7c8", "sombrero_paja": "d8b468", "palmas": "3888ff", "mancha_cara": "f4f0e8", "curita": true}),
            json!({"top": "chaleco", "top_color": "6b3b2c", "gorro_panadero": "ffffff", "bigote": "44281a", "mancha_ropa": "c94432"}),
            json!({"top": "armadura", "top_color": "aeb8c4", "trim_color": "e6b44c", "casco": "b4bec8", "banda": "c92a35", "cinturon": "4a2e1d"}),
            json!({"top": "capa", "top_color": "2c425e", "trim_color": "a42e38", "corona": "f2c248", "mochila": "6d4c32"}),
            json!({"top": "camisa", "gorra_policia": "223868", "lentes_redondos": "242428"}),
            json!({"top": "sueter", "boina": "9e2a3c"}),
        ];
        for (i, c) in cases.into_iter().enumerate() {
            let actor = built_with(c);
            assert!(actor.pieces.len() >= 10, "case {i} too few pieces: {}", actor.pieces.len());
            for (_, p) in &actor.pieces {
                assert!(!p.mesh.vertices.is_empty() && !p.mesh.indices.is_empty(), "case {i} empty mesh");
                for v in &p.mesh.vertices {
                    assert!(v.pos.iter().all(|x| x.is_finite()), "case {i} NaN vertex");
                }
            }
        }
    }
}
