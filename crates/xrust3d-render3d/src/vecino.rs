//! `vecino`: anybody else in ISCO's world. Same proportions and smooth clothes as his, dressed from `opts`:
//!
//! - `skin`: colour.
//! - `hair`: any `ugc_hair` style, `chongo` (bun), `corona` (bald on top) or `nada`; `hair_color`.
//! - `top`: `hoodie`, `sueter`, `camiseta`, `camisa` or `vestido`; `top_color`, `trim_color`.
//! - `wool`: true knits the top in thick stitches.
//! - `belly`: 0 to 1. `apron`, `shawl`: colour.
//! - `bottom_color`, `shoes`, `glasses` (colour), `beard` (colour), `cap` (colour), `beanie` (colour): knit, like ISCO's.
//! - The face `nada` leaves the head blank.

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
    let strands = MaterialSpec::textured(hex, STRANDS, 0.0, 0.58).with_surface(surface::SKIN, 1.0, 0.0);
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
    let mut pieces: Vec<(BoneId, MeshPiece)> = Vec::new();
    let mut add = |bone: BoneId, items: Items| {
        let knitted = wool && matches!(bone, BoneId::Torso | BoneId::ArmL | BoneId::ArmR);
        pieces.extend(items.into_iter().map(|(mesh, mut mat)| {
            if knitted && mat.surface == surface::CLOTH {
                (mat.surface, mat.detail_scale) = (surface::KNIT, 1.0);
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
                torso.extend(skirt(&main, &trim));
                torso.push((soft_box([TORSO[0] + 0.024, TORSO[1] + 0.024], 0.17, 0.245, 0.045, [120, 16], |_, _, _| 0.0), cloth(&trim)));
            }
            _ => {
                torso.push((neck(0.036), cloth(&trim)));
                let hem = [TORSO[0] + 0.012 + belly * 0.05, TORSO[1] + 0.012 + belly * 0.05];
                let long = top == "sueter";
                torso.push((soft_box(hem, -0.004, 0.075, 0.048, [420, 20], move |_, _, arc| if long { 0.004 * ribs(arc, 0.0235) } else { 0.0 }), cloth(&trim)));
            }
        }
    }
    if let Some(hex) = maybe("apron") {
        let y = front - 0.014 - belly * 0.16;
        torso.push((put(&soft_box([0.58, 0.026], -0.30, 0.60, 0.012, [60, 40], |p, _, _| 0.004 * (p.x * 30.0).sin() * smooth(0.2, -0.3, p.z)), [0.0, y, 0.0], [0.0; 3]), cloth(&hex)));
        torso.push((put(&soft_box([0.30, 0.020], 0.05, 0.22, 0.008, [40, 20], |_, _, _| 0.0), [0.0, y - 0.018, 0.0], [0.0; 3]), cloth(&trim)));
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
        add(bone, if top == "hoodie" { arm_items(s, [&main, &trim], skin.clone()) } else { sleeve(s, matches!(top.as_str(), "sueter" | "camisa") || maybe("shawl").is_some(), &main, &trim, &skin) });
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
    if let Some(hex) = maybe("cap") {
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
    hair_items(&mut locks, &text("hair", "messy_green"), &text("hair_color", "4a3020"), textures);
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
