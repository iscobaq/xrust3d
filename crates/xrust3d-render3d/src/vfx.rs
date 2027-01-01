//! Cinema 3D VFX (`puff`, `trail`, `cape`, `motes`): deterministic per-subframe geometry evaluated
//! directly in stage space and uploaded into each prop's reusable GPU dynamic buffers.

use crate::anim::{eval_actor_pose_ik, eval_stage_prop_pose};
use crate::cast::{compute_bones, BoneId, MeshPiece};
use crate::materials::{hex_linear, MaterialSpec};
use crate::mesh::{uv_sphere, CpuMesh, Vertex};
use crate::models::hash01;
use crate::physics::SecondaryPose;
use crate::weather::number;
use glam::{Mat4, Vec3};
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{Cape, Motes, MotesStyle, Puff, PuffStyle, Trail};
use xrust3d_core::plan::{ResolvedActor, ResolvedStageProp};
use xrust3d_core::SceneIr;

/// Evaluate a dynamic VFX stage prop at continuous sub-frame `sub_f`, returning stage-local pieces.
pub fn eval(
    ir: &SceneIr,
    spec: &ResolvedStageProp,
    stage_components: &[String],
    stage_origin: Vec3,
    shot_start: f32,
    sub_f: f32,
    cam_eye_world: Vec3,
) -> Vec<MeshPiece> {
    let mut out = Vec::new();
    let (loc, _, scale) = eval_stage_prop_pose(spec, sub_f);
    let cam_eye_local = cam_eye_world - stage_origin;
    if let Some(p) = &spec.puff {
        eval_puff(&mut out, p, loc, scale, sub_f, ir.fps);
    }
    if let Some(t) = &spec.trail {
        eval_trail(&mut out, ir, t, stage_components, shot_start, sub_f, cam_eye_local);
    }
    if let Some(c) = &spec.cape {
        eval_cape(&mut out, ir, c, stage_components, shot_start, sub_f, ir.fps);
    }
    if let Some(m) = &spec.motes {
        eval_motes(&mut out, m, loc, scale, sub_f, ir.fps, cam_eye_local);
    }
    out
}

fn eval_puff(out: &mut Vec<MeshPiece>, p: &Puff<u32>, loc: Vec3, scale: f32, sub_f: f32, fps: u32) {
    let amt = number(&p.amount, sub_f, 1.0).clamp(0.0, 2.0);
    if amt <= 0.01 {
        return;
    }
    let start = p.at as f32;
    let life = (p.frames as f32).max(2.0);
    if sub_f < start {
        return;
    }
    if p.style != PuffStyle::Stream && sub_f >= start + life {
        return;
    }

    let unit = uv_sphere(1.0, [1.0, 1.0, 0.92], 12, 9, false);
    let mut mesh = CpuMesh::new();
    let count = p.count.clamp(1, 60);
    let spread = p.spread as f32 * scale;
    let rise = p.rise as f32 * scale;
    let base_r = p.radius as f32 * scale * amt.sqrt();
    let t_sec = sub_f / fps.max(1) as f32;

    for i in 0..count {
        let r0 = hash01(p.seed, i, 0);
        let r1 = hash01(p.seed, i, 1);
        let r2 = hash01(p.seed, i, 2);
        let r3 = hash01(p.seed, i, 3);
        let ang = (i as f32 / count as f32) * TAU + (r0 - 0.5) * (TAU / count as f32) * 0.85;

        let (u, cycle) = match p.style {
            PuffStyle::Stream => {
                let raw = (sub_f - start) / life + r1;
                (raw.fract(), raw.floor() as u32)
            }
            PuffStyle::Burst | PuffStyle::Ring => {
                let delay = r1 * 0.14;
                let u = ((sub_f - start) / life - delay) / (1.0 - delay);
                if !(0.0..1.0).contains(&u) {
                    continue;
                }
                (u, 0)
            }
        };

        let seed_c = p.seed.wrapping_add(cycle.wrapping_mul(131));
        let jx = hash01(seed_c, i, 5) - 0.5;
        let jy = hash01(seed_c, i, 6) - 0.5;

        // Crisp Pixar/anime pop-in and soft dissipation to zero radius.
        let grow = (u / 0.16).min(1.0);
        let grow_s = grow * grow * (3.0 - 2.0 * grow);
        let shrink = (1.0 - ((u - 0.30).max(0.0) / 0.70)).powf(1.35);
        let rad = base_r * (0.68 + 0.62 * r2) * grow_s * shrink;
        if rad <= 0.006 {
            continue;
        }

        let ease_out = 1.0 - (1.0 - u).powi(3);
        let pos = match p.style {
            PuffStyle::Burst => {
                let dist = spread * (0.30 + 0.75 * r3) * ease_out;
                let swirl = Vec3::new((t_sec * 2.2 + ang).cos(), (t_sec * 2.2 + ang).sin(), 0.0) * (0.08 * u * scale);
                let z = rise * (0.35 + 0.75 * r0) * u.powf(0.82) + (r3 - 0.25) * 0.25 * spread * ease_out;
                loc + Vec3::new(ang.cos() * dist, ang.sin() * dist, z) + swirl
            }
            PuffStyle::Ring => {
                let dist = spread * (0.18 + 0.90 * ease_out) * (0.85 + 0.30 * r3);
                let z = base_r * 0.65 + rise * 0.35 * u + 0.08 * (u * PI).sin() * scale;
                loc + Vec3::new(ang.cos() * dist, ang.sin() * dist, z)
            }
            PuffStyle::Stream => {
                let curl = (u * 4.5 + r0 * TAU).sin() * spread * 0.28 * u;
                let drift_x = jx * spread * (0.25 + 0.95 * u) + curl * ang.cos();
                let drift_y = jy * spread * (0.25 + 0.95 * u) + curl * ang.sin();
                loc + Vec3::new(drift_x, drift_y, rise * u)
            }
        };

        let spin = Mat4::from_rotation_z(ang + u * (1.2 + r3));
        let xf = Mat4::from_translation(pos) * spin * Mat4::from_scale(Vec3::splat(rad));
        mesh.append_transformed(&unit, xf);
    }

    if mesh.vertices.is_empty() {
        return;
    }
    let mat = if p.glow > 0.05 {
        MaterialSpec::emissive(&p.color, 0.0, 0.78, p.glow as f32 * amt)
    } else {
        MaterialSpec::solid(&p.color, 0.0, 0.88)
    };
    out.push(MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY });
}

fn bone_point(
    ir: &SceneIr,
    actor: &ResolvedActor,
    bone: BoneId,
    offset: Vec3,
    stage_components: &[String],
    shot_start: f32,
    frame_f: f32,
) -> (Vec3, Vec3) {
    let pose = eval_actor_pose_ik(actor, stage_components, frame_f, shot_start, ir.ik);
    let bones = compute_bones(Vec3::ZERO, &pose, SecondaryPose::default());
    let bm = bones.get(bone);
    let tip = bm.transform_point3(offset);
    let base = bm.transform_point3(Vec3::ZERO);
    (tip, base)
}

fn build_ribbon(pts: &[(Vec3, Vec3)], mat: MaterialSpec) -> Option<MeshPiece> {
    if pts.len() < 2 {
        return None;
    }
    let mut mesh = CpuMesh::new();
    let n = pts.len();
    for (i, &(a, b)) in pts.iter().enumerate() {
        let u = i as f32 / (n - 1) as f32;
        let prev = pts[i.saturating_sub(1)];
        let next = pts[(i + 1).min(n - 1)];
        let along = ((next.0 + next.1) - (prev.0 + prev.1)) * 0.5;
        let across = b - a;
        let norm = along.cross(across).normalize_or(Vec3::Z);
        mesh.vertices.push(Vertex { pos: a.to_array(), normal: norm.to_array(), uv: [u, 0.0] });
        mesh.vertices.push(Vertex { pos: b.to_array(), normal: norm.to_array(), uv: [u, 1.0] });
    }
    for i in 0..(n - 1) as u32 {
        let k = i * 2;
        // Double-sided triangles so slash ribbons read crisply from every angle.
        mesh.indices.extend_from_slice(&[k, k + 1, k + 3, k, k + 3, k + 2]);
        mesh.indices.extend_from_slice(&[k, k + 3, k + 1, k, k + 2, k + 3]);
    }
    Some(MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY })
}

fn eval_trail(
    out: &mut Vec<MeshPiece>,
    ir: &SceneIr,
    t: &Trail<u32>,
    stage_components: &[String],
    shot_start: f32,
    sub_f: f32,
    cam_eye_local: Vec3,
) {
    let amt = number(&t.amount, sub_f, 1.0).clamp(0.0, 2.0);
    if amt <= 0.01 {
        return;
    }
    let Some((actor_name, bone_name)) = t.to.split_once('.') else { return };
    let Some(actor) = ir.actors.iter().find(|a| a.name == actor_name) else { return };
    let bone = BoneId::from_name(bone_name);
    let offset = Vec3::new(t.offset[0] as f32, t.offset[1] as f32, t.offset[2] as f32);
    let blade_mode = offset.length() > 0.15;

    const SAMPLES: usize = 16;
    let span = (t.frames as f32).max(2.0);
    let first_f = (sub_f - span).max(shot_start);
    if sub_f - first_f < 0.25 {
        return;
    }

    let mut path = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let frac = i as f32 / (SAMPLES - 1) as f32;
        let f = first_f + (sub_f - first_f) * frac;
        path.push(bone_point(ir, actor, bone, offset, stage_components, shot_start, f));
    }
    // Skip ribbon when the tracked point is virtually motionless.
    let total_len: f32 = path.windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
    if total_len < 0.04 {
        return;
    }

    let width = t.width as f32 * amt.min(1.5);
    let mut outer = Vec::with_capacity(SAMPLES);
    let mut core = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let frac = i as f32 / (SAMPLES - 1) as f32;
        // Taper sharply at tail (`frac = 0`), full body near tip, slight pinch at very front.
        let taper = frac.powf(1.35) * (1.0 - 0.18 * (frac - 0.82).max(0.0) / 0.18);
        let (tip, base) = path[i];
        let (p0, p1, c0, c1) = if blade_mode {
            let dir = (tip - base).normalize_or(Vec3::Y);
            let w_out = width * taper;
            let w_core = width * 0.42 * taper;
            (tip - dir * w_out, tip, tip - dir * w_core, tip)
        } else {
            let prev = path[i.saturating_sub(1)].0;
            let next = path[(i + 1).min(SAMPLES - 1)].0;
            let tang = (next - prev).normalize_or(Vec3::X);
            let view = (cam_eye_local - tip).normalize_or(Vec3::NEG_Y);
            let side = tang.cross(view).normalize_or(Vec3::Z);
            let h_out = side * (width * 0.5 * taper);
            let h_core = side * (width * 0.22 * taper);
            (tip - h_out, tip + h_out, tip - h_core, tip + h_core)
        };
        outer.push((p0, p1));
        core.push((c0, c1));
    }

    let mut outer_mat = MaterialSpec::emissive(&t.color, 0.0, 0.25, t.glow as f32 * amt);
    outer_mat.is_transparent = true;
    outer_mat.base_color[3] = (0.68 * amt).clamp(0.10, 0.90);

    let mut core_mat = MaterialSpec::emissive("ffffff", 0.0, 0.15, (t.glow as f32 * 1.45 + 0.8) * amt);
    let tint = hex_linear(&t.color);
    for k in 0..3 {
        core_mat.emissive[k] = (0.65 + 0.35 * tint[k]) * core_mat.emissive[3];
    }
    core_mat.is_transparent = true;
    core_mat.base_color[3] = (0.88 * amt).clamp(0.15, 0.96);

    if let Some(p) = build_ribbon(&outer, outer_mat) {
        out.push(p);
    }
    if let Some(p) = build_ribbon(&core, core_mat) {
        out.push(p);
    }
}

fn eval_cape(
    out: &mut Vec<MeshPiece>,
    ir: &SceneIr,
    c: &Cape,
    stage_components: &[String],
    shot_start: f32,
    sub_f: f32,
    fps: u32,
) {
    let Some(actor) = ir.actors.iter().find(|a| a.name == c.actor) else { return };
    if let Some([ws, we]) = actor.window {
        let f_u = sub_f.round().max(0.0) as u32;
        if f_u < ws || f_u >= we {
            return;
        }
    }

    const COLS: usize = 7;
    const ROWS: usize = 8;
    let t_sec = sub_f / fps.max(1) as f32;
    let pose_now = eval_actor_pose_ik(actor, stage_components, sub_f, shot_start, ir.ik);
    let scale = pose_now.size;
    let torso_h = 0.82 * pose_now.build.torso;
    let width = c.width as f32;
    let length = c.length as f32 * scale;
    let flare = c.flare as f32;
    let billow = (c.billow as f32).clamp(0.0, 2.5);
    let wind = Vec3::new(c.wind[0] as f32, c.wind[1] as f32, 0.0);

    // Sample torso transform along recent history so running, spinning and jumping whip the cape naturally.
    let mut row_torso = [Mat4::IDENTITY; ROWS];
    let mut row_back = [Vec3::Y; ROWS];
    for r in 0..ROWS {
        let lag = (r as f32) * 1.05 * (fps as f32 / 30.0);
        let f_hist = (sub_f - lag).max(shot_start);
        let p = if r == 0 {
            &pose_now
        } else {
            // Re-evaluate pose deterministically at lagged instant.
            let p_h = eval_actor_pose_ik(actor, stage_components, f_hist, shot_start, ir.ik);
            let b_h = compute_bones(Vec3::ZERO, &p_h, SecondaryPose::default());
            row_torso[r] = b_h.torso;
            row_back[r] = b_h.torso.transform_vector3(Vec3::Y).normalize_or(Vec3::Y);
            continue;
        };
        let b = compute_bones(Vec3::ZERO, p, SecondaryPose::default());
        row_torso[0] = b.torso;
        row_back[0] = b.torso.transform_vector3(Vec3::Y).normalize_or(Vec3::Y);
    }

    let now_center = row_torso[0].transform_point3(Vec3::new(0.0, 0.25, torso_h));
    let prev_center = row_torso[ROWS - 1].transform_point3(Vec3::new(0.0, 0.25, torso_h));
    let vel = (now_center - prev_center) * (fps as f32 / ((ROWS - 1) as f32 * 1.05 * (fps as f32 / 30.0)).max(1.0));
    let speed = vel.length().min(8.0);

    // Build grid vertices in stage-local space.
    let mut grid = [[Vec3::ZERO; COLS]; ROWS];
    for r in 0..ROWS {
        let v = r as f32 / (ROWS - 1) as f32;
        let v2 = v * v;
        let row_w = width * (1.0 + (flare - 1.0) * v.powf(0.85));
        let back_dir = row_back[0].lerp(row_back[r], 0.55).normalize_or(Vec3::Y);
        let right_dir = row_torso[0].transform_vector3(Vec3::X).normalize_or(Vec3::X);

        for col in 0..COLS {
            let u = col as f32 / (COLS - 1) as f32;
            let s = (u - 0.5) * 2.0; // -1..+1 across shoulders
            // Pin shoulder curve cleanly behind the neck & upper back (y = +0.24..0.28 in torso space).
            let shoulder_arc = -0.055 * (1.0 - s * s);
            let pin_now = row_torso[0].transform_point3(Vec3::new(s * row_w * 0.5, 0.255 + shoulder_arc, torso_h));
            let pin_lag = row_torso[r].transform_point3(Vec3::new(s * row_w * 0.5, 0.255 + shoulder_arc, torso_h));

            // Blend between current torso and lagged trajectory so cape trails smoothly behind motion.
            let mut pos = pin_now.lerp(pin_lag, (v * 0.78).min(0.82));

            // Keep cape cleanly behind the torso/legs + billow boldly outward under wind and motion speed.
            let wind_push = wind * (0.22 + 0.48 * v2) * billow * scale;
            let back_push = back_dir * ((0.11 + 0.38 * v + 0.12 * speed * v2) * scale);
            let wave1 = (t_sec * (4.4 + speed * 1.1) - v * 5.2 + s * 1.4).sin() * 0.085 * v.powf(1.15) * billow * scale;
            let wave2 = (t_sec * 7.1 - v * 8.4 - s * 2.3).cos() * 0.036 * v2 * billow * scale;
            let side_flutter = right_dir * ((t_sec * 3.6 - v * 4.0 + s * 2.0).sin() * 0.028 * v2 * billow * scale);
            let drape_z = -length * v + (speed * 0.055 + wind.length() * 0.10) * v2 * billow * scale;
            // Subtle scalloped hem drop at center.
            let hem_curve = -0.045 * (1.0 - s * s) * v * scale;

            pos += back_push + wind_push + back_dir * (wave1 + wave2) + side_flutter + Vec3::Z * (drape_z + hem_curve);
            // Enforce inextensible cloth segment length so fast dashes/knockbacks never over-stretch the cape.
            if r > 0 {
                let prev = grid[r - 1][col];
                let seg = pos - prev;
                let max_seg = (length / (ROWS - 1) as f32) * 1.08;
                let len = seg.length();
                if len > max_seg {
                    pos = prev + seg * (max_seg / len);
                }
            }
            // Keep cape cleanly above the floor (z >= 0.06).
            pos.z = pos.z.max(0.06);
            grid[r][col] = pos;
        }
    }

    // Compute smooth per-vertex normals.
    let mut normals = [[Vec3::Y; COLS]; ROWS];
    for r in 0..ROWS {
        for col in 0..COLS {
            let left = grid[r][col.saturating_sub(1)];
            let right = grid[r][(col + 1).min(COLS - 1)];
            let up = grid[r.saturating_sub(1)][col];
            let down = grid[(r + 1).min(ROWS - 1)][col];
            let du = right - left;
            let dv = down - up;
            normals[r][col] = du.cross(dv).normalize_or(row_back[0]);
        }
    }

    let build_strip = |r_start: usize, r_end: usize, hex: &str| -> MeshPiece {
        let mut mesh = CpuMesh::new();
        // Solid 2.8 cm stylized cape thickness (front + back faces) prevents any shadow-map moiré.
        for side in [1.0_f32, -1.0] {
            let base = mesh.vertices.len() as u32;
            let rows_n = r_end - r_start + 1;
            for r in r_start..=r_end {
                let v = r as f32 / (ROWS - 1) as f32;
                for col in 0..COLS {
                    let u = col as f32 / (COLS - 1) as f32;
                    let n = normals[r][col] * side;
                    let p = grid[r][col] + n * 0.014;
                    mesh.vertices.push(Vertex { pos: p.to_array(), normal: n.to_array(), uv: [u, v] });
                }
            }
            for r in 0..(rows_n - 1) as u32 {
                for col in 0..(COLS - 1) as u32 {
                    let a = base + r * COLS as u32 + col;
                    let b = a + 1;
                    let c_ = a + COLS as u32;
                    let d = c_ + 1;
                    if side > 0.0 {
                        mesh.indices.extend_from_slice(&[a, b, d, a, d, c_]);
                    } else {
                        mesh.indices.extend_from_slice(&[a, d, b, a, c_, d]);
                    }
                }
            }
        }
        let mut mat = MaterialSpec::solid(hex, 0.0, 0.80);
        mat.cast = true;
        MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY }
    };

    if let Some(trim_hex) = &c.trim {
        out.push(build_strip(0, ROWS - 2, &c.color));
        out.push(build_strip(ROWS - 2, ROWS - 1, trim_hex));
    } else {
        out.push(build_strip(0, ROWS - 1, &c.color));
    }
}

fn eval_motes(
    out: &mut Vec<MeshPiece>,
    m: &Motes<u32>,
    loc: Vec3,
    scale: f32,
    sub_f: f32,
    fps: u32,
    cam_eye_local: Vec3,
) {
    let amt = number(&m.amount, sub_f, 1.0).clamp(0.0, 2.0);
    if amt <= 0.01 {
        return;
    }
    let t_sec = sub_f / fps.max(1) as f32 * m.speed as f32;
    let [w, d, h] = m.size.map(|v| v as f32 * scale);
    let count = ((m.count as f32) * amt.min(1.5)).round().clamp(1.0, 400.0) as u32;
    let p_size = m.scale as f32 * scale;

    // Tiny faceted mote/petal geometry merged into one single draw call!
    let shape = match m.style {
        MotesStyle::Dust => uv_sphere(1.0, [1.0; 3], 6, 4, false),
        MotesStyle::Sparks => uv_sphere(1.0, [0.55, 0.55, 2.2], 6, 4, false),
        MotesStyle::Petals => {
            let mut petal = CpuMesh::new();
            let pts = [
                [0.0, -1.35, 0.08],
                [0.85, 0.0, -0.06],
                [0.0, 1.35, 0.10],
                [-0.85, 0.0, -0.06],
            ];
            for (idx, p) in pts.iter().enumerate() {
                petal.vertices.push(Vertex { pos: *p, normal: [0.0, 0.0, 1.0], uv: [idx as f32 * 0.25, 0.5] });
            }
            for (idx, p) in pts.iter().enumerate() {
                petal.vertices.push(Vertex { pos: *p, normal: [0.0, 0.0, -1.0], uv: [idx as f32 * 0.25, 0.5] });
            }
            petal.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]);
            petal
        }
    };

    let mut mesh = CpuMesh::new();
    for i in 0..count {
        let r0 = hash01(m.seed, i, 0);
        let r1 = hash01(m.seed, i, 1);
        let r2 = hash01(m.seed, i, 2);
        let r3 = hash01(m.seed, i, 3);
        let phase = r3 * TAU;

        let (px, py, pz, rot) = match m.style {
            MotesStyle::Dust => {
                let z = (r2 + t_sec * (0.04 + 0.03 * r0)).rem_euclid(1.0) * h;
                let x = (r0 - 0.5) * w + (t_sec * 0.55 + phase).sin() * 0.26;
                let y = (r1 - 0.5) * d + (t_sec * 0.42 + phase * 1.4).cos() * 0.26;
                (loc.x + x, loc.y + y, loc.z + z, Mat4::from_rotation_z(t_sec + phase))
            }
            MotesStyle::Sparks => {
                let z = (r2 + t_sec * (0.28 + 0.22 * r0)).rem_euclid(1.0) * h;
                let swirl = 0.22 + 0.16 * r3;
                let x = (r0 - 0.5) * w + (t_sec * 1.9 + phase).sin() * swirl;
                let y = (r1 - 0.5) * d + (t_sec * 1.6 + phase * 1.3).cos() * swirl;
                (loc.x + x, loc.y + y, loc.z + z, Mat4::from_rotation_z(t_sec * 2.5 + phase))
            }
            MotesStyle::Petals => {
                let z = (r2 - t_sec * (0.16 + 0.10 * r0)).rem_euclid(1.0) * h;
                let x = (r0 - 0.5 + t_sec * 0.09).rem_euclid(1.0) * w - w * 0.5 + (t_sec * 1.4 + phase).sin() * 0.35;
                let y = (r1 - 0.5) * d + (t_sec * 1.1 + phase * 1.7).cos() * 0.28;
                let rot = Mat4::from_rotation_x((t_sec * 2.3 + phase).sin() * 1.1)
                    * Mat4::from_rotation_y((t_sec * 1.9 + phase * 0.8).cos() * 1.1)
                    * Mat4::from_rotation_z(t_sec * 1.2 + phase);
                (loc.x + x, loc.y + y, loc.z + z, rot)
            }
        };

        let pos = Vec3::new(px, py, pz);
        if pos.distance_squared(cam_eye_local) < 0.72 {
            continue;
        }
        let twinkle = 0.62 + 0.48 * (t_sec * (2.2 + 1.5 * r1) + phase).sin();
        let sc = p_size * (0.65 + 0.70 * r3) * twinkle;
        let xf = Mat4::from_translation(pos) * rot * Mat4::from_scale(Vec3::splat(sc));
        mesh.append_transformed(&shape, xf);
    }

    if mesh.vertices.is_empty() {
        return;
    }
    let mat = if m.glow > 0.05 {
        MaterialSpec::emissive(&m.color, 0.0, 0.25, m.glow as f32 * amt)
    } else {
        MaterialSpec::solid(&m.color, 0.0, 0.55)
    };
    out.push(MeshPiece { mesh, mat, local_mat: Mat4::IDENTITY });
}

#[cfg(test)]
mod tests {
    use super::*;
    use xrust3d_core::plan::{compile_plan_spec, PlanSpec};

    fn demo_ir() -> SceneIr {
        let plan: PlanSpec = serde_json::from_value(serde_json::json!({
            "source": "vfx_test", "end": 60,
            "sets": {"S": ["sky"]},
            "actors": [{
                "name": "Hero", "kind": "vecino", "set": "S", "rig": "articulated",
                "poses": [
                    [0, {"loc": [0, 0, 0], "R": [-110, 0, 20]}],
                    [20, {"loc": [2.4, 0, 0], "R": [45, 0, -40], "ease": "snap"}],
                    [45, {"loc": [4.0, 0, 0], "R": [-20, 0, 0]}]
                ]
            }],
            "stage_props": [
                {"name": "Dust", "kind": "puff", "set": "S", "loc": [0, 0, 0.1], "puff": {"style": "burst", "at": 5, "frames": 20, "count": 10}},
                {"name": "Slash", "kind": "trail", "set": "S", "trail": {"to": "Hero.palmR", "offset": [0, -0.8, 0], "frames": 8, "width": 0.18, "color": "66d8ff"}},
                {"name": "Cloak", "kind": "cape", "set": "S", "cape": {"actor": "Hero", "color": "9e1c2c", "trim": "e8bd4c"}},
                {"name": "Embers", "kind": "motes", "set": "S", "loc": [1, 0, 0.2], "motes": {"style": "sparks", "count": 30}}
            ],
            "shots": [{"name": "a", "set": "S", "camera": [[0, [1, -6, 2], [1, 0, 1.2], 40, 0], [59, [3, -6, 2], [3, 0, 1.2], 40, 0]]}]
        }))
        .unwrap();
        compile_plan_spec(&plan, "vfx_test", &[]).unwrap()
    }

    #[test]
    fn all_four_vfx_generate_valid_deterministic_geometry() {
        let ir = demo_ir();
        for sp in &ir.stage_props {
            let a = eval(&ir, sp, &[], Vec3::ZERO, 0.0, 15.0, Vec3::new(1.0, -6.0, 2.0));
            let b = eval(&ir, sp, &[], Vec3::ZERO, 0.0, 15.0, Vec3::new(1.0, -6.0, 2.0));
            assert!(!a.is_empty(), "prop '{}' emitted no meshes", sp.name);
            assert_eq!(a.len(), b.len());
            for (pa, pb) in a.iter().zip(&b) {
                assert!(!pa.mesh.vertices.is_empty() && !pa.mesh.indices.is_empty());
                assert_eq!(pa.mesh.vertices.len(), pb.mesh.vertices.len());
                for v in &pa.mesh.vertices {
                    assert!(v.pos.iter().all(|x| x.is_finite()), "NaN in '{}'", sp.name);
                }
            }
        }
        // Burst puff expires cleanly after `at + frames`.
        let dust = &ir.stage_props[0];
        assert!(eval(&ir, dust, &[], Vec3::ZERO, 0.0, 30.0, Vec3::new(1.0, -6.0, 2.0)).is_empty());
    }
}
