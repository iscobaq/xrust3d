//! Solid text and counters inside the world (`"kind": "label"`): a price on a chest, points over a head, a deadline.

use crate::anim::eval_camera;
use crate::cast::MeshPiece;
use crate::materials::MaterialSpec;
use crate::mesh::{beveled_box, CpuMesh, Vertex};
use crate::models::{cut_solid, hash01};
use crate::weather::number;
use anyhow::{bail, Result};
use glam::{Mat4, Vec3};
use xrust3d_core::motion::{Label, LabelStyle};
use xrust3d_core::plan::{ResolvedStageProp, SceneIr};
use xrust3d_render2d::{glyph_shapes, GlyphShape};

const BORDER: f32 = 0.13;
const GAP: f32 = 0.10;
const SPACE: f32 = 0.34;

pub struct Letters {
    chars: Vec<char>,
    widths: Vec<f32>,
    /// Cards of a flap board.
    cells: usize,
}

/// Spans covered at height `z` by any of the groups, each filled with the non-zero rule.
pub(crate) fn spans(groups: &[&Vec<Vec<[f32; 2]>>], z: f32) -> Vec<[([f32; 2], [f32; 2]); 2]> {
    let mut cuts = Vec::new();
    for (g, contours) in groups.iter().enumerate() {
        for c in contours.iter() {
            for (i, a) in c.iter().enumerate() {
                let b = &c[(i + 1) % c.len()];
                if (a[1] <= z) != (b[1] <= z) {
                    let x = a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]);
                    cuts.push((x, g, if b[1] > a[1] { 1 } else { -1 }, (*a, *b)));
                }
            }
        }
    }
    cuts.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut wind = vec![0i32; groups.len()];
    let (mut out, mut open) = (Vec::new(), None);
    for (_, g, dir, edge) in cuts {
        let before = wind.iter().any(|w| *w != 0);
        wind[g] += dir;
        let after = wind.iter().any(|w| *w != 0);
        if !before && after {
            open = Some(edge);
        } else if before && !after {
            if let Some(start) = open.take() {
                out.push([start, edge]);
            }
        }
    }
    out
}

/// Front and back faces cut in horizontal bands (holes need no special care), plus the walls of `walls`.
fn solid(groups: &[&Vec<Vec<[f32; 2]>>], walls: &[Vec<[f32; 2]>], front: f32, back: f32) -> CpuMesh {
    let mut m = CpuMesh::new();
    let mut quad = |p: [Vec3; 4], n: Vec3| {
        let base = m.vertices.len() as u32;
        m.vertices.extend(p.map(|v| Vertex { pos: v.to_array(), normal: n.to_array(), uv: [0.5; 2] }));
        m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    };
    let edges: Vec<([f32; 2], [f32; 2])> =
        groups.iter().flat_map(|g| g.iter()).flat_map(|c| (0..c.len()).map(|i| (c[i], c[(i + 1) % c.len()]))).collect();
    let mut cuts: Vec<f32> = edges.iter().map(|e| e.0[1]).collect();
    for (i, (a, b)) in edges.iter().enumerate() {
        for (c, d) in &edges[i + 1..] {
            let (r, s) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
            let den = r[0] * s[1] - r[1] * s[0];
            if den.abs() > 1e-9 {
                let q = [c[0] - a[0], c[1] - a[1]];
                let (t, u) = ((q[0] * s[1] - q[1] * s[0]) / den, (q[0] * r[1] - q[1] * r[0]) / den);
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    cuts.push(a[1] + r[1] * t);
                }
            }
        }
    }
    cuts.sort_by(f32::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        for [l, r] in spans(groups, (lo + hi) * 0.5) {
            let x = |e: ([f32; 2], [f32; 2]), z: f32| e.0[0] + (e.1[0] - e.0[0]) * (z - e.0[1]) / (e.1[1] - e.0[1]);
            let p = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
            quad([p(x(l, lo), front, lo), p(x(r, lo), front, lo), p(x(r, hi), front, hi), p(x(l, hi), front, hi)], Vec3::NEG_Y);
            quad([p(x(r, lo), back, lo), p(x(l, lo), back, lo), p(x(l, hi), back, hi), p(x(r, hi), back, hi)], Vec3::Y);
        }
    }
    for c in walls {
        for (i, a) in c.iter().enumerate() {
            let b = c[(i + 1) % c.len()];
            let p = |q: [f32; 2], y: f32| Vec3::new(q[0], y, q[1]);
            let n = Vec3::new(b[1] - a[1], 0.0, a[0] - b[0]).normalize_or(Vec3::Z);
            quad([p(*a, front), p(b, front), p(b, back), p(*a, back)], n);
            quad([p(b, front), p(*a, front), p(*a, back), p(b, back)], -n);
        }
    }
    m
}

/// One set of meshes per character the label can ever show.
pub fn letter_meshes(l: &Label<u32>) -> Result<(Letters, Vec<Vec<MeshPiece>>)> {
    let mut chars: Vec<char> = format!("{}{}", l.prefix, l.suffix).chars().chain(l.says.iter().flat_map(|(_, s)| s.chars())).collect();
    if !l.count.is_empty() {
        chars.extend("0123456789-.,".chars());
    }
    chars.retain(|c| !c.is_whitespace());
    chars.sort_unstable();
    chars.dedup();
    if l.style == LabelStyle::Flap {
        return flap_meshes(l, chars);
    }
    let shapes = glyph_shapes(&chars, BORDER);
    if let Some((c, _)) = chars.iter().zip(&shapes).find(|(_, s)| s.is_none()) {
        bail!("Ninguna fuente del estudio dibuja '{c}' en un letrero (los emojis no se admiten)");
    }
    let digit = chars.iter().zip(&shapes).filter(|(c, _)| c.is_ascii_digit()).filter_map(|(_, s)| s.as_ref()).map(|s| s.width).fold(0.0, f32::max);
    let depth = l.depth as f32;
    let build = |(c, s): (&char, &Option<GlyphShape>)| {
        let Some(s) = s else { return (SPACE, Vec::new()) };
        // Same room for every digit, so a running counter does not tremble.
        let room = if c.is_ascii_digit() { digit } else { s.width };
        let at = Mat4::from_translation(Vec3::X * (room - s.width) * 0.5);
        let piece = |mesh: CpuMesh, hex: &str, glow: f32| MeshPiece { mesh, mat: MaterialSpec::emissive(hex, 0.0, 0.45, glow), local_mat: at };
        let front = solid(&[&s.fill], &s.fill, -depth * 0.5 - 0.05, 0.0);
        let edge = solid(&[&s.fill, &s.edge], &s.edge, -depth * 0.5, depth * 0.5);
        (room, vec![piece(front, &l.color, l.glow as f32), piece(edge, &l.edge, 0.0)])
    };
    let (widths, meshes) = chars.iter().zip(&shapes).map(build).unzip();
    Ok((Letters { chars, widths, cells: 0 }, meshes))
}

const CARD: f32 = 1.64;
const SLIT: f32 = 0.035;

/// A board that flips: the top and bottom half of a card for each character (blank first), and the case behind.
fn flap_meshes(l: &Label<u32>, mut chars: Vec<char>) -> Result<(Letters, Vec<Vec<MeshPiece>>)> {
    let shapes = glyph_shapes(&chars, 0.02);
    if let Some((c, _)) = chars.iter().zip(&shapes).find(|(_, s)| s.is_none()) {
        bail!("Ninguna fuente del estudio dibuja '{c}' en un letrero (los emojis no se admiten)");
    }
    let wide = shapes.iter().flatten().map(|s| s.width).fold(0.5, f32::max) + 0.26;
    let keys = l.count.iter().map(|k| k.0).chain(l.says.iter().map(|k| k.0));
    let longest = keys.map(|f| text_at(l, f as i64).chars().count()).max().unwrap_or(1).max(1);
    let cells = l.cells.map_or(longest, |c| c as usize);
    let card = MaterialSpec::solid(&l.edge, 0.0, 0.42);
    let ink = MaterialSpec::emissive(&l.color, 0.0, 0.5, l.glow as f32 * 0.75);
    let piece = |mesh: CpuMesh, mat: &MaterialSpec| MeshPiece { mesh, mat: mat.clone(), local_mat: Mat4::IDENTITY };
    let half = |up: f32, s: Option<&GlyphShape>| {
        let tall = (CARD - SLIT) * 0.5;
        let mut plate = CpuMesh::new();
        plate.append_transformed(&beveled_box([wide, 0.05, tall], 0.02, 1.0), Mat4::from_translation(Vec3::Z * up * (tall + SLIT) * 0.5));
        let mut out = vec![piece(plate, &card)];
        if let Some(s) = s {
            // Printed on both faces: a card shows its back after flipping.
            let face = solid(&[&s.fill], &s.fill, -0.034, -0.02);
            let mut at = CpuMesh::new();
            at.append_transformed(&face, Mat4::from_translation(Vec3::new(-s.width * 0.5, 0.0, -0.5)));
            out.push(piece(cut_solid(&at, Vec3::Z * -up, -SLIT * 0.5), &ink));
        }
        out
    };
    let mut meshes = vec![half(1.0, None), half(-1.0, None)];
    for s in shapes.iter() {
        meshes.push(half(1.0, s.as_ref()));
        meshes.push(half(-1.0, s.as_ref()));
    }
    chars.insert(0, ' ');
    let room = cells as f32 * (wide + 0.07);
    let case = beveled_box([room + 0.34, 0.22, CARD + 0.36], 0.05, 1.0);
    let mut back = CpuMesh::new();
    back.append_transformed(&case, Mat4::from_translation(Vec3::Y * 0.17));
    let mut dark = MaterialSpec::solid(&l.edge, 0.0, 0.6);
    dark.base_color = [dark.base_color[0] * 0.45, dark.base_color[1] * 0.45, dark.base_color[2] * 0.45, 1.0];
    meshes.push(vec![piece(back, &dark)]);
    Ok((Letters { widths: vec![wide + 0.07], chars, cells }, meshes))
}

/// The cards of a board at `frame`. A new text runs through a few others before it settles, card after card.
fn flaps(l: &Label<u32>, letters: &Letters, top: Mat4, frame: f32, fps: f32) -> Vec<(usize, Mat4)> {
    let n = letters.cells;
    let step = letters.widths[0];
    let beat = (fps * 0.085).max(1.0);
    let shown = |f: i64| {
        let mut t: Vec<char> = text_at(l, f).chars().take(n).collect();
        let pad = n - t.len();
        // Counters keep their units in place; texts stay centred.
        let left = if l.count.is_empty() { pad / 2 } else { pad };
        t.splice(0..0, std::iter::repeat_n(' ', left));
        t.resize(n, ' ');
        t
    };
    let slow = l.count.is_empty();
    let reach = if slow { (beat * 6.0) as i64 + 1 + n as i64 } else { beat as i64 + 1 };
    let now = frame.floor() as i64;
    let past: Vec<Vec<char>> = (0..=reach + 1).map(|k| shown(now - k)).collect();
    let id = |c: char| letters.chars.iter().position(|x| *x == c).unwrap_or(0);
    let size = Mat4::from_scale(Vec3::splat(l.height as f32));
    let mut out = vec![(letters.chars.len() * 2, top * size)];
    for k in 0..n {
        let at = top * size * Mat4::from_translation(Vec3::X * ((k as f32 + 0.5) - n as f32 * 0.5) * step);
        let changed = (0..=reach as usize).find(|j| past[*j][k] != past[j + 1][k]);
        let (new, old, age) = match changed {
            Some(j) => (past[j][k], past[j + 1][k], j as f32 + frame.fract() - if slow { k as f32 * 0.6 } else { 0.0 }),
            None => (past[0][k], past[0][k], f32::MAX),
        };
        let seed = (now - changed.unwrap_or(0) as i64) as u32;
        let turns = if slow { 3 + (hash01(seed, k as u32, 0) * 3.0) as usize } else { 1 };
        let card = |t: usize| match t {
            0 => id(old),
            t if t >= turns => id(new),
            t => 1 + (hash01(seed, k as u32, t as u32) * (letters.chars.len() - 1).max(1) as f32) as usize % (letters.chars.len() - 1).max(1),
        };
        let run = (age / beat).max(0.0);
        if age < 0.0 || run >= turns as f32 {
            let c = if age < 0.0 { id(old) } else { id(new) };
            out.extend([(c * 2, at), (c * 2 + 1, at)]);
            continue;
        }
        let (a, b) = (card(run as usize), card(run as usize + 1));
        out.extend([(b * 2, at), (a * 2 + 1, at)]);
        let fall = run.fract().powf(1.5) * 180.0;
        let hinge = Mat4::from_translation(Vec3::Y * -0.04);
        let (which, angle) = if fall < 90.0 { (a * 2, fall) } else { (b * 2 + 1, fall - 180.0) };
        out.push((which, at * hinge * Mat4::from_rotation_x(angle.to_radians())));
    }
    out
}

/// What it says at a whole frame.
pub fn text_at(l: &Label<u32>, frame: i64) -> String {
    let body = if l.count.is_empty() {
        l.says.iter().rev().find(|(f, _)| *f as i64 <= frame).or(l.says.first()).map_or(String::new(), |(_, s)| s.clone())
    } else {
        let v = number(&l.count, frame.max(0) as f32, 0.0) as f64;
        let s = format!("{:.*}", l.decimals as usize, v);
        let s = if s.trim_start_matches(['-', '0', '.']).is_empty() { s.trim_start_matches('-').to_string() } else { s };
        let (sign, digits) = s.strip_prefix('-').map_or(("", s.as_str()), |d| ("-", d));
        let (whole, rest) = digits.split_at(digits.find('.').unwrap_or(digits.len()));
        let groups: Vec<&str> = whole.as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap_or("")).collect();
        format!("{sign}{}{rest}", if whole.len() > 4 { groups.join(",") } else { whole.to_string() })
    };
    format!("{}{body}{}", l.prefix, l.suffix)
}

fn facing(ir: &SceneIr, l: &Label<u32>, mut top: Mat4, frame: f32) -> Mat4 {
    if l.billboard {
        if let Some(shot) = ir.shots.iter().find(|s| frame >= s.start as f32 && frame < s.end as f32) {
            let d = eval_camera(shot, Vec3::ZERO, frame, 1080, 1920).eye - top.w_axis.truncate();
            top *= Mat4::from_rotation_z(d.x.atan2(-d.y));
        }
    }
    top
}

/// Where each character goes at `frame`, given where the prop stands.
pub fn placed(ir: &SceneIr, spec: &ResolvedStageProp, l: &Label<u32>, letters: &Letters, top: Mat4, frame: f32) -> Vec<(usize, Mat4)> {
    if l.style == LabelStyle::Flap {
        return flaps(l, letters, facing(ir, l, top, frame), frame, ir.fps as f32);
    }
    let now = frame.floor() as i64;
    let text = text_at(l, now);
    let mut pop = 1.0;
    if l.pop {
        let first = spec.window.map_or(0, |w| w[0] as i64);
        if let Some(age) = (0..7).find(|k| now - k > first && text_at(l, now - k - 1) != text) {
            pop += 0.26 * (1.0 - (age as f32 + frame.fract()) / 7.0).max(0.0).powi(2);
        }
    }
    let room = |c: char| letters.chars.iter().position(|x| *x == c).map(|i| (Some(i), letters.widths[i])).unwrap_or((None, SPACE));
    let total = text.chars().map(|c| room(c).1 + GAP).sum::<f32>() - GAP;
    let top = facing(ir, l, top, frame);
    let size = l.height as f32 * pop;
    let mut x = -total * 0.5;
    let mut out = Vec::new();
    for c in text.chars() {
        let (i, w) = room(c);
        if let Some(i) = i {
            out.push((i, top * Mat4::from_scale(Vec3::splat(size)) * Mat4::from_translation(Vec3::new(x, 0.0, -0.5))));
        }
        x += w + GAP;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(v: serde_json::Value) -> Label<u32> {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn counts_and_formats() {
        let l = label(serde_json::json!({"count": [[0, 100], [10, 0]], "prefix": "$"}));
        assert_eq!([text_at(&l, 0), text_at(&l, 5), text_at(&l, 40)], ["$100", "$50", "$0"]);
        let l = label(serde_json::json!({"count": [[0, -1234567.0]]}));
        assert!(text_at(&l, 0).starts_with("-1,234,5"));
        let l = label(serde_json::json!({"says": [[5, "NO"], [9, "SÍ"]]}));
        assert_eq!([text_at(&l, 0), text_at(&l, 9)], ["NO", "SÍ"]);
    }

    #[test]
    fn flap_board_turns_card_by_card_and_stops_on_the_text() {
        let l = label(serde_json::json!({"style": "flap", "says": [[0, "NO"], [30, "SI"]], "cells": 4}));
        let (letters, _) = letter_meshes(&l).unwrap();
        let ir_fps = 30.0;
        let at = |f: f32| flaps(&l, &letters, Mat4::IDENTITY, f, ir_fps).into_iter().map(|(k, m)| (k, m.to_cols_array().map(|x| (x * 1000.0).round() as i32))).collect::<Vec<_>>();
        assert_eq!(at(20.0), at(28.0), "still while nothing changes");
        assert_ne!(at(28.0), at(33.0), "the cards are turning");
        assert_eq!(at(150.0), at(180.0), "and they stop");
        assert_ne!(at(28.0), at(180.0));
    }

    #[test]
    fn letters_keep_their_holes() {
        let l = label(serde_json::json!({"says": [[0, "0I"]]}));
        let (letters, meshes) = letter_meshes(&l).unwrap();
        assert_eq!(letters.chars, ['0', 'I']);
        // The middle of a zero is empty on the coloured face and that of an I is not.
        let covers = |k: usize| {
            let m = &meshes[k][0].mesh;
            let p = [letters.widths[k] * 0.5, 0.5];
            m.vertices.chunks(4).any(|q| {
                q[0].normal[1] < -0.9 && q[0].pos[2] <= p[1] && q[2].pos[2] >= p[1] && q[0].pos[0].min(q[3].pos[0]) <= p[0] && q[1].pos[0].max(q[2].pos[0]) >= p[0]
            })
        };
        assert!(!covers(0) && covers(1));
    }
}
