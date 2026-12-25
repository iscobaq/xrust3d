//! Solid text and counters inside the world (`"kind": "label"`): a price on a chest, points over a head, a deadline.

use crate::anim::eval_camera;
use crate::cast::MeshPiece;
use crate::materials::MaterialSpec;
use crate::mesh::{CpuMesh, Vertex};
use crate::weather::number;
use anyhow::{bail, Result};
use glam::{Mat4, Vec3};
use xrust3d_core::motion::Label;
use xrust3d_core::plan::{ResolvedStageProp, SceneIr};
use xrust3d_render2d::{glyph_shapes, GlyphShape};

const BORDER: f32 = 0.13;
const GAP: f32 = 0.10;
const SPACE: f32 = 0.34;

pub struct Letters {
    chars: Vec<char>,
    widths: Vec<f32>,
}

/// Spans covered at height `z` by any of the groups, each filled with the non-zero rule.
fn spans(groups: &[&Vec<Vec<[f32; 2]>>], z: f32) -> Vec<[([f32; 2], [f32; 2]); 2]> {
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
    Ok((Letters { chars, widths }, meshes))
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

/// Where each character goes at `frame`, given where the prop stands.
pub fn placed(ir: &SceneIr, spec: &ResolvedStageProp, l: &Label<u32>, letters: &Letters, top: Mat4, frame: f32) -> Vec<(usize, Mat4)> {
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
    let mut top = top;
    if l.billboard {
        if let Some(shot) = ir.shots.iter().find(|s| frame >= s.start as f32 && frame < s.end as f32) {
            let d = eval_camera(shot, Vec3::ZERO, frame, 1080, 1920).eye - top.w_axis.truncate();
            top *= Mat4::from_rotation_z(d.x.atan2(-d.y));
        }
    }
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
