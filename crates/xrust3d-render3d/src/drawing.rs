//! Crayon drawings as thin meshes: every line is a ribbon that remembers when it was drawn, so the
//! shader can show a drawing half done. The look of the wax is in `shader.wgsl`.

use crate::anim::eval_camera;
use crate::cast::MeshPiece;
use crate::label::spans;
use crate::materials::{surface, MaterialSpec};
use crate::mesh::{CpuMesh, Vertex};
use anyhow::{bail, Context, Result};
use glam::{Mat4, Vec2, Vec3};
use xrust3d_core::drawing::{Drawing, Hand};
use xrust3d_core::plan::SceneIr;
use xrust3d_render2d::{art_shapes, ArtShape};

/// Handwriting font first; the rest are for studios without it.
const HAND: &str = "Segoe Print, Ink Free, Comic Sans MS, Bradley Hand, sans-serif";

/// `at` is the moment (0 to 1) this point is drawn and `side` how close it is to the border of the line.
fn vertex(p: Vec2, y: f32, at: f32, side: f32) -> Vertex {
    Vertex { pos: [p.x, y, p.y], normal: [0.0, -1.0, 0.0], uv: [at, side] }
}

fn length(l: &[[f32; 2]]) -> f32 {
    l.windows(2).map(|w| Vec2::from(w[0]).distance(w[1].into())).sum()
}

/// How a line changes its width on the way.
#[derive(Clone, Copy, PartialEq)]
enum Pen {
    Even,
    Crayon,
    Brush,
}

/// Ribbon along `line` with round joints. `clock` turns metres drawn into its moment.
fn ribbon(m: &mut CpuMesh, line: &[[f32; 2]], width: f32, y: f32, step: f32, pen: Pen, clock: impl Fn(f32) -> f32) {
    let mut pts: Vec<(Vec2, f32)> = vec![(line[0].into(), 0.0)];
    for w in line.windows(2) {
        let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
        let (from, n) = (pts.last().map_or(0.0, |p| p.1), (a.distance(b) / step).ceil().max(1.0) as usize);
        pts.extend((1..=n).map(|k| (a.lerp(b, k as f32 / n as f32), from + a.distance(b) * k as f32 / n as f32)));
    }
    let whole = pts.last().map_or(1.0, |p| p.1).max(1e-6);
    let closed = Vec2::from(line[0]).distance(pts[pts.len() - 1].0) < width;
    let half = |s: f32| {
        let swell = match pen {
            Pen::Even => 1.0,
            // A hand never presses evenly.
            Pen::Crayon => 1.0 + 0.16 * (s / step * 0.9 + line[0][0] * 31.0).sin(),
            // Outlines breathe once or twice around; loose lines start and end in a point.
            Pen::Brush if closed => 1.0 + 0.32 * (s / whole * std::f32::consts::TAU * 2.0 + 0.8).sin(),
            Pen::Brush => 0.12 + 1.08 * (s / whole * std::f32::consts::PI).sin().max(0.0).powf(0.6),
        };
        width * 0.5 * swell
    };
    for w in pts.windows(2) {
        let ((a, sa), (b, sb)) = (w[0], w[1]);
        let n = (b - a).perp().normalize_or_zero();
        let base = m.vertices.len() as u32;
        for (p, s, k) in [(a, sa, -1.0), (b, sb, -1.0), (b, sb, 1.0), (a, sa, 1.0)] {
            m.vertices.push(vertex(p + n * half(s) * k, y, clock(s), k));
        }
        m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    for (p, s) in &pts {
        let base = m.vertices.len() as u32;
        m.vertices.push(vertex(*p, y, clock(*s), 0.0));
        for k in 0..8 {
            m.vertices.push(vertex(*p + Vec2::from_angle(k as f32 * std::f32::consts::FRAC_PI_4) * half(*s), y, clock(*s), 1.0));
            m.indices.extend([base, base + 1 + k, base + 1 + (k + 1) % 8]);
        }
    }
}

/// Inside of a shape, cut in horizontal bands. `clock` tells when each point is painted and `dusk` how far it is from the light.
/// Bands overlap by `lap`, so that no seam shows between them.
fn wash(m: &mut CpuMesh, lines: &Vec<Vec<[f32; 2]>>, y: f32, lap: f32, clock: impl Fn(Vec2) -> f32, dusk: impl Fn(Vec2) -> f32) {
    let mut cuts: Vec<f32> = lines.iter().flatten().map(|p| p[1]).collect();
    cuts.sort_by(f32::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    for w in cuts.windows(2) {
        for [l, r] in spans(&[lines], (w[0] + w[1]) * 0.5) {
            let x = |e: ([f32; 2], [f32; 2]), z: f32| e.0[0] + (e.1[0] - e.0[0]) * (z - e.0[1]) / (e.1[1] - e.0[1]);
            let base = m.vertices.len() as u32;
            for (e, z) in [(l, w[0] - lap), (r, w[0] - lap), (r, w[1] + lap), (l, w[1] + lap)] {
                let p = Vec2::new(x(e, z), z);
                m.vertices.push(vertex(p, y, clock(p), dusk(p)));
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        }
    }
}

/// Rounds the facets of a curve and keeps its corners: those that turn more than 40 degrees.
fn rounded(l: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut out = l.to_vec();
    for _ in 0..3 {
        let p: Vec<Vec2> = out.iter().map(|p| Vec2::from(*p)).collect();
        out = Vec::with_capacity(p.len() * 2);
        for (i, c) in p.iter().enumerate() {
            let bend = (i > 0 && i + 1 < p.len()).then(|| (*c - p[i - 1]).angle_to(p[i + 1] - *c).abs()).unwrap_or(9.0);
            if (0.01..0.7).contains(&bend) {
                out.extend([p[i - 1], p[i + 1]].map(|q| c.lerp(q, 0.25).to_array()));
            } else {
                out.push(c.to_array());
            }
        }
    }
    out
}

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("{r:02x}{g:02x}{b:02x}")
}

fn wax(color: &str, id: u32, d: &Drawing<u32>) -> MaterialSpec {
    let mut m = MaterialSpec::solid(color, 0.0, 0.9);
    (m.surface, m.detail_scale, m.wetness, m.clearcoat) = (id, d.height as f32, d.boil as f32, d.light as f32);
    match d.hand {
        Hand::Clean | Hand::Auto => {
            m.wetness = 0.0;
            m.live[2][3] = 2.0;
        }
        Hand::Anime => {
            m.wetness *= 0.12;
            m.live[2][3] = 1.0;
        }
        Hand::Crayon => {}
    }
    m
}

/// Shapes of one page as layers, in metres.
fn page(shapes: &[ArtShape], d: &Drawing<u32>, writing: bool) -> Vec<MeshPiece> {
    let size = d.height as f32;
    let pen = match d.hand {
        Hand::Clean | Hand::Auto => Pen::Even,
        Hand::Anime => Pen::Brush,
        Hand::Crayon => Pen::Crayon,
    };
    let layer = 0.0016 * size.max(0.6);
    let area = |s: &ArtShape| {
        let pts = || s.lines.iter().flatten().map(|p| Vec2::from(*p));
        (pts().fold(Vec2::MAX, Vec2::min), pts().fold(Vec2::MIN, Vec2::max))
    };
    // Big shapes take longer, though not in proportion: a hand speeds up.
    let cost = |s: &ArtShape| {
        let (lo, hi) = area(s);
        let ink = if s.stroke.is_some() { s.lines.iter().map(|l| length(l)).sum::<f32>().sqrt() } else { 0.0 };
        (ink, if s.fill.is_some() { (hi - lo).length().sqrt() * if writing { 1.0 } else { 0.7 } } else { 0.0 })
    };
    let total: f32 = shapes.iter().map(|s| cost(s)).map(|c| c.0 + c.1).sum::<f32>().max(1e-6);
    let mut out = Vec::new();
    let mut paper = CpuMesh::new();
    let mut t = 0.0;
    for (k, s) in shapes.iter().enumerate() {
        let (ink, paint) = cost(s);
        let (t0, t1, t2) = (t / total, (t + ink) / total, (t + ink + paint) / total);
        t += ink + paint;
        let (lo, hi) = area(s);
        let y = -(k as f32 + 1.0) * 2.0 * layer;
        // Crossed diagonally, or as it is read.
        let across = |p: Vec2| {
            let q = (p - lo) / (hi - lo).max(Vec2::splat(1e-5));
            if writing { q.x } else { (q.x + 1.0 - q.y) * 0.5 }
        };
        let (from, to) = s.lines.iter().flatten().map(|p| across(Vec2::from(*p))).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
        let swept = |p: Vec2| t1 + (t2 - t1) * (across(p) - from) / (to - from).max(1e-5);
        let mut piece = |mesh: CpuMesh, rgb: [u8; 3], id: u32| {
            if !mesh.indices.is_empty() {
                out.push(MeshPiece { mesh, mat: wax(&hex(rgb), id, d), local_mat: Mat4::IDENTITY });
            }
        };
        if let Some(rgb) = s.fill {
            let mut m = CpuMesh::new();
            let shaded = d.hand == Hand::Anime && !writing;
            wash(&mut m, &s.lines, y, if shaded { 0.0008 * size } else { 0.0 }, swept, |p| if shaded { across(p) } else { 0.0 });
            // Letters are too thin to be hatched.
            piece(m, rgb, if writing { surface::WAX_LINE } else { surface::WAX_FILL });
        }
        let whole: f32 = s.lines.iter().map(|l| length(l)).sum::<f32>().max(1e-6);
        let step = 0.045 * size;
        if let Some((rgb, width)) = s.stroke {
            let mut m = CpuMesh::new();
            let mut done = 0.0;
            for l in &s.lines {
                ribbon(&mut m, l, width, y - layer, step, pen, |x| t0 + (t1 - t0) * (done + x) / whole);
                done += length(l);
            }
            piece(m, rgb, surface::WAX_LINE);
        }
        if d.paper > 0.0 {
            let width = s.stroke.map_or(0.0, |s| s.1) + 2.0 * d.paper as f32 * size;
            if s.fill.is_some() {
                wash(&mut paper, &s.lines, 0.0, 0.0, |_| t0, |_| 0.0);
            }
            for l in &s.lines {
                ribbon(&mut paper, l, width, 0.0, step, Pen::Even, |_| t0);
            }
        }
    }
    if !paper.indices.is_empty() {
        out.insert(0, MeshPiece { mesh: paper, mat: wax("fbf8ee", surface::WAX_LINE, d), local_mat: Mat4::IDENTITY });
    }
    out
}

/// Meshes of every drawing of a prop, in the order of its `cards`; a text is a single one.
pub fn drawing_meshes(d: &Drawing<u32>, who: &str) -> Result<Vec<Vec<MeshPiece>>> {
    let size = d.height as f32;
    let scaled = |mut shapes: Vec<ArtShape>, k: f32| {
        for s in &mut shapes {
            s.lines.iter_mut().flatten().for_each(|p| *p = p.map(|v| v * k));
            if let Some((_, w)) = &mut s.stroke {
                *w *= k;
            }
            if d.hand == Hand::Anime {
                s.lines.iter_mut().for_each(|l| *l = rounded(l));
            }
        }
        shapes
    };
    if let Some(text) = &d.text {
        let lines: Vec<&str> = text.lines().collect();
        let tall = 150.0;
        let rows: String = lines
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let safe = l.replace('&', "&amp;").replace('<', "&lt;");
                format!(r##"<text x="3000" y="{}" text-anchor="middle">{safe}</text>"##, 110.0 + i as f32 * tall)
            })
            .collect();
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 6000 {}" font-family="{HAND}" font-weight="700" font-size="100" fill="#{}">{rows}</svg>"##,
            tall * lines.len() as f32,
            d.color.trim_start_matches('#'),
        );
        let (shapes, _) = art_shapes(&svg).with_context(|| format!("Dibujo '{who}'"))?;
        if shapes.is_empty() {
            bail!("Dibujo '{who}': ninguna fuente sabe escribir '{text}'");
        }
        return Ok(vec![page(&scaled(shapes, size / tall), d, true)]);
    }
    d.cards
        .iter()
        .map(|(name, svg)| {
            let (shapes, [_, tall]) = art_shapes(svg).with_context(|| format!("Dibujo '{who}' ({name})"))?;
            if shapes.is_empty() {
                bail!("Dibujo '{who}': '{name}' no tiene ningún trazo");
            }
            Ok(page(&scaled(shapes, size / tall.max(1.0)), d, false))
        })
        .collect()
}

/// Matrix of the drawing on view, given where the prop stands.
pub fn facing(ir: &SceneIr, d: &Drawing<u32>, top: Mat4, frame: f32) -> Mat4 {
    if d.billboard {
        if let Some(shot) = ir.shots.iter().find(|s| frame >= s.start as f32 && frame < s.end as f32) {
            let to = eval_camera(shot, Vec3::ZERO, frame, 1080, 1920).eye - top.w_axis.truncate();
            return top * Mat4::from_rotation_z(to.x.atan2(-to.y));
        }
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use xrust3d_core::time::{FrameRef, TimeResolver};

    fn drawing(v: serde_json::Value) -> Drawing<u32> {
        serde_json::from_value::<Drawing<FrameRef>>(v).unwrap().resolve(&TimeResolver::new(&[], &[]), &[], "x").unwrap()
    }

    #[test]
    fn rounding_keeps_corners_and_ends() {
        let l = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.8, 1.9]];
        let r = rounded(&l);
        assert!(r.len() > l.len() && r[0] == l[0] && r[r.len() - 1] == l[3]);
        assert!(r.contains(&l[1]) && !r.contains(&l[2]));
    }

    #[test]
    fn the_anime_hand_shades_one_side_and_thins_loose_lines() {
        let of = |hand: &str| drawing_meshes(&drawing(serde_json::json!({"show": "corazon", "height": 2.0, "hand": hand})), "x").unwrap().remove(0);
        let (wax, ink, clean) = (of("crayon"), of("anime"), of("clean"));
        assert!(clean.iter().all(|p| p.mat.live[2][3] == 2.0 && p.mat.wetness == 0.0));
        let dusk = |p: &[MeshPiece]| p[0].mesh.vertices.iter().map(|v| v.uv[1]).fold(0.0, f32::max);
        assert!(dusk(&wax) == 0.0 && dusk(&ink) > 0.7);
        assert!(ink.iter().all(|p| p.mat.live[2][3] == 1.0) && wax.iter().all(|p| p.mat.live[2][3] == 0.0));
        // The last ribbon is the glint, a loose line.
        let start = |p: &[MeshPiece]| { let v = &p[p.len() - 1].mesh.vertices; Vec3::from(v[0].pos).distance(v[3].pos.into()) };
        assert!(start(&ink) < start(&wax) * 0.4);
    }

    #[test]
    fn every_stock_drawing_can_be_drawn_from_start_to_end() {
        for (name, _) in xrust3d_core::drawing::STOCK {
            let cards = drawing_meshes(&drawing(serde_json::json!({"show": name, "height": 2.0, "paper": 0.03})), name).unwrap();
            let at: Vec<f32> = cards[0].iter().flat_map(|p| p.mesh.vertices.iter().map(|v| v.uv[0])).collect();
            let (lo, hi) = at.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            assert!(lo.abs() < 0.02 && (hi - 1.0).abs() < 0.02, "{name}: {lo}..{hi}");
            let top = cards[0].iter().flat_map(|p| p.mesh.vertices.iter().map(|v| v.pos[2])).fold(f32::MIN, f32::max);
            // The closed eye leaves its upper part empty, so it blinks in the same place as the open one.
            let least = if *name == "ojo_cerrado" { 1.0 } else { 1.6 };
            assert!((least..2.4).contains(&top), "{name} mide {top}");
        }
    }

    #[test]
    fn handwriting_is_read_from_left_to_right() {
        let cards = drawing_meshes(&drawing(serde_json::json!({"text": "NO MIRES", "height": 0.5})), "x").unwrap();
        let v: Vec<&Vertex> = cards[0].iter().flat_map(|p| &p.mesh.vertices).collect();
        let (first, last) = (v.iter().min_by(|a, b| a.pos[0].total_cmp(&b.pos[0])).unwrap(), v.iter().max_by(|a, b| a.pos[0].total_cmp(&b.pos[0])).unwrap());
        assert!(first.uv[0] < 0.05 && last.uv[0] > 0.95 && last.pos[0] - first.pos[0] > 1.0);
    }
}
