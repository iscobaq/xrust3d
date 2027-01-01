//! Objects described as data in the plan (`models`), and breaking any mesh into solid chunks.

use crate::cast::MeshPiece;
use crate::materials::MaterialSpec;
use crate::mesh::{beveled_box, cylinder, torus, trs_deg, uv_sphere, CpuMesh, Vertex};
use crate::star_village::cone_mesh;
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashMap;
use xrust3d_core::motion::{ModelPart, PartMaterial, PartShape};

fn part_material(p: &ModelPart) -> MaterialSpec {
    let c = p.color.as_str();
    if p.shape == PartShape::Grass {
        return MaterialSpec::blade(c);
    }
    if p.shape == PartShape::Sheet {
        let mut m = MaterialSpec::solid(c, 0.0, 0.78);
        m.texture = p.file.as_ref().map(|_| print_key(p));
        if p.glow > 0.0 {
            m.emissive = MaterialSpec::emissive(c, 0.0, 0.78, p.glow as f32).emissive;
        }
        return m;
    }
    if p.glow > 0.0 {
        return MaterialSpec::emissive(c, 0.05, 0.25, p.glow as f32);
    }
    match p.material {
        PartMaterial::Plain => MaterialSpec::solid(c, 0.02, 0.55),
        // The renderer has no mirror environment, so full metal would only reflect darkness.
        PartMaterial::Metal => MaterialSpec::solid(c, 0.30, 0.26).with_clearcoat(0.7),
        PartMaterial::Wood => MaterialSpec::wood(c),
        PartMaterial::Stone => MaterialSpec::stone(c),
        PartMaterial::Cobble => MaterialSpec::cobble(c, 0.0),
        PartMaterial::Stucco => MaterialSpec::stucco(c),
        PartMaterial::Shingles => MaterialSpec::shingles(c),
        PartMaterial::Cloth => MaterialSpec::cloth(c),
        PartMaterial::Foliage => MaterialSpec::foliage(c),
        PartMaterial::Water => MaterialSpec::water(c),
        PartMaterial::Glass => MaterialSpec::glass(c),
        PartMaterial::Snow => MaterialSpec::snow(c),
        PartMaterial::Tile => MaterialSpec::tile(c),
        PartMaterial::Skin => MaterialSpec::skin(c),
        PartMaterial::Turf => MaterialSpec::turf(c),
        PartMaterial::Dirt => MaterialSpec::dirt(c),
        PartMaterial::Knit => MaterialSpec::knit(c),
        PartMaterial::Leaves => MaterialSpec::leaves(c),
        PartMaterial::Bark => MaterialSpec::bark(c),
        PartMaterial::Rock => MaterialSpec::solid(c,0.0,0.88).with_surface(crate::materials::surface::ROCK,1.0,0.0),
    }
}

/// Bent blades rooted on `z = 0`, thicker in tufts, and a fringe that hangs over the edges of the patch.
fn grass([w, d, h]: [f32; 3], density: f32) -> CpuMesh {
    let n = (w * d * density).ceil().max(1.0) as u32;
    let fringe = ((w + d) * 2.0 * density.sqrt() * 1.6) as u32;
    let mut m = CpuMesh::new();
    for i in 0..n + fringe {
        let r = |k| hash01(0x6A55, i, k);
        let hanging = i >= n;
        let (at, turn) = if hanging {
            // Along one of the four sides, facing out.
            let t = r(0) * (w + d) * 2.0;
            let (x, y, a) = if t < w {
                (t - w * 0.5, -d * 0.5, -0.5)
            } else if t < w + d {
                (w * 0.5, t - w - d * 0.5, 0.0)
            } else if t < w * 2.0 + d {
                (t - w * 1.5 - d, d * 0.5, 0.5)
            } else {
                (-w * 0.5, t - w * 2.0 - d * 1.5, 1.0)
            };
            (Vec3::new(x, y, -r(5) * h * 0.35), (a + (r(1) - 0.5) * 0.5) * std::f32::consts::PI)
        } else {
            (Vec3::new((r(0) - 0.5) * w, (r(6) - 0.5) * d, 0.0), r(1) * std::f32::consts::TAU)
        };
        let tuft = 0.5 + 0.5 * ((at.x * 2.3 + 1.7).sin() * (at.y * 2.9 - 0.6).sin() + (at.x * 0.9 - at.y * 1.3).cos() * 0.6);
        let tall = h * if hanging { 0.55 + 0.45 * r(2) } else { (0.35 + 0.65 * tuft.clamp(0.0, 1.0)) * (0.6 + 0.4 * r(2)) };
        let wide = h * (0.11 + 0.07 * r(3));
        let out = Vec3::new(turn.cos(), turn.sin(), 0.0);
        let side = Vec3::new(-out.y, out.x, 0.0);
        // Root, middle and tip of the curve.
        let (lean, drop) = if hanging { (0.75, -0.35 - 0.5 * r(4)) } else { (0.25 + 0.55 * r(4), 1.0) };
        let mid = at + out * lean * tall * 0.35 + Vec3::Z * tall * if hanging { 0.16 } else { 0.58 };
        let tip = at + out * lean * tall + Vec3::Z * tall * drop;
        let face = (out * 0.35 + Vec3::Z).normalize();
        let base = m.vertices.len() as u32;
        for (p, v) in [(at - side * wide, 0.0), (at + side * wide, 0.0), (mid - side * wide * 0.75, 0.55), (mid + side * wide * 0.75, 0.55), (tip, 1.0)] {
            m.vertices.push(Vertex { pos: p.to_array(), normal: face.to_array(), uv: [r(7), v] });
        }
        m.indices.extend([0u32, 1, 2, 1, 3, 2, 2, 3, 4].map(|k| base + k));
    }
    m
}

/// Name of the picture printed on a sheet; the same drawing is painted again for another proportion.
pub fn print_key(p: &ModelPart) -> String {
    format!("print:{}:{:.3}", p.file.as_deref().unwrap_or_default(), p.size[1] / p.size[0])
}

/// Paper lying on the floor, with enough points to bend and its print on both sides.
fn sheet([w, d, thick]: [f32; 3], curl: f32) -> CpuMesh {
    let long = w.max(d);
    let steps = |v: f32| ((v / long * 14.0).ceil() as u32).clamp(4, 14);
    let (nx, ny) = (steps(w), steps(d));
    let bend = curl.to_radians() / w;
    let spot = |x: f32, y: f32, up: f32| {
        if bend.abs() < 1e-4 {
            return (Vec3::new(x, y, up), Vec3::Z);
        }
        let (a, r) = (x * bend, 1.0 / bend);
        (Vec3::new(a.sin() * (r - up), y, r - a.cos() * (r - up)), Vec3::new(-a.sin(), 0.0, a.cos()))
    };
    let mut m = CpuMesh::new();
    for side in [1.0f32, -1.0] {
        let base = m.vertices.len() as u32;
        for j in 0..=ny {
            for i in 0..=nx {
                let (u, v) = (i as f32 / nx as f32, j as f32 / ny as f32);
                let (pos, n) = spot((u - 0.5) * w, (v - 0.5) * d, side * thick * 0.5);
                m.vertices.push(Vertex { pos: pos.to_array(), normal: (n * side).to_array(), uv: [if side > 0.0 { u } else { 1.0 - u }, 1.0 - v] });
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let a = base + j * (nx + 1) + i;
                let (b, c, e) = (a + 1, a + nx + 2, a + nx + 1);
                m.indices.extend(if side > 0.0 { [a, b, c, a, c, e] } else { [a, c, b, a, e, c] });
            }
        }
    }
    // The rim, so the edge is not a gap.
    let rim: Vec<(f32, f32)> = (0..nx).map(|i| (i, 0)).chain((0..ny).map(|j| (nx, j))).chain((0..nx).map(|i| (nx - i, ny))).chain((0..ny).map(|j| (0, ny - j)))
        .map(|(i, j)| (((i as f32 / nx as f32) - 0.5) * w, ((j as f32 / ny as f32) - 0.5) * d)).collect();
    for (k, a) in rim.iter().enumerate() {
        let b = rim[(k + 1) % rim.len()];
        let out = Vec3::new(b.1 - a.1, a.0 - b.0, 0.0).normalize_or(Vec3::X);
        let base = m.vertices.len() as u32;
        for (q, up) in [(*a, -0.5), (b, -0.5), (b, 0.5), (*a, 0.5)] {
            m.vertices.push(Vertex { pos: spot(q.0, q.1, up * thick).0.to_array(), normal: out.to_array(), uv: [q.0 / w + 0.5, 0.5 - q.1 / d] });
        }
        m.indices.extend([0u32, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    m
}

fn part_mesh(p: &ModelPart) -> CpuMesh {
    let s = p.size.map(|v| v as f32);
    let unit = |m: CpuMesh| {
        let mut out = CpuMesh::new();
        out.append_transformed(&m, Mat4::from_scale(Vec3::from(s)));
        out
    };
    // Enough facets for the size on screen without wasting them on coins.
    let segs = (18.0 + s[0].max(s[1]) * 14.0).clamp(18.0, 64.0) as u32;
    match p.shape {
        PartShape::Box => {
            let min = s[0].min(s[1]).min(s[2]);
            let bevel = p.bevel.map_or((min * 0.08).min(0.03), |b| b as f32).clamp(0.0, min * 0.49);
            beveled_box(s, bevel, 1.0)
        }
        PartShape::Sphere => unit(uv_sphere(0.5, [1.0; 3], segs, segs / 2, false)),
        PartShape::Gem => unit(uv_sphere(0.5, [1.0; 3], 6, 4, true)),
        PartShape::Cylinder => unit(cylinder(0.5, 1.0, segs)),
        PartShape::Cone => unit(cone_mesh(0.5, 0.5 * p.taper.clamp(0.0, 1.0) as f32, 1.0, segs)),
        PartShape::Torus => {
            let tube = s[2] * 0.5;
            let mut out = CpuMesh::new();
            let major = (s[0] * 0.5 - tube).max(tube * 0.5);
            out.append_transformed(&torus(major, tube, segs.max(32), 12), Mat4::from_scale(Vec3::new(1.0, s[1] / s[0], 1.0)));
            out
        }
        PartShape::Grass => grass(s, p.density.unwrap_or(90.0) as f32),
        PartShape::Sheet => sheet(s, p.curl as f32),
        PartShape::Glb => unreachable!("los GLB se leen en glb.rs"),
    }
}

/// Scale matrix that turns a GLB part's rest bounds into the size requested by `p`.
pub fn glb_scale_mat(p: &ModelPart) -> Mat4 {
    let pieces = crate::glb::pieces(p.file.as_deref().unwrap_or_default());
    let (lo, hi) = bounds(&pieces);
    let own = (hi - lo).to_array();
    let want = |i: usize| (p.size[i] > 0.0 && own[i] > 1e-6).then(|| p.size[i] as f32 / own[i]);
    let ratios: Vec<f32> = (0..3).filter_map(want).collect();
    let rest = if ratios.is_empty() { 1.0 } else { ratios.iter().product::<f32>().powf(1.0 / ratios.len() as f32) };
    Mat4::from_scale(Vec3::from([0, 1, 2].map(|i| want(i).unwrap_or(rest))))
}

/// Pieces of a GLB part, scaled to the size the plan asks for.
fn glb_pieces(p: &ModelPart) -> Vec<MeshPiece> {
    let mut pieces = crate::glb::pieces(p.file.as_deref().unwrap_or_default()).to_vec();
    let scale = glb_scale_mat(p);
    for piece in &mut pieces {
        let mut m = CpuMesh::new();
        m.append_transformed(&piece.mesh, scale);
        piece.mesh = m;
    }
    pieces
}

/// Return any animated GLB parts (`(clip, local_trs * scale_mat)`) referenced by `parts`.
pub fn animated_glb_parts(parts: &[ModelPart]) -> anyhow::Result<Vec<(crate::glb::Playback, Mat4)>> {
    parts
        .iter()
        .filter(|p| p.shape == PartShape::Glb)
        .filter_map(|p| {
            let clip = crate::glb::animated(p.file.as_deref()?)?;
            let m = trs_deg(p.loc.map(|v| v as f32), p.rot.map(|v| v as f32), [1.0; 3]) * glb_scale_mat(p);
            Some(crate::glb::Playback::new(clip, &p.playback).map(|play| (play, m)))
        })
        .collect()
}

/// One piece per material, so a coin or a palm tree costs one to three draws.
pub fn build_model(parts: &[ModelPart]) -> Vec<MeshPiece> {
    let mut out: Vec<(String, MeshPiece)> = Vec::new();
    for p in parts {
        let m = trs_deg(p.loc.map(|v| v as f32), p.rot.map(|v| v as f32), [1.0; 3]);
        let solids = if p.shape == PartShape::Glb {
            glb_pieces(p).into_iter().map(|g| (g.mat, g.mesh)).collect()
        } else {
            vec![(part_material(p), part_mesh(p))]
        };
        for (mat, mesh) in solids {
            let key = format!("{mat:?}");
            let i = out.iter().position(|(k, _)| *k == key).unwrap_or_else(|| {
                out.push((key, MeshPiece { mesh: CpuMesh::new(), mat, local_mat: Mat4::IDENTITY }));
                out.len() - 1
            });
            out[i].1.mesh.append_transformed(&mesh, m);
        }
    }
    out.into_iter().map(|(_, p)| p).collect()
}

/// Tie procedural texture to the object instead of the world, so it does not swim while the object
/// moves or grows. A negative scale is how the shader is told.
pub fn anchor_surface(mat: &mut MaterialSpec) {
    if mat.surface != crate::materials::surface::WATER {
        mat.detail_scale = -mat.detail_scale.abs();
    }
}

/// Deterministic random number in `[0, 1)`.
pub fn hash01(seed: u32, i: u32, k: u32) -> f32 {
    let mut h = seed.wrapping_mul(0x9E37_79B1) ^ i.wrapping_mul(0x85EB_CA77) ^ k.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

pub fn bounds(pieces: &[MeshPiece]) -> (Vec3, Vec3) {
    let mut b = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in pieces {
        for v in &p.mesh.vertices {
            let q = p.local_mat.transform_point3(Vec3::from(v.pos));
            b = (b.0.min(q), b.1.max(q));
        }
    }
    if b.0.x > b.1.x { (Vec3::ZERO, Vec3::ZERO) } else { b }
}

// ---------- Fracture ----------

/// Split a mesh into its connected solids (a tower, its roof, each window...).
fn components(mesh: &CpuMesh) -> Vec<CpuMesh> {
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut ids: HashMap<[i32; 3], usize> = HashMap::new();
    let weld: Vec<usize> = mesh
        .vertices
        .iter()
        .map(|v| {
            let n = ids.len();
            *ids.entry(v.pos.map(|x| (x * 20_000.0).round() as i32)).or_insert(n)
        })
        .collect();
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    for t in mesh.indices.chunks_exact(3) {
        for k in 1..3 {
            let (a, b) = (root(&mut parent, weld[t[0] as usize]), root(&mut parent, weld[t[k] as usize]));
            parent[a] = b;
        }
    }
    let mut slot: HashMap<usize, usize> = HashMap::new();
    let mut out: Vec<CpuMesh> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let r = root(&mut parent, weld[t[0] as usize]);
        let i = *slot.entry(r).or_insert_with(|| {
            out.push(CpuMesh::new());
            out.len() - 1
        });
        let part = &mut out[i];
        for &v in t {
            part.indices.push(part.vertices.len() as u32);
            part.vertices.push(mesh.vertices[v as usize]);
        }
    }
    out
}

/// Keep the side of a convex solid where `n·p <= d` and close the cut.
pub(crate) fn cut_solid(mesh: &CpuMesh, n: Vec3, d: f32) -> CpuMesh {
    let dist = |v: &Vertex| d - n.dot(Vec3::from(v.pos));
    let mut out = CpuMesh::new();
    let mut rim: Vec<Vec3> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let tri: [Vertex; 3] = std::array::from_fn(|i| mesh.vertices[t[i] as usize]);
        let mut poly: Vec<Vertex> = Vec::with_capacity(4);
        for i in 0..3 {
            let (a, b) = (&tri[i], &tri[(i + 1) % 3]);
            let (da, db) = (dist(a), dist(b));
            if da >= 0.0 {
                poly.push(*a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let k = da / (da - db);
                let pos = Vec3::from(a.pos).lerp(Vec3::from(b.pos), k);
                rim.push(pos);
                poly.push(Vertex {
                    pos: pos.to_array(),
                    normal: Vec3::from(a.normal).lerp(Vec3::from(b.normal), k).normalize_or_zero().to_array(),
                    uv: Vec2::from(a.uv).lerp(Vec2::from(b.uv), k).to_array(),
                });
            }
        }
        if poly.len() >= 3 {
            let base = out.vertices.len() as u32;
            for i in 2..poly.len() as u32 {
                out.indices.extend_from_slice(&[base, base + i - 1, base + i]);
            }
            out.vertices.extend(poly);
        }
    }
    if rim.len() >= 3 {
        let c = rim.iter().sum::<Vec3>() / rim.len() as f32;
        let (ax, ay) = n.any_orthonormal_pair();
        let angle = |p: &Vec3| (*p - c).dot(ay).atan2((*p - c).dot(ax));
        rim.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        let base = out.vertices.len() as u32;
        let vert = |p: Vec3| Vertex { pos: p.to_array(), normal: n.to_array(), uv: [0.5, 0.5] };
        out.vertices.push(vert(c));
        out.vertices.extend(rim.iter().map(|p| vert(*p)));
        let k = rim.len() as u32;
        let flip = ax.cross(ay).dot(n) < 0.0;
        for i in 0..k {
            let (a, b) = (base + 1 + i, base + 1 + (i + 1) % k);
            out.indices.extend_from_slice(&if flip { [base, b, a] } else { [base, a, b] });
        }
    }
    out
}

/// Break `pieces` into about `count` Voronoi chunks. Each chunk keeps every material it crosses,
/// and its cuts are closed so it reads as solid.
pub fn fracture(pieces: &[MeshPiece], count: u32, seed: u32) -> Vec<Vec<MeshPiece>> {
    let solids: Vec<(usize, CpuMesh, Vec3, Vec3)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(i, p)| {
            let mut baked = CpuMesh::new();
            baked.append_transformed(&p.mesh, p.local_mat);
            components(&baked).into_iter().map(move |m| {
                let (lo, hi) = m.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), v| (l.min(v.pos.into()), h.max(v.pos.into())));
                (i, m, lo, hi)
            })
        })
        .collect();
    let volume = |(_, _, lo, hi): &(usize, CpuMesh, Vec3, Vec3)| (*hi - *lo).max(Vec3::splat(0.01)).element_product();
    let total: f32 = solids.iter().map(volume).sum();
    let seeds: Vec<Vec3> = (0..count)
        .filter_map(|i| {
            let mut pick = hash01(seed, i, 0) * total;
            let s = solids.iter().find(|s| {
                pick -= volume(s);
                pick <= 0.0
            });
            let (_, _, lo, hi) = s.or(solids.last())?;
            let r = Vec3::new(hash01(seed, i, 1), hash01(seed, i, 2), hash01(seed, i, 3));
            Some(*lo + (*hi - *lo) * r)
        })
        .collect();

    let mut chunks = Vec::new();
    for (i, s) in seeds.iter().enumerate() {
        let mut others: Vec<Vec3> = seeds.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, p)| *p).collect();
        others.sort_by(|a, b| a.distance_squared(*s).total_cmp(&b.distance_squared(*s)));
        let mut chunk: Vec<(usize, CpuMesh)> = Vec::new();
        for (piece, solid, lo, hi) in &solids {
            let mut m = solid.clone();
            let far = (*lo - *s).abs().max((*hi - *s).abs()).length();
            for o in &others {
                let gap = *o - *s;
                // Further seeds cannot reach what is left of this solid.
                if gap.length() * 0.5 > far || m.indices.is_empty() {
                    break;
                }
                let n = gap.normalize_or_zero();
                m = cut_solid(&m, n, n.dot((*o + *s) * 0.5));
            }
            if m.indices.is_empty() {
                continue;
            }
            match chunk.iter_mut().find(|(k, _)| k == piece) {
                Some((_, acc)) => acc.append_transformed(&m, Mat4::IDENTITY),
                None => chunk.push((*piece, m)),
            }
        }
        if !chunk.is_empty() {
            chunks.push(
                chunk
                    .into_iter()
                    .map(|(k, mesh)| MeshPiece { mesh, mat: pieces[k].mat.clone(), local_mat: Mat4::IDENTITY })
                    .collect(),
            );
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &CpuMesh) -> f32 {
        m.indices
            .chunks_exact(3)
            .map(|t| {
                let p: [Vec3; 3] = std::array::from_fn(|i| Vec3::from(m.vertices[t[i] as usize].pos));
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum()
    }

    #[test]
    fn grass_covers_the_patch_and_only_hangs_a_little() {
        let m = grass([4.0, 2.0, 0.3], 90.0);
        let blades = m.vertices.len() / 5;
        assert!(blades >= 720 && blades < 1200, "{blades}");
        assert_eq!(m.indices.len(), blades * 9);
        assert!(m.vertices.iter().all(|v| v.pos[0].abs() < 2.4 && v.pos[1].abs() < 1.4 && v.pos[2] > -0.5 && v.pos[2] < 0.35));
        for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            assert!(m.vertices.iter().any(|v| v.pos[0] * sx > 1.6 && v.pos[1] * sy > 0.7));
        }
    }

    #[test]
    fn a_sheet_keeps_its_length_when_it_curls() {
        let (flat, curled) = (sheet([1.0, 0.5, 0.004], 0.0), sheet([1.0, 0.5, 0.004], 90.0));
        let span = |m: &CpuMesh, k: usize| m.vertices.iter().map(|v| v.pos[k]).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        let (x0, x1) = span(&flat, 0);
        assert!((x1 - x0 - 1.0).abs() < 0.01);
        // A quarter of a circle one metre long: chord 0.9003, sagitta 0.1865.
        let ((x0, x1), (z0, z1)) = (span(&curled, 0), span(&curled, 2));
        assert!((x1 - x0 - 0.900).abs() < 0.02 && (z1 - z0 - 0.187).abs() < 0.02, "{} {}", x1 - x0, z1 - z0);
    }

    #[test]
    fn chunks_are_closed_and_add_up_to_the_original() {
        let parts: Vec<ModelPart> = serde_json::from_value(serde_json::json!([
            {"shape":"box","size":[2,1,3],"loc":[0,0,1.5],"color":"aa8866","material":"stone"},
            {"shape":"sphere","size":[1,1,1],"loc":[0,0,3.6],"color":"ffcc33"}
        ]))
        .unwrap();
        let model = build_model(&parts);
        let whole: f32 = model.iter().map(|p| volume(&p.mesh)).sum();
        assert!(whole.abs() > 6.0, "{whole}");
        let chunks = fracture(&model, 30, 7);
        assert!(chunks.len() > 20);
        let sum: f32 = chunks.iter().flatten().map(|p| volume(&p.mesh)).sum();
        assert!((sum - whole).abs() < whole.abs() * 0.01, "{sum} vs {whole}");
    }

    #[test]
    fn model_size_is_its_bounding_box() {
        for shape in ["box", "sphere", "cylinder", "cone", "torus"] {
            let parts: Vec<ModelPart> =
                serde_json::from_value(serde_json::json!([{"shape":shape,"size":[2.0,2.0,0.5],"color":"ffffff"}])).unwrap();
            let (lo, hi) = bounds(&build_model(&parts));
            assert!((hi - lo - Vec3::new(2.0, 2.0, 0.5)).abs().max_element() < 0.02, "{shape}: {lo} {hi}");
        }
    }
}
