//! Drawing many objects cheaply: every copy of a mesh goes out in one instanced draw, whatever a
//! view cannot see is left out, and far copies of heavy models use a lighter mesh.

use crate::mesh::{CpuMesh, Vertex};
use crate::shade::ShadowView;
use crate::{DrawCmd, DrawUniform, GpuMesh};
use glam::{IVec3, Mat4, Vec3, Vec4};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

/// Copies above this count belong to crowds: only they use the lighter meshes.
pub const CROWD: usize = 600;

/// Half-spaces a view can see.
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// `open_near` keeps what lies before the near plane, for casters between the sun and the view.
    pub fn new(view_proj: &Mat4, open_near: bool) -> Self {
        let m = view_proj.transpose();
        let (x, y, z, w) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
        let near = if open_near { Vec4::W } else { z };
        let unit = |p: Vec4| p / p.truncate().length().max(1e-12);
        Self { planes: [w + x, w - x, w + y, w - y, w - z, near].map(unit) }
    }

    pub fn sees(&self, (c, r): (Vec3, f32)) -> bool {
        // A little slack: rounding must never drop something that shows.
        let r = r * 1.01 + 0.01;
        self.planes.iter().all(|p| p.truncate().dot(c) + p.w >= -r)
    }
}

/// Sphere around the vertices of a mesh, in its own space.
pub fn sphere(vertices: &[Vertex]) -> (Vec3, f32) {
    let (lo, hi) = vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())));
    let c = (lo + hi) * 0.5;
    (c, vertices.iter().map(|v| c.distance_squared(v.pos.into())).fold(0.0, f32::max).sqrt())
}

fn moved((c, r): (Vec3, f32), m: &Mat4) -> (Vec3, f32) {
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis].map(|a| a.truncate());
    let [xx, yy, zz] = [x, y, z].map(Vec3::length_squared);
    let square = x.dot(y).abs().max(y.dot(z).abs()).max(x.dot(z).abs()) < xx.max(yy).max(zz) * 1e-4;
    // The Frobenius norm bounds the stretch of any matrix, sheared ones included.
    let stretch = if square { xx.max(yy).max(zz) * 1.001 } else { xx + yy + zz };
    (m.transform_point3(c), r * stretch.sqrt())
}

/// Cells of each lighter mesh, along its longest side.
pub const DETAIL: [f32; 3] = [24.0, 12.0, 6.0];

/// Lighter mesh for something `wide` pixels across: the error stays under a pixel or two.
fn coarse(wide: f32) -> usize {
    match wide {
        w if w < 10.0 => 3,
        w if w < 32.0 => 2,
        w if w < 110.0 => 1,
        _ => 0,
    }
}

/// One instanced draw: `count` entries of the id list from `first`.
pub struct Batch {
    pub cmd: usize,
    /// 0 is the full mesh; the rest, lighter ones.
    pub level: usize,
    pub first: u32,
    pub count: u32,
}

/// Copies of one mesh that never move, prepared once: their data stays on the GPU.
pub struct Still {
    spheres: Vec<(Vec3, f32)>,
    base: u32,
}

impl Still {
    pub fn new(mesh: &GpuMesh, placed: &[Mat4], all: &mut Vec<DrawUniform>) -> Self {
        let mats: Vec<Mat4> = placed.iter().map(|m| *m * mesh.local_mat).collect();
        let spheres = mats.iter().map(|m| moved(mesh.sphere, m)).collect();
        let base = all.len() as u32;
        let look = DrawUniform::of(&mesh.mat);
        all.extend(mats.iter().map(|m| look.at(m)));
        Self { spheres, base }
    }
}

struct Group<'a> {
    /// Instance of the first copy.
    base: u32,
    spheres: Cow<'a, [(Vec3, f32)]>,
    /// Detail of each copy, 255 when it is too small to show.
    levels: Vec<u8>,
}

/// Everything a sub-frame draws: copy `k` of command `c` is instance `groups[c].base + k`.
pub struct DrawList<'a> {
    pub cmds: Vec<DrawCmd<'a>>,
    groups: Vec<Group<'a>>,
    pub instances: usize,
}

impl<'a> DrawList<'a> {
    /// `still`: instances already on the GPU. `eye` and `px`: camera position and pixels covered
    /// by one metre at one metre.
    pub fn new(cmds: Vec<DrawCmd<'a>>, still: usize, eye: Vec3, px: f32) -> Self {
        let mut n = still as u32;
        let groups = cmds
            .iter()
            .map(|c| {
                let (base, spheres) = match c.still {
                    Some(s) => (s.base, Cow::Borrowed(&s.spheres[..])),
                    None => {
                        n += c.mats.len() as u32;
                        (n - c.mats.len() as u32, c.mats.iter().map(|m| moved(c.mesh.sphere, m)).collect())
                    }
                };
                let most = c.mesh.lighter.len();
                let level = |s: &(Vec3, f32)| match 2.0 * s.1 * px / s.0.distance(eye).max(0.05) {
                    w if w < 0.8 => 255,
                    w => coarse(w).min(most) as u8,
                };
                let levels = if c.crowd { spheres.iter().map(level).collect() } else { vec![0; spheres.len()] };
                Group { base, spheres, levels }
            })
            .collect();
        Self { cmds, groups, instances: n as usize }
    }

    /// Data for the shader of everything that is not already there, in instance order.
    pub fn uniforms(&self) -> Vec<DrawUniform> {
        let mut out = Vec::new();
        for c in self.cmds.iter().filter(|c| c.still.is_none()) {
            let look = DrawUniform::of(c.mat());
            if !c.sways.is_empty() {
                out.extend(c.mats.iter().zip(&c.sways).map(|(m, s)| look.at(m).swayed(s)));
            } else if !c.bends.is_empty() {
                out.extend(c.mats.iter().zip(&c.bends).map(|(m, b)| look.at(m).bent(b)));
            } else if c.mats.len() > 512 {
                out.par_extend(c.mats.par_iter().map(|m| look.at(m)));
            } else {
                out.extend(c.mats.iter().map(|m| look.at(m)));
            }
        }
        out
    }

    /// Every copy of the commands `from..to` that touches a sphere, as (command, copy).
    pub fn touching(&self, (c, r): (Vec3, f32), (from, to): (usize, usize)) -> Vec<(u32, u32)> {
        (from..to)
            .flat_map(|ci| (0..self.cmds[ci].mats.len()).map(move |k| (ci, k)))
            .filter(|&(ci, k)| {
                let (p, pr) = self.groups[ci].spheres[k];
                p.distance_squared(c) <= (pr + r) * (pr + r) * 1.02
            })
            .map(|(ci, k)| (ci as u32, k as u32))
            .collect()
    }

    /// What a view sees of the commands `from..to`.
    pub fn view(&self, view: &Frustum, (from, to): (usize, usize)) -> Seen {
        self.pick((from..to).map(|ci| (ci, None)), 0.0, |s, _, _| view.sees(s))
    }

    /// Casters of a shadow view among the commands before `to`, or among `near` when it is given.
    pub fn casters(&self, v: &ShadowView, to: usize, near: Option<&[(u32, u32)]>) -> Seen {
        let ok = |s: (Vec3, f32), ci: usize, k: usize| {
            s.1 >= v.texel * 0.7
                && v.skip.is_none_or(|(prop, copy)| k != copy || self.cmds[ci].owner != Some(prop))
                && v.frustum.sees(s)
        };
        let casts = |ci: usize| {
            let c = &self.cmds[ci];
            c.mat_override.as_ref().unwrap_or(&c.mesh.mat).casts_shadow()
        };
        match near {
            None => self.pick((0..to).filter(|&ci| casts(ci)).map(|ci| (ci, None)), v.texel, ok),
            Some(near) => self.pick(
                near.chunk_by(|a, b| a.0 == b.0).map(|g| (g[0].0 as usize, Some(g))).filter(|g| casts(g.0)),
                v.texel,
                ok,
            ),
        }
    }

    fn pick<'b>(
        &self,
        cmds: impl Iterator<Item = (usize, Option<&'b [(u32, u32)]>)>,
        texel: f32,
        ok: impl Fn((Vec3, f32), usize, usize) -> bool,
    ) -> Seen {
        let mut seen = Seen::default();
        for (ci, some) in cmds {
            let c = &self.cmds[ci];
            let g = &self.groups[ci];
            let mut found: [Vec<u32>; 4] = Default::default();
            let most = c.mesh.lighter.len() as u8;
            // Soft shadows forgive more than the picture does.
            let mut test = |k: usize| {
                let (s, own) = (g.spheres[k], g.levels[k]);
                if own < 255 && ok(s, ci, k) {
                    let level = if texel > 0.0 && c.crowd { own.max((coarse(s.1 * 2.0 / texel * 0.1) as u8).min(most)) } else { own };
                    found[level as usize].push(g.base + k as u32);
                }
            };
            match some {
                Some(list) => list.iter().for_each(|x| test(x.1 as usize)),
                None => (0..g.spheres.len()).for_each(&mut test),
            }
            for (level, mut ids) in found.into_iter().enumerate().filter(|f| !f.1.is_empty()) {
                seen.batches.push(Batch { cmd: ci, level, first: seen.ids.len() as u32, count: ids.len() as u32 });
                seen.ids.append(&mut ids);
            }
        }
        seen
    }
}

/// Instances one view draws, grouped by mesh.
#[derive(Default)]
pub struct Seen {
    ids: Vec<u32>,
    pub batches: Vec<Batch>,
}

impl Seen {
    /// Move the instances to the shared list, which the shader reads.
    pub fn join(mut self, all: &mut Vec<u32>) -> Vec<Batch> {
        let at = all.len() as u32;
        all.append(&mut self.ids);
        self.batches.iter_mut().for_each(|b| b.first += at);
        self.batches
    }
}

/// 0, 1 or 2: the axis a direction is closest to.
pub fn main_axis(n: Vec3) -> usize {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 }
}

/// Merge the vertices that share a cell of a grid with `cells` steps along the longest side.
/// The outline moves at most one cell, which far away is less than a couple of pixels.
pub fn lighter(mesh: &CpuMesh, cells: f32) -> Option<CpuMesh> {
    let (lo, hi) = mesh.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.pos.into()), b.max(v.pos.into())));
    let step = (hi - lo).max_element() / cells;
    if !(step > 0.0) {
        return None;
    }
    let mut spots: HashMap<IVec3, (Vec3, f32)> = HashMap::new();
    let cell = |v: &Vertex| ((Vec3::from(v.pos) - lo) / step).round().as_ivec3();
    for v in &mesh.vertices {
        let e = spots.entry(cell(v)).or_insert((Vec3::ZERO, 0.0));
        e.0 += Vec3::from(v.pos);
        e.1 += 1.0;
    }
    // Same place, one vertex per side it faces, so hard edges stay hard.
    let mut corner: HashMap<(IVec3, usize), u32> = HashMap::new();
    let mut out = CpuMesh::new();
    let mut remap = Vec::with_capacity(mesh.vertices.len());
    for v in &mesh.vertices {
        let n = Vec3::from(v.normal);
        let axis = main_axis(n);
        let side = axis * 2 + usize::from(n[axis] < 0.0);
        let c = cell(v);
        let id = *corner.entry((c, side)).or_insert_with(|| {
            let (sum, k) = spots[&c];
            out.vertices.push(Vertex { pos: (sum / k).to_array(), normal: [0.0; 3], uv: v.uv });
            out.vertices.len() as u32 - 1
        });
        let total = &mut out.vertices[id as usize].normal;
        *total = (Vec3::from(*total) + n).to_array();
        remap.push(id);
    }
    for v in &mut out.vertices {
        v.normal = Vec3::from(v.normal).normalize_or(Vec3::Z).to_array();
    }
    let place = |i: u32| out.vertices[i as usize].pos;
    let mut seen = std::collections::HashSet::new();
    let mut indices = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let t = [t[0], t[1], t[2]].map(|i| remap[i as usize]);
        if place(t[0]) == place(t[1]) || place(t[1]) == place(t[2]) || place(t[0]) == place(t[2]) {
            continue;
        }
        let first = (0..3).min_by_key(|&k| t[k]).unwrap();
        if seen.insert([t[first], t[(first + 1) % 3], t[(first + 2) % 3]]) {
            indices.extend(t);
        }
    }
    out.indices = indices;
    // Not worth a second mesh unless it saves at least a third.
    (!out.indices.is_empty() && out.indices.len() * 3 < mesh.indices.len() * 2).then_some(out)
}

/// Growable GPU storage for the instances of a sub-frame.
pub struct Instances {
    draws: wgpu::Buffer,
    ids: wgpu::Buffer,
    pub bind: wgpu::BindGroup,
    /// Scene whose still copies are at the start of `draws`.
    scene: Option<u64>,
}

impl Instances {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, draws: usize, ids: usize) -> Self {
        let make = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let draws = make("draws", draws.max(1024) * std::mem::size_of::<DrawUniform>());
        let ids = make("draw_ids", ids.max(4096) * 4);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ids.as_entire_binding() },
            ],
        });
        Self { draws, ids, bind, scene: None }
    }

    /// `still` belongs to `scene` and is sent only once; `moving` goes right behind it.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        (scene, still): (u64, &[DrawUniform]),
        moving: &[DrawUniform],
        ids: &[u32],
    ) {
        let one = std::mem::size_of::<DrawUniform>();
        let n = still.len() + moving.len();
        if (n * one) as u64 > self.draws.size() || (ids.len() * 4) as u64 > self.ids.size() {
            *self = Self::new(device, layout, n * 5 / 4, ids.len() * 5 / 4);
        }
        if self.scene != Some(scene) {
            queue.write_buffer(&self.draws, 0, bytemuck::cast_slice(still));
            self.scene = Some(scene);
        }
        queue.write_buffer(&self.draws, (still.len() * one) as u64, bytemuck::cast_slice(moving));
        queue.write_buffer(&self.ids, 0, bytemuck::cast_slice(ids));
    }
}

impl GpuMesh {
    /// Buffers of one detail level.
    pub fn level(&self, level: usize) -> (&wgpu::Buffer, &wgpu::Buffer, u32) {
        match level.checked_sub(1).and_then(|l| self.lighter.get(l)) {
            Some((v, i, n)) => (v, i, *n),
            None => (&self.vbuf, &self.ibuf, self.index_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(rings: u32, r: f32) -> CpuMesh {
        let mut m = CpuMesh::new();
        let seg = rings * 2;
        for i in 0..=rings {
            for j in 0..=seg {
                let (a, b) = (i as f32 / rings as f32 * std::f32::consts::PI, j as f32 / seg as f32 * std::f32::consts::TAU);
                let n = Vec3::new(a.sin() * b.cos(), a.sin() * b.sin(), a.cos());
                m.vertices.push(Vertex { pos: (n * r).to_array(), normal: n.to_array(), uv: [0.0; 2] });
            }
        }
        for i in 0..rings {
            for j in 0..seg {
                let (p, q) = (i * (seg + 1) + j, (i + 1) * (seg + 1) + j);
                m.indices.extend([p, q, p + 1, p + 1, q, q + 1]);
            }
        }
        m
    }

    #[test]
    fn lighter_mesh_keeps_the_outline_and_the_facing() {
        let full = ball(40, 2.0);
        let l = lighter(&full, 12.0).unwrap();
        assert!(l.indices.len() * 4 < full.indices.len());
        for v in &l.vertices {
            assert!((Vec3::from(v.pos).length() - 2.0).abs() < 4.0 / 12.0);
        }
        for t in l.indices.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(l.vertices[t[k] as usize].pos));
            assert!((b - a).cross(c - a).dot(a + b + c) >= -1e-4, "cara al revés");
        }
        assert!(lighter(&ball(3, 1.0), 40.0).is_none());
    }

    #[test]
    fn views_never_drop_what_shows() {
        let vp = Mat4::perspective_rh(0.9, 0.6, 0.05, 180.0) * Mat4::look_at_rh(Vec3::new(3.0, -9.0, 2.0), Vec3::Z, Vec3::Z);
        let f = Frustum::new(&vp, false);
        let mut hidden = 0;
        for i in 0..4000u32 {
            let h = |k| crate::models::hash01(9, i, k) * 2.0 - 1.0;
            let p = Vec3::new(h(0) * 40.0, h(1) * 40.0, h(2) * 20.0);
            let q = vp * p.extend(1.0);
            let inside = q.w > 0.0 && q.x.abs() <= q.w && q.y.abs() <= q.w && q.z >= 0.0 && q.z <= q.w;
            assert!(!inside || f.sees((p, 0.0)));
            // A sphere that only touches the view counts too.
            assert!(!inside || f.sees((p + Vec3::new(h(3), h(4), h(5)), Vec3::new(h(3), h(4), h(5)).length())));
            hidden += u32::from(!f.sees((p, 0.0)));
        }
        assert!(hidden > 2000);
    }

    #[test]
    fn stretched_copies_stay_inside_their_sphere() {
        let m = ball(8, 1.0);
        let s = sphere(&m.vertices);
        for mat in [
            Mat4::from_scale(Vec3::new(0.2, 3.0, 1.0)) * Mat4::from_rotation_x(0.7),
            Mat4::from_rotation_y(1.0) * Mat4::from_scale(Vec3::splat(2.5)),
        ] {
            let (c, r) = moved(s, &mat);
            assert!(m.vertices.iter().all(|v| mat.transform_point3(v.pos.into()).distance(c) <= r * 1.0001));
        }
    }
}
