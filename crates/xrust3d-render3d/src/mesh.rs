use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::path::Path;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Debug, Default)]
pub struct CpuMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl CpuMesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append_transformed(&mut self, other: &CpuMesh, mat: Mat4) {
        let base = self.vertices.len() as u32;
        let normal_mat = mat.inverse().transpose();
        for v in &other.vertices {
            let p = mat.transform_point3(Vec3::from(v.pos));
            let n = normal_mat.transform_vector3(Vec3::from(v.normal)).normalize_or_zero();
            self.vertices.push(Vertex {
                pos: p.to_array(),
                normal: if n.length_squared() > 0.0001 {
                    n.to_array()
                } else {
                    [0.0, 0.0, 1.0]
                },
                uv: v.uv,
            });
        }
        for &idx in &other.indices {
            self.indices.push(base + idx);
        }
    }

    pub fn push_tri_flat(&mut self, a: Vec3, b: Vec3, c: Vec3, uva: Vec2, uvb: Vec2, uvc: Vec2) {
        let n = (b - a).cross(c - a).normalize_or_zero();
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex { pos: a.to_array(), normal: n.to_array(), uv: uva.to_array() });
        self.vertices.push(Vertex { pos: b.to_array(), normal: n.to_array(), uv: uvb.to_array() });
        self.vertices.push(Vertex { pos: c.to_array(), normal: n.to_array(), uv: uvc.to_array() });
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    pub fn push_quad_flat(
        &mut self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        d: Vec3,
        uva: Vec2,
        uvb: Vec2,
        uvc: Vec2,
        uvd: Vec2,
    ) {
        let n = (b - a).cross(c - a).normalize_or_zero();
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex { pos: a.to_array(), normal: n.to_array(), uv: uva.to_array() });
        self.vertices.push(Vertex { pos: b.to_array(), normal: n.to_array(), uv: uvb.to_array() });
        self.vertices.push(Vertex { pos: c.to_array(), normal: n.to_array(), uv: uvc.to_array() });
        self.vertices.push(Vertex { pos: d.to_array(), normal: n.to_array(), uv: uvd.to_array() });
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Exact Blender XYZ Euler transform matrix: R_z * R_y * R_x (degrees -> radians).
pub fn euler_xyz_deg(rot_deg: [f32; 3]) -> Mat4 {
    let rx = rot_deg[0].to_radians();
    let ry = rot_deg[1].to_radians();
    let rz = rot_deg[2].to_radians();
    Mat4::from_rotation_z(rz) * Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx)
}

pub fn trs_deg(loc: [f32; 3], rot_deg: [f32; 3], scale: [f32; 3]) -> Mat4 {
    Mat4::from_translation(Vec3::from(loc))
        * euler_xyz_deg(rot_deg)
        * Mat4::from_scale(Vec3::from(scale))
}

/// Crisp Roblox R6 block with subtle edge chamfer & EXACT 6-face UV mapping from `ropa2d.py:r6_uv_mesh`.
/// Note: wgpu textures have V=0 at top, V=1 at bottom, whereas Blender has V=0 at bottom, V=1 at top!
/// So we flip `v_wgpu = 1.0 - v_blender` here so every `ropa2d/*.png` aligns pixel-perfectly!
pub fn r6_uv_box(dims: [f32; 3], bevel: f32) -> CpuMesh {
    let [dx, dy, dz] = dims;
    let hx = dx * 0.5;
    let hy = dy * 0.5;
    let hz = dz * 0.5;
    let b = bevel.min(hx * 0.25).min(hy * 0.25).min(hz * 0.25);

    let uv_for = |co: Vec3, nx: f32, ny: f32, nz: f32| -> Vec2 {
        let mut v_b = (co.z / dz) + 0.5;
        let u = if ny < -0.5 {
            // FRONT (-Y)
            ((co.x / dx) + 0.5) * 0.375
        } else if ny > 0.5 {
            // BACK (+Y)
            0.375 + (0.5 - (co.x / dx)) * 0.375
        } else if nx < -0.5 {
            // LEFT (-X)
            0.75 + (0.5 - (co.y / dy)) * 0.125
        } else if nx > 0.5 {
            // RIGHT (+X)
            0.875 + ((co.y / dy) + 0.5) * 0.125
        } else if nz > 0.5 {
            // TOP (+Z)
            v_b = 0.98;
            0.76 + ((co.x / dx) + 0.5) * 0.10
        } else {
            // BOTTOM (-Z)
            v_b = 0.02;
            0.76 + ((co.x / dx) + 0.5) * 0.10
        };
        let u_c = u.clamp(0.002, 0.998);
        let v_c = (1.0 - v_b).clamp(0.002, 0.998);
        Vec2::new(u_c, v_c)
    };

    let mut m = CpuMesh::new();
    let ix = hx - b;
    let iy = hy - b;
    let iz = hz - b;

    // 6 main inset faces (counter-clockwise outward winding in right-handed Z-up)
    let faces: [([Vec3; 4], Vec3); 6] = [
        // FRONT (-Y)
        (
            [
                Vec3::new(-ix, -hy, -iz),
                Vec3::new(ix, -hy, -iz),
                Vec3::new(ix, -hy, iz),
                Vec3::new(-ix, -hy, iz),
            ],
            Vec3::NEG_Y,
        ),
        // BACK (+Y)
        (
            [
                Vec3::new(ix, hy, -iz),
                Vec3::new(-ix, hy, -iz),
                Vec3::new(-ix, hy, iz),
                Vec3::new(ix, hy, iz),
            ],
            Vec3::Y,
        ),
        // LEFT (-X)
        (
            [
                Vec3::new(-hx, hy, -iz),
                Vec3::new(-hx, -iy, -iz),
                Vec3::new(-hx, -iy, iz),
                Vec3::new(-hx, hy, iz),
            ],
            Vec3::NEG_X,
        ),
        // RIGHT (+X)
        (
            [
                Vec3::new(hx, -iy, -iz),
                Vec3::new(hx, iy, -iz),
                Vec3::new(hx, iy, iz),
                Vec3::new(hx, -iy, iz),
            ],
            Vec3::X,
        ),
        // TOP (+Z)
        (
            [
                Vec3::new(-ix, -iy, hz),
                Vec3::new(ix, -iy, hz),
                Vec3::new(ix, iy, hz),
                Vec3::new(-ix, iy, hz),
            ],
            Vec3::Z,
        ),
        // BOTTOM (-Z)
        (
            [
                Vec3::new(-ix, iy, -hz),
                Vec3::new(ix, iy, -hz),
                Vec3::new(ix, -iy, -hz),
                Vec3::new(-ix, -iy, -hz),
            ],
            Vec3::NEG_Z,
        ),
    ];

    for (pts, n) in &faces {
        let uvs = [
            uv_for(pts[0], n.x, n.y, n.z),
            uv_for(pts[1], n.x, n.y, n.z),
            uv_for(pts[2], n.x, n.y, n.z),
            uv_for(pts[3], n.x, n.y, n.z),
        ];
        m.push_quad_flat(pts[0], pts[1], pts[2], pts[3], uvs[0], uvs[1], uvs[2], uvs[3]);
    }

    if b > 0.0002 {
        // 12 chamfered edge strips + 8 corner triangles for clean specular edge catchlights!
        let mut add_bevel_quad = |a: Vec3, b_pt: Vec3, c: Vec3, d: Vec3, dom_n: Vec3| {
            let ua = uv_for(a, dom_n.x, dom_n.y, dom_n.z);
            let ub = uv_for(b_pt, dom_n.x, dom_n.y, dom_n.z);
            let uc = uv_for(c, dom_n.x, dom_n.y, dom_n.z);
            let ud = uv_for(d, dom_n.x, dom_n.y, dom_n.z);
            m.push_quad_flat(a, b_pt, c, d, ua, ub, uc, ud);
        };
        // 4 vertical edges
        add_bevel_quad(Vec3::new(-hx, -iy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -hy, iz), Vec3::new(-hx, -iy, iz), Vec3::NEG_Y);
        add_bevel_quad(Vec3::new(ix, -hy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(hx, -iy, iz), Vec3::new(ix, -hy, iz), Vec3::NEG_Y);
        add_bevel_quad(Vec3::new(hx, iy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, hy, iz), Vec3::new(hx, iy, iz), Vec3::Y);
        add_bevel_quad(Vec3::new(-ix, hy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-hx, iy, iz), Vec3::new(-ix, hy, iz), Vec3::Y);
        // 4 top horizontal edges
        add_bevel_quad(Vec3::new(-ix, -hy, iz), Vec3::new(ix, -hy, iz), Vec3::new(ix, -iy, hz), Vec3::new(-ix, -iy, hz), Vec3::NEG_Y);
        add_bevel_quad(Vec3::new(ix, hy, iz), Vec3::new(-ix, hy, iz), Vec3::new(-ix, iy, hz), Vec3::new(ix, iy, hz), Vec3::Y);
        add_bevel_quad(Vec3::new(-hx, iy, iz), Vec3::new(-hx, -iy, iz), Vec3::new(-ix, -iy, hz), Vec3::new(-ix, iy, hz), Vec3::NEG_X);
        add_bevel_quad(Vec3::new(hx, -iy, iz), Vec3::new(hx, iy, iz), Vec3::new(ix, iy, hz), Vec3::new(ix, -iy, hz), Vec3::X);
        // 4 bottom horizontal edges
        add_bevel_quad(Vec3::new(ix, -hy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -iy, -hz), Vec3::new(ix, -iy, -hz), Vec3::NEG_Y);
        add_bevel_quad(Vec3::new(-ix, hy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, iy, -hz), Vec3::new(-ix, iy, -hz), Vec3::Y);
        add_bevel_quad(Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-ix, iy, -hz), Vec3::new(-ix, -iy, -hz), Vec3::NEG_X);
        add_bevel_quad(Vec3::new(hx, iy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(ix, -iy, -hz), Vec3::new(ix, iy, -hz), Vec3::X);

        // 8 corner triangles
        for &sx in &[-1.0_f32, 1.0] {
            for &sy in &[-1.0_f32, 1.0] {
                for &sz in &[-1.0_f32, 1.0] {
                    let px = Vec3::new(sx * hx, sy * iy, sz * iz);
                    let py = Vec3::new(sx * ix, sy * hy, sz * iz);
                    let pz = Vec3::new(sx * ix, sy * iy, sz * hz);
                    let dom = if sy < 0.0 { Vec3::NEG_Y } else { Vec3::Y };
                    let ux = uv_for(px, dom.x, dom.y, dom.z);
                    let uy = uv_for(py, dom.x, dom.y, dom.z);
                    let uz = uv_for(pz, dom.x, dom.y, dom.z);
                    if sx * sy * sz > 0.0 {
                        m.push_tri_flat(px, py, pz, ux, uy, uz);
                    } else {
                        m.push_tri_flat(px, pz, py, ux, uz, uy);
                    }
                }
            }
        }
    }
    m
}

/// General architectural / prop box with optional world-scale box UV mapping and bevel.
pub fn beveled_box(dims: [f32; 3], bevel: f32, uv_freq: f32) -> CpuMesh {
    let [dx, dy, dz] = dims;
    let hx = dx * 0.5;
    let hy = dy * 0.5;
    let hz = dz * 0.5;
    let b = bevel.min(hx * 0.35).min(hy * 0.35).min(hz * 0.35);

    let uv_box = |p: Vec3, n: Vec3| -> Vec2 {
        let f = uv_freq.max(0.05);
        if n.z.abs() > 0.5 {
            Vec2::new(p.x * f, p.y * f)
        } else if n.x.abs() > 0.5 {
            Vec2::new(p.y * f, p.z * f)
        } else {
            Vec2::new(p.x * f, p.z * f)
        }
    };

    let mut m = CpuMesh::new();
    let ix = hx - b;
    let iy = hy - b;
    let iz = hz - b;

    let faces: [([Vec3; 4], Vec3); 6] = [
        ([Vec3::new(-ix, -hy, -iz), Vec3::new(ix, -hy, -iz), Vec3::new(ix, -hy, iz), Vec3::new(-ix, -hy, iz)], Vec3::NEG_Y),
        ([Vec3::new(ix, hy, -iz), Vec3::new(-ix, hy, -iz), Vec3::new(-ix, hy, iz), Vec3::new(ix, hy, iz)], Vec3::Y),
        ([Vec3::new(-hx, iy, -iz), Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, -iy, iz), Vec3::new(-hx, iy, iz)], Vec3::NEG_X),
        ([Vec3::new(hx, -iy, -iz), Vec3::new(hx, iy, -iz), Vec3::new(hx, iy, iz), Vec3::new(hx, -iy, iz)], Vec3::X),
        ([Vec3::new(-ix, -iy, hz), Vec3::new(ix, -iy, hz), Vec3::new(ix, iy, hz), Vec3::new(-ix, iy, hz)], Vec3::Z),
        ([Vec3::new(-ix, iy, -hz), Vec3::new(ix, iy, -hz), Vec3::new(ix, -iy, -hz), Vec3::new(-ix, -iy, -hz)], Vec3::NEG_Z),
    ];

    for (pts, n) in &faces {
        m.push_quad_flat(
            pts[0], pts[1], pts[2], pts[3],
            uv_box(pts[0], *n), uv_box(pts[1], *n), uv_box(pts[2], *n), uv_box(pts[3], *n),
        );
    }

    if b > 0.0005 {
        let mut edge = |a: Vec3, bp: Vec3, c: Vec3, d: Vec3| {
            let n = (bp - a).cross(c - a).normalize_or_zero();
            m.push_quad_flat(a, bp, c, d, uv_box(a, n), uv_box(bp, n), uv_box(c, n), uv_box(d, n));
        };
        edge(Vec3::new(-hx, -iy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -hy, iz), Vec3::new(-hx, -iy, iz));
        edge(Vec3::new(ix, -hy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(hx, -iy, iz), Vec3::new(ix, -hy, iz));
        edge(Vec3::new(hx, iy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, hy, iz), Vec3::new(hx, iy, iz));
        edge(Vec3::new(-ix, hy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-hx, iy, iz), Vec3::new(-ix, hy, iz));

        edge(Vec3::new(-ix, -hy, iz), Vec3::new(ix, -hy, iz), Vec3::new(ix, -iy, hz), Vec3::new(-ix, -iy, hz));
        edge(Vec3::new(ix, hy, iz), Vec3::new(-ix, hy, iz), Vec3::new(-ix, iy, hz), Vec3::new(ix, iy, hz));
        edge(Vec3::new(-hx, iy, iz), Vec3::new(-hx, -iy, iz), Vec3::new(-ix, -iy, hz), Vec3::new(-ix, iy, hz));
        edge(Vec3::new(hx, -iy, iz), Vec3::new(hx, iy, iz), Vec3::new(ix, iy, hz), Vec3::new(ix, -iy, hz));

        edge(Vec3::new(ix, -hy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -iy, -hz), Vec3::new(ix, -iy, -hz));
        edge(Vec3::new(-ix, hy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, iy, -hz), Vec3::new(-ix, iy, -hz));
        edge(Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-ix, iy, -hz), Vec3::new(-ix, -iy, -hz));
        edge(Vec3::new(hx, iy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(ix, -iy, -hz), Vec3::new(ix, iy, -hz));

        for &sx in &[-1.0_f32, 1.0] {
            for &sy in &[-1.0_f32, 1.0] {
                for &sz in &[-1.0_f32, 1.0] {
                    let px = Vec3::new(sx * hx, sy * iy, sz * iz);
                    let py = Vec3::new(sx * ix, sy * hy, sz * iz);
                    let pz = Vec3::new(sx * ix, sy * iy, sz * hz);
                    if sx * sy * sz > 0.0 {
                        m.push_tri_flat(px, py, pz, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
                    } else {
                        m.push_tri_flat(px, pz, py, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
                    }
                }
            }
        }
    }
    m
}

/// Smooth UV sphere (or faceted diamond gem when `gem = true`).
pub fn uv_sphere(radius: f32, scale: [f32; 3], segs: u32, rings: u32, gem: bool) -> CpuMesh {
    let segs = if gem { 6 } else { segs.max(6) };
    let rings = if gem { 4 } else { rings.max(4) };
    let sc = Vec3::from(scale);
    let inv_sc = Vec3::new(1.0 / sc.x.max(0.001), 1.0 / sc.y.max(0.001), 1.0 / sc.z.max(0.001));
    let mut m = CpuMesh::new();

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let dir = Vec3::new(sp * theta.cos(), sp * theta.sin(), cp);
            let pos = dir * radius * sc;
            let n = (dir * inv_sc).normalize_or_zero();
            m.vertices.push(Vertex {
                pos: pos.to_array(),
                normal: n.to_array(),
                uv: [u, v],
            });
        }
    }
    let stride = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let a = r * stride + s;
            let b = (r + 1) * stride + s;
            let c = (r + 1) * stride + s + 1;
            let d = r * stride + s + 1;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    m
}

/// Z-aligned cylinder with smooth sides and crisp flat end caps (optional beveled rim).
pub fn cylinder(radius: f32, height: f32, segs: u32) -> CpuMesh {
    let segs = segs.max(6);
    let hz = height * 0.5;
    let mut m = CpuMesh::new();

    // Side wall
    let base_side = m.vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let th = u * TAU;
        let (ct, st) = (th.cos(), th.sin());
        let n = [ct, st, 0.0];
        m.vertices.push(Vertex { pos: [ct * radius, st * radius, -hz], normal: n, uv: [u, 1.0] });
        m.vertices.push(Vertex { pos: [ct * radius, st * radius, hz], normal: n, uv: [u, 0.0] });
    }
    for i in 0..segs {
        let a = base_side + i * 2;
        let b = a + 1;
        let c = a + 3;
        let d = a + 2;
        m.indices.extend_from_slice(&[a, d, c, a, c, b]);
    }

    // Top cap (+Z)
    let tc = m.vertices.len() as u32;
    m.vertices.push(Vertex { pos: [0.0, 0.0, hz], normal: [0.0, 0.0, 1.0], uv: [0.5, 0.5] });
    for i in 0..=segs {
        let th = (i as f32 / segs as f32) * TAU;
        let (ct, st) = (th.cos(), th.sin());
        m.vertices.push(Vertex { pos: [ct * radius, st * radius, hz], normal: [0.0, 0.0, 1.0], uv: [0.5 + 0.5 * ct, 0.5 + 0.5 * st] });
    }
    for i in 0..segs {
        m.indices.extend_from_slice(&[tc, tc + 1 + i, tc + 2 + i]);
    }

    // Bottom cap (-Z)
    let bc = m.vertices.len() as u32;
    m.vertices.push(Vertex { pos: [0.0, 0.0, -hz], normal: [0.0, 0.0, -1.0], uv: [0.5, 0.5] });
    for i in 0..=segs {
        let th = (i as f32 / segs as f32) * TAU;
        let (ct, st) = (th.cos(), th.sin());
        m.vertices.push(Vertex { pos: [ct * radius, st * radius, -hz], normal: [0.0, 0.0, -1.0], uv: [0.5 + 0.5 * ct, 0.5 + 0.5 * st] });
    }
    for i in 0..segs {
        m.indices.extend_from_slice(&[bc, bc + 2 + i, bc + 1 + i]);
    }
    m
}

/// Torus lying in the XY plane (major_r around Z axis, minor_r tube radius).
pub fn torus(major_r: f32, minor_r: f32, major_segs: u32, minor_segs: u32) -> CpuMesh {
    let maj = major_segs.max(8);
    let min_s = minor_segs.max(6);
    let mut m = CpuMesh::new();

    for i in 0..=maj {
        let u = i as f32 / maj as f32;
        let a = u * TAU;
        let (ca, sa) = (a.cos(), a.sin());
        for j in 0..=min_s {
            let v = j as f32 / min_s as f32;
            let b = v * TAU;
            let (cb, sb) = (b.cos(), b.sin());
            let r = major_r + minor_r * cb;
            let pos = [r * ca, r * sa, minor_r * sb];
            let n = [cb * ca, cb * sa, sb];
            m.vertices.push(Vertex { pos, normal: n, uv: [u, v] });
        }
    }
    let stride = min_s + 1;
    for i in 0..maj {
        for j in 0..min_s {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + j + 1;
            let d = i * stride + j + 1;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    m
}

/// EXACT port of `urbano.py:lock()` — tapered ridged sweep along a cubic Bezier curve!
pub fn hair_lock(
    points: [[f32; 3]; 4],
    width: f32,
    depth: f32,
    normal: [f32; 3],
    wave: f32,
) -> CpuMesh {
    let a = Vec3::from(points[0]);
    let b = Vec3::from(points[1]);
    let c = Vec3::from(points[2]);
    let d = Vec3::from(points[3]);
    let r = Vec3::from(normal).normalize_or_zero();
    let n_seg: usize = 10;
    let m_ring: usize = 8;

    let mut positions: Vec<Vec3> = Vec::with_capacity((n_seg + 1) * m_ring);
    let mut normals: Vec<Vec3> = Vec::with_capacity((n_seg + 1) * m_ring);

    for i in 0..=n_seg {
        let t = i as f32 / n_seg as f32;
        let u = 1.0 - t;
        let pos = a * (u * u * u) + b * (3.0 * t * u * u) + c * (3.0 * t * t * u) + d * (t * t * t);
        let mut tang = (b - a) * (u * u) + (c - b) * (2.0 * u * t) + (d - c) * (t * t);
        if tang.length_squared() < 1e-8 {
            tang = d - a;
        }
        let v = tang.normalize_or_zero();
        let mut w = v.cross(r);
        if w.length() < 0.05 {
            w = v.cross(Vec3::X);
        }
        w = w.normalize_or_zero();
        let h = w.cross(v).normalize_or_zero();
        let (cw, sw) = ((wave * t).cos(), (wave * t).sin());
        let w1 = w * cw + h * sw;
        let h1 = h * cw - w * sw;
        let amp = 0.012 + (0.44 + 0.56 * (t * PI).sin().max(0.0).powf(0.66)) * (1.0 - t.powf(2.25)).max(0.0).powf(0.93);
        for j in 0..m_ring {
            let q = TAU * (j as f32) / (m_ring as f32);
            let ridge = 1.0 + 0.103 * (3.0 * q + 0.72).cos() + 0.045 * (5.0 * q + 0.6 * t).sin();
            let offset = (w1 * (width * q.cos()) + h1 * (depth * q.sin())) * (amp * ridge);
            positions.push(pos + offset);
            normals.push(offset.normalize_or_zero());
        }
    }

    let mut m = CpuMesh::new();
    for (p, n) in positions.iter().zip(normals.iter()) {
        m.vertices.push(Vertex {
            pos: p.to_array(),
            normal: if n.length_squared() > 0.0001 { n.to_array() } else { [0.0, -1.0, 0.0] },
            uv: [0.0, 0.0],
        });
    }
    for i in 1..=n_seg {
        for j in 0..m_ring {
            let x = ((i - 1) * m_ring + j) as u32;
            let y = ((i - 1) * m_ring + (j + 1) % m_ring) as u32;
            let xm = (i * m_ring + j) as u32;
            let ym = (i * m_ring + (j + 1) % m_ring) as u32;
            m.indices.extend_from_slice(&[x, y, ym, x, ym, xm]);
        }
    }
    // Start & end caps
    for j in 1..(m_ring - 1) {
        m.indices.extend_from_slice(&[0, j as u32, (j + 1) as u32]);
        let base = (n_seg * m_ring) as u32;
        m.indices.extend_from_slice(&[base, base + (j + 1) as u32, base + j as u32]);
    }
    m
}

/// Crisp 3D geometric neon digits (`"50"`, `"30"`, `"8"`, etc.) facing `-Y` in local display space!
pub fn digit_mesh(text: &str, height: f32) -> CpuMesh {
    let mut out = CpuMesh::new();
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return out;
    }
    let char_w = height * 0.56;
    let gap = height * 0.14;
    let total_w = chars.len() as f32 * char_w + (chars.len().saturating_sub(1)) as f32 * gap;
    let thick = height * 0.14;
    let depth = height * 0.09;

    // 7-segment layout: [top, upper-left, upper-right, mid, lower-left, lower-right, bottom]
    let seg_bits = |ch: char| -> [bool; 7] {
        match ch {
            '0' => [true, true, true, false, true, true, true],
            '1' => [false, false, true, false, false, true, false],
            '2' => [true, false, true, true, true, false, true],
            '3' => [true, false, true, true, false, true, true],
            '4' => [false, true, true, true, false, true, false],
            '5' => [true, true, false, true, false, true, true],
            '6' => [true, true, false, true, true, true, true],
            '7' => [true, false, true, false, false, true, false],
            '8' => [true, true, true, true, true, true, true],
            '9' => [true, true, true, true, false, true, true],
            _ => [false; 7],
        }
    };

    let hw = char_w * 0.44;
    let hh = height * 0.45;
    let bar_h = beveled_box([char_w * 0.88, depth, thick], thick * 0.18, 1.0);
    let bar_v = beveled_box([thick, depth, height * 0.46], thick * 0.18, 1.0);

    for (idx, ch) in chars.iter().enumerate() {
        let cx = -total_w * 0.5 + char_w * 0.5 + idx as f32 * (char_w + gap);
        let bits = seg_bits(*ch);
        let placements = [
            (bits[0], [cx, 0.0, hh], &bar_h),
            (bits[1], [cx - hw, 0.0, hh * 0.5], &bar_v),
            (bits[2], [cx + hw, 0.0, hh * 0.5], &bar_v),
            (bits[3], [cx, 0.0, 0.0], &bar_h),
            (bits[4], [cx - hw, 0.0, -hh * 0.5], &bar_v),
            (bits[5], [cx + hw, 0.0, -hh * 0.5], &bar_v),
            (bits[6], [cx, 0.0, -hh], &bar_h),
        ];
        for (on, pos, seg) in placements {
            if on {
                out.append_transformed(seg, Mat4::from_translation(Vec3::from(pos)));
            }
        }
    }
    out
}

/// Extracted Roblox head + face decal meshes from `cast/*.glb` in Blender Z-up local head coordinates!
#[derive(Clone, Debug)]
pub struct RigHeadMeshes {
    pub head_mesh: CpuMesh,
    pub head_color: [f32; 4],
    pub face_mesh: CpuMesh,
    pub blush_mesh: Option<CpuMesh>,
}

/// Converts glTF Y-up vector `(x, y, z)` to Blender Z-up `(x, -z, y)`.
pub(crate) fn gltf_to_zup(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

pub(crate) fn gltf_mat_to_zup(m: Mat4) -> Mat4 {
    // R = rotation +90 deg around X: maps (x, y, z) -> (x, -z, y)
    let r = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
    r * m * r.transpose()
}

fn extract_gltf_mesh_node(
    node: &gltf::Node,
    buffers: &[gltf::buffer::Data],
    parent_mat: Mat4,
    flip_v: bool,
) -> (CpuMesh, [f32; 4]) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_mat * local;
    let world_zup = gltf_mat_to_zup(world);
    let n_mat = world_zup.inverse().transpose();
    let mut out = CpuMesh::new();
    let mut base_color = [0.95_f32, 0.80, 0.69, 1.0];

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            let pbr = prim.material().pbr_metallic_roughness();
            base_color = pbr.base_color_factor();
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let Some(positions) = reader.read_positions() else { continue };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            let norm_vec: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; pos_vec.len()]);
            let uv_vec: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; pos_vec.len()]);

            let v_off = out.vertices.len() as u32;
            for i in 0..pos_vec.len() {
                let pz = Vec3::from(gltf_to_zup(pos_vec[i]));
                let nz = Vec3::from(gltf_to_zup(norm_vec[i]));
                let tp = world_zup.transform_point3(pz);
                let tn = n_mat.transform_vector3(nz).normalize_or_zero();
                let uv = uv_vec[i];
                let v = if flip_v { 1.0 - uv[1] } else { uv[1] };
                out.vertices.push(Vertex {
                    pos: tp.to_array(),
                    normal: tn.to_array(),
                    uv: [uv[0], v],
                });
            }
            if let Some(indices) = reader.read_indices() {
                for idx in indices.into_u32() {
                    out.indices.push(v_off + idx);
                }
            } else {
                for i in 0..pos_vec.len() as u32 {
                    out.indices.push(v_off + i);
                }
            }
        }
    }
    (out, base_color)
}

/// Loads the exact Roblox head mesh & face decal mesh directly from `cast/<kind>.glb` in local `head` bone space!
pub fn load_rig_head_from_glb(glb_path: &Path) -> Result<RigHeadMeshes> {
    let (doc, buffers, _images) = gltf::import(glb_path)
        .with_context(|| format!("No se pudo importar GLB {}", glb_path.display()))?;

    let head_node = doc
        .nodes()
        .find(|n| n.name() == Some("head"))
        .ok_or_else(|| anyhow::anyhow!("Nodo 'head' no encontrado en {}", glb_path.display()))?;

    let mut head_mesh = CpuMesh::new();
    let mut head_color = [0.95_f32, 0.80, 0.69, 1.0];
    let mut face_mesh = CpuMesh::new();
    let mut blush_mesh: Option<CpuMesh> = None;

    for child in head_node.children() {
        let cname = child.name().unwrap_or("");
        if cname == "face" {
            // Cast GLBs have baked flipY relative to top-down PNGs -> flip V so faces are right-side-up!
            let (fm, _) = extract_gltf_mesh_node(&child, &buffers, Mat4::IDENTITY, true);
            face_mesh = fm;
        } else if cname.is_empty() && child.mesh().is_some() {
            // Direct unnamed mesh child of `head` is the Roblox rounded head cylinder itself!
            let (hm, col) = extract_gltf_mesh_node(&child, &buffers, Mat4::IDENTITY, false);
            head_mesh = hm;
            head_color = col;
        } else if cname.is_empty() && child.children().count() == 2 {
            // Optional cheek blush decals on girl_ugc
            let mut bm = CpuMesh::new();
            let parent_m = Mat4::from_cols_array_2d(&child.transform().matrix());
            for gc in child.children() {
                let (part, _) = extract_gltf_mesh_node(&gc, &buffers, parent_m, false);
                bm.append_transformed(&part, Mat4::IDENTITY);
            }
            if !bm.vertices.is_empty() {
                blush_mesh = Some(bm);
            }
        }
    }

    if head_mesh.vertices.is_empty() || face_mesh.vertices.is_empty() {
        bail!(
            "Head ({}v) o face ({}v) vacíos en {}",
            head_mesh.vertices.len(),
            face_mesh.vertices.len(),
            glb_path.display()
        );
    }

    Ok(RigHeadMeshes {
        head_mesh,
        head_color,
        face_mesh,
        blush_mesh,
    })
}
