//! Pure-Rust binary glTF 2.0 (`.glb`) writer and procedural accessory geometry helpers.
//!
//! Geometry built in `xrust3d` Z-up coordinates (`-Y` front, `+Z` up, `-X` character right) is
//! automatically converted to glTF Y-up `(x, z, -y)` so `xrust3d-render3d::glb` restores the exact
//! authored coordinates via `gltf_to_zup([gx, gy, gz]) = [gx, -gz, gy]`.

use anyhow::Result;
use glam::{Mat4, Vec2, Vec3};
use serde_json::{json, Value};
use std::f32::consts::{PI, TAU};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct GlbMaterial {
    pub name: String,
    /// Linear RGBA `[0..1]`.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub alpha_blend: bool,
    pub double_sided: bool,
    /// Optional embedded PNG bytes for `baseColorTexture`.
    pub base_color_png: Option<Vec<u8>>,
}

impl GlbMaterial {
    pub fn matte(name: &str, srgb_hex: &str, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: srgb_hex_to_linear(srgb_hex, 1.0),
            metallic: 0.02,
            roughness,
            alpha_blend: false,
            double_sided: false,
            base_color_png: None,
        }
    }

    pub fn linear(name: &str, rgba: [f32; 4], metallic: f32, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: rgba,
            metallic,
            roughness,
            alpha_blend: rgba[3] < 0.999,
            double_sided: false,
            base_color_png: None,
        }
    }

    pub fn textured(name: &str, png_bytes: Vec<u8>, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.02,
            roughness,
            alpha_blend: false,
            double_sided: true,
            base_color_png: Some(png_bytes),
        }
    }
}

pub fn srgb_hex_to_linear(hex: &str, alpha: f32) -> [f32; 4] {
    let s = hex.trim().trim_start_matches('#');
    let v = u32::from_str_radix(s, 16).unwrap_or(0xffffff);
    let ch = |shift: u32| -> f32 {
        let u = ((v >> shift) & 0xff) as f32 / 255.0;
        if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        }
    };
    [ch(16), ch(8), ch(0), alpha]
}

#[derive(Clone, Debug, Default)]
pub struct PrimMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl PrimMesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append(&mut self, other: &PrimMesh, mat: Mat4) {
        let base = self.positions.len() as u32;
        let nm = mat.inverse().transpose();
        let flip = mat.determinant() < 0.0;
        for i in 0..other.positions.len() {
            let p = mat.transform_point3(Vec3::from(other.positions[i]));
            let n = nm
                .transform_vector3(Vec3::from(other.normals[i]))
                .normalize_or(Vec3::Z);
            self.positions.push(p.to_array());
            self.normals.push(n.to_array());
            self.uvs.push(other.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
        }
        if flip {
            for tri in other.indices.chunks_exact(3) {
                self.indices.extend_from_slice(&[base + tri[0], base + tri[2], base + tri[1]]);
            }
        } else {
            self.indices.extend(other.indices.iter().map(|i| base + i));
        }
    }

    /// Convert vertices & normals from `xrust3d` Z-up `(x, y, z)` to glTF Y-up `(x, z, -y)`.
    pub fn zup_to_gltf(&self) -> PrimMesh {
        let conv = |v: [f32; 3]| [v[0], v[2], -v[1]];
        PrimMesh {
            positions: self.positions.iter().copied().map(conv).collect(),
            normals: self.normals.iter().copied().map(conv).collect(),
            uvs: self.uvs.clone(),
            indices: self.indices.clone(),
        }
    }

    pub fn compute_smooth_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= acc.len() || i1 >= acc.len() || i2 >= acc.len() {
                continue;
            }
            let a = Vec3::from(self.positions[i0]);
            let b = Vec3::from(self.positions[i1]);
            let c = Vec3::from(self.positions[i2]);
            let n = (b - a).cross(c - a);
            acc[i0] += n;
            acc[i1] += n;
            acc[i2] += n;
        }
        self.normals = acc
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
    }
}

pub struct GlbBuilder {
    prims: Vec<(PrimMesh, GlbMaterial)>,
}

impl GlbBuilder {
    pub fn new() -> Self {
        Self { prims: Vec::new() }
    }

    /// Add a primitive authored in `xrust3d` Z-up space (`-Y` front, `+Z` up).
    pub fn add_zup(&mut self, mesh: &PrimMesh, mat: GlbMaterial) {
        if !mesh.positions.is_empty() && !mesh.indices.is_empty() {
            self.prims.push((mesh.zup_to_gltf(), mat));
        }
    }

    /// Add a primitive already in glTF Y-up space.
    pub fn add_gltf(&mut self, mesh: PrimMesh, mat: GlbMaterial) {
        if !mesh.positions.is_empty() && !mesh.indices.is_empty() {
            self.prims.push((mesh, mat));
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut bin: Vec<u8> = Vec::new();
        let mut buffer_views: Vec<Value> = Vec::new();
        let mut accessors: Vec<Value> = Vec::new();
        let mut materials: Vec<Value> = Vec::new();
        let mut images: Vec<Value> = Vec::new();
        let mut textures: Vec<Value> = Vec::new();
        let mut primitives: Vec<Value> = Vec::new();

        let push_bytes = |bin: &mut Vec<u8>, views: &mut Vec<Value>, data: &[u8], target: Option<u32>| -> usize {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let offset = bin.len();
            bin.extend_from_slice(data);
            let idx = views.len();
            let mut v = json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": data.len(),
            });
            if let Some(t) = target {
                v["target"] = json!(t);
            }
            views.push(v);
            idx
        };

        for (prim_idx, (mesh, mat)) in self.prims.iter().enumerate() {
            let n_verts = mesh.positions.len();
            let mut min_p = [f32::INFINITY; 3];
            let mut max_p = [f32::NEG_INFINITY; 3];
            let mut pos_bytes = Vec::with_capacity(n_verts * 12);
            for p in &mesh.positions {
                for k in 0..3 {
                    min_p[k] = min_p[k].min(p[k]);
                    max_p[k] = max_p[k].max(p[k]);
                    pos_bytes.extend_from_slice(&p[k].to_le_bytes());
                }
            }
            let pos_bv = push_bytes(&mut bin, &mut buffer_views, &pos_bytes, Some(34962));
            let pos_acc = accessors.len();
            accessors.push(json!({
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
                "min": min_p,
                "max": max_p,
            }));

            let mut norm_bytes = Vec::with_capacity(n_verts * 12);
            for i in 0..n_verts {
                let n = mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                for c in n {
                    norm_bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let norm_bv = push_bytes(&mut bin, &mut buffer_views, &norm_bytes, Some(34962));
            let norm_acc = accessors.len();
            accessors.push(json!({
                "bufferView": norm_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            }));

            let mut uv_bytes = Vec::with_capacity(n_verts * 8);
            for i in 0..n_verts {
                let uv = mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
                uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
            }
            let uv_bv = push_bytes(&mut bin, &mut buffer_views, &uv_bytes, Some(34962));
            let uv_acc = accessors.len();
            accessors.push(json!({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC2",
            }));

            let mut idx_bytes = Vec::with_capacity(mesh.indices.len() * 4);
            for &i in &mesh.indices {
                idx_bytes.extend_from_slice(&i.to_le_bytes());
            }
            let idx_bv = push_bytes(&mut bin, &mut buffer_views, &idx_bytes, Some(34963));
            let idx_acc = accessors.len();
            accessors.push(json!({
                "bufferView": idx_bv,
                "componentType": 5125,
                "count": mesh.indices.len(),
                "type": "SCALAR",
            }));

            let mut pbr = json!({
                "baseColorFactor": mat.base_color,
                "metallicFactor": mat.metallic,
                "roughnessFactor": mat.roughness,
            });
            if let Some(png) = &mat.base_color_png {
                let img_bv = push_bytes(&mut bin, &mut buffer_views, png, None);
                let img_idx = images.len();
                images.push(json!({
                    "bufferView": img_bv,
                    "mimeType": "image/png",
                }));
                let tex_idx = textures.len();
                textures.push(json!({ "source": img_idx }));
                pbr["baseColorTexture"] = json!({ "index": tex_idx });
            }

            let mut mat_obj = json!({
                "name": mat.name,
                "pbrMetallicRoughness": pbr,
                "doubleSided": mat.double_sided,
            });
            if mat.alpha_blend {
                mat_obj["alphaMode"] = json!("BLEND");
            }
            materials.push(mat_obj);

            primitives.push(json!({
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": norm_acc,
                    "TEXCOORD_0": uv_acc,
                },
                "indices": idx_acc,
                "material": prim_idx,
            }));
        }

        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let mut root = json!({
            "asset": { "version": "2.0", "generator": "xrust3d-ropero" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Accessory", "mesh": 0 }],
            "meshes": [{ "name": "AccessoryMesh", "primitives": primitives }],
            "materials": materials,
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [{ "byteLength": bin.len() }],
        });
        if !images.is_empty() {
            root["images"] = Value::Array(images);
            root["textures"] = Value::Array(textures);
        }

        let mut json_bytes = serde_json::to_vec(&root)?;
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
        out.extend_from_slice(&bin);
        Ok(out)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.encode()?)?;
        Ok(())
    }
}

// ---------- Parametric Z-up geometry primitives for authentic sculpted Roblox accessories ----------

pub fn trs_deg(loc: [f32; 3], rot_deg: [f32; 3], scale: [f32; 3]) -> Mat4 {
    Mat4::from_translation(Vec3::from(loc))
        * Mat4::from_rotation_z(rot_deg[2].to_radians())
        * Mat4::from_rotation_y(rot_deg[1].to_radians())
        * Mat4::from_rotation_x(rot_deg[0].to_radians())
        * Mat4::from_scale(Vec3::from(scale))
}

/// Parametric surface sheet `(u in 0..1, v in 0..1)` in Z-up space.
pub fn sheet(
    nu: usize,
    nv: usize,
    wrap_u: bool,
    f: impl Fn(f32, f32) -> Vec3,
) -> PrimMesh {
    let cols = if wrap_u { nu } else { nu + 1 };
    let rows = nv + 1;
    let mut pts = vec![Vec3::ZERO; cols * rows];
    let mut uvs = vec![[0.0; 2]; cols * rows];
    for j in 0..rows {
        let v = j as f32 / nv as f32;
        for i in 0..cols {
            let u = i as f32 / nu as f32;
            pts[j * cols + i] = f(u, v);
            uvs[j * cols + i] = [u, v];
        }
    }
    let mut m = PrimMesh {
        positions: pts.iter().map(|p| p.to_array()).collect(),
        normals: vec![[0.0, 0.0, 1.0]; pts.len()],
        uvs,
        indices: Vec::with_capacity(nu * nv * 6),
    };
    for j in 0..nv {
        for i in 0..nu {
            let i1 = if wrap_u { (i + 1) % nu } else { i + 1 };
            let a = (j * cols + i) as u32;
            let b = (j * cols + i1) as u32;
            let c = ((j + 1) * cols + i1) as u32;
            let d = ((j + 1) * cols + i) as u32;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    m.compute_smooth_normals();
    m
}

pub fn box_mesh(size: [f32; 3]) -> PrimMesh {
    let [hx, hy, hz] = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0., -1., 0.], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ([0., 1., 0.], [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]]),
        ([-1., 0., 0.], [[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]]),
        ([1., 0., 0.], [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]]),
        ([0., 0., 1.], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0., 0., -1.], [[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]]),
    ];
    let mut m = PrimMesh::new();
    let fuv = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];
    for (n, q) in faces {
        let base = m.positions.len() as u32;
        for (k, p) in q.into_iter().enumerate() {
            m.positions.push(p);
            m.normals.push(n);
            m.uvs.push(fuv[k]);
        }
        m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    m
}

pub fn sphere(rx: f32, ry: f32, rz: f32, segs: usize, rings: usize) -> PrimMesh {
    let mut m = PrimMesh::new();
    for j in 0..=rings {
        let v = j as f32 / rings as f32;
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let th = u * TAU;
            let (st, ct) = th.sin_cos();
            let p = Vec3::new(rx * sp * ct, ry * sp * st, rz * cp);
            let n = Vec3::new(sp * ct / rx.max(1e-4), sp * st / ry.max(1e-4), cp / rz.max(1e-4))
                .normalize_or(Vec3::Z);
            m.positions.push(p.to_array());
            m.normals.push(n.to_array());
            m.uvs.push([u, v]);
        }
    }
    let row = (segs + 1) as u32;
    for j in 0..rings as u32 {
        for i in 0..segs as u32 {
            let a = j * row + i;
            let b = a + 1;
            let c = (j + 1) * row + i + 1;
            let d = (j + 1) * row + i;
            m.indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    m
}

pub fn cylinder(r_bot: f32, r_top: f32, height: f32, segs: usize) -> PrimMesh {
    let hz = height * 0.5;
    let mut m = PrimMesh::new();
    let slope = (r_bot - r_top) / height.max(1e-4);
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let (s, c) = (u * TAU).sin_cos();
        let n = Vec3::new(c, s, slope).normalize_or(Vec3::X).to_array();
        m.positions.push([r_bot * c, r_bot * s, -hz]);
        m.normals.push(n);
        m.uvs.push([u, 1.0]);
        m.positions.push([r_top * c, r_top * s, hz]);
        m.normals.push(n);
        m.uvs.push([u, 0.0]);
    }
    for i in 0..segs as u32 {
        let a = i * 2;
        let b = a + 1;
        let c = a + 3;
        let d = a + 2;
        m.indices.extend_from_slice(&[a, d, c, a, c, b]);
    }
    // Top cap
    let tc = m.positions.len() as u32;
    m.positions.push([0., 0., hz]);
    m.normals.push([0., 0., 1.]);
    m.uvs.push([0.5, 0.5]);
    for i in 0..=segs {
        let (s, c) = ((i as f32 / segs as f32) * TAU).sin_cos();
        m.positions.push([r_top * c, r_top * s, hz]);
        m.normals.push([0., 0., 1.]);
        m.uvs.push([0.5 + 0.5 * c, 0.5 + 0.5 * s]);
    }
    for i in 0..segs as u32 {
        m.indices.extend_from_slice(&[tc, tc + 1 + i, tc + 2 + i]);
    }
    // Bottom cap
    let bc = m.positions.len() as u32;
    m.positions.push([0., 0., -hz]);
    m.normals.push([0., 0., -1.]);
    m.uvs.push([0.5, 0.5]);
    for i in 0..=segs {
        let (s, c) = ((i as f32 / segs as f32) * TAU).sin_cos();
        m.positions.push([r_bot * c, r_bot * s, -hz]);
        m.normals.push([0., 0., -1.]);
        m.uvs.push([0.5 + 0.5 * c, 0.5 + 0.5 * s]);
    }
    for i in 0..segs as u32 {
        m.indices.extend_from_slice(&[bc, bc + 2 + i, bc + 1 + i]);
    }
    m
}

pub fn torus(major: f32, minor: f32, u_segs: usize, v_segs: usize) -> PrimMesh {
    sheet(u_segs, v_segs, true, |u, v| {
        let a = u * TAU;
        let b = v * TAU;
        let r = major + minor * b.cos();
        Vec3::new(r * a.cos(), r * a.sin(), minor * b.sin())
    })
}

/// Sculpted tapered anime/UGC hair lock extruded smoothly along a 4-point polyline in Z-up space.
pub fn hair_lock(pts: &[Vec3], width: f32, thick: f32, tip_scale: f32) -> PrimMesh {
    let steps = 12usize;
    let ring = 10usize;
    let sample = |t: f32| -> Vec3 {
        let n = pts.len() - 1;
        let f = (t * n as f32).clamp(0.0, n as f32 - 1e-4);
        let i = f.floor() as usize;
        let u = f - i as f32;
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[(i + 1).min(n)];
        let p3 = pts[(i + 2).min(n)];
        // Catmull-Rom interpolation
        let u2 = u * u;
        let u3 = u2 * u;
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
    };
    let mut m = PrimMesh::new();
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let c = sample(t);
        let p_prev = sample((t - 0.03).max(0.0));
        let p_next = sample((t + 0.03).min(1.0));
        let tang = (p_next - p_prev).normalize_or(Vec3::NEG_Z);
        let out_ref = Vec3::new(c.x, c.y, 0.0).normalize_or(Vec3::NEG_Y);
        let side = tang.cross(out_ref).normalize_or(Vec3::X);
        let out = side.cross(tang).normalize_or(out_ref);
        let profile = (1.0 - t.powf(1.5) * (1.0 - tip_scale)) * (0.45 + 0.55 * (t * PI * 0.85 + 0.25).sin().max(0.2));
        let w = width * profile;
        let th = thick * profile;
        for k in 0..ring {
            let a = (k as f32 / ring as f32) * TAU;
            let off = side * (a.cos() * w) + out * (a.sin() * th);
            let p = c + off;
            m.positions.push(p.to_array());
            m.normals.push(off.normalize_or(out).to_array());
            m.uvs.push([k as f32 / ring as f32, t]);
        }
    }
    for s in 0..steps as u32 {
        for k in 0..ring as u32 {
            let k1 = (k + 1) % ring as u32;
            let a = s * ring as u32 + k;
            let b = s * ring as u32 + k1;
            let c = (s + 1) * ring as u32 + k1;
            let d = (s + 1) * ring as u32 + k;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    // Close tip cleanly
    let tip_idx = m.positions.len() as u32;
    let tip = sample(1.0);
    m.positions.push(tip.to_array());
    m.normals.push(Vec3::NEG_Z.to_array());
    m.uvs.push([0.5, 1.0]);
    let last_ring = steps as u32 * ring as u32;
    for k in 0..ring as u32 {
        let k1 = (k + 1) % ring as u32;
        m.indices.extend_from_slice(&[last_ring + k, last_ring + k1, tip_idx]);
    }
    m.compute_smooth_normals();
    m
}

/// Convert a point around the head cylinder `(deg, radius, z)` in head space to `HairAttachment`
/// relative space (since `HairAttachment` sits at `[0.0, 0.035, 0.465]` in `Bone::Head`).
pub fn head_polar_to_hair(deg: f32, radius: f32, z_head: f32) -> Vec3 {
    let rad = deg.to_radians();
    // deg = 0 is front (-Y); +deg swings to +X (character left).
    let x = rad.sin() * radius;
    let y = -rad.cos() * radius;
    Vec3::new(x, y - 0.035, z_head - 0.465)
}

pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn rounded_pill_box(hx: f32, hy: f32, z0: f32, z1: f32, exp: f32) -> PrimMesh {
    sheet(36, 18, true, |u, v| {
        let a = u * TAU;
        let sq = |x: f32| x.signum() * x.abs().powf(exp);
        let z = z0 + (z1 - z0) * v;
        let cap = (smoothstep(0.0, 0.12, v) * smoothstep(0.0, 0.12, 1.0 - v)).powf(0.35).max(0.04);
        Vec3::new(sq(a.cos()) * hx * cap, sq(a.sin()) * hy * cap, z)
    })
}

/// Helper to build a thin curved tube between two 2D/3D points (used for glasses temples, backpack straps).
pub fn strap_box(p0: Vec3, p1: Vec3, width: f32, thick: f32) -> PrimMesh {
    let dir = p1 - p0;
    let len = dir.length().max(1e-4);
    let mid = (p0 + p1) * 0.5;
    let fwd = dir / len;
    let up_ref = if fwd.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
    let right = fwd.cross(up_ref).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Z);
    let rot = Mat4::from_cols(
        right.extend(0.0),
        up.extend(0.0),
        fwd.extend(0.0),
        mid.extend(1.0),
    );
    let mut m = PrimMesh::new();
    m.append(&box_mesh([width, thick, len]), rot);
    let _ = Vec2::ZERO;
    m
}
