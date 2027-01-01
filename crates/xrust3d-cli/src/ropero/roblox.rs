//! Pure-Rust parsers and converters for real Roblox assets:
//! - Roblox `.mesh` (ASCII v1.00/v1.01 and Binary v2.00, v3.00/3.01, v4.00/4.01, v5.00)
//! - Wavefront `.obj`
//! - Roblox `.rbxmx` (XML Model saved from Roblox Studio: Accessory, Hat, Shirt, Pants, ShirtGraphic, BodyColors)
//! - Roblox `.rbxm` (Binary Model with uncompressed & LZ4-compressed INST/PROP/PRNT chunks)
//! - Exact Roblox-stud -> `xrust3d` Attachment coordinate alignment (`0.462` m/stud).

use super::glb_writer::{GlbBuilder, GlbMaterial, PrimMesh};
use anyhow::{anyhow, bail, ensure, Context, Result};
use glam::{Mat3, Mat4, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Classic Roblox R6 torso is 2x1x2 studs; `xrust3d` `bloque` torso is 0.924x0.468x0.924 m.
pub const ROBLOX_STUD_TO_METERS: f32 = 0.462;
/// Classic Roblox R6 head is 1.25 studs wide; `xrust3d` head cylinder is 0.550 m wide (`r = 0.275`, `z = 0..0.560`).
/// `0.485` gives plush, authentic Roblox UGC hair volume (~`0.606 m`) without looking oversized.
pub const ROBLOX_HEAD_STUD_TO_METERS: f32 = 0.485;

/// Parsed Roblox Accessory / Clothing data extracted from `.rbxmx` or `.rbxm`.
#[derive(Clone, Debug, Default)]
pub struct RobloxPackage {
    pub accessories: Vec<RobloxAccessoryMeta>,
    pub shirt_id: Option<String>,
    pub shirt_name: Option<String>,
    pub pants_id: Option<String>,
    pub pants_name: Option<String>,
    pub tshirt_id: Option<String>,
    pub body_colors: HashMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct RobloxAccessoryMeta {
    pub name: String,
    pub attachment_name: String,
    /// `Attachment.CFrame` in Handle local space (Roblox studs, Y-up).
    pub attachment_cframe: Mat4,
    pub mesh_ref: Option<String>,
    pub texture_ref: Option<String>,
    /// `SpecialMesh.Scale` (default `[1, 1, 1]`).
    pub mesh_scale: Vec3,
    /// `SpecialMesh.Offset` (default `[0, 0, 0]`).
    pub mesh_offset: Vec3,
    /// Optional `MeshPart.Size` if MeshPart was used instead of SpecialMesh.
    pub mesh_part_size: Option<Vec3>,
    /// Fallback Part color hex if no texture is provided.
    pub color_hex: Option<String>,
}

impl Default for RobloxAccessoryMeta {
    fn default() -> Self {
        Self {
            name: "accesorio".into(),
            attachment_name: "HatAttachment".into(),
            attachment_cframe: Mat4::IDENTITY,
            mesh_ref: None,
            texture_ref: None,
            mesh_scale: Vec3::ONE,
            mesh_offset: Vec3::ZERO,
            mesh_part_size: None,
            color_hex: None,
        }
    }
}

/// Extract numeric Roblox asset ID from `rbxassetid://12345`, `http://www.roblox.com/asset/?id=12345`, or `"12345"`.
pub fn extract_asset_id(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if let Ok(n) = s.parse::<u64>() {
        return Some(n);
    }
    if let Some(rest) = s.strip_prefix("rbxassetid://") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            return Some(n);
        }
    }
    if let Some(idx) = s.to_ascii_lowercase().find("id=") {
        let digits: String = s[idx + 3..].chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            return Some(n);
        }
    }
    None
}

/// Parse Roblox `.mesh` bytes (ASCII v1.00/1.01 or Binary v2.00/3.00/4.00/5.00) into raw Roblox Y-up coordinates (studs).
pub fn parse_roblox_mesh(bytes: &[u8]) -> Result<PrimMesh> {
    let nl = bytes
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| anyhow!("Archivo .mesh inválido: falta cabecera 'version X.XX'"))?;
    let header_line = std::str::from_utf8(&bytes[..nl])
        .context("Cabecera .mesh no es UTF-8")?
        .trim();
    let rest = &bytes[nl + 1..];
    match header_line {
        "version 1.00" => parse_mesh_v1(rest, 0.5),
        "version 1.01" => parse_mesh_v1(rest, 1.0),
        "version 2.00" => parse_mesh_v2_v3(rest, false),
        "version 3.00" | "version 3.01" => parse_mesh_v2_v3(rest, true),
        "version 4.00" | "version 4.01" => parse_mesh_v4_v5(rest, false),
        "version 5.00" => parse_mesh_v4_v5(rest, true),
        other => bail!("Versión de Roblox .mesh no soportada: '{other}'"),
    }
}

fn parse_mesh_v1(rest: &[u8], pos_scale: f32) -> Result<PrimMesh> {
    let text = std::str::from_utf8(rest).context("Cuerpo .mesh v1 no es texto válido")?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let num_faces: usize = lines
        .next()
        .ok_or_else(|| anyhow!("Falta número de caras en .mesh v1"))?
        .parse()
        .context("Número de caras inválido en .mesh v1")?;
    let data = lines
        .next()
        .ok_or_else(|| anyhow!("Faltan vértices en .mesh v1"))?;
    let mut triples: Vec<[f32; 3]> = Vec::with_capacity(num_faces * 9);
    let mut cur = data;
    while let Some(open) = cur.find('[') {
        let after = &cur[open + 1..];
        let close = after.find(']').ok_or_else(|| anyhow!("Corchete sin cerrar en .mesh v1"))?;
        let parts: Vec<f32> = after[..close]
            .split(',')
            .map(|s| s.trim().parse::<f32>().unwrap_or(0.0))
            .collect();
        if parts.len() >= 3 {
            triples.push([parts[0], parts[1], parts[2]]);
        }
        cur = &after[close + 1..];
    }
    let num_verts = triples.len() / 3;
    ensure!(num_verts >= 3, "Malla .mesh v1 sin vértices suficientes");
    let mut mesh = PrimMesh::new();
    for i in 0..num_verts {
        let p = triples[i * 3];
        let n = triples[i * 3 + 1];
        let uv = triples[i * 3 + 2];
        mesh.positions.push([p[0] * pos_scale, p[1] * pos_scale, p[2] * pos_scale]);
        mesh.normals.push(n);
        mesh.uvs.push([uv[0], 1.0 - uv[1]]);
        mesh.indices.push(i as u32);
    }
    mesh.indices.truncate(mesh.indices.len() / 3 * 3);
    Ok(mesh)
}

fn read_u16(b: &[u8], off: usize) -> Result<u16> {
    let s: [u8; 2] = b.get(off..off + 2).ok_or_else(|| anyhow!("EOF leyendo u16"))?.try_into()?;
    Ok(u16::from_le_bytes(s))
}
fn read_u32(b: &[u8], off: usize) -> Result<u32> {
    let s: [u8; 4] = b.get(off..off + 4).ok_or_else(|| anyhow!("EOF leyendo u32"))?.try_into()?;
    Ok(u32::from_le_bytes(s))
}
fn read_i32(b: &[u8], off: usize) -> Result<i32> {
    let s: [u8; 4] = b.get(off..off + 4).ok_or_else(|| anyhow!("EOF leyendo i32"))?.try_into()?;
    Ok(i32::from_le_bytes(s))
}
fn read_f32(b: &[u8], off: usize) -> Result<f32> {
    let s: [u8; 4] = b.get(off..off + 4).ok_or_else(|| anyhow!("EOF leyendo f32"))?.try_into()?;
    Ok(f32::from_le_bytes(s))
}

fn parse_mesh_v2_v3(b: &[u8], is_v3: bool) -> Result<PrimMesh> {
    let header_size = read_u16(b, 0)? as usize;
    let v_stride = *b.get(2).ok_or_else(|| anyhow!("EOF .mesh header"))? as usize;
    let f_stride = *b.get(3).ok_or_else(|| anyhow!("EOF .mesh header"))? as usize;
    ensure!(v_stride >= 36 && f_stride >= 12, "Stride inválido en .mesh: v={v_stride}, f={f_stride}");
    let (lod_size, num_lods, num_verts, num_faces) = if is_v3 {
        let ls = read_u16(b, 4)? as usize;
        let nl = read_u16(b, 6)? as usize;
        let nv = read_u32(b, 8)? as usize;
        let nf = read_u32(b, 12)? as usize;
        (ls, nl, nv, nf)
    } else {
        let nv = read_u32(b, 4)? as usize;
        let nf = read_u32(b, 8)? as usize;
        (0usize, 0usize, nv, nf)
    };
    let v_off = header_size;
    let f_off = v_off + num_verts * v_stride;
    let lod_off = f_off + num_faces * f_stride;
    ensure!(b.len() >= lod_off, "Archivo .mesh truncado");

    let mut mesh = PrimMesh::new();
    mesh.positions.reserve(num_verts);
    mesh.normals.reserve(num_verts);
    mesh.uvs.reserve(num_verts);
    for i in 0..num_verts {
        let o = v_off + i * v_stride;
        mesh.positions.push([read_f32(b, o)?, read_f32(b, o + 4)?, read_f32(b, o + 8)?]);
        mesh.normals.push([read_f32(b, o + 12)?, read_f32(b, o + 16)?, read_f32(b, o + 20)?]);
        let tu = read_f32(b, o + 24)?;
        let tv = read_f32(b, o + 28)?;
        mesh.uvs.push([tu, 1.0 - tv]);
    }

    // Use LOD 0 face slice when v3 includes multiple LOD levels so lower LODs do not overlap.
    let mut active_faces = num_faces;
    if is_v3 && num_lods >= 2 && lod_size == 4 && b.len() >= lod_off + 8 {
        let lod0_end = read_u32(b, lod_off + 4)? as usize;
        if lod0_end > 0 && lod0_end <= num_faces {
            active_faces = lod0_end;
        }
    }
    mesh.indices.reserve(active_faces * 3);
    for i in 0..active_faces {
        let o = f_off + i * f_stride;
        let a = read_u32(b, o)?;
        let c1 = read_u32(b, o + 4)?;
        let c2 = read_u32(b, o + 8)?;
        if (a as usize) < num_verts && (c1 as usize) < num_verts && (c2 as usize) < num_verts {
            mesh.indices.extend_from_slice(&[a, c1, c2]);
        }
    }
    Ok(mesh)
}

fn parse_mesh_v4_v5(b: &[u8], _is_v5: bool) -> Result<PrimMesh> {
    let header_size = read_u16(b, 0)? as usize;
    let num_verts = read_u32(b, 4)? as usize;
    let num_faces = read_u32(b, 8)? as usize;
    let num_lods = read_u16(b, 12)? as usize;
    let num_bones = read_u16(b, 14)? as usize;
    let v_off = header_size;
    let v_stride = 40usize; // pos(12) + norm(12) + uv(8) + tangent(4i8) + color(4u8)
    let env_off = v_off + num_verts * v_stride;
    let f_off = env_off + if num_bones > 0 { num_verts * 8 } else { 0 };
    let lod_off = f_off + num_faces * 12;
    ensure!(b.len() >= lod_off, "Archivo .mesh v4/v5 truncado");

    let mut mesh = PrimMesh::new();
    for i in 0..num_verts {
        let o = v_off + i * v_stride;
        mesh.positions.push([read_f32(b, o)?, read_f32(b, o + 4)?, read_f32(b, o + 8)?]);
        mesh.normals.push([read_f32(b, o + 12)?, read_f32(b, o + 16)?, read_f32(b, o + 20)?]);
        let tu = read_f32(b, o + 24)?;
        let tv = read_f32(b, o + 28)?;
        mesh.uvs.push([tu, 1.0 - tv]);
    }
    let mut active_faces = num_faces;
    if num_lods >= 2 && b.len() >= lod_off + 8 {
        let lod0_end = read_u32(b, lod_off + 4)? as usize;
        if lod0_end > 0 && lod0_end <= num_faces {
            active_faces = lod0_end;
        }
    }
    for i in 0..active_faces {
        let o = f_off + i * 12;
        let a = read_u32(b, o)?;
        let c1 = read_u32(b, o + 4)?;
        let c2 = read_u32(b, o + 8)?;
        if (a as usize) < num_verts && (c1 as usize) < num_verts && (c2 as usize) < num_verts {
            mesh.indices.extend_from_slice(&[a, c1, c2]);
        }
    }
    Ok(mesh)
}

/// Parse Wavefront `.obj` text into a `PrimMesh` (keeping OBJ's native Y-up axes, flipping V to glTF top-down).
pub fn parse_obj(text: &str) -> Result<PrimMesh> {
    let mut vs: Vec<[f32; 3]> = Vec::new();
    let mut vns: Vec<[f32; 3]> = Vec::new();
    let mut vts: Vec<[f32; 2]> = Vec::new();
    let mut mesh = PrimMesh::new();
    let mut had_normals = false;

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let x = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                vs.push([x, y, z]);
            }
            Some("vn") => {
                let x = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y = it.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                let z = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                vns.push([x, y, z]);
            }
            Some("vt") => {
                let u = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                vts.push([u, 1.0 - v]);
            }
            Some("f") => {
                let mut poly: Vec<u32> = Vec::new();
                for tok in it {
                    let mut parts = tok.split('/');
                    let vi = parse_obj_idx(parts.next().unwrap_or(""), vs.len())?;
                    let ti = parts.next().filter(|s| !s.is_empty()).and_then(|s| parse_obj_idx(s, vts.len()).ok());
                    let ni = parts.next().filter(|s| !s.is_empty()).and_then(|s| parse_obj_idx(s, vns.len()).ok());
                    let idx = mesh.positions.len() as u32;
                    mesh.positions.push(vs[vi]);
                    if let Some(n) = ni {
                        had_normals = true;
                        mesh.normals.push(vns[n]);
                    } else {
                        mesh.normals.push([0.0, 1.0, 0.0]);
                    }
                    mesh.uvs.push(ti.map(|t| vts[t]).unwrap_or([0.0, 0.0]));
                    poly.push(idx);
                }
                for k in 1..poly.len().saturating_sub(1) {
                    mesh.indices.extend_from_slice(&[poly[0], poly[k], poly[k + 1]]);
                }
            }
            _ => {}
        }
    }
    ensure!(!mesh.indices.is_empty(), "Archivo .obj sin caras triangulares");
    if !had_normals {
        mesh.compute_smooth_normals();
    }
    Ok(mesh)
}

fn parse_obj_idx(s: &str, len: usize) -> Result<usize> {
    let raw: isize = s.parse().with_context(|| format!("Índice OBJ inválido: {s}"))?;
    let idx = if raw > 0 {
        (raw - 1) as usize
    } else if raw < 0 {
        len.checked_sub((-raw) as usize).ok_or_else(|| anyhow!("Índice OBJ negativo fuera de rango"))?
    } else {
        bail!("Índice OBJ 0 inválido");
    };
    ensure!(idx < len, "Índice OBJ {idx} fuera de rango ({len})");
    Ok(idx)
}

/// Exact `xrust3d` head silhouette radius at height `z` (`dante_blue.glb` / `isco_v2.glb` / `fabrica::head()`).
fn xrust3d_head_radius(z: f32) -> f32 {
    const PTS: [(f32, f32); 9] = [
        (0.000, 0.185),
        (0.032, 0.242),
        (0.092, 0.270),
        (0.145, 0.275),
        (0.415, 0.275),
        (0.468, 0.270),
        (0.528, 0.242),
        (0.560, 0.185),
        (0.568, 0.000),
    ];
    if z <= PTS[0].0 {
        return PTS[0].1;
    }
    for w in PTS.windows(2) {
        if z <= w[1].0 {
            let t = ((z - w[0].0) / (w[1].0 - w[0].0).max(1e-5)).clamp(0.0, 1.0);
            return w[0].1 + (w[1].1 - w[0].1) * t;
        }
    }
    0.0
}

fn rbx_smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Sample a rich root hair linear RGBA color from the hair's PNG texture (ignoring transparent pixels
/// and skipping bright white beanie/accessory patches when darker hair pixels are present).
fn sample_hair_root_linear(texture_png: Option<&[u8]>, fallback_hex: Option<&str>) -> [f32; 4] {
    if let Some(bytes) = texture_png {
        if let Ok(img) = image::load_from_memory(bytes) {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            let step = ((w.max(h) / 64).max(1)) as usize;
            let mut all_cols: Vec<(f32, [u8; 3])> = Vec::new();
            let mut hair_cols: Vec<(f32, [u8; 3])> = Vec::new();
            for y in (0..h as usize).step_by(step) {
                for x in (0..w as usize).step_by(step) {
                    let p = rgba.get_pixel(x as u32, y as u32);
                    if p[3] < 200 {
                        continue;
                    }
                    let (r, g, b) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let mx = r.max(g).max(b);
                    let mn = r.min(g).min(b);
                    let sat = if mx > 1e-4 { (mx - mn) / mx } else { 0.0 };
                    all_cols.push((luma, [p[0], p[1], p[2]]));
                    // Exclude near-white desaturated hat/beanie/clip fabric unless the whole hair is white.
                    if !(luma > 0.78 && sat < 0.14) {
                        hair_cols.push((luma, [p[0], p[1], p[2]]));
                    }
                }
            }
            let pool = if hair_cols.len() >= all_cols.len() / 5 && !hair_cols.is_empty() {
                &mut hair_cols
            } else {
                &mut all_cols
            };
            if !pool.is_empty() {
                pool.sort_by(|a, b| a.0.total_cmp(&b.0));
                let pick = pool[(pool.len() * 28 / 100).min(pool.len() - 1)].1;
                let to_lin = |u: u8| {
                    let s = (u as f32 / 255.0) * 0.86;
                    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
                };
                return [to_lin(pick[0]), to_lin(pick[1]), to_lin(pick[2]), 1.0];
            }
        }
    }
    let hex = fallback_hex.unwrap_or("2a2220").trim_start_matches('#');
    let parse = |i: usize| u8::from_str_radix(hex.get(i..i + 2).unwrap_or("28"), 16).unwrap_or(40) as f32 / 255.0;
    let to_lin = |s: f32| if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
    [to_lin(parse(0)), to_lin(parse(2)), to_lin(parse(4)), 1.0]
}

/// Build a snug inner hair-colored scalp cap covering crown/part seams (`r = head_r + 0.0055`) strictly
/// inside the hair mesh envelope so thin side/middle parts NEVER reveal bald peach scalp skin!
fn build_inner_scalp_liner(hair_head_pts: &[Vec3]) -> Option<PrimMesh> {
    use super::glb_writer::sheet;
    use std::f32::consts::{FRAC_PI_2, TAU};

    // Measure lowest hair Z and presence in 36 azimuth sectors (`0 deg = front -Y`).
    const BINS: usize = 36;
    let mut sector_min_z = [f32::INFINITY; BINS];
    let mut sector_max_z = [f32::NEG_INFINITY; BINS];
    for &p in hair_head_pts {
        let ang = p.x.atan2(-p.y).rem_euclid(TAU);
        let b = ((ang / TAU) * BINS as f32) as usize % BINS;
        sector_min_z[b] = sector_min_z[b].min(p.z);
        sector_max_z[b] = sector_max_z[b].max(p.z);
    }
    let covered = sector_max_z.iter().filter(|&&z| z > 0.48).count();
    if covered < 18 {
        return None;
    }

    let mesh = sheet(36, 14, true, |u, v| {
        let deg = u * 360.0 - 180.0; // -180..+180, 0 = front -Y
        let rad = deg.to_radians();
        let bin_ang = rad.rem_euclid(TAU);
        let b = ((bin_ang / TAU) * BINS as f32) as usize % BINS;
        let hair_lo = if sector_min_z[b].is_finite() { sector_min_z[b] } else { 0.46 };

        // Front forehead hairline stays high (`>= 0.485`) so the liner NEVER peeks onto the forehead;
        // sides/back hug gently down to `0.34` (still strictly above the actual hair hemline!).
        let front = 1.0 - rbx_smoothstep(24.0, 76.0, deg.abs());
        let target_lo = (0.35 + 0.145 * front).max(hair_lo + 0.045).min(0.515);
        let top_z = 0.567_f32;
        let a = v * FRAC_PI_2;
        let z = target_lo + (top_z - target_lo) * a.sin().powf(0.86);
        // Snug `5.5 mm` outside the exact `xrust3d` head silhouette (safely inside hair at `+12 mm`!).
        let r_base = xrust3d_head_radius(z) + 0.0055;
        let cap_close = (1.0 - rbx_smoothstep(0.92, 1.0, v)).max(0.004);
        let r = r_base * cap_close;
        // Convert head-local Z-up `(hx, hy, hz)` -> `HairAttachment` local Z-up `(hx, hy - 0.035, hz - 0.465)`.
        Vec3::new(r * rad.sin(), -r * rad.cos() - 0.035, z - 0.465)
    });
    Some(mesh)
}

/// Convert a Roblox-space mesh (Y-up, `-Z` front, `+X` character right, in studs) to a glTF 2.0
/// `.glb` aligned at `[0, 0, 0]` for the character's Roblox Attachment socket!
pub fn roblox_mesh_to_glb(
    raw_rbx: &PrimMesh,
    meta: &RobloxAccessoryMeta,
    extra_scale: f32,
    texture_png: Option<Vec<u8>>,
    out_glb: &Path,
) -> Result<()> {
    let mut mesh = raw_rbx.clone();

    // Step 1: MeshPart size normalization or SpecialMesh scale+offset
    if let Some(target_size) = meta.mesh_part_size {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in &mesh.positions {
            let v = Vec3::from(*p);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let span = (hi - lo).max(Vec3::splat(1e-5));
        let center = (lo + hi) * 0.5;
        let s = target_size / span;
        for p in &mut mesh.positions {
            let v = (Vec3::from(*p) - center) * s;
            *p = v.to_array();
        }
    } else {
        for p in &mut mesh.positions {
            p[0] = p[0] * meta.mesh_scale.x + meta.mesh_offset.x;
            p[1] = p[1] * meta.mesh_scale.y + meta.mesh_offset.y;
            p[2] = p[2] * meta.mesh_scale.z + meta.mesh_offset.z;
        }
    }

    // Step 2 & 3: Exact Roblox R6 Attachment -> `xrust3d` socket calibration!
    // Remember gltf_to_zup([gx, gy, gz]) = [gx, -gz, gy]:
    //   xrust3d Head: R = 0.275, Z in [0.0, 0.560]
    //   wardrobe HairAttachment = [0, +0.035, 0.465] -> shift (dy=-0.035, dz=+0.082) => gltf (0, +0.082, +0.035)
    //   wardrobe HatAttachment  = [0,  0.000, 0.605] -> shift (dz=-0.042)            => gltf (0, -0.042,  0.000)
    //   wardrobe FaceFront      = [0, -0.315, 0.306] -> shift (dy=+0.032, dz=-0.022) => gltf (0, -0.022, -0.032)
    let is_hair = matches!(meta.attachment_name.as_str(), "HairAttachment" | "hair");
    let is_hat = matches!(meta.attachment_name.as_str(), "HatAttachment" | "hat");
    let is_face = matches!(meta.attachment_name.as_str(), "FaceFrontAttachment" | "FaceCenterAttachment" | "face" | "head");

    let (unit, gltf_shift) = if is_hair {
        (ROBLOX_HEAD_STUD_TO_METERS, Vec3::new(0.0, 0.082, 0.035))
    } else if is_hat {
        (0.475, Vec3::new(0.0, -0.042, 0.0))
    } else if is_face {
        (0.465, Vec3::new(0.0, -0.022, -0.032))
    } else {
        (ROBLOX_STUD_TO_METERS, Vec3::ZERO)
    };

    let inv_att = meta.attachment_cframe.inverse();
    let stud_to_gltf = Mat4::from_translation(gltf_shift)
        * Mat4::from_scale(Vec3::new(-unit * extra_scale, unit * extra_scale, -unit * extra_scale));
    let xform = stud_to_gltf * inv_att;
    let nm = xform.inverse().transpose();
    for i in 0..mesh.positions.len() {
        mesh.positions[i] = xform.transform_point3(Vec3::from(mesh.positions[i])).to_array();
        if let Some(n) = mesh.normals.get_mut(i) {
            *n = nm.transform_vector3(Vec3::from(*n)).normalize_or(Vec3::Y).to_array();
        }
    }

    // Step 4 (HairAttachment only):
    //   A) Smart monotone Front-Eye Bang Lift so messy Y2K bangs frame the forehead cleanly ABOVE the eyes.
    //   B) Exact Skull Clearance Push so the peach skull never pokes through thin parts/sides.
    //   C) Snug Inner Hair-Colored Scalp Liner so open part seams show natural hair roots, never bald skin.
    let mut scalp_liner: Option<(PrimMesh, GlbMaterial)> = None;
    if is_hair && mesh.positions.len() >= 32 {
        // Convert glTF positions to head-local Z-up (`hx = gx, hy = -gz + 0.035, hz = gy + 0.465`)
        let mut head_pts: Vec<Vec3> = mesh
            .positions
            .iter()
            .map(|p| Vec3::new(p[0], -p[2] + 0.035, p[1] + 0.465))
            .collect();

        // Pass A: Inspect front-center bang tips directly over the eyes.
        let mut front_zs: Vec<f32> = head_pts
            .iter()
            .filter(|p| p.x.abs() < 0.19 && p.y < -0.22 && p.z > 0.13 && p.z < 0.49)
            .map(|p| p.z)
            .collect();
        if front_zs.len() >= 12 {
            front_zs.sort_by(f32::total_cmp);
            let p15 = front_zs[front_zs.len() * 15 / 100];
            const TARGET_BROW_Z: f32 = 0.392;
            const Z_ANCHOR: f32 = 0.595;
            if p15 < TARGET_BROW_Z {
                let k = ((TARGET_BROW_Z - p15) / (Z_ANCHOR - p15)).clamp(0.0, 0.54);
                for p in &mut head_pts {
                    if p.z < Z_ANCHOR {
                        let wx = 1.0 - rbx_smoothstep(0.11, 0.27, p.x.abs());
                        let wy = rbx_smoothstep(-0.14, -0.28, p.y);
                        let wz = rbx_smoothstep(0.08, 0.18, p.z);
                        let w = wx * wy * wz;
                        if w > 1e-4 {
                            p.z += w * (Z_ANCHOR - p.z) * k;
                            // Slight forward fluff clearance so raised bangs stay crisp above the brow.
                            p.y -= 0.012 * w * k;
                        }
                    }
                }
            }
        }

        // Pass B: Exact Skull Clearance Push (`R = 0.275, Z = 0..0.560`) so scalp skin never clips through.
        for p in &mut head_pts {
            if p.z > 0.14 && p.z < 0.590 {
                let r_xy = p.x.hypot(p.y);
                // Top crown dome clearance (`z = 0.45..0.576`)
                if p.z >= 0.44 && r_xy < 0.270 {
                    let rx_n = (r_xy / 0.286).powi(4);
                    let rz_n = ((p.z - 0.280).max(0.0) / 0.294).powi(4);
                    if rx_n + rz_n < 1.0 {
                        let z_min = 0.280 + 0.294 * (1.0 - rx_n.min(0.995)).powf(0.25);
                        if p.z < z_min {
                            p.z = z_min;
                        }
                    }
                }
                // Side / back / hairline radial clearance (`z = 0.15..0.535`)
                if p.z >= 0.15 && p.z <= 0.535 && r_xy > 0.05 {
                    let min_r = xrust3d_head_radius(p.z) + 0.012;
                    if r_xy < min_r {
                        let s = min_r / r_xy;
                        p.x *= s;
                        p.y *= s;
                    }
                }
            }
        }

        // Pass D: Exact Torso & Shoulder Collision Clearance for long hair (`z < +0.12`, where torso/arms
        // occupy `z <= 0.0`). First applies a smooth whole-lock forward/backward drape shift so curly locks
        // keep 100% of their 3D tubular roundness (never flattened!), then guarantees zero vertices remain
        // inside the torso/shirt/shoulder envelope (`|x|<=0.445, |y|<=0.256` & arms `|x|<=0.68, |y|<=0.212`).
        let mut front_clip_ys: Vec<f32> = head_pts
            .iter()
            .filter(|p| p.z < -0.02 && p.x.abs() < 0.50 && p.y < -0.04 && p.y > -0.34)
            .map(|p| p.y)
            .collect();
        let mut back_clip_ys: Vec<f32> = head_pts
            .iter()
            .filter(|p| p.z < -0.02 && p.x.abs() < 0.50 && p.y > 0.04 && p.y < 0.34)
            .map(|p| p.y)
            .collect();

        let front_shift = if front_clip_ys.len() >= 10 {
            front_clip_ys.sort_by(f32::total_cmp);
            // Measure inner (back-most) 85th percentile of front locks and shift the whole lock forward cleanly.
            let y_inner = front_clip_ys[front_clip_ys.len() * 85 / 100];
            (y_inner - (-0.264)).clamp(0.0, 0.145)
        } else {
            0.0
        };
        let back_shift = if back_clip_ys.len() >= 10 {
            back_clip_ys.sort_by(f32::total_cmp);
            // Measure inner (front-most) 15th percentile of back hair and shift the whole waterfall backward.
            let y_inner = back_clip_ys[back_clip_ys.len() * 15 / 100];
            (0.264 - y_inner).clamp(0.0, 0.145)
        } else {
            0.0
        };

        if front_shift > 0.002 || back_shift > 0.002 || head_pts.iter().any(|p| p.z < 0.02) {
            for p in &mut head_pts {
                if p.z >= 0.12 {
                    continue;
                }
                // Step D1: Smooth C1 whole-lock drape outward below the chin (`z = +0.12 -> -0.14`).
                let drop = rbx_smoothstep(0.12, -0.14, p.z);
                if front_shift > 0.002 && p.y < -0.01 {
                    let fw = rbx_smoothstep(-0.01, -0.15, p.y);
                    p.y -= front_shift * drop * fw;
                } else if back_shift > 0.002 && p.y > 0.01 {
                    let bw = rbx_smoothstep(0.01, 0.15, p.y);
                    p.y += back_shift * drop * bw;
                }

                // Step D2: Exact upper-torso + arm obstacle clearance (`z <= +0.022`) so zero hair slices
                // through the chest, back, or flat top of shoulders/arms!
                if p.z < 0.022 && p.x.abs() < 0.69 {
                    let ax = p.x.abs();
                    // Torso + loose/fitted shirt envelope (`|x|<=0.445 -> y=0.258`), blending smoothly to
                    // shoulder/arm depth (`|x| in [0.445..0.68] -> y=0.214`).
                    let body_y = if ax <= 0.415 {
                        0.258
                    } else if ax <= 0.475 {
                        let t = rbx_smoothstep(0.415, 0.475, ax);
                        0.258 + (0.214 - 0.258) * t
                    } else if ax <= 0.665 {
                        0.214
                    } else {
                        let t = rbx_smoothstep(0.665, 0.690, ax);
                        0.214 * (1.0 - t)
                    };
                    if body_y > 0.01 && p.y.abs() < body_y {
                        let dz_up = 0.024 - p.z;
                        let dy_out = body_y - p.y.abs();
                        // Near the flat shoulder top (`z > -0.10`), lift side-crossing hair smoothly ON TOP
                        // of the shoulder when lifting up is shorter than stretching across the chest/back!
                        if p.z > -0.10 && dz_up < dy_out * 0.85 {
                            p.z = 0.024;
                        } else if p.y <= 0.0 {
                            p.y = -body_y;
                        } else {
                            p.y = body_y;
                        }
                    }
                }
            }
        }

        // Write adjusted head-local Z-up positions back to glTF `(gx = hx, gy = hz - 0.465, gz = 0.035 - hy)`
        for (dst, p) in mesh.positions.iter_mut().zip(&head_pts) {
            *dst = [p.x, p.z - 0.465, 0.035 - p.y];
        }

        // Pass C: Snug hair-colored inner scalp cap for zero bald part gaps!
        if let Some(cap) = build_inner_scalp_liner(&head_pts) {
            let root_col = sample_hair_root_linear(texture_png.as_deref(), meta.color_hex.as_deref());
            let mut cap_mat = GlbMaterial::linear("hair_scalp_liner", root_col, 0.0, 0.72);
            cap_mat.double_sided = true;
            scalp_liner = Some((cap, cap_mat));
        }
    }

    let mat = if let Some(png) = texture_png {
        GlbMaterial::textured(&meta.name, png, 0.55)
    } else {
        let hex = meta.color_hex.as_deref().unwrap_or("e8e8ec");
        let mut m = GlbMaterial::matte(&meta.name, hex, 0.55);
        m.double_sided = true;
        m
    };

    let mut gb = GlbBuilder::new();
    gb.add_gltf(mesh, mat);
    if let Some((cap_zup, cap_mat)) = scalp_liner {
        gb.add_zup(&cap_zup, cap_mat);
    }
    gb.write(out_glb)
}

// ---------- Pure-Rust `.rbxmx` XML Parser ----------

#[derive(Clone, Debug)]
struct XmlNode {
    tag: String,
    attrs: HashMap<String, String>,
    text: String,
    children: Vec<XmlNode>,
}

fn mat4_from_m3_t(m3: Mat3, pos: Vec3) -> Mat4 {
    Mat4::from_cols(
        m3.x_axis.extend(0.0),
        m3.y_axis.extend(0.0),
        m3.z_axis.extend(0.0),
        pos.extend(1.0),
    )
}

impl XmlNode {
    fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.get(k).map(String::as_str)
    }
    fn child(&self, tag: &str) -> Option<&XmlNode> {
        self.children.iter().find(|c| c.tag == tag)
    }
    fn prop(&self, name: &str) -> Option<&XmlNode> {
        self.child("Properties")?
            .children
            .iter()
            .find(|c| c.attr("name") == Some(name))
    }
    fn prop_text(&self, name: &str) -> Option<String> {
        let p = self.prop(name)?;
        if let Some(u) = p.child("url") {
            let t = u.text.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        let t = p.text.trim();
        if !t.is_empty() {
            Some(t.to_string())
        } else {
            None
        }
    }
    fn prop_vec3(&self, name: &str) -> Option<Vec3> {
        let p = self.prop(name)?;
        let f = |tag: &str| p.child(tag)?.text.trim().parse::<f32>().ok();
        Some(Vec3::new(f("X")?, f("Y")?, f("Z")?))
    }
    fn prop_cframe(&self, name: &str) -> Option<Mat4> {
        let p = self.prop(name)?;
        let f = |tag: &str, d: f32| {
            p.child(tag)
                .and_then(|n| n.text.trim().parse::<f32>().ok())
                .unwrap_or(d)
        };
        let pos = Vec3::new(f("X", 0.0), f("Y", 0.0), f("Z", 0.0));
        let m3 = Mat3::from_cols(
            Vec3::new(f("R00", 1.0), f("R10", 0.0), f("R20", 0.0)),
            Vec3::new(f("R01", 0.0), f("R11", 1.0), f("R21", 0.0)),
            Vec3::new(f("R02", 0.0), f("R12", 0.0), f("R22", 1.0)),
        );
        Some(mat4_from_m3_t(m3, pos))
    }
}

fn parse_xml(input: &str) -> Result<XmlNode> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut stack: Vec<XmlNode> = vec![XmlNode {
        tag: "__root".into(),
        attrs: HashMap::new(),
        text: String::new(),
        children: Vec::new(),
    }];

    while pos < bytes.len() {
        if let Some(rel_lt) = input[pos..].find('<') {
            let text_slice = &input[pos..pos + rel_lt];
            if !text_slice.trim().is_empty() {
                if let Some(top) = stack.last_mut() {
                    top.text.push_str(&unescape_xml(text_slice));
                }
            }
            pos += rel_lt;
            if input[pos..].starts_with("<!--") {
                pos = input[pos..].find("-->").map(|i| pos + i + 3).unwrap_or(bytes.len());
                continue;
            }
            if input[pos..].starts_with("<![CDATA[") {
                if let Some(end) = input[pos + 9..].find("]]>") {
                    let cd = &input[pos + 9..pos + 9 + end];
                    if let Some(top) = stack.last_mut() {
                        top.text.push_str(cd);
                    }
                    pos = pos + 9 + end + 3;
                } else {
                    break;
                }
                continue;
            }
            if input[pos..].starts_with("<?") || input[pos..].starts_with("<!") {
                pos = input[pos..].find('>').map(|i| pos + i + 1).unwrap_or(bytes.len());
                continue;
            }
            let gt = input[pos..]
                .find('>')
                .ok_or_else(|| anyhow!("XML malformado: '<' sin '>'"))?;
            let inside = input[pos + 1..pos + gt].trim();
            pos += gt + 1;
            if inside.starts_with('/') {
                if stack.len() > 1 {
                    let finished = stack.pop().unwrap();
                    stack.last_mut().unwrap().children.push(finished);
                }
                continue;
            }
            let self_closing = inside.ends_with('/');
            let header = inside.trim_end_matches('/').trim();
            let (tag, attrs) = parse_xml_tag_header(header);
            let node = XmlNode {
                tag,
                attrs,
                text: String::new(),
                children: Vec::new(),
            };
            if self_closing {
                stack.last_mut().unwrap().children.push(node);
            } else {
                stack.push(node);
            }
        } else {
            break;
        }
    }
    while stack.len() > 1 {
        let finished = stack.pop().unwrap();
        stack.last_mut().unwrap().children.push(finished);
    }
    Ok(stack.pop().unwrap())
}

fn parse_xml_tag_header(header: &str) -> (String, HashMap<String, String>) {
    let mut attrs = HashMap::new();
    let mut chars = header.char_indices().peekable();
    let mut tag_end = header.len();
    while let Some((i, ch)) = chars.peek().copied() {
        if ch.is_whitespace() {
            tag_end = i;
            break;
        }
        chars.next();
    }
    let tag = header[..tag_end].to_string();
    let mut rest = header[tag_end..].trim();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let key = rest[..eq].trim().to_string();
        rest = rest[eq + 1..].trim_start();
        let quote = rest.chars().next().unwrap_or('"');
        if quote == '"' || quote == '\'' {
            rest = &rest[1..];
            if let Some(endq) = rest.find(quote) {
                attrs.insert(key, unescape_xml(&rest[..endq]));
                rest = rest[endq + 1..].trim_start();
            } else {
                break;
            }
        } else {
            break;
        }
    }
    (tag, attrs)
}

fn unescape_xml(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

/// Parse a Roblox `.rbxmx` XML file into a `RobloxPackage`.
pub fn parse_rbxmx(xml_text: &str) -> Result<RobloxPackage> {
    let root = parse_xml(xml_text)?;
    let mut pkg = RobloxPackage::default();
    walk_rbxmx_item(&root, &mut pkg);
    Ok(pkg)
}

fn walk_rbxmx_item(node: &XmlNode, pkg: &mut RobloxPackage) {
    if node.tag == "Item" {
        match node.attr("class").unwrap_or("") {
            "Shirt" => {
                if let Some(t) = node.prop_text("ShirtTemplate") {
                    pkg.shirt_id = Some(t);
                    pkg.shirt_name = node.prop_text("Name");
                }
            }
            "Pants" => {
                if let Some(t) = node.prop_text("PantsTemplate") {
                    pkg.pants_id = Some(t);
                    pkg.pants_name = node.prop_text("Name");
                }
            }
            "ShirtGraphic" => {
                if let Some(t) = node.prop_text("Graphic") {
                    pkg.tshirt_id = Some(t);
                }
            }
            "BodyColors" => {
                for (rbx_key, our_key) in [
                    ("HeadColor3", "head"),
                    ("TorsoColor3", "torso"),
                    ("RightArmColor3", "armL"),
                    ("LeftArmColor3", "armR"),
                    ("RightLegColor3", "legL"),
                    ("LeftLegColor3", "legR"),
                ] {
                    if let Some(hex) = parse_rbxmx_color(node, rbx_key) {
                        pkg.body_colors.insert(our_key.into(), hex);
                    }
                }
                for (bc_key, our_key) in [
                    ("HeadColor", "head"),
                    ("TorsoColor", "torso"),
                    ("RightArmColor", "armL"),
                    ("LeftArmColor", "armR"),
                    ("RightLegColor", "legL"),
                    ("LeftLegColor", "legR"),
                ] {
                    if !pkg.body_colors.contains_key(our_key) {
                        if let Some(id) = node.prop_text(bc_key).and_then(|s| s.parse::<u32>().ok()) {
                            if let Some(hex) = brick_color_hex(id) {
                                pkg.body_colors.insert(our_key.into(), hex.into());
                            }
                        }
                    }
                }
            }
            "Accessory" | "Hat" => {
                if let Some(acc) = extract_rbxmx_accessory(node) {
                    pkg.accessories.push(acc);
                    return;
                }
            }
            _ => {}
        }
    }
    for c in &node.children {
        walk_rbxmx_item(c, pkg);
    }
}

fn parse_rbxmx_color(node: &XmlNode, prop_name: &str) -> Option<String> {
    let p = node.prop(prop_name)?;
    if p.tag == "Color3uint8" {
        let u = p.text.trim().parse::<u32>().ok()?;
        return Some(format!("{:06x}", u & 0x00ff_ffff));
    }
    if p.tag == "Color3" {
        let r = (p.child("R")?.text.trim().parse::<f32>().ok()?.clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (p.child("G")?.text.trim().parse::<f32>().ok()?.clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (p.child("B")?.text.trim().parse::<f32>().ok()?.clamp(0.0, 1.0) * 255.0).round() as u8;
        return Some(format!("{r:02x}{g:02x}{b:02x}"));
    }
    None
}

fn extract_rbxmx_accessory(acc_node: &XmlNode) -> Option<RobloxAccessoryMeta> {
    let mut meta = RobloxAccessoryMeta::default();
    if let Some(n) = acc_node.prop_text("Name") {
        meta.name = n;
    }
    // Find Handle child (Part or MeshPart)
    let handle = acc_node.children.iter().find(|c| {
        c.tag == "Item"
            && matches!(c.attr("class"), Some("Part" | "MeshPart" | "UnionOperation"))
            && c.prop_text("Name").as_deref() == Some("Handle")
    }).or_else(|| {
        acc_node.children.iter().find(|c| {
            c.tag == "Item" && matches!(c.attr("class"), Some("Part" | "MeshPart"))
        })
    })?;

    if handle.attr("class") == Some("MeshPart") {
        meta.mesh_ref = handle.prop_text("MeshId").or_else(|| handle.prop_text("MeshID"));
        meta.texture_ref = handle.prop_text("TextureID").or_else(|| handle.prop_text("TextureId"));
        meta.mesh_part_size = handle.prop_vec3("size").or_else(|| handle.prop_vec3("Size"));
    }
    if let Some(c) = parse_rbxmx_color(handle, "Color3uint8").or_else(|| parse_rbxmx_color(handle, "Color")) {
        meta.color_hex = Some(c);
    }

    // Legacy Hat.AttachmentPos / Right / Up / Forward fallback
    if acc_node.attr("class") == Some("Hat") {
        meta.attachment_name = "HatAttachment".into();
        if let Some(pos) = acc_node.prop_vec3("AttachmentPos") {
            let right = acc_node.prop_vec3("AttachmentRight").unwrap_or(Vec3::X);
            let up = acc_node.prop_vec3("AttachmentUp").unwrap_or(Vec3::Y);
            let fwd = acc_node.prop_vec3("AttachmentForward").unwrap_or(Vec3::NEG_Z);
            // Roblox CFrame columns are (Right, Up, -Forward)
            meta.attachment_cframe = mat4_from_m3_t(Mat3::from_cols(right, up, -fwd), pos);
        }
    }

    for child in &handle.children {
        if child.tag != "Item" {
            continue;
        }
        match child.attr("class").unwrap_or("") {
            "Attachment" => {
                if let Some(aname) = child.prop_text("Name") {
                    meta.attachment_name = aname;
                }
                if let Some(cf) = child.prop_cframe("CFrame") {
                    meta.attachment_cframe = cf;
                }
            }
            "SpecialMesh" | "FileMesh" => {
                if let Some(m) = child.prop_text("MeshId") {
                    meta.mesh_ref = Some(m);
                }
                if let Some(t) = child.prop_text("TextureId") {
                    meta.texture_ref = Some(t);
                }
                if let Some(s) = child.prop_vec3("Scale") {
                    meta.mesh_scale = s;
                }
                if let Some(o) = child.prop_vec3("Offset") {
                    meta.mesh_offset = o;
                }
            }
            _ => {}
        }
    }
    Some(meta)
}

// ---------- Pure-Rust `.rbxm` Binary Model Parser (Uncompressed & LZ4) ----------

/// Pure-Rust LZ4 raw block decompressor (used by Roblox `.rbxm` chunks).
pub fn lz4_decompress_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut dst = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    while i < src.len() {
        let token = src[i];
        i += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                ensure!(i < src.len(), "LZ4 literal length truncado");
                let add = src[i] as usize;
                i += 1;
                lit_len += add;
                if add != 255 {
                    break;
                }
            }
        }
        ensure!(i + lit_len <= src.len(), "LZ4 literals fuera de rango");
        dst.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;
        if i >= src.len() {
            break;
        }
        ensure!(i + 2 <= src.len(), "LZ4 offset truncado");
        let offset = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        ensure!(offset > 0 && offset <= dst.len(), "LZ4 offset inválido: {offset}");
        let mut match_len = (token & 0x0f) as usize + 4;
        if (token & 0x0f) == 15 {
            loop {
                ensure!(i < src.len(), "LZ4 match length truncado");
                let add = src[i] as usize;
                i += 1;
                match_len += add;
                if add != 255 {
                    break;
                }
            }
        }
        for _ in 0..match_len {
            let b = dst[dst.len() - offset];
            dst.push(b);
        }
    }
    Ok(dst)
}

fn unzigzag_i32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

fn read_rbx_interleaved_i32(b: &[u8], count: usize) -> Result<Vec<i32>> {
    ensure!(b.len() >= count * 4, "Array interleaved i32 truncado");
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let u = u32::from_be_bytes([b[i], b[count + i], b[2 * count + i], b[3 * count + i]]);
        out.push(unzigzag_i32(u));
    }
    Ok(out)
}

fn read_rbx_interleaved_f32(b: &[u8], count: usize) -> Result<Vec<f32>> {
    ensure!(b.len() >= count * 4, "Array interleaved f32 truncado");
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let rot = u32::from_be_bytes([b[i], b[count + i], b[2 * count + i], b[3 * count + i]]);
        // Roblox rotates f32 sign bit to LSB before interleaving.
        let bits = rot.rotate_right(1);
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

fn read_rbx_referents(b: &[u8], count: usize) -> Result<Vec<i32>> {
    let mut vals = read_rbx_interleaved_i32(b, count)?;
    let mut acc = 0i32;
    for v in &mut vals {
        acc = acc.wrapping_add(*v);
        *v = acc;
    }
    Ok(vals)
}

/// Parse a Roblox `.rbxm` binary model into a `RobloxPackage`.
pub fn parse_rbxm(bytes: &[u8]) -> Result<RobloxPackage> {
    ensure!(
        bytes.len() >= 32 && bytes.starts_with(b"<roblox!"),
        "Archivo .rbxm inválido (falta firma '<roblox!')"
    );
    let mut pos = 32usize;
    let mut classes: HashMap<i32, (String, Vec<i32>)> = HashMap::new();
    let mut str_props: HashMap<(i32, String), String> = HashMap::new();
    let mut vec3_props: HashMap<(i32, String), Vec3> = HashMap::new();
    let mut cframe_props: HashMap<(i32, String), Mat4> = HashMap::new();
    let mut parents: HashMap<i32, i32> = HashMap::new();

    while pos + 16 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let comp_len = read_u32(bytes, pos + 4)? as usize;
        let uncomp_len = read_u32(bytes, pos + 8)? as usize;
        pos += 16;
        if tag == b"END\0" {
            break;
        }
        let chunk_raw = if comp_len == 0 {
            ensure!(pos + uncomp_len <= bytes.len(), "Chunk .rbxm sin comprimir truncado");
            let slice = &bytes[pos..pos + uncomp_len];
            pos += uncomp_len;
            slice.to_vec()
        } else {
            ensure!(pos + comp_len <= bytes.len(), "Chunk .rbxm comprimido truncado");
            let slice = &bytes[pos..pos + comp_len];
            pos += comp_len;
            if slice.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
                bail!(
                    "Este archivo .rbxm usa compresión Zstd. En Roblox Studio guárdalo como '.rbxmx' (XML) o usa scripts/roblox_export.lua."
                );
            }
            lz4_decompress_block(slice, uncomp_len)?
        };

        if tag == b"INST" {
            let class_id = read_i32(&chunk_raw, 0)?;
            let name_len = read_u32(&chunk_raw, 4)? as usize;
            let class_name = std::str::from_utf8(chunk_raw.get(8..8 + name_len).unwrap_or(b""))
                .unwrap_or("")
                .to_string();
            let o = 8 + name_len + 1; // +1 for object format flag
            let inst_count = read_u32(&chunk_raw, o)? as usize;
            let refs = read_rbx_referents(&chunk_raw[o + 4..], inst_count)?;
            classes.insert(class_id, (class_name, refs));
        } else if tag == b"PROP" {
            let class_id = read_i32(&chunk_raw, 0)?;
            let prop_len = read_u32(&chunk_raw, 4)? as usize;
            let prop_name = std::str::from_utf8(chunk_raw.get(8..8 + prop_len).unwrap_or(b""))
                .unwrap_or("")
                .to_string();
            let Some((_, refs)) = classes.get(&class_id) else { continue };
            let count = refs.len();
            let type_off = 8 + prop_len;
            let Some(&type_id) = chunk_raw.get(type_off) else { continue };
            let data = &chunk_raw[type_off + 1..];
            match type_id {
                0x01 => {
                    // String / Content
                    let mut p = 0usize;
                    for &r in refs {
                        if p + 4 > data.len() { break; }
                        let sl = read_u32(data, p)? as usize;
                        p += 4;
                        if p + sl > data.len() { break; }
                        let s = String::from_utf8_lossy(&data[p..p + sl]).into_owned();
                        p += sl;
                        str_props.insert((r, prop_name.clone()), s);
                    }
                }
                0x0E => {
                    // Vector3 (interleaved X, then Y, then Z)
                    if data.len() >= count * 12 {
                        let xs = read_rbx_interleaved_f32(&data[0..count * 4], count)?;
                        let ys = read_rbx_interleaved_f32(&data[count * 4..count * 8], count)?;
                        let zs = read_rbx_interleaved_f32(&data[count * 8..count * 12], count)?;
                        for (i, &r) in refs.iter().enumerate() {
                            vec3_props.insert((r, prop_name.clone()), Vec3::new(xs[i], ys[i], zs[i]));
                        }
                    }
                }
                0x10 => {
                    // CFrame: per-instance rotation (1 byte orient id; if 0 -> 9 raw f32), then interleaved XYZ pos
                    let mut rots = Vec::with_capacity(count);
                    let mut p = 0usize;
                    let mut ok = true;
                    for _ in 0..count {
                        let Some(&oid) = data.get(p) else { ok = false; break; };
                        p += 1;
                        if oid == 0 {
                            if p + 36 > data.len() { ok = false; break; }
                            let mut f = [0.0f32; 9];
                            for k in 0..9 {
                                f[k] = read_f32(data, p + k * 4)?;
                            }
                            p += 36;
                            rots.push(Mat3::from_cols(
                                Vec3::new(f[0], f[3], f[6]),
                                Vec3::new(f[1], f[4], f[7]),
                                Vec3::new(f[2], f[5], f[8]),
                            ));
                        } else {
                            rots.push(rbx_orient_id_mat3(oid));
                        }
                    }
                    if ok && data.len() >= p + count * 12 {
                        let xs = read_rbx_interleaved_f32(&data[p..p + count * 4], count)?;
                        let ys = read_rbx_interleaved_f32(&data[p + count * 4..p + count * 8], count)?;
                        let zs = read_rbx_interleaved_f32(&data[p + count * 8..p + count * 12], count)?;
                        for (i, &r) in refs.iter().enumerate() {
                            cframe_props.insert(
                                (r, prop_name.clone()),
                                mat4_from_m3_t(rots[i], Vec3::new(xs[i], ys[i], zs[i])),
                            );
                        }
                    }
                }
                _ => {}
            }
        } else if tag == b"PRNT" {
            let count = read_u32(&chunk_raw, 1)? as usize;
            let children = read_rbx_referents(&chunk_raw[5..5 + count * 4], count)?;
            let pars = read_rbx_referents(&chunk_raw[5 + count * 4..5 + count * 8], count)?;
            for (c, p) in children.into_iter().zip(pars) {
                parents.insert(c, p);
            }
        }
    }

    let mut pkg = RobloxPackage::default();
    let mut ref_class: HashMap<i32, &str> = HashMap::new();
    for (cname, refs) in classes.values() {
        for &r in refs {
            ref_class.insert(r, cname.as_str());
        }
    }
    let children_of = |pid: i32| -> Vec<i32> {
        parents.iter().filter_map(|(&c, &p)| (p == pid).then_some(c)).collect()
    };

    for (&r, &cls) in &ref_class {
        match cls {
            "Shirt" => {
                if let Some(s) = str_props.get(&(r, "ShirtTemplate".into())) {
                    pkg.shirt_id = Some(s.clone());
                    pkg.shirt_name = str_props.get(&(r, "Name".into())).cloned();
                }
            }
            "Pants" => {
                if let Some(s) = str_props.get(&(r, "PantsTemplate".into())) {
                    pkg.pants_id = Some(s.clone());
                    pkg.pants_name = str_props.get(&(r, "Name".into())).cloned();
                }
            }
            "ShirtGraphic" => {
                if let Some(s) = str_props.get(&(r, "Graphic".into())) {
                    pkg.tshirt_id = Some(s.clone());
                }
            }
            "Accessory" | "Hat" => {
                let mut meta = RobloxAccessoryMeta::default();
                if let Some(n) = str_props.get(&(r, "Name".into())) {
                    meta.name = n.clone();
                }
                if let Some(cf) = cframe_props.get(&(r, "AttachmentPoint".into())) {
                    meta.attachment_cframe = *cf;
                }
                for h in children_of(r) {
                    let hcls = ref_class.get(&h).copied().unwrap_or("");
                    if !matches!(hcls, "Part" | "MeshPart") {
                        continue;
                    }
                    if hcls == "MeshPart" {
                        meta.mesh_ref = str_props.get(&(h, "MeshId".into())).cloned();
                        meta.texture_ref = str_props.get(&(h, "TextureID".into())).cloned();
                        meta.mesh_part_size = vec3_props.get(&(h, "size".into())).copied();
                    }
                    for gc in children_of(h) {
                        match ref_class.get(&gc).copied().unwrap_or("") {
                            "Attachment" => {
                                if let Some(an) = str_props.get(&(gc, "Name".into())) {
                                    meta.attachment_name = an.clone();
                                }
                                if let Some(cf) = cframe_props.get(&(gc, "CFrame".into())) {
                                    meta.attachment_cframe = *cf;
                                }
                            }
                            "SpecialMesh" | "FileMesh" => {
                                if let Some(m) = str_props.get(&(gc, "MeshId".into())) {
                                    meta.mesh_ref = Some(m.clone());
                                }
                                if let Some(t) = str_props.get(&(gc, "TextureId".into())) {
                                    meta.texture_ref = Some(t.clone());
                                }
                                if let Some(sc) = vec3_props.get(&(gc, "Scale".into())) {
                                    meta.mesh_scale = *sc;
                                }
                                if let Some(of) = vec3_props.get(&(gc, "Offset".into())) {
                                    meta.mesh_offset = *of;
                                }
                            }
                            _ => {}
                        }
                    }
                    break;
                }
                pkg.accessories.push(meta);
            }
            _ => {}
        }
    }
    Ok(pkg)
}

/// Official Roblox `.rbxm` CFrame special orientation ID (1..=36 -> 24 right-handed axis rotations).
fn rbx_orient_id_mat3(oid: u8) -> Mat3 {
    let normal = |n: u8| -> Vec3 {
        match n {
            0 => Vec3::X,
            1 => Vec3::Y,
            2 => Vec3::Z,
            3 => Vec3::NEG_X,
            4 => Vec3::NEG_Y,
            5 => Vec3::NEG_Z,
            _ => Vec3::X,
        }
    };
    let idx = oid.saturating_sub(1);
    let r = normal(idx / 6);
    let u = normal(idx % 6);
    let b = r.cross(u);
    if b.length_squared() < 0.5 {
        Mat3::IDENTITY
    } else {
        Mat3::from_cols(r, u, b)
    }
}

/// Download a Roblox asset by numeric ID via official `assetdelivery.roblox.com` using system `curl`.
/// Uses `ROBLOX_COOKIE` env var ONLY if the user explicitly set it; never bypasses auth.
pub fn download_roblox_asset(asset_id: u64, dest: &Path) -> Result<PathBuf> {
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p)?;
    }
    let url = format!("https://assetdelivery.roblox.com/v1/asset/?id={asset_id}");
    let mut cmd = Command::new("curl");
    cmd.args(["-sSL", "--compressed", "-f", "--max-time", "25", "-o"])
        .arg(dest)
        .arg(&url);
    if let Ok(cookie) = std::env::var("ROBLOX_COOKIE") {
        let c = cookie.trim();
        if !c.is_empty() {
            cmd.arg("-H").arg(format!("Cookie: .ROBLOSECURITY={c}"));
        }
    }
    let out = cmd.output().context("No se pudo ejecutar curl para descargar desde Roblox")?;
    if !out.status.success() {
        let _ = std::fs::remove_file(dest);
        bail!(
            "Roblox pidió sesión o denegó la descarga del asset {asset_id} ({}). \
             Solución oficial: abre el objeto en Roblox Studio, guárdalo como .rbxmx (Save to File...) \
             o usa `scripts/roblox_export.lua`, e instálalo con `xrust3d ropero instalar <archivo.rbxmx>`.",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(dest.to_path_buf())
}

/// Common Roblox BrickColor IDs -> sRGB hex.
pub fn brick_color_hex(id: u32) -> Option<&'static str> {
    Some(match id {
        1 => "f2f3f3",    // White
        5 => "d7c59a",    // Brick yellow
        18 => "cc8e69",   // Nougat
        21 => "c4281c",   // Bright red
        23 => "0d69ac",   // Bright blue
        24 => "f5cd30",   // Bright yellow
        26 => "1b2a35",   // Black
        28 => "287f47",   // Dark green
        102 => "6e99ca",  // Medium blue
        106 => "da8541",  // Bright orange
        119 => "a4bd47",  // Br. yellowish green
        125 => "eab892",  // Light orange (classic light skin)
        135 => "74869d",  // Sand blue
        141 => "27462d",  // Earth green
        192 => "694028",  // Reddish brown
        194 => "a3a2a5",  // Medium stone grey
        199 => "635f62",  // Dark stone grey
        217 => "7c5c46",  // Brown
        226 => "fdea8d",  // Cool yellow
        353 => "e29b40",  // Bright yellow-orange
        1001 => "f8f8f8", // Institutional white
        1003 => "111111", // Really black
        1030 => "ffcc99", // Pastel brown / peach skin
        _ => return None,
    })
}
