use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// Convert sRGB hex color (`"ff9355"` or `"#ff9355"`) to linear RGBA `[f32; 4]`.
pub fn hex_linear(code: &str) -> [f32; 4] {
    let s = code.trim().trim_start_matches('#');
    let parse_byte = |i: usize| -> f32 {
        u8::from_str_radix(s.get(i..i + 2).unwrap_or("ff"), 16).unwrap_or(255) as f32 / 255.0
    };
    let to_lin = |c: f32| -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    [to_lin(parse_byte(0)), to_lin(parse_byte(2)), to_lin(parse_byte(4)), 1.0]
}

/// Procedural world-space PBR surface shader IDs evaluated natively in `shader.wgsl`.
pub mod surface {
    pub const PLAIN: u32 = 0;
    pub const COBBLE: u32 = 1;
    pub const STONE: u32 = 2;
    pub const STUCCO: u32 = 3;
    pub const WOOD: u32 = 4;
    pub const SHINGLES: u32 = 5;
    pub const WATER: u32 = 6;
    pub const CLOTH: u32 = 7;
    pub const HAIR: u32 = 8;
    pub const SKIN: u32 = 9;
    pub const SNOW: u32 = 10;
    pub const FOLIAGE: u32 = 11;
    pub const FIRE: u32 = 12;
    pub const GLASS: u32 = 13;
    pub const TILE: u32 = 14;
    /// Moon or planet lit by its own raking sun.
    pub const CELESTIAL: u32 = 15;
    pub const TURF: u32 = 16;
    pub const DIRT: u32 = 17;
    pub const KNIT: u32 = 18;
    pub const LEAVES: u32 = 19;
    /// One blade of grass: `uv.x` tells blades apart, `uv.y` climbs from the root to the tip.
    pub const BLADE: u32 = 20;
    pub const BARK: u32 = 21;
    /// Crayon line and crayon filling (`drawing.rs`). `uv.x` is the moment each point is drawn; the detail
    /// scale carries the height of the drawing, the wetness its tremble and the clearcoat its brightness.
    pub const WAX_LINE: u32 = 22;
    pub const WAX_FILL: u32 = 23;
}

#[derive(Clone, Debug)]
pub struct MaterialSpec {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4], // rgb = linear color * glow, w = glow
    pub roughness: f32,
    pub metallic: f32,
    pub texture: Option<String>,
    /// Linear OpenGL tangent-space normal map (`Rgba8Unorm`).
    pub normal_tex: Option<String>,
    /// Linear glTF Occlusion/Roughness/Metallic map (`.r` = AO, `.g` = roughness, `.b` = metallic).
    pub orm_tex: Option<String>,
    /// sRGB emissive texture multiplied by `emissive.rgb`.
    pub emissive_tex: Option<String>,
    pub normal_scale: f32,
    /// Alpha-test cutoff (`0.0` = disabled; `> 0.0` = masked foliage/cutout in opaque + shadow passes).
    pub alpha_cutoff: f32,
    /// True alpha-blended transparent pass (glass, water, mist).
    pub is_transparent: bool,
    pub is_decal: bool,
    pub surface: u32,
    pub detail_scale: f32,
    pub wetness: f32,
    pub clearcoat: f32,
    /// Shaded with sky reflections and deeper shadows: only for models that bring their own PBR maps.
    pub realistic: bool,
    /// Share of the surface turned into a crayon drawing.
    pub sketch: f32,
    /// Share of a drawing already drawn.
    pub reveal: f32,
    /// Belongs to a character, which the style of a shot may leave out or pick.
    pub cast: bool,
    /// Hat, cap or beanie: it may jump off the head.
    pub hat: bool,
}

impl MaterialSpec {
    pub fn solid(hex: &str, metallic: f32, roughness: f32) -> Self {
        Self {
            base_color: hex_linear(hex),
            emissive: [0.0; 4],
            roughness,
            metallic,
            texture: None,
            normal_tex: None,
            orm_tex: None,
            emissive_tex: None,
            normal_scale: 1.0,
            alpha_cutoff: 0.0,
            is_transparent: false,
            is_decal: false,
            surface: surface::PLAIN,
            detail_scale: 1.0,
            wetness: 0.0,
            clearcoat: if roughness < 0.28 { 0.45 } else { 0.0 },
            realistic: false,
            sketch: 0.0,
            reveal: 1.0,
            cast: false,
            hat: false,
        }
    }

    pub fn worn_as_hat(mut self) -> Self {
        self.hat = true;
        self
    }

    /// Glowing things cast no shadow. An emissive map lights only part of the model, which stays solid.
    pub fn casts_shadow(&self) -> bool {
        if self.surface == surface::WAX_LINE || self.surface == surface::WAX_FILL {
            return false;
        }
        if self.emissive_tex.is_some() && self.surface != surface::CELESTIAL {
            return true;
        }
        self.emissive[3] <= if self.realistic { 0.25 } else { 0.45 }
    }

    pub fn with_surface(mut self, surface_id: u32, detail_scale: f32, wetness: f32) -> Self {
        self.surface = surface_id;
        self.detail_scale = detail_scale;
        self.wetness = wetness;
        self
    }

    pub fn with_clearcoat(mut self, clearcoat: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self
    }

    pub fn cobble(hex: &str, wetness: f32) -> Self {
        let rough = (0.58 - wetness * 0.44).clamp(0.12, 0.72);
        Self::solid(hex, 0.02, rough)
            .with_surface(surface::COBBLE, 1.45, wetness)
            .with_clearcoat(wetness * 0.92)
    }

    pub fn stone(hex: &str) -> Self {
        Self::solid(hex, 0.02, 0.72).with_surface(surface::STONE, 1.35, 0.0)
    }

    pub fn stucco(hex: &str) -> Self {
        Self::solid(hex, 0.01, 0.76).with_surface(surface::STUCCO, 1.8, 0.0)
    }

    pub fn wood(hex: &str) -> Self {
        Self::solid(hex, 0.03, 0.54)
            .with_surface(surface::WOOD, 1.6, 0.0)
            .with_clearcoat(0.18)
    }

    pub fn shingles(hex: &str) -> Self {
        Self::solid(hex, 0.05, 0.46)
            .with_surface(surface::SHINGLES, 2.2, 0.0)
            .with_clearcoat(0.28)
    }

    pub fn water(hex: &str) -> Self {
        Self::solid(hex, 0.06, 0.10)
            .with_surface(surface::WATER, 1.15, 1.0)
            .with_clearcoat(1.0)
    }

    pub fn glass(hex: &str) -> Self {
        Self::solid(hex, 0.04, 0.08)
            .with_surface(surface::GLASS, 1.0, 0.92)
            .with_clearcoat(1.0)
    }

    pub fn tile(hex: &str) -> Self {
        Self::solid(hex, 0.02, 0.34)
            .with_surface(surface::TILE, 0.62, 0.0)
            .with_clearcoat(0.32)
    }

    pub fn cloth(hex: &str) -> Self {
        Self::solid(hex, 0.01, 0.74).with_surface(surface::CLOTH, 3.2, 0.0)
    }

    pub fn hair(hex: &str) -> Self {
        Self::solid(hex, 0.03, 0.48).with_surface(surface::HAIR, 2.4, 0.0)
    }

    pub fn skin(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.54).with_surface(surface::SKIN, 1.0, 0.0)
    }

    pub fn snow(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.50).with_surface(surface::SNOW, 2.2, 0.18)
    }

    pub fn foliage(hex: &str) -> Self {
        Self::solid(hex, 0.01, 0.70).with_surface(surface::FOLIAGE, 2.4, 0.0)
    }

    pub fn turf(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.88).with_surface(surface::TURF, 1.0, 0.0)
    }

    pub fn dirt(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.90).with_surface(surface::DIRT, 1.0, 0.0)
    }

    pub fn knit(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.86).with_surface(surface::KNIT, 1.0, 0.0)
    }

    pub fn leaves(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.80).with_surface(surface::LEAVES, 1.0, 0.0)
    }

    pub fn bark(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.84).with_surface(surface::BARK, 1.0, 0.0)
    }

    pub fn blade(hex: &str) -> Self {
        Self::solid(hex, 0.0, 0.78).with_surface(surface::BLADE, 1.0, 0.0)
    }

    pub fn emissive(hex: &str, metallic: f32, roughness: f32, glow: f32) -> Self {
        let c = hex_linear(hex);
        let mut s = Self::solid(hex, metallic, roughness);
        s.emissive = [c[0] * glow, c[1] * glow, c[2] * glow, glow];
        s.clearcoat = 0.0;
        s
    }

    pub fn ropa2d(tex_key: &str) -> Self {
        let mut s = Self::solid("ffffff", 0.0, 0.72);
        s.texture = Some(tex_key.to_string());
        s.surface = surface::CLOTH;
        s.detail_scale = 3.0;
        s
    }

    pub fn face_decal(tex_key: &str) -> Self {
        let mut s = Self::solid("ffffff", 0.0, 0.50);
        s.texture = Some(tex_key.to_string());
        s.is_decal = true;
        s.surface = surface::SKIN;
        s
    }

    pub fn textured(hex: &str, tex_key: &str, metallic: f32, roughness: f32) -> Self {
        let mut s = Self::solid(hex, metallic, roughness);
        s.texture = Some(tex_key.to_string());
        s.clearcoat = 0.0;
        s
    }
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct MatBindKey {
    albedo: Option<String>,
    normal: Option<String>,
    orm: Option<String>,
    emissive: Option<String>,
    repeat: bool,
}

pub struct TextureCache {
    views: HashMap<String, (wgpu::TextureView, bool)>,
    pub bind_groups: HashMap<String, wgpu::BindGroup>,
    mat_bind_groups: HashMap<MatBindKey, wgpu::BindGroup>,
    pub default_white: wgpu::BindGroup,
    default_white_view: wgpu::TextureView,
    default_normal_view: wgpu::TextureView,
    default_orm_view: wgpu::TextureView,
    layout: wgpu::BindGroupLayout,
    sampler_clamp: wgpu::Sampler,
    sampler_repeat: wgpu::Sampler,
}

impl TextureCache {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, layout: wgpu::BindGroupLayout) -> Self {
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pbr_sampler_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pbr_sampler_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let default_white_view = create_texture_view(device, queue, "default_white", 1, 1, &[255, 255, 255, 255], true, false);
        let default_normal_view = create_texture_view(device, queue, "default_normal", 1, 1, &[128, 128, 255, 255], false, false);
        let default_orm_view = create_texture_view(device, queue, "default_orm", 1, 1, &[255, 255, 255, 255], false, false);

        let default_white = make_pbr_bind_group(
            device,
            &layout,
            &sampler_clamp,
            "default_white_pbr",
            &default_white_view,
            &default_normal_view,
            &default_orm_view,
            &default_white_view,
        );

        Self {
            views: HashMap::new(),
            bind_groups: HashMap::new(),
            mat_bind_groups: HashMap::new(),
            default_white,
            default_white_view,
            default_normal_view,
            default_orm_view,
            layout,
            sampler_clamp,
            sampler_repeat,
        }
    }

    pub fn load_if_missing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &str,
        path: &Path,
        repeat: bool,
    ) -> Result<()> {
        if self.views.contains_key(key) {
            return Ok(());
        }
        let img = image::open(path)
            .with_context(|| format!("No se pudo cargar textura {}", path.display()))?
            .to_rgba8();
        let (w, h) = img.dimensions();
        self.upload_rgba_typed(device, queue, key, w, h, img.as_raw(), repeat, true);
        Ok(())
    }

    pub fn upload_rgba_if_missing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &str,
        w: u32,
        h: u32,
        rgba: &[u8],
        repeat: bool,
    ) {
        self.upload_rgba_typed(device, queue, key, w, h, rgba, repeat, true);
    }

    /// Upload an sRGB (`srgb = true`) or linear (`srgb = false`, for normal/ORM maps) texture.
    pub fn upload_rgba_typed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &str,
        w: u32,
        h: u32,
        rgba: &[u8],
        repeat: bool,
        srgb: bool,
    ) {
        if self.views.contains_key(key) {
            return;
        }
        let mips = key.starts_with("glb:") || key.contains(":isco4");
        let view = create_texture_view(device, queue, key, w, h, rgba, srgb, mips);
        let sampler = if repeat { &self.sampler_repeat } else { &self.sampler_clamp };
        let bg = make_pbr_bind_group(
            device,
            &self.layout,
            sampler,
            key,
            &view,
            &self.default_normal_view,
            &self.default_orm_view,
            &self.default_white_view,
        );
        self.views.insert(key.to_string(), (view, repeat));
        self.bind_groups.insert(key.to_string(), bg);
    }

    /// Ensure a composite 4-map PBR bind group exists for `mat` (call before drawing).
    pub fn ensure_material(&mut self, device: &wgpu::Device, mat: &MaterialSpec) {
        if mat.normal_tex.is_none() && mat.orm_tex.is_none() && mat.emissive_tex.is_none() {
            return;
        }
        let repeat = mat
            .texture
            .as_deref()
            .or(mat.normal_tex.as_deref())
            .or(mat.orm_tex.as_deref())
            .or(mat.emissive_tex.as_deref())
            .and_then(|k| self.views.get(k))
            .map_or(true, |(_, r)| *r);
        let key = MatBindKey {
            albedo: mat.texture.clone(),
            normal: mat.normal_tex.clone(),
            orm: mat.orm_tex.clone(),
            emissive: mat.emissive_tex.clone(),
            repeat,
        };
        if self.mat_bind_groups.contains_key(&key) {
            return;
        }
        let av = key.albedo.as_deref().and_then(|k| self.views.get(k)).map_or(&self.default_white_view, |(v, _)| v);
        let nv = key.normal.as_deref().and_then(|k| self.views.get(k)).map_or(&self.default_normal_view, |(v, _)| v);
        let ov = key.orm.as_deref().and_then(|k| self.views.get(k)).map_or(&self.default_orm_view, |(v, _)| v);
        let ev = key.emissive.as_deref().and_then(|k| self.views.get(k)).map_or(&self.default_white_view, |(v, _)| v);
        let sampler = if repeat { &self.sampler_repeat } else { &self.sampler_clamp };
        let bg = make_pbr_bind_group(device, &self.layout, sampler, "pbr_mat_bg", av, nv, ov, ev);
        self.mat_bind_groups.insert(key, bg);
    }

    pub fn get(&self, key: Option<&str>) -> &wgpu::BindGroup {
        key.and_then(|k| self.bind_groups.get(k))
            .unwrap_or(&self.default_white)
    }

    pub fn get_material(&self, mat: &MaterialSpec) -> &wgpu::BindGroup {
        if mat.normal_tex.is_none() && mat.orm_tex.is_none() && mat.emissive_tex.is_none() {
            return self.get(mat.texture.as_deref());
        }
        let repeat = mat
            .texture
            .as_deref()
            .or(mat.normal_tex.as_deref())
            .or(mat.orm_tex.as_deref())
            .or(mat.emissive_tex.as_deref())
            .and_then(|k| self.views.get(k))
            .map_or(true, |(_, r)| *r);
        let key = MatBindKey {
            albedo: mat.texture.clone(),
            normal: mat.normal_tex.clone(),
            orm: mat.orm_tex.clone(),
            emissive: mat.emissive_tex.clone(),
            repeat,
        };
        self.mat_bind_groups
            .get(&key)
            .unwrap_or_else(|| self.get(mat.texture.as_deref()))
    }
}

#[allow(clippy::too_many_arguments)]
fn make_pbr_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    orm: &wgpu::TextureView,
    emissive: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(orm) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(emissive) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
    srgb: bool,
    gen_mips: bool,
) -> wgpu::TextureView {
    let levels = if gen_mips { w.min(h).ilog2().max(1) } else { 1 };
    let format = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let (mut lw, mut lh, mut px) = (w, h, Vec::new());
    for level in 1..levels {
        px = if srgb {
            halve_alpha_weighted(if level == 1 { rgba } else { &px }, lw, lh)
        } else {
            halve_linear(if level == 1 { rgba } else { &px }, lw, lh)
        };
        (lw, lh) = ((lw / 2).max(1), (lh / 2).max(1));
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &px,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
            wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
        );
    }
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Next mipmap level for sRGB albedo/cutout textures: alpha-weighted colour preserves sharp edges.
fn halve_alpha_weighted(src: &[u8], w: u32, h: u32) -> Vec<u8> {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let at = |x: u32, y: u32, c: u32| src[((y.min(h - 1) * w + x.min(w - 1)) * 4 + c) as usize] as u32;
    let mut out = Vec::with_capacity((nw * nh * 4) as usize);
    for y in 0..nh {
        for x in 0..nw {
            let four = [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)];
            let a: u32 = four.iter().map(|&(i, j)| at(i, j, 3)).sum();
            for c in 0..3 {
                let v: u32 = four.iter().map(|&(i, j)| at(i, j, c) * at(i, j, 3)).sum();
                out.push(if a == 0 { 0 } else { (v / a) as u8 });
            }
            out.push((a / 4) as u8);
        }
    }
    out
}

/// Simple linear box filter for normal maps and ORM maps.
fn halve_linear(src: &[u8], w: u32, h: u32) -> Vec<u8> {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let at = |x: u32, y: u32, c: u32| src[((y.min(h - 1) * w + x.min(w - 1)) * 4 + c) as usize] as u32;
    let mut out = Vec::with_capacity((nw * nh * 4) as usize);
    for y in 0..nh {
        for x in 0..nw {
            let four = [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)];
            for c in 0..4 {
                let v: u32 = four.iter().map(|&(i, j)| at(i, j, c)).sum();
                out.push((v / 4) as u8);
            }
        }
    }
    out
}
