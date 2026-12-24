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
}

#[derive(Clone, Debug)]
pub struct MaterialSpec {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4], // rgb = linear color * glow, w = glow
    pub roughness: f32,
    pub metallic: f32,
    pub texture: Option<String>,
    pub is_decal: bool,
    pub surface: u32,
    pub detail_scale: f32,
    pub wetness: f32,
    pub clearcoat: f32,
}

impl MaterialSpec {
    pub fn solid(hex: &str, metallic: f32, roughness: f32) -> Self {
        Self {
            base_color: hex_linear(hex),
            emissive: [0.0; 4],
            roughness,
            metallic,
            texture: None,
            is_decal: false,
            surface: surface::PLAIN,
            detail_scale: 1.0,
            wetness: 0.0,
            clearcoat: if roughness < 0.28 { 0.45 } else { 0.0 },
        }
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

    pub fn emissive(hex: &str, metallic: f32, roughness: f32, glow: f32) -> Self {
        let c = hex_linear(hex);
        Self {
            base_color: c,
            emissive: [c[0] * glow, c[1] * glow, c[2] * glow, glow],
            roughness,
            metallic,
            texture: None,
            is_decal: false,
            surface: surface::PLAIN,
            detail_scale: 1.0,
            wetness: 0.0,
            clearcoat: 0.0,
        }
    }

    pub fn ropa2d(tex_key: &str) -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0; 4],
            roughness: 0.72,
            metallic: 0.0,
            texture: Some(tex_key.to_string()),
            is_decal: false,
            surface: surface::CLOTH,
            detail_scale: 3.0,
            wetness: 0.0,
            clearcoat: 0.0,
        }
    }

    pub fn face_decal(tex_key: &str) -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0; 4],
            roughness: 0.50,
            metallic: 0.0,
            texture: Some(tex_key.to_string()),
            is_decal: true,
            surface: surface::SKIN,
            detail_scale: 1.0,
            wetness: 0.0,
            clearcoat: 0.0,
        }
    }

    pub fn textured(hex: &str, tex_key: &str, metallic: f32, roughness: f32) -> Self {
        Self {
            base_color: hex_linear(hex),
            emissive: [0.0; 4],
            roughness,
            metallic,
            texture: Some(tex_key.to_string()),
            is_decal: false,
            surface: surface::PLAIN,
            detail_scale: 1.0,
            wetness: 0.0,
            clearcoat: 0.0,
        }
    }
}

pub struct TextureCache {
    pub bind_groups: HashMap<String, wgpu::BindGroup>,
    pub default_white: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    sampler_clamp: wgpu::Sampler,
    sampler_repeat: wgpu::Sampler,
}

impl TextureCache {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, layout: wgpu::BindGroupLayout) -> Self {
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("albedo_sampler_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("albedo_sampler_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let default_white = create_rgba_bind_group(
            device,
            queue,
            &layout,
            &sampler_clamp,
            "default_white",
            1,
            1,
            &[255, 255, 255, 255],
        );

        Self {
            bind_groups: HashMap::new(),
            default_white,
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
        if self.bind_groups.contains_key(key) {
            return Ok(());
        }
        let img = image::open(path)
            .with_context(|| format!("No se pudo cargar textura {}", path.display()))?
            .to_rgba8();
        let (w, h) = img.dimensions();
        let sampler = if repeat { &self.sampler_repeat } else { &self.sampler_clamp };
        let bg = create_rgba_bind_group(
            device,
            queue,
            &self.layout,
            sampler,
            key,
            w,
            h,
            img.as_raw(),
        );
        self.bind_groups.insert(key.to_string(), bg);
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
        if self.bind_groups.contains_key(key) {
            return;
        }
        let sampler = if repeat { &self.sampler_repeat } else { &self.sampler_clamp };
        let bg = create_rgba_bind_group(device, queue, &self.layout, sampler, key, w, h, rgba);
        self.bind_groups.insert(key.to_string(), bg);
    }

    pub fn get(&self, key: Option<&str>) -> &wgpu::BindGroup {
        key.and_then(|k| self.bind_groups.get(k))
            .unwrap_or(&self.default_white)
    }
}

#[allow(clippy::too_many_arguments)]
fn create_rgba_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}
