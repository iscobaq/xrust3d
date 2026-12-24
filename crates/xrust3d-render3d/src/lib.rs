pub mod academy_textures;
pub mod academy_world;
pub mod anim;
pub mod cast;
pub mod ik;
pub mod materials;
pub mod mesh;
pub mod physics;
pub mod star_village;
pub mod ugc_hair;
pub mod worlds;

use anim::{
    estimate_shutter_samples, eval_actor_pose_ik, eval_camera, eval_camera_jittered,
    eval_stage_prop_pose, halton_jitter, project_world_to_canvas,
};
use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use cast::{build_actor_2d, compute_r6_bones, BoneId, BuiltActor, MeshPiece};
use glam::{Mat4, Vec3};
use physics::{eval_pendulum_sway, solve_actor_secondary_physics, SecondaryPose, StageWind};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wgpu::util::DeviceExt;
use worlds::{build_stage, build_stage_prop_meshes, BuiltStage, StageLighting};
use xrust3d_core::{AnchorTrackFile, CompiledTrack, SceneIr, ShotCut, StudioPaths, WordTiming};
use xrust3d_render2d::{
    apply_transition_fx_rgb24, encode_video_frames_from_callback, overlay_rgb_frame_in_place,
    GradeParams, OverlayRenderer, VideoEncoder,
};
use materials::{MaterialSpec, TextureCache};
use mesh::{load_rig_head_from_glb, trs_deg, RigHeadMeshes, Vertex};

const SHADOW_RES: u32 = 4096;
const MSAA_SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    shadow_params: [f32; 4],
    fog_params: [f32; 4],
    v38_flags: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PointLightGpu {
    pos_radius: [f32; 4],
    color_energy: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LightsUniform {
    lights: [PointLightGpu; 32],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ContactsUniform {
    discs: [[f32; 4]; 24],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DrawUniform {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive: [f32; 4],
    pbr: [f32; 4],
    surface_fx: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PostParams {
    dir_and_thresh: [f32; 4],
    tone: [f32; 4],
}

struct GpuMesh {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    mat: MaterialSpec,
    local_mat: Mat4,
}

impl GpuMesh {
    fn from_piece(device: &wgpu::Device, p: &MeshPiece) -> Option<Self> {
        if p.mesh.vertices.is_empty() || p.mesh.indices.is_empty() {
            return None;
        }
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vbuf"),
            contents: bytemuck::cast_slice(&p.mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ibuf"),
            contents: bytemuck::cast_slice(&p.mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Some(Self {
            vbuf,
            ibuf,
            index_count: p.mesh.indices.len() as u32,
            mat: p.mat.clone(),
            local_mat: p.local_mat,
        })
    }
}

struct GpuChestStar {
    main: Vec<GpuMesh>,
    blue: Option<GpuMesh>,
    blue_off_at: Option<u32>,
    blue_back_at: Option<u32>,
    revived: Vec<GpuMesh>,
    revive_at: Option<u32>,
    fade_window: Option<[u32; 2]>,
    tremble_window: Option<[u32; 2]>,
    base_scale: f32,
}

struct GpuActor {
    spec_idx: usize,
    stage_idx: usize,
    built: BuiltActor,
    pieces: Vec<(BoneId, GpuMesh)>,
    arm_r_burn_swap: Option<(u32, GpuMesh, GpuMesh)>,
    timed_pieces: Vec<(BoneId, Option<[u32; 2]>, GpuMesh)>,
    chest_star: Option<GpuChestStar>,
    face_gpu: Option<GpuMesh>,
    wrist_gpu: Option<(GpuMesh, Option<GpuMesh>)>,
    hand_props: Vec<(BoneId, Option<[u32; 2]>, Vec<GpuMesh>)>,
}

struct GpuStageProp {
    spec_idx: usize,
    stage_idx: usize,
    meshes: Vec<GpuMesh>,
}

struct GpuStatue {
    eye_meshes: Vec<GpuMesh>,
    lid_meshes: Vec<(GpuMesh, Vec3)>,
    eye_keys: Vec<(u32, f32)>,
}

struct GpuStage {
    _name: String,
    origin: Vec3,
    components: Vec<String>,
    wind: StageWind,
    static_meshes: Vec<GpuMesh>,
    lighting: StageLighting,
    statue: Option<GpuStatue>,
    tallies: Vec<GpuMesh>,
    tally_reveal_start: Option<u32>,
    tally_reveal_step: u32,
    weather: Option<star_village::WeatherKind>,
}

struct DrawCmd<'a> {
    mesh: &'a GpuMesh,
    world_mat: Mat4,
    mat_override: Option<MaterialSpec>,
}

pub struct Render3dEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    width: u32,
    height: u32,
    adapter_name: String,

    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    decal_pipeline: wgpu::RenderPipeline,
    accum_pipeline: wgpu::RenderPipeline,
    ssgi_contact_pipeline: wgpu::RenderPipeline,
    bilateral_gi_pipeline: wgpu::RenderPipeline,
    volumetric_pipeline: wgpu::RenderPipeline,
    lighting_composite_pipeline: wgpu::RenderPipeline,
    taa_pipeline: wgpu::RenderPipeline,
    dof_pipeline: wgpu::RenderPipeline,
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,

    cam_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    contacts_buf: wgpu::Buffer,
    shadow_frame_bg: wgpu::BindGroup,
    frame_bg: wgpu::BindGroup,

    _draw_bgl: wgpu::BindGroupLayout,
    draw_buf: wgpu::Buffer,
    draw_bg: wgpu::BindGroup,
    draw_stride: u32,
    max_draws: usize,

    _post_bgl: wgpu::BindGroupLayout,
    _post_sampler: wgpu::Sampler,
    post_buf_accum: wgpu::Buffer,
    _post_buf_gi_half: wgpu::Buffer,
    _post_buf_gi_blur_h: wgpu::Buffer,
    _post_buf_gi_blur_v: wgpu::Buffer,
    _post_buf_vol_blur_h: wgpu::Buffer,
    _post_buf_vol_blur_v: wgpu::Buffer,
    _post_buf_full_inv: wgpu::Buffer,
    post_buf_dof: wgpu::Buffer,
    post_buf_extract: wgpu::Buffer,
    _post_buf_blur_h: wgpu::Buffer,
    _post_buf_blur_v: wgpu::Buffer,
    _post_buf_q_blur_h: wgpu::Buffer,
    _post_buf_q_blur_v: wgpu::Buffer,
    _post_buf_bloom_add: wgpu::Buffer,
    post_buf_tone: wgpu::Buffer,

    shadow_view: wgpu::TextureView,
    hdr_msaa_view: wgpu::TextureView,
    hdr_resolve_view: wgpu::TextureView,
    hdr_accum_view: wgpu::TextureView,
    gbuf_msaa_view: wgpu::TextureView,
    gbuf_resolve_tex: wgpu::Texture,
    gbuf_resolve_view: wgpu::TextureView,
    gbuf_center_tex: wgpu::Texture,
    _gbuf_center_view: wgpu::TextureView,
    gi_a_view: wgpu::TextureView,
    gi_b_view: wgpu::TextureView,
    vol_a_view: wgpu::TextureView,
    vol_b_view: wgpu::TextureView,
    hdr_lit_view: wgpu::TextureView,
    taa_a_view: wgpu::TextureView,
    taa_b_view: wgpu::TextureView,
    hdr_dof_view: wgpu::TextureView,
    depth_msaa_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    bloom_qa_view: wgpu::TextureView,
    bloom_qb_view: wgpu::TextureView,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,

    post_bg_accum: wgpu::BindGroup,
    post_bg_ssgi: wgpu::BindGroup,
    post_bg_gi_blur_h: wgpu::BindGroup,
    post_bg_gi_blur_v: wgpu::BindGroup,
    post_bg_vol: wgpu::BindGroup,
    post_bg_vol_blur_h: wgpu::BindGroup,
    post_bg_vol_blur_v: wgpu::BindGroup,
    post_bg_composite: wgpu::BindGroup,
    post_bg_taa_a: wgpu::BindGroup,
    post_bg_taa_b: wgpu::BindGroup,
    post_bg_dof_a: wgpu::BindGroup,
    post_bg_dof_b: wgpu::BindGroup,
    post_bg_extract: wgpu::BindGroup,
    post_bg_blur_h: wgpu::BindGroup,
    post_bg_blur_v: wgpu::BindGroup,
    post_bg_q_down: wgpu::BindGroup,
    post_bg_q_blur_h: wgpu::BindGroup,
    post_bg_q_blur_v: wgpu::BindGroup,
    post_bg_bloom_add: wgpu::BindGroup,
    post_bg_tone: wgpu::BindGroup,

    // TAA Temporal Reprojection State (auto-resets on shot cuts & board jumps!)
    taa_prev_vp: Cell<Mat4>,
    taa_prev_shot: Cell<u32>,
    taa_prev_center: Cell<f32>,
    taa_step: Cell<u32>,
    taa_parity: Cell<bool>,
    taa_initialized: Cell<bool>,

    textures: TextureCache,
    rig_heads: HashMap<String, RigHeadMeshes>,
    weather_rain_mesh: GpuMesh,
    weather_snow_mesh: GpuMesh,
    weather_spark_mesh: GpuMesh,
    paths: StudioPaths,
}

impl Render3dEngine {
    pub fn new(paths: &StudioPaths, width: u32, height: u32) -> Result<Self> {
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("No se encontró GPU compatible con wgpu ({backends:?})"))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("xrust3d-render3d-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("Falló inicialización de dispositivo wgpu")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("isco_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        // Bind group layouts
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniform>() as u64),
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
            ],
        };

        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_frame_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_pl_layout"),
            bind_group_layouts: &[&shadow_frame_bgl, &draw_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_pipeline"),
            layout: Some(&shadow_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[vertex_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front), // Front-face culling prevents peter-panning/acne
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_pl_layout"),
            bind_group_layouts: &[&frame_bgl],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&sky_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let main_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main_pl_layout"),
            bind_group_layouts: &[&frame_bgl, &draw_bgl, &tex_bgl],
            push_constant_ranges: &[],
        });

        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("opaque_pipeline"),
            layout: Some(&main_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vertex_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let decal_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("decal_pipeline"),
            layout: Some(&main_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vertex_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::COLOR,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: -4, slope_scale: -1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let post_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post_pl_layout"),
            bind_group_layouts: &[&frame_bgl, &post_bgl],
            push_constant_ranges: &[],
        });

        let make_post = |label: &str, entry: &str, fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let accum_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("accum_pipeline"),
            layout: Some(&post_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_accum"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let ssgi_contact_pipeline = make_post("ssgi_contact", "fs_ssgi_contact", wgpu::TextureFormat::Rgba16Float);
        let bilateral_gi_pipeline = make_post("bilateral_gi", "fs_bilateral_gi", wgpu::TextureFormat::Rgba16Float);
        let volumetric_pipeline = make_post("volumetric", "fs_volumetric", wgpu::TextureFormat::Rgba16Float);
        let lighting_composite_pipeline = make_post("lighting_composite", "fs_lighting_composite", wgpu::TextureFormat::Rgba16Float);
        let taa_pipeline = make_post("taa", "fs_taa", wgpu::TextureFormat::Rgba16Float);
        let dof_pipeline = make_post("dof", "fs_dof", wgpu::TextureFormat::Rgba16Float);
        let bloom_extract_pipeline = make_post("bloom_extract", "fs_bloom_extract", wgpu::TextureFormat::Rgba16Float);
        let bloom_blur_pipeline = make_post("bloom_blur", "fs_bloom_blur", wgpu::TextureFormat::Rgba16Float);
        let tonemap_pipeline = make_post("tonemap", "fs_tonemap", wgpu::TextureFormat::Rgba8UnormSrgb);

        // Render targets
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map"),
            size: wgpu::Extent3d { width: SHADOW_RES, height: SHADOW_RES, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let hdr_msaa = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr_msaa"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hdr_msaa_view = hdr_msaa.create_view(&Default::default());

        let hdr_resolve = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr_resolve"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_resolve_view = hdr_resolve.create_view(&Default::default());

        let mk_hdr = |label: &str, w_t: u32, h_t: u32, extra_usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w_t, height: h_t, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra_usage,
                view_formats: &[],
            })
        };

        let hdr_accum_view = mk_hdr("hdr_accum", width, height, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let gbuf_msaa_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gbuf_msaa"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: MSAA_SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let gbuf_resolve_tex = mk_hdr("gbuf_resolve", width, height, wgpu::TextureUsages::COPY_SRC);
        let gbuf_resolve_view = gbuf_resolve_tex.create_view(&Default::default());
        let gbuf_center_tex = mk_hdr("gbuf_center", width, height, wgpu::TextureUsages::COPY_DST);
        let gbuf_center_view = gbuf_center_tex.create_view(&Default::default());

        let hdr_lit_view = mk_hdr("hdr_lit", width, height, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let taa_a_view = mk_hdr("taa_a", width, height, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let taa_b_view = mk_hdr("taa_b", width, height, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let hdr_dof_view = mk_hdr("hdr_dof", width, height, wgpu::TextureUsages::empty()).create_view(&Default::default());

        let depth_msaa = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth_msaa"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_msaa_view = depth_msaa.create_view(&Default::default());

        let bw = (width / 2).max(1);
        let bh = (height / 2).max(1);
        let qw = (width / 4).max(1);
        let qh = (height / 4).max(1);
        let mk_bloom = |label: &str, w_b: u32, h_b: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w_b, height: h_b, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let gi_a_view = mk_bloom("gi_a", bw, bh).create_view(&Default::default());
        let gi_b_view = mk_bloom("gi_b", bw, bh).create_view(&Default::default());
        let vol_a_view = mk_bloom("vol_a", bw, bh).create_view(&Default::default());
        let vol_b_view = mk_bloom("vol_b", bw, bh).create_view(&Default::default());
        let bloom_a_view = mk_bloom("bloom_a", bw, bh).create_view(&Default::default());
        let bloom_b_view = mk_bloom("bloom_b", bw, bh).create_view(&Default::default());
        let bloom_qa_view = mk_bloom("bloom_qa", qw, qh).create_view(&Default::default());
        let bloom_qb_view = mk_bloom("bloom_qb", qw, qh).create_view(&Default::default());

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("out_srgb"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buf"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // Uniform buffers
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam_buf"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights_buf"),
            size: std::mem::size_of::<LightsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let contacts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contacts_buf"),
            size: std::mem::size_of::<ContactsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_frame_bg"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() }],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_bg"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: contacts_buf.as_entire_binding() },
            ],
        });

        let u_align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let draw_stride = (std::mem::size_of::<DrawUniform>() as u32).div_ceil(u_align) * u_align;
        let max_draws = 2048usize;
        let draw_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw_buf"),
            size: (draw_stride as usize * max_draws) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw_bg"),
            layout: &draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniform>() as u64),
                }),
            }],
        });

        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mk_post_buf = |p: PostParams| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("post_buf"),
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let post_buf_accum = mk_post_buf(PostParams { dir_and_thresh: [0.0; 4], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_gi_half = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / bw as f32, 1.0 / bh as f32, 0.0, 0.0],
            tone: [1.0, 1.0, 0.0, 0.0],
        });
        let post_buf_gi_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.35 / bw as f32, 0.0, 0.0, 0.0], tone: [1.0; 4] });
        let post_buf_gi_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.35 / bh as f32, 0.0, 0.0], tone: [1.0; 4] });
        let post_buf_vol_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.8 / bw as f32, 0.0, 0.0, 0.0], tone: [1.0; 4] });
        let post_buf_vol_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.8 / bh as f32, 0.0, 0.0], tone: [1.0; 4] });
        let post_buf_full_inv = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / width as f32, 1.0 / height as f32, 0.0, 0.0],
            tone: [1.0; 4],
        });
        let post_buf_dof = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / width as f32, 1.0 / height as f32, 4.5, 0.55],
            tone: [1.0, 1.0, 0.0, 0.0],
        });
        let post_buf_extract = mk_post_buf(PostParams { dir_and_thresh: [0.0, 0.0, 1.08, 0.32], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.2 / bw as f32, 0.0, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.2 / bh as f32, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_q_blur_h = mk_post_buf(PostParams { dir_and_thresh: [2.1 / qw as f32, 0.0, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_q_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 2.1 / qh as f32, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0] });
        let post_buf_bloom_add = mk_post_buf(PostParams { dir_and_thresh: [0.0; 4], tone: [0.88, 1.0, 0.0, 0.0] });
        let post_buf_tone = mk_post_buf(PostParams { dir_and_thresh: [0.0, 0.0, 1.0, 0.24], tone: [1.0, 1.0, 0.14, 0.0] });

        let mk_post_bg4 = |t0: &wgpu::TextureView, t1: &wgpu::TextureView, t2: &wgpu::TextureView, t3: &wgpu::TextureView, buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post_bg4"),
                layout: &post_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(t0) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(t1) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(t2) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(t3) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&post_sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: buf.as_entire_binding() },
                ],
            })
        };
        let post_bg_accum = mk_post_bg4(&hdr_resolve_view, &hdr_resolve_view, &hdr_resolve_view, &hdr_resolve_view, &post_buf_accum);
        let post_bg_ssgi = mk_post_bg4(&hdr_accum_view, &gbuf_center_view, &hdr_accum_view, &hdr_accum_view, &post_buf_gi_half);
        let post_bg_gi_blur_h = mk_post_bg4(&gi_a_view, &hdr_accum_view, &hdr_accum_view, &hdr_accum_view, &post_buf_gi_blur_h);
        let post_bg_gi_blur_v = mk_post_bg4(&gi_b_view, &hdr_accum_view, &hdr_accum_view, &hdr_accum_view, &post_buf_gi_blur_v);
        let post_bg_vol = mk_post_bg4(&hdr_accum_view, &gbuf_center_view, &hdr_accum_view, &hdr_accum_view, &post_buf_gi_half);
        let post_bg_vol_blur_h = mk_post_bg4(&vol_a_view, &vol_a_view, &vol_a_view, &vol_a_view, &post_buf_vol_blur_h);
        let post_bg_vol_blur_v = mk_post_bg4(&vol_b_view, &vol_b_view, &vol_b_view, &vol_b_view, &post_buf_vol_blur_v);
        let post_bg_composite = mk_post_bg4(&hdr_accum_view, &gbuf_center_view, &gi_a_view, &vol_a_view, &post_buf_full_inv);
        let post_bg_taa_a = mk_post_bg4(&hdr_lit_view, &taa_b_view, &hdr_lit_view, &hdr_lit_view, &post_buf_full_inv);
        let post_bg_taa_b = mk_post_bg4(&hdr_lit_view, &taa_a_view, &hdr_lit_view, &hdr_lit_view, &post_buf_full_inv);
        let post_bg_dof_a = mk_post_bg4(&taa_a_view, &taa_a_view, &taa_a_view, &taa_a_view, &post_buf_dof);
        let post_bg_dof_b = mk_post_bg4(&taa_b_view, &taa_b_view, &taa_b_view, &taa_b_view, &post_buf_dof);
        let post_bg_extract = mk_post_bg4(&hdr_dof_view, &hdr_dof_view, &hdr_dof_view, &hdr_dof_view, &post_buf_extract);
        let post_bg_blur_h = mk_post_bg4(&bloom_a_view, &bloom_a_view, &bloom_a_view, &bloom_a_view, &post_buf_blur_h);
        let post_bg_blur_v = mk_post_bg4(&bloom_b_view, &bloom_b_view, &bloom_b_view, &bloom_b_view, &post_buf_blur_v);
        let post_bg_q_down = mk_post_bg4(&bloom_a_view, &bloom_a_view, &bloom_a_view, &bloom_a_view, &post_buf_q_blur_h);
        let post_bg_q_blur_h = mk_post_bg4(&bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &post_buf_q_blur_h);
        let post_bg_q_blur_v = mk_post_bg4(&bloom_qb_view, &bloom_qb_view, &bloom_qb_view, &bloom_qb_view, &post_buf_q_blur_v);
        let post_bg_bloom_add = mk_post_bg4(&bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &post_buf_bloom_add);
        let post_bg_tone = mk_post_bg4(&hdr_dof_view, &bloom_a_view, &hdr_dof_view, &hdr_dof_view, &post_buf_tone);

        let textures = TextureCache::new(&device, &queue, tex_bgl);

        // Preload base Roblox head & face decal meshes from cast/*.glb
        let cast_dir = paths.cast_dir();
        let mut rig_heads = HashMap::new();
        for name in ["isco_v2", "dante_blue", "girl_ugc"] {
            let mut p = cast_dir.join(format!("{name}.glb"));
            if !p.is_file() {
                p = paths.audio_assets.join("cast").join(format!("{name}.glb"));
            }
            if p.is_file() {
                rig_heads.insert(name.to_string(), load_rig_head_from_glb(&p)?);
            }
        }
        if rig_heads.is_empty() {
            bail!("No se encontraron rigs base GLB en {}", cast_dir.display());
        }

        let weather_rain_mesh = GpuMesh::from_piece(
            &device,
            &MeshPiece {
                mesh: mesh::beveled_box([0.008, 0.008, 0.32], 0.001, 1.0),
                mat: MaterialSpec::emissive("98befc", 0.0, 0.5, 0.72),
                local_mat: trs_deg([0.0; 3], [0.0, 12.0, 0.0], [1.0; 3]),
            },
        )
        .expect("rain mesh");
        let weather_snow_mesh = GpuMesh::from_piece(
            &device,
            &MeshPiece {
                mesh: mesh::uv_sphere(0.022, [1.0; 3], 6, 5, false),
                mat: MaterialSpec::emissive("f0f6ff", 0.0, 0.2, 1.35),
                local_mat: Mat4::IDENTITY,
            },
        )
        .expect("snow mesh");
        let weather_spark_mesh = GpuMesh::from_piece(
            &device,
            &MeshPiece {
                mesh: star_village::star3d_mesh(0.048, 0.022, 0.02, 4, false),
                mat: MaterialSpec::emissive("ffe27a", 0.0, 0.15, 2.8),
                local_mat: Mat4::IDENTITY,
            },
        )
        .expect("spark mesh");

        Ok(Self {
            device,
            queue,
            width,
            height,
            adapter_name,
            shadow_pipeline,
            sky_pipeline,
            opaque_pipeline,
            decal_pipeline,
            accum_pipeline,
            ssgi_contact_pipeline,
            bilateral_gi_pipeline,
            volumetric_pipeline,
            lighting_composite_pipeline,
            taa_pipeline,
            dof_pipeline,
            bloom_extract_pipeline,
            bloom_blur_pipeline,
            tonemap_pipeline,
            cam_buf,
            lights_buf,
            contacts_buf,
            shadow_frame_bg,
            frame_bg,
            _draw_bgl: draw_bgl,
            draw_buf,
            draw_bg,
            draw_stride,
            max_draws,
            _post_bgl: post_bgl,
            _post_sampler: post_sampler,
            post_buf_accum,
            _post_buf_gi_half: post_buf_gi_half,
            _post_buf_gi_blur_h: post_buf_gi_blur_h,
            _post_buf_gi_blur_v: post_buf_gi_blur_v,
            _post_buf_vol_blur_h: post_buf_vol_blur_h,
            _post_buf_vol_blur_v: post_buf_vol_blur_v,
            _post_buf_full_inv: post_buf_full_inv,
            post_buf_dof,
            post_buf_extract,
            _post_buf_blur_h: post_buf_blur_h,
            _post_buf_blur_v: post_buf_blur_v,
            _post_buf_q_blur_h: post_buf_q_blur_h,
            _post_buf_q_blur_v: post_buf_q_blur_v,
            _post_buf_bloom_add: post_buf_bloom_add,
            post_buf_tone,
            shadow_view,
            hdr_msaa_view,
            hdr_resolve_view,
            hdr_accum_view,
            gbuf_msaa_view,
            gbuf_resolve_tex,
            gbuf_resolve_view,
            gbuf_center_tex,
            _gbuf_center_view: gbuf_center_view,
            gi_a_view,
            gi_b_view,
            vol_a_view,
            vol_b_view,
            hdr_lit_view,
            taa_a_view,
            taa_b_view,
            hdr_dof_view,
            depth_msaa_view,
            bloom_a_view,
            bloom_b_view,
            bloom_qa_view,
            bloom_qb_view,
            out_tex,
            out_view,
            readback_buf,
            padded_bytes_per_row,
            post_bg_accum,
            post_bg_ssgi,
            post_bg_gi_blur_h,
            post_bg_gi_blur_v,
            post_bg_vol,
            post_bg_vol_blur_h,
            post_bg_vol_blur_v,
            post_bg_composite,
            post_bg_taa_a,
            post_bg_taa_b,
            post_bg_dof_a,
            post_bg_dof_b,
            post_bg_extract,
            post_bg_blur_h,
            post_bg_blur_v,
            post_bg_q_down,
            post_bg_q_blur_h,
            post_bg_q_blur_v,
            post_bg_bloom_add,
            post_bg_tone,
            taa_prev_vp: Cell::new(Mat4::IDENTITY),
            taa_prev_shot: Cell::new(u32::MAX),
            taa_prev_center: Cell::new(-1.0e9),
            taa_step: Cell::new(0),
            taa_parity: Cell::new(false),
            taa_initialized: Cell::new(false),
            textures,
            rig_heads,
            weather_rain_mesh,
            weather_snow_mesh,
            weather_spark_mesh,
            paths: paths.clone(),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    fn build_gpu_scene(&mut self, ir: &SceneIr) -> Result<(Vec<GpuStage>, Vec<GpuActor>, Vec<GpuStageProp>, HashMap<String, usize>)> {
        let assets_dir = self.paths.public_assets.clone();
        let ropa2d_dir = self.paths.work.join("ropa2d");
        let faces_dir = assets_dir.join("faces");
        let mut needed_textures: Vec<(String, PathBuf, bool)> = Vec::new();

        let mut stage_map = HashMap::new();
        let mut stages = Vec::with_capacity(ir.stages.len());
        for (idx, st) in ir.stages.iter().enumerate() {
            stage_map.insert(st.name.clone(), idx);
            let origin = Vec3::new(st.origin[0] as f32, st.origin[1] as f32, st.origin[2] as f32);
            let built: BuiltStage = build_stage(
                &st.name,
                origin,
                &st.components,
                &ir.sky_color,
                ir.sky_strength as f32,
                &assets_dir,
                &mut needed_textures,
            );
            let static_meshes: Vec<GpuMesh> = built
                .static_pieces
                .iter()
                .filter_map(|p| GpuMesh::from_piece(&self.device, p))
                .collect();
            let statue = built.statue.map(|s| GpuStatue {
                eye_meshes: s.eye_pieces.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect(),
                lid_meshes: s
                    .lid_pieces
                    .iter()
                    .filter_map(|(p, half_pos)| GpuMesh::from_piece(&self.device, p).map(|gm| (gm, *half_pos)))
                    .collect(),
                eye_keys: s.eye_keys,
            });
            let (tallies, tally_reveal_start, tally_reveal_step) = match built.tallies {
                Some(t) => (
                    t.lines.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect(),
                    t.reveal_start,
                    t.reveal_step,
                ),
                None => (Vec::new(), None, 6),
            };
            stages.push(GpuStage {
                _name: built.name,
                origin,
                components: st.components.clone(),
                wind: StageWind::for_stage(&st.components),
                static_meshes,
                lighting: built.lighting,
                statue,
                tallies,
                tally_reveal_start,
                tally_reveal_step,
                weather: built.weather,
            });
        }

        let mut actors = Vec::with_capacity(ir.actors.len());
        for (spec_idx, a) in ir.actors.iter().enumerate() {
            let stage_idx = *stage_map.get(&a.set).ok_or_else(|| anyhow::anyhow!("Set desconocido {}", a.set))?;
            let origin = stages[stage_idx].origin;
            let built = build_actor_2d(a, origin, &self.rig_heads, &ropa2d_dir, &faces_dir, &mut needed_textures);
            let pieces: Vec<(BoneId, GpuMesh)> = built
                .pieces
                .iter()
                .filter_map(|(b, p)| GpuMesh::from_piece(&self.device, p).map(|gm| (*b, gm)))
                .collect();
            let arm_r_burn_swap = built.arm_r_burn_swap.as_ref().and_then(|(until_f, b_p, c_p)| {
                Some((
                    *until_f,
                    GpuMesh::from_piece(&self.device, b_p)?,
                    GpuMesh::from_piece(&self.device, c_p)?,
                ))
            });
            let face_gpu = GpuMesh::from_piece(
                &self.device,
                &MeshPiece {
                    mesh: built.face_mesh.clone(),
                    mat: MaterialSpec::face_decal(""),
                    local_mat: Mat4::IDENTITY,
                },
            );
            let wrist_gpu = built.wrist_digit.as_ref().and_then(|wd| {
                let dm = GpuMesh::from_piece(&self.device, &wd.piece)?;
                let cm = wd.crack_piece.as_ref().and_then(|cp| GpuMesh::from_piece(&self.device, cp));
                Some((dm, cm))
            });
            let timed_pieces: Vec<(BoneId, Option<[u32; 2]>, GpuMesh)> = built
                .timed_pieces
                .iter()
                .filter_map(|(b, w, p)| GpuMesh::from_piece(&self.device, p).map(|gm| (*b, *w, gm)))
                .collect();
            let hand_props = built
                .hand_props
                .iter()
                .map(|(b, w, list)| (*b, *w, list.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect()))
                .collect();

            let chest_star = built.chest_star.as_ref().map(|cs| GpuChestStar {
                main: cs.main_pieces.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect(),
                blue: cs.blue_shard_piece.as_ref().and_then(|p| GpuMesh::from_piece(&self.device, p)),
                blue_off_at: cs.blue_off_at,
                blue_back_at: cs.blue_back_at,
                revived: cs.revived_pieces.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect(),
                revive_at: cs.revive_at,
                fade_window: cs.fade_window,
                tremble_window: cs.tremble_window,
                base_scale: cs.base_scale,
            });

            actors.push(GpuActor {
                spec_idx,
                stage_idx,
                built,
                pieces,
                arm_r_burn_swap,
                timed_pieces,
                chest_star,
                face_gpu,
                wrist_gpu,
                hand_props,
            });
        }

        let mut stage_props = Vec::with_capacity(ir.stage_props.len());
        for (spec_idx, sp) in ir.stage_props.iter().enumerate() {
            let stage_idx = *stage_map.get(&sp.set).ok_or_else(|| anyhow::anyhow!("Set desconocido {}", sp.set))?;
            let pcs = build_stage_prop_meshes(sp);
            let meshes: Vec<GpuMesh> = pcs.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect();
            stage_props.push(GpuStageProp { spec_idx, stage_idx, meshes });
        }

        // Upload every required PNG or procedural SVG texture (`acad_tex:*` / `acad_face:*` / `acad_hair:*`) to GPU once!
        let mut proc_svg: Option<OverlayRenderer> = None;
        for (key, path, repeat) in needed_textures {
            if key.starts_with("acad_tex:") || key.starts_with("acad_face:") || key.starts_with("acad_hair:") {
                if !self.textures.bind_groups.contains_key(&key) {
                    if proc_svg.is_none() {
                        proc_svg = Some(OverlayRenderer::new()?);
                    }
                    if let Some((tw, th, rgba)) =
                        academy_textures::try_generate_academy_texture(&key, proc_svg.as_ref().unwrap())?
                    {
                        self.textures
                            .upload_rgba_if_missing(&self.device, &self.queue, &key, tw, th, &rgba, repeat);
                    }
                }
            } else if path.is_file() {
                self.textures.load_if_missing(&self.device, &self.queue, &key, &path, repeat)?;
            }
        }

        Ok((stages, actors, stage_props, stage_map))
    }

    /// Compute exact 2D anchor projections (`anclas.json`) for every frame 0..ir.end in pure Rust!
    fn project_anchors(&self, ir: &SceneIr, stages: &[GpuStage], actors: &[GpuActor], stage_map: &HashMap<String, usize>) -> AnchorTrackFile {
        let (cw, ch) = if ir.portrait { (1080u32, 1920u32) } else { (1920u32, 1080u32) };
        let mut tracks: HashMap<String, Vec<Option<[f64; 2]>>> = HashMap::new();
        for a in actors {
            for aname in a.built.anchors.keys() {
                tracks.entry(aname.clone()).or_insert_with(|| vec![None; ir.end as usize]);
            }
        }
        for sp in &ir.stage_props {
            for aname in sp.anchors.keys() {
                tracks.entry(aname.clone()).or_insert_with(|| vec![None; ir.end as usize]);
            }
        }
        if tracks.is_empty() {
            return AnchorTrackFile { start: 0, end: Some(ir.end), width: Some(cw), height: Some(ch), tracks };
        }

        for f in 0..ir.end {
            let shot = ir.shots.iter().find(|s| f >= s.start && f < s.end).unwrap_or(&ir.shots[0]);
            let st_idx = stage_map[&shot.set];
            let cam = eval_camera(shot, stages[st_idx].origin, f as f32, cw, ch);

            for sp in &ir.stage_props {
                if sp.anchors.is_empty() || stage_map[&sp.set] != st_idx {
                    continue;
                }
                if let Some([ws, we]) = sp.window {
                    if f < ws || f >= we {
                        continue;
                    }
                }
                let (loc, rot, sc) = eval_stage_prop_pose(sp, f as f32);
                let m = Mat4::from_translation(stages[st_idx].origin + loc) * trs_deg([0.0; 3], rot, [sc; 3]);
                for (aname, off) in &sp.anchors {
                    let wp = m.transform_point3(Vec3::new(off[0] as f32, off[1] as f32, off[2] as f32));
                    if let Some(vec_t) = tracks.get_mut(aname) {
                        vec_t[f as usize] = project_world_to_canvas(cam.view_proj, wp, cw as f32, ch as f32);
                    }
                }
            }

            for a in actors {
                if a.stage_idx != st_idx {
                    continue;
                }
                if let Some([ws, we]) = a.built.window {
                    if f < ws || f >= we {
                        continue;
                    }
                }
                if a.built.anchors.is_empty() {
                    continue;
                }
                let pose = eval_actor_pose_ik(&ir.actors[a.spec_idx], &stages[st_idx].components, f as f32, shot.start as f32, ir.ik);
                let bones = compute_r6_bones(
                    a.built.stage_origin,
                    pose.loc,
                    pose.yaw,
                    pose.root_rot,
                    a.built.size,
                    pose.torso,
                    pose.head,
                    pose.head_scale,
                    pose.arm_l,
                    pose.arm_r,
                    pose.legs,
                    pose.foot_lift,
                    [0.0; 3],
                    [0.0; 3],
                );
                for (aname, (bone, off)) in &a.built.anchors {
                    let wp = bones.get(*bone).transform_point3(*off);
                    if let Some(vec_t) = tracks.get_mut(aname) {
                        vec_t[f as usize] = project_world_to_canvas(cam.view_proj, wp, cw as f32, ch as f32);
                    }
                }
            }
        }

        AnchorTrackFile { start: 0, end: Some(ir.end), width: Some(cw), height: Some(ch), tracks }
    }

    fn render_frame_rgb(
        &self,
        ir: &SceneIr,
        stages: &[GpuStage],
        actors: &[GpuActor],
        stage_props: &[GpuStageProp],
        stage_map: &HashMap<String, usize>,
        frame: u32,
        sample_center: f32,
        sample_span: f32,
        rgb_out: &mut Vec<u8>,
    ) -> Result<()> {
        let shot = ir.shots.iter().find(|s| frame >= s.start && frame < s.end).unwrap_or(&ir.shots[0]);
        let st_idx = stage_map[&shot.set];
        let st = &stages[st_idx];

        // Tight orthographic shadow frustum centered on active stage
        let shadow_center = st.origin + Vec3::new(0.0, 1.5, 1.5);
        let sun_dir = st.lighting.sun_dir.normalize_or_zero();
        let light_eye = shadow_center + sun_dir * 26.0;
        let light_view = Mat4::look_at_rh(light_eye, shadow_center, Vec3::Z);
        let light_proj = Mat4::orthographic_rh(-15.0, 15.0, -15.0, 15.0, 1.0, 56.0);
        let light_view_proj = light_proj * light_view;

        // Exposure multiplier: crisp sunlit anime daylight vs rich dramatic twilight contrast!
        let is_daylight = st.lighting.sky_color[2] > 0.62 && st.lighting.sun_energy >= 1.65;
        let exp_bias = if is_daylight { 0.14 } else { 0.12 };
        let exp_mult = (2.0_f32).powf(ir.exposure as f32 + exp_bias);
        let center_cam = eval_camera(shot, st.origin, sample_center, self.width, self.height);
        let focus_dist = (center_cam.target - center_cam.eye).length().clamp(1.6, 18.0);

        // V38 Temporal Anti-Aliasing (TAA) continuity check — resets cleanly on cuts & storyboard jumps!
        let dt_center = sample_center - self.taa_prev_center.get();
        let is_continuous = self.taa_initialized.get()
            && ir.taa
            && self.taa_prev_shot.get() == shot.start
            && dt_center > 0.0
            && dt_center <= sample_span * 1.35;
        let taa_step = if is_continuous { self.taa_step.get().wrapping_add(1) } else { 0 };
        let jitter = if ir.taa && is_continuous { halton_jitter(taa_step) } else { (0.0, 0.0) };
        let prev_vp = if is_continuous { self.taa_prev_vp.get() } else { center_cam.view_proj };
        let v38_flags = [
            if ir.gi { 1.0 } else { 0.0 },
            if ir.volumetrics { 1.0 } else { 0.0 },
            if ir.ssr { 1.0 } else { 0.0 },
            if ir.taa && is_continuous { 0.22 } else { 1.0 },
        ];

        // V38 32-Light Dynamic Array: Static stage lights + automatic indirect floor/wall GI bounce lights!
        let mut lights_gpu = LightsUniform {
            lights: [PointLightGpu { pos_radius: [0.0; 4], color_energy: [0.0; 4] }; 32],
        };
        let mut stage_lights = 0usize;
        for l in st.lighting.lights.iter().take(20) {
            lights_gpu.lights[stage_lights] = PointLightGpu {
                pos_radius: [l.pos.x, l.pos.y, l.pos.z, l.radius],
                color_energy: [l.color[0], l.color[1], l.color[2], l.energy],
            };
            stage_lights += 1;
        }
        if ir.gi {
            let base_n = stage_lights;
            for i in 0..base_n {
                if stage_lights >= 26 {
                    break;
                }
                let l = &st.lighting.lights[i];
                if l.energy >= 1.75 && l.pos.z > st.origin.z + 0.85 {
                    lights_gpu.lights[stage_lights] = PointLightGpu {
                        pos_radius: [l.pos.x, l.pos.y, st.origin.z + 0.24, (l.radius * 1.25).min(14.0)],
                        color_energy: [
                            (l.color[0] * 1.06).min(1.0),
                            l.color[1] * 0.96,
                            l.color[2] * 0.86,
                            l.energy * 0.14,
                        ],
                    };
                    stage_lights += 1;
                }
            }
        }

        // Adaptive 180°-shutter GPU linear-HDR temporal motion blur (strictly clamped within shot!)
        let num_samples = estimate_shutter_samples(
            shot,
            st.origin,
            &ir.actors,
            sample_center,
            sample_span,
            self.width,
            self.height,
            ir.motion_blur,
        );
        const S1: &[(f32, f32)] = &[(0.0, 1.0)];
        const S3: &[(f32, f32)] = &[(-0.20, 0.25), (0.0, 0.50), (0.20, 0.25)];
        const S5: &[(f32, f32)] = &[
            (-0.22, 0.12),
            (-0.11, 0.22),
            (0.0, 0.32),
            (0.11, 0.22),
            (0.22, 0.12),
        ];
        const S9: &[(f32, f32)] = &[
            (-0.24, 0.05),
            (-0.18, 0.09),
            (-0.12, 0.13),
            (-0.06, 0.16),
            (0.00, 0.14),
            (0.06, 0.16),
            (0.12, 0.13),
            (0.18, 0.09),
            (0.24, 0.05),
        ];
        let shutter = match num_samples {
            9 => S9,
            5 => S5,
            3 => S3,
            _ => S1,
        };
        let center_sample_idx = shutter.len() / 2;
        let f_min = shot.start as f32;
        let f_max = shot.end.saturating_sub(1) as f32;

        // Pre-allocate draw command scratch buffers
        let mut opaque_cmds: Vec<DrawCmd> = Vec::with_capacity(128);
        let mut decal_cmds: Vec<DrawCmd> = Vec::with_capacity(16);
        let mut center_lights_gpu = lights_gpu;
        let mut center_light_count = stage_lights;

        for (sample_idx, &(dt_off, weight)) in shutter.iter().enumerate() {
            let sub_f = (sample_center + dt_off * sample_span).clamp(f_min, f_max);
            let cam = eval_camera_jittered(shot, st.origin, sub_f, self.width, self.height, jitter);

            opaque_cmds.clear();
            decal_cmds.clear();

            for sm in &st.static_meshes {
                opaque_cmds.push(DrawCmd { mesh: sm, world_mat: sm.local_mat, mat_override: None });
            }

            // Animated 6-eyed statue eyes & lids
            if let Some(stat) = &st.statue {
                let n_open = stat
                    .eye_keys
                    .iter()
                    .rev()
                    .find(|(kf, _)| *kf <= frame)
                    .map(|(_, v)| *v)
                    .unwrap_or(0.0);
                for idx in 0..stat.eye_meshes.len().min(6) {
                    if (n_open - 0.5).abs() < 0.05 && idx == 0 {
                        let em = &stat.eye_meshes[0];
                        opaque_cmds.push(DrawCmd { mesh: em, world_mat: em.local_mat, mat_override: None });
                        let (lm, half_pos) = &stat.lid_meshes[0];
                        let half_mat = Mat4::from_translation(*half_pos) * Mat4::from_scale(Vec3::new(1.0, 1.0, 0.52));
                        opaque_cmds.push(DrawCmd { mesh: lm, world_mat: half_mat, mat_override: None });
                    } else if (idx as f32) < n_open {
                        let em = &stat.eye_meshes[idx];
                        opaque_cmds.push(DrawCmd { mesh: em, world_mat: em.local_mat, mat_override: None });
                    } else {
                        let (lm, _) = &stat.lid_meshes[idx];
                        opaque_cmds.push(DrawCmd { mesh: lm, world_mat: lm.local_mat, mat_override: None });
                    }
                }
            }

            // Infirmary chalk tally lines
            for (idx_t, tl) in st.tallies.iter().enumerate() {
                if let Some(rs) = st.tally_reveal_start {
                    if frame < rs + (idx_t as u32) * st.tally_reveal_step {
                        continue;
                    }
                }
                opaque_cmds.push(DrawCmd { mesh: tl, world_mat: tl.local_mat, mat_override: None });
            }

            // Animated Stage Props at exact sub-frame `sub_f` (+ pendulum wind sway on hanging lanterns!)
            for sp in stage_props {
                if sp.stage_idx != st_idx {
                    continue;
                }
                let spec = &ir.stage_props[sp.spec_idx];
                if let Some([ws, we]) = spec.window {
                    if frame < ws || frame >= we {
                        continue;
                    }
                }
                let (loc, mut rot, sc) = eval_stage_prop_pose(spec, sub_f);
                if ir.secondary_physics && spec.poses.is_empty() && spec.kind == "lantern_bulb" {
                    let sway = eval_pendulum_sway(sp.spec_idx as f32 * 1.73, sub_f / 30.0, st.wind);
                    rot[0] += sway[0];
                    rot[1] += sway[1];
                }
                let m = Mat4::from_translation(st.origin + loc) * trs_deg([0.0; 3], rot, [sc; 3]);
                for gm in &sp.meshes {
                    opaque_cmds.push(DrawCmd { mesh: gm, world_mat: m * gm.local_mat, mat_override: None });
                }
            }

            // Animated Actors + V38 IK + V38 Secondary Physics + Analytic Ground Contact Shadow Discs
            let mut contacts = ContactsUniform { discs: [[0.0; 4]; 24] };
            let mut contact_count: usize = 0;
            let mut light_count = stage_lights;

            for a in actors {
                if a.stage_idx != st_idx {
                    continue;
                }
                if let Some([ws, we]) = a.built.window {
                    if frame < ws || frame >= we {
                        continue;
                    }
                }
                let pose = eval_actor_pose_ik(&ir.actors[a.spec_idx], &st.components, sub_f, f_min, ir.ik);
                let sec = if ir.secondary_physics {
                    solve_actor_secondary_physics(&ir.actors[a.spec_idx], sub_f, f_min, st.wind)
                } else {
                    SecondaryPose::default()
                };
                let bones = compute_r6_bones(
                    a.built.stage_origin,
                    pose.loc,
                    pose.yaw,
                    pose.root_rot,
                    a.built.size,
                    pose.torso,
                    pose.head,
                    pose.head_scale,
                    pose.arm_l,
                    pose.arm_r,
                    pose.legs,
                    pose.foot_lift,
                    sec.hair_rot,
                    sec.scarf_rot,
                );
                // Project the shadow from each moving boot, plus soft body occlusion.
                let root = a.built.stage_origin + pose.loc;
                let size = a.built.size;
                for (wp, radius) in [
                    (root + Vec3::new(0.14, 0.11, 0.22) * size, 1.0),
                    (bones.leg_l.transform_point3(Vec3::new(0.0, -0.035, -0.83)), 0.49),
                    (bones.leg_r.transform_point3(Vec3::new(0.0, -0.035, -0.83)), 0.49),
                ] {
                    if contact_count == contacts.discs.len() { break; }
                    contacts.discs[contact_count] = [wp.x, wp.y, wp.z.max(st.origin.z), radius * size];
                    contact_count += 1;
                }
                for (bone, gm) in &a.pieces {
                    opaque_cmds.push(DrawCmd { mesh: gm, world_mat: bones.get(*bone) * gm.local_mat, mat_override: None });
                }
                if let Some((until_f, burn_gm, clean_gm)) = &a.arm_r_burn_swap {
                    let gm = if frame < *until_f { burn_gm } else { clean_gm };
                    opaque_cmds.push(DrawCmd { mesh: gm, world_mat: bones.arm_r * gm.local_mat, mat_override: None });
                }
                for (bone, win, gm) in &a.timed_pieces {
                    if let Some([ws, we]) = win {
                        if frame < *ws || frame >= *we {
                            continue;
                        }
                    }
                    opaque_cmds.push(DrawCmd { mesh: gm, world_mat: bones.get(*bone) * gm.local_mat, mat_override: None });
                }
                // Dynamic 3D Glowing Chest Star attached cleanly to torso front!
                if let Some(cs) = &a.chest_star {
                    let t_sec = sub_f / 30.0;
                    let mut sc = cs.base_scale * (1.0 + 0.055 * (t_sec * 3.4).sin());
                    let mut jitter_v = Vec3::ZERO;
                    if let Some([f0, f1]) = cs.fade_window {
                        if sub_f >= f0 as f32 {
                            let u = ((sub_f - f0 as f32) / (f1.saturating_sub(f0).max(1) as f32)).clamp(0.0, 1.0);
                            let flick = 1.0 - 0.35 * ((sub_f * 1.9).sin().abs()) * u;
                            sc *= (1.0 - u) * flick;
                        }
                    }
                    if let Some([t0, t1]) = cs.tremble_window {
                        if sub_f >= t0 as f32 && sub_f < t1 as f32 {
                            let flick = 0.65 + 0.35 * (sub_f * 2.4).sin();
                            sc *= flick;
                            jitter_v = Vec3::new((sub_f * 3.1).sin() * 0.025, 0.0, (sub_f * 2.7).cos() * 0.02);
                        }
                    }
                    let reveal = ir.actors[a.spec_idx].opts.get("star_reveal_at")
                        .and_then(|v| v.as_u64()).unwrap_or_default();
                    if sc > 0.03 && u64::from(frame) >= reveal {
                        let bob = 0.026 * (t_sec * 2.8).sin();
                        let star_base = bones.torso
                            * Mat4::from_translation(Vec3::new(jitter_v.x, -0.32, 0.46 + bob + jitter_v.z))
                            * Mat4::from_scale(Vec3::splat(sc));
                        let use_revived = cs.revive_at.map(|rf| frame >= rf).unwrap_or(false) && !cs.revived.is_empty();
                        // V38 Local GI dynamic bounce from the glowing chest star onto hands, face & cobblestones!
                        if light_count < lights_gpu.lights.len() && !cs.main.is_empty() {
                            let p = star_base.transform_point3(Vec3::new(0.0, -0.22, 0.0));
                            let c = if cs.blue.is_some() {
                                [0.88, 0.92, 1.0, 1.0]
                            } else {
                                cs.main[0].mat.base_color
                            };
                            let pulse = if use_revived { 2.05 } else { 1.18 };
                            let star_rad = if ir.gi { 3.1 } else { 0.85 };
                            lights_gpu.lights[light_count] = PointLightGpu {
                                pos_radius: [p.x, p.y, p.z, star_rad],
                                color_energy: [c[0], c[1], c[2], pulse * sc * sc],
                            };
                            light_count += 1;
                        }
                        if use_revived {
                            let age = (sub_f - cs.revive_at.unwrap() as f32).max(0.0);
                            let burst = if age < 14.0 { 1.0 + 0.35 * (age * std::f32::consts::PI / 14.0).sin() } else { 1.0 };
                            let sm = star_base * Mat4::from_scale(Vec3::splat(burst));
                            for gm in &cs.revived {
                                opaque_cmds.push(DrawCmd { mesh: gm, world_mat: sm * gm.local_mat, mat_override: None });
                            }
                        } else {
                            for gm in &cs.main {
                                opaque_cmds.push(DrawCmd { mesh: gm, world_mat: star_base * gm.local_mat, mat_override: None });
                            }
                            if let Some(bm) = &cs.blue {
                                let blue_hidden = match (cs.blue_off_at, cs.blue_back_at) {
                                    (Some(off), Some(back)) => frame >= off && frame < back,
                                    (Some(off), None) => frame >= off,
                                    _ => false,
                                };
                                if !blue_hidden {
                                    opaque_cmds.push(DrawCmd { mesh: bm, world_mat: star_base * bm.local_mat, mat_override: None });
                                }
                            }
                        }
                    }
                }
                if let (Some(wd), Some((dm, cm_opt))) = (&a.built.wrist_digit, &a.wrist_gpu) {
                    let mut rot_y = 0.0_f32;
                    if let Some(flip_f) = wd.flip_at {
                        if flip_f == 0 {
                            rot_y = 90.0;
                        } else if sub_f >= flip_f as f32 {
                            let t = ((sub_f - flip_f as f32) / 10.0).clamp(0.0, 1.0);
                            rot_y = 90.0 * t * t * (3.0 - 2.0 * t);
                        }
                    }
                    let dm_world = bones.get(wd.bone) * wd.base_local * trs_deg([0.0; 3], [0.0, rot_y, 0.0], [1.0; 3]);
                    opaque_cmds.push(DrawCmd { mesh: dm, world_mat: dm_world, mat_override: None });
                    if let (Some(cf), Some(cm)) = (wd.cracked_at, cm_opt) {
                        if frame >= cf {
                            opaque_cmds.push(DrawCmd { mesh: cm, world_mat: dm_world * cm.local_mat, mat_override: None });
                        }
                    }
                }
                for (idx, (bone, win, plist)) in a.hand_props.iter().enumerate() {
                    if let Some([ws, we]) = win {
                        if frame < *ws || frame >= *we {
                            continue;
                        }
                    }
                    let mut bm = bones.get(*bone);
                    // Balance the object at the wrist while the arm swings.
                    if let Some(pr) = ir.actors[a.spec_idx].props.get(idx) {
                        if matches!(pr.model.as_str(), "baby_bundle" | "umbrella_prop" | "star_shard" | "ceramic_mug") {
                            let yaw = if pr.model == "star_shard" { 0.0 } else { pose.yaw.to_radians() };
                            bm = Mat4::from_translation(bm.transform_point3(Vec3::ZERO))
                                * Mat4::from_rotation_z(yaw) * Mat4::from_scale(Vec3::splat(a.built.size));
                        }
                    }
                    for gm in plist {
                        opaque_cmds.push(DrawCmd { mesh: gm, world_mat: bm * gm.local_mat, mat_override: None });
                    }
                }
                if let Some(fgm) = &a.face_gpu {
                    let active_tex = a
                        .built
                        .face_keys
                        .iter()
                        .rev()
                        .find(|(kf, _)| *kf <= frame)
                        .or_else(|| a.built.face_keys.first())
                        .map(|(_, k)| k.clone());
                    if let Some(tk) = active_tex {
                        decal_cmds.push(DrawCmd {
                            mesh: fgm,
                            world_mat: bones.head * fgm.local_mat,
                            mat_override: Some(MaterialSpec::face_decal(&tk)),
                        });
                    }
                }
            }

            // Procedural 3D Weather Particles (Rain Streaks / Snowflakes / Rising Golden Sparks)
            if let Some(wk) = st.weather {
                let t_sec = sub_f / 30.0;
                // World-locked weather. A tracking camera must move through the rain.
                let center = st.origin + Vec3::new(0.0, 1.05, 0.0);
                let pmesh = match wk {
                    star_village::WeatherKind::Rain => &self.weather_rain_mesh,
                    star_village::WeatherKind::Snow => &self.weather_snow_mesh,
                    star_village::WeatherKind::Sparks => &self.weather_spark_mesh,
                };
                let count = match wk {
                    star_village::WeatherKind::Rain => 480usize,
                    star_village::WeatherKind::Snow => 230usize,
                    star_village::WeatherKind::Sparks => 36usize,
                };
                for idx in 0..count {
                    let fi = idx as f32;
                    let h1 = ((fi * 12.9898 + 1.23).sin() * 43758.5453).fract().abs();
                    let h2 = ((fi * 78.233 + 4.56).sin() * 24634.6345).fract().abs();
                    let h3 = ((fi * 39.425 + 7.89).sin() * 15973.1234).fract().abs();
                    let (px, py, pz, sc) = match wk {
                        star_village::WeatherKind::Rain => {
                            let z = 6.2 - ((h3 * 6.2 + t_sec * 11.5) % 6.2);
                            let x = center.x + (h1 - 0.5) * 14.0 - (6.2 - z) * 0.14;
                            let y = center.y - 2.6 + h2 * 5.2;
                            (x, y, z, 0.5 + 0.58 * h2)
                        }
                        star_village::WeatherKind::Snow => {
                            let z = 5.6 - ((h3 * 5.6 + t_sec * 1.45) % 5.6);
                            let sway = (t_sec * 1.8 + fi * 1.7).sin() * 0.35;
                            let x = center.x + (h1 - 0.5) * 15.0 + sway;
                            let y = center.y - 2.8 + h2 * 5.6;
                            (x, y, z, 0.45 + h3 * 0.90)
                        }
                        star_village::WeatherKind::Sparks => {
                            let z = 0.25 + ((h3 * 4.4 + t_sec * 0.72) % 4.4);
                            let sway = (t_sec * 1.4 + fi * 2.1).sin() * 0.25;
                            let x = center.x + (h1 - 0.5) * 5.8 + sway;
                            let y = center.y - 2.2 + h2 * 4.4;
                            let pulse = 0.65 + 0.45 * (t_sec * 3.8 + fi).sin();
                            (x, y, z, pulse)
                        }
                    };
                    // Skip particles passing close enough to obscure a face.
                    if (Vec3::new(px,py,pz)-cam.eye).length_squared() < 0.85 { continue; }
                    let wm = Mat4::from_translation(Vec3::new(px, py, pz))
                        * Mat4::from_scale(Vec3::splat(sc))
                        * pmesh.local_mat;
                    opaque_cmds.push(DrawCmd { mesh: pmesh, world_mat: wm, mat_override: None });
                }
            }

            let total_draws = opaque_cmds.len() + decal_cmds.len();
            if total_draws > self.max_draws {
                bail!("Demasiados draw calls ({total_draws} > {}) en f{frame}", self.max_draws);
            }

            if sample_idx == center_sample_idx {
                center_lights_gpu = lights_gpu;
                center_light_count = light_count;
            }

            self.queue.write_buffer(&self.lights_buf, 0, bytemuck::bytes_of(&lights_gpu));
            let cam_u = CameraUniform {
                view_proj: cam.view_proj.to_cols_array_2d(),
                inv_view_proj: cam.inv_view_proj.to_cols_array_2d(),
                prev_view_proj: prev_vp.to_cols_array_2d(),
                light_view_proj: light_view_proj.to_cols_array_2d(),
                eye_pos: [cam.eye.x, cam.eye.y, cam.eye.z, sub_f / 30.0],
                sky_color: [st.lighting.sky_color[0], st.lighting.sky_color[1], st.lighting.sky_color[2], st.lighting.sky_strength],
                ground_color: [st.lighting.ground_color[0], st.lighting.ground_color[1], st.lighting.ground_color[2], exp_mult],
                sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, st.lighting.sun_energy],
                sun_color: [st.lighting.sun_color[0], st.lighting.sun_color[1], st.lighting.sun_color[2], light_count as f32],
                shadow_params: [0.0014, 1.0 / SHADOW_RES as f32, st.lighting.shadow_strength, focus_dist],
                fog_params: [11.5, 0.022, 0.30, contact_count as f32],
                v38_flags,
            };
            self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
            self.queue.write_buffer(&self.contacts_buf, 0, bytemuck::bytes_of(&contacts));

            let mut staged = vec![0u8; total_draws * self.draw_stride as usize];
            let write_draw = |buf: &mut [u8], idx: usize, cmd: &DrawCmd| {
                let mat = cmd.mat_override.as_ref().unwrap_or(&cmd.mesh.mat);
                let n_mat = cmd.world_mat.inverse().transpose();
                let u = DrawUniform {
                    model: cmd.world_mat.to_cols_array_2d(),
                    normal_mat: n_mat.to_cols_array_2d(),
                    base_color: mat.base_color,
                    emissive: mat.emissive,
                    pbr: [
                        mat.roughness,
                        mat.metallic,
                        if mat.texture.is_some() { 1.0 } else { 0.0 },
                        if mat.is_decal { 1.0 } else { 0.0 },
                    ],
                    surface_fx: [mat.surface as f32, mat.detail_scale, mat.wetness, mat.clearcoat],
                };
                let off = idx * self.draw_stride as usize;
                let bytes = bytemuck::bytes_of(&u);
                buf[off..off + bytes.len()].copy_from_slice(bytes);
            };
            for (i, c) in opaque_cmds.iter().enumerate() {
                write_draw(&mut staged, i, c);
            }
            for (i, c) in decal_cmds.iter().enumerate() {
                write_draw(&mut staged, opaque_cmds.len() + i, c);
            }
            if !staged.is_empty() {
                self.queue.write_buffer(&self.draw_buf, 0, &staged);
            }

            let accum_u = PostParams { dir_and_thresh: [0.0; 4], tone: [weight, 1.0, 0.0, 0.0] };
            self.queue.write_buffer(&self.post_buf_accum, 0, bytemuck::bytes_of(&accum_u));

            let mut sub_enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("subframe_enc") });

            // 1) 4096x4096 Shadow Depth Pass (PCSS Blocker Search + Soft Penumbra + Volumetric God Rays)
            {
                let mut rp = sub_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow_pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.shadow_pipeline);
                rp.set_bind_group(0, &self.shadow_frame_bg, &[]);
                for (i, c) in opaque_cmds.iter().enumerate() {
                    if c.mesh.mat.emissive[3] > 0.45 {
                        continue;
                    }
                    rp.set_bind_group(1, &self.draw_bg, &[(i as u32) * self.draw_stride]);
                    rp.set_vertex_buffer(0, c.mesh.vbuf.slice(..));
                    rp.set_index_buffer(c.mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..c.mesh.index_count, 0, 0..1);
                }
            }

            // 2) Main HDR + G-Buffer MRT MSAA 4x PBR Pass (Sky Dome -> Multi-Lobe PBR Opaque -> Face Decals)
            {
                let bg_c = st.lighting.sky_color;
                let mut rp = sub_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("main_pbr_pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.hdr_msaa_view,
                            resolve_target: Some(&self.hdr_resolve_view),
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: bg_c[0] as f64,
                                    g: bg_c[1] as f64,
                                    b: bg_c[2] as f64,
                                    a: 80.0,
                                }),
                                store: wgpu::StoreOp::Discard,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.gbuf_msaa_view,
                            resolve_target: Some(&self.gbuf_resolve_view),
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Discard,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_msaa_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });

                // Procedural atmospheric sky dome gradient
                rp.set_pipeline(&self.sky_pipeline);
                rp.set_bind_group(0, &self.frame_bg, &[]);
                rp.draw(0..3, 0..1);

                rp.set_pipeline(&self.opaque_pipeline);
                rp.set_bind_group(0, &self.frame_bg, &[]);
                for (i, c) in opaque_cmds.iter().enumerate() {
                    let mat = c.mat_override.as_ref().unwrap_or(&c.mesh.mat);
                    rp.set_bind_group(1, &self.draw_bg, &[(i as u32) * self.draw_stride]);
                    rp.set_bind_group(2, self.textures.get(mat.texture.as_deref()), &[]);
                    rp.set_vertex_buffer(0, c.mesh.vbuf.slice(..));
                    rp.set_index_buffer(c.mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..c.mesh.index_count, 0, 0..1);
                }

                if !decal_cmds.is_empty() {
                    rp.set_pipeline(&self.decal_pipeline);
                    rp.set_bind_group(0, &self.frame_bg, &[]);
                    for (i, c) in decal_cmds.iter().enumerate() {
                        let mat = c.mat_override.as_ref().unwrap_or(&c.mesh.mat);
                        rp.set_bind_group(1, &self.draw_bg, &[((opaque_cmds.len() + i) as u32) * self.draw_stride]);
                        rp.set_bind_group(2, self.textures.get(mat.texture.as_deref()), &[]);
                        rp.set_vertex_buffer(0, c.mesh.vbuf.slice(..));
                        rp.set_index_buffer(c.mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..c.mesh.index_count, 0, 0..1);
                    }
                }
            }

            // Preserve crisp center-shutter G-Buffer normals & SSR mask for V38 deferred SSGI/SSR/Volumetrics!
            if sample_idx == center_sample_idx {
                sub_enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.gbuf_resolve_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.gbuf_center_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
                );
            }

            // 3) Accumulate weighted linear-HDR shutter sample into `hdr_accum_view`
            {
                let load_op = if sample_idx == 0 {
                    // The alpha plane accumulates linear distance. BLACK has alpha=1,
                    // which would shift the focal plane a full metre behind the subject.
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut rp = sub_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shutter_accum_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.hdr_accum_view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: load_op, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.accum_pipeline);
                rp.set_bind_group(0, &self.frame_bg, &[]);
                rp.set_bind_group(1, &self.post_bg_accum, &[]);
                rp.draw(0..3, 0..1);
            }

            self.queue.submit(Some(sub_enc.finish()));
        }

        // Upload clean unjittered center-frame camera & lights for V38 screen-space passes (SSGI, Volumetrics, SSR, TAA)!
        self.queue.write_buffer(&self.lights_buf, 0, bytemuck::bytes_of(&center_lights_gpu));
        let cam_post = CameraUniform {
            view_proj: center_cam.view_proj.to_cols_array_2d(),
            inv_view_proj: center_cam.inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            eye_pos: [center_cam.eye.x, center_cam.eye.y, center_cam.eye.z, sample_center / 30.0],
            sky_color: [st.lighting.sky_color[0], st.lighting.sky_color[1], st.lighting.sky_color[2], st.lighting.sky_strength],
            ground_color: [st.lighting.ground_color[0], st.lighting.ground_color[1], st.lighting.ground_color[2], exp_mult],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, st.lighting.sun_energy],
            sun_color: [st.lighting.sun_color[0], st.lighting.sun_color[1], st.lighting.sun_color[2], center_light_count as f32],
            shadow_params: [0.0014, 1.0 / SHADOW_RES as f32, st.lighting.shadow_strength, focus_dist],
            fog_params: [11.5, 0.022, 0.30, 0.0],
            v38_flags,
        };
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_post));

        // Final V38 Commercial Cinema Post-Processing Chain:
        // 1) Half-Res SSGI Color-Bounce + Horizon HBAO + Raymarched Contact Shadows + Bilateral Denoise
        // 2) Half-Res Shadow-Occluded Volumetric God Rays + Lantern Mie Halos + Soft Blur
        // 3) Full-Res Deferred Composite + 20-Step Hierarchical GPU Screen-Space Reflections (SSR)
        // 4) Temporal Anti-Aliasing (TAA Reprojection + 3x3 YCoCg Variance Clipping)
        // 5) 12-Tap Golden-Angle Bokeh Depth of Field (DoF)
        // 6) 3-Tier Wide Creamy Bloom + ACES Filmic Split-Grade Tonemap -> `out_view`
        let post_dof = PostParams {
            dir_and_thresh: [1.0 / self.width as f32, 1.0 / self.height as f32, focus_dist, 0.50 * self.width.max(self.height) as f32 / 1920.0],
            tone: [1.0, 1.0, 0.0, 0.0],
        };
        let post_ex = PostParams { dir_and_thresh: [0.0, 0.0, 1.24, 0.28], tone: [exp_mult, 1.0, 0.0, 0.0] };
        let post_tn = PostParams { dir_and_thresh: [0.0, 0.0, 1.0, 0.16], tone: [exp_mult, 1.0, 0.18, 0.0] };
        self.queue.write_buffer(&self.post_buf_dof, 0, bytemuck::bytes_of(&post_dof));
        self.queue.write_buffer(&self.post_buf_extract, 0, bytemuck::bytes_of(&post_ex));
        self.queue.write_buffer(&self.post_buf_tone, 0, bytemuck::bytes_of(&post_tn));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("post_enc") });

        let run_post = |enc: &mut wgpu::CommandEncoder, pl: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, target: &wgpu::TextureView, clear: bool| {
            let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(pl);
            rp.set_bind_group(0, &self.frame_bg, &[]);
            rp.set_bind_group(1, bg, &[]);
            rp.draw(0..3, 0..1);
        };

        // Pass 1: Half-Res SSGI + HBAO + Contact Shadows + Depth-Aware Bilateral Filter
        run_post(&mut enc, &self.ssgi_contact_pipeline, &self.post_bg_ssgi, &self.gi_a_view, true);
        run_post(&mut enc, &self.bilateral_gi_pipeline, &self.post_bg_gi_blur_h, &self.gi_b_view, true);
        run_post(&mut enc, &self.bilateral_gi_pipeline, &self.post_bg_gi_blur_v, &self.gi_a_view, true);

        // Pass 2: Half-Res Volumetric God Rays + Lantern Mie Halos + Soft Atmospheric Blur
        run_post(&mut enc, &self.volumetric_pipeline, &self.post_bg_vol, &self.vol_a_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_vol_blur_h, &self.vol_b_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_vol_blur_v, &self.vol_a_view, true);

        // Pass 3: Full-Res Deferred Composite + 20-Step Hierarchical GPU SSR (`hdr_lit`)
        run_post(&mut enc, &self.lighting_composite_pipeline, &self.post_bg_composite, &self.hdr_lit_view, true);

        // Pass 4 & 5: Temporal Anti-Aliasing (Ping-Pong) + 12-Tap Golden-Angle Bokeh DoF (`hdr_dof`)
        let write_a = !self.taa_parity.get();
        if write_a {
            run_post(&mut enc, &self.taa_pipeline, &self.post_bg_taa_a, &self.taa_a_view, true);
            run_post(&mut enc, &self.dof_pipeline, &self.post_bg_dof_a, &self.hdr_dof_view, true);
        } else {
            run_post(&mut enc, &self.taa_pipeline, &self.post_bg_taa_b, &self.taa_b_view, true);
            run_post(&mut enc, &self.dof_pipeline, &self.post_bg_dof_b, &self.hdr_dof_view, true);
        }
        self.taa_prev_vp.set(center_cam.view_proj);
        self.taa_prev_shot.set(shot.start);
        self.taa_prev_center.set(sample_center);
        self.taa_step.set(taa_step);
        self.taa_parity.set(write_a);
        self.taa_initialized.set(true);

        // Pass 6: Extract + tight half-res bloom (`bloom_a`)
        run_post(&mut enc, &self.bloom_extract_pipeline, &self.post_bg_extract, &self.bloom_a_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_blur_h, &self.bloom_b_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_blur_v, &self.bloom_a_view, true);
        // Pass 7: Wide dreamy atmospheric quarter-res bloom (`bloom_qa`)
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_q_down, &self.bloom_qb_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_q_blur_v, &self.bloom_qa_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_q_blur_h, &self.bloom_qb_view, true);
        run_post(&mut enc, &self.bloom_blur_pipeline, &self.post_bg_q_blur_v, &self.bloom_qa_view, true);
        // Pass 8: Additive-blend wide halo onto tight bloom (`bloom_a`)
        run_post(&mut enc, &self.accum_pipeline, &self.post_bg_bloom_add, &self.bloom_a_view, false);
        // Pass 9: ACES Filmic Tonemap + Split-Grade + Vignette
        run_post(&mut enc, &self.tonemap_pipeline, &self.post_bg_tone, &self.out_view, true);

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );

        self.queue.submit(Some(enc.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("GPU map_async channel cerrado")??;

        let mapped = slice.get_mapped_range();
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = self.padded_bytes_per_row as usize;
        rgb_out.resize(w * h * 3, 0);
        for y in 0..h {
            let src_row = &mapped[y * stride..y * stride + w * 4];
            let dst_row = &mut rgb_out[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                dst_row[x * 3] = src_row[x * 4];
                dst_row[x * 3 + 1] = src_row[x * 4 + 1];
                dst_row[x * 3 + 2] = src_row[x * 4 + 2];
            }
        }
        drop(mapped);
        self.readback_buf.unmap();
        Ok(())
    }

    /// Render a fast contact sheet (`board.jpg`) + export `cuts.json` and `anclas.json` — 100% pure Rust, ~1–2 seconds!
    pub fn render_board(
        &mut self,
        ir: &SceneIr,
        out_dir: &Path,
        board_jpg: &Path,
    ) -> Result<(usize, f64)> {
        let t0 = Instant::now();
        std::fs::create_dir_all(out_dir)?;
        let (stages, actors, stage_props, stage_map) = self.build_gpu_scene(ir)?;

        let cuts: Vec<ShotCut> = ir.shots.iter().map(|s| ShotCut { name: s.name.clone(), start: s.start, end: s.end }).collect();
        std::fs::write(out_dir.join("cuts.json"), serde_json::to_string_pretty(&cuts)?)?;
        let anchors = self.project_anchors(ir, &stages, &actors, &stage_map);
        std::fs::write(out_dir.join("anclas.json"), serde_json::to_string(&anchors)?)?;

        let mut frames = Vec::new();
        for sh in &ir.shots {
            frames.push(sh.start);
            frames.push((sh.start + sh.end) / 2);
            frames.push(sh.end.saturating_sub(1));
        }

        let mut rgb = Vec::new();
        let mut tiles: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
        for &f in &frames {
            self.render_frame_rgb(ir, &stages, &actors, &stage_props, &stage_map, f, f as f32, 1.0, &mut rgb)?;
            let img = image::RgbImage::from_raw(self.width, self.height, rgb.clone())
                .ok_or_else(|| anyhow::anyhow!("Buffer RGB inválido"))?;
            img.save_with_format(out_dir.join(format!("f{f:04}.jpg")), image::ImageFormat::Jpeg)?;
            tiles.push(rgb.clone());
        }

        // Compose 3-column contact sheet directly in pure Rust!
        let cols = 3usize;
        let rows = (tiles.len() + cols - 1) / cols;
        let tw = (self.width / 2).max(if self.height > self.width { 180 } else { 320 });
        let th = tw * self.height / self.width;
        let mut sheet = image::RgbImage::new(tw * cols as u32, th * rows as u32);
        for (idx, tile_rgb) in tiles.iter().enumerate() {
            let src = image::RgbImage::from_raw(self.width, self.height, tile_rgb.clone()).unwrap();
            let resized = image::imageops::resize(&src, tw, th, image::imageops::FilterType::Triangle);
            let cx = (idx % cols) as u32 * tw;
            let cy = (idx / cols) as u32 * th;
            image::imageops::overlay(&mut sheet, &resized, cx as i64, cy as i64);
        }
        if let Some(p) = board_jpg.parent() {
            std::fs::create_dir_all(p)?;
        }
        sheet.save_with_format(board_jpg, image::ImageFormat::Jpeg)?;
        Ok((frames.len(), t0.elapsed().as_secs_f64()))
    }

    /// Render a single frame (optional 2D overlays + subs) directly to PNG in pure Rust (< 250ms)!
    pub fn render_single_frame_png(
        &mut self,
        ir: &SceneIr,
        frame: u32,
        out_png: &Path,
        track: Option<&CompiledTrack>,
        words: &[WordTiming],
        subtitles: bool,
    ) -> Result<f64> {
        let t0 = Instant::now();
        let (stages, actors, stage_props, stage_map) = self.build_gpu_scene(ir)?;
        let mut rgb = Vec::new();
        self.render_frame_rgb(ir, &stages, &actors, &stage_props, &stage_map, frame, frame as f32, 1.0, &mut rgb)?;

        if track.is_some() || subtitles {
            let ov = OverlayRenderer::new()?;
            let grade = track.map(|t| GradeParams::from_spec(&t.grade)).unwrap_or_default();
            overlay_rgb_frame_in_place(&ov, &mut rgb, self.width, self.height, frame, track, words, subtitles, &grade)?;
        }
        if let Some(p) = out_png.parent() {
            std::fs::create_dir_all(p)?;
        }
        let img = image::RgbImage::from_raw(self.width, self.height, rgb)
            .ok_or_else(|| anyhow::anyhow!("Buffer RGB inválido"))?;
        img.save_with_format(out_png, image::ImageFormat::Png)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// 100% PURE-RUST END-TO-END STREAMING PIPELINE:
    /// GPU wgpu 3D render -> Rust 2D grade + SVG overlays/subtitles -> OS pipe -> FFmpeg NVENC + audio mux!
    /// ZERO Python, ZERO Blender, ZERO temp JPEGs on disk!
    #[allow(clippy::too_many_arguments)]
    pub fn stream_render_and_compose(
        &mut self,
        ir: &SceneIr,
        work_meta_dir: &Path,
        source_dir: &Path,
        audio_wav: Option<&Path>,
        out_mp4: &Path,
        encoder: VideoEncoder,
        subtitles: bool,
        want_graphics: bool,
    ) -> Result<(u32, f64, u64)> {
        let t0 = Instant::now();
        std::fs::create_dir_all(work_meta_dir)?;
        let (stages, actors, stage_props, stage_map) = self.build_gpu_scene(ir)?;

        // Write cuts.json + exact 3D->2D projected anclas.json
        let cuts: Vec<ShotCut> = ir.shots.iter().map(|s| ShotCut { name: s.name.clone(), start: s.start, end: s.end }).collect();
        std::fs::write(work_meta_dir.join("cuts.json"), serde_json::to_string_pretty(&cuts)?)?;
        let anchors = self.project_anchors(ir, &stages, &actors, &stage_map);
        std::fs::write(work_meta_dir.join("anclas.json"), serde_json::to_string(&anchors)?)?;

        // Compile 2D overlays & word timings using the freshly projected anchors!
        let raw_words = xrust3d_core::load_words(source_dir)?;
        let initial_words = xrust3d_core::prepare_words(&raw_words, ir.end, None)?;
        let canvas = if self.height > self.width { [1080, 1920] } else { [1920, 1080] };
        let track = if want_graphics {
            xrust3d_core::compile_track(source_dir, work_meta_dir, ir.end, &initial_words, Some(canvas))?
        } else {
            None
        };
        let final_words = if let Some(tr) = &track {
            xrust3d_core::prepare_words(&raw_words, ir.end, Some(&tr.colors))?
        } else {
            initial_words
        };
        let grade = track.as_ref().map(|t| GradeParams::from_spec(&t.grade)).unwrap_or_default();
        let overlay = OverlayRenderer::new()?;

        println!(
            "[xrust3d-render3d] GPU={} | {} ({}x{}, {}f, 100% Rust wgpu+resvg+NVENC)",
            self.adapter_name, ir.output, self.width, self.height, ir.end
        );

        let w = self.width;
        let h = self.height;
        let delivery = ir.output_fps.unwrap_or(ir.fps);
        let rate = delivery / ir.fps;
        let span = 1.0 / rate as f32;
        let total = ir.end * rate;
        let output_cuts: Vec<ShotCut> = cuts.iter().map(|c| ShotCut {
            name: c.name.clone(), start: c.start * rate, end: c.end * rate
        }).collect();
        std::fs::write(work_meta_dir.join("cuts_output.json"), serde_json::to_string_pretty(&output_cuts)?)?;
        println!("[xrust3d-render3d] Salida {delivery} fps, {total} fotogramas");
        let batch_sz: usize = 16;
        let mut batch_bufs: Vec<Vec<u8>> = (0..batch_sz)
            .map(|_| vec![0u8; (w * h * 3) as usize])
            .collect();
        let mut batch_start: u32 = u32::MAX;

        use rayon::prelude::*;

        let stats = encode_video_frames_from_callback(
            w,
            h,
            delivery,
            total,
            audio_wav,
            out_mp4,
            encoder,
            |f, frame_rgb| {
                if batch_start == u32::MAX || f >= batch_start + batch_sz as u32 {
                    batch_start = f;
                    let count = ((total - f) as usize).min(batch_sz);
                    // 1) Sequential high-speed RTX 4060 GPU render for batch
                    for k in 0..count {
                        let index = f + k as u32;
                        let source = index / rate;
                        // Sample evenly on both sides of each authored frame. Never blend across a cut.
                        let center = (index as f32 + 0.5) * span - 0.5;
                        self.render_frame_rgb(
                            ir,
                            &stages,
                            &actors,
                            &stage_props,
                            &stage_map,
                            source,
                            center,
                            span,
                            &mut batch_bufs[k],
                        )?;
                    }
                    // 2) Parallel multi-core Rust whip-pan cut transition FX + color grade + resvg 2D overlay & subtitles!
                    let tr_ref = track.as_ref();
                    let words_ref = &final_words;
                    let ov_ref = &overlay;
                    let gr_ref = &grade;
                    let shots_ref = &ir.shots;
                    batch_bufs[..count]
                        .par_iter_mut()
                        .enumerate()
                        .try_for_each(|(k, rgb)| -> Result<()> {
                            let cur_f = (batch_start + k as u32) / rate;
                            // Smooth 2–3 frame directional whip-blur on explicit shot transitions (applied BEFORE crisp 2D subs!)
                            for sh in shots_ref {
                                if let Some(t_kind) = sh.transition.as_deref() {
                                    if cur_f >= sh.start && cur_f < sh.start + 3 {
                                        let amt = match cur_f - sh.start {
                                            0 => 1.0,
                                            1 => 0.55,
                                            _ => 0.22,
                                        };
                                        apply_transition_fx_rgb24(rgb, w, h, t_kind, amt);
                                        break;
                                    } else if sh.start >= 2 && cur_f + 2 >= sh.start && cur_f < sh.start {
                                        let amt = if cur_f + 1 == sh.start { 0.85 } else { 0.38 };
                                        apply_transition_fx_rgb24(rgb, w, h, t_kind, amt);
                                        break;
                                    }
                                }
                            }
                            overlay_rgb_frame_in_place(
                                ov_ref,
                                rgb,
                                w,
                                h,
                                cur_f,
                                tr_ref,
                                words_ref,
                                subtitles,
                                gr_ref,
                            )?;
                            Ok(())
                        })?;
                }
                let slot = (f - batch_start) as usize;
                frame_rgb.copy_from_slice(&batch_bufs[slot]);
                if f > 0 && (f % 300 == 0 || f + 1 == total) {
                    let dt = t0.elapsed().as_secs_f64();
                    let fps_now = (f + 1) as f64 / dt.max(0.001);
                    println!("[xrust3d-render3d]   {}/{total} ({:.1} fps, {:.1}s)", f + 1, fps_now, dt);
                }
                Ok(())
            },
        )?;

        Ok((total, t0.elapsed().as_secs_f64(), stats.bytes_written))
    }
}
