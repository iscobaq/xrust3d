mod accents;
mod acting;
pub mod alive;
mod speech;
pub mod academy_textures;
pub mod academy_world;
pub mod anim;
mod bounce;
mod batch;
pub mod cast;
pub mod continuity;
pub mod ik;
pub mod materials;
pub mod mesh;
pub mod models;
pub mod objects;
pub mod physics;
pub mod rig;
mod shade;
mod fabrica;
pub mod flames;
pub mod flow;
mod glb;
pub mod drawing;
pub mod critter;
pub mod label;
pub mod live;
pub mod isco;
pub mod star_village;
pub mod surroundings;
pub mod ugc_hair;
mod unido;
pub mod vecino;
mod wardrobe;
pub mod vfx;
pub mod weather;
pub mod worlds;

use anim::{
    estimate_shutter_samples, eval_actor_pose_ik, eval_camera, eval_camera_jittered,
    eval_stage_prop_pose, halton_jitter, project_world_to_canvas, shutter_samples_for,
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use cast::{build_actor, compute_bones, BoneId, BuiltActor, MeshPiece};
use glam::{Mat4, Vec3};
use batch::{Batch, DrawList, Frustum, Instances, Still};
use objects::SceneMotion;
use shade::{Lamp, ShadowView, Target, WideUniform};
use physics::{eval_pendulum_sway, SecondaryTrack, SecondaryPose, StageWind};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wgpu::util::DeviceExt;
use worlds::{build_stage, build_stage_prop_meshes, BuiltStage, StageLighting};
use xrust3d_core::drawing::On;
use xrust3d_core::plan::{ResolvedStageProp, Rig};
use xrust3d_core::{AnchorTrackFile, CompiledTrack, SceneIr, StudioPaths, WordTiming};
use xrust3d_render2d::{
    apply_transition_fx_rgb24, encode_video_frames_from_callback_depth, overlay_rgb_frame_in_place,
    GradeParams, OverlayRenderer, VideoEncoder,
};
use materials::{MaterialSpec, TextureCache};
use mesh::{load_rig_head_from_glb, trs_deg, RigHeadMeshes, Vertex};

const SHADOW_RES: u32 = 4096;
const MSAA_SAMPLES: u32 = 4;

/// A submitted copy can be mapped while the CPU records the next frame.
struct PendingFrame {
    submission: wgpu::SubmissionIndex,
    mapped: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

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
    style: [f32; 4],
    air: [f32; 4],
    bank: [f32; 4],
    rim_cfg: [f32; 4],
    polish: [f32; 4],
    cutaway: [f32; 4],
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
    pbr2: [f32; 4],
    look: [f32; 4],
    /// Eyes of a face (`MaterialSpec::live`), or how the wind carries an object.
    live: [[f32; 4]; 3],
    mouth: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PostParams {
    dir_and_thresh: [f32; 4],
    tone: [f32; 4],
    /// Look of the shot: kind, amount, wipe and who it is for (`fs_tonemap`).
    look: [f32; 4],
}

struct GpuMesh {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    mat: MaterialSpec,
    local_mat: Mat4,
    sphere: (Vec3, f32),
    /// Lighter versions for the far copies of a crowd.
    lighter: Vec<(wgpu::Buffer, wgpu::Buffer, u32)>,
}

impl GpuMesh {
    fn buffers(device: &wgpu::Device, m: &mesh::CpuMesh) -> (wgpu::Buffer, wgpu::Buffer, u32) {
        let make = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        (
            make("vbuf", bytemuck::cast_slice(&m.vertices), wgpu::BufferUsages::VERTEX),
            make("ibuf", bytemuck::cast_slice(&m.indices), wgpu::BufferUsages::INDEX),
            m.indices.len() as u32,
        )
    }

    /// Same mesh with lighter versions, for props with thousands of copies.
    fn for_crowd(device: &wgpu::Device, p: &MeshPiece) -> Option<Self> {
        let mut gm = Self::from_piece(device, p)?;
        // Cut-out leaves live in their texture: merging vertices would tear them.
        if p.mat.alpha_cutoff <= 0.0 && p.mesh.indices.len() > 900 {
            gm.lighter = batch::DETAIL.iter().filter_map(|&c| batch::lighter(&p.mesh, c)).map(|m| Self::buffers(device, &m)).collect();
        }
        if std::env::var_os("XRUST3D_DATOS").is_some() && !gm.lighter.is_empty() {
            eprintln!("[datos] {} triángulos -> {:?}", gm.index_count / 3, gm.lighter.iter().map(|l| l.2 / 3).collect::<Vec<_>>());
        }
        Some(gm)
    }

    fn from_piece(device: &wgpu::Device, p: &MeshPiece) -> Option<Self> {
        if p.mesh.vertices.is_empty() || p.mesh.indices.is_empty() {
            return None;
        }
        let (vbuf, ibuf, index_count) = Self::buffers(device, &p.mesh);
        Some(Self {
            vbuf,
            ibuf,
            index_count,
            mat: p.mat.clone(),
            local_mat: p.local_mat,
            sphere: batch::sphere(&p.mesh.vertices),
            lighter: Vec::new(),
        })
    }
}

/// One GPU allocation per animated primitive. Negative scale may reverse winding,
/// so retain the previous index order and update it only when needed.
struct DynamicMesh {
    gpu: GpuMesh,
    indices: Vec<u32>,
}

impl DynamicMesh {
    fn upload(device: &wgpu::Device, queue: &wgpu::Queue, pool: &mut Vec<Self>, index: usize, p: MeshPiece) {
        let v = bytemuck::cast_slice(&p.mesh.vertices);
        let i = bytemuck::cast_slice(&p.mesh.indices);
        if let Some(slot) = pool.get_mut(index).filter(|s| s.gpu.vbuf.size() >= v.len() as u64 && s.gpu.ibuf.size() >= i.len() as u64) {
            queue.write_buffer(&slot.gpu.vbuf, 0, v);
            if slot.indices != p.mesh.indices {
                queue.write_buffer(&slot.gpu.ibuf, 0, i);
                slot.indices = p.mesh.indices;
            }
            slot.gpu.index_count = slot.indices.len() as u32;
            slot.gpu.local_mat = p.local_mat;
            slot.gpu.sphere = batch::sphere(&p.mesh.vertices);
            slot.gpu.mat = p.mat;
            return;
        }
        let make = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents, usage: usage | wgpu::BufferUsages::COPY_DST,
        });
        let gpu = GpuMesh {
            vbuf: make("skinned_vertices", v, wgpu::BufferUsages::VERTEX),
            ibuf: make("skinned_indices", i, wgpu::BufferUsages::INDEX),
            index_count: p.mesh.indices.len() as u32,
            mat: p.mat,
            local_mat: p.local_mat,
            sphere: batch::sphere(&p.mesh.vertices),
            lighter: Vec::new(),
        };
        let slot = Self { gpu, indices: p.mesh.indices };
        if index == pool.len() { pool.push(slot); } else { pool[index] = slot; }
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
    voice: speech::Voice,
    secondary: Option<RefCell<SecondaryTrack>>,
    wrist_gpu: Option<(GpuMesh, Option<GpuMesh>)>,
    hand_props: Vec<(BoneId, Option<[u32; 2]>, Vec<GpuMesh>)>,
}

struct GpuStageProp {
    spec_idx: usize,
    stage_idx: usize,
    meshes: std::sync::Arc<Vec<GpuMesh>>,
    /// Animated / skinned GLB clips evaluated smoothly per sub-frame.
    anim_glbs: Vec<(glb::Playback, Mat4)>,
    dynamic: RefCell<Vec<DynamicMesh>>,
    /// Pieces of a `shatter` prop.
    chunks: Vec<Vec<GpuMesh>>,
    /// Colour, energy and centre of the light a glowing model casts.
    glow: Option<([f32; 4], f32, Vec3)>,
    /// Many copies that never move: where they are, and each mesh ready to draw.
    still: Option<(Vec<Mat4>, Vec<Still>)>,
}

struct GpuScene {
    id: u64,
    still: Vec<DrawUniform>,
    stages: Vec<GpuStage>,
    actors: Vec<GpuActor>,
    stage_props: Vec<GpuStageProp>,
    stage_map: HashMap<String, usize>,
    motion: SceneMotion,
    flames: flames::Flames,
}

/// Copies whose far ones may use lighter meshes: thousands of them, or any group in a large set.
fn is_crowd(ir: &SceneIr, sp: &ResolvedStageProp) -> bool {
    let large = || ir.lights.get(&sp.set).is_some_and(|l| l.iter().any(|(_, k)| k.shadow_reach.is_some_and(|r| r > 0.0)));
    sp.copies.as_ref().is_some_and(|c| c.count as usize > batch::CROWD || (c.count >= 8 && large()))
}

fn prop_visible(ir: &SceneIr, sp: &GpuStageProp, frame: u32) -> bool {
    ir.stage_props[sp.spec_idx].window.is_none_or(|[a, b]| frame >= a && frame < b)
}

/// Light cast by the brightest part of a glowing model. Repeated props would flood the scene, so
/// they glow without lighting it.
fn model_glow(ir: &SceneIr, sp: &ResolvedStageProp) -> Option<([f32; 4], f32, Vec3)> {
    if sp.copies.is_some() {
        return None;
    }
    let parts = ir.models.get(sp.kind.strip_prefix("model:")?)?;
    let p = parts.iter().filter(|p| p.glow > 0.0).max_by(|a, b| a.glow.total_cmp(&b.glow))?;
    Some((materials::hex_linear(&p.color), (p.glow as f32 * 0.7).min(3.0), Vec3::from(p.loc.map(|v| v as f32))))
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

impl DrawUniform {
    /// Material part, still without a place.
    fn of(mat: &MaterialSpec) -> Self {
        let tex_mode = match (mat.texture.is_some(), mat.emissive_tex.is_some()) {
            (false, false) => 0.0,
            (true, false) => 1.0,
            (true, true) => 2.0,
            (false, true) => 3.0,
        };
        let alpha_mode = if mat.is_transparent {
            2.0
        } else if mat.is_decal {
            1.0
        } else {
            0.0
        };
        DrawUniform {
            model: [[0.0; 4]; 4],
            normal_mat: [[0.0; 4]; 4],
            base_color: mat.base_color,
            emissive: mat.emissive,
            pbr: [mat.roughness, mat.metallic, tex_mode, alpha_mode],
            surface_fx: [mat.surface as f32, mat.detail_scale, mat.wetness, mat.clearcoat],
            pbr2: [
                if mat.normal_tex.is_some() { 1.0 } else { 0.0 },
                mat.normal_scale,
                if mat.orm_tex.is_some() { 1.0 } else { 0.0 },
                mat.alpha_cutoff,
            ],
            look: [
                if mat.realistic { 1.0 } else { 0.0 },
                if mat.surface == materials::surface::CELESTIAL { 1.0 } else { 0.0 },
                mat.sketch,
                if matches!(mat.surface, materials::surface::WAX_LINE | materials::surface::WAX_FILL) { mat.reveal } else { f32::from(u8::from(mat.cast)) },
            ],
            live: mat.live,
            mouth: mat.mouth,
        }
    }

    fn at(self, m: &Mat4) -> Self {
        Self { model: m.to_cols_array_2d(), normal_mat: m.inverse().transpose().to_cols_array_2d(), ..self }
    }

    /// Something the wind carries; heights are in the world.
    fn swayed(mut self, [x, y, foot, slope, flutter, phase]: &[f32; 6]) -> Self {
        self.live[0] = [*x, *y, *foot, *slope];
        self.live[1][0] = *flutter;
        self.live[1][1] = *phase;
        self
    }

    /// A sheet that gives way: the numbers travel in the corner of the normal matrix nobody reads.
    fn bent(mut self, [across, along, ripple, phase, waves]: &[f32; 5]) -> Self {
        self.normal_mat[3] = [*across, *along, *ripple, *phase];
        self.normal_mat[2][3] = *waves;
        self
    }
}

/// One mesh drawn once per matrix.
struct DrawCmd<'a> {
    mesh: &'a GpuMesh,
    mats: Vec<Mat4>,
    /// How each copy bends, if it can.
    bends: Vec<[f32; 5]>,
    sways: Vec<[f32; 6]>,
    /// Copies that never move, instead of `mats`.
    still: Option<&'a Still>,
    mat_override: Option<MaterialSpec>,
    /// Prop whose copies these are, one matrix each.
    owner: Option<usize>,
    /// Thousands of copies: far ones may be simplified.
    crowd: bool,
}

impl<'a> DrawCmd<'a> {
    fn one(mesh: &'a GpuMesh, mat: Mat4, mat_override: Option<MaterialSpec>) -> Self {
        Self { mesh, mats: vec![mat], bends: Vec::new(), sways: Vec::new(), still: None, mat_override, owner: None, crowd: false }
    }

    fn mat(&self) -> &MaterialSpec {
        self.mat_override.as_ref().unwrap_or(&self.mesh.mat)
    }
}

/// Shadow maps of a large set.
struct WideMaps {
    far: wgpu::TextureView,
    far_layers: Vec<wgpu::TextureView>,
    lamps: wgpu::TextureView,
    lamp_faces: Vec<wgpu::TextureView>,
}

impl WideMaps {
    fn new(device: &wgpu::Device, far_res: u32, lamp_res: u32) -> Self {
        let make = |label, res, layers: u32, dimension| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let layer = |base_array_layer| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            };
            let all = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(dimension), ..Default::default() });
            (all, (0..layers).map(layer).collect::<Vec<_>>())
        };
        let (far, far_layers) = make("far_shadows", far_res, shade::CASCADES as u32, wgpu::TextureViewDimension::D2Array);
        let (lamps, lamp_faces) = make("lamp_shadows", lamp_res, shade::LAMP_SLOTS as u32 * 6, wgpu::TextureViewDimension::CubeArray);
        Self { far, far_layers, lamps, lamp_faces }
    }
}

/// The slow compiler built into Windows, or the one of the Windows SDK when it is installed.
/// `WGPU_DX12_COMPILER=fxc|dxc` decides over `quick`.
fn shader_compiler(quick: bool) -> wgpu::Dx12Compiler {
    let quick = std::env::var("WGPU_DX12_COMPILER").map_or(quick, |v| v.eq_ignore_ascii_case("dxc"));
    if !quick {
        return wgpu::Dx12Compiler::Fxc;
    }
    let dir = Path::new(r"C:\Program Files (x86)\Windows Kits\10\Redist\D3D\x64");
    let [dxc, dxil] = ["dxcompiler.dll", "dxil.dll"].map(|f| dir.join(f));
    if !dxc.is_file() || !dxil.is_file() {
        return wgpu::Dx12Compiler::Fxc;
    }
    wgpu::Dx12Compiler::DynamicDxc { dxc_path: dxc.to_string_lossy().into(), dxil_path: dxil.to_string_lossy().into() }
}

/// Distance between the uniforms of two shadow views.
const VIEW_STRIDE: u64 = 256;

fn shadow_map_entry(binding: u32, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension, multisampled: false },
        count: None,
    }
}

fn frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    [cam, lights, contacts, wide]: [&wgpu::Buffer; 4],
    shadow: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    maps: &WideMaps,
) -> wgpu::BindGroup {
    let tex = wgpu::BindingResource::TextureView;
    let entries = [
        cam.as_entire_binding(),
        lights.as_entire_binding(),
        tex(shadow),
        wgpu::BindingResource::Sampler(sampler),
        contacts.as_entire_binding(),
        wide.as_entire_binding(),
        tex(&maps.far),
        tex(&maps.lamps),
    ];
    let entries: Vec<_> = (0u32..).zip(entries).map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("frame_bg"), layout, entries: &entries })
}

// Preview, live playback and export must honor the same plan, even without CLI overrides.
fn scene_grade(ir: &SceneIr, track: Option<&CompiledTrack>) -> GradeParams {
    use xrust3d_core::plan::Finish;
    match ir.finish {
        Finish::Original | Finish::Master | Finish::Isco => GradeParams::default(),
        _ => track.map(|t| GradeParams::from_spec(&t.grade)).unwrap_or_default(),
    }
}

pub struct Render3dEngine {
    output: VideoEncoder,
    device: wgpu::Device,
    queue: wgpu::Queue,
    width: u32,
    height: u32,
    adapter_name: String,

    shadow_pipeline: wgpu::RenderPipeline,
    lamp_shadow_pipeline: wgpu::RenderPipeline,
    alpha_shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    decal_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    flame_pipeline: wgpu::RenderPipeline,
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

    draw_bgl: wgpu::BindGroupLayout,
    frame_bgl: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    instances: RefCell<Instances>,
    flame_vertices: RefCell<Option<wgpu::Buffer>>,
    /// `XRUST3D_DATOS=1`: print what every frame draws.
    stats: bool,
    /// Uniforms of every shadow view of a sub-frame, one per slot.
    shadow_view_buf: wgpu::Buffer,
    wide_buf: wgpu::Buffer,
    wide: Option<WideMaps>,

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
    post_bg_dof_clean: wgpu::BindGroup,
    post_bg_extract: wgpu::BindGroup,
    post_bg_blur_h: wgpu::BindGroup,
    post_bg_blur_v: wgpu::BindGroup,
    post_bg_q_down: wgpu::BindGroup,
    post_bg_q_blur_h: wgpu::BindGroup,
    post_bg_q_blur_v: wgpu::BindGroup,
    post_bg_bloom_add: wgpu::BindGroup,
    post_bg_tone: wgpu::BindGroup,
    post_bg_clean: wgpu::BindGroup,
    post_bg_clean_a: wgpu::BindGroup,
    post_bg_clean_b: wgpu::BindGroup,
    post_bg_clean_dof: wgpu::BindGroup,

    // TAA Temporal Reprojection State (auto-resets on shot cuts & board jumps!)
    /// Render only these authored frames (first, one past the last) when making a video.
    pub only: Option<[u32; 2]>,
    taa_prev_vp: Cell<Mat4>,
    taa_prev_scene: Cell<u64>,
    taa_prev_shot: Cell<u32>,
    taa_prev_center: Cell<f32>,
    taa_step: Cell<u32>,
    taa_parity: Cell<bool>,
    taa_initialized: Cell<bool>,

    textures: TextureCache,
    /// Where the eyes are on each face already loaded.
    eyes: HashMap<String, alive::Eyes>,
    rig_heads: HashMap<String, RigHeadMeshes>,
    weather_rain_mesh: GpuMesh,
    weather_snow_mesh: GpuMesh,
    weather_spark_mesh: GpuMesh,
    paths: StudioPaths,
}

impl Render3dEngine {
    /// Engine for final videos: always the same compiler, so that a re-render matches.
    pub fn new(paths: &StudioPaths, width: u32, height: u32) -> Result<Self> {
        Self::with_compiler(paths, width, height, false, VideoEncoder::Auto)
    }

    /// Engine for previews: starts several seconds sooner. Pictures differ by rounding only.
    pub fn quick(paths: &StudioPaths, width: u32, height: u32) -> Result<Self> {
        Self::with_compiler(paths, width, height, true, VideoEncoder::Auto)
    }

    fn select_adapter(quick: bool) -> Result<wgpu::Adapter> {
        // Avoid loading non-selected driver stacks on Windows. Some configurations
        // crash while enumerating Vulkan, even when the resulting device is DX12.
        let native = if cfg!(windows) { wgpu::Backends::DX12 } else { wgpu::Backends::PRIMARY };
        let backends = wgpu::Backends::from_env().unwrap_or(native);
        let mut backend_options = wgpu::BackendOptions::default();
        backend_options.dx12.shader_compiler = shader_compiler(quick);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            backend_options,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("No se encontró GPU compatible con wgpu ({backends:?})"))?;

        Ok(adapter)
    }

    /// Check format support on the same adapter selected for rendering, without compiling WGSL.
    pub fn probe_adapter() -> Result<serde_json::Value> {
        let adapter = Self::select_adapter(true)?;
        let info = adapter.get_info();
        let formats = [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Depth32Float,
                       wgpu::TextureFormat::Rgba8UnormSrgb];
        let mut supported = serde_json::Map::new();
        for format in formats {
            let features = adapter.get_texture_format_features(format);
            let required = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
            supported.insert(format!("{format:?}"), features.allowed_usages.contains(required).into());
        }
        Ok(serde_json::json!({
            "name": info.name, "backend": format!("{:?}", info.backend),
            "type": format!("{:?}", info.device_type),
            "max_texture_dimension_2d": adapter.limits().max_texture_dimension_2d,
            "formats": supported,
        }))
    }

    pub fn with_compiler(paths: &StudioPaths, width: u32, height: u32, quick: bool, output: VideoEncoder) -> Result<Self> {
        let (entry, format) = match output {
            VideoEncoder::Master10 => ("fs_master", wgpu::TextureFormat::Rgb10a2Unorm),
            VideoEncoder::Alpha => ("fs_alpha", wgpu::TextureFormat::Rgba8UnormSrgb),
            _ => ("fs_tonemap", wgpu::TextureFormat::Rgba8UnormSrgb),
        };
        let adapter = Self::select_adapter(quick)?;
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
                shadow_map_entry(6, wgpu::TextureViewDimension::D2Array),
                shadow_map_entry(7, wgpu::TextureViewDimension::CubeArray),
            ],
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw_bgl"),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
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
                binding: 8,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(80),
                },
                count: None,
            }],
        });

        let shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_pl_layout"),
            bind_group_layouts: &[&shadow_frame_bgl, &draw_bgl],
            push_constant_ranges: &[],
        });

        let alpha_shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("alpha_shadow_pl_layout"),
            bind_group_layouts: &[&shadow_frame_bgl, &draw_bgl, &tex_bgl],
            push_constant_ranges: &[],
        });

        let sky_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_pl_layout"),
            bind_group_layouts: &[&frame_bgl],
            push_constant_ranges: &[],
        });

        let main_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main_pl_layout"),
            bind_group_layouts: &[&frame_bgl, &draw_bgl, &tex_bgl],
            push_constant_ranges: &[],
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

        let vbufs = &[vertex_layout];
        // Compiling the shaders is most of the start-up time: every pipeline gets its own thread.
        let [shadow_pipeline, lamp_shadow_pipeline, alpha_shadow_pipeline, sky_pipeline, opaque_pipeline, decal_pipeline, transparent_pipeline, flame_pipeline, accum_pipeline, ssgi_contact_pipeline, bilateral_gi_pipeline, volumetric_pipeline, lighting_composite_pipeline, taa_pipeline, dof_pipeline, bloom_extract_pipeline, bloom_blur_pipeline, tonemap_pipeline] = std::thread::scope(|s| {
            let shadow_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow_pipeline"),
                layout: Some(&shadow_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow"),
                    buffers: vbufs,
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
            }));

            let lamp_shadow_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("lamp_shadow_pipeline"),
                layout: Some(&shadow_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow"),
                    buffers: vbufs,
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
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
            }));

            let alpha_shadow_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("alpha_shadow_pipeline"),
                layout: Some(&alpha_shadow_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_alpha"),
                    buffers: vbufs,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_shadow_alpha"),
                    targets: &[],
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
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            }));

            let sky_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            }));

            let opaque_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("opaque_pipeline"),
                layout: Some(&main_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: vbufs,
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
            }));

            let decal_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("decal_pipeline"),
                layout: Some(&main_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: vbufs,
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
            }));

            let transparent_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("transparent_pipeline"),
                layout: Some(&main_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: vbufs,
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
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            }));

            let flame_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("flame_pipeline"),
                layout: Some(&main_pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_flame"),
                    buffers: vbufs,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_flame"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState {
                                // Premultiplied colour; the alpha plane keeps distances for the depth of field.
                                color: wgpu::BlendComponent::OVER,
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::Constant,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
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
                    bias: wgpu::DepthBiasState { constant: 0, slope_scale: 0.0, clamp: 0.0 },
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            }));

            let accum_pipeline = s.spawn(|| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            }));

            let ssgi_contact_pipeline = s.spawn(|| make_post("ssgi_contact", "fs_ssgi_contact", wgpu::TextureFormat::Rgba16Float));
            let bilateral_gi_pipeline = s.spawn(|| make_post("bilateral_gi", "fs_bilateral_gi", wgpu::TextureFormat::Rgba16Float));
            let volumetric_pipeline = s.spawn(|| make_post("volumetric", "fs_volumetric", wgpu::TextureFormat::Rgba16Float));
            let lighting_composite_pipeline = s.spawn(|| make_post("lighting_composite", "fs_lighting_composite", wgpu::TextureFormat::Rgba16Float));
            let taa_pipeline = s.spawn(|| make_post("taa", "fs_taa", wgpu::TextureFormat::Rgba16Float));
            let dof_pipeline = s.spawn(|| make_post("dof", "fs_dof", wgpu::TextureFormat::Rgba16Float));
            let bloom_extract_pipeline = s.spawn(|| make_post("bloom_extract", "fs_bloom_extract", wgpu::TextureFormat::Rgba16Float));
            let bloom_blur_pipeline = s.spawn(|| make_post("bloom_blur", "fs_bloom_blur", wgpu::TextureFormat::Rgba16Float));
            let tonemap_pipeline = s.spawn(|| make_post("tonemap", entry, format));
            [shadow_pipeline, lamp_shadow_pipeline, alpha_shadow_pipeline, sky_pipeline, opaque_pipeline, decal_pipeline, transparent_pipeline, flame_pipeline, accum_pipeline, ssgi_contact_pipeline, bilateral_gi_pipeline, volumetric_pipeline, lighting_composite_pipeline, taa_pipeline, dof_pipeline, bloom_extract_pipeline, bloom_blur_pipeline, tonemap_pipeline].map(|p| p.join().expect("pipeline"))
        });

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
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buf"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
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
        let shadow_view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_view_buf"),
            size: VIEW_STRIDE * (1 + shade::CASCADES + shade::LAMP_SLOTS * 6) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wide_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wide_buf"),
            size: std::mem::size_of::<WideUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_frame_bg"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &shadow_view_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(80),
                }),
            }],
        });
        // Stand-ins until a scene asks for far shadows or lamps.
        let no_wide = WideMaps::new(&device, 1, 1);
        let frame_bg = frame_bind_group(
            &device, &frame_bgl, [&cam_buf, &lights_buf, &contacts_buf, &wide_buf], &shadow_view, &shadow_sampler, &no_wide,
        );
        let instances = RefCell::new(Instances::new(&device, &draw_bgl, 0, 0));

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
        let post_buf_accum = mk_post_buf(PostParams { dir_and_thresh: [0.0; 4], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_gi_half = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / bw as f32, 1.0 / bh as f32, 0.0, 0.0],
            tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4]
        });
        let post_buf_gi_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.35 / bw as f32, 0.0, 0.0, 0.0], tone: [1.0; 4], look: [0.0; 4] });
        let post_buf_gi_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.35 / bh as f32, 0.0, 0.0], tone: [1.0; 4], look: [0.0; 4] });
        let post_buf_vol_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.8 / bw as f32, 0.0, 0.0, 0.0], tone: [1.0; 4], look: [0.0; 4] });
        let post_buf_vol_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.8 / bh as f32, 0.0, 0.0], tone: [1.0; 4], look: [0.0; 4] });
        let post_buf_full_inv = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / width as f32, 1.0 / height as f32, 0.0, 0.0],
            tone: [1.0; 4], look: [0.0; 4]
        });
        let post_buf_dof = mk_post_buf(PostParams {
            dir_and_thresh: [1.0 / width as f32, 1.0 / height as f32, 4.5, 0.55],
            tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4]
        });
        let post_buf_extract = mk_post_buf(PostParams { dir_and_thresh: [0.0, 0.0, 1.08, 0.32], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_blur_h = mk_post_buf(PostParams { dir_and_thresh: [1.2 / bw as f32, 0.0, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 1.2 / bh as f32, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_q_blur_h = mk_post_buf(PostParams { dir_and_thresh: [2.1 / qw as f32, 0.0, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_q_blur_v = mk_post_buf(PostParams { dir_and_thresh: [0.0, 2.1 / qh as f32, 1.0, 0.0], tone: [1.0, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_bloom_add = mk_post_buf(PostParams { dir_and_thresh: [0.0; 4], tone: [0.88, 1.0, 0.0, 0.0], look: [0.0; 4] });
        let post_buf_tone = mk_post_buf(PostParams { dir_and_thresh: [0.0, 0.0, 1.0, 0.24], tone: [1.0, 1.0, 0.14, 0.0], look: [0.0; 4] });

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
        let post_bg_dof_clean = mk_post_bg4(&hdr_lit_view, &hdr_lit_view, &hdr_lit_view, &hdr_lit_view, &post_buf_dof);
        let post_bg_extract = mk_post_bg4(&hdr_dof_view, &hdr_dof_view, &hdr_dof_view, &hdr_dof_view, &post_buf_extract);
        let post_bg_blur_h = mk_post_bg4(&bloom_a_view, &bloom_a_view, &bloom_a_view, &bloom_a_view, &post_buf_blur_h);
        let post_bg_blur_v = mk_post_bg4(&bloom_b_view, &bloom_b_view, &bloom_b_view, &bloom_b_view, &post_buf_blur_v);
        let post_bg_q_down = mk_post_bg4(&bloom_a_view, &bloom_a_view, &bloom_a_view, &bloom_a_view, &post_buf_q_blur_h);
        let post_bg_q_blur_h = mk_post_bg4(&bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &post_buf_q_blur_h);
        let post_bg_q_blur_v = mk_post_bg4(&bloom_qb_view, &bloom_qb_view, &bloom_qb_view, &bloom_qb_view, &post_buf_q_blur_v);
        let post_bg_bloom_add = mk_post_bg4(&bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &bloom_qa_view, &post_buf_bloom_add);
        // A clean finish never binds a bloom texture left over from an earlier shot.
        let clean_bg = |color: &wgpu::TextureView| {
            mk_post_bg4(color, color, &gbuf_center_view, &hdr_accum_view, &post_buf_tone)
        };
        let post_bg_clean = clean_bg(&hdr_lit_view);
        let post_bg_clean_a = clean_bg(&taa_a_view);
        let post_bg_clean_b = clean_bg(&taa_b_view);
        let post_bg_clean_dof = clean_bg(&hdr_dof_view);
        let post_bg_tone = mk_post_bg4(&hdr_dof_view, &bloom_a_view, &gbuf_center_view, &hdr_accum_view, &post_buf_tone);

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
            // A studio without heads of its own gets the built-in one.
            rig_heads.insert("isco_v2".to_string(), fabrica::head());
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
            output,
            device,
            queue,
            width,
            height,
            adapter_name,
            shadow_pipeline,
            lamp_shadow_pipeline,
            alpha_shadow_pipeline,
            sky_pipeline,
            opaque_pipeline,
            decal_pipeline,
            transparent_pipeline,
            flame_pipeline,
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
            draw_bgl,
            frame_bgl,
            shadow_sampler,
            stats: std::env::var_os("XRUST3D_DATOS").is_some(),
            instances,
            flame_vertices: RefCell::new(None),
            shadow_view_buf,
            wide_buf,
            wide: None,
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
            post_bg_dof_clean,
            post_bg_extract,
            post_bg_blur_h,
            post_bg_blur_v,
            post_bg_q_down,
            post_bg_q_blur_h,
            post_bg_q_blur_v,
            post_bg_bloom_add,
            post_bg_tone,
            post_bg_clean,
            post_bg_clean_a,
            post_bg_clean_b,
            post_bg_clean_dof,
            only: None,
            taa_prev_vp: Cell::new(Mat4::IDENTITY),
            taa_prev_scene: Cell::new(u64::MAX),
            taa_prev_shot: Cell::new(u32::MAX),
            taa_prev_center: Cell::new(-1.0e9),
            taa_step: Cell::new(0),
            taa_parity: Cell::new(false),
            taa_initialized: Cell::new(false),
            textures,
            eyes: HashMap::new(),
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

    fn build_gpu_scene(&mut self, ir: &SceneIr) -> Result<GpuScene> {
        let assets_dir = self.paths.public_assets.clone();
        let ropa2d_dir = self.paths.work.join("ropa2d");
        let faces_dir = assets_dir.join("faces");
        let mut needed_textures: Vec<(String, PathBuf, bool)> = Vec::new();
        let mut wardrobe_textures: Vec<wardrobe::BuiltTexture> = Vec::new();
        let mut wardrobe_tex_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        let active = |set: &str| self.only.is_none_or(|[first,last]| ir.shots.iter()
            .any(|sh| sh.set == set && sh.start < last && first < sh.end));
        // Animation and physics still use the full cast from the IR. Only upload
        // actors whose visibility overlaps a requested shot in their set.
        let in_shot = |a: &xrust3d_core::plan::ResolvedActor| self.only.is_none_or(|[first, last]| {
            let [lo, hi] = a.window.unwrap_or([0, ir.end]);
            ir.shots.iter().any(|sh| sh.set == a.set && first.max(lo).max(sh.start) < last.min(hi).min(sh.end))
        });
        let mut needed = std::collections::HashSet::new();
        for st in ir.stages.iter().filter(|s|active(&s.name)) {
            for c in &st.components { needed.insert(c.as_str()); }
        }
        let mut outfits = std::collections::HashMap::new();
        for (i,a) in ir.actors.iter().enumerate().filter(|(_,a)|in_shot(a)) {
            if let Some(outfit) = wardrobe::Wardrobe::read(a, &self.paths.root, &ir.models)? {
                outfits.insert(i, outfit);
            }
            needed.insert(&a.kind);
            for p in &a.props { needed.insert(&p.model); }
        }
        for p in &ir.stage_props { if active(&p.set) { needed.insert(&p.kind); } }
        let worn: std::collections::HashSet<_> = outfits.values().flat_map(|w|w.models()).collect();
        let mut visible_models: xrust3d_core::motion::Models = ir.models.iter().filter(|(k,_)| self.only.is_none() || worn.contains(k.as_str()) ||
            needed.contains(format!("model:{k}").as_str())).map(|(k,v)|(k.clone(),v.clone())).collect();
        for w in outfits.values() {
            visible_models.extend(w.direct_glbs());
        }
        let keep = self.textures.bind_groups.keys().filter(|key|key.starts_with("acad_")).cloned().collect();
        self.textures.retain_procedural(&keep);
        self.eyes.retain(|key,_|keep.contains(key));
        for img in glb::load(&visible_models, &self.paths.root, matches!(ir.finish, xrust3d_core::plan::Finish::Original | xrust3d_core::plan::Finish::Master))? {
            self.textures.upload_rgba_typed(&self.device, &self.queue, &img.key, img.size[0], img.size[1], &img.rgba, true, img.srgb);
        }

        for p in visible_models.values().flatten().filter(|p| p.shape == xrust3d_core::motion::PartShape::Sheet) {
            let Some(file) = &p.file else { continue };
            let (key, path) = (models::print_key(p), self.paths.root.join(file));
            if file.to_lowercase().ends_with(".png") {
                self.textures.load_if_missing(&self.device, &self.queue, &key, &path, false)?;
            } else {
                let svg = std::fs::read_to_string(&path).with_context(|| format!("No se pudo leer el dibujo '{file}' de una hoja"))?;
                let k = 1024.0 / p.size[0].max(p.size[1]);
                let [w, h] = [p.size[0], p.size[1]].map(|v| ((v * k).round() as u32).max(16));
                let rgba = OverlayRenderer::new()?.render_svg_to_rgba(&svg, w, h)?;
                self.textures.upload_rgba_if_missing(&self.device, &self.queue, &key, w, h, &rgba, false);
            }
        }

        let mut stage_map = HashMap::new();
        let mut stages = Vec::with_capacity(ir.stages.len());
        for st in &ir.stages {
            if !active(&st.name) { continue; }
            let idx = stages.len();
            stage_map.insert(st.name.clone(), idx);
            let origin = Vec3::new(st.origin[0] as f32, st.origin[1] as f32, st.origin[2] as f32);
            let mut built: BuiltStage = build_stage(
                &st.name,
                origin,
                &st.components,
                &ir.sky_color,
                ir.sky_strength as f32,
                &assets_dir,
                &mut needed_textures,
                &ir.models,
            )?;
            if ir.bake {
                let samples=bounce::bake(&built.static_pieces,&built.lighting,origin);
                built.lighting.lights.extend(samples);
            }
            let static_meshes: Vec<GpuMesh> = built
                .static_pieces
                .iter()
                .filter(|_| self.output != VideoEncoder::Alpha)
                .filter_map(|p| {
                    self.textures.ensure_material(&self.device, &p.mat);
                    GpuMesh::from_piece(&self.device, p)
                })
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
            if !in_shot(a) { continue; }
            let stage_idx = *stage_map.get(&a.set).ok_or_else(|| anyhow::anyhow!("Set desconocido {}", a.set))?;
            let origin = stages[stage_idx].origin;
            let mut built = build_actor(a, origin, &self.rig_heads, &ropa2d_dir, &faces_dir, &mut needed_textures, &ir.models);
            if let Some(outfit) = outfits.get(&spec_idx) {
                outfit.dress(a, &mut built, &self.paths.root, &ir.models, &mut wardrobe_textures, &mut wardrobe_tex_keys)?;
            }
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

            let a_needs_springs = pieces.iter().any(|(bone,_)| matches!(bone, BoneId::HairSec | BoneId::ScarfSec))
                || timed_pieces.iter().any(|(bone,_,_)| matches!(bone, BoneId::HairSec | BoneId::ScarfSec));
            actors.push(GpuActor {
                spec_idx,
                stage_idx,
                built,
                pieces,
                arm_r_burn_swap,
                timed_pieces,
                chest_star,
                face_gpu,
                voice: speech::Voice::load(a.speech.as_ref(), &self.paths.root)?,
                secondary: (ir.secondary_physics && a_needs_springs).then(RefCell::default),
                wrist_gpu,
                hand_props,
            });
        }

        // A prop instance owns its transform, animation and material overrides.
        // Share unmodified model geometry, including GLBs, across all shots.
        use std::sync::Arc;
        let mut cpu_models:HashMap<&str,Arc<Vec<MeshPiece>>>=HashMap::new();
        let mut gpu_models:HashMap<(&str,bool),Arc<Vec<GpuMesh>>>=HashMap::new();
        let reusable=|p:&ResolvedStageProp|p.kind.starts_with("model:") && !p.opts.contains_key("ripple");
        let mut prop_pieces=Vec::with_capacity(ir.stage_props.len());
        let mut saved=0u64;
        let mut reused=0u32;
        for prop in &ir.stage_props {
            if !active(&prop.set){prop_pieces.push(Arc::new(Vec::new()));continue;}
            if reusable(prop){
                if let Some(pieces)=cpu_models.get(prop.kind.as_str()){
                    prop_pieces.push(pieces.clone());
                    continue;
                }
            }
            let mut pieces=build_stage_prop_meshes(prop,&ir.models)?;
            if let Some(event)=prop.opts.get("ripple") {
                let [x,y,at,strength]:[f32;4]=serde_json::from_value(event.clone())
                    .with_context(||format!("{} necesita ripple [x,y,fotograma,intensidad]",prop.name))?;
                let base=stages[stage_map[&prop.set]].origin;
                for piece in pieces.iter_mut().filter(|p|p.mat.surface==materials::surface::WATER){
                    piece.mat.mouth=[x+base.x,y+base.y,at/ir.fps as f32,strength.clamp(0.0,2.0)];
                }
            }
            let pieces=Arc::new(pieces);
            if reusable(prop){cpu_models.insert(&prop.kind,pieces.clone());}
            prop_pieces.push(pieces);
        }
        let refs=prop_pieces.iter().map(|p|p.as_slice()).collect::<Vec<_>>();
        let motion = SceneMotion::from_slices(ir,&refs)?;
        let mut still_draws: Vec<DrawUniform> = Vec::new();
        let mut stage_props = Vec::with_capacity(ir.stage_props.len());
        for (spec_idx, sp) in ir.stage_props.iter().enumerate() {
            if !active(&sp.set) { continue; }
            let stage_idx = *stage_map.get(&sp.set).ok_or_else(|| anyhow::anyhow!("Set desconocido {}", sp.set))?;
            let anim_glbs = sp
                .kind
                .strip_prefix("model:")
                .and_then(|m| ir.models.get(m))
                .map(|parts| models::animated_glb_parts(parts)).transpose()?
                .unwrap_or_default();
            for p in prop_pieces[spec_idx].iter() {
                self.textures.ensure_material(&self.device, &p.mat);
            }
            if let Some(m) = &motion.props[spec_idx] {
                for c in &m.chunks {
                    for p in c {
                        self.textures.ensure_material(&self.device, &p.mat);
                    }
                }
            }
            let upload = |pcs: &[MeshPiece]| -> Vec<GpuMesh> {
                pcs.iter().filter_map(|p| GpuMesh::from_piece(&self.device, p)).collect()
            };
            let crowd = is_crowd(ir, sp);
            let key=(sp.kind.as_str(),crowd);
            let meshes=if let Some(existing)=gpu_models.get(&key).filter(|_|reusable(sp)){
                saved+=existing.iter().map(|m|m.vbuf.size()+m.ibuf.size()).sum::<u64>();
                reused+=1;
                existing.clone()
            }else{
                let uploaded=Arc::new(if crowd {
                    prop_pieces[spec_idx].iter().filter_map(|p|GpuMesh::for_crowd(&self.device,p)).collect()
                }else{upload(&prop_pieces[spec_idx])});
                if reusable(sp){gpu_models.insert(key,uploaded.clone());}
                uploaded
            };
            let chunks = motion.props[spec_idx].as_ref().map_or(Vec::new(), |m| m.chunks.iter().map(|c| upload(c)).collect());
            let glow = model_glow(ir, sp);
            let still = motion.never_moves(ir, spec_idx).then(|| {
                let at_origin = Mat4::from_translation(stages[stage_idx].origin);
                let placed: Vec<Mat4> = motion.instances(ir, spec_idx, 0.0).iter().map(|p| at_origin * p.mat).collect();
                let ready = meshes.iter().map(|gm| Still::new(gm, &placed, &mut still_draws)).collect();
                (placed, ready)
            });
            stage_props.push(GpuStageProp { spec_idx, stage_idx, meshes, anim_glbs, dynamic: RefCell::default(), chunks, glow, still });
        }

        drop(cpu_models);
        drop(prop_pieces);
        if self.stats || std::env::var_os("XRUST3D_DATOS").is_some(){
            eprintln!("[geometría] {reused} instancias compartidas, {:.2} MiB de buffers duplicados evitados",saved as f64/1048576.0);
        }

        // Upload every required PNG or procedural SVG texture (`acad_tex:*` / `acad_face:*` / `acad_hair:*`) to GPU once!
        let generated = |key: &str| key.starts_with("acad_tex:") || key.starts_with("acad_face:") || key.starts_with("acad_hair:");
        let active_keys: std::collections::HashSet<_> = needed_textures.iter().map(|(k,_,_)|k.clone()).collect();
        let mut unique = std::collections::HashSet::new();
        let jobs: Vec<_> = needed_textures.iter().filter(|(key,_,_)|
            generated(key) && !self.textures.bind_groups.contains_key(key) && unique.insert(key.clone())
        ).collect();
        let mut proc_svg: Option<OverlayRenderer> = None;
        if !jobs.is_empty() {
            use rayon::prelude::*;
            let renderer = OverlayRenderer::new()?;
            // Bound the staging memory. Generate independent drawings in parallel,
            // then upload in plan order on the original device and queue.
            for chunk in jobs.chunks(8) {
                let ready = chunk.par_iter().map(|(key,_,_)|
                    academy_textures::try_generate_academy_texture(key, &renderer)
                ).collect::<Result<Vec<_>>>()?;
                for ((key,_,repeat), image) in chunk.iter().zip(ready) {
                    if let Some((tw, th, rgba)) = image {
                        if key.starts_with("acad_face:") {
                            self.eyes.insert(key.clone(), alive::find_eyes(&rgba, tw as usize, th as usize));
                        }
                        self.textures.upload_rgba_if_missing(&self.device, &self.queue, key, tw, th, &rgba, *repeat);
                    }
                }
            }
            proc_svg = Some(renderer);
        }
        for (key, path, repeat) in needed_textures {
            if generated(&key) { continue; }
            if path.is_file() {
                if (key.starts_with("bface:") || key.starts_with("aface:")) && !self.eyes.contains_key(&key) {
                    let img = image::open(&path)?.to_rgba8();
                    let (w,h) = img.dimensions();
                    self.eyes.insert(key.clone(), alive::find_eyes(img.as_raw(), w as usize, h as usize));
                    self.textures.upload_rgba_if_missing(&self.device,&self.queue,&key,w,h,img.as_raw(),repeat);
                } else {
                    self.textures.load_if_missing(&self.device, &self.queue, &key, &path, repeat)?;
                }
            } else if key.starts_with("bface:") && !faces_dir.is_dir() && !self.textures.bind_groups.contains_key(&key) {
                // Only without a faces folder: in a studio that has one, a name with no file means "no face".
                if proc_svg.is_none() {
                    proc_svg = Some(OverlayRenderer::new()?);
                }
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                let rgba = proc_svg.as_ref().unwrap().render_svg_to_rgba(&fabrica::face_svg(&name), 512, 512)?;
                self.eyes.insert(key.clone(), alive::find_eyes(&rgba, 512, 512));
                self.textures.upload_rgba_if_missing(&self.device, &self.queue, &key, 512, 512, &rgba, repeat);
            }
        }

        for bt in wardrobe_textures {
            self.textures.upload_rgba_if_missing(&self.device, &self.queue, &bt.key, bt.width, bt.height, &bt.rgba, false);
        }

        self.textures.release_unused_procedural(&active_keys);
        self.eyes.retain(|key,_|active_keys.contains(key));
        let far = ir.lights.values().flatten().any(|(_, k)| k.shadow_reach.is_some_and(|r| r > 0.0));
        if self.wide.is_none() && (far || ir.stage_props.iter().any(|p| p.lamp.is_some())) {
            let maps = WideMaps::new(&self.device, SHADOW_RES, shade::LAMP_RES);
            self.frame_bg = frame_bind_group(
                &self.device,
                &self.frame_bgl,
                [&self.cam_buf, &self.lights_buf, &self.contacts_buf, &self.wide_buf],
                &self.shadow_view,
                &self.shadow_sampler,
                &maps,
            );
            self.wide = Some(maps);
        }
        static SCENES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SCENES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(GpuScene { id, still: still_draws, stages, actors, stage_props, stage_map, motion, flames: flames::Flames::new(ir) })
    }

    fn draw_batches<'b>(&self, rp: &mut wgpu::RenderPass, list: &DrawList, batches: impl Iterator<Item = &'b Batch>, textured: bool) {
        for b in batches {
            let c = &list.cmds[b.cmd];
            if textured {
                rp.set_bind_group(2, self.textures.get_material(c.mat()), &[]);
            }
            let (vbuf, ibuf, n) = c.mesh.level(b.level);
            rp.set_vertex_buffer(0, vbuf.slice(..));
            rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..n, 0, b.first..b.first + b.count);
        }
    }

    fn render_frame_rgb(
        &self,
        ir: &SceneIr,
        scene: &GpuScene,
        frame: u32,
        sample_center: f32,
        sample_span: f32,
        rgb_out: &mut Vec<u8>,
    ) -> Result<()> {
        let pending = self.submit_frame(ir, scene, frame, sample_center, sample_span, &self.readback_buf)?;
        self.read_frame(&self.readback_buf, pending, rgb_out)
    }

    fn submit_frame(
        &self,
        ir: &SceneIr,
        scene: &GpuScene,
        frame: u32,
        sample_center: f32,
        sample_span: f32,
        readback: &wgpu::Buffer,
    ) -> Result<PendingFrame> {
        let GpuScene { stages, actors, stage_props, stage_map, motion, flames, .. } = scene;
        let shot = ir.shots.iter().find(|s| frame >= s.start && frame < s.end).unwrap_or(&ir.shots[0]);
        let st_idx = stage_map[&shot.set];
        let st = &stages[st_idx];

        // Tight orthographic shadow frustum centered on active stage
        let light_keys = ir.lights.get(&shot.set);
        let (lighting, extra_exposure, storm, haze, cinema) = weather::light_at(&st.lighting, light_keys, sample_center);
        let shadow_center = st.origin + Vec3::new(0.0, 1.5, 1.5);
        let sun_dir = lighting.sun_dir.normalize_or_zero();
        let ease = |a: f32, b: f32| a + (b - a) * cinema;
        let sh_half = ease(15.0, 20.0);
        let light_eye = shadow_center + sun_dir * ease(26.0, 34.0);
        let light_view = Mat4::look_at_rh(light_eye, shadow_center, Vec3::Z);
        let light_proj = Mat4::orthographic_rh(-sh_half, sh_half, -sh_half, sh_half, 1.0, ease(56.0, 76.0));
        let mut light_view_proj = light_proj * light_view;
        let (reach, lamp_level) = weather::large_set(light_keys, sample_center);
        let mut air = weather::air(light_keys, sample_center);
        air[3] = self.height as f32;
        let bank = weather::fog_bank(light_keys, sample_center);
        let (rim_cfg, mut polish) = weather::polish(light_keys, sample_center);
        if let Some(b) = shot.bg_blur {
            polish[3] = (b as f32).clamp(0.0, 1.0);
        }
        let cutaway = shot.cutaway.map_or([0.0; 4], |c| {
            let n = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32).normalize_or_zero();
            if n.length_squared() < 0.25 {
                [0.0; 4]
            } else {
                [n.x, n.y, n.z, c[3] as f32 + n.dot(st.origin)]
            }
        });

        // Exposure multiplier: crisp sunlit anime daylight vs rich dramatic twilight contrast!
        let is_daylight = st.lighting.sky_color[2] > 0.62 && st.lighting.sun_energy >= 1.65;
        let cinematic = ir.finish == xrust3d_core::plan::Finish::Cinema;
        let isco_light = ir.finish == xrust3d_core::plan::Finish::Isco;
        let exp_bias = if !cinematic && !isco_light { 0.0 } else if is_daylight { 0.14 } else { 0.12 };
        let exp_mult = (2.0_f32).powf(ir.exposure as f32 + exp_bias + extra_exposure);
        let center_cam = eval_camera(shot, st.origin, sample_center, self.width, self.height);
        let focus_dist = (center_cam.target - center_cam.eye).length().clamp(1.6, 18.0);
        let mut wide_base = WideUniform::default();
        let sun_views = if reach > 0.0 {
            let views = shade::sun_views(center_cam.eye, center_cam.target, sun_dir, reach, SHADOW_RES, &mut wide_base);
            light_view_proj = views[0].view_proj;
            views
        } else {
            vec![ShadowView {
                view_proj: light_view_proj,
                frustum: Frustum::new(&light_view_proj, false),
                target: Target::Sharp,
                skip: None,
                around: None,
                texel: 0.0,
            }]
        };
        // Pixels covered by one metre at one metre, to choose the detail of far copies.
        let px = center_cam.proj.y_axis.y * self.height as f32 * 0.5;

        // V38 Temporal Anti-Aliasing (TAA) continuity check — resets cleanly on cuts & storyboard jumps!
        let dt_center = sample_center - self.taa_prev_center.get();
        let is_continuous = self.taa_initialized.get()
            && ir.taa
            && ir.sharp < 0.5
            && self.taa_prev_scene.get() == scene.id
            && self.taa_prev_shot.get() == shot.start
            && dt_center > 0.0
            && dt_center <= sample_span * 1.35;
        let taa_step = if is_continuous { self.taa_step.get().wrapping_add(1) } else { 0 };
        let jitter = if ir.taa && is_continuous { halton_jitter(taa_step) } else { (0.0, 0.0) };
        let prev_vp = if is_continuous { self.taa_prev_vp.get() } else { center_cam.view_proj };
        let v38_flags = [
            if ir.gi { 1.0 } else { 0.0 },
            if ir.volumetrics { haze } else { 0.0 },
            if ir.ssr { 1.0 } else { 0.0 },
            if ir.taa && is_continuous { 0.22 } else { 1.0 },
        ];

        // V38 32-Light Dynamic Array: Static stage lights + automatic indirect floor/wall GI bounce lights!
        let mut lights_gpu = LightsUniform {
            lights: [PointLightGpu { pos_radius: [0.0; 4], color_energy: [0.0; 4] }; 32],
        };
        let mut stage_lights = 0usize;
        for l in lighting.lights.iter().take(20) {
            lights_gpu.lights[stage_lights] = PointLightGpu {
                pos_radius: [l.pos.x, l.pos.y, l.pos.z, l.radius],
                color_energy: [l.color[0], l.color[1], l.color[2], l.energy],
            };
            stage_lights += 1;
        }
        if ir.gi && !ir.bake {
            let base_n = stage_lights;
            for i in 0..base_n {
                if stage_lights >= 26 {
                    break;
                }
                let l = &lighting.lights[i];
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

        // A crisp picture keeps the shutter open for less time.
        let shutter_span = sample_span * (1.0 - 0.85 * ir.sharp as f32);

        // Adaptive 180°-shutter GPU linear-HDR temporal motion blur (strictly clamped within shot!)
        let mut num_samples = estimate_shutter_samples(
            shot,
            st.origin,
            &ir.actors,
            sample_center,
            shutter_span,
            self.width,
            self.height,
            ir.motion_blur,
        );
        if ir.motion_blur && shot.end > shot.start + 1 {
            let (lo, hi) = (shot.start as f32, (shot.end - 1) as f32);
            let ends = [-0.24, 0.24].map(|k| (sample_center + k * shutter_span).clamp(lo, hi));
            let travel = stage_props
                .iter()
                .filter(|sp| sp.stage_idx == st_idx && prop_visible(ir, sp, frame))
                .map(|sp| motion.travel(ir, sp.spec_idx, ends[0], ends[1]))
                .fold(0.0, f32::max);
            num_samples = num_samples.max(shutter_samples_for(travel * 2.2));
        }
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

        let mut center_lights_gpu = lights_gpu;
        let mut center_light_count = stage_lights;
        let mut center_wide = wide_base;

        for (sample_idx, &(dt_off, weight)) in shutter.iter().enumerate() {
            let started = Instant::now();
            let sub_f = (sample_center + dt_off * shutter_span).clamp(f_min, f_max);
            let cam = eval_camera_jittered(shot, st.origin, sub_f, self.width, self.height, jitter);

            // Evaluate animated/skinned GLB stage props at exact sub-frame time before building draw commands.
            let anim_t = sub_f / ir.fps.max(1) as f32;
            let mut anim_prop_gpu = Vec::new();
            for sp in stage_props {
                if sp.stage_idx != st_idx || !prop_visible(ir, sp, frame) {
                    continue;
                }
                let spec = &ir.stage_props[sp.spec_idx];
                if !sp.anim_glbs.is_empty() {
                    let mats: Vec<Mat4> = if spec.is_procedural() {
                        motion.instances(ir, sp.spec_idx, sub_f).into_iter().map(|p| Mat4::from_translation(st.origin) * p.mat).collect()
                    } else {
                        let (loc, rot, sc) = eval_stage_prop_pose(spec, sub_f);
                        vec![Mat4::from_translation(st.origin + loc) * trs_deg([0.0; 3], rot, [sc; 3])]
                    };
                    if mats.is_empty() { continue; }
                    // Instances share the local pose. Skin and upload once per prop and sample.
                    let mut gms = sp.dynamic.borrow_mut();
                    let mut used = 0;
                    for (clip, local_m) in &sp.anim_glbs {
                        for p in clip.eval(sub_f, ir.fps, *local_m) {
                            if p.mesh.vertices.is_empty() || p.mesh.indices.is_empty() { continue; }
                            DynamicMesh::upload(&self.device, &self.queue, &mut gms, used, p);
                            used += 1;
                        }
                    }
                    drop(gms);
                    anim_prop_gpu.push((sp.spec_idx, mats, sp.dynamic.borrow(), used));
                } else if spec.is_vfx() {
                    let pieces = vfx::eval(ir, spec, &st.components, st.origin, f_min, sub_f, cam.eye);
                    if pieces.is_empty() { continue; }
                    let mut gms = sp.dynamic.borrow_mut();
                    let mut used = 0;
                    for p in pieces {
                        if p.mesh.vertices.is_empty() || p.mesh.indices.is_empty() { continue; }
                        DynamicMesh::upload(&self.device, &self.queue, &mut gms, used, p);
                        used += 1;
                    }
                    drop(gms);
                    if used > 0 {
                        anim_prop_gpu.push((sp.spec_idx, vec![Mat4::from_translation(st.origin)], sp.dynamic.borrow(), used));
                    }
                }
            }

            let mut opaque_cmds: Vec<DrawCmd> = Vec::with_capacity(128);
            let mut decal_cmds: Vec<DrawCmd> = Vec::with_capacity(16);
            let mut transparent_cmds: Vec<DrawCmd> = Vec::with_capacity(16);
            let mut light_count = stage_lights;
            let mut lamps: Vec<Lamp> = Vec::new();

            for sm in &st.static_meshes {
                let cmd = DrawCmd::one(sm, sm.local_mat, None);
                if sm.mat.is_transparent {
                    transparent_cmds.push(cmd);
                } else {
                    opaque_cmds.push(cmd);
                }
            }

            for (spec_idx, mats, gms, used) in &anim_prop_gpu {
                let spec = &ir.stage_props[*spec_idx];
                for slot in &gms[..*used] {
                    let gm = &slot.gpu;
                    let mat_ov = weather::paint(spec, sub_f, &gm.mat);
                    let target = if mat_ov.as_ref().unwrap_or(&gm.mat).is_transparent {
                        &mut transparent_cmds
                    } else {
                        &mut opaque_cmds
                    };
                    for wm in mats {
                        target.push(DrawCmd::one(gm, *wm * gm.local_mat, mat_ov.clone()));
                    }
                }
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
                        opaque_cmds.push(DrawCmd::one(em, em.local_mat, None));
                        let (lm, half_pos) = &stat.lid_meshes[0];
                        let half_mat = Mat4::from_translation(*half_pos) * Mat4::from_scale(Vec3::new(1.0, 1.0, 0.52));
                        opaque_cmds.push(DrawCmd::one(lm, half_mat, None));
                    } else if (idx as f32) < n_open {
                        let em = &stat.eye_meshes[idx];
                        opaque_cmds.push(DrawCmd::one(em, em.local_mat, None));
                    } else {
                        let (lm, _) = &stat.lid_meshes[idx];
                        opaque_cmds.push(DrawCmd::one(lm, lm.local_mat, None));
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
                opaque_cmds.push(DrawCmd::one(tl, tl.local_mat, None));
            }

            // Animated Stage Props at exact sub-frame `sub_f` (+ pendulum wind sway on hanging lanterns!)
            for sp in stage_props {
                if sp.stage_idx != st_idx {
                    continue;
                }
                let spec = &ir.stage_props[sp.spec_idx];
                if !prop_visible(ir, sp, frame) {
                    continue;
                }
                if !sp.anim_glbs.is_empty() || spec.is_vfx() {
                    continue;
                }
                let placed = if sp.still.is_some() {
                    Vec::new()
                } else if spec.is_procedural() {
                    motion.instances(ir, sp.spec_idx, sub_f)
                } else {
                    Vec::new()
                };
                let at_origin = Mat4::from_translation(st.origin);
                if let Some(l) = &spec.lamp {
                    let [r, g, b, _] = materials::hex_linear(&l.color);
                    let bulb = Vec3::from(l.at.map(|v| v as f32));
                    let mut hang = |copy: usize, m: Mat4| {
                        lamps.push(Lamp {
                            pos: m.transform_point3(bulb),
                            range: l.range as f32,
                            color: [r, g, b],
                            // Lights up as it grows.
                            energy: l.energy as f32 * lamp_level * m.x_axis.truncate().length().min(1.0),
                            shadows: l.shadows,
                            owner: (sp.spec_idx, copy),
                        })
                    };
                    if let Some((all, _)) = &sp.still {
                        all.iter().enumerate().for_each(|(k, m)| hang(k, *m));
                    } else if spec.is_procedural() {
                        placed.iter().enumerate().for_each(|(k, p)| hang(k, at_origin * p.mat));
                    } else {
                        let (loc, rot, sc) = eval_stage_prop_pose(spec, sub_f);
                        hang(0, at_origin * Mat4::from_translation(loc) * trs_deg([0.0; 3], rot, [sc; 3]));
                    }
                }
                if let Some((_, ready)) = &sp.still {
                    for (gm, s) in sp.meshes.iter().zip(ready) {
                        let cmd = DrawCmd { mesh: gm, mats: Vec::new(), bends: Vec::new(), sways: Vec::new(), still: Some(s), mat_override: None, owner: Some(sp.spec_idx), crowd: true };
                        if gm.mat.is_transparent {
                            transparent_cmds.push(cmd);
                        } else {
                            opaque_cmds.push(cmd);
                        }
                    }
                    continue;
                }
                let whole = !placed.is_empty() && placed.iter().all(|p| p.chunk.is_none());
                if whole {
                    let crowd = is_crowd(ir, spec);
                    for gm in sp.meshes.iter() {
                        let mat_override = weather::paint(spec, sub_f, &gm.mat);
                        let mats = placed.iter().map(|p| at_origin * p.mat * gm.local_mat).collect();
                        let bends = placed.iter().filter_map(|p| p.bend).collect();
                        let sways = placed.iter().filter_map(|p| p.sway).map(|mut s| { s[2] += st.origin.z; s }).collect();
                        let cmd = DrawCmd { mesh: gm, mats, bends, sways, still: None, mat_override, owner: Some(sp.spec_idx), crowd };
                        if cmd.mat().is_transparent {
                            transparent_cmds.push(cmd);
                        } else {
                            opaque_cmds.push(cmd);
                        }
                    }
                }
                for p in placed.iter().filter(|_| !whole) {
                    let world = at_origin * p.mat;
                    for gm in p.chunk.map_or(sp.meshes.as_ref(), |c| &sp.chunks[c]) {
                        let mat_ov = weather::paint(spec, sub_f, &gm.mat);
                        let is_tr = mat_ov.as_ref().unwrap_or(&gm.mat).is_transparent;
                        let cmd = DrawCmd::one(gm, world * gm.local_mat, mat_ov);
                        if is_tr {
                            transparent_cmds.push(cmd);
                        } else {
                            opaque_cmds.push(cmd);
                        }
                    }
                }
                if let Some((color, energy, at)) = sp.glow {
                    let (loc, rot, sc) = eval_stage_prop_pose(spec, sub_f);
                    let keyed = Mat4::from_translation(loc) * trs_deg([0.0; 3], rot, [sc; 3]);
                    let lit = if spec.is_procedural() { placed.first().map(|p| p.mat) } else { Some(keyed) };
                    if let Some(m) = lit.filter(|_| light_count < lights_gpu.lights.len()) {
                        let p = st.origin + m.transform_point3(at);
                        let size = m.x_axis.truncate().length().min(3.0);
                        lights_gpu.lights[light_count] = PointLightGpu {
                            pos_radius: [p.x, p.y, p.z, 2.0 + 2.2 * size],
                            color_energy: [color[0], color[1], color[2], energy * size],
                        };
                        light_count += 1;
                    }
                }
                if spec.is_procedural() {
                    continue;
                }
                let (loc, mut rot, sc) = eval_stage_prop_pose(spec, sub_f);
                if ir.secondary_physics && spec.poses.is_empty() && spec.kind == "lantern_bulb" {
                    let sway = eval_pendulum_sway(sp.spec_idx as f32 * 1.73, anim_t, st.wind);
                    rot[0] += sway[0];
                    rot[1] += sway[1];
                }
                let m = Mat4::from_translation(st.origin + loc) * trs_deg([0.0; 3], rot, [sc; 3]);
                for gm in sp.meshes.iter() {
                    let mat_ov = weather::paint(spec, sub_f, &gm.mat);
                    let is_tr = mat_ov.as_ref().unwrap_or(&gm.mat).is_transparent;
                    let mut cmd = DrawCmd::one(gm, m * gm.local_mat, mat_ov);
                    cmd.owner = Some(sp.spec_idx);
                    if is_tr {
                        transparent_cmds.push(cmd);
                    } else {
                        opaque_cmds.push(cmd);
                    }
                }
            }

            // Animated Actors + V38 IK + V38 Secondary Physics + Analytic Ground Contact Shadow Discs
            let mut contacts = ContactsUniform { discs: [[0.0; 4]; 24] };
            let mut contact_count: usize = 0;

            // A character drawn in crayon, or one the look of the shot has to tell apart, needs its own materials.
            let chosen = shot.style.as_ref().is_some_and(|s| s.on != On::Todo);
            let restyle = |cmds: &mut [DrawCmd], a: &GpuActor| {
                let sketch = weather::crayon(&ir.actors[a.spec_idx].sketch, &ir.actors[a.spec_idx].erase, sub_f, st.origin.z);
                if sketch > 0.0 || chosen {
                    for c in cmds {
                        c.mat_override = Some(MaterialSpec { sketch, cast: chosen, ..c.mat().clone() });
                    }
                }
            };
            for a in actors {
                let before = (opaque_cmds.len(), decal_cmds.len());
                if a.stage_idx != st_idx {
                    continue;
                }
                if let Some([ws, we]) = a.built.window {
                    if frame < ws || frame >= we {
                        continue;
                    }
                }
                let pose = eval_actor_pose_ik(&ir.actors[a.spec_idx], &st.components, sub_f, f_min, ir.ik);
                let sec = if let Some(track) = &a.secondary {
                    track.borrow_mut().at(&ir.actors[a.spec_idx], sub_f, f_min, st.wind)
                } else {
                    SecondaryPose::default()
                };
                let bones = compute_bones(a.built.stage_origin, &pose, sec);
                // Project the shadow from each moving boot, plus soft body occlusion.
                let root = a.built.stage_origin + pose.loc;
                let size = pose.size;
                let feet = if ir.actors[a.spec_idx].rig == Rig::Articulated {
                    [bones.shin_l, bones.shin_r].map(|m| m.transform_point3(Vec3::new(0.0, -0.035, (rig::THIGH - 0.86) * pose.build.leg + 0.03)))
                } else {
                    [bones.leg_l, bones.leg_r].map(|m| m.transform_point3(Vec3::new(0.0, -0.035, -0.83 - 0.86 * (pose.build.leg - 1.0))))
                };
                for (wp, radius) in [
                    (root + Vec3::new(0.14, 0.11, 0.22) * size, 1.0),
                    (feet[0], 0.49),
                    (feet[1], 0.49),
                ] {
                    if contact_count == contacts.discs.len() { break; }
                    contacts.discs[contact_count] = [wp.x, wp.y, wp.z.max(st.origin.z), radius * size];
                    contact_count += 1;
                }
                let off = weather::number(&ir.actors[a.spec_idx].hat, sub_f, 0.0);
                for (bone, gm) in &a.pieces {
                    let mut on = bones.get(*bone);
                    if gm.mat.hat && off != 0.0 {
                        // It tips back as it goes up.
                        on = on * Mat4::from_translation(Vec3::Z * (off + 0.5)) * Mat4::from_rotation_x(-(off * 0.75).clamp(-0.2, 0.6)) * Mat4::from_translation(Vec3::Z * -0.5);
                    }
                    opaque_cmds.push(DrawCmd::one(gm, on * gm.local_mat, None));
                }
                if let Some((until_f, burn_gm, clean_gm)) = &a.arm_r_burn_swap {
                    let gm = if frame < *until_f { burn_gm } else { clean_gm };
                    opaque_cmds.push(DrawCmd::one(gm, bones.arm_r * gm.local_mat, None));
                }
                for (bone, win, gm) in &a.timed_pieces {
                    if let Some([ws, we]) = win {
                        if frame < *ws || frame >= *we {
                            continue;
                        }
                    }
                    opaque_cmds.push(DrawCmd::one(gm, bones.get(*bone) * gm.local_mat, None));
                }
                // Dynamic 3D Glowing Chest Star attached cleanly to torso front!
                if let Some(cs) = &a.chest_star {
                    let t_sec = anim_t;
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
                                opaque_cmds.push(DrawCmd::one(gm, sm * gm.local_mat, None));
                            }
                        } else {
                            for gm in &cs.main {
                                opaque_cmds.push(DrawCmd::one(gm, star_base * gm.local_mat, None));
                            }
                            if let Some(bm) = &cs.blue {
                                let blue_hidden = match (cs.blue_off_at, cs.blue_back_at) {
                                    (Some(off), Some(back)) => frame >= off && frame < back,
                                    (Some(off), None) => frame >= off,
                                    _ => false,
                                };
                                if !blue_hidden {
                                    opaque_cmds.push(DrawCmd::one(bm, star_base * bm.local_mat, None));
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
                    opaque_cmds.push(DrawCmd::one(dm, dm_world, None));
                    if let (Some(cf), Some(cm)) = (wd.cracked_at, cm_opt) {
                        if frame >= cf {
                            opaque_cmds.push(DrawCmd::one(cm, dm_world * cm.local_mat, None));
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
                                * Mat4::from_rotation_z(yaw) * Mat4::from_scale(Vec3::splat(pose.size));
                        }
                    }
                    for gm in plist {
                        opaque_cmds.push(DrawCmd::one(gm, bm * gm.local_mat, None));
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
                    if let Some(tk) = active_tex.filter(|k| k != vecino::NO_FACE) {
                        let mut mat = MaterialSpec::face_decal(&tk);
                        if let Some([l, r]) = self.eyes.get(&tk).filter(|_| ir.actors[a.spec_idx].alive > 0.0) {
                            mat.live = [*l, *r, [alive::lids(&ir.actors[a.spec_idx], sub_f), pose.gaze[0], pose.gaze[1], 0.0]];
                        }
                        let actor = &ir.actors[a.spec_idx];
                        let fixed_face = ir.finish == xrust3d_core::plan::Finish::Isco && actor.kind == "isco_v4";
                        if let Some(s) = actor.speech.as_ref().filter(|_| !fixed_face) {
                            let [open, rounding] = a.voice.at(s, sub_f, ir.fps);
                            mat.live[2][3] = if s.expression && open>=0.0 {3.0+open} else {1.0+open};
                            mat.mouth = [s.mouth[0], s.mouth[1], s.mouth[2], rounding];
                        }
                        decal_cmds.push(DrawCmd::one(fgm, bones.head * fgm.local_mat, Some(mat)));
                    }
                }
                restyle(&mut opaque_cmds[before.0..], a);
                restyle(&mut decal_cmds[before.1..], a);
                let flat = weather::number(&ir.actors[a.spec_idx].flat, sub_f, 0.0);
                if flat > 0.0 {
                    let stand = Mat4::from_translation(root) * Mat4::from_rotation_z(pose.yaw.to_radians());
                    let press = stand * Mat4::from_scale(Vec3::new(1.0, 1.0 - 0.95 * flat, 1.0)) * stand.inverse();
                    for c in opaque_cmds[before.0..].iter_mut().chain(&mut decal_cmds[before.1..]) {
                        c.mats.iter_mut().for_each(|m| *m = press * *m);
                    }
                }
            }

            // Procedural 3D Weather Particles (Rain Streaks / Snowflakes / Rising Golden Sparks)
            if let Some(wk) = st.weather {
                let t_sec = anim_t;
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
                let mut mats = Vec::with_capacity(count);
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
                    mats.push(wm);
                }
                opaque_cmds.push(DrawCmd { mesh: pmesh, mats, bends: Vec::new(), sways: Vec::new(), still: None, mat_override: None, owner: None, crowd: false });
            }

            let fires = flames.draws(ir, &shot.set, st.origin, [f_min, f_max], sub_f, &cam);
            for (p, energy, color) in fires.iter().filter_map(|f| f.light) {
                if light_count < lights_gpu.lights.len() {
                    lights_gpu.lights[light_count] = PointLightGpu { pos_radius: [p.x, p.y, p.z, 6.5], color_energy: [color[0], color[1], color[2], energy] };
                    light_count += 1;
                }
            }
            // One grow-only vertex arena, reused after each submitted subframe.
            let mut flame_vertices = self.flame_vertices.borrow_mut();
            let bytes = fires.iter().map(|f| std::mem::size_of_val(f.vertices.as_slice()) as u64).sum::<u64>();
            if bytes > 0 {
                if flame_vertices.as_ref().is_none_or(|buf| buf.size() < bytes) {
                    *flame_vertices = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("flames"),
                        size: bytes.next_power_of_two(),
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                }
                let mut offset = 0;
                for f in &fires {
                    let vertices = bytemuck::cast_slice(&f.vertices);
                    self.queue.write_buffer(flame_vertices.as_ref().unwrap(), offset, vertices);
                    offset += vertices.len() as u64;
                }
            }

            if sample_idx == center_sample_idx {
                center_lights_gpu = lights_gpu;
                center_light_count = light_count;
            }

            // Opaque, then faces, then transparent: every pass keeps this order.
            let n_opaque = opaque_cmds.len();
            let n_solid = n_opaque + decal_cmds.len();
            opaque_cmds.append(&mut decal_cmds);
            opaque_cmds.append(&mut transparent_cmds);
            let list = DrawList::new(opaque_cmds, scene.still.len(), cam.eye, px);
            let n_all = list.cmds.len();
            let eye_view = Frustum::new(&cam.view_proj, false);
            let mut wide_u = wide_base;
            let lamp_views = shade::lamp_views(lamps, cam.eye, cam.target, &eye_view, &mut wide_u);
            // The wide maps are drawn once: nothing far away moves enough within one shutter.
            let suns = if sample_idx == 0 { sun_views.len() } else { 1 };
            let views: Vec<&ShadowView> = sun_views[..suns].iter().chain(&lamp_views).collect();
            if sample_idx == center_sample_idx {
                center_wide = wide_u;
            }

            let fog_p = [ease(11.5, 6.0), ease(0.022, 0.030), ease(0.30, 0.56) * haze, contact_count as f32];
            self.queue.write_buffer(&self.lights_buf, 0, bytemuck::bytes_of(&lights_gpu));
            let cam_u = CameraUniform {
                view_proj: cam.view_proj.to_cols_array_2d(),
                inv_view_proj: cam.inv_view_proj.to_cols_array_2d(),
                prev_view_proj: prev_vp.to_cols_array_2d(),
                light_view_proj: light_view_proj.to_cols_array_2d(),
                eye_pos: [cam.eye.x, cam.eye.y, cam.eye.z, anim_t],
                sky_color: [lighting.sky_color[0], lighting.sky_color[1], lighting.sky_color[2], lighting.sky_strength],
                ground_color: [lighting.ground_color[0], lighting.ground_color[1], lighting.ground_color[2], exp_mult],
                sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, lighting.sun_energy],
                sun_color: [lighting.sun_color[0], lighting.sun_color[1], lighting.sun_color[2], light_count as f32],
                shadow_params: [0.0014, 1.0 / SHADOW_RES as f32, lighting.shadow_strength, focus_dist],
                fog_params: fog_p,
                v38_flags,
                style: [if lighting.day { 1.0 } else { 0.0 }, storm, 1.0 - haze, cinema],
                air,
                bank,
                rim_cfg,
                polish,
                cutaway,
            };
            self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
            self.queue.write_buffer(&self.contacts_buf, 0, bytemuck::bytes_of(&contacts));

            let mut draws = list.uniforms();
            let mut ids: Vec<u32> = Vec::new();
            let (main_seen, shadow_seen) = {
                use rayon::prelude::*;
                // The six faces of a lamp share the casters around it.
                let near: Vec<Option<Vec<(u32, u32)>>> = views
                    .par_iter()
                    .map(|v| match v.target {
                        Target::Lamp { face: 0, .. } => v.around.map(|s| list.touching(s, (0, n_opaque))),
                        _ => None,
                    })
                    .collect();
                let near_of = |i: usize| match views[i].target {
                    Target::Lamp { face, .. } => near[i - face].as_deref(),
                    _ => None,
                };
                rayon::join(
                    || [(0, n_opaque), (n_opaque, n_solid), (n_solid, n_all)].map(|part| list.view(&eye_view, part)),
                    || (0..views.len()).into_par_iter().map(|i| list.casters(views[i], n_opaque, near_of(i))).collect::<Vec<_>>(),
                )
            };
            let [opaque_seen, decal_seen, transparent_seen] = main_seen.map(|v| v.join(&mut ids));
            let shadow_seen: Vec<Vec<Batch>> = shadow_seen.into_iter().map(|v| v.join(&mut ids)).collect();
            let fire_base = ids.len() as u32;
            for f in &fires {
                ids.push((scene.still.len() + draws.len()) as u32);
                let [edge, mid, core] = f.colors;
                draws.push(DrawUniform {
                    model: Mat4::IDENTITY.to_cols_array_2d(),
                    normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                    base_color: [mid[0], mid[1], mid[2], f.cover],
                    emissive: [core[0], core[1], core[2], f.bright],
                    pbr: [edge[0], edge[1], edge[2], 1.0],
                    surface_fx: [0.0; 4],
                    pbr2: [0.0; 4],
                    look: [0.0; 4],
                    live: [[0.0; 4]; 3],
                    mouth: [0.0; 4],
                });
            }
            if self.stats && sample_idx == 0 {
                let sum = |b: &[Batch]| {
                    let tris: u64 = b.iter().map(|b| u64::from(list.cmds[b.cmd].mesh.level(b.level).2 / 3) * u64::from(b.count)).sum();
                    (b.iter().map(|b| b.count).sum::<u32>(), tris / 1000)
                };
                let part = |f: fn(&Target) -> bool| {
                    views.iter().zip(&shadow_seen).filter(|(v, _)| f(&v.target)).map(|(_, s)| sum(s)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
                };
                eprintln!(
                    "[datos] f{frame} muestras {num_samples} | piezas {} | (piezas, miles de triángulos) cámara {:?} sombra {:?} lejos {:?} faroles {:?} | preparar {:.1} ms",
                    list.instances,
                    sum(&opaque_seen),
                    part(|t| *t == Target::Sharp),
                    part(|t| matches!(t, Target::Cascade(_))),
                    part(|t| matches!(t, Target::Lamp { .. })),
                    started.elapsed().as_secs_f64() * 1000.0,
                );
            }
            let mut instances = self.instances.borrow_mut();
            instances.upload(&self.device, &self.queue, &self.draw_bgl, (scene.id, &scene.still), &draws, &ids);
            self.queue.write_buffer(&self.wide_buf, 0, bytemuck::bytes_of(&wide_u));
            let mut view_data = vec![0.0f32; views.len() * VIEW_STRIDE as usize / 4];
            for (v, out) in views.iter().zip(view_data.chunks_exact_mut(VIEW_STRIDE as usize / 4)) {
                out[..16].copy_from_slice(&v.view_proj.to_cols_array());
                out[16] = if reach > 0.0 && !matches!(v.target, Target::Lamp { .. }) { 1.0 } else { 0.0 };
            }
            self.queue.write_buffer(&self.shadow_view_buf, 0, bytemuck::cast_slice(&view_data));

            let accum_u = PostParams { dir_and_thresh: [0.0; 4], tone: [weight, 1.0, 0.0, 0.0], look: [0.0; 4] };
            self.queue.write_buffer(&self.post_buf_accum, 0, bytemuck::bytes_of(&accum_u));

            let mut sub_enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("subframe_enc") });

            // 1) 4096x4096 Shadow Depth Pass (PCSS Blocker Search + Soft Penumbra + Volumetric God Rays)
            for (i, (v, seen)) in views.iter().zip(&shadow_seen).enumerate() {
                let (map, pipeline) = match (v.target, &self.wide) {
                    (Target::Cascade(k), Some(w)) => (&w.far_layers[k], &self.shadow_pipeline),
                    (Target::Lamp { slot, face }, Some(w)) => (&w.lamp_faces[slot * 6 + face], &self.lamp_shadow_pipeline),
                    _ => (&self.shadow_view, &self.shadow_pipeline),
                };
                let mut rp = sub_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow_pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: map,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let cut_out = |b: &&Batch| list.cmds[b.cmd].mat().alpha_cutoff > 0.0;
                rp.set_pipeline(pipeline);
                rp.set_bind_group(0, &self.shadow_frame_bg, &[i as u32 * VIEW_STRIDE as u32]);
                rp.set_bind_group(1, &instances.bind, &[]);
                self.draw_batches(&mut rp, &list, seen.iter().filter(|b| !cut_out(b)), false);
                if seen.iter().any(|b| cut_out(&b)) {
                    rp.set_pipeline(&self.alpha_shadow_pipeline);
                    self.draw_batches(&mut rp, &list, seen.iter().filter(cut_out), true);
                }
            }

            // 2) Main HDR + G-Buffer MRT MSAA 4x PBR Pass (Sky Dome -> Multi-Lobe PBR Opaque -> Face Decals)
            {
                let bg_c = lighting.sky_color;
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

                rp.set_bind_group(1, &instances.bind, &[]);
                for (pipeline, seen) in [
                    (&self.opaque_pipeline, &opaque_seen),
                    (&self.decal_pipeline, &decal_seen),
                    (&self.transparent_pipeline, &transparent_seen),
                ] {
                    if !seen.is_empty() {
                        rp.set_pipeline(pipeline);
                        self.draw_batches(&mut rp, &list, seen.iter(), true);
                    }
                }

                if bytes > 0 {
                    rp.set_pipeline(&self.flame_pipeline);
                    rp.set_vertex_buffer(0, flame_vertices.as_ref().unwrap().slice(..));
                    let mut first = 0;
                    rp.set_bind_group(0, &self.frame_bg, &[]);
                    rp.set_bind_group(2, self.textures.get(None), &[]);
                    for (i, f) in fires.iter().enumerate() {
                        rp.set_blend_constant(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: f.distance as f64 });
                        let id = fire_base + i as u32;
                        let end = first + f.vertices.len() as u32;
                        rp.draw(first..end, id..id + 1);
                        first = end;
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
        self.queue.write_buffer(&self.wide_buf, 0, bytemuck::bytes_of(&center_wide));
        let fog_post = [ease(11.5, 6.0), ease(0.022, 0.030), ease(0.30, 0.56) * haze, 0.0];
        let cam_post = CameraUniform {
            view_proj: center_cam.view_proj.to_cols_array_2d(),
            inv_view_proj: center_cam.inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            eye_pos: [center_cam.eye.x, center_cam.eye.y, center_cam.eye.z, sample_center / ir.fps as f32],
            sky_color: [lighting.sky_color[0], lighting.sky_color[1], lighting.sky_color[2], lighting.sky_strength],
            ground_color: [lighting.ground_color[0], lighting.ground_color[1], lighting.ground_color[2], exp_mult],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, lighting.sun_energy],
            sun_color: [lighting.sun_color[0], lighting.sun_color[1], lighting.sun_color[2], center_light_count as f32],
            shadow_params: [0.0014, 1.0 / SHADOW_RES as f32, lighting.shadow_strength, focus_dist],
            fog_params: fog_post,
            v38_flags,
            style: [if lighting.day { 1.0 } else { 0.0 }, storm, 1.0 - haze, cinema],
            air,
            bank,
            rim_cfg,
            polish,
            cutaway,
        };
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_post));

        // Final V38 Commercial Cinema Post-Processing Chain:
        // 1) Half-Res SSGI Color-Bounce + Horizon HBAO + Raymarched Contact Shadows + Bilateral Denoise
        // 2) Half-Res Shadow-Occluded Volumetric God Rays + Lantern Mie Halos + Soft Blur
        // 3) Full-Res Deferred Composite + 20-Step Hierarchical GPU Screen-Space Reflections (SSR)
        // 4) Temporal Anti-Aliasing (TAA Reprojection + 3x3 YCoCg Variance Clipping)
        // 5) 12-Tap Golden-Angle Bokeh Depth of Field (DoF)
        // 6) 3-Tier Wide Creamy Bloom + ACES Filmic Split-Grade Tonemap -> `out_view`
        let res_scale = self.width.max(self.height) as f32 / 1920.0;
        let bg_dof = !cinematic && polish[3] > 0.01;
        let post_dof = if bg_dof {
            PostParams {
                dir_and_thresh: [1.0 / self.width as f32, 1.0 / self.height as f32, focus_dist, polish[3] * 0.90 * res_scale],
                tone: [1.0, 1.0, 1.0, 0.0],
                look: [0.0; 4],
            }
        } else {
            let cine_str = (0.50 * (1.0 - 0.8 * ir.sharp as f32)).max(polish[3] * 0.90) * res_scale;
            PostParams {
                dir_and_thresh: [1.0 / self.width as f32, 1.0 / self.height as f32, focus_dist, cine_str],
                tone: [1.0, 1.0, if polish[3] > 0.01 { 1.0 } else { 0.0 }, 0.0],
                look: [0.0; 4],
            }
        };
        let post_ex = PostParams { dir_and_thresh: [0.0, 0.0, 1.24, 0.28], tone: [exp_mult, 1.0, 0.0, 0.0], look: [0.0; 4] };
        let look = shot.style.as_ref().map_or([0.0; 4], |s| {
            [s.kind as u32 as f32 + 1.0, weather::number(&s.amount, sample_center, 1.0), s.wipe as u32 as f32, s.on as u32 as f32]
        });
        let post_tn = PostParams {
            dir_and_thresh: [self.width as f32, self.height as f32, 1.0, if cinematic { 0.16 } else { 0.0 }],
            tone: [exp_mult, 1.0, if cinematic { 0.18 } else { 0.0 }, if cinematic { 1.0 } else if isco_light { -1.0 } else { 0.0 }],
            look,
        };
        if cinematic || bg_dof {
            self.queue.write_buffer(&self.post_buf_dof, 0, bytemuck::bytes_of(&post_dof));
        }
        if cinematic {
            self.queue.write_buffer(&self.post_buf_extract, 0, bytemuck::bytes_of(&post_ex));
        }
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

        // MSAA 4x already resolved geometry edges. In clean mode keep the current
        // linear image and skip both history and lens passes unless TAA or bg_blur was requested.
        let write_a = !self.taa_parity.get();
        let temporal = ir.taa && ir.sharp < 0.5;
        let output = if temporal || cinematic {
            let (taa, target, dof, clean) = if write_a {
                (&self.post_bg_taa_a, &self.taa_a_view, &self.post_bg_dof_a, &self.post_bg_clean_a)
            } else {
                (&self.post_bg_taa_b, &self.taa_b_view, &self.post_bg_dof_b, &self.post_bg_clean_b)
            };
            run_post(&mut enc, &self.taa_pipeline, taa, target, true);
            if cinematic {
                run_post(&mut enc, &self.dof_pipeline, dof, &self.hdr_dof_view, true);
                &self.post_bg_tone
            } else if bg_dof {
                run_post(&mut enc, &self.dof_pipeline, dof, &self.hdr_dof_view, true);
                &self.post_bg_clean_dof
            } else {
                clean
            }
        } else if bg_dof {
            run_post(&mut enc, &self.dof_pipeline, &self.post_bg_dof_clean, &self.hdr_dof_view, true);
            &self.post_bg_clean_dof
        } else {
            &self.post_bg_clean
        };
        self.taa_prev_vp.set(center_cam.view_proj);
        self.taa_prev_scene.set(scene.id);
        self.taa_prev_shot.set(shot.start);
        self.taa_prev_center.set(sample_center);
        self.taa_step.set(taa_step);
        self.taa_parity.set(write_a);
        self.taa_initialized.set(temporal);

        if cinematic {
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
        }
        run_post(&mut enc, &self.tonemap_pipeline, output, &self.out_view, true);

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );

        let submission = self.queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        let (tx, mapped) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        Ok(PendingFrame { submission, mapped })
    }

    fn read_frame(&self, readback: &wgpu::Buffer, pending: PendingFrame, rgb_out: &mut Vec<u8>) -> Result<()> {
        // Waiting for the whole queue would serialize all in-flight copies.
        self.device.poll(wgpu::Maintain::WaitForSubmissionIndex(pending.submission));
        pending.mapped.recv().context("GPU map_async channel cerrado")??;
        let mapped = readback.slice(..).get_mapped_range();
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = self.padded_bytes_per_row as usize;
        let wide = self.output == VideoEncoder::Master10;
        let bytes = if wide {6} else if self.output == VideoEncoder::Alpha {4} else {3};
        rgb_out.resize(w*h*bytes, 0);
        use rayon::prelude::*;
        mapped.par_chunks_exact(stride).zip(rgb_out.par_chunks_exact_mut(w*bytes)).for_each(|(src,dst)| {
            if bytes == 4 {
                dst.copy_from_slice(&src[..w*4]);
            } else if wide {
                for (raw, rgb) in src.chunks_exact(4).zip(dst.chunks_exact_mut(6)) {
                    let packed = u32::from_le_bytes(raw.try_into().unwrap());
                    for (ch, shift) in rgb.chunks_exact_mut(2).zip([0,10,20]) {
                        let v = ((packed >> shift) & 1023u32) as u16;
                        ch.copy_from_slice(&((v<<6)|(v>>4)).to_le_bytes());
                    }
                }
            } else {
                for (rgba,rgb) in src.chunks_exact(4).zip(dst.chunks_exact_mut(3)) {
                    rgb.copy_from_slice(&rgba[..3]);
                }
            }
        });
        drop(mapped);
        readback.unmap();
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
        let scene = self.build_gpu_scene(ir)?;

        let cuts = ir.cuts();
        std::fs::write(out_dir.join("cuts.json"), serde_json::to_string_pretty(&cuts)?)?;
        let anchors = project_anchors(ir, &scene.motion);
        std::fs::write(out_dir.join("anclas.json"), serde_json::to_string(&anchors)?)?;

        let mut frames = Vec::new();
        for sh in &ir.shots {
            frames.push(sh.start);
            frames.push((sh.start + sh.end) / 2);
            frames.push(sh.end.saturating_sub(1));
        }

        let mut rgb = Vec::new();
        // A row per shot. Fill the board as we go, keeping only one full frame.
        let portrait = self.height > self.width;
        let tw = (self.width / 2).clamp(if portrait { 180 } else { 320 }, if portrait { 270 } else { 480 });
        let th = (tw * self.height / self.width).max(1);
        let row_height = th + 22;
        let rows = ir.shots.len() as u32;
        let groups = (rows * row_height).div_ceil(65000).max(1);
        let rows_per_group = rows.div_ceil(groups).max(1);
        let mut sheet = image::RgbImage::new(3 * tw * groups, row_height * rows_per_group);
        let labels = OverlayRenderer::new()?;
        for (idx, &f) in frames.iter().enumerate() {
            self.taa_initialized.set(false);
            self.render_frame_rgb(ir, &scene, f, f as f32, 1.0, &mut rgb)?;
            let img = image::RgbImage::from_raw(self.width, self.height, std::mem::take(&mut rgb))
                .ok_or_else(|| anyhow::anyhow!("Buffer RGB inválido"))?;
            img.save_with_format(out_dir.join(format!("f{f:04}.jpg")), image::ImageFormat::Jpeg)?;
            let resized = image::imageops::resize(&img, tw, th, image::imageops::FilterType::Triangle);
            rgb = img.into_raw();
            let shot = idx as u32 / 3;
            let cx = (idx as u32 % 3 + 3 * (shot / rows_per_group)) * tw;
            let cy = (shot % rows_per_group) * row_height;
            image::imageops::overlay(&mut sheet, &resized, cx as i64, cy as i64);
            let label = format!("T{:03}   f{f}   {:.2} s", shot + 1, f as f64 / ir.fps.max(1) as f64);
            let svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="{tw}" height="22"><rect width="100%" height="100%" fill="black"/><text x="7" y="16" fill="white" font-family="Arial,DejaVu Sans,sans-serif" font-weight="700" font-size="13">{label}</text></svg>"#);
            let row = labels.render_svg_to_rgba(&svg, tw, 22)?;
            for (i, p) in row.chunks_exact(4).enumerate() {
                sheet.put_pixel(cx + i as u32 % tw, cy + th + i as u32 / tw, image::Rgb([p[0], p[1], p[2]]));
            }
        }
        if let Some(p) = board_jpg.parent() {
            std::fs::create_dir_all(p)?;
        }
        sheet.save_with_format(board_jpg, image::ImageFormat::Jpeg)?;
        Ok((frames.len(), t0.elapsed().as_secs_f64()))
    }

    /// Render a sparse selection without rebuilding the scene for each image.
    pub fn render_selected_pngs(&mut self, ir: &SceneIr, frames: &[u32], out_dir: &Path) -> Result<f64> {
        let t0 = Instant::now();
        std::fs::create_dir_all(out_dir)?;
        let scene = self.build_gpu_scene(ir)?;
        let mut rgb = Vec::new();
        for &f in frames {
            anyhow::ensure!(f < ir.end, "Fotograma {f} fuera del plan");
            // A standalone image must not depend on the order of the selection.
            self.taa_initialized.set(false);
            self.render_frame_rgb(ir, &scene, f, f as f32, 1.0, &mut rgb)?;
            image::save_buffer(out_dir.join(format!("f{f:04}_rust.png")), &rgb, self.width, self.height, image::ColorType::Rgb8)?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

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
        let scene = self.build_gpu_scene(ir)?;
        let mut rgb = Vec::new();
        self.render_frame_rgb(ir, &scene, frame, frame as f32, 1.0, &mut rgb)?;

        if track.is_some() || subtitles {
            let ov = OverlayRenderer::new()?;
            let grade = scene_grade(ir, track);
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
        let window = ir.render_window(self.only)?;
        let t0 = Instant::now();
        std::fs::create_dir_all(work_meta_dir)?;
        let scene = self.build_gpu_scene(ir)?;
        if self.stats {
            println!("[perfil] Escena y texturas {:.1} ms", t0.elapsed().as_secs_f64()*1000.0);
        }

        // Write cuts.json + exact 3D->2D projected anclas.json
        let cuts = ir.cuts();
        std::fs::write(work_meta_dir.join("cuts.json"), serde_json::to_string_pretty(&cuts)?)?;
        let anchors = project_anchors(ir, &scene.motion);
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
        let grade = scene_grade(ir, track.as_ref());
        let overlay = OverlayRenderer::new()?;

        println!(
            "[xrust3d-render3d] GPU={} | {} ({}x{}, {}f, wgpu+resvg+{encoder:?})",
            self.adapter_name, ir.output, self.width, self.height, ir.end
        );

        let w = self.width;
        let h = self.height;
        let delivery = ir.output_fps.unwrap_or(ir.fps);
        let rate = window.rate;
        let span = 1.0 / rate as f32;
        let (skip, total) = (window.first * rate, (window.last - window.first) * rate);
        let output_cuts = window.output_cuts(&cuts);
        std::fs::write(work_meta_dir.join("cuts_output.json"), serde_json::to_string_pretty(&output_cuts)?)?;
        println!("[xrust3d-render3d] Salida {delivery} fps, {total} fotogramas");
        // Limit RGB working memory at 4K. Staging buffers are needed only for streaming.
        let wide = encoder == VideoEncoder::Master10;
        let alpha = matches!(encoder, VideoEncoder::Alpha | VideoEncoder::Graphics);
        let rgb_bytes = w as usize * h as usize * if wide {6} else if alpha {4} else {3};
        let batch_sz = (128 * 1024 * 1024 / rgb_bytes).clamp(1, 16).min(total as usize);
        let budget = std::env::var("XRUST3D_STAGING_MB").ok().and_then(|v|v.parse::<usize>().ok())
            .unwrap_or(96).clamp(1,4096)*1024*1024;
        let max_depth = (budget / self.readback_buf.size() as usize).clamp(1,3);
        let depth = std::env::var("XRUST3D_READBACKS").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(3).clamp(1, max_depth).min(batch_sz);
        let extra: Vec<_> = (1..depth).map(|_| self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("video_readback"),
            size: self.readback_buf.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })).collect();
        let slots: Vec<_> = std::iter::once(&self.readback_buf).chain(&extra).collect();
        let mut batch_bufs = vec![Vec::new(); batch_sz];
        let mut submit_secs = 0.0;
        let mut read_secs = 0.0;
        let mut overlay_secs = 0.0;
        let mut batch_start: u32 = u32::MAX;

        use rayon::prelude::*;

        let stats = encode_video_frames_from_callback_depth(
            w,
            h,
            delivery,
            total,
            audio_wav,
            out_mp4,
            encoder,
            wide,
            |f, frame_rgb| {
                if batch_start == u32::MAX || f >= batch_start + batch_sz as u32 {
                    batch_start = f;
                    let count = ((total - f) as usize).min(batch_sz);
                    // Keep the temporal passes ordered, but only wait for the oldest copy
                    // before reusing its slot. The final partial batch is drained in order.
                    if encoder == VideoEncoder::Graphics {
                        for buf in &mut batch_bufs[..count] {
                            buf.resize(rgb_bytes, 0);
                            buf.fill(0);
                        }
                    } else {
                    let mut pending = std::collections::VecDeque::with_capacity(depth);
                    for k in 0..count {
                        let index = skip + f + k as u32;
                        let center = (index as f32 + 0.5) * span - 0.5;
                        let start = Instant::now();
                        let job = self.submit_frame(ir, &scene, index / rate, center, span, slots[k % depth])?;
                        submit_secs += start.elapsed().as_secs_f64();
                        pending.push_back((k, job));
                        if pending.len() == depth {
                            let (i, oldest) = pending.pop_front().unwrap();
                            let start = Instant::now();
                            self.read_frame(slots[i % depth], oldest, &mut batch_bufs[i])?;
                            read_secs += start.elapsed().as_secs_f64();
                        }
                    }
                    let start = Instant::now();
                    for (i, job) in pending {
                        self.read_frame(slots[i % depth], job, &mut batch_bufs[i])?;
                    }
                    read_secs += start.elapsed().as_secs_f64();
                    }
                    let overlay_start = Instant::now();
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
                            let cur_f = (skip + batch_start + k as u32) / rate;
                            // Smooth 2–3 frame directional whip-blur on explicit shot transitions (applied BEFORE crisp 2D subs!)
                            for sh in shots_ref {
                                if alpha { break; }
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
                            let at = (skip + batch_start + k as u32) as f64;
                            let mut sample = (at + 0.5) / rate as f64 - 0.5;
                            if let Some(sh) = shots_ref.iter().find(|sh| sh.start <= cur_f && cur_f < sh.end) {
                                sample = sample.clamp(sh.start as f64, sh.end.saturating_sub(1) as f64);
                            }
                            xrust3d_render2d::overlay_rgb_sample(
                                ov_ref,
                                rgb,
                                w,
                                h,
                                cur_f,
                                sample,
                                tr_ref,
                                words_ref,
                                subtitles,
                                gr_ref,
                            )?;
                            Ok(())
                        })?;
                    overlay_secs += overlay_start.elapsed().as_secs_f64();
                }
                let slot = (f - batch_start) as usize;
                std::mem::swap(frame_rgb, &mut batch_bufs[slot]);
                if f > 0 && (f % 300 == 0 || f + 1 == total) {
                    let dt = t0.elapsed().as_secs_f64();
                    let fps_now = (f + 1) as f64 / dt.max(0.001);
                    println!("[xrust3d-render3d]   {}/{total} ({:.1} fps, {:.1}s)", f + 1, fps_now, dt);
                }
                Ok(())
            },
        )?;

        let elapsed = t0.elapsed().as_secs_f64();
        if self.stats {
            let ms = 1000.0 / total as f64;
            println!("[perfil] {depth} buffers | ms por cuadro en CPU: preparar/enviar {:.2}, esperar/leer {:.2}, composición {:.2}, resto {:.2}",
                submit_secs * ms, read_secs * ms, overlay_secs * ms,
                (elapsed - submit_secs - read_secs - overlay_secs).max(0.0) * ms);
        }
        Ok((total, elapsed, stats.bytes_written))
    }
}

/// Compute exact 2D anchor projections (`anclas.json`) for every frame 0..ir.end in pure Rust!
fn project_anchors(ir: &SceneIr, motion: &SceneMotion) -> AnchorTrackFile {
    let stages: HashMap<_, _> = ir.stages.iter().map(|s| (s.name.as_str(), s)).collect();
    let (cw, ch) = if ir.portrait { (1080u32, 1920u32) } else { (1920u32, 1080u32) };
    let mut tracks: HashMap<String, Vec<Option<[f64; 2]>>> = HashMap::new();
    for a in &ir.actors {
        for aname in a.anchors.keys() {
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
        let stage = stages[shot.set.as_str()];
        let origin = Vec3::from(stage.origin.map(|v| v as f32));
        let cam = eval_camera(shot, origin, f as f32, cw, ch);

        for (idx, sp) in ir.stage_props.iter().enumerate() {
            if sp.anchors.is_empty() || sp.set != shot.set {
                continue;
            }
            if let Some([ws, we]) = sp.window {
                if f < ws || f >= we {
                    continue;
                }
            }
            let m = if sp.is_procedural() {
                let Some(first) = motion.instances(ir, idx, f as f32).into_iter().next() else { continue };
                Mat4::from_translation(origin) * first.mat
            } else {
                let (loc, rot, sc) = eval_stage_prop_pose(sp, f as f32);
                Mat4::from_translation(origin + loc) * trs_deg([0.0; 3], rot, [sc; 3])
            };
            for (aname, off) in &sp.anchors {
                let wp = m.transform_point3(Vec3::new(off[0] as f32, off[1] as f32, off[2] as f32));
                if let Some(vec_t) = tracks.get_mut(aname) {
                    vec_t[f as usize] = project_world_to_canvas(cam.view_proj, wp, cw as f32, ch as f32);
                }
            }
        }

        for a in &ir.actors {
            if a.set != shot.set {
                continue;
            }
            if let Some([ws, we]) = a.window {
                if f < ws || f >= we {
                    continue;
                }
            }
            if a.anchors.is_empty() {
                continue;
            }
            let pose = eval_actor_pose_ik(a, &stage.components, f as f32, shot.start as f32, ir.ik);
            let bones = compute_bones(origin, &pose, SecondaryPose::default());
            for (aname, anchor) in &a.anchors {
                let bone = BoneId::from_name(&anchor.bone);
                let off = Vec3::from(anchor.offset.map(|v| v as f32));
                let wp = bones.get(bone).transform_point3(off);
                if let Some(vec_t) = tracks.get_mut(aname) {
                    vec_t[f as usize] = project_world_to_canvas(cam.view_proj, wp, cw as f32, ch as f32);
                }
            }
        }
    }

    AnchorTrackFile { start: 0, end: Some(ir.end), width: Some(cw), height: Some(ch), tracks }
}

/// Build every set and object on the CPU, so `validate` reports unknown names before rendering.
pub fn check_scene(ir: &SceneIr, paths: &StudioPaths) -> Result<()> {
    check_scene_with_anchors(ir, paths).map(|_| ())
}

/// CPU preflight and rendering share projection, IK and authored timing.
/// This also checks procedural targets and drawings before starting the GPU.
pub fn check_scene_with_anchors(ir: &SceneIr, paths: &StudioPaths) -> Result<AnchorTrackFile> {
    let mut check_models = ir.models.clone();
    for actor in &ir.actors {
        speech::Voice::load(actor.speech.as_ref(), &paths.root)?;
        if let Some(w) = wardrobe::Wardrobe::read(actor, &paths.root, &ir.models)? {
            check_models.extend(w.direct_glbs());
        }
    }
    glb::load(&check_models, &paths.root, matches!(ir.finish, xrust3d_core::plan::Finish::Original | xrust3d_core::plan::Finish::Master))?;
    let mut textures = Vec::new();
    for st in &ir.stages {
        build_stage(&st.name, Vec3::ZERO, &st.components, &ir.sky_color, 1.0, &paths.public_assets, &mut textures, &ir.models)?;
    }
    let meshes = ir.stage_props.iter()
        .map(|sp| build_stage_prop_meshes(sp, &ir.models))
        .collect::<Result<Vec<_>>>()?;
    let motion = SceneMotion::new(ir, &meshes)?;
    Ok(project_anchors(ir, &motion))
}
