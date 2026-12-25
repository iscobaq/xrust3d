# xrust3d Architecture

Technical overview of the GPU FrameGraph, animation/IK solvers, deterministic secondary physics, procedural SVG-to-GPU asset pipeline, and MCP server in `xrust3d`.

---

## 1. GPU FrameGraph (`wgpu` DX12 / Vulkan / Metal)

Each output frame executes a multi-pass HDR pipeline (`Rgba16Float`) with direct readback into the 2D compositor and FFmpeg/NVENC video pipe (no intermediate frame files on disk):

```mermaid
flowchart TD
    S["1. Shadow Depth Passes<br/>4096x4096 Sun PCSS + Alpha-Mask Pass + 2 Far Cascades + 6x 768x768 Lamp Cube Maps"] --> M["2. Main MRT MSAA 4x Pass<br/>Procedural/Cinema Sky -> Multi-Lobe PBR & glTF 2.0 Skinned PBR -> Decals -> Alpha-Blend Pass"]
    M --> HDR["hdr_resolve (Rgba16Float: RGB + Linear Depth)"]
    M --> GBUF["gbuf_center (Rgba16Float: OctNormal.rg + SSRMask.b + Class.a)"]
    HDR --> ACC["3. Adaptive 180-deg Shutter Accum (hdr_accum)"]
    ACC --> SSGI["4. Half-Res SSGI + Horizon HBAO + 8-Step Contact Shadows<br/>+ Bilateral Depth-Aware Blur H/V"]
    GBUF --> SSGI
    ACC --> VOL["5. Half-Res Volumetric Pass<br/>16-Step Shadow God Rays (HG) + Mie Halos + Height Fog"]
    S --> VOL
    ACC --> COMP["6. Full-Res Deferred Composite<br/>HBAO/SSGI + 20-Step Hierarchical SSR (4-Step Binary) + Volumetrics + 256 Dynamic Lamps"]
    GBUF --> COMP
    SSGI --> COMP
    VOL --> COMP
    COMP --> TAA["7. Temporal Anti-Aliasing (Ping-Pong)<br/>Halton(2,3) + prev_view_proj + 3x3 YCoCg Variance Clipping"]
    TAA --> DOF["8. 12-Tap Golden-Angle Bokeh DoF (hdr_dof)"]
    DOF --> BLOOM["9. Dual-Tier Bloom (Half + Quarter Res)"]
    DOF --> TONE["10. ACES / AgX Filmic Tonemap + Split-Grade + Film Grain + Vignette -> sRGB"]
    BLOOM --> TONE
    TONE --> OVERLAY["11. In-Memory resvg 2D Vector Composite -> Direct FFmpeg NVENC/x264 MP4 Pipe"]
```

### Key Pipeline Design Details

- **Full glTF 2.0 PBR & Skinning (`glb.rs`):** supports `baseColor`, OpenGL `normal` maps via screen-space cotangent frames (`cotangent_frame`), `metallicRoughness` + `occlusion` (ORM), `emissive` textures + `KHR_materials_emissive_strength`, mipmap generation, dedicated `alpha_shadow_pipeline` for `alphaMode: MASK` foliage, `transparent_pipeline` for `alphaMode: BLEND`, and full glTF skeletal `skins` + `animations` playback.
- **Large-World Lighting (`shade.rs` & `batch.rs`):** opt-in two-cascade texel-snapped far sun shadows (`shadow_reach`), up to 256 dynamic point lamps with 6 nearest 768×768 cube shadow maps, plus GPU instancing, frustum culling, and crowd LOD for 10,000+ object scenes.
- **G-Buffer preservation on decals:** the decal pass writes color with alpha blending while preserving linear depth (`.a`) and skipping G-Buffer normal overwrites so face/surface decals inherit clean underlying normals and depth.
- **DX12-safe PCSS shadows:** 12-tap blocker search samples the 4096×4096 depth map directly via `textureLoad`, followed by a 24-tap IGN-rotated Vogel disk hardware PCF pass (`textureSampleCompare`).
- **Cut-aware TAA:** sub-pixel Halton(2, 3) jitter and history blending automatically reset on hard camera cuts and storyboard jumps to prevent ghosting.
- **Cinema Night Sky & AgX Tonemapping:** Fresnel sky-dome specular IBL, Milky Way band + pinpoint stars, Lommel-Seeliger celestial shading, AgX filmic tonemapping, and subtle cinema grain.
- **FP32 numerical safety (`NaN/Inf`-proof):** shader power, normalization, and HDR outputs are guarded (`safe_pow`, `safe_norm`, `finite_rgb`) to prevent `NaN` propagation across separable bloom passes.

---

## 2. Inverse Kinematics (`crates/xrust3d-render3d/src/ik.rs`)

- **`solve_foot_grounding`**: adjusts pelvis height and subtle hip roll to match terrain/stage elevations (`stage_ground_height`), automatically skipped when an actor is tumbling or knocked down (`root_rot`).
- **`solve_hand_aim_ik`**: closed-form spherical analytical solver for arm aiming with subtle torso follow-through for extended reaches.
- **`solve_head_look_at`**: orientates head rotation toward any 3D world target within anatomical yaw/pitch limits.

---

## 3. Deterministic Secondary Physics (`crates/xrust3d-render3d/src/physics.rs`)

- Uses a fixed-step **60 Hz semi-implicit symplectic Euler** damped spring integrator over a strictly bounded local window `[max(shot_start, t - 16f), t]`.
- Because integration depends only on the bounded local window within the active shot, random-access frames (`--board`, `preview`) produce identical results to sequential 60 fps renders with zero cross-cut bleed.
- Drives hair (`BoneId::HairSec`), scarves/accessories (`BoneId::ScarfSec`), and wind-responsive hanging props (`eval_pendulum_sway`).

---

## 4. Procedural SVG-to-GPU Textures & Non-Modal 2D Overlays

- **In-memory texture synthesis (`academy_textures.rs`):** `OverlayRenderer::render_svg_to_rgba` rasterizes 512×512 outfit, hair-strand, and facial expression textures plus 1024×256 architectural signage via `resvg` and uploads them straight to `TextureCache`.
- **Non-modal 2D layer (`xrust3d-render2d`):** renders word-timed captions, corner stickers (`sello`), editorial ribbons (`cinta`), and 3D world-anchored effects (`estrellas_mareo`, `reaccion_manga`) directly onto the transparent frame buffer with zero background dimming.

---

## 5. Moving Objects and the Articulated Rig

- **`rig.rs`**: splits each limb mesh at the elbow/knee and closes the cut with a cylinder that follows the limb's outline; two-bone IK, distance-driven gait, knock and kneel. Only runs for `rig: "articulated"`, so one-piece actors keep their exact output.
- **`models.rs`**: primitives to meshes with object-space procedural surfaces (a texture never swims when its object moves), plus Voronoi fracture into closed chunks.
- **`batch.rs`**: every copy is an instance. Copies that never move are uploaded once per scene; frustum culling and, for crowds only, lighter meshes pick what each view draws.
- **`shade.rs`**: opt-in lighting for large sets: two texel-snapped far cascades (`shadow_reach`) and up to 256 lamps, the nearest six with cube shadows (`lamp`). A plan without them renders as before.
- **`live.rs`** and `xrust3d-cli/src/vivo.rs`: the live view. One render thread, a server bound to 127.0.0.1 and a single page; files are watched by modification time.
- **`objects.rs`**: growth, layouts and swarms are closed-form functions of the frame. Rigid bodies run once in Rapier (`enhanced-determinism`, 4 substeps) when the scene is built and are replayed from two samples per frame, so `--board`, `preview` and full renders agree.

---

## 6. Native MCP Server (`crates/xrust3d-cli/src/mcp.rs`)

- Speaks standard JSON-RPC 2.0 over `stdio`.
- Fast read/validation commands execute directly in-process; GPU rendering commands spawn isolated child invocations of the `xrust3d` binary with captured output so rendering logs never interfere with the JSON-RPC `stdout` transport.
