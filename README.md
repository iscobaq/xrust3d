# xrust3d

**xrust3d** is a native 3D animation, rendering, and video production engine written in pure Rust (`wgpu` DX12/Vulkan + `resvg` + FFmpeg/NVENC), with a built-in **Model Context Protocol (MCP)** server.

It compiles declarative JSON scene plans into 60 fps rendered MP4 videos with PBR shading, global illumination, soft shadows, inverse kinematics, secondary physics, procedural 2D vector overlays, EBU R128 audio mixing, and automated decoded video QA.

---

## Features

- **GPU PBR Renderer (`wgpu` DX12 / Vulkan)**
  - Multi-lobe BRDF with Charlie cloth sheen, dual-lobe anisotropic hair, RGB subsurface skin scattering, dielectric clearcoat, and procedural surface normal mapping.
  - 4096×4096 PCSS soft shadows (Vogel disk PCF) + screen-space micro-contact shadows + horizon ambient occlusion (HBAO).
  - Screen-space global illumination (SSGI) with depth-aware bilateral filtering and 32 dynamic scene/bounce lights.
  - 20-step hierarchical screen-space reflections (SSR) with binary refinement.
  - Shadow-occluded volumetric lighting (Henyey-Greenstein scattering, Mie halos, height fog).
  - Temporal Anti-Aliasing (Halton 2,3 sub-pixel jitter + YCoCg neighborhood variance clipping), bokeh depth of field, sky-dome specular IBL, and ACES / AgX filmic tonemapping.
  - Full glTF 2.0 / GLB PBR materials (`baseColor`, OpenGL `normal` maps via cotangent frame, metallic-roughness/AO, `emissive` textures + `KHR_materials_emissive_strength`, alpha-masked foliage shadow pass, and alpha-blended transparency) plus skeletal skinning & animation clip playback.
- **Living scenes** ([docs/MOTOR_VIVO.md](docs/MOTOR_VIVO.md), in Spanish)
  - Articulated characters (`rig: "articulated"`): elbows, knees, attached shoulders, automatic walk/run with planted feet, knock and kneel actions, animated scale.
  - Models built from primitives in the plan, growth (`pop`, `rise`, `stretch`, `sprout`), up to 600 staggered copies, and swarms that stream, orbit, spiral or burst around a character.
  - Deterministic rigid-body physics (Rapier) and real fracture that also plays in reverse.
- **Animation & Rigging**
  - Analytical inverse kinematics (foot grounding, hand aim IK, head look-at IK with anatomical clamps).
  - Deterministic 60 Hz damped-spring secondary physics for hair, accessories, and wind-driven props.
  - glTF / GLB mesh import (`gltf`) alongside built-in procedural character, hair, outfit, and environment generators.
- **2D Vector Compositor & Audio**
  - In-memory SVG rasterization (`resvg`) for crisp word-by-word captions, non-modal corner badges, world-anchored callouts, and procedural GPU textures.
  - Direct FFmpeg/NVENC (`h264_nvenc` / `libx264`) streaming encoder without intermediate JPEG frames on disk.
  - Multi-track audio synthesis/mixing normalized to EBU R128 (`-14.5 LUFS`).
- **Built-in QA & Validation**
  - Static 3D coherence checks (actor collisions, cropped heads, sightline blocking, duplicate setups, audio↔subtitle sync).
  - Decoded video QA (motion deltas, frozen-frame detection, cut rhythm, luma/contrast, black/blown frame checks).
- **Native MCP Server (`xrust3d mcp`)**
  - JSON-RPC 2.0 over `stdio` compiled directly into the `xrust3d` binary for integration with AI coding/creative assistants.

---

## Workspace Layout

```text
xrust3d/
├── Cargo.toml                  # Rust workspace (7 crates)
├── README.md
├── docs/
│   ├── ARCHITECTURE.md         # GPU FrameGraph, IK, physics, and pipeline internals
│   └── MOTOR_VIVO.md           # Characters, growth, swarms, physics, fracture (Spanish)
├── examples/
│   ├── academia_practica/      # Sample scene (plan.json, ayudas.json, words.json)
│   ├── ciudad_viva/            # Live interactive scene preview example
│   ├── isco_v4/                # ISCO's official look in motion
│   ├── llamas/                 # Fire and energy aura demo
│   ├── motor_vivo/             # Demo of growth, swarms, physics and the articulated rig
│   └── nino_luna_bosque/       # 12s 4-shot nocturnal forest + approaching moon PBR/skinned GLB scene
├── mcp/
│   └── mcp_config.example.json # MCP client configuration template
└── crates/
    ├── xrust3d-core/           # Scene IR compiler, 2D cue timeline, 3D coherence validator
    ├── xrust3d-render3d/       # wgpu 3D engine, WGSL shaders, IK, secondary physics, procedural worlds/assets
    ├── xrust3d-render2d/       # resvg 2D overlay compositor, color grading, FFmpeg/NVENC pipe
    ├── xrust3d-audio/          # Multi-track audio mixer and EBU R128 loudness normalization
    ├── xrust3d-qa/             # Decoded video QA analyzer and contact sheets
    ├── xrust3d-blender/        # Optional external Blender bridge
    └── xrust3d-cli/            # `xrust3d` CLI binary + native MCP server
```

---

## Requirements

- **Rust** (stable toolchain, edition 2021)
- **GPU** with DX12, Vulkan, or Metal support
- **FFmpeg** available in `PATH` (`h264_nvenc` optional; `x264` supported everywhere)

---

## Build & Test

```bash
cargo test --workspace
cargo build --release
```

The compiled binary is generated at `target/release/xrust3d` (`target/release/xrust3d.exe` on Windows).

---

## Quick Start (CLI)

### Inspect GPU and active renderer capabilities
```bash
./target/release/xrust3d info
```

### Initialize a new project/episode scaffold
```bash
./target/release/xrust3d --root ./studio init my_scene --duration-secs 12
```

### Validate 3D coherence, timings, and 2D cues
```bash
./target/release/xrust3d --root ./studio validate my_scene
```

### Watch an episode live while editing its plan
```bash
./target/release/xrust3d --root ./studio vivo my_scene
```

### Render a fast storyboard contact sheet
```bash
./target/release/xrust3d --root ./studio render3d my_scene --board
```

### Produce a 60 fps MP4 video
```bash
./target/release/xrust3d --root ./studio produce my_scene \
  --audio ./studio/episodes/my_scene/mix.wav \
  --out ./output/my_scene.mp4 \
  --encoder nvenc
```

### Run automated decoded QA on a rendered video
```bash
./target/release/xrust3d qa ./output/my_scene.mp4
```

You can also set `XRUST3D_ROOT` instead of passing `--root` on every invocation.

---

## MCP Server (`xrust3d mcp`)

`xrust3d` includes a native **Model Context Protocol** server over `stdio` (JSON-RPC 2.0) with no external runtime dependencies.

Add it to your MCP client configuration (see [mcp/mcp_config.example.json](mcp/mcp_config.example.json)):

```json
{
  "mcpServers": {
    "xrust3d": {
      "command": "/path/to/xrust3d/target/release/xrust3d",
      "args": ["mcp"],
      "env": {
        "XRUST3D_ROOT": "/path/to/your/studio_workspace"
      }
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
|---|---|
| `engine_info` | Query GPU adapter, active workspace paths, and renderer capabilities |
| `list_catalog` | Return JSON catalog of built-in worlds, actors, hairstyles, procedural textures, props, and 2D cues |
| `list_episodes` | List episodes in the workspace and their available source files |
| `init_episode` | Scaffold a new episode (`plan.json`, `ayudas.json`, `audio.json`, `words.json`) |
| `validate_episode` | Run 3D plan compilation, coherence audit, and audio↔subtitle sync checks |
| `render_storyboard` | Generate a storyboard contact sheet (`--board`) |
| `produce_video` | Run the full GPU 3D → 2D SVG → FFmpeg/NVENC MP4 pipeline |
| `qa_video` | Run decoded video QA metrics (motion, cuts, luma, black/blown frames) |
| `render_preview` | Render a single composited 3D+2D preview frame as PNG |

### Exposed MCP Resources

- `xrust3d://docs/catalog` — Full JSON asset and feature catalog
- `xrust3d://docs/architecture` — Technical engine architecture (`docs/ARCHITECTURE.md`)

---

## Scene Configuration (`plan.json`)

Render features can be toggled per scene in `plan.json`:

```json
{
  "gi": true,
  "volumetrics": true,
  "taa": true,
  "ssr": true,
  "secondary_physics": true,
  "ik": true
}
```

Actor keyframes support optional inverse kinematics targets and full-body orientation:

```json
{
  "loc": [0.0, 2.5, 0.0],
  "root_rot": [0.0, 0.0],
  "look_at": [0.0, 3.4, 1.8],
  "hand_r_target": [0.4, 3.1, 1.4]
}
```

---

## License

MIT
