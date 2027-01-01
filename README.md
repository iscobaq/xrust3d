<div align="center">

# xrust3d

**Programmable 3D, 2D vector, audio, and 60 fps video production engine in a single pure-Rust binary.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Edition%202021-orange.svg)](Cargo.toml)
[![GPU](https://img.shields.io/badge/GPU-wgpu%20DX12%20%7C%20Vulkan%20%7C%20Metal-2ea44f.svg)](docs/ARCHITECTURE.md)
[![MCP](https://img.shields.io/badge/MCP-Native%20JSON--RPC%202.0-6f42c1.svg)](#mcp-server-xrust3d-mcp)

<br />

<img src="docs/media/demo.gif" alt="xrust3d real-time 3D + 2D video demo reel" width="760" />

<br />

*Declarative JSON in → GPU PBR 3D (`wgpu`) + in-memory 2D SVG overlays (`resvg`) + EBU R128 audio + direct NVENC/x264 60 fps MP4 out — zero intermediate frame files on disk.*

</div>

---

[Producción con ISCO · guía, ejemplo y revisión por planos](docs/PRODUCCION_ISCO.md)

## Showcase

All four styles below were compiled and encoded directly to 1080p 60 fps MP4 by **`xrust3d`** on a single laptop GPU (NVIDIA GeForce RTX 4060 Laptop GPU):

![xrust3d multi-style showcase grid](docs/media/showcase_grid.jpg)

| Scene Style | What `xrust3d` Does in One Pass | Measured 1080p Throughput |
|---|---|---:|
| **Realistic Cinema PBR + Skinned GLB** (`examples/nino_luna_bosque`) | Full glTF 2.0 PBR (`baseColor`, OpenGL `normal`, `ORM`, `emissive`, alpha-masked foliage shadow pass), skeletal skinning, AgX night sky | **41.9 fps** (NVENC) / **38.1 fps** (x264) |
| **Stylized 3D + Live 2D Vector Overlays** (`examples/academia_practica`) | 14 characters, 12 shots, 20 procedural SVG GPU textures + animated non-modal 2D stickers, manga FX, and word-timed captions (`resvg`) | **61.6 fps** (`1.03×` real-time!) |
| **Massive Instanced Worlds + 256 Lamps** (`examples/ciudad_viva`) | **13,262 scene objects**, day-to-night lighting, 2 far shadow cascades (`shadow_reach`), 256 dynamic lamps (6× 768² cube shadow maps), GPU culling & LOD | **14.4 fps** (1080×1920) |
| **Living Physics, Fracture & Swarms** (`examples/motor_vivo`) | Articulated character rig, Rapier3D deterministic rigid bodies, Voronoi fracture & reverse-fracture, 600-object swarms, procedural growth | **55.1 fps** (1080×1920) |

---

## Why xrust3d?

Traditional automated video pipelines glue together 3–4 heavy runtimes (a 3D DCC or game engine → PNG/EXR image sequence on disk → After Effects / Remotion Chromium compositor → FFmpeg encoding script). **`xrust3d`** collapses that entire stack into **one 19.7 MB native Rust binary**:

- **3D + 2D + Audio + Video in one streaming pipe:** GPU frames flow straight from `wgpu` into the in-memory `resvg` 2D vector compositor and directly into FFmpeg (`h264_nvenc` or `libx264`) — no gigabytes of temporary PNGs.
- **Deterministic & scriptable:** Every shot, camera keyframe, IK target, Rapier3D physics replay, Voronoi fracture, and word-synced 2D cue is driven by declarative JSON (`plan.json`, `ayudas.json`, `words.json`).
- **Live hot-reload preview (`xrust3d vivo`):** Interactive browser viewport on `127.0.0.1` with free-camera inspection and automatic reload on save.
- **AI-ready out of the box (`xrust3d mcp`):** Built-in JSON-RPC 2.0 Model Context Protocol server over `stdio` with zero external runtime dependencies.

---

## Benchmarks

> **Test Hardware & Environment:** Intel Core i9-13900H (14C / 20T), NVIDIA GeForce RTX 4060 Laptop GPU (DX12 / OptiX), Windows 11, FFmpeg H.264 output. All measurements are **real wall-clock runs** executed on this machine.

### 1. Cross-Engine Comparison at Full HD (`1920×1080`)

Comparing end-to-end 1080p video generation (render + encode) and installation footprint across engines on the same hardware:

| Engine & Configuration | Render Paradigm | Scene / Scope | Measured Throughput | Est. 12 s @ 60 fps (720 f) | 3D + 2D + MP4 All-in-One | Disk Footprint |
|---|---|---|---:|---:|---|---:|
| **`xrust3d` (NVENC)** | Native Rust `wgpu` PBR + `resvg` 2D + NVENC pipe | `academia_practica` (3D + live 2D SVG) / `nino_luna_bosque` (exact GLBs) | **61.6 fps** (3D+2D)<br>**41.9 fps** (GLB PBR) | **11.7 s** (3D+2D)<br>**17.2 s** (GLB PBR)* | **Yes (single binary)** | **19.7 MB** |
| **`xrust3d` (x264 CPU encode)** | Native Rust `wgpu` PBR + `libx264` pipe | `nino_luna_bosque` (exact GLBs, 720 f) | **38.1 fps** | **18.9 s*** | **Yes (single binary)** | **19.7 MB** |
| **Remotion 4 (`@remotion/three`)** | Headless Chromium ANGLE WebGL + React 2D (6× concurrency) | `ThroneHallBenchmark` (3D+2D, 90 f, warm cache / cold) | **2.83 fps** warm<br>**2.26 fps** cold | ~4.2 min warm<br>~5.3 min cold | Yes (Node + Chromium) | 4,186 MB (`node_modules`) |
| **Blender 5.3 EEVEE (Fast)** | GPU rasterizer (RT **off**, 8 TAA samples) → H.264 MP4 | Exact same `nino_luna_bosque` GLBs (60 f) | **1.58 fps** | ~7.6 min | 3D + VSE (scripted) | 955 MB |
| **Blender 5.3 EEVEE (RT On)** | GPU rasterizer + screen-space RT (16 TAA samples) → H.264 | Exact same `nino_luna_bosque` GLBs (60 f) | **0.73 fps** | ~16.4 min | 3D + VSE (scripted) | 955 MB |
| **Bob 1.3 (CPU Path Tracer)** | Unbiased CPU path tracer (16 spp, 6 bounces, 20 threads) | Single 9K-tri asset (`luna_realista.pipe`, 1 f PNG) | **0.16 fps** (`6.28 s/f`) | ~75 min (single asset) | No (stills / `.glb` authoring) | **1.2 MB** |
| **Blender 5.3 Cycles (OptiX GPU)** | Hardware RT path tracer (32 spp + OpenImageDenoise) → H.264 | Exact same `nino_luna_bosque` GLBs (10 f) | **0.08 fps** (`11.9 s/f`) | ~2.4 hours | 3D + VSE (scripted) | 955 MB |

### 2. `xrust3d` Throughput Across Workloads (Full Cold Start vs Render + Encode)

| Example Workload | Resolution & Length | Output Frames | Scene Load + GPU Render + MP4 Encode | Throughput | Full Cold Wall Time* | Output MP4 |
|---|---|---:|---:|---:|---:|---:|
| `academia_practica` (3D + 2D SVG + captions) | `1920×1080` @ 60 fps (18.0 s) | 1,080 f | **17.54 s** | **61.6 fps** (`1.03× RT`) | 33.46 s | 61.5 MB |
| `motor_vivo` (Physics + Fracture + Swarms) | `1080×1920` @ 60 fps (26.7 s) | 1,600 f | **29.02 s** | **55.1 fps** (`0.92× RT`) | 43.88 s | 76.9 MB |
| `nino_luna_bosque` (glTF 2.0 PBR + Skinning, NVENC) | `1920×1080` @ 60 fps (12.0 s) | 720 f | **17.19 s** | **41.9 fps** (`0.70× RT`) | 34.76 s | 57.4 MB |
| `nino_luna_bosque` (glTF 2.0 PBR + Skinning, x264) | `1920×1080` @ 60 fps (12.0 s) | 720 f | **18.91 s** | **38.1 fps** (`0.63× RT`) | 33.67 s | 95.1 MB |
| `ciudad_viva` (13,262 objects + cascades + 256 lamps) | `1080×1920` @ 60 fps (12.0 s) | 720 f | **50.11 s** | **14.4 fps** (`0.24× RT`) | 65.59 s | 34.0 MB |
| Storyboard Contact Sheet (`--board`, 36 f / 12 f) | `640×360` contact JPG | 36 f / 12 f | **1.20 s / 1.50 s** | **30.0 / 8.0 fps** | **3.12 s / 3.20 s** | Contact JPG |

> **Methodology & Fair Trade-off Notes:**
> - **\*Cold-start shader compile:** On DX12, `produce` performs a one-time ~15 s full-optimization WGSL pipeline compile before streaming frames (`34.76 s` cold wall time for `nino_luna_bosque`, `33.46 s` for `academia_practica`). Interactive workflows (`xrust3d vivo` and `--board`) use fast-compile mode (`~1.5–1.9 s` startup).
> - **Rasterization vs. Path Tracing:** Blender Cycles and [Bob](https://github.com/Bndrwe/bob) are physically unbiased path tracers (ideal for hero stills, caustics, and multi-bounce global light). `xrust3d` is a real-time GPU PBR rasterizer built for fast automated video production. In practice, **Bob and Blender pair naturally with `xrust3d`** — author `.glb` assets in Bob or Blender, then animate, composite 2D graphics, and render 60 fps MP4s in seconds with `xrust3d`.
> - **Reproduce locally:**
>   ```bash
>   ./target/release/xrust3d --root ./studio produce academia_practica \
>     --plan examples/academia_practica/plan.json --encoder nvenc --out bench.mp4
>   ```

---

## Core Capabilities

| Subsystem | Highlights |
|---|---|
| **GPU PBR Renderer (`wgpu`)** | Multi-lobe BRDF (Charlie cloth sheen, dual-lobe anisotropic hair, RGB SSS skin, dielectric clearcoat), 4096×4096 PCSS Vogel shadows + micro-contact shadows, SSGI + HBAO, 20-step hierarchical SSR, 16-step volumetric god rays + Mie halos, Halton(2,3) TAA with YCoCg variance clipping, bokeh DoF, dual-tier bloom, ACES & AgX filmic tonemapping |
| **glTF 2.0 / GLB & Large Worlds** | Full glTF PBR (`baseColor`, OpenGL `normal` via cotangent frame, `ORM`, `emissive` + `KHR_materials_emissive_strength`, `KHR_materials_clearcoat`, `KHR_materials_sheen`, `KHR_materials_ior`, `MASK` alpha shadow pass, `BLEND` transparency), skeletal `skins` & `animations`, morph targets / blendshapes (`morph()`, `cloth()`, `soft()`), 2 far sun shadow cascades (`shadow_reach`), up to **256 dynamic lamps** (6 nearest 768² cube shadow maps), GPU instancing, frustum culling, and crowd LOD |
| **Mixed 2D & 3D** | Crayon drawings and handwriting that draw themselves inside the 3D world (`kind: "drawing"`), characters that turn into drawings and back (`sketch`), and seven looks per shot (`style`: notebook, comic, pixel, security screen, blueprint, ink, neon) ([examples/estilos](examples/estilos/plan.json)) |
| **Living Scenes & Physics** | Articulated rigs (`rig: "articulated"` with automatic gait, IK, knock/kneel), analytical Foot/Hand/Head IK, deterministic 60 Hz damped-spring secondary physics, **Rapier3D** deterministic rigid-body simulation, **Voronoi fracture & reverse-fracture**, procedural growth (`pop`, `rise`, `stretch`, `sprout`), swarms (`stream`, `orbit`, `vortex`, `burst`), weather (`rain`, `bolt`), fire/energy `auras`, and 3D `label` counters ([docs/MOTOR_VIVO.md](docs/MOTOR_VIVO.md)) |
| **2D Vector, Audio & QA** | In-memory `resvg` SVG rasterizer for word-timed captions, non-modal stickers, ribbons, manga FX, and procedural GPU textures; direct FFmpeg NVENC/x264 streaming; EBU R128 (`-14.5 LUFS`) audio mixer; static 3D coherence validator + decoded video QA (`xrust3d qa`) |
| **Live Preview & MCP** | `xrust3d vivo` local browser preview with file-watch hot-reload and free camera; native JSON-RPC 2.0 `xrust3d mcp` server over `stdio` |
| **GPU Video Editor (NLE)** | `xrust3d edit` & `xrust3d inspect`: multi-track video/image/`scene3d` timeline, silence removal, PiP/split-screen/blur-fill, Adobe `.cube` 3D LUTs, 17 GPU motion-blur transitions, motion graphics, karaoke subtitles & J/L-cut broadcast audio ([docs/EDITOR_VIDEO.md](docs/EDITOR_VIDEO.md)) |

---

## Quick Start

### Download (Windows)

Get the zip from [Releases](https://github.com/iscobaq/xrust3d/releases/latest), unzip it and make a first video from that folder. No Rust needed, only a GPU and FFmpeg in `PATH`:

```powershell
.\xrust3d.exe --root studio produce demo --plan examples/presets/plan.json --out demo.mp4
```

To build it yourself, or on another system:

### Requirements

- **Rust** stable toolchain (edition 2021)
- **GPU** with DX12, Vulkan, or Metal support
- **FFmpeg** in `PATH` (`h264_nvenc` recommended on NVIDIA GPUs; `libx264` supported everywhere)

### Build & Test

```bash
cargo test --workspace
cargo build --release
# Optional GPU regression test, requires FFmpeg with libx264
cargo test --release -p xrust3d-cli --test gpu -- --ignored
# Check device formats and encode one real test frame per codec
./target/release/xrust3d doctor --json
```

On Windows, run `./scripts/benchmark.ps1 -Repeats 3` in PowerShell to compare one and three GPU readback buffers on three bundled scenes. It checks every decoded frame, reports rendering and wall times separately and saves the logs and CSV in a fresh temporary directory. `--encoder auto` probes NVENC at the export resolution and falls back to x264 when needed. Explicit choices skip the probe.

New projects created with `init` include a [local JSON schema](crates/xrust3d-cli/schema/plan.v1.schema.json) for editor suggestions. Use [the live preview guide](docs/MOTOR_VIVO.md) for camera key editing, continuity warnings, shot exports and GLB animation clips.

Produces a single self-contained executable at `target/release/xrust3d` (`target/release/xrust3d.exe` on Windows).

### Essential CLI Workflow

**Image defaults changed.** The default 3D finish keeps 4× MSAA with a steady camera and no automatic lens or temporal effects. Set `"finish": "cinema"` to restore the previous look. Use `--limpio` for a clean render of a previously graded project. See [image settings and compatibility](docs/MOTOR_VIVO.md#11-imagen-limpia-y-compatibilidad) for the controls.

Use `--encoder lossless` for an 8-bit RGB video master with FFmpeg's `libx264rgb`. Audio remains AAC. For broad playback support, use the standard `auto` export. Try the [voice and motion example](examples/voz_y_movimiento/plan.json) for keyed mouth shapes and pendulums. Run `.\scripts\verificar-calidad.ps1` to check the engine and GPU output, including decoded RGB values and color metadata.

```bash
# 1. Inspect GPU adapter and active engine capabilities
./target/release/xrust3d info

# 2. Scaffold a new project/episode workspace
./target/release/xrust3d --root ./studio init my_scene --duration-secs 12

# 3. Validate 3D coherence, camera framing, timings, and 2D cues
./target/release/xrust3d --root ./studio validate my_scene

# 4. Preview live in the browser with hot-reload on save
./target/release/xrust3d --root ./studio vivo my_scene

# Give one shot a fast, silent review without replacing the full render
./target/release/xrust3d --root ./studio produce academia --plan examples/academia_practica/plan.json --plano S01b_Sneakers_Skid --rapido --encoder x264 --out preview.mp4

# 5. Render a fast storyboard contact sheet (~1.2s GPU)
./target/release/xrust3d --root ./studio render3d my_scene --board

# 6. Produce a 60 fps Full HD MP4 (3D + 2D + audio in one streaming pass)
./target/release/xrust3d --root ./studio produce my_scene \
  --audio ./studio/episodes/my_scene/mix.wav \
  --out ./output/my_scene.mp4 \
  --encoder nvenc

# 7. Run automated decoded QA checks on the rendered MP4
./target/release/xrust3d qa ./output/my_scene.mp4
```

> **Tip:** Set `XRUST3D_ROOT=/path/to/studio` once to omit `--root` on every command.

---

## Examples Included

| Example | Self-Contained? | Highlights |
|---|---|---|
| [`examples/academia_practica/`](examples/academia_practica/) | **Yes** (100% procedural) | 3D action scene + live 2D `resvg` SVG stickers (`LOSS #7`, `REPLAY`), manga FX, and word-timed captions (`plan.json`, `ayudas.json`, `words.json`) |
| [`examples/motor_vivo/`](examples/motor_vivo/) | **Yes** (100% procedural) | Articulated rig, procedural growth, 600-item coin swarms, Rapier3D physics, Voronoi shatter & reverse reconstruction |
| [`examples/estilos/`](examples/estilos/) | **Yes** (100% procedural) | The seven looks, one after another, and a scene with drawings, handwriting and a character that turns into crayon and back |
| [`examples/llamas/`](examples/llamas/) | **Yes** (100% procedural) | Procedural fire & energy auras bound to animated characters |
| [`examples/calidad/`](examples/calidad/) | **Yes** (100% procedural) | Real grass, earth with pebbles, bark, leaves, thick wool and clouds with volume, by day, at dusk, at night and indoors |
| [`examples/presets/`](examples/presets/) | **Yes** (100% procedural) | Eleven of the ready-made effects of [`presets/`](presets/README.md): `"presets": [{"use": "trueno", "set": "Calle", "at": 60}]`. List them with `xrust3d presets` |
| [`examples/editor_demo/`](examples/editor_demo/) | **Yes** (uses demo MP4s) | 12 s Premiere-style GPU NLE montage: `blur_fill`, rounded PiP, split-screen, `.cube` 3D LUT, `whip_left`/`zoom_push`/`circle_open`, lower thirds, karaoke `.srt`, and broadcast audio |
| [`examples/ciudad_viva/`](examples/ciudad_viva/) | External `.glb` assets | 13,262-object instanced city, day→night lighting, far shadow cascades (`shadow_reach`), and 256 dynamic lamps |
| [`examples/nino_luna_bosque/`](examples/nino_luna_bosque/) | External `.glb` assets | 12 s 4-shot nocturnal forest + approaching moon showcasing full glTF 2.0 PBR maps, skeletal skinning, and AgX night sky |

---

## MCP Server (`xrust3d mcp`)

`xrust3d` includes a native **Model Context Protocol** server over `stdio` (JSON-RPC 2.0) with zero external runtime dependencies. See [mcp/mcp_config.example.json](mcp/mcp_config.example.json):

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

| MCP Tool | Purpose |
|---|---|
| `engine_info` | Query GPU adapter, workspace paths, and renderer subsystems |
| `list_catalog` | Return JSON catalog of worlds, rigs, shaders, physics, props, and 2D cues |
| `list_presets` | List the ready-made effects of `presets/` with their settings and an example to copy |
| `list_episodes` / `init_episode` | Discover or scaffold episode directories (`plan.json`, `ayudas.json`, `audio.json`, `words.json`) |
| `check_flow` | Review rhythm and continuity: still openings, dead stretches, jump cuts, crossed axis, people who change place at a cut |
| `validate_episode` | Run 3D plan compilation, coherence audit, and audio↔subtitle sync checks |
| `render_storyboard` / `render_preview` | Generate fast GPU storyboard contact sheets (`--board`) or single 3D+2D PNG previews |
| `produce_video` | Execute the full GPU 3D → 2D SVG → FFmpeg NVENC/x264 MP4 pipeline |
| `qa_video` | Audit decoded video motion, cut rhythm, exposure, and black/frozen frames |
| `inspect_media` / `edit_catalog` | Inspect raw footage (resolution, FPS, speech/silence segments, timestamped contact sheets) & list NLE GPU features |
| `auto_edit` / `validate_edit` | Generate Premiere-style rough-cut `edit.json` (silence cutting + B-roll + punch-ins) and validate timeline/LUTs/subtitles |
| `read_edit` / `save_edit` | Read an `edit.json`, create one or change a single clip; checked before it is written |
| `render_edit_board` / `render_edit_preview` / `render_edit` | Render GPU NLE storyboard, single frame PNG, or final NVENC/x264 MP4 with broadcast `-14.5 LUFS` audio; stills come back as pictures |

**MCP Resources:** `xrust3d://docs/catalog` · `xrust3d://docs/architecture` · `xrust3d://docs/edit` · `xrust3d://docs/edit-schema`

---

## Workspace Layout & Documentation

```text
xrust3d/
├── Cargo.toml                   # Rust workspace (8 crates)
├── LICENSE                      # MIT License
├── CHANGELOG.md                # What each version brings
├── docs/
│   ├── ARCHITECTURE.md          # GPU FrameGraph, glTF 2.0 PBR, cascades, IK, physics, MCP
│   ├── EDITOR_VIDEO.md          # GPU NLE video editor guide (Spanish): edit.json, LUTs, transitions, audio, MCP
│   ├── MOTOR_VIVO.md            # Living scenes guide (Spanish): flow, rigs, growth, swarms, physics, lamps
│   └── media/                   # Lightweight README showcase assets (demo.gif, showcase_grid.jpg)
├── examples/                    # Curated JSON scene plans
├── presets/                     # Ready-made effects, one JSON each (fire, thunder, rain…) + how to add yours
├── privado/                     # Your own code and presets: git-ignored, never published
├── mcp/                         # MCP client config template
└── crates/
    ├── xrust3d-core/            # Scene IR compiler, 2D cue timeline, 3D coherence validator
    ├── xrust3d-render3d/        # wgpu 3D PBR/glTF engine, WGSL shaders, cascades/lamps, batching, IK, Rapier3D, live preview
    ├── xrust3d-render2d/        # resvg 2D vector compositor, color grading, FFmpeg/NVENC pipe
    ├── xrust3d-audio/           # Multi-track audio synthesis/mixing & EBU R128 loudness normalization
    ├── xrust3d-qa/              # Decoded video QA analyzer & contact sheets
    ├── xrust3d-blender/         # Optional external Blender bridge
    ├── xrust3d-edit/            # GPU NLE video editor: timeline, FFmpeg pipes, wgpu LUTs/transitions, motion graphics, J/L-cut audio
    └── xrust3d-cli/             # `xrust3d` CLI binary, `vivo` live server, and native MCP server
```

---

## License

Released under the [MIT License](LICENSE).
