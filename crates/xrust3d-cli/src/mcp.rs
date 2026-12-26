//! Native Model Context Protocol (MCP) stdio server for `xRust3D`.
//!
//! Speaks standard JSON-RPC 2.0 over stdin/stdout (newline-delimited JSON, protocol versions
//! `2024-11-05` / `2025-03-26`) so AI clients (Antigravity, Claude Desktop, Cursor, Windsurf,
//! Gemini CLI, VS Code) can inspect catalogs, scaffold episodes, validate 3D coherence, render
//! storyboards/videos at 60 fps, and run decoded QA audits directly.
//!
//! Stdout discipline: ONLY JSON-RPC frames are written to stdout. Heavy render/QA tools spawn
//! `current_exe()` with captured stdout/stderr so engine logs never corrupt the MCP transport!

use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use xrust3d_core::{audit_scene_coherence, compile_plan, load_words, prepare_words, presets, StudioPaths};
use xrust3d_qa::{audit_audio_subtitle_sync, audit_video, QaThresholds};
use xrust3d_render3d::Render3dEngine;

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Run the MCP stdio server loop until stdin reaches EOF.
pub fn run_stdio_server(paths: &StudioPaths) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let raw = line?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = jsonrpc_error(Value::Null, -32700, &format!("Parse error: {e}"));
                writeln!(out, "{err}")?;
                out.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle_jsonrpc_message(paths, &req) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Pure, testable JSON-RPC 2.0 dispatcher. Returns `None` for notifications (no `id`).
pub fn handle_jsonrpc_message(paths: &StudioPaths, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no id) must not receive a JSON-RPC response
    let id = match id {
        Some(v) if !v.is_null() => v,
        _ => return None,
    };

    match method {
        "initialize" => {
            let client_proto = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or(PROTOCOL_VERSION);
            Some(jsonrpc_ok(
                id,
                json!({
                    "protocolVersion": client_proto,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "xrust3d",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": "xRust3D is a 100% pure Rust GPU (wgpu DX12/Vulkan) 3D cinema engine + SVG 2D compositor + NVENC video encoder. Call list_catalog first to discover available worlds, actors, hairstyles, procedural SVG faces/outfits, props, and non-modal 2D cues, and list_presets for ready-made effects (fire, thunder, rain, fog, explosions...) before writing one by hand; use validate_episode before produce_video, and qa_video after rendering."
                }),
            ))
        }
        "ping" => Some(jsonrpc_ok(id, json!({}))),
        "tools/list" => Some(jsonrpc_ok(id, json!({ "tools": tool_definitions() }))),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let res = dispatch_tool(paths, name, &args);
            Some(jsonrpc_ok(id, res))
        }
        "resources/list" => Some(jsonrpc_ok(
            id,
            json!({
                "resources": [
                    {
                        "uri": "xrust3d://docs/catalog",
                        "name": "xRust3D V38/V39 Asset & Feature Catalog",
                        "description": "Complete JSON catalog of stages, actors, UGC hairstyles, SVG faces/outfits, props, and non-modal 2D cues",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "xrust3d://docs/architecture",
                        "name": "xRust3D Technical Architecture",
                        "description": "GPU FrameGraph, IK, Secondary Physics, SVG-to-GPU pipeline and MCP internals",
                        "mimeType": "text/markdown"
                    }
                ]
            }),
        )),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            match uri {
                "xrust3d://docs/catalog" => Some(jsonrpc_ok(
                    id,
                    json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": serde_json::to_string_pretty(&catalog_json(paths)).unwrap_or_default()
                        }]
                    }),
                )),
                "xrust3d://docs/architecture" => {
                    let doc_text = read_architecture_doc(paths);
                    Some(jsonrpc_ok(
                        id,
                        json!({
                            "contents": [{
                                "uri": uri,
                                "mimeType": "text/markdown",
                                "text": doc_text
                            }]
                        }),
                    ))
                }
                _ => Some(jsonrpc_error(id, -32602, &format!("Unknown resource URI: {uri}"))),
            }
        }
        _ => Some(jsonrpc_error(id, -32601, &format!("Method not found: {method}"))),
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    })
}

fn tool_err(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

/// Ready-made effects for `"presets"` in a plan: the ones an episode of this studio can use.
fn presets_json(paths: &StudioPaths, only: Option<&str>) -> Result<Value> {
    let all = presets::list(&presets::folders(&paths.episodes.join("episode").join("plan.json")))?;
    if let Some(name) = only.filter(|n| !all.contains_key(*n)) {
        let known = all.keys().cloned().collect::<Vec<_>>().join(", ");
        bail!("No preset named '{name}'. Available: {}", if known.is_empty() { "none (presets/ folder not found)" } else { &known });
    }
    let one = |(name, (_, p)): (String, (PathBuf, presets::Preset))| {
        let params: Map<String, Value> = p
            .params
            .into_iter()
            .map(|(k, q)| (k, json!({"about": q.about, "required": q.default.is_none(), "default": q.default})))
            .collect();
        (name, json!({"about": p.about, "params": params, "example": p.example}))
    };
    Ok(Value::Object(all.into_iter().filter(|(n, _)| only.is_none_or(|o| o == n)).map(one).collect()))
}

pub fn catalog_json(paths: &StudioPaths) -> Value {
    json!({
        "engine": "xRust3D",
        "version": env!("CARGO_PKG_VERSION"),
        "presets": presets_json(paths, None).unwrap_or_else(|e| json!({"error": format!("{e:#}")})),
        "v38_subsystems": [
            "gi (32 dynamic lights + 6-axis irradiance + GPU SSGI + HBAO)",
            "pcss_4k (4096x4096 PCSS Vogel 24-tap + 8-step screen-space contact shadows)",
            "pbr_multilobe (Charlie cloth sheen, dual-lobe anisotropic hair, RGB SSS skin, clearcoat, 14 procedural surfaces + TILE)",
            "ik (Foot Grounding, analytical Hand Aim IK, Head Look-At IK)",
            "volumetrics (16-step shadow-occluded Henyey-Greenstein god rays + Mie halos + height fog)",
            "taa (Halton 2,3 jitter + prev_view_proj reprojection + 3x3 YCoCg variance clipping)",
            "secondary_physics (deterministic 60 Hz damped springs for hair, scarves, lanterns & wind)",
            "ssr (20-step hierarchical GPU screen-space reflections with 4-step binary refinement)"
        ],
        "v39_anime_academy": {
            "sets": ["academy_practice_hall", "academy_replay_courtyard"],
            "actors": [
                "acad_mc", "acad_ryu", "acad_blue_girl", "acad_silver_girl",
                "acad_purple_girl", "acad_green_boy", "acad_orange_boy",
                "acad_blonde_boy", "acad_plaid_girl"
            ],
            "ugc_hairstyles": [
                "swept_silver", "crimson_spiky", "blue_braid",
                "long_wave_silver", "long_wave_purple", "messy_green",
                "bob_orange", "curly_blonde", "ponytail_black"
            ],
            "procedural_hair_textures": [
                "acad_hair:silver", "acad_hair:ryu_black_red", "acad_hair:ryu_black_spike",
                "acad_hair:sky_blue", "acad_hair:silver_long", "acad_hair:purple",
                "acad_hair:emerald", "acad_hair:orange", "acad_hair:blonde", "acad_hair:jet_black"
            ],
            "procedural_faces": [
                "acad_face:dizzy_spiral", "acad_face:closed_tired", "acad_face:wince_pain",
                "acad_face:ryu_smirk", "acad_face:ryu_talk", "acad_face:girl_cheerful",
                "acad_face:girl_happy_closed", "acad_face:excited_bandage",
                "acad_face:crowd_laugh", "acad_face:crowd_shock", "acad_face:crowd_smile"
            ],
            "procedural_outfits": [
                "acad_tex:mc_torso", "acad_tex:mc_arm", "acad_tex:mc_leg",
                "acad_tex:ryu_torso", "acad_tex:ryu_arm", "acad_tex:ryu_leg",
                "acad_tex:sailor_torso", "acad_tex:sailor_arm", "acad_tex:sailor_leg",
                "acad_tex:plaid_red_torso", "acad_tex:plaid_red_arm",
                "acad_tex:plaid_blue_torso", "acad_tex:plaid_blue_arm",
                "acad_tex:varsity_torso", "acad_tex:varsity_arm",
                "acad_tex:orange_hoodie_torso", "acad_tex:orange_hoodie_arm",
                "acad_tex:goth_purple_torso", "acad_tex:goth_purple_arm",
                "acad_tex:dark_jeans", "acad_tex:sign_practice_hall"
            ],
            "action_props": ["katana_cyan", "training_block", "dust_puff", "cyan_shards"],
            "pose_extensions": ["root_rot: [pitch_deg, roll_deg]", "look_at: [x,y,z]", "hand_l_target: [x,y,z]", "hand_r_target: [x,y,z]"]
        },
        "flow": {
            "use": "plan root \"flow\": 1 (0..2, default 0 = old motion). Bodies pass through the poses instead of stopping at each one, the head leads and the arms trail, nobody stands frozen, jumps squash and stretch, and gestures survive the cuts. Use it in every new plan",
            "directing": ["cut every 1-1.5 s, in the middle of an action", "every shot opens with something already moving", "2 or 3 people live in the background: walk, talk, wave", "keep one actor entry per person for the whole scene", "run check_flow before rendering"],
            "track": "in a shot: \"track\": {actor, amount: 0.85, lag: 5}; the camera goes along with that actor",
            "example": "examples/fluidez/plan.json"
        },
        "living_scenes": {
            "guide": "docs/MOTOR_VIVO.md",
            "example": "examples/motor_vivo/plan.json",
            "actor": {
                "isco": "kind isco_v4 (official look, use with rig articulated); faces baam_* (default baam_classic_happy); opts {outfit: hoodie} for street clothes, {outfit: camisa, bottom_color, shoes, cuff_color, tie} for a white shirt under the braces, {badge: true, streak: hex} for details, {body: bloque} for the square classic Roblox body (also on vecino; needs rig articulated)",
                "rig": ["r6 (default, one-piece limbs)", "articulated (elbows, knees, automatic walk/run)"],
                "gait": "automatic while loc moves on flat ground (loc z near 0) and legs are not keyed; body bloque runs upright, so do not add a torso lean. On stairs key every step: legs, knees and loc z",
                "pose": ["elbows: [L,R] 0..150", "knees: [L,R] 0..150", "scale: number"],
                "actions": ["{do: knock, at, frames, side, target: [x,y,z], reps}", "{do: kneel, at, frames, side}", "gestures (plan needs flow): {do: talk|point|startle|laugh|nod|deny|shrug|wave|jump|look_around|sigh, at, frames, side, reps, target: [x,y,z] for point}"],
                "who": "same id for the entries of one person in several shots: the gesture goes on across the cut. One entry with a window that spans the whole scene is even better",
                "auras": "[{style: fire|energy, amount: track 0..6, color (hex), on: [head, body, hands, feet], size, light, sparks, seed}]",
                "solid": "true = pushes physics props"
            },
            "models": {
                "use": "stage_props kind \"model:<name>\", sets [\"model:<name>\"], hand props",
                "shape": ["box", "sphere", "cylinder", "cone", "torus", "gem", "grass", "glb"],
                "grass": "{shape: grass, size: [width, depth, blade height 0.15..0.35], color, density: blades per m2 (90)}; real blades that sway, with a fringe over the edges: put it on top of a turf box",
                "glb": "{shape: glb, file: path from the studio root, size: optional, 0 keeps proportions}; new props are modelled in Bob and saved in assets/models/bob",
                "material": ["plain", "metal", "wood", "stone", "cobble", "stucco", "shingles", "cloth", "foliage", "water", "glass", "snow", "tile", "skin", "turf (lawn)", "dirt (earth with pebbles)", "bark (trunks)", "leaves (block tree crowns)", "knit (thick wool)"],
                "fields": ["size", "loc", "rot", "color (hex)", "bevel", "glow", "taper", "density"]
            },
            "set_components": ["day (blue sky, clouds)", "sky", "studio", "model:<name>"],
            "stage_prop": {
                "grow / vanish": "{mode: pop|rise|stretch|sprout, at, frames, depth}",
                "copies": "{pattern: line|grid|ring|scatter|stack, count (max 20000; 600 with physics), size: [x,y,z], stagger, jitter, vary, face: same|out|in|random, seed}",
                "swarm": "[{mode: stream|orbit|vortex|burst, at, frames, to: [x,y,z] or \"Actor.root|torso|head|palmL|palmR|hands\", radius, turns, arc, absorb}]",
                "physics": "{body: dynamic|solid, shape: box|ball|hull, at, velocity, spin (deg/s), bounce, friction, density}",
                "shatter": "{at, pieces (2..160), force, reverse, frames, seed}",
                "bob": "{height, period, tilt}",
                "follow": "{to: \"Actor.root|torso|head|palmL|palmR|hands\", lag}; loc becomes the offset from that bone",
                "tint / glow": "tracks: [[frame, \"hex\"]] / [[frame, number]]",
                "rain": "kind rain + rain {size, drops, speed, drop, slant, color, glow, splash, amount: track 0..1, flow: track (0 freezes, negative rises)}",
                "bolt": "kind bolt + opts {to: [x,y,z] relative, width, branches, seed, color, glow}",
                "label": "kind label + label {count: track | says: [[frame, text]], prefix, suffix, decimals, height, depth, color, edge, glow, billboard, pop}",
                "lamp": "{color, energy, range (m), at: [x,y,z] in the prop, shadows}: light carried by the prop and by each copy",
                "smooth": "opts {smooth: true} eases rotations"
            },
            "neighbour": "actor kind vecino + opts {skin, hair, hair_color, top, top_color, trim_color, wool (true: thick knitted top), bottom_color, shoes, belly, apron, shawl, glasses, beard, cap, crowd_pack}",
            "lights": "plan root: {Set: [[frame, {sky, sky_strength, ground, sun, sun_energy, sun_dir, exposure, storm, haze, clouds (0..1 puffy clouds with volume), cloud_sea (height in m of a sea of clouds under the scene), cinema, shadow_reach (40..400 m: sun shadows across large sets), lamps (0..1 level of every lamp), fog_bank ([y start, height, thickness 0..1]: a wall of fog that swallows what enters)}]]}",
            "shake": "per shot track: 1 handheld, 3 earthquake"
        },
        "non_modal_2d_cues": [
            { "kind": "sello", "description": "Tilted corner sticker badge with colored border & shadow (e.g. LOSS #7)" },
            { "kind": "cinta", "description": "Clean flush corner editorial ribbon tag (e.g. REPLAY)" },
            { "kind": "estrellas_mareo", "description": "World-anchored orbiting spinning golden 5-point dizzy stars" },
            { "kind": "reaccion_manga", "description": "World-anchored manga emotes: mode = gota | shock | brillo | risa" },
            { "kind": "etiqueta", "description": "Classic character/rank callout tag" },
            { "kind": "ficha", "description": "Stat/character info card" },
            { "kind": "flecha", "description": "Animated curved pointer arrow" }
        ]
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "engine_info",
            "description": "Inspect the active GPU adapter, studio root path, and active xRust3D V38/V39 subsystems.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "list_catalog",
            "description": "List all built-in worlds/sets, actors, sculpted UGC hairstyles, procedural SVG anime faces/outfits, props, materials, light settings, ready-made presets, and non-modal 2D cue kinds.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "list_presets",
            "description": "List ready-made effects (fire, thunder, storm, snow, explosion, fog wall, counter...) with their settings and an example to copy into the \"presets\" list of plan.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Optional preset name; omit it to list them all" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "list_episodes",
            "description": "List available episodes under the studio episodes/ directory and report which source files (plan.json, ayudas.json, words.json, audio wav) exist.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "init_episode",
            "description": "Create a clean new episode scaffold (plan.json, ayudas.json, audio.json, words.json).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug / folder name" },
                    "portrait": { "type": "boolean", "description": "true for 9:16 vertical Shorts (1080x1920), false for 16:9 (1920x1080)", "default": false },
                    "duration_secs": { "type": "integer", "description": "Initial duration in seconds", "default": 10, "minimum": 2 }
                },
                "required": ["episode"],
                "additionalProperties": false
            }
        },
        {
            "name": "validate_episode",
            "description": "Run static 3D plan compilation, 3D coherence audit (collisions, cropped heads, sightlines, grasshopper cuts), word timings, and audio-subtitle sync check.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "plan": { "type": "string", "description": "Optional explicit path to plan.json" },
                    "portrait": { "type": "boolean", "default": false }
                },
                "required": ["episode"],
                "additionalProperties": false
            }
        },
        {
            "name": "check_flow",
            "description": "Review the rhythm and continuity of a plan like an editor: shots that open still, dead stretches, long shots, jump cuts, crossed axis and people who change place at a cut. No GPU needed. Run it before rendering and fix what it reports.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "plan": { "type": "string", "description": "Optional explicit path to plan.json" }
                },
                "required": ["episode"],
                "additionalProperties": false
            }
        },
        {
            "name": "render_storyboard",
            "description": "Render a fast GPU storyboard contact sheet (--board) to visually inspect framing and pacing before full production.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "portrait": { "type": "boolean", "default": false },
                    "width": { "type": "integer", "description": "Optional override frame width" }
                },
                "required": ["episode"],
                "additionalProperties": false
            }
        },
        {
            "name": "produce_video",
            "description": "Run the complete 100% Rust production pipeline (GPU 3D wgpu -> 2D SVG/subtitles resvg -> NVENC/x264 MP4) with optional audio track.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "audio": { "type": "string", "description": "Optional explicit path to master WAV/MP3 audio mix" },
                    "out": { "type": "string", "description": "Optional explicit output MP4 path" },
                    "portrait": { "type": "boolean", "default": false },
                    "width": { "type": "integer", "description": "Optional output width (e.g. 1920 or 1080)" },
                    "encoder": { "type": "string", "enum": ["nvenc", "x264"], "default": "nvenc" },
                    "no_subs": { "type": "boolean", "default": false },
                    "no_graficos": { "type": "boolean", "default": false }
                },
                "required": ["episode"],
                "additionalProperties": false
            }
        },
        {
            "name": "qa_video",
            "description": "Run decoded QA video audit (6-FPS motion deltas, frozen seconds, cut rhythm, exposure luma/contrast, black/blown frames).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "video": { "type": "string", "description": "Absolute path to rendered MP4 video" },
                    "portrait": { "type": "boolean", "default": false }
                },
                "required": ["video"],
                "additionalProperties": false
            }
        },
        {
            "name": "render_preview",
            "description": "Render a single composited 2D+3D preview PNG frame for quick inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode": { "type": "string", "description": "Episode slug" },
                    "frame": { "type": "integer", "description": "0-based frame index at 30fps" },
                    "out": { "type": "string", "description": "Optional output PNG path" },
                    "portrait": { "type": "boolean", "default": false }
                },
                "required": ["episode", "frame"],
                "additionalProperties": false
            }
        }
    ])
}

fn dispatch_tool(paths: &StudioPaths, name: &str, args: &Value) -> Value {
    match name {
        "engine_info" => match Render3dEngine::quick(paths, 320, 180) {
            Ok(eng) => tool_ok(json!({
                "engine": "xRust3D",
                "version": env!("CARGO_PKG_VERSION"),
                "gpu_adapter": eng.adapter_name(),
                "studio_root": paths.root.display().to_string(),
                "episodes_dir": paths.episodes.display().to_string(),
                "media_dir": paths.media.display().to_string(),
                "subsystems_v38": 8,
                "anime_academy_v39": true
            })),
            Err(e) => tool_err(&format!("Failed to initialize GPU adapter: {e}")),
        },

        "list_catalog" => tool_ok(catalog_json(paths)),

        "list_presets" => match presets_json(paths, args.get("name").and_then(|v| v.as_str())) {
            Ok(found) => tool_ok(json!({
                "use": "plan.json root: \"presets\": [<example>, ...]; `at` is a frame (30 per second) or a spoken word, \"@luz\"",
                "presets": found
            })),
            Err(e) => tool_err(&format!("{e:#}")),
        },

        "list_episodes" => {
            let mut list = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&paths.episodes) {
                let mut entries: Vec<_> = rd.flatten().collect();
                entries.sort_by_key(|e| e.file_name());
                for entry in entries {
                    let p = entry.path();
                    if !p.is_dir() {
                        continue;
                    }
                    let slug = entry.file_name().to_string_lossy().to_string();
                    if slug.starts_with('_') {
                        continue;
                    }
                    let has_plan = p.join("plan.json").is_file();
                    let has_ayudas = p.join("ayudas.json").is_file();
                    let has_words = p.join("words.json").is_file();
                    let has_wav = paths.mix_wav(&slug).is_file()
                        || p.join(format!("{slug}_mix.wav")).is_file();
                    if has_plan || has_ayudas || has_words {
                        list.push(json!({
                            "episode": slug,
                            "path": p.display().to_string(),
                            "has_plan": has_plan,
                            "has_ayudas": has_ayudas,
                            "has_words": has_words,
                            "has_audio_wav": has_wav
                        }));
                    }
                }
            }
            tool_ok(json!({
                "episodes_dir": paths.episodes.display().to_string(),
                "count": list.len(),
                "episodes": list
            }))
        }

        "init_episode" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let portrait = args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false);
            let dur = args.get("duration_secs").and_then(|v| v.as_u64()).unwrap_or(10);
            let mut cli_args = vec![
                "init".to_string(),
                ep.to_string(),
                "--duration-secs".to_string(),
                dur.to_string(),
            ];
            if portrait {
                cli_args.push("--portrait".to_string());
            }
            run_self_cli(paths, &cli_args)
        }

        "check_flow" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let plan = args.get("plan").and_then(|v| v.as_str()).map(PathBuf::from).unwrap_or_else(|| paths.episode_source(ep).join("plan.json"));
            match compile_plan(&plan, &paths.episodes) {
                Ok(ir) => {
                    let r = xrust3d_render3d::continuity::review(&ir);
                    let notes: Vec<Value> = r.notes.iter().map(|n| json!({ "frame": n.frame, "shot": n.shot, "kind": n.kind, "message": n.text })).collect();
                    tool_ok(json!({
                        "shots": r.shots,
                        "median_shot_seconds": r.shot_secs,
                        "shots_opening_in_motion_pct": (r.open_moving * 100.0).round(),
                        "energy": r.energy,
                        "reference": "Shorts with good rhythm: a cut every 1-1.5 s, 100 % of the shots open in motion",
                        "notes": notes
                    }))
                }
                Err(e) => tool_err(&format!("{e:#}")),
            }
        }

        "validate_episode" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let source_dir = paths.episode_source(ep);
            let plan_path = args
                .get("plan")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| source_dir.join("plan.json"));
            if !plan_path.is_file() {
                return tool_err(&format!("plan.json not found at {}", plan_path.display()));
            }
            match compile_plan(&plan_path, &paths.episodes) {
                Ok(ir) => {
                    let coh = audit_scene_coherence(&ir);
                    let issues: Vec<Value> = coh
                        .issues
                        .iter()
                        .map(|i| {
                            json!({
                                "severity": i.severity,
                                "gate": i.gate,
                                "frame": i.frame,
                                "message": i.message
                            })
                        })
                        .collect();
                    let raw_words = load_words(&source_dir).unwrap_or_default();
                    let word_count = raw_words.len();
                    let wav = paths.mix_wav(ep);
                    let sync_info = if wav.is_file() && !raw_words.is_empty() {
                        prepare_words(&raw_words, ir.end, None)
                            .ok()
                            .and_then(|w| audit_audio_subtitle_sync(&wav, &w, ir.fps).ok())
                            .map(|r| {
                                json!({
                                    "passed": r.passed,
                                    "voiced_words_pct": r.voiced_words_pct,
                                    "silent_words": r.silent_words,
                                    "words_checked": r.words_checked
                                })
                            })
                    } else {
                        None
                    };
                    tool_ok(json!({
                        "valid": !coh.has_errors(),
                        "output": ir.output,
                        "frames": ir.end,
                        "fps": ir.fps,
                        "output_fps": ir.output_fps,
                        "portrait": ir.portrait,
                        "stages": ir.stages.len(),
                        "actors": ir.actors.len(),
                        "shots": ir.shots.len(),
                        "error_count": coh.errors().count(),
                        "warning_count": coh.warnings().count(),
                        "issues": issues,
                        "words_count": word_count,
                        "audio_sync": sync_info
                    }))
                }
                Err(e) => tool_err(&format!("Plan compilation failed: {e}")),
            }
        }

        "render_storyboard" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let mut cli_args = vec!["render3d".to_string(), ep.to_string(), "--board".to_string()];
            if args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--portrait".to_string());
            }
            if let Some(w) = args.get("width").and_then(|v| v.as_u64()) {
                cli_args.push("--width".to_string());
                cli_args.push(w.to_string());
            }
            run_self_cli(paths, &cli_args)
        }

        "produce_video" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let mut cli_args = vec!["produce".to_string(), ep.to_string()];
            if let Some(audio) = args.get("audio").and_then(|v| v.as_str()) {
                cli_args.push("--audio".to_string());
                cli_args.push(audio.to_string());
            }
            if let Some(out) = args.get("out").and_then(|v| v.as_str()) {
                cli_args.push("--out".to_string());
                cli_args.push(out.to_string());
            }
            if args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--portrait".to_string());
            }
            if let Some(w) = args.get("width").and_then(|v| v.as_u64()) {
                cli_args.push("--width".to_string());
                cli_args.push(w.to_string());
            }
            if let Some(enc) = args.get("encoder").and_then(|v| v.as_str()) {
                cli_args.push("--encoder".to_string());
                cli_args.push(enc.to_string());
            }
            if args.get("no_subs").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--no-subs".to_string());
            }
            if args.get("no_graficos").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--no-graficos".to_string());
            }
            run_self_cli(paths, &cli_args)
        }

        "qa_video" => {
            let Some(vid) = args.get("video").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'video'");
            };
            let portrait = args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false);
            let p = Path::new(vid);
            if !p.is_file() {
                return tool_err(&format!("Video file not found: {vid}"));
            }
            match audit_video(p, None, &QaThresholds::default(), portrait) {
                Ok(rep) => tool_ok(json!({
                    "passed": rep.failures.is_empty(),
                    "failures": rep.failures,
                    "width": rep.width,
                    "height": rep.height,
                    "fps": rep.fps,
                    "duration_secs": rep.duration_secs,
                    "avg_sec_delta": rep.avg_sec_delta,
                    "min_sec_delta": rep.min_sec_delta,
                    "frozen_secs": rep.frozen_secs,
                    "cuts_detected": rep.cuts_detected,
                    "cuts_per_min": rep.cuts_per_min,
                    "median_shot_secs": rep.median_shot_secs,
                    "max_shot_secs": rep.max_shot_secs,
                    "avg_luma": rep.avg_luma,
                    "avg_std": rep.avg_std,
                    "black_frames": rep.black_frames,
                    "blown_frames": rep.blown_frames
                })),
                Err(e) => tool_err(&format!("QA audit failed: {e}")),
            }
        }

        "render_preview" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let Some(frame) = args.get("frame").and_then(|v| v.as_u64()) else {
                return tool_err("Missing required parameter 'frame'");
            };
            let mut cli_args = vec![
                "preview".to_string(),
                ep.to_string(),
                "--frame".to_string(),
                frame.to_string(),
            ];
            if let Some(out) = args.get("out").and_then(|v| v.as_str()) {
                cli_args.push("--out".to_string());
                cli_args.push(out.to_string());
            }
            if args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--portrait".to_string());
            }
            run_self_cli(paths, &cli_args)
        }

        other => tool_err(&format!("Unknown MCP tool: {other}")),
    }
}

/// Spawn `xrust3d` as an isolated child process so render/FFmpeg logs never touch MCP stdout!
fn run_self_cli(paths: &StudioPaths, sub_args: &[String]) -> Value {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return tool_err(&format!("Unable to resolve xrust3d executable: {e}")),
    };
    let mut cmd = Command::new(exe);
    cmd.arg("--root").arg(&paths.root).args(sub_args);
    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).to_string();
            let code = out.status.code().unwrap_or(-1);
            if out.status.success() {
                tool_ok(json!({
                    "exit_code": code,
                    "stdout": stdout.trim(),
                    "stderr": stderr.trim()
                }))
            } else {
                tool_err(&format!(
                    "xrust3d exited with code {code}\nSTDOUT:\n{}\nSTDERR:\n{}",
                    stdout.trim(),
                    stderr.trim()
                ))
            }
        }
        Err(e) => tool_err(&format!("Failed to launch xrust3d subprocess: {e}")),
    }
}

fn read_architecture_doc(paths: &StudioPaths) -> String {
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/ARCHITECTURE.md"),
        paths.root.join("../xrust3d/docs/ARCHITECTURE.md"),
    ];
    // In a downloaded release the docs sit next to the program.
    let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join("docs/ARCHITECTURE.md")));
    for c in candidates.into_iter().chain(beside) {
        if let Ok(text) = std::fs::read_to_string(&c) {
            return text;
        }
    }
    "See docs/ARCHITECTURE.md in the xrust3d repository.".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_paths() -> StudioPaths {
        let root = std::env::temp_dir().join("xrust3d_mcp_test_dummy");
        StudioPaths {
            episodes: root.join("episodes"),
            media: root.join("media"),
            work: root.join("work"),
            public_assets: root.join("public"),
            audio_assets: root.join("assets"),
            engine: root.join("engine"),
            root,
        }
    }

    #[test]
    fn mcp_initialize_and_tools_list_work_cleanly() {
        let paths = dummy_paths();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }
        });
        let init_resp = handle_jsonrpc_message(&paths, &init_req).expect("initialize must reply");
        assert_eq!(init_resp["id"], 1);
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "xrust3d");

        // Notifications must return None
        let notif = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert!(handle_jsonrpc_message(&paths, &notif).is_none());

        let list_req = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" });
        let list_resp = handle_jsonrpc_message(&paths, &list_req).expect("tools/list must reply");
        let tools = list_resp["result"]["tools"].as_array().expect("tools array");
        assert!(tools.len() >= 10, "expected >= 10 MCP tools, got {}", tools.len());
        assert!(tools.iter().any(|t| t["name"] == "produce_video"));
        assert!(tools.iter().any(|t| t["name"] == "list_catalog"));

        let cat_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "list_catalog", "arguments": {} }
        });
        let cat_resp = handle_jsonrpc_message(&paths, &cat_req).expect("tools/call must reply");
        assert_eq!(cat_resp["result"]["isError"], false);
        let text = cat_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("academy_practice_hall"));
        assert!(text.contains("blue_braid"));
    }

    #[test]
    fn mcp_presets_come_with_settings_and_report_mistakes() {
        let root = std::env::temp_dir().join(format!("xrust3d_mcp_presets_{}", std::process::id()));
        std::fs::create_dir_all(root.join("presets")).unwrap();
        let shared = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/bruma.json");
        std::fs::copy(shared, root.join("presets/bruma.json")).unwrap();
        let paths = StudioPaths { episodes: root.join("episodes"), root: root.clone(), ..dummy_paths() };
        let call = |args: Value| {
            let req = json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": { "name": "list_presets", "arguments": args } });
            let r = handle_jsonrpc_message(&paths, &req).expect("must reply")["result"].clone();
            (r["isError"] == true, r["content"][0]["text"].as_str().unwrap().to_string())
        };
        let (failed, text) = call(json!({ "name": "bruma" }));
        assert!(!failed, "{text}");
        let one: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(one["presets"]["bruma"]["example"]["use"], "bruma");
        assert_eq!(one["presets"]["bruma"]["params"]["set"]["required"], true);

        let (failed, text) = call(json!({ "name": "no_existe" }));
        assert!(failed && text.contains("bruma"), "{text}");

        std::fs::write(root.join("presets/roto.json"), "{").unwrap();
        let (failed, text) = call(json!({}));
        assert!(failed && text.contains("roto.json"), "{text}");
        assert!(catalog_json(&paths)["presets"]["error"].is_string());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn mcp_resources_list_and_read_catalog_work() {
        let paths = dummy_paths();
        let res_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": { "uri": "xrust3d://docs/catalog" }
        });
        let resp = handle_jsonrpc_message(&paths, &res_req).expect("resources/read must reply");
        let body = resp["result"]["contents"][0]["text"].as_str().unwrap();
        assert!(body.contains("estrellas_mareo"));
        assert!(body.contains("katana_cyan"));
    }
}
