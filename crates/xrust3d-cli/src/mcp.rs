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
use xrust3d_core::{compile_plan, presets, StudioPaths};
use xrust3d_qa::{audit_video, QaThresholds};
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
                    "instructions": "xRust3D is a 100% pure Rust GPU (wgpu DX12/Vulkan) 3D cinema engine + GPU NLE video editor + SVG 2D compositor + broadcast audio mixer + NVENC video encoder. For 3D stories, call list_catalog and list_presets first, validate_episode before produce_video, and qa_video after rendering. For editing real videos (A-roll + B-roll + LUTs + transitions + motion graphics + subtitles), call edit_catalog and inspect_media first, then auto_edit for a draft or save_edit to write the project (read_edit shows it, save_edit with a patch changes one clip), validate_edit, render_edit_board and render_edit_preview, which return the picture, and render_edit to export the final MP4."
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
                    },
                    {
                        "uri": "xrust3d://docs/edit",
                        "name": "xRust3D GPU Video Editor (NLE) Guide",
                        "description": "Complete edit.json reference: timeline, B-roll/PiP/split-screen, 3D .cube LUTs, GPU transitions, motion graphics, subtitles, and broadcast audio",
                        "mimeType": "text/markdown"
                    },
                    {
                        "uri": "xrust3d://docs/edit-schema",
                        "name": "edit.json JSON Schema",
                        "description": "Every field of edit.json with its type, default value and purpose",
                        "mimeType": "application/schema+json"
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
                "xrust3d://docs/edit" => {
                    let doc_text = read_doc_file(paths, "EDITOR_VIDEO.md");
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
                "xrust3d://docs/edit-schema" => Some(jsonrpc_ok(
                    id,
                    json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/schema+json",
                            "text": xrust3d_edit::EDIT_SCHEMA
                        }]
                    }),
                )),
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
        "styles": {
            "use": "in a shot: \"style\": {kind, amount: track 0..1 (empty = the whole shot), wipe, on}. Mix them with plain 3D: one style per idea (rules on paper, danger in ink, memories in crayon, watched = screen), never at random",
            "kind": ["papel (crayon on a notebook)", "comic (ink and dots)", "pixel (console)", "pantalla (security camera)", "plano (blueprint)", "tinta (black ink, only red survives)", "neon (glowing outlines)"],
            "wipe": ["trazos (default, crayon strokes)", "barrido (torn edge)", "circulo", "fundido"],
            "on": ["todo (default)", "mundo (people stay 3D)", "personajes (the world stays 3D)"],
            "example": "examples/estilos/plan.json"
        },
        "alive": {
            "use": "plan root \"alive\": 1 (needs flow; default 0). Everybody blinks, faces change behind a blink, eyes and heads follow whoever is doing something, and people who wait shift their weight, scratch, tap a foot. Use it in every new plan",
            "watch": "on an actor: [[0, \"Nina\"], [90, \"puerta\"], [140, \"camera\"], [180, [x,y,z]], [220, null]]; actor, prop, camera or point; null = as they please",
            "energy": "on an actor: 0.5 contained, 1 as written, 1.6 anime",
            "habits": "shift_weight|hand_hip|scratch|straps|foot_tap|roll_shoulders also work as actions",
            "hinge": "doors, windows and lids, on a stage_prop: {side: left|right|top|bottom, open: [[frame, degrees]], frames: 14, force: 0..1}. The model is the closed leaf, front towards -Y; positive degrees open towards the front, negative away. Leave the hole in the wall. Never turn a door with poses",
            "sway": "wind on a stage_prop: {amount: 0.3 indoors | 1 breeze | 3 storm, hangs: true for curtains, stiff: true for lamps and signs, period, to}",
            "spin": "stage_prop: degrees per second about X, Y, Z (fans, wheels)",
            "accent": "stage_prop kind accent + accent {do, at, frames, color, amount, angle}. do: focus|speed (over the picture), impact|slash|dust|wind|sparkle (at loc), sweat|anger|surprise|doubt|gloom (beside a head: follow {to: \"Actor.head\"}). One at a time and only when something happens",
            "drawings": "crayon drawings are rare: one with a reason, never a constant layer. check_flow warns over 12 % of the time"
        },
        "living_scenes": {
            "guide": "docs/MOTOR_VIVO.md",
            "example": "examples/motor_vivo/plan.json",
            "actor": {
                "isco": "kind isco_v4 (official look, use with rig articulated); faces baam_* (default baam_classic_happy); opts {outfit: hoodie} for street clothes, {outfit: camisa, bottom_color, shoes, cuff_color, tie} for a white shirt under the braces, {badge: true, streak: hex} for details, {body: bloque} for the square classic Roblox body (also on vecino; needs rig articulated)",
                "rig": ["r6 (default, one-piece limbs)", "articulated (elbows, knees, automatic walk/run)"],
                "gait": "automatic while loc moves on flat ground (loc z near 0) and legs are not keyed; body bloque runs upright, so do not add a torso lean. On stairs key every step: legs, knees and loc z",
                "pose": ["elbows: [L,R] 0..150", "knees: [L,R] 0..150", "wrist_l / wrist_r: [rx,ry,rz] deg", "ease: smooth|snap|bounce|heavy|linear", "scale: number"],
                "actions": ["{do: knock, at, frames, side, target: [x,y,z], reps}", "{do: kneel, at, frames, side}", "gestures (plan needs flow): {do: talk|point|startle|laugh|nod|deny|shrug|wave|jump|look_around|sigh, at, frames, side, reps, target: [x,y,z] for point}",
                    "hands, also while walking (flow): think|facepalm|cry|cheer|clap|salute|beckon|phone|drink|type|hug|carry|lift|stretch|bow",
                    "whole body (flow): sit (target: middle of the seat)|sit_floor|lie|crouch|crawl|fall_back|fall_forward (get up at the end)|pick_up|climb|push|pull|throw|punch|kick|dodge|stomp|shiver|cover|dance|groove|spin|backflip|float|fly",
                    "until: frame, on any action: holds it that long; frames is then the length of one round of reps. sit with until plus talk = talks sitting down"],
                "mood": "track of how they feel, changes posture and walk (needs flow and rig articulated): [[0,\"sad\"],[90,\"proud\"]]; normal|sad|happy|proud|angry|scared|tired|sneaky|drunk|zombie|hurt",
                "who": "same id for the entries of one person in several shots: the gesture goes on across the cut. One entry with a window that spans the whole scene is even better",
                "hat": "track in metres: lifts the hat off the head for a scare, e.g. [[60,0],[64,0.4],[67,0.37],[73,0]]",
                "auras": "[{style: fire|energy, amount: track 0..6, color (hex), on: [head, body, hands, feet], size, light, sparks, seed}]",
                "solid": "true = pushes physics props"
            },
            "models": {
                "use": "stage_props kind \"model:<name>\", sets [\"model:<name>\"], hand props",
                "shape": ["box", "sphere", "cylinder", "cone", "torus", "gem", "grass", "glb", "sheet"],
                "sheet": "{shape: sheet, size: [width, depth, thickness ~0.004], file: .svg or .png printed on both sides, curl: degrees}: banknotes, letters, newspapers. Add flex: 1 on the stage prop so that it bends as it moves",
                "grass": "{shape: grass, size: [width, depth, blade height 0.15..0.35], color, density: blades per m2 (90)}; real blades that sway, with a fringe over the edges: put it on top of a turf box",
                "glb": "{shape: glb, file: path from the studio root, size: optional, 0 keeps proportions}; new props are modelled in Bob and saved in assets/models/bob",
                "material": ["plain", "metal", "wood", "stone", "cobble", "stucco", "shingles", "cloth", "foliage", "water", "glass", "snow", "tile", "skin", "turf (lawn)", "dirt (earth with pebbles)", "bark (trunks)", "leaves (block tree crowns)", "knit (thick wool)"],
                "fields": ["size", "loc", "rot", "color (hex)", "bevel", "glow", "taper", "density"]
            },
            "set_components": ["day (blue sky, clouds)", "sky", "studio", "model:<name>"],
            "stage_prop": {
                "grow / vanish": "{mode: pop|rise|stretch|sprout, at, frames, depth}",
                "copies": "{pattern: line|grid|ring|scatter|stack, count (max 20000; 600 with physics), size: [x,y,z], stagger, jitter, vary, face: same|out|in|random, seed}",
                "swarm": "[{mode: stream|orbit|vortex|burst|flutter (paper that rocks down, lands and stays: radius = width of the pile, arc = its height), at, frames, to: [x,y,z] or \"Actor.root|torso|head|palmL|palmR|hands\", radius, turns, arc, absorb}]",
                "physics": "{body: dynamic|solid, shape: box|ball|hull, at, velocity, spin (deg/s), bounce, friction, density}",
                "shatter": "{at, pieces (2..160), force, reverse, frames, seed}",
                "bob": "{height, period, tilt}",
                "follow": "{to: \"Actor.root|torso|head|palmL|palmR|hands\", lag}; loc becomes the offset from that bone",
                "tint / glow": "tracks: [[frame, \"hex\"]] / [[frame, number]]",
                "rain": "kind rain + rain {size, drops, speed, drop, slant, color, glow, splash, amount: track 0..1, flow: track (0 freezes, negative rises)}",
                "bolt": "kind bolt + opts {to: [x,y,z] relative, width, branches, seed, color, glow}",
                "drawing": "kind drawing + drawing {show: name | shows: [[frame, name]] | cycle: [names] + every | text: handwriting, height, color, reveal: track 0..1 (draws itself, or rubs itself out), hand: auto (clean by default) | clean (stable lines and solid colors) | crayon | anime (brush line, flat colour, one hard shadow), boil, light, billboard, paper: 0..0.3 (cut-out border)}. Names: ojo, ojo_cerrado, corazon, corazon_roto, estrella, flecha, circulo, tachon, corona, calavera, movil, reloj, casa, sol, nube, rayo, monstruo, monstruo_boca, monigote, monigote_corre1, monigote_corre2, monigote_salta, or any assets/dibujos/<name>.svg of the studio (currentColor = color)",
                "erase": "track in metres over the floor, also on actors: the person or object is rubbed out from the feet up to that height",
                "flat": "track 0..1, only on actors: presses the person front to back into a sticker on a wall, and back to 3D",
                "sketch": "track 0..1, also on actors: turns the 3D object or person into a crayon drawing that keeps acting, and back",
                "label": "kind label + label {count: track | says: [[frame, text]], prefix, suffix, decimals, height, depth, color, edge, glow, billboard, pop, style: flap (split-flap station board), cells}",
                "critter": "kind critter + critter {species: dog|cat, coat, patch, light, collar (hex), acts: [[frame, stand|sit|lie|sleep|happy|love|sad|alert|sniff|shake|jump|beg]], look: [[frame, [x,y,z] | \"Actor.head\" | \"ahead\"]], seed}. It walks or gallops and turns by itself when poses move loc",
                "flex": "0..3: how much the prop bends as it moves (sheets)",
                "lamp": "{color, energy, range (m), at: [x,y,z] in the prop, shadows}: light carried by the prop and by each copy",
                "puff": "kind puff + puff {style: burst|stream|ring, at, frames, count, radius, spread, rise, color, glow, seed, amount}",
                "trail": "kind trail + trail {to: \"Actor.palmR\", offset, frames, width, color, glow, amount}",
                "cape": "kind cape + cape {actor, width, length, flare, color, trim, wind, billow}",
                "motes": "kind motes + motes {style: dust|sparks|petals, size, count, scale, speed, color, glow, seed, amount}",
                "smooth": "opts {smooth: true} eases rotations"
            },
            "neighbour": "actor kind vecino + opts {skin, hair, hair_color, top (hoodie|sueter|camiseta|camisa|traje|vestido|overol|chaleco|armadura|capa), top_color, trim_color, shirt, wool, bottom_color, shoes, belly, apron, shawl, mochila, cinturon, glasses, lentes_redondos, beard, bigote, cap, beanie, sombrero, gorro_panadero, gorra_policia, boina, sombrero_paja, corona, casco, palmas, mancha_cara, curita, mancha_ropa}",
            "wardrobe": {
                "use": "opts.wardrobe on vecino or isco_v4 (requires rig articulated + opts.body bloque for classic PNG clothing/body_colors): {shirt: 585x559 png, pants: 585x559 png, tshirt: square png, body_colors: {head, torso, armL, armR, legL, legR}, hide_hair, hide_hat, keep_hair, keep_hat, accessories: [{file|model, slot, pivot (origin|center|bottom), offset, rotation, scale, width, tint, window}]}",
                "roblox_slots": ["HairAttachment", "HatAttachment", "FaceFrontAttachment", "FaceCenterAttachment", "NeckAttachment", "BodyBackAttachment", "BodyFrontAttachment", "WaistCenterAttachment", "RightShoulderAttachment", "LeftShoulderAttachment", "RightGripAttachment", "LeftGripAttachment"],
                "cli": "xrust3d ropero inicializar | lista | instalar <png/glb/obj/mesh/rbxmx/rbxm or --id> | lote --cantidad N --estilo mixto|ciudad|escuela|verano|formal --out reparto.json --foto lineup.png | probar --out qa.png",
                "installed_catalog": crate::ropero::load_catalog(&paths.root).map(|c| c.items.keys().cloned().collect::<Vec<_>>()).unwrap_or_default()
            },
            "lights": "plan root: {Set: [[frame, {sky, sky_strength, ground, sun, sun_energy, sun_dir, exposure, storm, haze, clouds, cloud_sea, cinema, shadow_reach, soft, lamps, fog_bank, rim (0..2.5), rim_color (hex), face_fill (0..1.5), cavity (0..1.5), ink_edge (0..1), bg_blur (0..1)}]]}",
            "shot_extras": "cutaway: [nx,ny,nz,d] (cross-section clip plane keeping dot(p,n)>=d for non-actors); bg_blur: 0..1 (background-only bokeh keeping focused actors sharp)",
            "shake": "per shot track: 1 handheld, 3 earthquake"
        },
        "captions": {
            "use": "ayudas.json \"caption\": {\"style\": \"frase\"} shows two to four words at once, each in its own colour, on one line or two; without it, one word at a time",
            "colors": "ayudas.json \"colors\": {word in lower case, without signs: hex}"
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
            "name": "dirigir",
            "description":"Genera un plan editable desde acciones en español. Devuelve JSON sin guardar ni publicar.",
            "inputSchema":{"type":"object","properties":{
                "descripcion":{"type":"string"},"dice":{"type":"string"},
                "segundos":{"type":"integer","minimum":2,"maximum":600},"vertical":{"type":"boolean"}
            },"required":["descripcion"],"additionalProperties":false}
        },
        {
            "name": "engine_info",
            "description": "Inspect the active GPU adapter, studio root path, and active xRust3D V38/V39 subsystems.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "doctor",
            "description": "Check the selected GPU and texture formats, FFmpeg and FFprobe, then test NVENC and libx264 by encoding a single frame with each.",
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
            "description": "Review the rhythm and continuity of a plan like an editor: shots that open still, dead stretches, long shots, shots where nothing new happens, jump cuts, crossed axis and people who change place at a cut. No GPU needed. Run it before rendering and fix what it reports.",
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
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "plan": { "type": "string", "description": "Optional explicit plan.json path" },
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
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "episode": { "type": "string", "description": "Episode slug under episodes/" },
                    "plan": { "type": "string", "description": "Optional explicit plan.json path" },
                    "shot": { "type": "string", "description": "Render only the named shot, without audio. Exclusive with range." },
                    "range": { "type": "array", "minItems": 2, "maxItems": 2, "items": {"type":"integer","minimum":0}, "description":"Silent authoring-frame preview [first, end), exclusive with shot." },
                    "quick": { "type": "boolean", "default": false, "description": "Prefer faster shader startup for previews" },
                    "audio": { "type": "string", "description": "Optional explicit path to master WAV/MP3 audio mix" },
                    "out": { "type": "string", "description": "Optional explicit output MP4 path" },
                    "portrait": { "type": "boolean", "default": false },
                    "width": { "type": "integer", "description": "Optional output width (e.g. 1920 or 1080)" },
                    "encoder": { "type": "string", "enum": ["auto", "nvenc", "x264", "lossless", "master10", "alpha", "graphics"], "default": "auto" },
                    "perfil": {"type":"string","enum":["original","clean","cinema","master","isco"]},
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
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "episode": { "type": "string", "description": "Episode slug" },
                    "frame": { "type": "integer", "description": "0-based frame index at 30fps" },
                    "out": { "type": "string", "description": "Optional output PNG path" },
                    "portrait": { "type": "boolean", "default": false }
                },
                "required": ["episode", "frame"],
                "additionalProperties": false
            }
        },
        {
            "name": "edit_catalog",
            "description": "Return the complete JSON catalog of xrust3d-edit NLE video editing capabilities: built-in 3D LUTs, 17 GPU transitions, layout presets, fit modes, easing curves, motion graphics, subtitle styles, and built-in SFX. With schema: true it also returns the JSON schema of edit.json (every field, default and purpose): ask for it before writing a project by hand.",
            "inputSchema": {
                "type": "object",
                "properties": { "schema": { "type": "boolean", "default": false, "description": "Include the JSON schema of edit.json" } },
                "additionalProperties": false
            }
        },
        {
            "name": "inspect_media",
            "description": "Inspect a raw video/image file or folder of footage: returns resolution, FPS, duration, audio presence, optional speech/silence segments for auto jump-cutting, and optional timestamped contact sheet JPEGs for AI visual inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Media file or folder of clips: absolute, or relative to the studio" },
                    "silences": { "type": "boolean", "default": true, "description": "Analyze speech segments and dead silence gaps" },
                    "silence_db": { "type": "number", "default": -34.0 },
                    "min_silence": { "type": "number", "default": 0.45 },
                    "sheets_dir": { "type": "string", "description": "Optional folder to write 4x3 timestamped contact sheets. The first four come back as pictures" }
                },
                "required": ["path"],
                "additionalProperties": false
            }
        },
        {
            "name": "auto_edit",
            "description": "Generate a Premiere-style edit.json draft from a main talking-head video + optional B-roll clips/folder, music, and word timings/SRT, automatically cutting dead silences and weaving B-roll with punch-ins and transitions. If the output exists, a copy of it is kept first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "main": { "type": "string", "description": "Absolute path to main A-roll video" },
                    "broll": { "type": "array", "items": { "type": "string" }, "description": "Optional B-roll video/image files or folders" },
                    "music": { "type": "string", "description": "Optional background music file" },
                    "words": { "type": "string", "description": "Optional raw words.json, Whisper JSON, .srt, or .vtt aligned to main video" },
                    "out": { "type": "string", "description": "Output path for edit.json" },
                    "name": { "type": "string" },
                    "portrait": { "type": "boolean", "default": false },
                    "fps": { "type": "integer", "default": 30 },
                    "style": { "type": "string", "enum": ["youtube", "shorts", "documentary"], "default": "youtube" },
                    "cut_silences": { "type": "boolean", "default": true },
                    "silence_db": { "type": "number", "default": -34.0, "description": "Below this level it counts as silence. Raise it (-28) for noisy rooms, lower it (-42) if quiet words get cut" },
                    "min_silence": { "type": "number", "default": 0.48, "description": "Shortest pause to cut, in seconds" },
                    "speaker": { "type": "string" },
                    "role": { "type": "string" }
                },
                "required": ["main", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "read_edit",
            "description": "Read an edit.json project.",
            "inputSchema": {
                "type": "object",
                "properties": { "edit": { "type": "string", "description": "Path to edit.json" } },
                "required": ["edit"],
                "additionalProperties": false
            }
        },
        {
            "name": "save_edit",
            "description": "Create or change an edit.json project. Send the whole project, or only a patch. It is checked first: one with errors is not written, and the version before stays next to it as edit.json.prev. Returns the same report as validate_edit, with misspelled fields and unknown names in warnings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "edit": { "type": "string", "description": "Path to edit.json; with project it is created if missing" },
                    "project": { "type": "object", "description": "The whole project; it replaces the file" },
                    "patch": { "type": "object", "description": "Only what changes: objects merge and null removes. clips and graphics accept an object with the id or the position of each item, e.g. {\"clips\": {\"hook\": {\"trim_end\": 5}, \"3\": null}}; a list replaces them all" }
                },
                "required": ["edit"],
                "additionalProperties": false
            }
        },
        {
            "name": "validate_edit",
            "description": "Compile and validate an edit.json timeline (sources, trims, LUTs, transitions, audio tracks, automatic subtitle remapping, misspelled fields, unknown names, and rhythm warnings) without opening the GPU. 3D scenes do not need to be rendered yet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "edit": { "type": "string", "description": "Absolute path to edit.json" }
                },
                "required": ["edit"],
                "additionalProperties": false
            }
        },
        {
            "name": "render_edit_board",
            "description": "Render a fast GPU storyboard contact sheet JPEG of edit.json so the AI can visually inspect cuts, PiP cards, color grade, and text readability before final render. Returns the picture.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "edit": { "type": "string", "description": "Absolute path to edit.json" },
                    "out": { "type": "string", "description": "Optional output JPEG path" },
                    "cols": { "type": "integer", "default": 4, "minimum": 1, "maximum": 12 },
                    "rows": { "type": "integer", "default": 3, "minimum": 1, "maximum": 12 },
                    "no_subs": { "type": "boolean", "default": false },
                    "no_graficos": { "type": "boolean", "default": false }
                },
                "required": ["edit"],
                "additionalProperties": false
            }
        },
        {
            "name": "render_edit_preview",
            "description": "Render a single exact frame of edit.json to PNG for close visual inspection. Returns the picture.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "edit": { "type": "string", "description": "Absolute path to edit.json" },
                    "frame": { "type": "integer", "description": "0-based output frame index" },
                    "out": { "type": "string", "description": "Optional output PNG path" },
                    "width": { "type": "integer" },
                    "no_subs": { "type": "boolean", "default": false },
                    "no_graficos": { "type": "boolean", "default": false }
                },
                "required": ["edit", "frame"],
                "additionalProperties": false
            }
        },
        {
            "name": "render_edit",
            "description": "Render an edit.json project end-to-end on GPU (wgpu + .cube LUTs + GPU transitions + resvg motion graphics/subtitles + broadcast audio -14.5 LUFS + direct NVENC/x264 MP4).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clean": { "type": "boolean", "default": false, "description": "Bypass stored grading, shot styles and lens effects for this render" },
                    "edit": { "type": "string", "description": "Absolute path to edit.json" },
                    "out": { "type": "string", "description": "Output MP4 path" },
                    "width": { "type": "integer" },
                    "encoder": { "type": "string", "enum": ["auto", "nvenc", "x264", "lossless", "master10", "alpha", "graphics"], "default": "auto" },
                    "perfil": {"type":"string","enum":["original","clean","cinema","master","isco"]},
                    "no_subs": { "type": "boolean", "default": false },
                    "no_graficos": { "type": "boolean", "default": false },
                    "qa": { "type": "boolean", "default": true }
                },
                "required": ["edit"],
                "additionalProperties": false
            }
        }
    ])
}

fn dispatch_tool(paths: &StudioPaths, name: &str, args: &Value) -> Value {
    match name {
        "dirigir" => match crate::direccion::generate(paths,args["descripcion"].as_str().unwrap_or_default(),
                args["dice"].as_str(),args["segundos"].as_u64().unwrap_or(6).min(u32::MAX as u64) as u32,
                args["vertical"].as_bool().unwrap_or(false)){
            Ok(plan)=>tool_ok(json!({"plan":plan})),
            Err(e)=>tool_err(&format!("{e:#}")),
        },
        "engine_info" => match Render3dEngine::quick(paths, 320, 180) {
            Ok(eng) => tool_ok(json!({
                "engine": "xRust3D",
                "version": env!("CARGO_PKG_VERSION"),
                "gpu_adapter": eng.adapter_name(),
                "studio_root": paths.root.display().to_string(),
                "episodes_dir": paths.episodes.display().to_string(),
                "media_dir": paths.media.display().to_string(),
                "subsystems_v38": 8,
                "anime_academy_v39": true,
                "video_editor": "xrust3d-edit: edit_catalog, inspect_media, auto_edit, read_edit, save_edit, validate_edit, render_edit_board, render_edit_preview, render_edit"
            })),
            Err(e) => tool_err(&format!("Failed to initialize GPU adapter: {e}")),
        },

        "doctor" => tool_ok(crate::doctor::report()),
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
                        "news_per_second": r.news,
                        "styles_used": r.styles,
                        "reference": "Shorts with good rhythm: a cut every 1-1.5 s, 100 % of the shots open in motion, 1.5 or more new things per second and 3 or more styles",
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
            match crate::validation::inspect(paths, &plan_path, false, None) {
                Ok(audit) => {
                    let ir = audit.scene;
                    let coh = audit.report;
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
                        "issues": coh.issues,
                        "source_dir": audit.source_dir,
                        "words_count": audit.words,
                        "overlay_events": audit.graphics.map_or(0, |g| g.0),
                        "audio_sync": audit.sync
                    }))
                }
                Err(e) => tool_err(&format!("Validación fallida: {e:#}")),
            }
        }

        "render_storyboard" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let mut cli_args = vec!["render3d".to_string(), ep.to_string(), "--board".to_string()];
            if let Some(plan) = args.get("plan").and_then(Value::as_str) {
                cli_args.extend(["--plan".into(), plan.into()]);
            }
            if args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--portrait".to_string());
            }
            if let Some(w) = args.get("width").and_then(|v| v.as_u64()) {
                cli_args.push("--width".to_string());
                cli_args.push(w.to_string());
            }
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
            run_self_cli(paths, &cli_args)
        }

        "produce_video" => {
            let Some(ep) = args.get("episode").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'episode'");
            };
            let mut cli_args = vec!["produce".to_string(), ep.to_string()];
            if let Some(profile)=args["perfil"].as_str(){
                cli_args.extend(["--perfil".to_string(),profile.to_string()]);
            }
            if let Some(plan) = args.get("plan").and_then(Value::as_str) {
                cli_args.extend(["--plan".into(), plan.into()]);
            }
            if let Some(shot) = args.get("shot") {
                let Some(name) = shot.as_str() else { return tool_err("shot must be a name") };
                if args.get("range").is_some() { return tool_err("Choose shot or range"); }
                cli_args.extend(["--plano".into(), name.into()]);
            }
            if let Some(range) = args.get("range") {
                let Ok([a,b]) = serde_json::from_value::<[u32; 2]>(range.clone()) else {
                    return tool_err("range must be [first, end)");
                };
                cli_args.extend(["--tramo".into(), a.to_string(), b.to_string()]);
            }
            if args.get("quick").and_then(Value::as_bool) == Some(true) { cli_args.push("--rapido".into()); }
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
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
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
                    "cut_times_secs": rep.cut_times_secs,
                    "flash_times_secs": rep.flash_times_secs,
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
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
            run_self_cli(paths, &cli_args)
        }

        "edit_catalog" => {
            let mut catalog = xrust3d_edit::edit_catalog_json();
            if args.get("schema").and_then(Value::as_bool) == Some(true) {
                catalog["edit_schema"] = serde_json::from_str(xrust3d_edit::EDIT_SCHEMA).unwrap_or_default();
            }
            tool_ok(catalog)
        }

        "read_edit" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            match xrust3d_edit::read_edit(&find_file(paths, ed)) {
                Ok(project) => tool_ok(project),
                Err(e) => tool_err(&format!("read_edit failed: {e:#}")),
            }
        }

        "save_edit" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            let file = find_file(paths, ed);
            let project = match (args.get("project"), args.get("patch")) {
                (Some(project), None) => Ok(project.clone()),
                (None, Some(patch)) => xrust3d_edit::read_edit(&file).and_then(|mut project| {
                    xrust3d_edit::merge(&mut project, patch)?;
                    Ok(project)
                }),
                _ => return tool_err("Send 'project' or 'patch', one of them"),
            };
            match project.and_then(|p| xrust3d_edit::save_edit(&file, &p, Some(&paths.root))) {
                Ok(report) => tool_ok(json!({ "saved": full_path(&file), "report": report })),
                Err(e) => tool_err(&format!("Not saved: {e:#}")),
            }
        }

        "inspect_media" => {
            let Some(p) = args.get("path").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'path'");
            };
            let silences = args.get("silences").and_then(|v| v.as_bool()).unwrap_or(true);
            let silence_db = args.get("silence_db").and_then(|v| v.as_f64()).unwrap_or(-34.0);
            let min_silence = args.get("min_silence").and_then(|v| v.as_f64()).unwrap_or(0.45);
            let sheets = args.get("sheets_dir").and_then(|v| v.as_str()).map(Path::new);
            match xrust3d_edit::inspect_path(&find_file(paths, p), silences, silence_db, min_silence, sheets) {
                Ok(rep) => {
                    let sheets: Vec<PathBuf> =
                        rep.assets.iter().filter_map(|a| a.contact_sheet.as_ref()).take(4).map(PathBuf::from).collect();
                    with_pictures(tool_ok(serde_json::to_value(rep).unwrap_or_default()), &sheets)
                }
                Err(e) => tool_err(&format!("inspect_media failed: {e:#}")),
            }
        }

        "auto_edit" => {
            let Some(main) = args.get("main").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'main'");
            };
            let Some(out) = args.get("out").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'out'");
            };
            let mut cli_args = vec![
                "edit".to_string(),
                "auto".to_string(),
                "--main".to_string(),
                find_text(paths, main),
                "--out".to_string(),
                out.to_string(),
            ];
            if let Some(arr) = args.get("broll").and_then(|v| v.as_array()) {
                for b in arr.iter().filter_map(|x| x.as_str()) {
                    cli_args.push("--broll".to_string());
                    cli_args.push(find_text(paths, b));
                }
            }
            if let Some(m) = args.get("music").and_then(|v| v.as_str()) {
                cli_args.push("--music".to_string());
                cli_args.push(find_text(paths, m));
            }
            if let Some(w) = args.get("words").and_then(|v| v.as_str()) {
                cli_args.push("--words".to_string());
                cli_args.push(find_text(paths, w));
            }
            if let Some(n) = args.get("name").and_then(|v| v.as_str()) {
                cli_args.push("--name".to_string());
                cli_args.push(n.to_string());
            }
            if args.get("portrait").and_then(|v| v.as_bool()).unwrap_or(false) {
                cli_args.push("--portrait".to_string());
            }
            if let Some(fps) = args.get("fps").and_then(|v| v.as_u64()) {
                cli_args.push("--fps".to_string());
                cli_args.push(fps.to_string());
            }
            if let Some(st) = args.get("style").and_then(|v| v.as_str()) {
                cli_args.push("--style".to_string());
                cli_args.push(st.to_string());
            }
            if args.get("cut_silences").and_then(|v| v.as_bool()) == Some(false) {
                cli_args.push("--no-cut-silences".to_string());
            }
            for (key, flag) in [("silence_db", "--silence-db"), ("min_silence", "--min-silence")] {
                if let Some(v) = args.get(key).and_then(Value::as_f64) {
                    cli_args.push(format!("{flag}={v}"));
                }
            }
            if let Some(sp) = args.get("speaker").and_then(|v| v.as_str()) {
                cli_args.push("--speaker".to_string());
                cli_args.push(sp.to_string());
            }
            if let Some(rl) = args.get("role").and_then(|v| v.as_str()) {
                cli_args.push("--role".to_string());
                cli_args.push(rl.to_string());
            }
            run_self_cli(paths, &cli_args)
        }

        "validate_edit" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            match xrust3d_edit::validate_edit_file(&find_file(paths, ed), Some(&paths.root)) {
                Ok((_, rep)) => tool_ok(serde_json::to_value(rep).unwrap_or_default()),
                Err(e) => tool_err(&format!("validate_edit failed: {e:#}")),
            }
        }

        "render_edit_board" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            let file = find_file(paths, ed);
            let out = args.get("out").and_then(|v| v.as_str()).map_or_else(|| file.with_extension("board.jpg"), PathBuf::from);
            let mut cli_args = vec!["edit".to_string(), "board".to_string(), file.display().to_string()];
            cli_args.extend(["--out".to_string(), out.display().to_string()]);
            if let Some(c) = args.get("cols").and_then(|v| v.as_u64()) {
                cli_args.push("--cols".to_string());
                cli_args.push(c.to_string());
            }
            if let Some(r) = args.get("rows").and_then(|v| v.as_u64()) {
                cli_args.push("--rows".to_string());
                cli_args.push(r.to_string());
            }
            push_layers(args, &mut cli_args);
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
            with_pictures(run_self_cli(paths, &cli_args), &[out])
        }

        "render_edit_preview" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            let Some(frame) = args.get("frame").and_then(|v| v.as_u64()) else {
                return tool_err("Missing required parameter 'frame'");
            };
            let file = find_file(paths, ed);
            let out = args
                .get("out")
                .and_then(|v| v.as_str())
                .map_or_else(|| file.with_file_name(format!("preview_f{frame:04}.png")), PathBuf::from);
            let mut cli_args = vec![
                "edit".to_string(),
                "preview".to_string(),
                file.display().to_string(),
                "--frame".to_string(),
                frame.to_string(),
                "--out".to_string(),
                out.display().to_string(),
            ];
            if let Some(w) = args.get("width").and_then(|v| v.as_u64()) {
                cli_args.push("--width".to_string());
                cli_args.push(w.to_string());
            }
            push_layers(args, &mut cli_args);
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
            with_pictures(run_self_cli(paths, &cli_args), &[out])
        }

        "render_edit" => {
            let Some(ed) = args.get("edit").and_then(|v| v.as_str()) else {
                return tool_err("Missing required parameter 'edit'");
            };
            let mut cli_args = vec!["edit".to_string(), "render".to_string(), find_text(paths, ed)];
            if let Some(o) = args.get("out").and_then(|v| v.as_str()) {
                cli_args.push("--out".to_string());
                cli_args.push(o.to_string());
            }
            if let Some(w) = args.get("width").and_then(|v| v.as_u64()) {
                cli_args.push("--width".to_string());
                cli_args.push(w.to_string());
            }
            if let Some(enc) = args.get("encoder").and_then(|v| v.as_str()) {
                cli_args.push("--encoder".to_string());
                cli_args.push(enc.to_string());
            }
            push_layers(args, &mut cli_args);
            if args.get("qa").and_then(|v| v.as_bool()).unwrap_or(true) {
                cli_args.push("--qa".to_string());
            }
            if args.get("clean").and_then(Value::as_bool) == Some(true) { cli_args.push("--limpio".into()); }
            run_self_cli(paths, &cli_args)
        }

        other => tool_err(&format!("Unknown MCP tool: {other}")),
    }
}

/// A program starts this server from any folder: a relative path is also looked for in the studio.
fn find_file(paths: &StudioPaths, raw: &str) -> PathBuf {
    let here = PathBuf::from(raw);
    if here.is_absolute() || here.exists() {
        return here;
    }
    let in_studio = paths.root.join(raw);
    if in_studio.exists() { in_studio } else { here }
}

fn find_text(paths: &StudioPaths, raw: &str) -> String {
    find_file(paths, raw).display().to_string()
}

fn full_path(p: &Path) -> String {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).display().to_string()
}

fn push_layers(args: &Value, cli_args: &mut Vec<String>) {
    for (key, flag) in [("no_subs", "--no-subs"), ("no_graficos", "--no-graficos")] {
        if args.get(key).and_then(Value::as_bool) == Some(true) {
            cli_args.push(flag.to_string());
        }
    }
}

/// Add the pictures to the answer, small enough to travel in it, so that the assistant sees them.
fn with_pictures(mut result: Value, files: &[PathBuf]) -> Value {
    if result["isError"] == true {
        return result;
    }
    let Some(content) = result["content"].as_array_mut() else { return result };
    for file in files {
        let Ok(img) = image::open(file) else { continue };
        let img = if img.width().max(img.height()) > 1568 { img.thumbnail(1568, 1568) } else { img };
        let mut jpg = Vec::new();
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 82);
        if img.to_rgb8().write_with_encoder(encoder).is_ok() {
            content.push(json!({ "type": "text", "text": full_path(file) }));
            content.push(json!({ "type": "image", "data": base64(&jpg), "mimeType": "image/jpeg" }));
        }
    }
    result
}

fn base64(data: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = u32::from(c[0]) << 16 | u32::from(*c.get(1).unwrap_or(&0)) << 8 | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= c.len() { ABC[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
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
    read_doc_file(paths, "ARCHITECTURE.md")
}

fn read_doc_file(paths: &StudioPaths, filename: &str) -> String {
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs").join(filename),
        paths.root.join("../xrust3d/docs").join(filename),
    ];
    // In a downloaded release the docs sit next to the program.
    let beside = std::env::current_exe()
        .ok()
        .and_then(|e| Some(e.parent()?.join("docs").join(filename)));
    for c in candidates.into_iter().chain(beside) {
        if let Ok(text) = std::fs::read_to_string(&c) {
            return text;
        }
    }
    format!("See docs/{filename} in the xrust3d repository.")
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

    #[test]
    fn mcp_edit_tools_and_docs_resource_work() {
        let paths = dummy_paths();
        let list_req = json!({ "jsonrpc": "2.0", "id": 10, "method": "tools/list" });
        let list_resp = handle_jsonrpc_message(&paths, &list_req).unwrap();
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        for required in [
            "edit_catalog",
            "inspect_media",
            "auto_edit",
            "read_edit",
            "save_edit",
            "validate_edit",
            "render_edit_board",
            "render_edit_preview",
            "render_edit",
        ] {
            assert!(
                tools.iter().any(|t| t["name"] == required),
                "Missing MCP edit tool: {required}"
            );
        }

        let cat_req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "edit_catalog", "arguments": {} }
        });
        let cat_resp = handle_jsonrpc_message(&paths, &cat_req).unwrap();
        assert_eq!(cat_resp["result"]["isError"], false);
        let text = cat_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("teal_orange"));
        assert!(text.contains("whip_left"));
        assert!(text.contains("karaoke"));

        let doc_req = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/read",
            "params": { "uri": "xrust3d://docs/edit" }
        });
        let doc_resp = handle_jsonrpc_message(&paths, &doc_req).unwrap();
        let doc_body = doc_resp["result"]["contents"][0]["text"].as_str().unwrap();
        assert!(doc_body.contains("xrust3d-edit"));
    }

    #[test]
    fn mcp_writes_changes_and_checks_a_project() {
        let mut paths = dummy_paths();
        paths.root = std::env::temp_dir().join(format!("xr-mcp-edit-{}", std::process::id()));
        std::fs::create_dir_all(&paths.root).unwrap();
        let file = paths.root.join("edit.json");
        let call = |name: &str, args: Value| {
            let r = dispatch_tool(&paths, name, &args);
            (r["isError"] == true, r["content"][0]["text"].as_str().unwrap().to_string())
        };
        let project = json!({
            "sources": {"c": {"kind": "color", "color": "#112233"}},
            "clips": [{"id": "uno", "source": "c", "duration": 2}, {"id": "dos", "source": "c", "duration": 1}]
        });
        let (bad, text) = call("save_edit", json!({"edit": file, "project": project}));
        assert!(!bad, "{text}");
        // A path relative to the studio, wherever the server was started.
        let (bad, text) = call("save_edit", json!({"edit": "edit.json", "patch": {"clips": {"uno": {"duration": 4}, "dos": {"spedd": 2}}}}));
        assert!(!bad && text.contains("\"duration_secs\": 5.0") && text.contains("clips[1].spedd"), "{text}");
        let (bad, text) = call("save_edit", json!({"edit": "edit.json", "patch": {"clips": []}}));
        assert!(bad && text.contains("Not saved"), "{text}");
        assert!(call("save_edit", json!({"edit": "edit.json"})).0);
        let (_, text) = call("read_edit", json!({"edit": "edit.json"}));
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["clips"][0]["duration"], 4);
        let (_, text) = call("edit_catalog", json!({"schema": true}));
        assert!(text.contains("\"transition_in\""));
        std::fs::remove_dir_all(&paths.root).unwrap();
        assert_eq!([base64(b"M"), base64(b"Ma"), base64(b"Man")], ["TQ==", "TWE=", "TWFu"]);
    }
}
