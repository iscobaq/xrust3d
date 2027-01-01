# Changelog

## 0.43.0

### Bob 2.0 GLB format support

- Added full glTF morph target / blendshape support (`morph()`, `cloth()`, `soft()`): default static weights on mesh/node, animated `weights` channels (`LINEAR`, `STEP`, `CUBICSPLINE`), smooth `fade` crossfades in `playback`, and morph deformation applied prior to skeletal skinning.
- Enabled `KHR_materials_ior`, `extensions`, and `extras` in `gltf` 1.4.
- Added support for Bob 2.0 material features: `KHR_materials_clearcoat`, `KHR_materials_sheen`, `extras.bob_shader` (`wood`, `brick`, `ripple`), cutout foliage names containing `leaves` (`tree()`/`leaves()`), `bark`, `fabric`, and transparent `water` (`fluid()`).
- Added unit tests for morph target animation/blending/skinning and Bob 2.0 material mapping.

## 0.42.0

### ISCO production

- The ISCO finish keeps studio lighting, face drawings and costume choices. Added native rock, suits, hats, local bone rotation, floor seating fixes and a numbered camera board.
- Reused static mesh buffers across instances and skipped actors outside the requested shots. Added resumable shot rendering and 10-bit SDR and transparent layer exports.
- Added a local HTML review tool and live position editing with undo. The GPU suite covers the ISCO mouth, rock detail and camera board labels.

### Rendering and direction

- Added optional lossless RGB video export. GPU tests compare a decoded MP4 against an RGB chart and verify color tags on both delivery and master files.
- Generated full texture pyramids in linear light with alpha weighting. Improved contact shadow falloff, reflection edges and temporal history rejection.
- Reused animated GLB and flame buffers, cached editor textures by resolution and skipped neutral master grading.
- Added WAV-driven jaw motion, manual visemes, cached 60 Hz secondary animation and length-dependent hanging props. Added the optional `plata` and `duotono` shot styles.
- QA now locates cuts from local RGB changes and reports one-frame flashes separately.

- **Clean output by default.** Plans now keep 4× MSAA and use a neutral display transform, with a steady camera and solid SVG fills. Set `"finish": "cinema"` to recover the previous finish. Use `--limpio` to bypass stored grading and 3D post effects during a render.
- New 2D templates and automatic edits start with neutral color. Explicit per-clip and master grading remain available.
- Check GPU formats, FFmpeg, FFprobe, NVENC and x264 with `doctor` in the CLI and MCP. Automatic encoder selection tests the target output size.
- Include a local v1 JSON schema with new plans. Jump from a coherence or continuity warning to its frame in `vivo`.
- Save camera keys, adjust focal length and undo or redo edits from `vivo`. Changes preserve the surrounding plan text and reject stale edits.
- Play GLB clips by name or index with looping, playback rate, offsets and local pose crossfades. Animated copies share deformation work.
- Preview a named shot with `produce --plano` and use `--rapido` for fast shader startup. MCP also accepts an explicit plan and a shot or frame range.
- Queue up to three GPU readbacks during video production. Use `XRUST3D_READBACKS=1` for serial comparison.
- Isolate partial render metadata, clip and rebase output cuts, and render sparse PNG selections from one loaded scene.
- Schedule rigid body physics from authored fps, adjust weather, camera and secondary motion timing, and reserve enough stack for the Windows CLI.
- Validate the same models, words, overlays and projected anchors in the CLI and MCP. Generated editor scene caches track compiled plans, model files, sidecars and output geometry.


### Added

- **Life of their own.** `"alive": 1` in a plan: everybody blinks, faces change behind a blink, eyes and heads follow whoever is doing something, and people who wait pick up small habits. `watch` says whom to look at, `energy` how big the gestures are.
- **Hinges, wind and spin.** `hinge` turns doors, windows and lids about their edge, with weight and rebound. `sway` bends plants and curtains and swings lamps and signs. `spin` keeps fans and wheels turning.
- **Anime accents.** Props of kind `accent`: focus and speed lines, impacts, slashes, dust, wind, sparkles and marks beside a head, as flat ink inside the scene.
- **Anime hand for drawings.** `"hand": "anime"` on a drawing: a brush line that swells and thins, flat colour and one hard shadow, without wax or trembling.
- **Check of the surroundings.** `fluidez` and `check_flow` find people who cross a closed door or a wall, leaves that hit somebody or the wall, doors loose from their frame, cameras inside a wall, places where nothing breathes and too many drawings.
- **Soft light.** `soft` in `lights`: warm light with visible shadows whose edges widen away from the object, and clean colours that do not burn out.
- **Sheets that bend.** Model shape `sheet` prints an SVG or PNG on both sides; `flex` on a prop makes it bend and ripple as it moves. Swarm mode `flutter` drops them one by one into a pile.
- **Animals.** Props of kind `critter`: a dog or a cat that walks, gallops, looks at people and plays twelve moods, with ears, tail and tongue that follow by inertia.
- **Split-flap boards.** `"style": "flap"` on a label turns each letter card by card.
- **Phrase captions.** `"caption": {"style": "frase"}` shows two to four words at once, each in its own colour, on one line or two.
- **39 whole-body actions.** Sit on any seat, lie, crawl, fall and get up, climb, push, throw, punch, kick, dance, backflip, fly, cry, hug, carry and more, in `actions`. `until` holds one as long as needed.
- **Moods.** `mood` on an actor changes posture and walk: sad, happy, proud, angry, scared, tired, sneaky, drunk, zombie or hurt.
- **`hat`** on an actor lifts the hat off the head.
- **`xrust3d fluidez`** counts the kinds of framing and points at four shots in a row framed the same way.
- Presets `billetes`, `mascota`, `tablero` and `luz_suave`.
- **Fluid motion.** `"flow": 1` in a plan: bodies pass through their poses instead of stopping at each one, the head leads and the arms trail, nobody stands frozen, and jumps squash and stretch. Without it, plans look exactly as before.
- **Eleven gestures**: talk, point, startle, laugh, nod, deny, shrug, wave, jump, look_around and sigh.
- **Continuity across cuts.** The entries of one person share a `who`, and the gesture goes on after the cut.
- **`track`** on a shot: the camera goes along with an actor.
- **`xrust3d fluidez <episode>`** and `check_flow` in the MCP review rhythm and continuity before rendering. They also count new things per second and point at shots where nothing new happens.
- **Drawings inside the 3D world.** Props of kind `drawing`: crayon drawings and handwriting that draw themselves stroke by stroke, tremble like a flip book and can be rubbed out. 22 come with the engine; any SVG works.
- **`sketch`** on an actor or a prop turns it into a crayon drawing that keeps acting, and back into 3D.
- **`erase` and `flat`.** Rub a person or an object out from the feet up, or press a person into a sticker on the wall, and back.
- **Badges and game cards.** `marcador`, a clock or a count that stays on screen across cuts, and `mision`, the card that opens a chapter.
- **`sharp`** in a plan: a crisp picture, with short motion trails, hardly any lens blur and nothing left over from earlier frames.
- **`produce --tramo 300 450`** renders only those frames, to try a shot without making the whole video.
- **Seven looks for a shot** with `"style"`: notebook paper, comic, pixels, security screen, blueprint, ink and neon. They can come in halfway through the shot and leave the characters, or the world, in 3D.

- **Video editor in the MCP.** `read_edit` and `save_edit` create a project or change one clip, checking it before writing and keeping the previous version. `render_edit_board`, `render_edit_preview` and `inspect_media` return the pictures. `auto_edit` accepts `silence_db` and `min_silence`, and the previews `no_subs` and `no_graficos`. Relative paths are also looked for in the studio.
- **`edit.json` has a JSON schema** with every field, its default and its purpose: `xrust3d edit schema`, `edit_catalog` with `schema: true`, or `xrust3d://docs/edit-schema`.
- `edit validate` reports misspelled fields and unknown names, with the closest valid one, and accepts projects whose 3D scenes are not rendered yet.
- A sound file can be a clip: a voice-over that is heard and not seen.

### Changed

- `init` creates plans with `flow` on.
- `edit auto` keeps a copy of the project it is about to replace.

### Fixed (video editor)

- A clip with `speed` and `trim_start` showed the wrong moment of the video: at double speed it began up to 2 s late, out of step with its sound and captions.
- Looped music with `trim_start` fell silent that many seconds before the end.
- A transition after a gap brought back a clip that had already finished. The first clip of a track now really fades in.
- With `trim_end` and a shorter `duration`, the sound went on under the next clip.
- The storyboard, the preview and `vivo` rejected projects with 3D scenes even after rendering them.
- `pan` had no effect on sound files, and below a quarter speed the sound ran ahead of the picture.

## 0.41.0 (2026-12-26)

First published release. Windows program ready to run: download `xrust3d-v0.41.0-windows-x64.zip`, unzip it and open a terminal in that folder. It needs a GPU with DX12 or Vulkan, and [FFmpeg](https://ffmpeg.org) in `PATH` to write videos.

### Added

- **Ready-made effects.** Fifteen presets (fire, energy, thunder, storm, rain, snow, explosion, whirl, shake, night, clouds, sunset, sea of clouds, fog wall and counter) that a plan asks for by name: `"presets": [{"use": "trueno", "set": "Calle", "at": 60}]`. `xrust3d presets` lists them and [presets/README.md](https://github.com/iscobaq/xrust3d/blob/main/presets/README.md) explains how to add yours.
- **Personal folder.** `privado/` keeps your own presets and code; git ignores it.
- **Square Roblox-style body.** `"body": "bloque"`, with closed joints and an upright run. The white shirt outfit, the badge and the hair streaks are new too.
- **Natural materials.** Lawn with real blades, earth with pebbles, bark, leaves and thick wool.
- **Sky and air.** Clouds with volume, seas of clouds, and `fog_bank`, a wall of fog that hides what enters it.
- **MCP.** New `list_presets` tool, and the catalog now covers presets, bodies, outfits, materials, clouds and fog.
- **Works out of the box.** The engine has its own head and a set of simple faces, used when your studio has no `cast/*.glb` heads or no `faces` folder. Before, a fresh copy stopped with an error.

### Changed

- The MCP says which preset file is broken instead of returning an empty list.

### Fixed

- `init` (and `init_episode` in the MCP) created a plan with a set part that does not exist, so it could not be rendered.
- `info` and `qa` work from any folder, without a studio.

### Good to know

- `examples/ciudad_viva` and `examples/nino_luna_bosque` need `.glb` models that are not included. The other five examples run as they come.
