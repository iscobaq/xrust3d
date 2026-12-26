# Changelog

## Unreleased

### Added

- **Fluid motion.** `"flow": 1` in a plan: bodies pass through their poses instead of stopping at each one, the head leads and the arms trail, nobody stands frozen, and jumps squash and stretch. Without it, plans look exactly as before.
- **Eleven gestures**: talk, point, startle, laugh, nod, deny, shrug, wave, jump, look_around and sigh.
- **Continuity across cuts.** The entries of one person share a `who`, and the gesture goes on after the cut.
- **`track`** on a shot: the camera goes along with an actor.
- **`xrust3d fluidez <episode>`** and `check_flow` in the MCP review rhythm and continuity before rendering.

### Changed

- `init` creates plans with `flow` on.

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
