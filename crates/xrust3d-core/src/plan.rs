use crate::alive::{AccentSpec, Gaze, Hinge, Sway, Watch};
use crate::motion::{Mood, 
    check_hex, check_model_ref, resolve_track, validate_models, Action, Aura, Bob, Cape, Copies, Critter, Facing, Follow, Grow, Label, Lamp, LightKey, Models,
    Motes, Pattern, Physics, Puff, Rain, Shatter, SwarmMode, SwarmPhase, Target, Track, Trail, MAX_BODIES, MAX_COPIES,
};
use crate::drawing::{Drawing, ShotStyle};
use crate::time::{load_words, FrameRef, TimeResolver};
use anyhow::{bail, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// Permanently banned star-eye / gremlin faces per studio rules.
pub const BANNED_FACES: &[&str] = &["baam_excited_spark", "baam_feral_gremlin"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotCut {
    pub name: String,
    pub start: u32,
    pub end: u32,
}

/// Explicit interpolation curve between pose keyframes (`None` keeps adaptive default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EaseKind {
    Smooth,
    Snap,
    Bounce,
    Heavy,
    Linear,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActorPose {
    #[serde(default)]
    pub loc: Option<[f64; 3]>,
    #[serde(default)]
    pub yaw: Option<f64>,
    #[serde(default)]
    pub torso: Option<[f64; 3]>,
    #[serde(default)]
    pub head: Option<[f64; 3]>,
    #[serde(rename = "L", default)]
    pub arm_l: Option<[f64; 3]>,
    #[serde(rename = "R", default)]
    pub arm_r: Option<[f64; 3]>,
    /// Left wrist Euler rotation `[rx, ry, rz]` in degrees (orients left palm & hand-held props).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrist_l: Option<[f64; 3]>,
    /// Right wrist Euler rotation `[rx, ry, rz]` in degrees (orients right palm & hand-held props).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrist_r: Option<[f64; 3]>,
    #[serde(default)]
    pub legs: Option<[f64; 2]>,
    /// V39 Whole-body root pitch/roll `[pitch_x, roll_y]` in degrees (e.g., `[-90, 0]` to lie flat on back!).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_rot: Option<[f64; 2]>,
    /// V38 Head Look-At IK target in stage coordinates `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_at: Option<[f64; 3]>,
    /// V38 Left-Hand Reach IK target in stage coordinates `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_l_target: Option<[f64; 3]>,
    /// V38 Right-Hand Reach IK target in stage coordinates `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_r_target: Option<[f64; 3]>,
    /// Elbow flexion `[L, R]` in degrees, 0 = straight (needs `"rig": "articulated"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elbows: Option<[f64; 2]>,
    /// Knee flexion `[L, R]` in degrees, 0 = straight (needs `"rig": "articulated"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knees: Option<[f64; 2]>,
    /// Animated multiplier over the actor's `size`, measured from the soles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Explicit easing curve (`smooth | snap | bounce | heavy | linear`) for transitions into/out of this pose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ease: Option<EaseKind>,
}

/// Body construction of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rig {
    /// Classic one-piece arms and legs.
    #[default]
    R6,
    /// Same silhouette with elbows and knees.
    Articulated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorSpec {
    pub bone: String,
    #[serde(default)]
    pub offset: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorPropSpec {
    pub side: String,
    pub model: String,
    pub size: f64,
    #[serde(default)]
    pub offset: [f64; 3],
    #[serde(default)]
    pub rotation: [f64; 3],
    #[serde(default)]
    pub window: Option<[FrameRef; 2]>,
    #[serde(default)]
    pub catch: Option<(FrameRef, f64, u32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorSpec {
    pub name: String,
    pub kind: String,
    pub set: String,
    #[serde(default)]
    pub loc: [f64; 3],
    #[serde(default)]
    pub yaw: f64,
    #[serde(default = "default_one")]
    pub size: f64,
    #[serde(default)]
    pub window: Option<[FrameRef; 2]>,
    #[serde(default)]
    pub opts: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub anchors: HashMap<String, AnchorSpec>,
    #[serde(default)]
    pub faces: Vec<(FrameRef, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech: Option<crate::speech::Speech>,
    #[serde(default)]
    pub poses: Vec<(FrameRef, ActorPose)>,
    #[serde(default)]
    pub props: Vec<ActorPropSpec>,
    #[serde(default)]
    pub rig: Rig,
    #[serde(default)]
    pub actions: Vec<Action<FrameRef>>,
    /// The body and hands push physics objects.
    #[serde(default)]
    pub solid: bool,
    /// Fire or energy around the body.
    #[serde(default)]
    pub auras: Vec<Aura<FrameRef>>,
    /// Overrides the `flow` of the plan for this actor.
    #[serde(default)]
    pub flow: Option<f64>,
    /// Who this is. Entries that share it are one person, whose gesture carries over the cut.
    #[serde(default)]
    pub who: Option<String>,
    /// 0 = solid, 1 = a crayon drawing that walks among the rest; in between, the paint spreads.
    #[serde(default)]
    pub sketch: Track<FrameRef>,
    /// Rubbed out from the feet up: height over the floor of the set, in metres, already erased.
    #[serde(default)]
    pub erase: Track<FrameRef>,
    /// 0 = with volume, 1 = thin as a sticker, front to back: stuck to a wall, or stepping out of it.
    #[serde(default)]
    pub flat: Track<FrameRef>,
    /// Metres the hat is off the head: a fright makes it jump.
    #[serde(default)]
    pub hat: Track<FrameRef>,
    /// How they feel from each frame on: it changes the posture and the walk.
    #[serde(default)]
    pub mood: Vec<(FrameRef, Mood)>,
    /// Overrides the `alive` of the plan for this actor.
    #[serde(default)]
    pub alive: Option<f64>,
    /// Size of every gesture: 0.5 = contained, 1 = as written, 1.6 = cartoon.
    #[serde(default = "default_one")]
    pub energy: f64,
    /// Whom or what they look at from each frame on: an actor, a prop, `"camera"`, a point, or `null` = as they please.
    #[serde(default)]
    pub watch: Vec<(FrameRef, Option<Watch>)>,
}

fn default_one() -> f64 {
    1.0
}

fn default_fps() -> u32 {
    30
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraKeyRaw(pub FrameRef, pub [f64; 3], pub [f64; 3], pub f64, pub f64);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotSpec {
    pub name: String,
    pub set: String,
    #[serde(default)]
    pub transition: Option<String>,
    pub camera: Vec<CameraKeyRaw>,
    /// Handheld shake over time: 1 = running with the camera, 3 = earthquake.
    #[serde(default)]
    pub shake: Track<FrameRef>,
    /// Move the camera along with an actor.
    #[serde(default)]
    pub track: Option<CameraTrack>,
    /// The shot as a drawing, a comic, pixels…
    #[serde(default)]
    pub style: Option<ShotStyle<FrameRef>>,
    /// Cross-section cutaway plane `[nx, ny, nz, d]` in set-local coords; discards non-actor world where `dot(p, n) > d`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutaway: Option<[f64; 4]>,
    /// Optional per-shot background-only bokeh blur (`0..1`), keeping focused actors crisp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_blur: Option<f64>,
}

/// `{"actor": "Isco1", "amount": 0.8, "lag": 5}`: the camera travels `amount` of what the actor
/// travels since the cut, `lag` frames late.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraTrack {
    pub actor: String,
    #[serde(default = "track_amount")]
    pub amount: f64,
    #[serde(default = "track_lag")]
    pub lag: f64,
}

fn track_amount() -> f64 {
    0.85
}

fn track_lag() -> f64 {
    5.0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StagePropPose {
    #[serde(default)]
    pub loc: Option<[f64; 3]>,
    #[serde(default)]
    pub rot: Option<[f64; 3]>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ease: Option<EaseKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagePropSpec {
    pub name: String,
    pub kind: String,
    pub set: String,
    #[serde(default)]
    pub loc: [f64; 3],
    #[serde(default)]
    pub rot: [f64; 3],
    #[serde(default = "default_one")]
    pub scale: f64,
    #[serde(default)]
    pub window: Option<[FrameRef; 2]>,
    #[serde(default)]
    pub opts: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub anchors: HashMap<String, [f64; 3]>,
    #[serde(default)]
    pub poses: Vec<(FrameRef, StagePropPose)>,
    #[serde(default)]
    pub grow: Option<Grow<FrameRef>>,
    #[serde(default)]
    pub vanish: Option<Grow<FrameRef>>,
    #[serde(default)]
    pub copies: Option<Copies>,
    #[serde(default)]
    pub swarm: Vec<SwarmPhase<FrameRef>>,
    #[serde(default)]
    pub physics: Option<Physics<FrameRef>>,
    #[serde(default)]
    pub shatter: Option<Shatter<FrameRef>>,
    #[serde(default)]
    pub bob: Option<Bob>,
    #[serde(default)]
    pub follow: Option<Follow>,
    /// Colour the whole object is multiplied by, over time.
    #[serde(default)]
    pub tint: Vec<(FrameRef, String)>,
    /// Light the object gives off in its own colour, over time.
    #[serde(default)]
    pub glow: Track<FrameRef>,
    #[serde(default)]
    pub rain: Option<Rain<FrameRef>>,
    #[serde(default)]
    pub label: Option<Label<FrameRef>>,
    /// A small animal, for a prop of kind `critter`.
    #[serde(default)]
    pub critter: Option<Critter<FrameRef>>,
    /// How much its `sheet` parts give way to the air as it moves: `0` stiff, `1` a banknote.
    #[serde(default)]
    pub flex: f64,
    /// A hand-made drawing, for a prop of kind `drawing`.
    #[serde(default)]
    pub drawing: Option<Drawing<FrameRef>>,
    /// Like the `sketch` of an actor.
    #[serde(default)]
    pub sketch: Track<FrameRef>,
    /// Like the `erase` of an actor.
    #[serde(default)]
    pub erase: Track<FrameRef>,
    #[serde(default)]
    pub lamp: Option<Lamp>,
    /// A door, a window or a lid that turns about its edge.
    #[serde(default)]
    pub hinge: Option<Hinge<FrameRef>>,
    /// Given way to the wind.
    #[serde(default)]
    pub sway: Option<Sway>,
    /// Degrees per second about its own X, Y and Z: a fan, a wheel, the hand of a clock.
    #[serde(default)]
    pub spin: Option<[f64; 3]>,
    /// A drawn accent, for a prop of kind `accent`.
    #[serde(default)]
    pub accent: Option<AccentSpec<FrameRef>>,
    /// Stylized 3D smoke/dust puffs, for a prop of kind `puff`.
    #[serde(default)]
    pub puff: Option<Puff<FrameRef>>,
    /// Glowing 3D motion trail ribbon, for a prop of kind `trail`.
    #[serde(default)]
    pub trail: Option<Trail<FrameRef>>,
    /// Flowing 3D cloth cape attached to an actor, for a prop of kind `cape`.
    #[serde(default)]
    pub cape: Option<Cape>,
    /// Floating ambient 3D dust/sparks/petals, for a prop of kind `motes`.
    #[serde(default)]
    pub motes: Option<Motes<FrameRef>>,
}

/// The finish is independent of stage lighting, material and authored drawing styles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Finish {
    #[default]
    Clean,
    Cinema,
    Original,
    Master,
    Isco,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSpec {
    /// Optional editor hint. The compiler never fetches a schema.
    #[serde(default, rename = "$schema", skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<u32>,
    pub source: String,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub portrait: bool,
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// Optional delivery cadence. Keys and caption times remain in authoring frames.
    #[serde(default)]
    pub output_fps: Option<u32>,
    pub end: FrameRef,
    #[serde(default)]
    pub exposure: Option<f64>,
    #[serde(default)]
    pub sky_color: Option<String>,
    #[serde(default)]
    pub sky_strength: Option<f64>,
    #[serde(default)]
    pub finish: Finish,
    /// Reduce the strength of explicitly enabled temporal and lens effects.
    #[serde(default)]
    pub sharp: f64,
    #[serde(default)]
    pub motion_blur: Option<bool>,
    /// Fluid acting: bodies pass through their poses without stopping, with anticipation, weight and
    /// follow-through, and gestures continue over the cuts. 0 = stop at every pose, 1 = natural.
    #[serde(default)]
    pub flow: f64,
    /// Life nobody keys: blinking, eyes that follow whoever acts, small habits while waiting. 0 = none, 1 = natural.
    #[serde(default)]
    pub alive: f64,
    /// Lighting and geometry are independent of the final image finish.
    #[serde(default = "default_true")]
    pub gi: bool,
    #[serde(default)]
    pub bake: bool,
    #[serde(default = "default_true")]
    pub volumetrics: bool,
    #[serde(default)]
    pub taa: Option<bool>,
    #[serde(default = "default_true")]
    pub ssr: bool,
    #[serde(default = "default_true")]
    pub secondary_physics: bool,
    #[serde(default = "default_true")]
    pub ik: bool,
    pub sets: HashMap<String, Vec<String>>,
    /// Objects described as data: `{"moneda": [{"shape": "cylinder", ...}]}`, used as `model:moneda`.
    #[serde(default)]
    pub models: Models,
    #[serde(default)]
    pub actors: Vec<ActorSpec>,
    #[serde(default)]
    pub stage_props: Vec<StagePropSpec>,
    #[serde(default)]
    pub bursts: Vec<(String, [f64; 3], FrameRef)>,
    /// Light of each set over time: `{"Plaza": [[frame, {"sky": "...", "storm": 1}], ...]}`.
    #[serde(default)]
    pub lights: HashMap<String, Vec<(FrameRef, LightKey)>>,
    pub shots: Vec<ShotSpec>,
    /// Folders where drawings are looked for: that of the plan and that of the studio.
    #[serde(skip)]
    pub folders: Vec<std::path::PathBuf>,
}

// ---------- Resolved Scene Intermediate Representation (SceneIR) ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedProp {
    pub side: String,
    pub model: String,
    pub size: f64,
    pub offset: [f64; 3],
    pub rotation: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[u32; 2]>,
    pub catch: Option<(u32, f64, u32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedActor {
    #[serde(default = "default_fps")]
    pub fps: u32,
    pub name: String,
    pub kind: String,
    pub set: String,
    pub loc: [f64; 3],
    pub yaw: f64,
    pub size: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub opts: HashMap<String, serde_json::Value>,
    pub anchors: HashMap<String, AnchorSpec>,
    pub faces: Vec<(u32, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech: Option<crate::speech::Speech>,
    pub poses: Vec<(u32, ActorPose)>,
    pub props: Vec<ResolvedProp>,
    #[serde(default)]
    pub rig: Rig,
    #[serde(default)]
    pub actions: Vec<Action<u32>>,
    #[serde(default)]
    pub solid: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auras: Vec<Aura<u32>>,
    #[serde(default)]
    pub flow: f64,
    #[serde(default)]
    pub who: String,
    /// Upper-body pose this person had when the previous shot ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carry: Option<ActorPose>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sketch: Track<u32>,
    pub flat: Track<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hat: Track<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub erase: Track<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mood: Vec<(u32, Mood)>,
    #[serde(default, skip_serializing_if = "crate::motion::is_zero")]
    pub alive: f64,
    #[serde(default = "default_one", skip_serializing_if = "crate::alive::is_one")]
    pub energy: f64,
    /// Where they look, ten times a second.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gaze: Gaze,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedCameraKey {
    pub frame: u32,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub lens_mm: f64,
    pub roll_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedShot {
    /// Only the legacy cinema finish adds unkeyed handheld movement.
    #[serde(default)]
    pub camera_drift: bool,
    #[serde(default = "default_fps")]
    pub fps: u32,
    pub name: String,
    pub set: String,
    pub start: u32,
    pub end: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    pub camera: Vec<ResolvedCameraKey>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shake: Track<u32>,
    /// Lens and roll glide through their keys.
    #[serde(default)]
    pub flow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<ShotStyle<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutaway: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_blur: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedStage {
    pub name: String,
    pub origin: [f64; 3],
    pub components: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedStageProp {
    pub name: String,
    pub kind: String,
    pub set: String,
    pub loc: [f64; 3],
    pub rot: [f64; 3],
    pub scale: f64,
    /// Glides through its keys.
    #[serde(default)]
    pub flow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub opts: HashMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub anchors: HashMap<String, [f64; 3]>,
    pub poses: Vec<(u32, StagePropPose)>,
    #[serde(default)]
    pub grow: Option<Grow<u32>>,
    #[serde(default)]
    pub vanish: Option<Grow<u32>>,
    #[serde(default)]
    pub copies: Option<Copies>,
    #[serde(default)]
    pub swarm: Vec<SwarmPhase<u32>>,
    #[serde(default)]
    pub physics: Option<Physics<u32>>,
    #[serde(default)]
    pub shatter: Option<Shatter<u32>>,
    #[serde(default)]
    pub bob: Option<Bob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<Follow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tint: Vec<(u32, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub glow: Track<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rain: Option<Rain<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<Label<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critter: Option<Critter<u32>>,
    #[serde(default, skip_serializing_if = "crate::motion::is_zero")]
    pub flex: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drawing: Option<Drawing<u32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub erase: Track<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sketch: Track<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lamp: Option<Lamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hinge: Option<Hinge<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sway: Option<Sway>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent: Option<AccentSpec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puff: Option<Puff<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trail: Option<Trail<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cape: Option<Cape>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motes: Option<Motes<u32>>,
}

impl ResolvedActor {
    /// Name of the person, whatever the appearance is called.
    pub fn who_or_name(&self) -> &str {
        if self.who.is_empty() { &self.name } else { &self.who }
    }
}

impl ResolvedStageProp {
    /// A plain prop driven only by keyframes.
    pub fn simple(name: &str, kind: &str, set: &str) -> Self {
        Self {
            flow: false,
            name: name.into(),
            kind: kind.into(),
            set: set.into(),
            loc: [0.0; 3],
            rot: [0.0; 3],
            scale: 1.0,
            window: None,
            opts: HashMap::new(),
            anchors: HashMap::new(),
            poses: Vec::new(),
            grow: None,
            vanish: None,
            copies: None,
            swarm: Vec::new(),
            physics: None,
            shatter: None,
            bob: None,
            follow: None,
            tint: Vec::new(),
            glow: Vec::new(),
            rain: None,
            label: None,
            critter: None,
            flex: 0.0,
            drawing: None,
            sketch: Vec::new(),
            erase: Vec::new(),
            lamp: None,
            hinge: None,
            sway: None,
            spin: None,
            accent: None,
            puff: None,
            trail: None,
            cape: None,
            motes: None,
        }
    }

    /// True when this prop generates per-subframe dynamic 3D VFX meshes (`puff`, `trail`, `cape`, `motes`).
    pub fn is_vfx(&self) -> bool {
        self.puff.is_some() || self.trail.is_some() || self.cape.is_some() || self.motes.is_some()
    }

    /// Uses any procedural motion beyond plain keyframes.
    pub fn is_procedural(&self) -> bool {
        self.grow.is_some()
            || self.vanish.is_some()
            || self.copies.is_some()
            || !self.swarm.is_empty()
            || self.physics.is_some()
            || self.shatter.is_some()
            || self.bob.is_some()
            || self.follow.is_some()
            || self.rain.is_some()
            || self.label.is_some()
            || self.critter.is_some()
            || self.flex > 0.0
            || self.drawing.is_some()
            || self.hinge.is_some()
            || self.sway.is_some()
            || self.spin.is_some()
            || self.accent.is_some()
    }
}

/// Zero-ambiguity compiled scene spec passed directly to the native Rust 3D GPU engine (or Blender bridge).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneIr {
    pub source: String,
    pub output: String,
    pub portrait: bool,
    pub fps: u32,
    #[serde(default)]
    pub output_fps: Option<u32>,
    pub end: u32,
    pub exposure: f64,
    pub sky_color: String,
    pub sky_strength: f64,
    #[serde(default)]
    pub finish: Finish,
    #[serde(default)]
    pub sharp: f64,
    #[serde(default)]
    pub motion_blur: bool,
    #[serde(default = "default_true")]
    pub gi: bool,
    #[serde(default)]
    pub bake: bool,
    #[serde(default = "default_true")]
    pub volumetrics: bool,
    #[serde(default)]
    pub taa: bool,
    #[serde(default = "default_true")]
    pub ssr: bool,
    #[serde(default = "default_true")]
    pub secondary_physics: bool,
    #[serde(default = "default_true")]
    pub ik: bool,
    #[serde(default)]
    pub models: Models,
    pub stages: Vec<ResolvedStage>,
    pub actors: Vec<ResolvedActor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stage_props: Vec<ResolvedStageProp>,
    pub bursts: Vec<(String, [f64; 3], u32)>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub lights: HashMap<String, Vec<(u32, LightKey)>>,
    pub shots: Vec<ResolvedShot>,
}

/// Half-open interval on the authoring clock, with a matching delivery clock.
#[derive(Debug, Clone, Copy)]
pub struct RenderWindow {
    pub first: u32,
    pub last: u32,
    pub rate: u32,
}

impl SceneIr {
    pub fn render_window(&self, only: Option<[u32; 2]>) -> Result<RenderWindow> {
        let [first, last] = only.unwrap_or([0, self.end]);
        if first >= last || last > self.end {
            bail!("Tramo inválido [{first}, {last}): se requiere 0 <= inicio < fin <= {}", self.end);
        }
        let rate = self.output_fps.unwrap_or(self.fps) / self.fps;
        Ok(RenderWindow { first, last, rate })
    }

    pub fn cuts(&self) -> Vec<ShotCut> {
        self.shots.iter().map(|s| ShotCut { name: s.name.clone(), start: s.start, end: s.end }).collect()
    }
}

impl RenderWindow {
    pub fn output_cuts(&self, cuts: &[ShotCut]) -> Vec<ShotCut> {
        cuts.iter().filter_map(|c| {
            let start = c.start.max(self.first);
            let end = c.end.min(self.last);
            (start < end).then(|| ShotCut {
                name: c.name.clone(),
                start: (start - self.first) * self.rate,
                end: (end - self.first) * self.rate,
            })
        }).collect()
    }
}

fn valid_slug(s: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap());
    re.is_match(s)
}

fn sketch_track(r: &TimeResolver, t: &Track<FrameRef>, who: &str, field: &str) -> Result<Track<u32>> {
    if t.iter().any(|(_, v)| !(0.0..=1.0).contains(v)) {
        bail!("'{who}': `{field}` va de 0 a 1");
    }
    resolve_track(r, t)
}

pub fn compile_plan(plan_path: &Path, episodes_root: &Path) -> Result<SceneIr> {
    compile_project(plan_path, episodes_root).map(|(ir, _)| ir)
}

/// Keep word anchors, captions and graphics on the same timeline. A self-contained
/// plan takes precedence over an unrelated episode with the same name.
pub fn compile_project(plan_path: &Path, episodes_root: &Path) -> Result<(SceneIr, std::path::PathBuf)> {
    let raw = crate::paths::read_text_utf8_bom(plan_path)?;
    compile_project_text(&raw, plan_path, episodes_root)
}

/// Validate exactly the candidate bytes an editor is about to save.
pub fn compile_project_text(raw: &str, plan_path: &Path, episodes_root: &Path) -> Result<(SceneIr, std::path::PathBuf)> {
    let mut value: serde_json::Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .map_err(|e| anyhow::anyhow!("JSON inválido en {}: {e}", plan_path.display()))?;
    if value.get("presets").is_some() {
        value = crate::presets::expand(value, &crate::presets::folders(plan_path))?;
    }
    let mut spec: PlanSpec = serde_json::from_value(value)
        .map_err(|e| anyhow::anyhow!("Plan inválido en {}: {e}", plan_path.display()))?;
    let stem = plan_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("episodio");
    if !valid_slug(&spec.source) {
        bail!("Nombre de fuente inválido: '{}'", spec.source);
    }
    let local = plan_path.parent().unwrap_or_else(|| Path::new("."));
    let source_dir = if ["words.json", "three_props.json", "ayudas.json"].iter().any(|name| local.join(name).is_file()) {
        local.to_path_buf()
    } else {
        episodes_root.join(&spec.source)
    };
    let raw_words = load_words(&source_dir)?;
    spec.folders = plan_path.parent().into_iter().chain(episodes_root.parent()).map(Path::to_path_buf).collect();
    Ok((compile_plan_spec(&spec, stem, &raw_words)?, source_dir))
}

pub fn compile_plan_spec(
    spec: &PlanSpec,
    default_stem: &str,
    raw_words: &[crate::time::RawWordTiming],
) -> Result<SceneIr> {
    if let Some(version) = spec.schema_version.filter(|v| *v != 1) {
        bail!("schema_version {version} no es compatible. Esta versión del motor admite 1");
    }
    let output = spec
        .output
        .clone()
        .unwrap_or_else(|| format!("{default_stem}_vnext"));
    if !valid_slug(&spec.source) || !valid_slug(&output) {
        bail!(
            "Nombres de episodio/salida deben ser alfanuméricos sin espacios: '{}' / '{}'",
            spec.source,
            output
        );
    }

    let resolver = TimeResolver::new(raw_words, &[]);
    let end_i = resolver.resolve(&spec.end)?;
    let delivery = spec.output_fps.unwrap_or(spec.fps);
    if spec.fps == 0 || delivery == 0 || delivery % spec.fps != 0 || delivery > 240
        || end_i > (u32::MAX / (delivery / spec.fps)) as i64
    {
        bail!("output_fps debe ser múltiplo de fps, positivo y como máximo 240");
    }
    if end_i <= 0 {
        bail!("Duración de plan inválida: {end_i}");
    }
    let end = end_i as u32;

    if spec.shots.is_empty() {
        bail!("El plan necesita al menos un plano en `shots`");
    }

    // Deterministic stage layout spaced 100m apart along +X so lighting never bleeds
    let mut set_names: Vec<&String> = spec.sets.keys().collect();
    set_names.sort();
    let stages: Vec<ResolvedStage> = set_names
        .iter()
        .enumerate()
        .map(|(idx, name)| ResolvedStage {
            name: (*name).clone(),
            origin: [(idx as f64) * 100.0, 0.0, 0.0],
            components: spec.sets[*name].clone(),
        })
        .collect();

    // Resolve shots and enforce strict contiguity 0..end
    let mut raw_shots = Vec::with_capacity(spec.shots.len());
    for shot in &spec.shots {
        if !spec.sets.contains_key(&shot.set) {
            bail!(
                "Escenario desconocido '{}' en plano '{}'",
                shot.set,
                shot.name
            );
        }
        if shot.camera.len() < 2 {
            bail!(
                "El plano '{}' necesita al menos 2 claves de cámara",
                shot.name
            );
        }
        let mut keys = Vec::with_capacity(shot.camera.len());
        for CameraKeyRaw(fref, eye, target, lens, roll) in &shot.camera {
            let fi = resolver.resolve(fref)?;
            if fi < 0 || fi >= end as i64 {
                bail!("Clave de cámara fuera de rango ({fi}) en '{}'", shot.name);
            }
            keys.push(ResolvedCameraKey {
                frame: fi as u32,
                eye: *eye,
                target: *target,
                lens_mm: *lens,
                roll_deg: *roll,
            });
        }
        if keys.windows(2).any(|w| w[0].frame >= w[1].frame) {
            bail!("Claves de cámara no crecientes en '{}'", shot.name);
        }
        raw_shots.push((shot.name.clone(), shot.set.clone(), shot.transition.clone(), keys, resolve_track(&resolver, &shot.shake)?));
    }

    if raw_shots[0].3[0].frame != 0 {
        bail!("El primer plano debe iniciar exactamente en el fotograma 0");
    }

    let finish = match std::env::var("XRUST3D_PROFILE").as_deref() {
        Ok("isco") => Finish::Isco,
        Ok("original") => Finish::Original,
        Ok("master") => Finish::Master,
        Ok("clean") => Finish::Clean,
        Ok("cinema") if !crate::clean_output() => Finish::Cinema,
        _ if crate::clean_output() => Finish::Clean,
        _ => spec.finish,
    };
    let clean = crate::clean_output() || matches!(finish, Finish::Original | Finish::Master | Finish::Isco);
    let cinema = finish == Finish::Cinema;
    let mut shots = Vec::with_capacity(raw_shots.len());
    for i in 0..raw_shots.len() {
        let (ref name, ref set, ref transition, ref keys, ref shake) = raw_shots[i];
        let start = keys[0].frame;
        let stop = if i + 1 == raw_shots.len() {
            end
        } else {
            raw_shots[i + 1].3[0].frame
        };
        if stop <= start || keys.last().unwrap().frame != stop - 1 {
            bail!(
                "La cámara de '{}' debe terminar exactamente en el cuadro {} (actual {})",
                name,
                stop.saturating_sub(1),
                keys.last().unwrap().frame
            );
        }
        shots.push(ResolvedShot {
            camera_drift: cinema,
            fps: spec.fps,
            name: name.clone(),
            set: set.clone(),
            start,
            end: stop,
            transition: transition.clone(),
            camera: keys.clone(),
            shake: shake.clone(),
            flow: spec.flow > 0.0,
            style: spec.shots[i].style.as_ref().map(|s| s.resolve(&resolver, name)).transpose()?,
            cutaway: spec.shots[i].cutaway,
            bg_blur: spec.shots[i].bg_blur,
        });
    }

    validate_models(&spec.models)?;
    for (set, comps) in &spec.sets {
        for c in comps {
            check_model_ref(&spec.models, c, set)?;
        }
    }

    // Resolve actors and enforce studio guardrails (zero star-eyes!)
    let mut actors = Vec::with_capacity(spec.actors.len());
    let mut watch = Vec::with_capacity(spec.actors.len());
    for a in &spec.actors {
        if !spec.sets.contains_key(&a.set) {
            bail!("Actor '{}' apunta a set desconocido '{}'", a.name, a.set);
        }
        let mut faces = Vec::with_capacity(a.faces.len());
        for (fref, face_name) in &a.faces {
            if BANNED_FACES.contains(&face_name.as_str()) {
                bail!(
                    "Expresión prohibida por reglas del estudio en '{}': '{face_name}'",
                    a.name
                );
            }
            let f = resolver.resolve(fref)?.max(0) as u32;
            faces.push((f, face_name.clone()));
        }
        faces.sort_by_key(|(f, _)| *f);

        let mut poses = Vec::with_capacity(a.poses.len());
        for (fref, pose) in &a.poses {
            let f = resolver.resolve(fref)?.max(0) as u32;
            if a.rig == Rig::R6 && (pose.elbows.is_some() || pose.knees.is_some()) {
                bail!("'{}' usa `elbows`/`knees`: añade \"rig\": \"articulated\"", a.name);
            }
            if pose.scale.is_some_and(|s| !(s > 0.0)) {
                bail!("'{}' tiene `scale` cero o negativa en f{f}", a.name);
            }
            poses.push((f, pose.clone()));
        }
        poses.sort_by_key(|(f, _)| *f);
        if a.rig == Rig::R6 && !a.actions.is_empty() {
            bail!("'{}' usa `actions`: añade \"rig\": \"articulated\"", a.name);
        }
        let flow = a.flow.unwrap_or(spec.flow);
        if !(0.0..=2.0).contains(&flow) {
            bail!("'{}': `flow` va de 0 a 2", a.name);
        }
        if flow == 0.0 && a.actions.iter().any(|x| x.kind.is_gesture()) {
            bail!("'{}' usa gestos en `actions`: añade \"flow\": 1 al plan", a.name);
        }
        if !a.mood.is_empty() && (flow == 0.0 || a.rig == Rig::R6) {
            bail!("'{}' usa `mood`: añade \"rig\": \"articulated\" al actor y \"flow\": 1 al plan", a.name);
        }
        let alive = a.alive.unwrap_or(spec.alive);
        if !(0.0..=2.0).contains(&alive) || !(0.3..=2.0).contains(&a.energy) {
            bail!("'{}': `alive` va de 0 a 2 y `energy` de 0.3 a 2", a.name);
        }
        if flow == 0.0 && (alive > 0.0 || !a.watch.is_empty() || a.energy != 1.0) {
            bail!("'{}' usa `alive`, `watch` o `energy`: añade \"flow\": 1 al plan", a.name);
        }
        if alive == 0.0 && !a.watch.is_empty() {
            bail!("'{}' usa `watch`: añade \"alive\": 1 al plan", a.name);
        }
        let mut looks = a.watch.iter().map(|(f, w)| Ok((resolver.resolve(f)?.max(0) as u32, w.clone()))).collect::<Result<Vec<_>>>()?;
        looks.sort_by_key(|w| w.0);
        watch.push(looks);
        let mut mood = a.mood.iter().map(|(f, m)| Ok((resolver.resolve(f)?.max(0) as u32, *m))).collect::<Result<Vec<_>>>()?;
        mood.sort_by_key(|m| m.0);
        let actions = a
            .actions
            .iter()
            .map(|x| x.resolve(&resolver, &a.name))
            .collect::<Result<Vec<_>>>()?;

        let mut props = Vec::with_capacity(a.props.len());
        for pr in &a.props {
            check_model_ref(&spec.models, &pr.model, &a.name)?;
            if pr.side != "L" && pr.side != "R" {
                bail!("Prop '{}' en '{}' debe usar side 'L' o 'R'", pr.model, a.name);
            }
            let catch = if let Some((cref, h, dt)) = &pr.catch {
                let cf = resolver.resolve(cref)?;
                if cf < 0 {
                    bail!("Catch negativo en prop '{}' de '{}'", pr.model, a.name);
                }
                Some((cf as u32, *h, *dt))
            } else {
                None
            };
            let pwin = if let Some([ref wa, ref wb]) = pr.window {
                let a_f = resolver.resolve(wa)?.max(0) as u32;
                let b_f = resolver.resolve(wb)?.max(0) as u32;
                if b_f <= a_f {
                    bail!("Ventana inválida en prop '{}' de '{}': [{a_f}, {b_f}]", pr.model, a.name);
                }
                Some([a_f, b_f])
            } else {
                None
            };
            props.push(ResolvedProp {
                side: pr.side.clone(),
                model: pr.model.clone(),
                size: pr.size,
                offset: pr.offset,
                rotation: pr.rotation,
                window: pwin,
                catch,
            });
        }

        let window = if let Some([ref wa, ref wb]) = a.window {
            let a_f = resolver.resolve(wa)?.max(0) as u32;
            let b_f = resolver.resolve(wb)?.max(0) as u32;
            if b_f <= a_f {
                bail!("Ventana de visibilidad inválida en '{}': [{a_f}, {b_f}]", a.name);
            }
            Some([a_f, b_f])
        } else {
            None
        };

        let mut speech=a.speech.clone();
        if let Some(voice)=&mut speech {voice.resolve(&a.name,spec.fps,end)?;}
        actors.push(ResolvedActor {
            speech,
            fps: spec.fps,
            name: a.name.clone(),
            kind: a.kind.clone(),
            set: a.set.clone(),
            loc: a.loc,
            yaw: a.yaw,
            size: a.size,
            window,
            opts: a.opts.clone(),
            anchors: a.anchors.clone(),
            faces,
            poses,
            props,
            rig: a.rig,
            actions,
            solid: a.solid,
            auras: a.auras.iter().map(|x| x.resolve(&resolver, &a.name)).collect::<Result<_>>()?,
            flow,
            who: a.who.clone().unwrap_or_else(|| a.name.clone()),
            carry: None,
            sketch: sketch_track(&resolver, &a.sketch, &a.name, "sketch")?,
            erase: resolve_track(&resolver, &a.erase)?,
            flat: sketch_track(&resolver, &a.flat, &a.name, "flat")?,
            hat: resolve_track(&resolver, &a.hat)?,
            mood,
            alive,
            energy: a.energy,
            gaze: Vec::new(),
        });
    }
    crate::flow::carry_over_cuts(&mut actors);
    for (shot, s) in shots.iter_mut().zip(&spec.shots) {
        if let Some(t) = &s.track {
            crate::flow::track_camera(shot, t, &actors)?;
        }
    }

    let actor_names: Vec<String> = actors.iter().map(|a: &ResolvedActor| a.name.clone()).collect();
    let folders: Vec<&Path> = spec.folders.iter().map(|f| f.as_path()).collect();
    let mut stage_props = Vec::with_capacity(spec.stage_props.len());
    for sp in &spec.stage_props {
        if !spec.sets.contains_key(&sp.set) {
            bail!("StageProp '{}' apunta a set desconocido '{}'", sp.name, sp.set);
        }
        check_model_ref(&spec.models, &sp.kind, &sp.name)?;
        if let Some(c) = &sp.copies {
            if c.count == 0 || c.count > MAX_COPIES {
                bail!("'{}': copies.count debe estar entre 1 y {MAX_COPIES}", sp.name);
            }
            if sp.physics.is_some() && c.count > MAX_BODIES {
                bail!("'{}': con `physics` caben {MAX_BODIES} copias como mucho", sp.name);
            }
        }
        if [!sp.swarm.is_empty(), sp.physics.is_some(), sp.shatter.is_some()].iter().filter(|x| **x).count() > 1 {
            bail!("'{}': usa solo uno de `swarm`, `physics` o `shatter`", sp.name);
        }
        if sp.shatter.is_some() && sp.copies.is_some() {
            bail!("'{}': `shatter` no admite `copies`", sp.name);
        }
        let mut swarm = sp
            .swarm
            .iter()
            .map(|p| p.resolve(&resolver, &actor_names, &sp.name))
            .collect::<Result<Vec<_>>>()?;
        swarm.sort_by_key(|p| p.at);
        if swarm.windows(2).any(|w| w[0].at + w[0].frames > w[1].at) {
            bail!("'{}': las fases de `swarm` se solapan", sp.name);
        }
        if let Some(f) = &sp.follow {
            f.check(&actor_names, &sp.name)?;
            if sp.physics.is_some() || sp.shatter.is_some() || !sp.swarm.is_empty() {
                bail!("'{}': `follow` no admite `physics`, `shatter` ni `swarm`", sp.name);
            }
        }
        if (sp.kind == "rain") != sp.rain.is_some() {
            bail!("'{}': `rain` y \"kind\": \"rain\" van siempre juntos", sp.name);
        }
        if (sp.kind == "label") != sp.label.is_some() {
            bail!("'{}': `label` y \"kind\": \"label\" van siempre juntos", sp.name);
        }
        if sp.label.is_some() && (sp.copies.is_some() || sp.physics.is_some() || sp.shatter.is_some() || !sp.swarm.is_empty()) {
            bail!("'{}': un letrero no admite `copies`, `physics`, `shatter` ni `swarm`", sp.name);
        }
        if (sp.kind == "critter") != sp.critter.is_some() {
            bail!("'{}': `critter` y \"kind\": \"critter\" van siempre juntos", sp.name);
        }
        if sp.critter.is_some() && (sp.copies.is_some() || sp.physics.is_some() || sp.shatter.is_some() || !sp.swarm.is_empty()) {
            bail!("'{}': un animal no admite `copies`, `physics`, `shatter` ni `swarm`", sp.name);
        }
        if !(0.0..=3.0).contains(&sp.flex) {
            bail!("'{}': `flex` va de 0 a 3", sp.name);
        }
        if (sp.kind == "drawing") != sp.drawing.is_some() {
            bail!("'{}': `drawing` y \"kind\": \"drawing\" van siempre juntos", sp.name);
        }
        if sp.drawing.is_some() && (sp.copies.is_some() || sp.physics.is_some() || sp.shatter.is_some() || !sp.swarm.is_empty()) {
            bail!("'{}': un dibujo no admite `copies`, `physics`, `shatter` ni `swarm`", sp.name);
        }
        if let Some(l) = &sp.lamp {
            l.check(&sp.name)?;
        }
        if (sp.kind == "accent") != sp.accent.is_some() {
            bail!("'{}': `accent` y \"kind\": \"accent\" van siempre juntos", sp.name);
        }
        if (sp.kind == "puff") != sp.puff.is_some() {
            bail!("'{}': `puff` y \"kind\": \"puff\" van siempre juntos", sp.name);
        }
        if (sp.kind == "trail") != sp.trail.is_some() {
            bail!("'{}': `trail` y \"kind\": \"trail\" van siempre juntos", sp.name);
        }
        if (sp.kind == "cape") != sp.cape.is_some() {
            bail!("'{}': `cape` y \"kind\": \"cape\" van siempre juntos", sp.name);
        }
        if (sp.kind == "motes") != sp.motes.is_some() {
            bail!("'{}': `motes` y \"kind\": \"motes\" van siempre juntos", sp.name);
        }
        if let Some(c) = &sp.cape {
            c.check(&actor_names, &sp.name)?;
        }
        if (sp.accent.is_some() || sp.hinge.is_some() || sp.puff.is_some() || sp.trail.is_some() || sp.cape.is_some() || sp.motes.is_some())
            && (sp.copies.is_some() || sp.physics.is_some() || sp.shatter.is_some() || !sp.swarm.is_empty())
        {
            bail!("'{}': una puerta, acento o efecto VFX no admiten `copies`, `physics`, `shatter` ni `swarm`", sp.name);
        }
        if sp.sway.as_ref().and_then(|s| s.pendulum).is_some_and(|len| !(0.05..=30.0).contains(&len)) {
            bail!("'{}': sway.pendulum debe medir entre 0.05 y 30 metros", sp.name);
        }
        if sp.sway.as_ref().is_some_and(|s| !(0.0..=6.0).contains(&s.amount) || s.period < 0.2) || (sp.sway.is_some() && (sp.physics.is_some() || sp.shatter.is_some() || sp.flex > 0.0)) {
            bail!("'{}': en `sway`, `amount` va de 0 a 6 y `period` es al menos 0.2; no se junta con `physics`, `shatter` ni `flex`", sp.name);
        }
        let mut tint = Vec::with_capacity(sp.tint.len());
        for (fref, hex) in &sp.tint {
            check_hex(hex, &sp.name)?;
            tint.push((resolver.resolve(fref)?.max(0) as u32, hex.clone()));
        }
        tint.sort_by_key(|(f, _)| *f);
        let mut poses = Vec::with_capacity(sp.poses.len());
        for (fref, pose) in &sp.poses {
            let f = resolver.resolve(fref)?.max(0) as u32;
            poses.push((f, pose.clone()));
        }
        poses.sort_by_key(|(f, _)| *f);
        let window = if let Some([ref wa, ref wb]) = sp.window {
            let a_f = resolver.resolve(wa)?.max(0) as u32;
            let b_f = resolver.resolve(wb)?.max(0) as u32;
            if b_f <= a_f {
                bail!("Ventana inválida en stage_prop '{}': [{a_f}, {b_f}]", sp.name);
            }
            Some([a_f, b_f])
        } else {
            None
        };
        let accent = sp.accent.as_ref().map(|a| a.resolve(&resolver, &sp.name)).transpose()?;
        let window = window.or(accent.as_ref().map(|a| [a.at, a.at + a.lasts(spec.fps)]));
        stage_props.push(ResolvedStageProp {
            name: sp.name.clone(),
            kind: sp.kind.clone(),
            set: sp.set.clone(),
            loc: sp.loc,
            rot: sp.rot,
            scale: sp.scale,
            flow: spec.flow > 0.0,
            window,
            opts: sp.opts.clone(),
            anchors: sp.anchors.clone(),
            poses,
            grow: sp.grow.as_ref().map(|g| g.resolve(&resolver)).transpose()?,
            vanish: sp.vanish.as_ref().map(|g| g.resolve(&resolver)).transpose()?,
            copies: sp.copies.clone(),
            swarm,
            physics: sp.physics.as_ref().map(|p| p.resolve(&resolver, &sp.name)).transpose()?,
            shatter: sp.shatter.as_ref().map(|p| p.resolve(&resolver, &sp.name)).transpose()?,
            bob: sp.bob.clone(),
            follow: sp.follow.clone(),
            tint,
            glow: resolve_track(&resolver, &sp.glow)?,
            rain: sp.rain.as_ref().map(|p| p.resolve(&resolver, &sp.name)).transpose()?,
            label: sp.label.as_ref().map(|p| p.resolve(&resolver, &sp.name)).transpose()?,
            critter: sp.critter.as_ref().map(|p| p.resolve(&resolver, &actor_names, &sp.name)).transpose()?,
            flex: sp.flex,
            drawing: sp.drawing.as_ref().map(|p| p.resolve(&resolver, &folders, &sp.name)).transpose()?,
            sketch: sketch_track(&resolver, &sp.sketch, &sp.name, "sketch")?,
            erase: resolve_track(&resolver, &sp.erase)?,
            lamp: sp.lamp.clone(),
            hinge: sp.hinge.as_ref().map(|h| h.resolve(&resolver, &sp.name)).transpose()?,
            sway: sp.sway.clone(),
            spin: sp.spin,
            accent,
            puff: sp.puff.as_ref().map(|p| p.resolve(&resolver, &sp.name)).transpose()?,
            trail: sp.trail.as_ref().map(|t| t.resolve(&resolver, &actor_names, &sp.name)).transpose()?,
            cape: sp.cape.clone(),
            motes: sp.motes.as_ref().map(|m| m.resolve(&resolver, &sp.name)).transpose()?,
        });
    }

    let mut bursts = Vec::with_capacity(spec.bursts.len());
    for (stage, loc, fref) in &spec.bursts {
        if !spec.sets.contains_key(stage) {
            bail!("Burst en escenario desconocido '{stage}'");
        }
        let f = resolver.resolve(fref)?.max(0) as u32;
        bursts.push((stage.clone(), *loc, f));
        // A burst is a small swarm of sparks that anyone could write by hand.
        let mut sparks = ResolvedStageProp::simple(&format!("chispas_{f}"), "spark", stage);
        sparks.loc = *loc;
        sparks.window = Some([f, f + 26]);
        sparks.copies = Some(Copies {
            pattern: Pattern::Scatter,
            count: 34,
            size: [0.12; 3],
            stagger: 0.0,
            jitter: 0.0,
            vary: 0.5,
            face: Facing::Random,
            seed: f,
        });
        sparks.swarm = vec![SwarmPhase {
            mode: SwarmMode::Burst,
            at: f,
            frames: 26,
            to: Target::Point(*loc),
            radius: 1.3,
            turns: 1.0,
            arc: 0.0,
            absorb: Some(true),
        }];
        stage_props.push(sparks);
    }

    crate::alive::enliven(&mut actors, &watch, &shots, &stage_props, end)?;

    let mut lights = HashMap::new();
    for (set, keys) in &spec.lights {
        if !spec.sets.contains_key(set) {
            bail!("`lights` nombra un escenario desconocido: '{set}'");
        }
        let mut v = Vec::with_capacity(keys.len());
        for (fref, key) in keys {
            key.check(set)?;
            v.push((resolver.resolve(fref)?.max(0) as u32, key.clone()));
        }
        v.sort_by_key(|(f, _)| *f);
        lights.insert(set.clone(), v);
    }

    for drawing in stage_props.iter_mut().filter_map(|p| p.drawing.as_mut()) {
        use crate::drawing::Hand;
        if (clean && finish != Finish::Isco) || drawing.hand == Hand::Auto {
            drawing.hand = if cinema { Hand::Crayon } else { Hand::Clean };
        }
    }
    if clean {
        for shot in &mut shots {
            shot.style = None;
            shot.transition = None;
        }
    }
    Ok(SceneIr {
        source: spec.source.clone(),
        output,
        portrait: spec.portrait,
        fps: spec.fps,
        output_fps: spec.output_fps,
        end,
        exposure: spec.exposure.unwrap_or(-0.52),
        sky_color: spec
            .sky_color
            .clone()
            .unwrap_or_else(|| "c3d6ff".to_string()),
        sky_strength: spec.sky_strength.unwrap_or(0.55),
        sharp: spec.sharp.clamp(0.0, 1.0),
        finish,
        motion_blur: !clean && spec.motion_blur.unwrap_or(cinema),
        gi: spec.gi,
        bake: spec.bake,
        volumetrics: spec.volumetrics,
        taa: !clean && spec.taa.unwrap_or(cinema),
        ssr: spec.ssr,
        secondary_physics: spec.secondary_physics,
        ik: spec.ik,
        models: spec.models.clone(),
        stages,
        actors,
        stage_props,
        bursts,
        lights,
        shots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_cues_must_be_ordered_and_fades_must_fit() {
        let check = |v| compile(serde_json::json!({"models":{
            "suelo":[{"shape":"glb","file":"a.glb","playback":v}]
        }}));
        assert!(check(serde_json::json!([{"clip":0},{"clip":"Run","at":30,"fade":5}])).is_ok());
        for cues in [
            serde_json::json!([{"clip":0,"at":1}]),
            serde_json::json!([{"clip":0,"speed":0}]),
            serde_json::json!([{"clip":0},{"clip":1,"at":5,"fade":10},{"clip":2,"at":10}]),
            serde_json::json!([{"clip":0},{"clip":1,"at":0}])
        ] {
            assert!(check(cues).is_err());
        }
    }

    #[test]
    fn misspelled_plan_fields_are_not_ignored() {
        let error = compile(serde_json::json!({"output_fsp":60})).unwrap_err();
        assert!(error.to_string().contains("output_fsp"));
    }

    #[test]
    fn render_windows_clip_and_rebase_metadata() {
        let ir = compile(serde_json::json!({"fps":30,"output_fps":60})).unwrap();
        let cuts: Vec<_> = (0..3).map(|i| ShotCut {
            name: format!("P{i}"), start: i * 20, end: (i+1) * 20
        }).collect();
        let out = ir.render_window(Some([15,40])).unwrap().output_cuts(&cuts);
        assert_eq!(out.iter().map(|c| (c.name.as_str(), c.start, c.end)).collect::<Vec<_>>(),
            [("P0",0,10), ("P1",10,50)]);
        assert_eq!(ir.render_window(None).unwrap().output_cuts(&cuts)[2].end, 120);
        for r in [[10,10],[11,10],[60,61],[1,61]] {
            assert!(ir.render_window(Some(r)).is_err());
        }
    }

    #[test]
    fn delivery_rate_keeps_the_story_clock() {
        let mut spec: PlanSpec = serde_json::from_value(serde_json::json!({
            "source":"demo", "fps":30, "output_fps":60, "end":30,
            "sets":{"Arena":["sky"]}, "actors":[],
            "shots":[{"name":"Intro","set":"Arena","camera":[
                [0,[0,-5,2],[0,0,1.5],35,0], [29,[0,-4,2],[0,0,1.5],35,0]
            ]}]
        })).unwrap();
        let ir = compile_plan_spec(&spec,"demo",&[]).unwrap();
        assert_eq!((ir.end,ir.shots[0].end,ir.fps,ir.output_fps), (30,30,30,Some(60)));
        for fps in [0,24,59,300] {
            spec.output_fps = Some(fps);
            assert!(compile_plan_spec(&spec,"demo",&[]).is_err());
        }
    }

    fn compile(patch: serde_json::Value) -> Result<SceneIr> {
        let mut plan = serde_json::json!({
            "source":"demo", "end":60, "sets":{"A":["model:suelo"]},
            "models":{"suelo":[{"shape":"box","size":[9,9,0.2],"color":"88aa66"}]},
            "shots":[{"name":"P","set":"A","camera":[[0,[0,-5,2],[0,0,1],35,0],[59,[0,-4,2],[0,0,1],35,0]]}]
        });
        for (k, v) in patch.as_object().unwrap() {
            plan[k] = v.clone();
        }
        compile_plan_spec(&serde_json::from_value(plan)?, "demo", &[])
    }

    #[test]
    fn optional_schema_is_local_and_unknown_versions_and_typographical_errors_fail() {
        compile(serde_json::json!({"$schema":"./plan.v1.schema.json","schema_version":1})).unwrap();
        compile(serde_json::json!({})).unwrap();
        assert!(compile(serde_json::json!({"schema_version":2})).unwrap_err().to_string().contains("schema_version"));
        assert!(compile(serde_json::json!({"output_fsp":60})).unwrap_err().to_string().contains("output_fsp"));
    }

    #[test]
    fn motion_mistakes_are_reported_not_ignored() {
        let j = |v| compile(v).unwrap_err().to_string();
        let actor = |extra: serde_json::Value| {
            let mut a = serde_json::json!({"name":"I","kind":"star_isco","set":"A"});
            for (k, v) in extra.as_object().unwrap() { a[k] = v.clone(); }
            serde_json::json!({"actors":[a]})
        };
        let prop = |extra: serde_json::Value| {
            let mut a = serde_json::json!({"name":"P","kind":"model:suelo","set":"A"});
            for (k, v) in extra.as_object().unwrap() { a[k] = v.clone(); }
            serde_json::json!({"stage_props":[a]})
        };
        assert!(j(actor(serde_json::json!({"poses":[[0,{"knees":[10,0]}]]}))).contains("articulated"));
        assert!(j(actor(serde_json::json!({"poses":[[0,{"scale":0}]]}))).contains("scale"));
        assert!(j(actor(serde_json::json!({"rig":"articulated","actions":[{"do":"knock","at":0}]}))).contains("target"));
        assert!(j(prop(serde_json::json!({"kind":"model:nada"}))).contains("nada"));
        assert!(j(prop(serde_json::json!({"swarm":[{"mode":"orbit","at":0,"frames":9,"to":"I.palmR"}]}))).contains("destino"));
        assert!(j(prop(serde_json::json!({"physics":{}, "shatter":{"at":3}}))).contains("solo uno"));
        assert!(j(prop(serde_json::json!({"grow":{"mode":"magia","at":0}}))).contains("magia"));
        let ok = compile(prop(serde_json::json!({
            "copies":{"pattern":"ring","count":12,"size":[6,6,0],"stagger":2},
            "grow":{"mode":"sprout","at":10}
        }))).unwrap();
        assert!(ok.stage_props[0].is_procedural());
    }

    #[test]
    fn people_can_be_pressed_flat_and_rubbed_out() {
        let with = |extra: serde_json::Value| {
            let mut a = serde_json::json!({"name":"I","kind":"star_isco","set":"A"});
            for (k, v) in extra.as_object().unwrap() { a[k] = v.clone(); }
            compile(serde_json::json!({"actors":[a]}))
        };
        let ir = with(serde_json::json!({"flat":[[0,0],[9,1]],"erase":[[4,0],[9,1.8]]})).unwrap();
        assert_eq!(ir.actors[0].flat, vec![(0, 0.0), (9, 1.0)]);
        assert_eq!(ir.actors[0].erase, vec![(4, 0.0), (9, 1.8)]);
        assert!(with(serde_json::json!({"flat":[[0,3]]})).is_err());
        assert!(with(serde_json::json!({})).unwrap().actors[0].flat.is_empty());
    }

    #[test]
    fn clean_finish_keeps_lighting_and_disables_implicit_temporal_filters() {
        let ir = compile(serde_json::json!({})).unwrap();
        assert_eq!(ir.finish, Finish::Clean);
        assert!(!ir.shots[0].camera_drift);
        assert!(!ir.taa && !ir.motion_blur && ir.gi && ir.ssr);
        let cinema = compile(serde_json::json!({"finish":"cinema"})).unwrap();
        assert!(cinema.shots[0].camera_drift);
        assert!(cinema.taa && cinema.motion_blur && cinema.finish == Finish::Cinema);
        let custom = compile(serde_json::json!({"taa":true})).unwrap();
        assert!(custom.taa && !custom.motion_blur);
        let custom = compile(serde_json::json!({"finish":"cinema","motion_blur":false})).unwrap();
        assert!(custom.taa && !custom.motion_blur);
        assert!(compile(serde_json::json!({"finish":"invalid"})).is_err());
    }

    #[test]
    fn drawings_follow_the_finish_unless_an_artist_chooses_a_hand() {
        use crate::drawing::Hand;
        let hand = |finish: &str, drawing: serde_json::Value| {
            let ir = compile(serde_json::json!({"finish": finish,
                "stage_props":[{"kind":"drawing","name":"d","set":"A","drawing":drawing}]
            })).unwrap();
            ir.stage_props[0].drawing.as_ref().unwrap().hand
        };
        assert_eq!(hand("clean",serde_json::json!({"show":"corazon"})), Hand::Clean);
        assert_eq!(hand("cinema",serde_json::json!({"show":"corazon"})), Hand::Crayon);
        assert_eq!(hand("isco",serde_json::json!({"show":"corazon","hand":"anime"})), Hand::Anime);
        let ir = compile(serde_json::json!({"finish":"isco","taa":true,"motion_blur":true})).unwrap();
        assert!(!ir.taa && !ir.motion_blur);
        assert_eq!(ir.finish, Finish::Isco);
        assert_eq!(hand("clean",serde_json::json!({"show":"corazon","hand":"anime"})), Hand::Anime);
    }

    #[test]
    fn sharp_still_controls_the_strength_of_optional_filters() {
        assert_eq!(compile(serde_json::json!({})).unwrap().sharp, 0.0);
        assert_eq!(compile(serde_json::json!({"sharp":1})).unwrap().sharp, 1.0);
        assert_eq!(compile(serde_json::json!({"sharp":7})).unwrap().sharp, 1.0);
    }

    #[test]
    fn large_sets_have_limits() {
        let with = |copies: u32, extra: serde_json::Value, reach: f64| {
            let mut p = serde_json::json!({"name":"F","kind":"model:suelo","set":"A",
                "copies":{"pattern":"scatter","count":copies,"size":[90,90,0]}});
            for (k, v) in extra.as_object().unwrap() { p[k] = v.clone(); }
            compile(serde_json::json!({"stage_props":[p],"lights":{"A":[[0,{"shadow_reach":reach,"lamps":1}]]}}))
        };
        let lamp = serde_json::json!({"lamp":{"range":9,"at":[0,0,3]}});
        let ir = with(20_000, lamp.clone(), 160.0).unwrap();
        assert!(ir.stage_props[0].lamp.as_ref().is_some_and(|l| l.shadows && l.range == 9.0));
        assert!(with(20_001, lamp.clone(), 160.0).is_err());
        assert!(with(601, serde_json::json!({"physics":{}}), 160.0).is_err());
        assert!(with(9, lamp, 900.0).unwrap_err().to_string().contains("shadow_reach"));
        assert!(with(9, serde_json::json!({"lamp":{"range":0}}), 0.0).unwrap_err().to_string().contains("lamp"));
    }

    #[test]
    fn rejects_banned_star_eyes_face() {
        let json = serde_json::json!({
            "source": "demo",
            "end": 30,
            "sets": { "Arena": ["sky"] },
            "actors": [{
                "name": "Isco",
                "kind": "isco_v3",
                "set": "Arena",
                "faces": [[0, "baam_excited_spark"]]
            }],
            "shots": [{
                "name": "Intro",
                "set": "Arena",
                "camera": [
                    [0, [0, -5, 2], [0, 0, 1.5], 35, 0],
                    [29, [0, -4, 2], [0, 0, 1.5], 35, 0]
                ]
            }]
        });
        let spec: PlanSpec = serde_json::from_value(json).unwrap();
        let err = compile_plan_spec(&spec, "demo", &[]).unwrap_err();
        assert!(err.to_string().contains("baam_excited_spark"));
    }
}
