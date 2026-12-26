use crate::motion::{
    check_hex, check_model_ref, resolve_track, validate_models, Action, Aura, Bob, Copies, Facing, Follow, Grow, Label, Lamp, LightKey, Models,
    Pattern, Physics, Rain, Shatter, SwarmMode, SwarmPhase, Target, Track, MAX_BODIES, MAX_COPIES,
};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagePropPose {
    #[serde(default)]
    pub loc: Option<[f64; 3]>,
    #[serde(default)]
    pub rot: Option<[f64; 3]>,
    #[serde(default)]
    pub scale: Option<f64>,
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
    #[serde(default)]
    pub lamp: Option<Lamp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanSpec {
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
    #[serde(default = "default_true")]
    pub motion_blur: bool,
    /// Fluid acting: bodies pass through their poses without stopping, with anticipation, weight and
    /// follow-through, and gestures continue over the cuts. 0 = stop at every pose, 1 = natural.
    #[serde(default)]
    pub flow: f64,
    /// V38 xRust3D Cinema Subsystem toggles (all enabled by default for V38 studio look).
    #[serde(default = "default_true")]
    pub gi: bool,
    #[serde(default = "default_true")]
    pub volumetrics: bool,
    #[serde(default = "default_true")]
    pub taa: bool,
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
    pub lamp: Option<Lamp>,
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
            lamp: None,
        }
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
    #[serde(default = "default_true")]
    pub motion_blur: bool,
    #[serde(default = "default_true")]
    pub gi: bool,
    #[serde(default = "default_true")]
    pub volumetrics: bool,
    #[serde(default = "default_true")]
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

fn valid_slug(s: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap());
    re.is_match(s)
}

pub fn compile_plan(plan_path: &Path, episodes_root: &Path) -> Result<SceneIr> {
    let spec: PlanSpec = serde_json::from_value(crate::presets::read_plan(plan_path)?)
        .map_err(|e| anyhow::anyhow!("Plan inválido en {}: {e}", plan_path.display()))?;
    let stem = plan_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("episodio");
    let source_dir = episodes_root.join(&spec.source);
    let raw_words = load_words(&source_dir)?;
    compile_plan_spec(&spec, stem, &raw_words)
}

pub fn compile_plan_spec(
    spec: &PlanSpec,
    default_stem: &str,
    raw_words: &[crate::time::RawWordTiming],
) -> Result<SceneIr> {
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
        || end_i as i64 * (delivery / spec.fps) as i64 > u32::MAX as i64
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
            name: name.clone(),
            set: set.clone(),
            start,
            end: stop,
            transition: transition.clone(),
            camera: keys.clone(),
            shake: shake.clone(),
            flow: spec.flow > 0.0,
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

        actors.push(ResolvedActor {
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
        });
    }
    crate::flow::carry_over_cuts(&mut actors);
    for (shot, s) in shots.iter_mut().zip(&spec.shots) {
        if let Some(t) = &s.track {
            crate::flow::track_camera(shot, t, &actors)?;
        }
    }

    let actor_names: Vec<String> = actors.iter().map(|a: &ResolvedActor| a.name.clone()).collect();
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
        if let Some(l) = &sp.lamp {
            l.check(&sp.name)?;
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
            lamp: sp.lamp.clone(),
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
        motion_blur: spec.motion_blur,
        gi: spec.gi,
        volumetrics: spec.volumetrics,
        taa: spec.taa,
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
