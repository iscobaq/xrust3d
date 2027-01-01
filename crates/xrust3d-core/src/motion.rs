//! Declarative motion for `plan.json`: actor actions, growth, copies, swarms, rigid physics,
//! fracture and data-defined models. Everything is generic over the time type so the same
//! struct describes both the authored plan (`FrameRef`) and the resolved scene (`u32`).

use crate::time::{FrameRef, TimeResolver};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Largest number of copies a single prop may ask for.
pub const MAX_COPIES: u32 = 20_000;
/// The same, for copies that fall and collide.
pub const MAX_BODIES: u32 = 600;
pub const MAX_PIECES: u32 = 160;

/// Bones that a swarm can chase with `"Actor.bone"`.
pub const TARGET_BONES: &[&str] = &["root", "torso", "head", "palmL", "palmR", "hands"];

fn one() -> f64 {
    1.0
}
fn frames_grow() -> u32 {
    18
}
fn frames_action() -> u32 {
    36
}
fn reps() -> u32 {
    3
}

fn frame(r: &TimeResolver, f: &FrameRef) -> Result<u32> {
    Ok(r.resolve(f)?.max(0) as u32)
}

// ---------- Actor actions ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    /// Tap `target` with the knuckles `reps` times.
    Knock,
    /// Drop onto the `side` knee, hold, and stand back up.
    Kneel,
    // Whole-body gestures; they need `flow`.
    /// Explain something with the hands, `reps` beats.
    Talk,
    /// Point with the `side` arm, straight ahead or at `target`.
    Point,
    /// Jolt backwards with the hands up.
    Startle,
    Laugh,
    Nod,
    /// Say no with the head.
    Deny,
    Shrug,
    Wave,
    /// Crouch, leap and land.
    Jump,
    LookAround,
    Sigh,
    // Feelings.
    Think,
    Facepalm,
    Cry,
    Cheer,
    Clap,
    Stomp,
    Shiver,
    /// Hands over the head, knees bent.
    Cover,
    Stretch,
    // Hands and manners; they also work while walking.
    Bow,
    Salute,
    /// "Come here".
    Beckon,
    Phone,
    Drink,
    Type,
    Hug,
    Carry,
    /// Arms overhead, holding something up.
    Lift,
    // The whole body.
    /// On `target` (the middle of the seat), or on an invisible chair.
    Sit,
    SitFloor,
    Lie,
    Crouch,
    Crawl,
    FallBack,
    FallForward,
    Climb,
    Push,
    Pull,
    /// Bend, take something from the floor and hold it.
    PickUp,
    Throw,
    Punch,
    Kick,
    Dodge,
    Dance,
    Groove,
    Spin,
    Backflip,
    Float,
    Fly,
    // Small habits of someone who waits; `alive` adds them by itself.
    /// Rest on the other leg.
    ShiftWeight,
    HandHip,
    /// Scratch the back of the head.
    Scratch,
    /// Pull the braces with both hands.
    Straps,
    FootTap,
    RollShoulders,
}

/// How someone feels, seen in the way they stand and walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mood {
    Normal,
    Sad,
    Happy,
    Proud,
    Angry,
    Scared,
    Tired,
    Sneaky,
    Drunk,
    Zombie,
    Hurt,
}

impl ActionKind {
    pub fn is_gesture(self) -> bool {
        !matches!(self, Self::Knock | Self::Kneel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Side {
    L,
    #[default]
    R,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Action<F> {
    #[serde(rename = "do")]
    pub kind: ActionKind,
    pub at: F,
    #[serde(default = "frames_action")]
    pub frames: u32,
    #[serde(default)]
    pub side: Side,
    #[serde(default)]
    pub target: Option<[f64; 3]>,
    #[serde(default = "reps")]
    pub reps: u32,
    /// Hold the action until this frame. `frames` is then the length of one round of `reps`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub until: Option<F>,
}

impl Action<u32> {
    /// First frame after the action.
    pub fn end(&self) -> u32 {
        self.until.unwrap_or(self.at + self.frames)
    }
}

impl Action<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Action<u32>> {
        if self.kind == ActionKind::Knock && self.target.is_none() {
            bail!("La acción 'knock' de '{who}' necesita `target` [x, y, z]");
        }
        if self.frames < 6 || self.reps == 0 {
            bail!("Acción de '{who}' demasiado corta: usa frames >= 6 y reps >= 1");
        }
        let at = frame(r, &self.at)?;
        let until = self.until.as_ref().map(|u| frame(r, u)).transpose()?;
        if until.is_some_and(|u| u < at + 6) {
            bail!("La acción de '{who}' que empieza en f{at} acaba demasiado pronto: `until` debe ser al menos f{}", at + 6);
        }
        Ok(Action {
            kind: self.kind,
            at,
            frames: self.frames,
            side: self.side,
            target: self.target,
            reps: self.reps,
            until,
        })
    }
}

// ---------- Growth ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrowMode {
    /// Uniform scale from nothing with an elastic settle.
    Pop,
    /// Full-size object emerges from below the floor.
    Rise,
    /// Grows upward from its own base; footprint stays fixed.
    Stretch,
    /// Shoots up first and fills out after, like a plant.
    Sprout,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grow<F> {
    pub mode: GrowMode,
    pub at: F,
    #[serde(default = "frames_grow")]
    pub frames: u32,
    /// How deep `rise` starts. Defaults to the object's own height.
    #[serde(default)]
    pub depth: Option<f64>,
}

impl Grow<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver) -> Result<Grow<u32>> {
        Ok(Grow { mode: self.mode, at: frame(r, &self.at)?, frames: self.frames.max(1), depth: self.depth })
    }
}

// ---------- Copies ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    Line,
    Grid,
    Ring,
    Scatter,
    /// Vertical stack along Z.
    Stack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    #[default]
    Same,
    Out,
    In,
    Random,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Copies {
    pub pattern: Pattern,
    pub count: u32,
    /// Full extent `[x, y, z]`. A ring reads x/y as diameters, a stack uses z as spacing.
    pub size: [f64; 3],
    /// Frames between one copy and the next starting to grow, move or fall.
    #[serde(default)]
    pub stagger: f64,
    /// Random offset (metres) added to every copy.
    #[serde(default)]
    pub jitter: f64,
    /// Random size variation, `0.2` = ±20 %.
    #[serde(default)]
    pub vary: f64,
    #[serde(default)]
    pub face: Facing,
    #[serde(default)]
    pub seed: u32,
}

// ---------- Swarm ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    Point([f64; 3]),
    /// `"Actor.palmR"`: follows the bone every frame.
    Bone(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmMode {
    /// Fly to `to` in a stream, one after another, along an arc.
    Stream,
    /// Circle around `to`.
    Orbit,
    /// Spiral into `to` and sink.
    Vortex,
    /// Explode outwards with gravity.
    Burst,
    /// Paper, leaves or petals: each copy sways down to `to` and stays there, in a pile `arc` metres high.
    /// As first phase, a copy does not exist until its turn comes.
    Flutter,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwarmPhase<F> {
    pub mode: SwarmMode,
    pub at: F,
    pub frames: u32,
    pub to: Target,
    /// Orbit radius, vortex mouth or burst reach in metres.
    #[serde(default = "one")]
    pub radius: f64,
    #[serde(default = "one")]
    pub turns: f64,
    /// Height of the flight arc for `stream`.
    #[serde(default)]
    pub arc: f64,
    /// Shrink to nothing at the end. Defaults to true only on the last phase (never on `orbit`).
    #[serde(default)]
    pub absorb: Option<bool>,
}

impl SwarmPhase<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, actors: &[String], who: &str) -> Result<SwarmPhase<u32>> {
        if let Target::Bone(s) = &self.to {
            let ok = s.split_once('.').is_some_and(|(a, b)| {
                actors.iter().any(|n| n == a) && TARGET_BONES.contains(&b)
            });
            if !ok {
                bail!("Enjambre '{who}': destino '{s}' desconocido. Usa \"Actor.hueso\" con hueso en {TARGET_BONES:?}");
            }
        }
        if self.frames < 2 {
            bail!("Enjambre '{who}': cada fase necesita al menos 2 fotogramas");
        }
        Ok(SwarmPhase {
            mode: self.mode,
            at: frame(r, &self.at)?,
            frames: self.frames,
            to: self.to.clone(),
            radius: self.radius,
            turns: self.turns,
            arc: self.arc,
            absorb: self.absorb,
        })
    }
}

// ---------- Rigid physics ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Body {
    /// Falls, bounces, stacks and can be pushed.
    #[default]
    Dynamic,
    /// Immovable for the others (walls, tables). Follows its own `poses` if it has any.
    Solid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    #[default]
    Box,
    Ball,
    /// Convex hull of the real mesh.
    Hull,
}

fn bounce() -> f64 {
    0.25
}
fn friction() -> f64 {
    0.6
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Physics<F> {
    #[serde(default)]
    pub body: Body,
    #[serde(default)]
    pub shape: Shape,
    /// Frame at which the object is let go.
    #[serde(default)]
    pub at: Option<F>,
    /// Launch velocity in m/s, added to whatever motion its keyframes had.
    #[serde(default)]
    pub velocity: [f64; 3],
    /// Launch spin in degrees per second.
    #[serde(default)]
    pub spin: [f64; 3],
    #[serde(default = "bounce")]
    pub bounce: f64,
    #[serde(default = "friction")]
    pub friction: f64,
    #[serde(default = "one")]
    pub density: f64,
}

impl Physics<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Physics<u32>> {
        if !(self.density > 0.0) || !(0.0..=1.0).contains(&self.bounce) || !(self.friction >= 0.0) {
            bail!("Física de '{who}': density > 0, bounce entre 0 y 1, friction >= 0");
        }
        Ok(Physics {
            body: self.body,
            shape: self.shape,
            at: self.at.as_ref().map(|f| frame(r, f)).transpose()?,
            velocity: self.velocity,
            spin: self.spin,
            bounce: self.bounce,
            friction: self.friction,
            density: self.density,
        })
    }
}

fn pieces() -> u32 {
    28
}
fn force() -> f64 {
    3.0
}
fn frames_shatter() -> u32 {
    40
}

/// Break the object into real chunks. `reverse` plays it backwards: the pieces fly together.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shatter<F> {
    pub at: F,
    #[serde(default = "pieces")]
    pub pieces: u32,
    /// Outward speed in m/s.
    #[serde(default = "force")]
    pub force: f64,
    #[serde(default)]
    pub reverse: bool,
    /// Length of the assembly when `reverse`.
    #[serde(default = "frames_shatter")]
    pub frames: u32,
    #[serde(default)]
    pub seed: u32,
}

impl Shatter<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Shatter<u32>> {
        if !(2..=MAX_PIECES).contains(&self.pieces) || self.frames < 2 {
            bail!("Rotura de '{who}': pieces entre 2 y {MAX_PIECES}, frames >= 2");
        }
        Ok(Shatter {
            at: frame(r, &self.at)?,
            pieces: self.pieces,
            force: self.force,
            reverse: self.reverse,
            frames: self.frames,
            seed: self.seed,
        })
    }
}

fn bob_height() -> f64 {
    0.07
}
fn bob_period() -> f64 {
    2.6
}
fn bob_tilt() -> f64 {
    3.0
}

/// Floating on water.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bob {
    #[serde(default = "bob_height")]
    pub height: f64,
    #[serde(default = "bob_period")]
    pub period: f64,
    #[serde(default = "bob_tilt")]
    pub tilt: f64,
}

// ---------- Following, weather and light ----------

/// Animated number: `[[frame, value], ...]`, eased between keys.
pub type Track<F> = Vec<(F, f64)>;

fn track(r: &TimeResolver, t: &Track<FrameRef>) -> Result<Track<u32>> {
    let mut v = t.iter().map(|(f, x)| Ok((frame(r, f)?, *x))).collect::<Result<Vec<_>>>()?;
    v.sort_by_key(|(f, _)| *f);
    Ok(v)
}

pub fn resolve_track(r: &TimeResolver, t: &Track<FrameRef>) -> Result<Track<u32>> {
    track(r, t)
}

pub fn check_hex(hex: &str, who: &str) -> Result<()> {
    let h = hex.trim_start_matches('#');
    if h.len() != 6 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("'{who}' usa un color inválido: '{hex}'");
    }
    Ok(())
}

/// The object goes wherever a bone goes. Its `loc` and `poses[].loc` become offsets from it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Follow {
    /// `"Actor.head"`.
    pub to: String,
    /// Frames it takes to catch up: `0` = glued, `5` = floats behind.
    #[serde(default)]
    pub lag: f64,
    /// Rotate the local attachment with the bone, in addition to following its position.
    #[serde(default)]
    pub rotate: bool,
}

impl Follow {
    pub fn check(&self, actors: &[String], who: &str) -> Result<()> {
        if self.rotate && self.lag!=0.0 {bail!("'{who}': follow.rotate requiere lag 0");}
        let ok = self.to.split_once('.').is_some_and(|(a, b)| actors.iter().any(|n| n == a) && TARGET_BONES.contains(&b));
        if !ok || !(self.lag >= 0.0) {
            bail!("'{who}': `follow` necesita \"Actor.hueso\" con hueso en {TARGET_BONES:?} y lag >= 0");
        }
        Ok(())
    }
}

fn rain_size() -> [f64; 3] {
    [1.0, 1.0, 2.6]
}
fn rain_drops() -> u32 {
    260
}
fn rain_speed() -> f64 {
    7.0
}
fn rain_drop() -> [f64; 2] {
    [0.010, 0.17]
}
fn rain_color() -> String {
    "8fd0ff".into()
}

/// Falling streaks for a prop of kind `rain`. Its `loc` is the top: they fall `size[2]` metres from it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Rain<F> {
    #[serde(default = "rain_size")]
    pub size: [f64; 3],
    #[serde(default = "rain_drops")]
    pub drops: u32,
    /// Metres per second.
    #[serde(default = "rain_speed")]
    pub speed: f64,
    /// Radius and length of a drop in metres.
    #[serde(default = "rain_drop")]
    pub drop: [f64; 2],
    /// Sideways drift in metres over the whole fall.
    #[serde(default)]
    pub slant: [f64; 2],
    #[serde(default = "rain_color")]
    pub color: String,
    #[serde(default = "one")]
    pub glow: f64,
    /// Little crowns where it lands.
    #[serde(default)]
    pub splash: bool,
    /// How much of it falls, 0 to 1.
    #[serde(default)]
    pub amount: Track<F>,
    /// Speed multiplier: `0` freezes the drops in the air and a negative value sends them back up.
    #[serde(default)]
    pub flow: Track<F>,
    #[serde(default)]
    pub seed: u32,
}

impl Rain<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Rain<u32>> {
        check_hex(&self.color, who)?;
        if self.size.iter().any(|v| !(*v > 0.0)) || self.drop.iter().any(|v| !(*v > 0.0)) || !(1..=6000).contains(&self.drops) || !(self.speed > 0.0) {
            bail!("Lluvia '{who}': size, drop y speed > 0, y drops entre 1 y 6000");
        }
        Ok(Rain {
            size: self.size,
            drops: self.drops,
            speed: self.speed,
            drop: self.drop,
            slant: self.slant,
            color: self.color.clone(),
            glow: self.glow,
            splash: self.splash,
            amount: track(r, &self.amount)?,
            flow: track(r, &self.flow)?,
            seed: self.seed,
        })
    }
}

/// Solid text or a counter for a prop of kind `label`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Label<F> {
    /// `flap`: a station board, each character on a card that flips over to the next one.
    #[serde(default)]
    pub style: LabelStyle,
    /// Cards of a `flap` board; the empty ones stay dark. As many as the longest text by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<u32>,
    /// A number over time; it runs between keys.
    #[serde(default)]
    pub count: Track<F>,
    /// Or fixed texts, each from its moment on.
    #[serde(default = "Vec::new")]
    pub says: Vec<(F, String)>,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub suffix: String,
    #[serde(default)]
    pub decimals: u32,
    /// Height of a capital letter in metres.
    #[serde(default = "label_height")]
    pub height: f64,
    /// Thickness, as a share of the height.
    #[serde(default = "label_depth")]
    pub depth: f64,
    #[serde(default = "label_color")]
    pub color: String,
    #[serde(default = "label_edge")]
    pub edge: String,
    /// Keeps it readable in the dark.
    #[serde(default = "label_glow")]
    pub glow: f64,
    /// Turns to the camera.
    #[serde(default = "yes")]
    pub billboard: bool,
    /// Jumps when it changes.
    #[serde(default = "yes")]
    pub pop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelStyle {
    #[default]
    Solid,
    Flap,
}

// ---------- Pets ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Species {
    #[default]
    Dog,
    Cat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Act {
    Stand,
    Sit,
    Lie,
    Sleep,
    Happy,
    Love,
    Sad,
    Alert,
    Sniff,
    Shake,
    /// One leap; after it, it stands.
    Jump,
    /// On its hind legs, asking.
    Beg,
}

/// A small animal (`"kind": "critter"`). It walks or runs by itself when `poses` move it, turning to where
/// it goes unless a pose sets `rot`; ears, tail and body follow with their own weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Critter<F> {
    #[serde(default)]
    pub species: Species,
    #[serde(default = "coat")]
    pub coat: String,
    /// Ears, back and tail.
    #[serde(default = "coat_dark")]
    pub patch: String,
    /// Muzzle, belly and paws.
    #[serde(default = "coat_light")]
    pub light: String,
    #[serde(default)]
    pub collar: Option<String>,
    #[serde(default = "Vec::new")]
    pub acts: Vec<(F, Act)>,
    /// Where it looks: a point of the set, `"Actor.head"` or `"ahead"`.
    #[serde(default = "Vec::new")]
    pub look: Vec<(F, Target)>,
    #[serde(default)]
    pub seed: u32,
}

fn coat() -> String {
    "e09a4e".into()
}
fn coat_dark() -> String {
    "a4552b".into()
}
fn coat_light() -> String {
    "f6e3c0".into()
}

impl Critter<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, actors: &[String], who: &str) -> Result<Critter<u32>> {
        for c in [&self.coat, &self.patch, &self.light].into_iter().chain(&self.collar) {
            check_hex(c, who)?;
        }
        let mut acts = self.acts.iter().map(|(f, a)| Ok((frame(r, f)?, *a))).collect::<Result<Vec<_>>>()?;
        acts.sort_by_key(|(f, _)| *f);
        let mut look = Vec::new();
        for (f, t) in &self.look {
            if let Target::Bone(s) = t {
                let known = s.split_once('.').is_some_and(|(a, b)| actors.iter().any(|n| n == a) && TARGET_BONES.contains(&b));
                if s != "ahead" && !known {
                    bail!("Animal '{who}': no sabe mirar a '{s}'. Usa un punto, \"ahead\" o \"Actor.hueso\" con hueso en {TARGET_BONES:?}");
                }
            }
            look.push((frame(r, f)?, t.clone()));
        }
        look.sort_by_key(|(f, _)| *f);
        Ok(Critter {
            species: self.species,
            coat: self.coat.clone(),
            patch: self.patch.clone(),
            light: self.light.clone(),
            collar: self.collar.clone(),
            acts,
            look,
            seed: self.seed,
        })
    }
}

fn label_height() -> f64 {
    0.34
}
fn label_depth() -> f64 {
    0.30
}
fn label_color() -> String {
    "ffffff".into()
}
fn label_edge() -> String {
    "17181f".into()
}
fn label_glow() -> f64 {
    0.7
}

impl Label<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Label<u32>> {
        check_hex(&self.color, who)?;
        check_hex(&self.edge, who)?;
        if self.count.is_empty() == self.says.is_empty() {
            bail!("Letrero '{who}': usa `count` o `says`, uno de los dos");
        }
        if !(self.height > 0.0) || !(self.depth > 0.0) || !(self.glow >= 0.0) || self.decimals > 3 {
            bail!("Letrero '{who}': height y depth > 0, glow >= 0 y decimals hasta 3");
        }
        let mut says = self.says.iter().map(|(f, s)| Ok((frame(r, f)?, s.clone()))).collect::<Result<Vec<_>>>()?;
        says.sort_by_key(|(f, _)| *f);
        if self.cells.is_some_and(|c| c == 0 || c > 60 || self.style != LabelStyle::Flap) {
            bail!("Letrero '{who}': `cells` va de 1 a 60 y solo con \"style\": \"flap\"");
        }
        Ok(Label {
            style: self.style,
            cells: self.cells,
            count: track(r, &self.count)?,
            says,
            prefix: self.prefix.clone(),
            suffix: self.suffix.clone(),
            decimals: self.decimals,
            height: self.height,
            depth: self.depth,
            color: self.color.clone(),
            edge: self.edge.clone(),
            glow: self.glow,
            billboard: self.billboard,
            pop: self.pop,
        })
    }
}

/// Parts of the body an aura can burn on.
pub const AURA_PARTS: &[&str] = &["head", "body", "hands", "feet"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuraStyle {
    #[default]
    Fire,
    Energy,
}

/// Fire or energy that burns on an actor and follows its body.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Aura<F> {
    #[serde(default)]
    pub style: AuraStyle,
    /// Main colour; the outside and the heart come from it.
    #[serde(default)]
    pub color: Option<String>,
    /// `head`, `body`, `hands`, `feet`. Empty = everything.
    #[serde(default)]
    pub on: Vec<String>,
    /// `0` off, `0.3` a few licks, `1` burning, `3` a blaze.
    #[serde(default)]
    pub amount: Track<F>,
    /// Size of each flame.
    #[serde(default = "one")]
    pub size: f64,
    /// Light it throws on the scene.
    #[serde(default = "one")]
    pub light: f64,
    #[serde(default = "yes")]
    pub sparks: bool,
    #[serde(default)]
    pub seed: u32,
}

fn yes() -> bool {
    true
}

impl Aura<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Aura<u32>> {
        if let Some(c) = &self.color {
            check_hex(c, who)?;
        }
        if let Some(bad) = self.on.iter().find(|p| !AURA_PARTS.contains(&p.as_str())) {
            bail!("Aura de '{who}': parte '{bad}' desconocida. Usa {AURA_PARTS:?}");
        }
        if !(self.size > 0.0 && self.size <= 5.0) || !(self.light >= 0.0) || self.amount.iter().any(|(_, v)| !(0.0..=6.0).contains(v)) {
            bail!("Aura de '{who}': size entre 0 y 5, light >= 0 y amount entre 0 y 6");
        }
        Ok(Aura {
            style: self.style,
            color: self.color.clone(),
            on: self.on.clone(),
            amount: track(r, &self.amount)?,
            size: self.size,
            light: self.light,
            sparks: self.sparks,
            seed: self.seed,
        })
    }
}

/// One moment of a set's light. Whatever is left out keeps the value of the set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightKey {
    #[serde(default)]
    pub sky: Option<String>,
    #[serde(default)]
    pub sky_strength: Option<f64>,
    /// Pale distance mist and sun shafts: 1 as always, 0 clear air.
    #[serde(default)]
    pub haze: Option<f64>,
    /// Puffy white clouds in the sky: 0 the usual sky, 1 many.
    #[serde(default)]
    pub clouds: Option<f64>,
    /// Height, in metres, of a sea of clouds under the scene. Without it there is none.
    #[serde(default)]
    pub cloud_sea: Option<f64>,
    /// Wall of real fog that fills everything beyond a line: `[y where it starts, height of its top, thickness]`.
    /// Thickness 1 swallows a boat in some 15 m; 0 is no fog. Without it there is none.
    #[serde(default)]
    pub fog_bank: Option<[f64; 3]>,
    /// Realistic night (starry sky, moonlit mist, film grade): 0 studio look, 1 full. Ignored by day.
    #[serde(default)]
    pub cinema: Option<f64>,
    /// Soft studio light: wide shadows, warm bounce, clean colours and no dark corners. 0 the usual, 1 full.
    #[serde(default)]
    pub soft: Option<f64>,
    #[serde(default)]
    pub ground: Option<String>,
    #[serde(default)]
    pub sun: Option<String>,
    #[serde(default)]
    pub sun_energy: Option<f64>,
    /// Direction towards the sun.
    #[serde(default)]
    pub sun_dir: Option<[f64; 3]>,
    /// Added to the exposure of the plan, in stops.
    #[serde(default)]
    pub exposure: Option<f64>,
    /// 0 = the usual sky, 1 = dark clouds wheeling overhead.
    #[serde(default)]
    pub storm: Option<f64>,
    /// Sun shadows for large sets, in metres around the camera (40 to 400). Without it they
    /// only cover the 15 metres around the centre of the set.
    #[serde(default)]
    pub shadow_reach: Option<f64>,
    /// Multiplies the lamps of the set.
    #[serde(default)]
    pub lamps: Option<f64>,
    /// Cinematographic silhouette rim light strength (0 = off, 0.5..1.5 = dramatic edge glow).
    #[serde(default)]
    pub rim: Option<f64>,
    /// Hex color for rim light (defaults to warm gold-white).
    #[serde(default)]
    pub rim_color: Option<String>,
    /// Soft camera-aligned fill light lifting shadowed faces/characters (0 = off, 0.3..1.0).
    #[serde(default)]
    pub face_fill: Option<f64>,
    /// Micro-cavity AO darkening in seams + subtle beveled edge highlight (0 = off, 0.4..1.2).
    #[serde(default)]
    pub cavity: Option<f64>,
    /// Ultra-clean SoyGelo-style material-tinted thin outline on characters/props (0 = off, 0.3..1.0).
    #[serde(default)]
    pub ink_edge: Option<f64>,
    /// Clean background-only soft bokeh separation keeping actors razor sharp (0 = off, 0.3..1.0).
    #[serde(default)]
    pub bg_blur: Option<f64>,
}

impl LightKey {
    pub fn check(&self, set: &str) -> Result<()> {
        if self.shadow_reach.is_some_and(|r| r != 0.0 && !(40.0..=400.0).contains(&r)) {
            bail!("lights.{set}: `shadow_reach` va de 40 a 400 metros (0 lo apaga)");
        }
        [&self.sky, &self.ground, &self.sun, &self.rim_color].into_iter().flatten().try_for_each(|h| check_hex(h, &format!("lights.{set}")))
    }
}

fn lamp_range() -> f64 {
    12.0
}

fn lamp_energy() -> f64 {
    2.4
}

/// A light carried by a prop and by each of its copies: street lamps, windows, torches.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lamp {
    #[serde(default = "lamp_color")]
    pub color: String,
    #[serde(default = "lamp_energy")]
    pub energy: f64,
    /// Metres until it fades out.
    #[serde(default = "lamp_range")]
    pub range: f64,
    /// Where the bulb is, in the space of the prop.
    #[serde(default)]
    pub at: [f64; 3],
    /// The lamps nearest to the camera cast shadows.
    #[serde(default = "yes")]
    pub shadows: bool,
}

fn lamp_color() -> String {
    "ffd9a0".into()
}

impl Lamp {
    pub fn check(&self, who: &str) -> Result<()> {
        if !(self.energy > 0.0) || !(0.5..=60.0).contains(&self.range) {
            bail!("'{who}': `lamp` necesita energy > 0 y range entre 0.5 y 60 metros");
        }
        check_hex(&self.color, who)
    }
}

// ---------- Data-defined models ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartShape {
    Box,
    Sphere,
    Cylinder,
    Cone,
    Torus,
    Gem,
    /// Blades of grass over a rectangle: `size` is `[width, depth, height of a blade]`.
    Grass,
    /// A model exported from Bob, Blender or any other tool.
    Glb,
    /// A sheet of paper that can bend: `[width, depth, thickness]`, printed with `file` (.svg or .png).
    Sheet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartMaterial {
    #[default]
    Plain,
    Metal,
    Wood,
    Stone,
    Cobble,
    Stucco,
    Shingles,
    Cloth,
    Foliage,
    Water,
    Glass,
    Snow,
    Tile,
    Skin,
    /// Lawn seen from above, to go under the blades.
    Turf,
    /// Earth with roots and pebbles.
    Dirt,
    /// Thick wool with its stitches.
    Knit,
    /// Crown of a block tree, leaf by leaf.
    Leaves,
    /// Trunks and roots, with the grain going up.
    Bark,
    /// Natural stone with irregular strata, distinct from masonry.
    Rock,
}

/// Playback on the plan's authoring clock. Use zero-based indices for unnamed clips.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ClipId {
    Name(String),
    Index(usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipCue {
    pub clip: ClipId,
    #[serde(default)]
    pub at: u32,
    #[serde(default)]
    pub fade: u32,
    #[serde(default = "one")]
    pub speed: f64,
    #[serde(default)]
    pub offset_secs: f64,
    #[serde(default, rename = "loop")]
    pub repeat: bool,
}

/// One primitive of a model. `size` is the full bounding box in metres; for a torus
/// it is `[diameter, diameter, tube]`. For a GLB it is optional: axes left at 0 keep the proportions.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPart {
    pub shape: PartShape,
    /// GLB file, relative to the studio folder.
    #[serde(default)]
    pub file: Option<String>,
    /// Ordered GLB animation clips for a stage prop. Empty preserves first-clip playback.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub playback: Vec<ClipCue>,
    #[serde(default)]
    pub size: [f64; 3],
    #[serde(default)]
    pub loc: [f64; 3],
    #[serde(default)]
    pub rot: [f64; 3],
    /// Required, except on a GLB, which brings its own colours.
    #[serde(default)]
    pub color: String,
    #[serde(default)]
    pub material: PartMaterial,
    #[serde(default)]
    pub bevel: Option<f64>,
    /// Emissive strength; `0` = no glow.
    #[serde(default)]
    pub glow: f64,
    /// Top/bottom ratio of a cone (`0` = pointed).
    #[serde(default)]
    pub taper: f64,
    /// Degrees a `sheet` is bent across its width when nothing moves it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub curl: f64,
    /// Blades of a `grass` part per square metre (90 by default).
    #[serde(default)]
    pub density: Option<f64>,
}

pub fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// Blades one `grass` part may ask for.
pub const MAX_BLADES: f64 = 400_000.0;

pub type Models = HashMap<String, Vec<ModelPart>>;

/// `"model:palmera"` -> `Some("palmera")`.
pub fn model_name(kind: &str) -> Option<&str> {
    kind.strip_prefix("model:")
}

pub fn validate_models(models: &Models) -> Result<()> {
    for (name, parts) in models {
        if parts.is_empty() {
            bail!("El modelo '{name}' no tiene piezas");
        }
        for p in parts {
            for (i, cue) in p.playback.iter().enumerate() {
                if p.shape != PartShape::Glb {
                    bail!("Modelo '{name}': playback requiere una pieza GLB");
                }
                if !(cue.speed > 0.0 && cue.speed <= f32::MAX as f64)
                    || !(0.0..=f32::MAX as f64).contains(&cue.offset_secs)
                    || matches!(&cue.clip, ClipId::Name(n) if n.trim().is_empty())
                {
                    bail!("Modelo '{name}', playback[{i}]: clip, speed u offset_secs inválidos");
                }
                if i == 0 && (cue.at != 0 || cue.fade != 0) {
                    bail!("Modelo '{name}': playback debe empezar en 0 sin fundido");
                }
                if i > 0 {
                    let prev = &p.playback[i - 1];
                    if cue.at <= prev.at || cue.at - prev.at < prev.fade {
                        bail!("Modelo '{name}', playback[{i}]: tiempos no crecientes o fundidos solapados");
                    }
                }
            }
            if p.shape == PartShape::Glb {
                if p.file.as_deref().is_none_or(|f| !f.to_lowercase().ends_with(".glb")) {
                    bail!("El modelo '{name}' necesita en `file` la ruta de un archivo .glb");
                }
                if p.size.iter().any(|v| !(*v >= 0.0)) {
                    bail!("El modelo '{name}' tiene un tamaño negativo");
                }
                if !p.color.is_empty() || p.material != PartMaterial::Plain || p.bevel.is_some() || p.glow != 0.0 || p.taper != 0.0 {
                    bail!("El modelo '{name}': un .glb trae sus colores y materiales; quitar `color`, `material`, `bevel`, `glow` y `taper`");
                }
                continue;
            }
            if let Some(d) = p.density {
                let blades = d * p.size[0] * p.size[1];
                if p.shape != PartShape::Grass || !(d > 0.0) || blades > MAX_BLADES {
                    bail!("El modelo '{name}': `density` son hojas por metro cuadrado, solo con \"shape\": \"grass\", y como mucho {MAX_BLADES} hojas por pieza");
                }
            }
            if let Some(f) = &p.file {
                let f = f.to_lowercase();
                if p.shape != PartShape::Sheet || !(f.ends_with(".svg") || f.ends_with(".png")) {
                    bail!("El modelo '{name}': `file` solo se usa con \"shape\": \"glb\", o con \"sheet\" y un dibujo .svg o .png");
                }
            }
            if p.curl != 0.0 && (p.shape != PartShape::Sheet || p.curl.abs() > 340.0) {
                bail!("El modelo '{name}': `curl` son grados (hasta 340) y solo vale para \"shape\": \"sheet\"");
            }
            if p.size.iter().any(|v| !(*v > 0.0)) {
                bail!("El modelo '{name}' tiene una pieza con tamaño cero o negativo");
            }
            let hex = p.color.trim_start_matches('#');
            if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                bail!("El modelo '{name}' usa un color inválido: '{}'", p.color);
            }
        }
    }
    Ok(())
}

/// Every reference to `model:x` must exist, so a typo never renders as a placeholder box.
pub fn check_model_ref(models: &Models, kind: &str, who: &str) -> Result<()> {
    if let Some(m) = model_name(kind) {
        if !models.contains_key(m) {
            bail!("'{who}' usa el modelo '{m}', que no está en `models`");
        }
    }
    Ok(())
}

// ---------- Cinema 3D VFX: Puff, Trail, Cape, Motes ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PuffStyle {
    #[default]
    Burst,
    Stream,
    Ring,
}

fn puff_frames() -> u32 { 24 }
fn puff_count() -> u32 { 14 }
fn puff_radius() -> f64 { 0.24 }
fn puff_spread() -> f64 { 1.1 }
fn puff_rise() -> f64 { 0.75 }
fn puff_color() -> String { "e8e4dc".into() }

/// Stylized 3D volumetric smoke/dust clouds (`kind: "puff"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Puff<F> {
    #[serde(default)]
    pub style: PuffStyle,
    pub at: F,
    #[serde(default = "puff_frames")]
    pub frames: u32,
    #[serde(default = "puff_count")]
    pub count: u32,
    #[serde(default = "puff_radius")]
    pub radius: f64,
    #[serde(default = "puff_spread")]
    pub spread: f64,
    #[serde(default = "puff_rise")]
    pub rise: f64,
    #[serde(default = "puff_color")]
    pub color: String,
    #[serde(default)]
    pub glow: f64,
    #[serde(default = "one_u32")]
    pub seed: u32,
    #[serde(default)]
    pub amount: Track<F>,
}

fn one_u32() -> u32 { 1 }

impl Puff<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Puff<u32>> {
        check_hex(&self.color, who)?;
        if !(2..=600).contains(&self.frames) || !(1..=60).contains(&self.count) || !(self.radius > 0.0) {
            bail!("Puff '{who}': frames en 2..600, count en 1..60 y radius > 0");
        }
        Ok(Puff {
            style: self.style,
            at: frame(r, &self.at)?,
            frames: self.frames,
            count: self.count,
            radius: self.radius,
            spread: self.spread.max(0.0),
            rise: self.rise,
            color: self.color.clone(),
            glow: self.glow.max(0.0),
            seed: self.seed,
            amount: track(r, &self.amount)?,
        })
    }
}

fn trail_frames() -> u32 { 9 }
fn trail_width() -> f64 { 0.16 }
fn trail_color() -> String { "74d8ff".into() }
fn trail_glow() -> f64 { 2.6 }

/// Glowing 3D motion ribbon following an actor bone or weapon tip (`kind: "trail"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Trail<F> {
    /// `"Actor.bone"` (e.g., `"Hero.palm_r"`, `"Hero.torso"`).
    pub to: String,
    /// Local offset inside the bone (e.g. `[0, -0.85, 0]` for a held blade tip).
    #[serde(default)]
    pub offset: [f64; 3],
    #[serde(default = "trail_frames")]
    pub frames: u32,
    #[serde(default = "trail_width")]
    pub width: f64,
    #[serde(default = "trail_color")]
    pub color: String,
    #[serde(default = "trail_glow")]
    pub glow: f64,
    #[serde(default)]
    pub amount: Track<F>,
}

impl Trail<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, actors: &[String], who: &str) -> Result<Trail<u32>> {
        check_hex(&self.color, who)?;
        let ok = self.to.split_once('.').is_some_and(|(a, b)| actors.iter().any(|n| n == a) && TARGET_BONES.contains(&b));
        if !ok {
            bail!("Trail '{who}': `to` necesita \"Actor.hueso\" con hueso en {TARGET_BONES:?}");
        }
        if !(2..=36).contains(&self.frames) || !(self.width > 0.0) {
            bail!("Trail '{who}': frames en 2..36 y width > 0");
        }
        Ok(Trail {
            to: self.to.clone(),
            offset: self.offset,
            frames: self.frames,
            width: self.width,
            color: self.color.clone(),
            glow: self.glow.max(0.0),
            amount: track(r, &self.amount)?,
        })
    }
}

fn cape_width() -> f64 { 0.78 }
fn cape_length() -> f64 { 1.12 }
fn cape_flare() -> f64 { 1.38 }
fn cape_color() -> String { "8c1d2c".into() }
fn cape_wind() -> [f64; 2] { [0.25, 0.75] }

/// Deterministic flowing 3D cloth cape attached to an actor's shoulders (`kind: "cape"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cape {
    pub actor: String,
    #[serde(default = "cape_width")]
    pub width: f64,
    #[serde(default = "cape_length")]
    pub length: f64,
    #[serde(default = "cape_flare")]
    pub flare: f64,
    #[serde(default = "cape_color")]
    pub color: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim: Option<String>,
    #[serde(default = "cape_wind")]
    pub wind: [f64; 2],
    #[serde(default = "one")]
    pub billow: f64,
}

impl Cape {
    pub fn check(&self, actors: &[String], who: &str) -> Result<()> {
        check_hex(&self.color, who)?;
        if let Some(t) = &self.trim {
            check_hex(t, who)?;
        }
        if !actors.iter().any(|n| n == &self.actor) {
            bail!("Cape '{who}': actor desconocido '{}'", self.actor);
        }
        if !(self.width > 0.1 && self.length > 0.15 && self.flare > 0.3) {
            bail!("Cape '{who}': width, length y flare deben ser positivos");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotesStyle {
    #[default]
    Dust,
    Sparks,
    Petals,
}

fn motes_size() -> [f64; 3] { [6.0, 6.0, 3.2] }
fn motes_count() -> u32 { 65 }
fn motes_scale() -> f64 { 0.028 }
fn motes_color() -> String { "fff2cc".into() }
fn motes_glow() -> f64 { 1.6 }

/// Floating ambient 3D dust motes, glowing embers or drifting petals (`kind: "motes"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Motes<F> {
    #[serde(default)]
    pub style: MotesStyle,
    #[serde(default = "motes_size")]
    pub size: [f64; 3],
    #[serde(default = "motes_count")]
    pub count: u32,
    #[serde(default = "motes_scale")]
    pub scale: f64,
    #[serde(default = "one")]
    pub speed: f64,
    #[serde(default = "motes_color")]
    pub color: String,
    #[serde(default = "motes_glow")]
    pub glow: f64,
    #[serde(default = "one_u32")]
    pub seed: u32,
    #[serde(default)]
    pub amount: Track<F>,
}

impl Motes<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Motes<u32>> {
        check_hex(&self.color, who)?;
        if self.size.iter().any(|v| !(*v > 0.0)) || !(1..=400).contains(&self.count) || !(self.scale > 0.0) {
            bail!("Motes '{who}': size > 0, count en 1..400 y scale > 0");
        }
        Ok(Motes {
            style: self.style,
            size: self.size,
            count: self.count,
            scale: self.scale,
            speed: self.speed,
            color: self.color.clone(),
            glow: self.glow.max(0.0),
            seed: self.seed,
            amount: track(r, &self.amount)?,
        })
    }
}
