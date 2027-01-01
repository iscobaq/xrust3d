//! Life nobody has to key by hand (`"alive": 1` in the plan): eyes and heads that follow whoever is doing
//! something, small habits while waiting, doors on hinges, things that sway in the wind, and drawn accents.
//! Everything is worked out when the plan is compiled, so each frame stays a pure function of time.

use crate::flow::place;
use crate::motion::{is_zero, Action, ActionKind, Side, Track};
use crate::plan::{ActorPose, ResolvedActor, ResolvedShot, ResolvedStageProp, Rig};
use crate::time::{FrameRef, TimeResolver};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

// ---------- What a plan can say ----------

/// What someone looks at.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Watch {
    Point([f64; 3]),
    /// An actor, a prop or `"camera"`.
    Who(String),
}

fn hinge_frames() -> u32 {
    14
}
fn full() -> f64 {
    1.0
}

/// Where a leaf hangs from, seen from its front (the side that faces -Y).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HingeSide {
    #[default]
    Left,
    Right,
    /// A hatch or a mailbox lid.
    Top,
    Bottom,
}

/// A door, a window or a lid: it turns about its own edge, never about its middle.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Hinge<F> {
    #[serde(default)]
    pub side: HingeSide,
    /// `[[frame, degrees], ...]`: from that frame it goes to that opening. It starts closed.
    pub open: Vec<(F, f64)>,
    /// Frames each trip takes.
    #[serde(default = "hinge_frames")]
    pub frames: u32,
    /// How it was before the first trip.
    #[serde(default)]
    pub from: f64,
    /// 0 = a soft hinge, 1 = it is slammed and shakes.
    #[serde(default = "half")]
    pub force: f64,
}

fn half() -> f64 {
    0.4
}

/// Given way to the wind.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sway {
    /// 0.3 = indoors, 1 = a breeze, 3 = a storm.
    #[serde(default = "full")]
    pub amount: f64,
    /// Hangs from its top (a curtain, a sign, a lamp) instead of growing from its base.
    #[serde(default)]
    pub hangs: bool,
    /// Swings whole, like a lamp or a sign, instead of bending.
    #[serde(default)]
    pub stiff: bool,
    /// Optional pendulum length in metres, with its pivot at the top.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pendulum: Option<f64>,
    /// Seconds of one swing.
    #[serde(default = "sway_period")]
    pub period: f64,
    /// Where the wind goes to, in degrees: 0 = +X, 90 = +Y.
    #[serde(default)]
    pub to: f64,
}

fn sway_period() -> f64 {
    2.6
}

/// Accents drawn the way anime does them: solid shapes in the scene, never a filter over the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accent {
    /// Lines from the edges of the picture towards the middle.
    Focus,
    /// Lines that rush past, along `angle`.
    Speed,
    /// Spiky burst with a ring.
    Impact,
    /// Crescent left by a blow.
    Slash,
    /// Puffs from the floor: a landing, a skid, a start.
    Dust,
    /// Long curls of wind.
    Wind,
    /// Twinkles.
    Sparkle,
    // Marks beside the head.
    Sweat,
    Anger,
    Surprise,
    Doubt,
    Gloom,
}

impl Accent {
    pub fn on_lens(self) -> bool {
        matches!(self, Self::Focus | Self::Speed)
    }
    pub fn is_mark(self) -> bool {
        matches!(self, Self::Sweat | Self::Anger | Self::Surprise | Self::Doubt | Self::Gloom)
    }
}

/// For a prop of kind `accent`. It lasts from `at` for `frames`; without `window` nothing else is needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct AccentSpec<F> {
    #[serde(rename = "do")]
    pub kind: Accent,
    pub at: F,
    #[serde(default)]
    pub frames: Option<u32>,
    #[serde(default)]
    pub color: Option<String>,
    /// How many lines, puffs or twinkles; 1 = the usual.
    #[serde(default = "full")]
    pub amount: f64,
    /// Direction on the picture, in degrees.
    #[serde(default)]
    pub angle: f64,
}

impl AccentSpec<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<AccentSpec<u32>> {
        if !(0.1..=4.0).contains(&self.amount) || self.frames.is_some_and(|f| f < 3) {
            bail!("'{who}': en `accent`, `amount` va de 0.1 a 4 y `frames` es al menos 3");
        }
        if let Some(c) = &self.color {
            crate::motion::check_hex(c, who)?;
        }
        Ok(AccentSpec { kind: self.kind, at: r.resolve(&self.at)?.max(0) as u32, frames: self.frames, color: self.color.clone(), amount: self.amount, angle: self.angle })
    }
}

impl AccentSpec<u32> {
    /// Frames it lasts at `fps`.
    pub fn lasts(&self, fps: u32) -> u32 {
        let usual = match self.kind {
            Accent::Impact | Accent::Slash => 9,
            Accent::Dust => 20,
            Accent::Focus | Accent::Speed => 24,
            Accent::Sparkle => 30,
            Accent::Surprise => 26,
            Accent::Sweat | Accent::Anger | Accent::Doubt => 36,
            Accent::Wind | Accent::Gloom => 60,
        };
        self.frames.unwrap_or((usual * fps).div_ceil(30))
    }
}

impl Hinge<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<Hinge<u32>> {
        if self.frames < 3 || !(0.0..=1.0).contains(&self.force) || self.open.iter().map(|k| k.1).chain([self.from]).any(|d| d.abs() > 175.0) {
            bail!("'{who}': `hinge` abre como mucho 175 grados, `frames` es al menos 3 y `force` va de 0 a 1");
        }
        let mut open = self.open.iter().map(|(f, d)| Ok((r.resolve(f)?.max(0) as u32, *d))).collect::<Result<Vec<_>>>()?;
        open.sort_by_key(|k| k.0);
        if let Some(w) = open.windows(2).find(|w| w[1].0 < w[0].0 + self.frames) {
            bail!("'{who}': la puerta cambia de idea en f{} sin haber acabado de moverse desde f{}", w[1].0, w[0].0);
        }
        Ok(Hinge { side: self.side, open, frames: self.frames, from: self.from, force: self.force })
    }
}

impl Hinge<u32> {
    /// Degrees open at `frame`: it starts heavy, arrives with momentum, and gives a little at the end.
    pub fn angle(&self, frame: f64) -> f64 {
        let Some(i) = self.open.iter().rposition(|k| k.0 as f64 <= frame) else { return self.from };
        let to = self.open[i].1;
        let was = if i == 0 { self.from } else { self.open[i - 1].1 };
        let n = self.frames as f64;
        let t = (frame - self.open[i].0 as f64) / n;
        let trip = to - was;
        if t < 1.0 {
            // Slow to break away, fastest near the end when it is thrown.
            let soft = t * t * (3.0 - 2.0 * t);
            let hard = t.powf(1.9);
            return was + trip * (soft + (hard - soft) * self.force);
        }
        let late = (t - 1.0) * n / 30.0;
        let kick = trip * (0.02 + 0.09 * self.force) * (-late * 6.5).exp();
        let swing = (late * 13.0).sin();
        // Closed, the frame stops it: it can only bounce back open.
        if to == 0.0 { to - kick * swing.abs() * 0.55 } else { to + kick * swing }
    }
}

// ---------- Eyes and heads ----------

/// A place to look at, in the space of the set, and how much it matters.
pub type Gaze = Vec<(u32, [f64; 4])>;

/// Height of the eyes over the feet, for size 1.
const EYES: f64 = 1.95;
/// How much is looked at somebody nobody asked to look at.
const CASUAL: f64 = 0.55;

fn here(a: &ResolvedActor, f: u32) -> bool {
    a.window.is_none_or(|w| f >= w[0] && f < w[1])
}

fn eyes(a: &ResolvedActor, f: f64) -> [f64; 3] {
    let p = place(a, f);
    // Whoever sits, kneels or lies is lower.
    let low = a.actions.iter().any(|x| f >= x.at as f64 && f < x.end() as f64 && matches!(x.kind, ActionKind::SitFloor | ActionKind::Lie | ActionKind::Crawl | ActionKind::Kneel | ActionKind::FallBack | ActionKind::FallForward | ActionKind::Crouch));
    [p[0], p[1], p[2] + EYES * a.size * if low { 0.5 } else { 1.0 }]
}

fn yaw_at(a: &ResolvedActor, f: f64) -> f64 {
    let keys = a.poses.iter().filter_map(|(k, p)| p.yaw.map(|y| (*k as f64, y)));
    let mut now = a.yaw;
    for (k, y) in keys {
        if k > f + 4.0 {
            break;
        }
        now = y;
    }
    now
}

fn speed(a: &ResolvedActor, f: f64) -> f64 {
    let (p, q) = (place(a, f - 2.0), place(a, f + 2.0));
    (p[0] - q[0]).hypot(p[1] - q[1]) / 4.0 * a.fps as f64
}

/// How much somebody draws attention: a gesture that starts, a change of face, a run.
fn stir(b: &ResolvedActor, f: f64) -> f64 {
    let act = b.actions.iter().filter(|x| f >= x.at as f64 - 2.0 && f < x.end() as f64).map(|x| if matches!(x.kind, ActionKind::Sit | ActionKind::Lie | ActionKind::SitFloor | ActionKind::Carry) { 0.4 } else { 1.0 }).fold(0.0, f64::max);
    let face = b.faces.iter().any(|(k, _)| *k > 0 && f >= *k as f64 && f < *k as f64 + 24.0);
    act + if face { 0.5 } else { 0.0 } + (speed(b, f) / 3.0).min(0.9)
}

fn prop_at(p: &ResolvedStageProp, f: f64) -> [f64; 3] {
    let mut now = p.loc;
    let mut last: Option<(f64, [f64; 3])> = None;
    for (k, l) in p.poses.iter().filter_map(|(k, q)| q.loc.map(|l| (*k as f64, l))) {
        now = match last {
            _ if k <= f => l,
            Some((k0, l0)) => std::array::from_fn(|i| l0[i] + (l[i] - l0[i]) * (f - k0) / (k - k0)),
            None => l,
        };
        if k > f {
            break;
        }
        last = Some((k, l));
    }
    now
}

fn lens(shots: &[ResolvedShot], set: &str, f: f64) -> Option<[f64; 3]> {
    let s = shots.iter().find(|s| s.set == set && f >= s.start as f64 && f < s.end as f64)?;
    let i = s.camera.partition_point(|k| k.frame as f64 <= f).clamp(1, s.camera.len() - 1);
    let (a, b) = (&s.camera[i - 1], &s.camera[i]);
    let u = ((f - a.frame as f64) / (b.frame - a.frame).max(1) as f64).clamp(0.0, 1.0);
    Some(std::array::from_fn(|k| a.eye[k] + (b.eye[k] - a.eye[k]) * u))
}

fn noise(seed: f64, n: i64) -> f64 {
    ((seed * 91.7 + n as f64 * 12.9898).sin() * 43758.547).rem_euclid(1.0)
}

fn seed_of(name: &str) -> f64 {
    name.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) as f64 % 997.0 / 61.0
}

/// Works out where everybody looks, every tenth of a second.
fn gazes(actors: &[ResolvedActor], watch: &[Vec<(u32, Option<Watch>)>], shots: &[ResolvedShot], props: &[ResolvedStageProp], end: u32) -> Result<Vec<Gaze>> {
    let mut out = Vec::with_capacity(actors.len());
    for (a, asked) in actors.iter().zip(watch) {
        for w in asked.iter().filter_map(|w| w.1.as_ref()) {
            if let Watch::Who(n) = w {
                if n != "camera" && !actors.iter().any(|b| &b.name == n || &b.who == n) && !props.iter().any(|p| &p.name == n) {
                    bail!("'{}' mira a '{n}', que no es ningún personaje ni objeto", a.name);
                }
            }
        }
        let mut path: Gaze = Vec::new();
        if a.alive == 0.0 || a.flow == 0.0 {
            out.push(path);
            continue;
        }
        let step = (a.fps / 10).max(1);
        let [from, to] = a.window.unwrap_or([0, end]);
        let (seed, fps) = (seed_of(&a.name), a.fps as f64);
        let mut keep: Option<(usize, u32)> = None;
        let mut f = from;
        while f < to {
            let t = f as f64;
            let order = asked.iter().rev().find(|k| k.0 <= f).map(|k| &k.1);
            let seen = match order {
                Some(Some(Watch::Point(p))) => Some((*p, 1.0)),
                Some(Some(Watch::Who(n))) if n == "camera" => lens(shots, &a.set, t).map(|p| (p, 1.0)),
                Some(Some(Watch::Who(n))) => actors
                    .iter()
                    .find(|b| (&b.name == n || &b.who == n) && b.set == a.set && here(b, f))
                    .map(|b| eyes(b, t))
                    .or_else(|| props.iter().find(|p| &p.name == n && p.set == a.set).map(|p| prop_at(p, t)))
                    .map(|p| (p, 1.0)),
                // `null`: as they please.
                _ => {
                    let me = eyes(a, t);
                    let front = yaw_at(a, t);
                    let score = |b: &ResolvedActor| {
                        let p = eyes(b, t);
                        let (dx, dy) = (p[0] - me[0], p[1] - me[1]);
                        let far = dx.hypot(dy);
                        let off = (dx.atan2(-dy).to_degrees() - front + 180.0).rem_euclid(360.0) - 180.0;
                        if !(0.35..9.0).contains(&far) || off.abs() > 105.0 { 0.0 } else { (0.25 + stir(b, t)) * (1.3 - off.abs() / 150.0) / (1.0 + far * 0.22) }
                    };
                    let near = |i: usize| i < actors.len() && actors[i].set == a.set && actors[i].name != a.name && (actors[i].who != a.who || a.who.is_empty()) && here(&actors[i], f);
                    let best = (0..actors.len()).filter(|&i| near(i)).map(|i| (i, score(&actors[i]))).max_by(|x, y| x.1.total_cmp(&y.1)).filter(|b| b.1 > 0.0);
                    // Attention does not flicker between two people.
                    keep = match (keep.filter(|k| near(k.0) && score(&actors[k.0]) > 0.0), best) {
                        (Some(k), Some(b)) if b.0 != k.0 && (f - k.1) as f64 > fps * 0.8 && b.1 > 1.35 * score(&actors[k.0]) => Some((b.0, f)),
                        (Some(k), _) => Some(k),
                        (None, b) => b.map(|b| (b.0, f)),
                    };
                    keep.map(|(i, _)| {
                        // Nobody stares: now and then the eyes go elsewhere, unless something is going on.
                        let turn = t / fps / (2.4 + 1.6 * noise(seed, 3)) + seed;
                        let away = turn.fract() > 0.74 && noise(seed, turn.floor() as i64) > 0.35 && stir(&actors[i], t) < 0.5;
                        let w = if away { 0.12 } else { CASUAL } * if speed(a, t) > 2.5 { 0.5 } else { 1.0 };
                        (eyes(&actors[i], t), w * a.alive.min(1.4))
                    })
                }
            };
            let (p, w) = seen.unwrap_or_else(|| (path.last().map_or([0.0; 3], |k| [k.1[0], k.1[1], k.1[2]]), 0.0));
            path.push((f, [p[0], p[1], p[2], w]));
            f += step;
        }
        out.push(if path.iter().all(|k| k.1[3] == 0.0) { Vec::new() } else { path });
    }
    Ok(out)
}

// ---------- Habits ----------

const HABITS: [ActionKind; 6] = [ActionKind::ShiftWeight, ActionKind::Straps, ActionKind::RollShoulders, ActionKind::HandHip, ActionKind::FootTap, ActionKind::Scratch];

/// Stretches in which somebody already does something with the body.
fn busy(a: &ResolvedActor, end: u32) -> Vec<[u32; 2]> {
    let pad = a.fps / 3;
    let mut out: Vec<[u32; 2]> = a.actions.iter().map(|x| [x.at.saturating_sub(pad), x.end() + pad]).collect();
    let moves = |p: &ActorPose, q: &ActorPose| {
        let far = |x: Option<[f64; 3]>, y: Option<[f64; 3]>, lim: f64| x.zip(y).is_some_and(|(x, y)| (0..3).any(|i| (x[i] - y[i]).abs() > lim));
        far(p.loc, q.loc, 0.08) || far(p.torso, q.torso, 6.0) || far(p.arm_l, q.arm_l, 10.0) || far(p.arm_r, q.arm_r, 10.0) || p.hand_l_target.or(p.hand_r_target).or(q.hand_l_target).or(q.hand_r_target).is_some()
    };
    out.extend(a.poses.windows(2).filter(|w| moves(&w[0].1, &w[1].1)).map(|w| [w[0].0.saturating_sub(pad), w[1].0 + pad]));
    out.push([end, end]);
    out.sort_unstable();
    out
}

/// Fills long waits with small habits, none twice in a row and none at the same time as a neighbour's.
fn habits(actors: &mut [ResolvedActor], end: u32) {
    let mut taken: Vec<(String, u32, ActionKind)> = Vec::new();
    for a in actors.iter_mut().filter(|a| a.alive > 0.0 && a.flow > 0.0 && a.rig == Rig::Articulated) {
        let tick = a.fps as f64 / 30.0;
        let [from, to] = a.window.unwrap_or([0, end]);
        let seed = seed_of(&a.name);
        let mut made = Vec::new();
        let (mut free, mut n, mut last) = (from, 0_i64, None);
        for [b0, b1] in busy(a, to) {
            loop {
                let wait = ((26.0 + 34.0 * noise(seed, n)) * tick) as u32;
                let long = ((38.0 + 26.0 * noise(seed, n + 50)) * tick) as u32;
                let at = free + wait;
                if at + long + (10.0 * tick) as u32 > b0.min(to) {
                    break;
                }
                // A custom floor pose must never be replaced by a standing idle.
                let seated=a.poses.iter().rev().filter(|(f,_)|*f<=at)
                    .find_map(|(_,p)|p.legs).is_some_and(|legs|legs.iter().all(|v|*v < -55.0));
                if seated {free=at+long;n+=1;continue;}
                let arms_used = a.props.iter().any(|p| p.window.is_none_or(|w| at < w[1] && at + long > w[0]))
                    || a.poses.iter().rev().find(|(k, p)| *k <= at && p.arm_l.or(p.arm_r).is_some()).is_some_and(|(_, p)| p.arm_l.into_iter().chain(p.arm_r).any(|v| v[0].abs() > 18.0));
                let start = (noise(seed, n + 100) * 6.0) as usize;
                let pick = (0..6).map(|i| HABITS[(start + i) % 6]).find(|k| {
                    let hands = !matches!(k, ActionKind::ShiftWeight | ActionKind::FootTap | ActionKind::RollShoulders);
                    Some(*k) != last && !(hands && arms_used) && !taken.iter().any(|(s, f, o)| s == &a.set && o == k && f.abs_diff(at) < (70.0 * tick) as u32)
                });
                if let Some(kind) = pick {
                    taken.push((a.set.clone(), at, kind));
                    last = Some(kind);
                    made.push(Action { kind, at, frames: long, side: if noise(seed, n + 200) > 0.5 { Side::R } else { Side::L }, target: None, reps: 2, until: None });
                }
                n += 1;
                free = at + long + ((34.0 + 50.0 * noise(seed, n + 300)) * tick) as u32;
            }
            free = free.max(b1);
        }
        a.actions.extend(made);
    }
}

/// Everything `alive` adds to a compiled plan.
pub(crate) fn enliven(actors: &mut [ResolvedActor], watch: &[Vec<(u32, Option<Watch>)>], shots: &[ResolvedShot], props: &[ResolvedStageProp], end: u32) -> Result<()> {
    if actors.iter().all(|a| a.alive == 0.0) {
        return Ok(());
    }
    let paths = gazes(actors, watch, shots, props, end)?;
    for (a, g) in actors.iter_mut().zip(paths) {
        a.gaze = g;
    }
    habits(actors, end);
    Ok(())
}

pub(crate) fn is_one(v: &f64) -> bool {
    *v == 1.0
}

/// Share of a shot track that is not zero; used by the reviewer.
pub fn lasts(t: &Track<u32>) -> bool {
    t.iter().any(|k| !is_zero(&k.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn door(v: serde_json::Value) -> Result<Hinge<u32>> {
        serde_json::from_value::<Hinge<FrameRef>>(v)?.resolve(&TimeResolver::new(&[], &[]), "x")
    }

    #[test]
    fn a_door_starts_shut_arrives_and_never_goes_through_its_frame() {
        let h = door(serde_json::json!({"open": [[30, 100], [90, 0]], "force": 1})).unwrap();
        assert_eq!((h.angle(0.0), h.angle(30.0)), (0.0, 0.0));
        assert!(h.angle(44.0) > 99.0 && (h.angle(89.0) - 100.0).abs() < 1.0);
        assert!((0..400).all(|f| h.angle(f as f64 * 0.5) >= -1e-9), "the leaf goes through the frame");
        assert!((90..120).any(|f| f > 104 && h.angle(f as f64) > 1.0), "no bounce");
        assert!(h.angle(170.0).abs() < 0.05);
        // No jumps.
        assert!((0..800).all(|i| (h.angle(i as f64 * 0.25 + 0.25) - h.angle(i as f64 * 0.25)).abs() < 5.0));
        assert!(door(serde_json::json!({"open": [[30, 100], [35, 0]]})).is_err());
        assert!(door(serde_json::json!({"open": [[30, 300]]})).is_err());
    }
}
