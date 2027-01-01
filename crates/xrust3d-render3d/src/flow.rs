//! Fluid acting (`"flow": 1` in the plan).
//!
//! The classic evaluator eases every segment from rest to rest, so a body stops at each pose. Here the
//! keys are the path instead: a continuous curve goes through them and every body part follows it like a
//! damped spring of its own weight. One convolution gives the four things an animator adds by hand:
//! a small move the other way before a big one, passing the pose and settling back, head first and
//! forearms last, and speed that never jumps. Being a pure function of time it needs no state.

use crate::acting::{act, style, Ctx, Gesture, Legs};
use crate::anim::{name_phase, smootherstep};
use crate::rig::Build;
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;
use xrust3d_core::motion::{Action, ActionKind, Side};
use xrust3d_core::plan::{ActorPose, ResolvedActor};

pub(crate) type Keys<const N: usize> = Vec<(f32, [f32; N])>;

// ---------- Curve ----------

/// Continuous curve through the keys. It glides to a stop at holds and reversals and enters or leaves
/// moving only at the ends of `span`, where a cut hides the rest of the action.
pub(crate) fn curve<const N: usize>(keys: &Keys<N>, f: f32, default: [f32; N], span: (f32, f32)) -> [f32; N] {
    let n = keys.len();
    if n == 0 {
        return default;
    }
    if f <= keys[0].0 {
        return keys[0].1;
    }
    if f >= keys[n - 1].0 {
        return keys[n - 1].1;
    }
    let i = keys.partition_point(|k| k.0 <= f) - 1;
    let ((f0, p0), (f1, p1)) = (keys[i], keys[i + 1]);
    let dt = f1 - f0;
    if dt <= 2.05 {
        return if f - f0 >= dt * 0.5 { p1 } else { p0 };
    }
    let slope = |a: usize, axis: usize| (keys[a + 1].1[axis] - keys[a].1[axis]) / (keys[a + 1].0 - keys[a].0).max(1e-3);
    let snap = |a: usize| keys[a + 1].0 - keys[a].0 <= 2.05;
    let tangent = |k: usize, axis: usize| -> f32 {
        let before = (k > 0 && !snap(k - 1)).then(|| slope(k - 1, axis));
        let after = (k + 1 < n && !snap(k)).then(|| slope(k, axis));
        match (before, after) {
            (Some(a), Some(b)) if a * b > 0.0 => 2.0 * a * b / (a + b),
            (None, Some(b)) if k > 0 || keys[k].0 <= span.0 + 1.0 => b,
            (Some(a), None) if k + 1 < n || keys[k].0 >= span.1 - 2.0 => a,
            _ => 0.0,
        }
    };
    let u = (f - f0) / dt;
    let (u2, u3) = (u * u, u * u * u);
    std::array::from_fn(|x| {
        (2.0 * u3 - 3.0 * u2 + 1.0) * p0[x] + (u3 - 2.0 * u2 + u) * dt * tangent(i, x) + (3.0 * u2 - 2.0 * u3) * p1[x] + (u3 - u2) * dt * tangent(i + 1, x)
    })
}

fn keys<const N: usize>(a: &ResolvedActor, get: impl Fn(&ActorPose) -> Option<[f64; N]>) -> Keys<N> {
    a.poses.iter().filter_map(|(k, p)| get(p).map(|v| (*k as f32, v.map(|x| x as f32)))).collect()
}

/// Turns along the short way, without the 360° jump.
fn yaw_keys(a: &ResolvedActor) -> Keys<1> {
    let mut out = keys(a, |p| p.yaw.map(|y| [y]));
    for i in 1..out.len() {
        let d = (out[i].1[0] - out[i - 1].1[0] + 180.0).rem_euclid(360.0) - 180.0;
        out[i].1[0] = out[i - 1].1[0] + d;
    }
    out
}

// ---------- Weight ----------

const PAST: i32 = 13;
const AHEAD: i32 = 9;
const TAPS: usize = (PAST + AHEAD + 1) as usize;
type Kernel = [f32; TAPS];

/// `omega` is how light the part is, `damp` how soon it stops swinging, `lead` how many frames before
/// the pose it sets off and `wind` how much it first goes the other way.
fn kernel(omega: f32, damp: f32, lead: f32, wind: f32) -> Kernel {
    let wd = omega * (1.0 - damp * damp).sqrt();
    let mut k = [0.0; TAPS];
    for (i, w) in k.iter_mut().enumerate() {
        // Average over the frame: the response is steep where it begins.
        for q in 0..8 {
            let s = (lead - (i as i32 - PAST) as f32 + (q as f32 - 3.5) / 8.0) / 30.0;
            if s > 0.0 {
                *w += (-damp * omega * s).exp() * (wd * s).sin();
            }
        }
    }
    let sum: f32 = k.iter().sum();
    let bump = |i: usize| (-((i as i32 - PAST) as f32 - lead - 3.6).powi(2) / 4.5).exp();
    let bumps: f32 = (0..TAPS).map(bump).sum();
    for (i, w) in k.iter_mut().enumerate() {
        *w = *w / sum * (1.0 + wind) - bump(i) / bumps * wind;
    }
    k
}

struct Weights {
    head: Kernel,
    torso: Kernel,
    arm: Kernel,
    elbow: Kernel,
    yaw: Kernel,
}

fn weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights {
        head: kernel(17.0, 0.58, 4.0, 0.05),
        torso: kernel(15.0, 0.60, 2.8, 0.10),
        arm: kernel(15.0, 0.50, 1.7, 0.09),
        elbow: kernel(14.0, 0.44, 0.4, 0.0),
        yaw: kernel(17.0, 0.82, 2.9, 0.0),
    })
}

/// Stretch of continuous action around `frame`: between jumps of place, inside the actor's window.
fn span(a: &ResolvedActor, loc: &Keys<3>, frame: f32) -> (f32, f32) {
    let mut s = a.window.map_or((0.0, f32::MAX), |[x, y]| (x as f32, y as f32));
    for w in loc.windows(2) {
        let jump = w[1].0 - w[0].0 <= 2.05 && Vec3::from(w[0].1).distance(Vec3::from(w[1].1)) > 0.25;
        if jump && w[1].0 <= frame {
            s.0 = s.0.max(w[1].0);
        } else if jump {
            s.1 = s.1.min(w[1].0);
        }
    }
    s
}

// ---------- Gestures ----------

/// What a gesture does `t` frames after it starts.
fn gesture(a: &Action<u32>, t: f32, k: &Ctx) -> Gesture {
    let total = (a.end() - a.at) as f32;
    let mut g = Gesture::default();
    if t <= 0.0 || t >= total {
        return g;
    }
    let ramp = |r: f32| smootherstep(t / r.min(total * 0.35)) * smootherstep((total - t) / (r * 1.4).min(total * 0.4));
    let u = t / total;
    let beat = TAU * (t / a.frames as f32) * a.reps as f32;
    let (main, other) = if a.side == Side::R { (1, 0) } else { (0, 1) };
    let s = if a.side == Side::R { 1.0 } else { -1.0 };
    let both = |g: &mut Gesture, w: f32, arm: [f32; 3], elbow: f32| (g.weight, g.arm, g.elbow) = ([w; 2], [arm; 2], [elbow; 2]);
    match a.kind {
        ActionKind::Knock | ActionKind::Kneel => {}
        ActionKind::Talk => {
            let e = ramp(6.0);
            g.weight[main] = e;
            g.arm[main] = [-50.0 - 20.0 * beat.sin(), -12.0 - 9.0 * (beat * 0.5).cos(), 0.0];
            g.elbow[main] = 66.0 + 26.0 * beat.cos();
            g.weight[other] = e * 0.75;
            g.arm[other] = [-30.0 - 12.0 * (beat * 0.5 + 0.8).sin(), -8.0, 0.0];
            g.elbow[other] = 58.0 + 16.0 * (beat * 0.5).cos();
            g.torso = [3.0 + 3.6 * beat.sin(), 2.2 * (beat * 0.5).sin(), -5.5 * s * (beat * 0.5).cos()].map(|v| v * e);
            g.head = [4.5 * (beat + 0.6).sin(), 3.5 * (beat * 0.5 + 0.4).sin(), 5.0 * s * (beat * 0.5).sin()].map(|v| v * e);
        }
        ActionKind::Point => {
            let e = ramp(6.0);
            g.weight[main] = e;
            g.arm[main] = [-90.0, -4.0, 0.0];
            g.elbow[main] = 4.0;
            g.torso = [6.0 * e, 0.0, 13.0 * s * e];
            g.head = [-3.0 * e, 0.0, -9.0 * s * e];
        }
        ActionKind::Startle => {
            // Fast in, slow out.
            let e = smootherstep(t / 4.0) * smootherstep((total - t) / (total * 0.55));
            both(&mut g, e, [-66.0, -26.0, 0.0], 74.0);
            let shiver = (t * 2.4).sin() * (-t / 9.0).exp();
            g.torso = [-14.0 * e + 2.0 * shiver, 0.0, 2.5 * shiver];
            g.head = [-9.0 * e, 0.0, 3.0 * shiver];
            g.hop = 0.13 * (PI * (t / 8.0).min(1.0)).sin();
            g.crouch = 0.4 * smootherstep((t - 7.0) / 2.0) * smootherstep((14.0 - t) / 5.0);
        }
        ActionKind::Laugh => {
            let e = ramp(7.0);
            both(&mut g, e, [-40.0 - 5.0 * beat.sin(), 14.0, 0.0], 92.0);
            g.torso = [-5.0 + 7.0 * (beat * 0.33).sin() + 2.6 * beat.sin(), 2.5 * (beat * 0.33).cos(), 0.0].map(|v| v * e);
            g.head = [-11.0 + 5.0 * beat.sin(), 4.0 * (beat * 0.33).sin(), 0.0].map(|v| v * e);
            g.hop = 0.012 * (0.5 + 0.5 * beat.sin()) * e;
        }
        ActionKind::Nod => {
            let e = ramp(4.0);
            g.head[0] = 15.0 * beat.sin().max(-0.35) * e;
            g.torso[0] = 3.5 * beat.sin() * e;
        }
        ActionKind::Deny => {
            let e = ramp(4.0);
            g.head = [3.0 * e, 0.0, 25.0 * beat.sin() * e];
            g.torso[2] = -5.0 * beat.sin() * e;
        }
        ActionKind::Shrug => {
            let e = ramp(7.0);
            both(&mut g, e, [-26.0, -30.0, 0.0], 82.0);
            g.torso[0] = -4.0 * e;
            g.head = [2.0 * e, 11.0 * s * e, 0.0];
        }
        ActionKind::Wave => {
            let e = ramp(7.0);
            // Above the shoulder, opening sideways changes sign.
            g.weight[main] = e;
            g.arm[main] = [-156.0, 12.0 + 17.0 * beat.sin(), 0.0];
            g.elbow[main] = 22.0 - 12.0 * beat.sin();
            g.torso[1] = (-3.5 * s + 2.0 * beat.sin()) * e;
            g.head[1] = 5.0 * s * e;
        }
        ActionKind::Jump => {
            // A third crouching, the flight, and a third landing.
            let fly = ((u - 0.28) / 0.44).clamp(0.0, 1.0);
            g.hop = 0.62 * 4.0 * fly * (1.0 - fly);
            let down = |c: f32, r: f32| smootherstep(1.0 - (u - c).abs() / r);
            g.crouch = down(0.20, 0.19) + 0.85 * down(0.79, 0.16);
            let up = smootherstep((u - 0.24) / 0.12) * smootherstep((0.80 - u) / 0.2);
            let e = ramp(4.0);
            both(&mut g, e, [34.0 * down(0.18, 0.2) - 148.0 * up, -10.0 * (1.0 - 2.0 * up), 0.0], 26.0);
            g.torso[0] = 15.0 * g.crouch - 6.0 * up;
            g.head[0] = -11.0 * up - 6.0 * g.crouch;
        }
        ActionKind::LookAround => {
            let e = ramp(5.0);
            // Looks, waits, looks: a stepped sweep, never a pendulum.
            let sweep = (beat.sin() * 2.2).clamp(-1.0, 1.0);
            g.head = [-2.0 * e, 0.0, 40.0 * s * sweep * e];
            g.torso[2] = 13.0 * s * sweep * e;
        }
        ActionKind::Sigh => {
            let (rise, fall) = (smootherstep(u / 0.32) * smootherstep((0.55 - u) / 0.2), smootherstep((u - 0.36) / 0.25) * smootherstep((1.0 - u) / 0.22));
            g.torso[0] = -6.0 * rise + 10.0 * fall;
            g.head[0] = -7.0 * rise + 15.0 * fall;
            g.weight = [0.8 * rise.max(fall); 2];
            g.arm = [[-9.0 * rise, -10.0 * rise - 2.0, 0.0]; 2];
            g.elbow = [10.0; 2];
        }
        _ => return act(a, t, total, k),
    }
    g
}

/// The same with the size the actor gives to every gesture.
fn acted(a: &ResolvedActor, x: &Action<u32>, t: f32, k: &Ctx) -> Gesture {
    let mut g = gesture(x, t, k);
    if x.kind == ActionKind::SitFloor {
        // When the take ends seated there is no stand-up beat. Preserve keyed arms.
        let [first,last]=a.window.unwrap_or([0,u32::MAX]);
        let total=(x.end()-x.at) as f32;
        let mut sample=t;
        if x.at<=first && x.until.is_some() && t>=0.0 {sample=sample.max(total*0.45);}
        if x.end()>=last && t<total {sample=sample.min(total*0.55);}
        if sample!=t {g=gesture(x,sample,k);}
        for i in 0..2 {
            if a.poses.iter().any(|(f,p)| *f<x.end() && (if i==0{p.arm_l}else{p.arm_r}).is_some_and(|arm|arm.iter().any(|v|v.abs()>8.0))){
                g.weight[i]=0.0;
            }
        }
    }
    if a.energy != 1.0 {
        let e = a.energy as f32;
        // Hands go where they have to go; the body around them does more or less.
        g.torso = g.torso.map(|v| (v * e).clamp(-v.abs().max(52.0), v.abs().max(52.0)));
        g.head = g.head.map(|v| (v * e).clamp(-v.abs().max(44.0), v.abs().max(44.0)));
        g.hop *= e;
        g.legs.sag *= e.min(1.4);
    }
    g
}

/// What the actions need to know about whoever does them.
fn context(a: &ResolvedActor, x: &Action<u32>) -> Ctx {
    let floor = a.poses.iter().rev().filter(|(f, _)| *f <= x.at).find_map(|(_, p)| p.loc).unwrap_or(a.loc)[2];
    Ctx { build: Build::of_actor(a), tick: a.fps as f32 / 30.0, seat: x.target.map(|t| ((t[2] - floor) / a.size) as f32) }
}

/// Height added by gestures and how crouched they leave the body.
fn hop(a: &ResolvedActor, gestures: &[(&Action<u32>, Ctx)], f: f32) -> (f32, f32) {
    gestures.iter().fold((0.0, 0.0), |(h, c), (x, k)| {
        let g = acted(a, x, f - x.at as f32, k);
        (h + g.hop, c + g.crouch)
    })
}

/// Hips, knees and whole-body motion of every action at once, with the seat of whoever sits.
fn lower(a: &ResolvedActor, gestures: &[(&Action<u32>, Ctx)], f: f32) -> (Legs, [f32; 2], Option<[f64; 3]>) {
    let (mut l, mut shake, mut snap, mut seat) = (Legs { stance: true, ..Default::default() }, 0.0_f32, 0.0_f32, None);
    for (x, k) in gestures {
        let g = acted(a, x, f - x.at as f32, k);
        (shake, snap) = (shake.max(g.shake), snap.max(g.snap));
        let g = g.legs;
        if g.weight > 0.0 {
            (l.hips, l.knees) = (mix(l.hips, g.hips, g.weight), mix(l.knees, g.knees, g.weight));
            l.weight = 1.0 - (1.0 - l.weight) * (1.0 - g.weight);
            l.stance &= g.stance;
        }
        l.sag += g.sag;
        l.pitch += g.pitch;
        l.roll += g.roll;
        l.spin += g.spin;
        l.fwd += g.fwd;
        l.side += g.side;
        l.settle = l.settle.max(g.settle);
        l.pivot = l.pivot.max(g.pivot);
        if g.seat > l.seat {
            (l.seat, seat) = (g.seat, x.target);
        }
    }
    (l, [shake, snap], seat)
}

// ---------- The body ----------

pub(crate) struct Body {
    /// Where the current stretch of continuous action began: nothing before it matters.
    pub since: f32,
    pub loc: Vec3,
    pub yaw: f32,
    pub root_rot: [f32; 2],
    pub torso: [f32; 3],
    pub head: [f32; 3],
    pub arm_l: [f32; 3],
    pub arm_r: [f32; 3],
    pub elbows: [f32; 2],
    pub legs: [f32; 2],
    pub knees: [f32; 2],
    pub foot_lift: [f32; 2],
    /// Taller and thinner above zero, flattened below.
    pub squash: f32,
    /// How much the thighs tuck in under a bent waist, 0..0.15.
    pub tuck: f32,
    /// Rests on whatever touches the floor first, 0..1.
    pub settle: f32,
    /// Height of the torso origin over a seat, and how much it counts.
    pub seat: Option<(f32, f32)>,
    /// Where the eyes look inside the face: right and up, -1..1.
    pub gaze: [f32; 2],
}

#[derive(Clone, Copy)]
struct Upper {
    torso: [f32; 3],
    head: [f32; 3],
    arms: [[f32; 3]; 2],
    elbows: [f32; 2],
}

fn hash01(seed: f32, n: i32) -> f32 {
    ((seed * 91.7 + n as f32 * 12.9898).sin() * 43758.547).rem_euclid(1.0)
}

fn mix<const N: usize>(a: [f32; N], b: [f32; N], w: f32) -> [f32; N] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * w)
}

pub(crate) fn body(a: &ResolvedActor, frame: f32) -> Body {
    // The smoothing filters were authored at 30 Hz. Space the taps in seconds.
    let tick = a.fps as f32 / 30.0;
    let base = a.loc.map(|v| v as f32);
    let loc_keys = keys(a, |p| p.loc);
    let span = span(a, &loc_keys, frame);
    let (since, until) = span;
    let yaws = yaw_keys(a);
    let place = |f: f32| Vec3::from(curve(&loc_keys, f.clamp(since, (until - 1.0).max(since)), base, span));

    let (torso, head, arm_l, arm_r) = (keys(a, |p| p.torso), keys(a, |p| p.head), keys(a, |p| p.arm_l), keys(a, |p| p.arm_r));
    let elbows = keys(a, |p| p.elbows);
    let gestures: Vec<(&Action<u32>, Ctx)> = a.actions.iter().filter(|x| x.kind.is_gesture()).map(|x| (x, context(a, x))).collect();
    let was = a.carry.as_ref().filter(|_| a.window.is_some_and(|w| w[0] as f32 == since)).map(|c| {
        let get = |v: Option<[f64; 3]>| v.unwrap_or([0.0; 3]).map(|x| x as f32);
        Upper { torso: get(c.torso), head: get(c.head), arms: [get(c.arm_l), get(c.arm_r)], elbows: c.elbows.unwrap_or([9.0; 2]).map(|x| x as f32) }
    });

    // The pose the keys and gestures ask for at one instant.
    let asked = |f: f32| -> Upper {
        let mut p = Upper {
            torso: curve(&torso, f, [0.0; 3], span),
            head: curve(&head, f, [0.0; 3], span),
            arms: [curve(&arm_l, f, [0.0; 3], span), curve(&arm_r, f, [0.0; 3], span)],
            elbows: curve(&elbows, f, [9.0; 2], span),
        };
        if !a.mood.is_empty() {
            let m = style(&a.mood, f, tick);
            p.torso[0] += m.torso;
            p.head[0] += m.head;
            for (i, mirror) in [(0, -1.0), (1, 1.0)] {
                // Busy arms keep the pose they were given.
                let free = 1.0 - smootherstep((p.arms[i][0].abs() - 14.0) / 30.0);
                p.arms[i][0] += m.arm * free;
                p.arms[i][1] += m.open * mirror * free;
                p.elbows[i] += m.elbow * free;
            }
        }
        for (x, k) in &gestures {
            let g = acted(a, x, f - x.at as f32, k);
            for i in 0..3 {
                p.torso[i] += g.torso[i];
                p.head[i] += g.head[i];
            }
            for i in 0..2 {
                let mirror = if i == 1 { 1.0 } else { -1.0 };
                p.arms[i] = mix(p.arms[i], [g.arm[i][0], g.arm[i][1] * mirror, g.arm[i][2] * mirror], g.weight[i]);
                p.elbows[i] += (g.elbow[i] - p.elbows[i]) * g.weight[i];
            }
        }
        if let Some(was) = was {
            let w = smootherstep((f - since) / (9.0 * tick));
            p.torso = mix(was.torso, p.torso, w);
            p.head = mix(was.head, p.head, w);
            p.arms = [mix(was.arms[0], p.arms[0], w), mix(was.arms[1], p.arms[1], w)];
            p.elbows = mix(was.elbows, p.elbows, w);
        }
        p
    };
    // Outside the span the action goes on as it was going, for a moment.
    let edge = until - 1.0;
    let carried = was.is_some();
    let ask = |f: f32| -> Upper {
        let (at, step, over) = if f < since && !carried { (since, 1.0, (f - since).max(-6.0)) } else if f > edge { (edge, -1.0, -(f - edge).min(6.0)) } else { return asked(f.max(since)) };
        let (p, q) = (asked(at), asked((at + step).clamp(since, edge.max(since))));
        let go = |a: [f32; 3], b: [f32; 3]| mix(a, b, over);
        Upper { torso: go(p.torso, q.torso), head: go(p.head, q.head), arms: [go(p.arms[0], q.arms[0]), go(p.arms[1], q.arms[1])], elbows: mix(p.elbows, q.elbows, over) }
    };

    // Nothing to filter when every key and gesture near this instant is the same.
    let (lo, hi) = (frame - PAST as f32 * tick, frame + AHEAD as f32 * tick);
    let still = |ks: &[f32]| !ks.iter().any(|k| *k > lo && *k < hi) && !(ks.iter().any(|k| *k <= lo) && ks.iter().any(|k| *k >= hi));
    let times: Vec<f32> = a.poses.iter().filter(|(_, p)| p.torso.or(p.head).or(p.arm_l).or(p.arm_r).is_some() || p.elbows.is_some()).map(|(k, _)| *k as f32).collect();
    let calm = still(&times) && !gestures.iter().any(|(x, _)| (x.at as f32) < hi && x.end() as f32 > lo) && !a.mood.iter().any(|m| m.0 as f32 > lo - 16.0 * tick && (m.0 as f32) < hi) && !(carried && frame - since < 24.0 * tick);

    let w = weights();
    let (body, [mut shake, snap], seat) = lower(a, &gestures, frame);
    let mut p = ask(frame);
    let raw = p;
    if !calm {
        let samples: [Upper; TAPS] = std::array::from_fn(|i| ask(frame + (i as i32 - PAST) as f32 * tick));
        let sum = |k: &Kernel, get: &dyn Fn(&Upper) -> f32| samples.iter().zip(k).map(|(s, w)| get(s) * w).sum::<f32>();
        for i in 0..3 {
            p.torso[i] = sum(&w.torso, &|s| s.torso[i]);
            p.head[i] = sum(&w.head, &|s| s.head[i]);
            for side in 0..2 {
                p.arms[side][i] = sum(&w.arm, &|s| s.arms[side][i]);
            }
        }
        for side in 0..2 {
            p.elbows[side] = sum(&w.elbow, &|s| s.elbows[side]);
        }
        if snap > 0.0 {
            p = Upper {
                torso: mix(p.torso, raw.torso, snap),
                head: mix(p.head, raw.head, snap),
                arms: std::array::from_fn(|i| mix(p.arms[i], raw.arms[i], snap)),
                elbows: mix(p.elbows, raw.elbows, snap),
            };
        }
    }
    let Upper { mut torso, mut head, arms: [mut arm_l, mut arm_r], mut elbows } = p;

    let yaw_at = |f: f32| curve(&yaws, f.clamp(since, edge.max(since)), [a.yaw as f32], span)[0];
    let yaw = if yaws.len() < 2 { yaw_at(frame) } else { w.yaw.iter().enumerate().map(|(i, k)| yaw_at(frame + (i as i32 - PAST) as f32 * tick) * k).sum() };
    let mood = style(&a.mood, frame, tick);
    shake = shake.max(mood.shake);
    let mut root_rot = curve(&keys(a, |p| p.root_rot), frame, [0.0; 2], span);
    let mut legs = curve(&keys(a, |p| p.legs), frame, [0.0; 2], span);
    let mut knees = curve(&keys(a, |p| p.knees), frame, [0.0; 2], span);
    let mut loc = place(frame);
    let mut foot_lift = [0.0; 2];
    if body.pitch != 0.0 || body.roll != 0.0 {
        root_rot[0] = (root_rot[0] + body.pitch + 180.0).rem_euclid(360.0) - 180.0;
        root_rot[1] += body.roll;
    }

    let lying = smootherstep((root_rot[0].abs().max(root_rot[1].abs()) - 10.0) / 30.0);
    let up = 1.0 - lying;

    // Turning starts in the eyes; the chest comes next and the feet step round.
    let ahead = yaw_at(frame + 6.0 * tick) - yaw_at(frame + tick);
    head[2] += (ahead * 0.75).clamp(-34.0, 34.0) * up;
    torso[2] += ((yaw_at(frame + 3.0 * tick) - yaw_at(frame)) * 0.5).clamp(-14.0, 14.0) * up;

    // Weight: lean into every start and turn, and back when braking.
    let vel = |f: f32| (place(f + 1.5 * tick) - place(f - 1.5 * tick)) * 10.0;
    let moving = loc_keys.len() > 1;
    let v = if moving { vel(frame) } else { Vec3::ZERO };
    if moving && v.length() < 14.0 {
        let acc = ((vel(frame + 3.0 * tick) - vel(frame - 3.0 * tick)) * 5.0).truncate();
        let (s, c) = yaw.to_radians().sin_cos();
        let k = (1.0 - Vec2::new(v.x, v.y).length() / 14.0).max(0.0) * up;
        torso[0] += (acc.dot(Vec2::new(s, -c)) * 0.85).clamp(-10.0, 10.0) * k;
        torso[1] += (acc.dot(Vec2::new(c, s)) * 0.6).clamp(-7.0, 7.0) * k;
    }
    let spin = (yaw_at(frame + tick) - yaw_at(frame - tick)).abs() * 15.0;
    let pivot = smootherstep((spin - 40.0) / 120.0) * (1.0 - smootherstep(v.length() / 0.5)) * up;
    if pivot > 0.0 {
        let step = (yaw / 34.0 * PI).sin();
        foot_lift = [step.max(0.0) * 0.07 * pivot, (-step).max(0.0) * 0.07 * pivot];
    }

    // Leaps and landings.
    let (rise, crouch) = hop(a, &gestures, frame);
    let size = a.size as f32;
    loc.z += rise * size;
    let still_w = 1.0 - smootherstep(v.length() / 0.5);
    let hold = body.weight * if body.stance { still_w } else { 1.0 };
    if hold > 0.0 {
        (legs, knees) = (mix(legs, body.hips, hold), mix(knees, body.knees, hold));
    }
    if body.sag != 0.0 {
        for i in 0..2 {
            legs[i] -= body.sag * still_w * 1.02;
            knees[i] += body.sag * still_w * 2.0;
        }
    }
    let build = Build::of_actor(a);
    let mut sat = None;
    if body.pitch != 0.0 || body.roll != 0.0 || body.fwd != 0.0 || body.side != 0.0 || body.seat > 0.0 {
        // The root turns about the feet; put the hips where the action wants them.
        let (pitch, roll) = (body.pitch.to_radians(), body.roll.to_radians());
        let tilt = build.hip() * pitch.sin();
        let (sin, cos) = (yaw + body.spin).to_radians().sin_cos();
        let (fwd, side) = ((body.fwd - tilt) * size, (body.side - build.hip() * roll.sin()) * size);
        let mut to = Vec2::new(sin, -cos) * fwd + Vec2::new(cos, sin) * side;
        if let Some(t) = seat {
            to = to.lerp(Vec2::new(t[0] as f32, t[1] as f32) - loc.truncate(), body.seat);
            sat = Some((t[2] as f32 + (crate::acting::SEAT - build.hip()) * size, body.seat));
        }
        loc += to.extend(body.pivot * build.hip() * (1.0 - pitch.cos()) * size);
    }
    if crouch > 0.0 {
        let deg = 46.0 * crouch.min(1.0);
        for i in 0..2 {
            legs[i] -= deg * 0.98;
            knees[i] += deg * 2.0;
        }
    }
    let height = |f: f32| place(f).z + hop(a, &gestures, f).0;
    let climb = |f: f32| (height(f + 0.5 * tick) - height(f - 0.5 * tick)) * 30.0;
    let mut squash = 0.0;
    if moving || !gestures.is_empty() {
        let now = climb(frame);
        squash = (now.abs() * 0.013).min(0.07);
        if now > -0.4 {
            let hit = (1..8).map(|t| (-climb(frame - t as f32 * tick) - 1.2).max(0.0) * (1.0 - t as f32 / 8.0)).fold(0.0, f32::max);
            squash -= (hit * 0.035).min(0.12);
        }
        squash *= up;
    }

    // Nobody is ever a statue: weight from one foot to the other, breath, glances and restless hands.
    let phi = name_phase(&a.name) + if a.who == a.name { 0.0 } else { name_phase(&a.who) - name_phase(&a.name) };
    let more = (1.0 + 0.45 * a.alive as f32) * if a.energy == 1.0 { 1.0 } else { a.energy as f32 };
    let (t, alive) = (frame / a.fps as f32, a.flow as f32 * up * (1.0 - smootherstep(v.length() / 1.2) * 0.8) * more);
    let wave = |hz: f32, k: f32| (TAU * hz * t + phi * k).sin();
    let sway = wave(0.31, 1.0) * 0.7 + wave(0.53, 1.9) * 0.3;
    let breath = wave(0.42, 1.3);
    torso[0] += (1.5 * breath + 0.8 * wave(0.19, 2.3)) * alive;
    torso[1] += 2.1 * sway * alive;
    torso[2] += 1.8 * wave(0.23, 3.1) * alive;
    head[0] += (1.4 * wave(0.42, 1.3 - 0.4) + 1.2 * wave(0.71, 0.7)) * alive;
    head[1] -= 1.7 * sway * alive;
    let every = 52.0 + 26.0 * hash01(phi, 7);
    let turn = frame / every + phi;
    let look = |n: i32| {
        let h = hash01(phi, n);
        if h < 0.38 { 0.0 } else { (h - 0.69) * 42.0 }
    };
    let n = turn.floor() as i32;
    head[2] += (look(n - 1) + (look(n) - look(n - 1)) * smootherstep(turn.fract() * every / 7.0)) * alive;
    for (i, (arm, side)) in [(&mut arm_l, 1.0), (&mut arm_r, -1.0)].into_iter().enumerate() {
        // Hands that hold or push something stay put.
        let free = alive * (0.25 + 0.75 * smootherstep((58.0 - arm[0].abs()) / 34.0));
        arm[0] += (2.6 * wave(0.37, 1.7 + i as f32) - 1.4 * breath) * free;
        arm[1] += side * (1.4 + 1.6 * breath) * free;
        elbows[i] = (elbows[i] + (4.0 + 4.0 * wave(0.45, 2.1 + 1.3 * i as f32)) * free).clamp(0.0, 150.0);
    }
    if mood.sway > 0.0 || mood.drift > 0.0 {
        let k = up * (1.0 - body.settle);
        torso[1] += (mood.sway * 0.35 * sway + mood.drift * wave(0.27, 0.9)) * k;
        torso[0] += mood.drift * 0.6 * wave(0.21, 2.7) * k;
        head[1] += mood.drift * 1.3 * wave(0.33, 1.4) * k;
    }
    // Eyes first, then the head, then a little of the chest.
    let mut gaze = [0.0; 2];
    if a.alive > 0.0 {
        let eyes_z = loc.z + (build.hip() + 1.18 + 0.855 * (build.torso - 1.0)) * size;
        let me = Vec3::new(loc.x, loc.y, eyes_z);
        // Turn and nod that would face the target, and how much it matters.
        let aim = |f: f32| -> [f32; 3] {
            let i = a.gaze.partition_point(|k| k.0 as f32 <= f).clamp(1, a.gaze.len().max(2) - 1);
            let Some((p, q)) = a.gaze.get(i - 1).zip(a.gaze.get(i).or(a.gaze.last())) else { return [0.0; 3] };
            let u = ((f - p.0 as f32) / (q.0 as f32 - p.0 as f32).max(1.0)).clamp(0.0, 1.0);
            // A target that jumps is looked at in one go.
            let jumped = Vec3::new(p.1[0] as f32, p.1[1] as f32, p.1[2] as f32).distance(Vec3::new(q.1[0] as f32, q.1[1] as f32, q.1[2] as f32)) > 1.2;
            let k: [f32; 4] = std::array::from_fn(|n| if jumped { q.1[n] as f32 } else { p.1[n] as f32 + (q.1[n] - p.1[n]) as f32 * u });
            let to = Vec3::new(k[0], k[1], k[2]) - me;
            let flat = to.truncate().length();
            let turn = (to.x.atan2(-to.y).to_degrees() - yaw + 180.0).rem_euclid(360.0) - 180.0;
            // Nobody has an owl's neck: what is behind is let go.
            [turn, (-to.z).atan2(flat.max(0.2)).to_degrees(), k[3] * smootherstep((135.0 - turn.abs()) / 30.0)]
        };
        let soft = |lag: f32, wide: f32| -> [f32; 3] {
            let mut out = [0.0; 3];
            for i in 0..7 {
                let [x, y, w] = aim(frame - (lag + (i as f32 - 3.0) / 3.0 * wide) * tick);
                out = [out[0] + x * w / 7.0, out[1] + y * w / 7.0, out[2] + w / 7.0];
            }
            out
        };
        let busy = |given: f32, w: f32| if w > 0.8 { 1.0 } else { 1.0 - smootherstep((given.abs() - 7.0) / 14.0) };
        let calm = up * (1.0 - body.settle);
        if !a.gaze.is_empty() && calm > 0.0 {
            let [x, y, w] = soft(3.0, 5.0);
            let k = busy(raw.head[2], w) * calm;
            // What the body already turned counts.
            head[2] += (x * 0.70 - (head[2] + torso[2]) * w).clamp(-58.0, 58.0) * k;
            head[0] += (y * 0.62 - head[0] * w * 0.8).clamp(-24.0, 26.0) * busy(raw.head[0], w) * calm;
            let [x, _, w] = soft(6.0, 7.0);
            torso[2] += (x * 0.16).clamp(-13.0, 13.0) * busy(raw.torso[2], w) * calm;
        }
        let [x, y, w] = aim(frame + 1.5 * tick);
        // Without anyone to look at, the eyes go ahead of the head.
        let idle = [look(n) - look(n - 1), 0.0].map(|v| v * (1.0 - smootherstep((turn.fract() * every - 5.0) / 14.0)) * 0.08);
        let dart = |k: f32| {
            let c = frame / tick / 23.0 + phi * k;
            (hash01(phi + k, c.floor() as i32) - 0.5) * smootherstep(c.fract() * 23.0 / 2.0)
        };
        let ahead = (ahead / 26.0).clamp(-1.0, 1.0);
        gaze = [
            ((x - head[2] - torso[2]) / 34.0 * w + (idle[0] + ahead + 0.22 * dart(1.0)) * (1.0 - 0.8 * w.min(1.0))).clamp(-1.0, 1.0),
            (-(y - head[0]) / 34.0 * w + 0.16 * dart(2.0) * (1.0 - 0.8 * w.min(1.0))).clamp(-1.0, 1.0),
        ];
    }
    if shake > 0.0 {
        let tremble = |hz: f32, k: f32| (TAU * hz * t + k).sin() * shake;
        torso[1] += 0.55 * tremble(9.7, 0.0);
        head[2] += 0.9 * tremble(8.9, 1.0);
        arm_l[0] += 1.5 * tremble(9.3, 2.0);
        arm_r[0] += 1.5 * tremble(10.1, 4.0);
    }
    // The hips go with a twisting chest, or the trousers would show through the hem.
    let hips = (torso[2] * 0.72).clamp(-30.0, 30.0) * up;
    torso[2] -= hips;
    let tuck = ((torso[0].abs() + torso[1].abs() + torso[2].abs() * 1.4 - 1.5) / 14.0).clamp(0.0, 1.0) * 0.15;
    Body { since, loc, yaw: yaw + hips + body.spin, root_rot, torso, head, arm_l, arm_r, elbows, legs, knees: knees.map(|k| k.clamp(0.0, 150.0)), foot_lift, squash, tuck, settle: body.settle, seat: sat, gaze }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{eval_actor_pose, test_actor};
    use xrust3d_core::plan::Rig;

    fn actor(poses: Vec<(u32, ActorPose)>) -> ResolvedActor {
        let mut a = test_actor();
        (a.rig, a.flow, a.who, a.window, a.poses) = (Rig::Articulated, 1.0, a.name.clone(), Some([0, 120]), poses);
        a
    }

    fn arm(deg: f64) -> ActorPose {
        ActorPose { arm_r: Some([deg, 0.0, 0.0]), torso: Some([-deg * 0.1, 0.0, 0.0]), ..Default::default() }
    }

    #[test]
    fn last_frame_keeps_floor_pose_and_keyed_arm() {
        let mut a = actor(vec![(0, arm(-58.0))]);
        a.actions = vec![Action { kind: ActionKind::SitFloor, at: 0, frames: 120, side: Side::R, target: None, reps: 1, until: Some(120) }];
        let seated = body(&a, 119.5);
        assert!(seated.legs[0].abs() > 55.0, "{:?}", seated.legs);
        assert!((seated.arm_r[0] + 58.0).abs() < 6.0, "{:?}", seated.arm_r);
    }

    #[test]
    fn bodies_go_through_a_pose_without_stopping() {
        let mut a = actor(vec![(0, arm(0.0)), (20, arm(-40.0)), (40, arm(-80.0)), (60, arm(-80.0))]);
        let speed = |a: &ResolvedActor, f: f32| (eval_actor_pose(a, f + 0.5, 0.0).arm_r[0] - eval_actor_pose(a, f - 0.5, 0.0).arm_r[0]).abs();
        assert!(speed(&a, 20.0) > 1.4, "{}", speed(&a, 20.0));
        a.flow = 0.0;
        assert!(speed(&a, 22.0) < 0.7);
    }

    #[test]
    fn big_moves_wind_up_pass_the_pose_and_settle() {
        let mut a = actor(vec![(0, arm(0.0)), (30, arm(0.0)), (38, arm(-90.0)), (110, arm(-90.0))]);
        a.flow = 1e-6; // Without the idle life, only the curve.
        let at = |f: f32| body(&a, f).arm_r[0];
        assert!((22..34).any(|f| at(f as f32) > 1.5), "no wind-up");
        assert!((38..52).any(|f| at(f as f32) < -93.0), "no follow-through");
        assert!((at(75.0) + 90.0).abs() < 0.6, "does not settle: {}", at(75.0));
        // Speed never jumps.
        for i in 0..500 {
            let f = 5.0 + i as f32 * 0.2;
            let bend = at(f + 0.4) - 2.0 * at(f + 0.2) + at(f);
            assert!(bend.abs() < 0.32, "jerk at {f}: {bend}");
        }
    }

    #[test]
    fn a_gesture_goes_on_over_the_cut() {
        let mut a = actor(vec![(60, arm(0.0))]);
        a.window = Some([60, 120]);
        a.carry = Some(arm(-80.0));
        let at = |f: f32| body(&a, f).arm_r[0];
        assert!(at(60.0) < -55.0, "{}", at(60.0));
        assert!((at(60.0) - at(63.0)).abs() > 8.0, "opens still");
        assert!(at(90.0).abs() < 8.0);
    }

    #[test]
    fn a_shot_opens_already_moving_and_a_jump_of_place_starts_afresh() {
        let mut a = actor(vec![(0, arm(-10.0)), (30, arm(-70.0))]);
        a.flow = 1e-6;
        assert!((body(&a, 1.0).arm_r[0] - body(&a, 0.0).arm_r[0]).abs() > 1.0);
        let put = |x: f64| Some([x, 0.0, 0.0]);
        a.poses = vec![(0, ActorPose { loc: put(0.0), ..arm(0.0) }), (49, ActorPose { loc: put(0.0), ..arm(0.0) }), (50, ActorPose { loc: put(5.0), ..arm(-90.0) })];
        assert_eq!(body(&a, 55.0).since, 50.0);
        assert!((body(&a, 50.0).arm_r[0] + 90.0).abs() < 1.0 && body(&a, 48.9).arm_r[0].abs() < 1.0);
    }

    #[test]
    fn every_gesture_moves_the_body_and_ends_where_it_began() {
        for kind in [ActionKind::Talk, ActionKind::Point, ActionKind::Startle, ActionKind::Laugh, ActionKind::Nod, ActionKind::Deny, ActionKind::Shrug, ActionKind::Wave, ActionKind::Jump, ActionKind::LookAround, ActionKind::Sigh] {
            let mut a = actor(vec![(0, arm(0.0))]);
            a.flow = 1e-6;
            a.actions = vec![Action { kind, at: 20, frames: 40, side: Side::R, target: None, reps: 2, until: None }];
            let shape = |f: f32| { let b = body(&a, f); [b.torso, b.head, b.arm_r].concat() };
            let rest = shape(2.0);
            let far = |f: f32| shape(f).iter().zip(&rest).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            assert!((20..60).any(|f| far(f as f32) > 9.0), "{kind:?} does nothing");
            assert!(far(85.0) < 0.7, "{kind:?} leaves the body bent: {}", far(85.0));
        }
    }

    const WIDE: [ActionKind; 39] = {
        use ActionKind::*;
        [
            Think, Facepalm, Cry, Cheer, Clap, Stomp, Shiver, Cover, Stretch, Bow, Salute, Beckon, Phone, Drink, Type, Hug, Carry, Lift, Sit, SitFloor, Lie, Crouch, Crawl,
            FallBack, FallForward, Climb, Push, Pull, PickUp, Throw, Punch, Kick, Dodge, Dance, Groove, Spin, Backflip, Float, Fly,
        ]
    };

    /// The three bodies stories use, each doing `kind` for 60 frames from frame 20.
    fn doing(kind: ActionKind, body: &str, target: Option<[f64; 3]>) -> ResolvedActor {
        let mut a = actor(vec![(0, arm(0.0))]);
        a.flow = 1e-6;
        a.window = Some([0, 140]);
        if body != "classic" {
            a.kind = crate::isco::KIND.into();
            a.opts.insert("body".into(), body.into());
        }
        a.actions = vec![Action { kind, at: 20, frames: 60, side: Side::R, target, reps: 2, until: None }];
        a
    }

    #[test]
    fn whole_body_actions_move_smoothly_stay_above_the_floor_and_end_where_they_began() {
        use crate::anim::eval_actor_pose_ik;
        let mut wrong = std::collections::BTreeMap::new();
        for kind in WIDE {
            for name in ["classic", "", "bloque"] {
                let a = doing(kind, name, None);
                let bones = |f: f32| {
                    let b = crate::cast::compute_bones(Vec3::ZERO, &eval_actor_pose_ik(&a, &[], f, 0.0, true), Default::default());
                    [b.torso, b.head, b.palm_l, b.palm_r, b.shin_l, b.shin_r]
                };
                let (first, last) = (bones(4.0), bones(120.0));
                let mut farthest = 0.0_f32;
                for i in 0..6 {
                    let d = first[i].w_axis.distance(last[i].w_axis);
                    if d > 0.03 { wrong.insert(format!("{kind:?} {name}: part {i} does not return"), d); }
                }
                let mut before = bones(18.0);
                for step in 1..=140 {
                    let f = 18.0 + step as f32 * 0.5;
                    let now = bones(f);
                    for i in 0..6 {
                        let d = now[i].w_axis.distance(before[i].w_axis);
                        if d > if matches!(kind, ActionKind::Backflip | ActionKind::Throw | ActionKind::Punch) { 0.42 } else { 0.30 } { wrong.insert(format!("{kind:?} {name}: part {i} jumps at {f}"), d); }
                        farthest = farthest.max(now[i].w_axis.distance(first[i].w_axis));
                    }
                    for (i, z) in [(0, 0.10), (1, 0.05)] {
                        if now[i].w_axis.z < z { wrong.insert(format!("{kind:?} {name}: part {i} sinks at {f}"), now[i].w_axis.z); }
                    }
                    before = now;
                }
                if farthest < 0.18 { wrong.insert(format!("{kind:?} {name} hardly moves"), farthest); }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn sitting_lands_on_the_seat_and_holds_until_told() {
        use crate::anim::eval_actor_pose_ik;
        for seat in [0.2, 0.45, 0.8] {
            let mut a = doing(ActionKind::Sit, "bloque", Some([0.0, 0.5, seat]));
            a.actions[0].until = Some(110);
            for f in [45.0, 90.0] {
                let p = eval_actor_pose_ik(&a, &[], f, 0.0, true);
                let hips = crate::cast::compute_bones(Vec3::ZERO, &p, Default::default()).torso.w_axis;
                assert!((hips.y - 0.5).abs() < 0.02 && (hips.z - seat as f32 - crate::acting::SEAT).abs() < 0.02, "seat {seat}: hips at {hips:?} in f{f}");
            }
        }
    }

    #[test]
    fn moods_change_the_walk_without_sinking_the_feet() {
        use crate::anim::eval_actor_pose_ik;
        use xrust3d_core::motion::Mood;
        let walk = |mood: Vec<(u32, Mood)>| {
            let mut a = actor(vec![]);
            a.kind = crate::isco::KIND.into();
            a.opts.insert("body".into(), "bloque".into());
            a.poses = [(0, 0.0), (90, -3.6)].map(|(f, y)| (f, ActorPose { loc: Some([0.0, y, 0.0]), ..Default::default() })).to_vec();
            a.mood = mood;
            a
        };
        let shape = |a: &ResolvedActor| (20..80).map(|f| { let p = eval_actor_pose_ik(a, &[], f as f32, 0.0, true); p.torso[0] + p.head[0] + p.arm_r[0] + p.knees[0] + p.elbows[1] }).collect::<Vec<f32>>();
        let plain = shape(&walk(vec![]));
        assert_eq!(plain, shape(&walk(vec![(0, Mood::Normal)])));
        for m in [Mood::Sad, Mood::Happy, Mood::Proud, Mood::Angry, Mood::Scared, Mood::Tired, Mood::Sneaky, Mood::Drunk, Mood::Zombie, Mood::Hurt] {
            let a = walk(vec![(0, m)]);
            let apart = shape(&a).iter().zip(&plain).map(|(x, y)| (x - y).abs()).sum::<f32>() / 60.0;
            assert!(apart > 8.0, "{m:?} looks like the plain walk: {apart}");
            for f in 20..80 {
                let b = crate::cast::compute_bones(Vec3::ZERO, &eval_actor_pose_ik(&a, &[], f as f32, 0.0, true), Default::default());
                let low = [b.shin_l, b.shin_r].iter().flat_map(|s| [-0.225, 0.225].map(|y| s.transform_point3(Vec3::new(0.0, y, -0.44 * 1.125)).z)).fold(f32::MAX, f32::min);
                assert!(low > -0.03 && low < 0.09, "{m:?}: lowest foot at {low} in f{f}");
            }
        }
    }
}
