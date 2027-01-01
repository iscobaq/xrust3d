//! The wider repertoire of the articulated body: whole-body actions (sit, fall, fight, dance, carry...)
//! and moods, which change how someone stands and walks. The short conversational gestures live in
//! `flow.rs`; both end up in the same `Gesture`.
//!
//! Units are those of the body: 1 is a classic Roblox stud-and-a-bit, scaled later by `size`.
//! Angles follow the engine: positive pitch leans forward, positive legs go backwards.

use crate::anim::smootherstep;
use crate::rig::{solve_arm, solve_leg, Build, FOREARM, THIGH};
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{Action, ActionKind as K, Mood, Side};

#[derive(Clone, Copy, Default)]
pub(crate) struct Gesture {
    /// Added to the pose.
    pub torso: [f32; 3],
    pub head: [f32; 3],
    pub hop: f32,
    pub crouch: f32,
    /// Replaces the arm `[L, R]` by this much. Written for a right arm; the left one mirrors it.
    pub weight: [f32; 2],
    pub arm: [[f32; 3]; 2],
    pub elbow: [f32; 2],
    /// Trembling, in degrees. It skips the smoothing of the body, which would erase it.
    pub shake: f32,
    /// How much of the pose skips that smoothing: a punch lands when it lands, 0..1.
    pub snap: f32,
    pub legs: Legs,
}

/// What an action does from the waist down and with the whole body.
#[derive(Clone, Copy, Default)]
pub(crate) struct Legs {
    /// Replaces hips and knees `[L, R]` by this much.
    pub weight: f32,
    pub hips: [f32; 2],
    pub knees: [f32; 2],
    /// Knees bent this many degrees over planted feet, on top of everything.
    pub sag: f32,
    /// Whole body: lean forward, lean sideways and turn.
    pub pitch: f32,
    pub roll: f32,
    pub spin: f32,
    /// Where the hips go, forward and to the right of the place of the actor.
    pub fwd: f32,
    pub side: f32,
    /// Rests on whatever touches the floor first, not on the feet.
    pub settle: f32,
    /// Turns about the hips instead of the feet.
    pub pivot: f32,
    /// Sitting on `target`.
    pub seat: f32,
    /// Only a stance: walking wins over it.
    pub stance: bool,
}

pub(crate) struct Ctx {
    pub build: Build,
    /// Frames of the plan per frame at 30 fps.
    pub tick: f32,
    /// Height of the seat over the floor, in body units.
    pub seat: Option<f32>,
}

/// Half thickness of a thigh: how high the hips stay over a seat.
pub(crate) const SEAT: f32 = 0.20;

fn ramp(x: f32) -> f32 {
    smootherstep(x.clamp(0.0, 1.0))
}

fn mix(a: f32, b: f32, w: f32) -> f32 {
    a + (b - a) * w
}

/// Up and down again around `c`, `r` wide on each side.
fn bump(x: f32, c: f32, r: f32) -> f32 {
    ramp(1.0 - (x - c).abs() / r)
}

/// Right arm that puts the palm at `x` to its side, `y` in front and `z` above the hips.
fn hand(k: &Ctx, x: f32, y: f32, z: f32) -> ([f32; 3], f32) {
    let s = k.build.shoulder(true);
    solve_arm((glam::Vec3::new(x, -y, z * k.build.torso) - s) / k.build.arm, true, FOREARM)
}

impl Gesture {
    fn put(&mut self, i: usize, w: f32, (arm, elbow): ([f32; 3], f32)) {
        (self.weight[i], self.arm[i], self.elbow[i]) = (w, arm, elbow);
    }
    fn both(&mut self, w: f32, a: ([f32; 3], f32)) {
        self.put(0, w, a);
        self.put(1, w, a);
    }
}

/// From standing (0) to sitting on the floor (1) to lying on the back (2). The feet stay in place.
fn down_back(g: &mut Gesture, k: &Ctx, d: f32) {
    let (sit, lie) = (d.clamp(0.0, 1.0), (d - 1.0).clamp(0.0, 1.0));
    let leg = k.build.leg;
    let back = 0.62 * ramp(sit);
    let height = mix(0.858, SEAT / leg + 0.02, ramp(sit));
    let (hip, knee) = solve_leg(back / leg, height);
    g.legs.pitch = -89.0 * lie;
    let flat = -89.0;
    g.legs.hips = [mix(hip, flat, lie) + 89.0 * lie; 2];
    g.legs.knees = [mix(knee, 5.0, lie), mix(knee, 9.0, lie)];
    g.legs.weight = ramp(sit / 0.12);
    g.legs.fwd = -back;
    g.legs.settle = ramp(sit / 0.35);
    g.torso[0] += 34.0 * (PI * sit).sin() + 9.0 * sit * (1.0 - lie);
    g.head[0] += -12.0 * (PI * sit).sin() + 7.0 * lie;
}

/// From standing (0) to both knees (1) to lying face down (2).
fn down_front(g: &mut Gesture, d: f32) {
    let (kneel, lie) = (d.clamp(0.0, 1.0), (d - 1.0).clamp(0.0, 1.0));
    let e = ramp(kneel);
    g.legs.pitch = 88.0 * lie;
    g.legs.hips = [mix(-28.0 * (PI * e).sin(), 88.0 - g.legs.pitch, lie), mix(-58.0 * (PI * e).sin(), 88.0 - g.legs.pitch, lie)];
    g.legs.knees = [mix(94.0 * e, 6.0, lie), mix(94.0 * e, 10.0, lie)];
    g.legs.weight = ramp(kneel / 0.12);
    g.legs.fwd = mix(0.44 * e, 0.90, lie);
    g.legs.settle = ramp(kneel / 0.3);
    g.torso[0] += 22.0 * (PI * kneel).sin() + 26.0 * (PI * lie).sin();
    g.head[0] -= 24.0 * lie;
}

/// `t` frames of the plan after the action starts; `total` is how long it lasts in all.
pub(crate) fn act(a: &Action<u32>, t: f32, total: f32, k: &Ctx) -> Gesture {
    let (t, total, once) = (t / k.tick, total / k.tick, a.frames as f32 / k.tick);
    let mut g = Gesture::default();
    // In and out, never longer than the action allows.
    let io = |r: f32, o: f32| ramp(t / r.min(total * 0.42)) * ramp((total - t) / o.min(total * 0.42));
    let turn = t / once * a.reps as f32;
    let beat = TAU * turn;
    let (main, other) = if a.side == Side::R { (1, 0) } else { (0, 1) };
    let s = if a.side == Side::R { 1.0 } else { -1.0 };
    let at = |x: f32, y: f32, z: f32| hand(k, x, y, z);
    
    match a.kind {
        // ----- Feelings -----
        K::Think => {
            let e = io(8.0, 9.0);
            g.put(main, e, at(0.16, 0.42, 0.84 + 0.012 * (beat * 2.0).sin()));
            g.put(other, e, at(0.10, 0.44, 0.34));
            g.torso = [3.0 * e, 3.0 * s * e, 6.0 * s * beat.sin() * e];
            g.head = [(5.0 + 3.0 * beat.cos()) * e, 9.0 * s * e, -8.0 * s * beat.sin() * e];
        }
        K::Facepalm => {
            let e = io(7.0, 10.0);
            g.put(main, e, at(0.12, 0.42, 1.12));
            g.torso[0] = 7.0 * e;
            g.head = [17.0 * e, 0.0, 9.0 * beat.sin() * ramp((t - 8.0) / 6.0) * e];
        }
        K::Cry => {
            let e = io(9.0, 12.0);
            let sob = (beat * 2.0).sin().max(0.0);
            g.both(e, at(0.20, 0.43, 1.06 + 0.03 * sob));
            g.torso[0] = (13.0 + 5.0 * sob) * e;
            g.head = [(17.0 + 4.0 * sob) * e, 0.0, 6.0 * beat.sin() * e];
            g.shake = 0.7 * e;
            g.legs.sag = 7.0 * e;
        }
        K::Cheer => {
            let e = io(10.0, 11.0);
            let pump = beat.sin().abs();
            g.both(e, ([-168.0 + 26.0 * (1.0 - pump), 12.0, 0.0], 12.0 + 58.0 * (1.0 - pump)));
            g.torso = [-7.0 * e, 4.0 * beat.sin() * e, 0.0];
            g.head[0] = -12.0 * e;
            g.hop = 0.15 * pump * e;
            g.legs.sag = 15.0 * (1.0 - pump) * e;
        }
        K::Clap => {
            let e = io(6.0, 8.0);
            let open = 0.5 - 0.5 * beat.cos();
            g.both(e, at(0.11 + 0.24 * open, 0.56, 0.60));
            g.snap = 0.7 * e;
            g.torso[0] = (2.0 + 2.0 * open) * e;
            g.head[0] = -3.0 * open * e;
        }
        K::Stomp => {
            let e = io(5.0, 9.0);
            g.both(e, ([10.0, -15.0, 0.0], 46.0));
            for (i, off) in [(main, 0.0), (other, 0.5)] {
                let up = (TAU * (turn + off)).sin().max(0.0).powf(0.7);
                g.legs.hips[i] = -52.0 * up;
                g.legs.knees[i] = 66.0 * up;
            }
            (g.legs.weight, g.legs.stance) = (e, true);
            let hit = (1.0 - (turn * 2.0).fract()).powi(3);
            g.torso = [(9.0 + 8.0 * hit) * e, 5.0 * s * beat.sin() * e, 0.0];
            g.head[0] = (4.0 + 6.0 * hit) * e;
            g.shake = 0.8 * e;
        }
        K::Shiver => {
            let e = io(8.0, 10.0);
            g.both(e, at(-0.06, 0.45, 0.50));
            g.arm[other][0] += 12.0;
            g.torso[0] = 12.0 * e;
            g.head[0] = 10.0 * e;
            g.shake = 1.9 * e;
            g.legs.sag = 13.0 * e;
        }
        K::Cover => {
            let e = io(12.0, 14.0);
            g.both(e, at(0.33, 0.12, 1.36));
            g.torso[0] = 24.0 * e;
            g.head[0] = 20.0 * e;
            g.shake = 1.0 * e;
            g.legs.sag = 36.0 * e;
        }
        // ----- Habits of someone who waits -----
        K::ShiftWeight => {
            let e = io(13.0, 15.0);
            // The free knee gives; the hips and the shoulders tilt opposite ways.
            (g.legs.hips[other], g.legs.knees[other]) = (-13.0, 25.0);
            (g.legs.weight, g.legs.stance) = (e, true);
            g.torso = [1.5 * e, 5.0 * s * e, 4.0 * s * e];
            g.head = [0.0, -5.5 * s * e, -3.0 * s * e];
        }
        K::HandHip => {
            let e = io(10.0, 12.0);
            g.put(main, e, at(0.50, 0.10, 0.16));
            (g.legs.hips[other], g.legs.knees[other]) = (-9.0, 18.0);
            (g.legs.weight, g.legs.stance) = (e, true);
            g.torso = [-2.0 * e, 3.5 * s * e, 5.0 * s * e];
            g.head = [-2.0 * e, -4.0 * s * e, 0.0];
        }
        K::Scratch => {
            let e = io(9.0, 11.0);
            let rub = (beat * 2.0).sin();
            g.put(main, e, at(0.40, 0.06, 1.44 + 0.035 * rub));
            g.torso = [2.0 * e, -2.5 * s * e, 0.0];
            g.head = [(9.0 + 1.2 * rub) * e, 7.0 * s * e, 6.0 * s * e];
        }
        K::Straps => {
            let e = io(9.0, 11.0);
            let pull = 0.5 - 0.5 * (beat * 0.5).cos();
            g.both(e, at(0.23, 0.40 + 0.07 * pull, 0.56));
            g.torso[0] = (-3.0 - 4.0 * pull) * e;
            g.head[0] = -3.0 * pull * e;
            g.hop = 0.012 * pull * e;
        }
        K::FootTap => {
            let e = io(8.0, 9.0);
            let tap = (beat * 2.0).sin().max(0.0).powf(0.8);
            (g.legs.hips[main], g.legs.knees[main]) = (-9.0 - 9.0 * tap, 7.0 + 8.0 * tap);
            (g.legs.weight, g.legs.stance) = (e, true);
            g.torso = [1.0 * e, 3.0 * s * e, 0.0];
            g.head = [2.5 * tap * e, 0.0, 5.0 * s * e];
        }
        K::RollShoulders => {
            let e = io(9.0, 11.0);
            let (sin, cos) = beat.sin_cos();
            g.both(e, ([8.0 * sin, -9.0 - 5.0 * cos, 0.0], 14.0 + 6.0 * sin));
            g.torso = [-3.5 * sin * e, 2.0 * cos * e, 0.0];
            g.head = [3.0 * sin * e, 9.0 * (beat * 0.5).sin() * e, 0.0];
        }
        K::Stretch => {
            let up = ramp(t / (total * 0.36)) * ramp((total - t) / (total * 0.34));
            g.both(up, ([-174.0, 9.0 + 5.0 * beat.sin(), 0.0], 8.0));
            g.torso = [-13.0 * up, 6.0 * beat.sin() * up, 0.0];
            g.head[0] = -18.0 * up;
            g.shake = 0.5 * ramp((up - 0.8) / 0.2);
        }

        // ----- Manners and hands; they also work while walking -----
        K::Bow => {
            let e = io(12.0, 13.0);
            g.put(main, e, at(0.04, 0.40, 0.36));
            g.put(other, e, ([26.0, -12.0, 0.0], 36.0));
            g.torso[0] = 46.0 * e;
            g.head[0] = 16.0 * e;
        }
        K::Salute => {
            let e = io(6.0, 7.0);
            g.put(main, e, at(0.44, 0.36, 1.24));
            g.torso[0] = -4.0 * e;
            g.head[0] = -3.0 * e;
        }
        K::Beckon => {
            let e = io(6.0, 8.0);
            g.put(main, e, ([-74.0, -6.0, 0.0], 66.0 - 46.0 * beat.cos()));
            g.torso = [4.0 * e, 0.0, 7.0 * s * e];
            g.head = [-5.0 * beat.sin().max(0.0) * e, 5.0 * s * e, 0.0];
        }
        K::Phone => {
            let e = io(8.0, 8.0);
            g.put(main, e, at(0.50, 0.16, 1.02));
            g.torso[1] = 2.0 * s * (beat * 0.5).sin() * e;
            g.head = [2.5 * beat.sin() * e, 10.0 * s * e, 6.0 * (beat * 0.5).sin() * e];
        }
        K::Drink => {
            let e = io(8.0, 8.0);
            let sip = ramp(0.5 - 0.75 * beat.cos());
            g.put(main, e, at(mix(0.42, 0.18, sip), mix(0.52, 0.47, sip), mix(0.42, 0.95, sip)));
            g.head[0] = -15.0 * ramp((sip - 0.55) / 0.45) * e;
            g.torso[0] = -4.0 * sip * e;
        }
        K::Type => {
            let e = io(8.0, 8.0);
            for (i, off) in [(0, 0.0), (1, 2.1)] {
                g.put(i, e, at(0.28 + 0.03 * (t * 0.31 + off).sin(), 0.60, 0.36 + 0.035 * (t * 0.95 + off).sin()));
            }
            g.snap = 0.7 * e;
            g.torso[0] = 7.0 * e;
            g.head = [11.0 * e, 0.0, 7.0 * (beat * 0.5).sin() * e];
        }
        K::Hug => {
            let e = io(10.0, 12.0);
            g.both(e, at(0.16, 0.66, 0.62));
            g.arm[other][0] += 9.0;
            g.torso = [(8.0 + 1.5 * beat.sin()) * e, 3.0 * beat.sin() * e, 0.0];
            g.head = [5.0 * e, 13.0 * s * e, 0.0];
        }
        K::Carry => {
            let e = io(9.0, 9.0);
            g.both(e, at(0.34, 0.60, 0.30));
            g.torso[0] = -6.0 * e;
        }
        K::Lift => {
            let e = io(12.0, 12.0);
            g.both(e, ([-172.0, 3.0, 0.0], 12.0));
            g.torso[0] = -4.0 * e;
            g.head[0] = -8.0 * e;
            g.shake = 0.5 * e;
        }

        // ----- Down on something -----
        K::Sit => {
            let e = io(17.0, 17.0);
            // The shins stay upright; the thighs slope to reach low or high seats.
            let hips = k.seat.map_or(0.44, |z| (z + SEAT) / k.build.leg);
            let slope = ((0.44 - hips) / THIGH).clamp(-0.35, 0.92).asin().to_degrees();
            let bend = (90.0 + slope) * e;
            (g.legs.hips, g.legs.knees) = ([-bend; 2], [bend; 2]);
            g.legs.weight = ramp(e / 0.08);
            g.legs.fwd = -THIGH * k.build.leg * bend.to_radians().sin().max(0.0);
            g.legs.seat = e;
            g.both(e, at(0.40, 0.40, 0.16));
            g.torso[0] = 30.0 * (PI * e).sin() + 2.0 * e;
            g.head[0] = -11.0 * (PI * e).sin();
        }
        K::SitFloor => {
            let e = io(20.0, 22.0);
            down_back(&mut g, k, e);
            g.both(ramp(e), at(0.36, 0.52, 0.36));
        }
        K::Lie => {
            let d = 2.0 * ramp(t / 34.0_f32.min(total * 0.42)) * ramp((total - t) / 38.0_f32.min(total * 0.45));
            down_back(&mut g, k, d);
            g.both(ramp(d), ([-4.0, -9.0, 0.0], 8.0));
        }
        K::Crouch => {
            let e = io(9.0, 11.0);
            g.legs.sag = 60.0 * e;
            g.both(e, at(0.36, 0.46, 0.10));
            g.torso[0] = 27.0 * e;
            g.head[0] = -21.0 * e;
        }
        K::Crawl => {
            let e = io(15.0, 16.0);
            g.legs.pitch = 72.0 * e;
            for (i, off) in [(0, 0.0), (1, PI)] {
                let swing = (beat + off).sin();
                g.legs.hips[i] = -72.0 - 20.0 * swing;
                g.legs.knees[i] = 92.0 + 16.0 * swing;
                // Opposite hand and knee.
                g.put(i, e, ([-74.0 + 22.0 * swing, -5.0, 0.0], 9.0 + 9.0 * (beat + off).cos().max(0.0)));
            }
            g.legs.weight = e;
            g.legs.settle = ramp(e / 0.5);
            g.torso[1] = 4.0 * beat.sin() * e;
            g.head = [-46.0 * e, 0.0, 6.0 * beat.sin() * e];
        }

        // ----- Falls -----
        K::FallBack | K::FallForward => {
            let land = 13.0_f32.min(total * 0.3);
            let up = ramp((total - t) / 40.0_f32.min(total * 0.45));
            if t < land {
                let u = t / land;
                // Slow to tip over, fast to arrive.
                let q = u * u * (1.6 - 0.6 * u);
                let slip = (PI * u).sin();
                if a.kind == K::FallBack {
                    g.legs.pitch = -89.0 * q;
                    g.legs.hips = [-26.0 * slip, -52.0 * slip];
                    g.legs.knees = [5.0 + 14.0 * slip, 9.0 + 30.0 * slip];
                    g.legs.fwd = -0.62 * q;
                    g.both(ramp(u * 2.2), ([-88.0 - 40.0 * slip, -34.0, 0.0], 18.0));
                    g.head[0] = 18.0 * slip + 7.0 * q;
                } else {
                    g.legs.pitch = 88.0 * q;
                    g.legs.hips = [30.0 * slip, 12.0 * slip];
                    g.legs.knees = [6.0 + 46.0 * slip, 10.0 + 18.0 * slip];
                    g.legs.fwd = 0.90 * q;
                    g.both(ramp(u * 2.2), ([-152.0, 16.0, 0.0], 22.0));
                    g.head[0] = -24.0 * ramp(u);
                }
                g.legs.weight = ramp(u * 5.0);
                g.legs.settle = ramp(u * 3.0);
                g.hop = 0.16 * slip;
            } else {
                let after = t - land;
                let thud = (PI * (after / 6.0).min(1.0)).sin();
                if a.kind == K::FallBack {
                    down_back(&mut g, k, 2.0 * up);
                    g.legs.hips.iter_mut().for_each(|h| *h -= 13.0 * thud * up);
                    g.both(ramp(up * 1.5), ([mix(-88.0, -20.0, ramp(after / 14.0)), -34.0 * up, 0.0], 14.0));
                } else {
                    down_front(&mut g, 2.0 * up);
                    g.legs.knees.iter_mut().for_each(|h| *h += 24.0 * thud * up);
                    let flat = ramp((up - 0.5) * 2.0);
                    g.both(ramp(up * 1.6), ([mix(-46.0, -152.0, flat), 12.0 * flat, 0.0], mix(34.0, 22.0, flat)));
                }
                g.hop = 0.07 * thud * up;
                // Dazed for a moment.
                g.head[2] = 9.0 * (after * 0.42).sin() * (-after / 16.0).exp() * up;
            }
        }

        // ----- Effort -----
        K::Climb => {
            let e = io(9.0, 9.0);
            for (i, off) in [(0, 0.0), (1, PI)] {
                let reach = 0.5 + 0.5 * (beat + off).sin();
                g.put(i, e, ([-118.0 - 54.0 * reach, 6.0, 0.0], 74.0 - 60.0 * reach));
                let step = 0.5 - 0.5 * (beat + off + 0.5).sin();
                g.legs.hips[i] = -18.0 - 62.0 * step;
                g.legs.knees[i] = 28.0 + 74.0 * step;
            }
            g.legs.weight = e;
            g.torso = [5.0 * e, 6.0 * beat.sin() * e, 0.0];
            g.head[0] = -21.0 * e;
        }
        K::Push => {
            let e = io(9.0, 9.0);
            let heave = 0.5 + 0.5 * beat.sin();
            g.both(e, at(0.34, 0.66 + 0.07 * heave, 0.62));
            g.legs.hips[other] = -46.0 - 6.0 * heave;
            g.legs.knees[other] = 52.0 + 8.0 * heave;
            g.legs.hips[main] = 25.0 + 5.0 * heave;
            g.legs.knees[main] = 14.0 - 9.0 * heave;
            (g.legs.weight, g.legs.stance) = (e, true);
            g.torso[0] = (24.0 + 7.0 * heave) * e;
            g.head[0] = -15.0 * e;
            g.shake = 0.7 * heave * e;
        }
        K::Pull => {
            let e = io(9.0, 9.0);
            let heave = 0.5 + 0.5 * beat.sin();
            g.both(e, at(0.24, 0.70 - 0.24 * heave, 0.52));
            g.legs.hips[main] = -38.0 - 5.0 * heave;
            g.legs.knees[main] = 14.0;
            g.legs.hips[other] = -14.0 - 12.0 * heave;
            g.legs.knees[other] = 44.0 + 14.0 * heave;
            (g.legs.weight, g.legs.stance) = (e, true);
            g.torso[0] = (-10.0 - 13.0 * heave) * e;
            g.head[0] = (4.0 - 9.0 * heave) * e;
            g.shake = 0.7 * heave * e;
        }
        K::PickUp => {
            // Bends in the first third of `frames`, then holds it against the belly.
            let v = t / once;
            let out = ramp((total - t) / 9.0_f32.min(total * 0.25));
            let low = ramp(v / 0.36) * ramp((1.0 - v) / 0.5);
            let grip = ramp(v / 0.26) * out;
            let (y, z) = (mix(0.60, 0.66, low), mix(0.30, 0.12, low));
            g.both(grip, at(0.34, y, z));
            g.legs.sag = 58.0 * low;
            g.torso[0] = 44.0 * low - 6.0 * ramp((v - 0.5) / 0.4) * out;
            g.head[0] = -8.0 * low;
        }
        K::Throw => {
            let u = t / total;
            let e = io(6.0, 9.0);
            let (wind, whip) = (ramp(u / 0.36) * ramp((0.56 - u) / 0.13), ramp((u - 0.44) / 0.12) * ramp((1.0 - u) / 0.38));
            g.put(main, e, ([-40.0 - 128.0 * wind - 30.0 * whip, -4.0 + 10.0 * wind, 0.0], 30.0 + 64.0 * wind - 18.0 * whip));
            g.put(other, e, ([-20.0 - 62.0 * wind + 34.0 * whip, -14.0, 0.0], 20.0));
            g.torso = [-12.0 * wind + 25.0 * whip, 0.0, s * (30.0 * wind - 28.0 * whip)];
            g.head = [4.0 * wind - 9.0 * whip, 0.0, s * (-22.0 * wind + 16.0 * whip)];
            g.snap = 0.6 * e;
            g.legs.hips[other] = -34.0 * wind.max(whip);
            g.legs.knees[other] = 26.0 * wind + 20.0 * whip;
            g.legs.hips[main] = 13.0 * wind + 25.0 * whip;
            g.legs.knees[main] = 20.0 * wind + 16.0 * whip;
            (g.legs.weight, g.legs.stance) = (e, true);
        }

        // ----- Fight -----
        K::Punch => {
            let e = io(6.0, 9.0);
            let (n, v) = (turn.floor(), turn.fract());
            let (hit, wind) = (ramp((v - 0.28) / 0.17) * ramp((0.92 - v) / 0.32), bump(v, 0.18, 0.18));
            let (fist, guard, side) = if n as i32 % 2 == 0 { (main, other, s) } else { (other, main, -s) };
            let blend = |a: ([f32; 3], f32), b: ([f32; 3], f32), w: f32| (std::array::from_fn(|i| mix(a.0[i], b.0[i], w)), mix(a.1, b.1, w));
            let rest = at(0.30, 0.42, 0.72);
            g.put(guard, e, rest);
            g.put(fist, e, blend(rest, at(0.86, 0.67, 0.76), hit));
            g.torso = [(7.0 + 6.0 * hit - 3.0 * wind) * e, 0.0, side * (15.0 * wind - 32.0 * hit) * e];
            g.head = [-4.0 * e, 0.0, side * (26.0 * hit - 11.0 * wind) * e];
            g.legs.hips[other] = -27.0;
            g.legs.knees[other] = 25.0 + 8.0 * hit;
            g.legs.hips[main] = 17.0;
            g.legs.knees[main] = 17.0 - 6.0 * hit;
            (g.legs.weight, g.legs.stance) = (e, true);
            g.legs.fwd = 0.10 * hit * e;
            g.snap = 0.85 * e;
        }
        K::Kick => {
            let e = io(6.0, 9.0);
            let v = turn.fract();
            let (load, snap) = (ramp(v / 0.26) * ramp((0.62 - v) / 0.26), ramp((v - 0.32) / 0.14) * ramp((0.90 - v) / 0.32));
            g.legs.hips[main] = 22.0 * bump(v, 0.12, 0.12) - 58.0 * load - 90.0 * snap * (1.0 - 0.45 * load);
            g.legs.knees[main] = (12.0 + 84.0 * load) * (1.0 - snap) + 4.0;
            g.legs.hips[other] = 7.0 * snap;
            g.legs.knees[other] = 9.0;
            g.legs.weight = e;
            g.snap = 0.6 * e;
            g.torso = [(5.0 - 25.0 * snap) * e, 0.0, -18.0 * s * snap * e];
            g.head[0] = (-2.0 + 14.0 * snap) * e;
            g.put(main, e, ([-20.0 + 44.0 * snap, -20.0, 0.0], 58.0));
            g.put(other, e, ([-52.0 - 22.0 * snap, -14.0, 0.0], 70.0));
        }
        K::Dodge => {
            let e = ramp(t / 5.0) * ramp((total - t) / (total * 0.5));
            g.legs.side = -0.30 * s * e;
            g.legs.sag = 33.0 * e;
            g.torso = [9.0 * e, -27.0 * s * e, -14.0 * s * e];
            g.head = [0.0, 13.0 * s * e, 10.0 * s * e];
            g.both(e, at(0.32, 0.42, 0.74));
        }

        // ----- Show -----
        K::Dance => {
            let e = io(8.0, 10.0);
            let step = (beat * 2.0).cos();
            for (i, off, m) in [(0, 0.0, -1.0), (1, PI, 1.0)] {
                let lift = (beat + off).sin().max(0.0);
                g.legs.hips[i] = -12.0 - 30.0 * lift;
                g.legs.knees[i] = 24.0 + 40.0 * lift;
                let swing = (beat + off).cos();
                g.put(i, e, ([-74.0 - 42.0 * swing, 8.0 + 8.0 * m * beat.sin(), 0.0], 82.0 + 20.0 * swing));
            }
            (g.legs.weight, g.legs.stance) = (e, true);
            g.legs.side = 0.12 * beat.sin() * e;
            g.torso = [(5.0 + 5.0 * step) * e, 10.0 * beat.sin() * e, 15.0 * beat.cos() * e];
            g.head = [6.0 * step * e, -9.0 * beat.sin() * e, -8.0 * beat.cos() * e];
            g.hop = 0.05 * (0.5 - 0.5 * step) * e;
        }
        K::Groove => {
            // Both arms swing across to one side while the hips go to the other.
            let e = io(8.0, 10.0);
            let swing = (beat.sin() * 1.7).clamp(-1.0, 1.0);
            let front = if (turn * 0.5).fract() < 0.5 { 1.0 } else { -1.0 };
            for (i, m) in [(0, -1.0), (1, 1.0)] {
                g.put(i, e, ([-20.0 * front * m * swing - 8.0, -34.0 * (m * swing).max(0.0) + 22.0 * (-m * swing).max(0.0), 0.0], 7.0));
            }
            g.legs.side = -0.10 * swing * e;
            g.legs.sag = (12.0 + 8.0 * (beat * 2.0).cos()) * e;
            g.torso = [3.0 * e, -9.0 * swing * e, 9.0 * swing * e];
            g.head = [4.0 * (beat * 2.0).cos() * e, 8.0 * swing * e, 0.0];
        }
        K::Spin => {
            let u = t / total;
            g.legs.spin = -360.0 * s * a.reps as f32 * ramp((u - 0.10) / 0.80);
            let e = io(6.0, 8.0);
            let fast = bump(u, 0.5, 0.42);
            g.both(e, ([-26.0 - 34.0 * fast, -44.0 + 58.0 * fast, 0.0], 20.0 + 72.0 * fast));
            g.legs.hips[main] = -34.0 * fast;
            g.legs.knees[main] = 74.0 * fast;
            g.legs.weight = e;
            g.legs.sag = 20.0 * bump(u, 0.09, 0.09) + 20.0 * bump(u, 0.92, 0.08);
            g.torso[2] = 18.0 * s * bump(u, 0.10, 0.10);
            g.hop = 0.04 * fast;
        }
        K::Backflip => {
            let u = t / total;
            let fly = ((u - 0.26) / 0.46).clamp(0.0, 1.0);
            g.hop = 0.95 * 4.0 * fly * (1.0 - fly);
            g.legs.pitch = -360.0 * (0.35 * fly + 0.65 * ramp(fly));
            g.legs.pivot = 1.0;
            let (load, tuck, land) = (bump(u, 0.18, 0.17), ramp((fly - 0.10) / 0.22) * ramp((0.92 - fly) / 0.25), bump(u, 0.79, 0.15));
            g.legs.sag = 50.0 * load + 44.0 * land;
            (g.legs.hips, g.legs.knees) = ([-98.0 * tuck; 2], [112.0 * tuck; 2]);
            g.legs.weight = tuck;
            g.torso[0] = 24.0 * load + 20.0 * tuck + 19.0 * land;
            g.head[0] = -13.0 * load + 10.0 * tuck - 8.0 * land;
            let up = bump(u, 0.27, 0.10);
            g.both(io(5.0, 9.0), ([38.0 * load - 165.0 * up * (1.0 - load) - 72.0 * tuck - 30.0 * land, -6.0, 0.0], 14.0 + 50.0 * tuck));
        }
        K::Float => {
            let e = io(16.0, 18.0);
            g.legs.pitch = (13.0 * beat.sin()) * e;
            g.legs.roll = (9.0 * (beat * 0.6).cos()) * e;
            g.hop = (0.34 + 0.09 * (beat * 0.5).sin()) * e;
            for (i, off) in [(0, 0.0), (1, 1.9)] {
                g.put(i, e, ([-34.0 + 20.0 * (beat + off).sin(), -36.0 - 12.0 * (beat * 0.7 + off).cos(), 0.0], 28.0 + 14.0 * (beat + off).cos()));
                g.legs.hips[i] = -14.0 + 15.0 * (beat * 0.8 + off).sin();
                g.legs.knees[i] = 34.0 + 17.0 * (beat * 0.8 + off + 0.9).sin();
            }
            g.legs.weight = e;
            g.head[0] = -7.0 * e;
        }
        K::Fly => {
            let e = io(13.0, 15.0);
            g.legs.pitch = 74.0 * e;
            g.legs.pivot = 1.0;
            g.legs.roll = 6.0 * beat.sin() * e;
            g.put(main, e, ([-176.0, 6.0, 0.0], 4.0));
            g.put(other, e, ([-168.0, 4.0, 0.0], 8.0));
            g.legs.hips = [7.0 + 5.0 * beat.sin(), 7.0 - 5.0 * beat.sin()];
            g.legs.knees = [9.0, 16.0];
            g.legs.weight = e;
            g.head[0] = -48.0 * e;
        }
        _ => {}
    }
    g
}

// ---------- Moods ----------

/// How a mood stands and walks. Everything is a number so that one mood can melt into the next.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Style {
    pub torso: f32,
    pub head: f32,
    /// Added to both arms: raised (negative is forward), opened outwards, and bent at the elbow.
    pub arm: f32,
    pub open: f32,
    pub elbow: f32,
    /// Arm swing and length of the stride, relative to the neutral walk.
    pub swing: f32,
    pub stride: f32,
    /// More knee on the leg that comes forward.
    pub knee: f32,
    /// Hop between steps.
    pub bounce: f32,
    pub sag: f32,
    /// Rolls from side to side, with the steps and also standing.
    pub sway: f32,
    pub drift: f32,
    /// Favours the left leg.
    pub limp: f32,
    pub shake: f32,
}

impl Style {
    const PLAIN: Self = Self { torso: 0.0, head: 0.0, arm: 0.0, open: 0.0, elbow: 0.0, swing: 1.0, stride: 1.0, knee: 0.0, bounce: 0.0, sag: 0.0, sway: 0.0, drift: 0.0, limp: 0.0, shake: 0.0 };

    fn of(m: Mood) -> Self {
        let p = Self::PLAIN;
        match m {
            Mood::Normal => p,
            Mood::Sad => Self { torso: 10.0, head: 19.0, arm: -4.0, open: 2.0, swing: 0.35, stride: 0.78, sway: 1.5, ..p },
            Mood::Happy => Self { torso: -4.0, head: -6.0, open: -5.0, elbow: 24.0, swing: 1.55, knee: 18.0, bounce: 0.055, sway: 3.0, ..p },
            Mood::Proud => Self { torso: -8.0, head: -7.0, open: -13.0, elbow: 16.0, swing: 1.2, stride: 1.12, sway: 3.0, ..p },
            Mood::Angry => Self { torso: 11.0, head: 3.0, arm: 5.0, open: -13.0, elbow: 42.0, swing: 1.25, knee: 12.0, shake: 0.35, ..p },
            Mood::Scared => Self { torso: 7.0, head: -3.0, arm: -52.0, open: 9.0, elbow: 88.0, swing: 0.2, stride: 0.58, sag: 15.0, shake: 1.1, ..p },
            Mood::Tired => Self { torso: 17.0, head: 13.0, arm: -13.0, swing: 0.6, stride: 0.72, sag: 9.0, sway: 4.5, drift: 1.5, ..p },
            Mood::Sneaky => Self { torso: 19.0, head: -13.0, arm: -46.0, open: 4.0, elbow: 84.0, swing: 0.3, stride: 0.80, knee: 34.0, sag: 23.0, ..p },
            Mood::Drunk => Self { torso: 3.0, head: 4.0, arm: -9.0, open: -20.0, elbow: 14.0, swing: 0.7, stride: 0.82, sway: 8.0, drift: 9.0, ..p },
            Mood::Zombie => Self { torso: 7.0, head: 5.0, arm: -82.0, open: 5.0, elbow: 7.0, swing: 0.0, stride: 0.55, sway: 6.0, drift: 2.0, limp: 0.5, ..p },
            Mood::Hurt => Self { torso: 13.0, head: 7.0, arm: -7.0, swing: 0.5, stride: 0.66, limp: 1.0, ..p },
        }
    }

    fn mix(self, b: Self, w: f32) -> Self {
        let m = |x: f32, y: f32| mix(x, y, w);
        Self {
            torso: m(self.torso, b.torso),
            head: m(self.head, b.head),
            arm: m(self.arm, b.arm),
            open: m(self.open, b.open),
            elbow: m(self.elbow, b.elbow),
            swing: m(self.swing, b.swing),
            stride: m(self.stride, b.stride),
            knee: m(self.knee, b.knee),
            bounce: m(self.bounce, b.bounce),
            sag: m(self.sag, b.sag),
            sway: m(self.sway, b.sway),
            drift: m(self.drift, b.drift),
            limp: m(self.limp, b.limp),
            shake: m(self.shake, b.shake),
        }
    }
}

/// Style at `frame`. A new mood takes half a second to settle in.
pub(crate) fn style(moods: &[(u32, Mood)], frame: f32, tick: f32) -> Style {
    let i = moods.partition_point(|(f, _)| *f as f32 <= frame);
    match i {
        0 => moods.first().map_or(Style::PLAIN, |m| Style::of(m.1)),
        1 => Style::of(moods[0].1),
        _ => Style::of(moods[i - 2].1).mix(Style::of(moods[i - 1].1), ramp((frame - moods[i - 1].0 as f32) / (15.0 * tick))),
    }
}
