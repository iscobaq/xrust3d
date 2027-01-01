//! Procedural motion of stage props: growth, copies, swarms, floating, rigid physics and fracture.
//!
//! Everything is a function of the frame, so any frame renders the same alone, in a board or in the
//! full video. Rigid bodies need history, so Rapier runs once when the scene is built and the
//! result is played back.

use crate::anim::{eval_actor_pose_ik, eval_stage_prop_pose, smootherstep};
use crate::cast::{compute_bones, BoneId, MeshPiece};
use crate::critter::{critter_meshes, Pet};
use crate::accents::{accent_at, accent_meshes};
use crate::drawing::{drawing_meshes, facing};
use xrust3d_core::alive::{HingeSide, Sway};
use crate::label::{letter_meshes, placed, Letters};
use crate::mesh::euler_xyz_deg;
use crate::models::{bounds, fracture, hash01};
use crate::physics::SecondaryPose;
use crate::weather::{rain_at, rain_meshes, RainClock};
use anyhow::{bail, Result};
use glam::{Mat4, Quat, Vec3};
use rapier3d::prelude::{
    ColliderBuilder, PhysicsWorld, Pose, Real, RigidBodyBuilder, RigidBodyHandle, RigidBodyType, Rotation, Vector,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use xrust3d_core::motion::{Body, Facing, Grow, GrowMode, Pattern, Physics, Shape, SwarmMode, SwarmPhase, Target};
use xrust3d_core::plan::{ResolvedStageProp, SceneIr};

const GRAVITY: f32 = 9.81;
/// Keep authoring keys on exact solver ticks. Target 240 Hz and record at
/// least 60 Hz. At 24/30/60 fps we take exactly 10/8/4 ticks per frame.
#[derive(Clone, Copy)]
struct PhysicsClock {
    samples: f32,
    substeps: usize,
    dt: f32,
}

impl PhysicsClock {
    fn new(fps: u32) -> Self {
        let steps = (240.0 / fps as f32).round().max(1.0) as u32;
        let samples = (1..=steps).find(|s| steps % s == 0 && s * fps >= 60).unwrap_or(steps);
        Self { samples: samples as f32, substeps: (steps / samples) as usize, dt: 1.0 / (steps * fps) as f32 }
    }
}

/// One visible object this frame.
pub struct Placed {
    pub mat: Mat4,
    /// Draw this fracture chunk instead of the whole object.
    pub chunk: Option<usize>,
    /// How its sheets give way: curvature across and along (1/m), ripple (m) and its phase, waves per metre.
    pub bend: Option<[f32; 5]>,
    /// How the wind carries it: push of the free end (m, along X and Y), height that stays put, one over the
    /// height (negative when it hangs), flutter (m) and its phase.
    pub sway: Option<[f32; 6]>,
}

impl Placed {
    fn new(mat: Mat4, chunk: Option<usize>) -> Self {
        Self { mat, chunk, bend: None, sway: None }
    }
}

struct Slot {
    offset: Vec3,
    yaw: f32,
    scale: f32,
    delay: f32,
}

/// Recorded rigid motion. Sample `i` belongs to frame `start + i / clock.samples`.
struct Track {
    start: f32,
    scale: f32,
    samples: Vec<(Vec3, Quat)>,
}

impl Track {
    fn at(&self, frame: f32, clock: PhysicsClock) -> Mat4 {
        let x = ((frame - self.start) * clock.samples).clamp(0.0, (self.samples.len() - 1) as f32);
        let i = x as usize;
        let (p0, q0) = self.samples[i];
        let (p1, q1) = self.samples[(i + 1).min(self.samples.len() - 1)];
        Mat4::from_scale_rotation_translation(Vec3::splat(self.scale), q0.slerp(q1, x.fract()), p0.lerp(p1, x.fract()))
    }
}

pub struct PropMotion {
    slots: Vec<Slot>,
    lo: Vec3,
    hi: Vec3,
    tracks: Vec<Track>,
    pub chunks: Vec<Vec<MeshPiece>>,
    /// Where the bone it follows is on every frame, already smoothed.
    follow: Vec<Vec3>,
    attachment: Option<std::sync::Arc<Attachment>>,
    rain: Option<RainClock>,
    letters: Option<Letters>,
    pet: Option<Pet>,
}

pub struct SceneMotion {
    fps: f32,
    clock: PhysicsClock,
    /// `None` for props that only use keyframes.
    pub props: Vec<Option<PropMotion>>,
    /// `"Actor.bone"` -> position on every frame, in stage space.
    targets: HashMap<String, Vec<Vec3>>,
    cuts: Vec<u32>,
}

/// Even scatter for thousands of copies: one per cell of a slightly larger grid, moved inside it,
/// in random order so that staggered growth does not sweep in rows.
fn scattered(n: u32, size: Vec3, seed: u32) -> Vec<Vec3> {
    let deep = size.z > 0.0 && size.z > size.x.min(size.y) * 0.2;
    let layers = if deep { ((n as f32 * size.z * size.z / (size.x * size.y).max(0.01)).cbrt().round() as u32).clamp(1, n) } else { 1 };
    let flat = n.div_ceil(layers);
    let cols = ((flat as f32 * size.x / size.y.max(0.01)).sqrt().ceil() as u32).clamp(1, flat);
    let rows = flat.div_ceil(cols);
    let mut cells: Vec<(f32, u32)> = (0..cols * rows * layers).map(|i| (hash01(seed ^ 0x2f, i, 9), i)).collect();
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    cells[..n as usize]
        .iter()
        .map(|&(_, i)| {
            let r = |k: u32| 0.12 + 0.76 * hash01(seed, i, 20 + k);
            let at = Vec3::new(
                ((i % cols) as f32 + r(0)) / cols as f32,
                ((i / cols % rows) as f32 + r(1)) / rows as f32,
                if deep { ((i / cols / rows) as f32 + r(2)) / layers as f32 } else { hash01(seed, i, 22) },
            );
            (at - 0.5) * size
        })
        .collect()
}

fn layout(spec: &ResolvedStageProp) -> Vec<Slot> {
    let Some(c) = &spec.copies else {
        return vec![Slot { offset: Vec3::ZERO, yaw: 0.0, scale: 1.0, delay: 0.0 }];
    };
    let n = c.count;
    let size = Vec3::from(c.size.map(|v| v as f32));
    let rnd = |i: u32, k: u32| hash01(c.seed, i, k);
    let cols = ((n as f32 * size.x / size.y.max(0.01)).sqrt().round() as u32).clamp(1, n);
    let rows = n.div_ceil(cols);
    let mut placed: Vec<Vec3> = Vec::with_capacity(n as usize);
    let spots = if c.pattern == Pattern::Scatter && n as usize > crate::batch::CROWD { scattered(n, size, c.seed) } else { Vec::new() };
    (0..n)
        .map(|i| {
            let t = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
            let angle = i as f32 / n as f32 * TAU;
            let mut offset = match c.pattern {
                Pattern::Line => size * (t - 0.5),
                Pattern::Grid => {
                    let frac = |k: u32, of: u32| if of > 1 { k as f32 / (of - 1) as f32 - 0.5 } else { 0.0 };
                    Vec3::new(size.x * frac(i % cols, cols), size.y * frac(i / cols, rows), 0.0)
                }
                Pattern::Ring => Vec3::new(size.x * 0.5 * angle.cos(), size.y * 0.5 * angle.sin(), 0.0),
                Pattern::Stack => Vec3::Z * size.z * i as f32,
                Pattern::Scatter if !spots.is_empty() => spots[i as usize],
                Pattern::Scatter => {
                    // Best of several candidates: random, but without clumps.
                    let gap = |p: &Vec3| placed.iter().map(|q| q.distance_squared(*p)).fold(f32::MAX, f32::min);
                    (0..10)
                        .map(|k| (Vec3::new(rnd(i, 20 + k * 3), rnd(i, 21 + k * 3), rnd(i, 22 + k * 3)) - 0.5) * size)
                        .max_by(|a, b| gap(a).total_cmp(&gap(b)))
                        .unwrap()
                }
            };
            placed.push(offset);
            let j = c.jitter as f32;
            let flat = if c.pattern == Pattern::Stack || size.z == 0.0 { 0.0 } else { 1.0 };
            offset += (Vec3::new(rnd(i, 1), rnd(i, 2), rnd(i, 3)) * 2.0 - 1.0) * Vec3::new(j, j, j * flat);
            // Objects face -Y.
            let out = offset.x.atan2(-offset.y).to_degrees();
            Slot {
                offset,
                yaw: match c.face {
                    Facing::Same => 0.0,
                    Facing::Out => out,
                    Facing::In => out + 180.0,
                    Facing::Random => rnd(i, 4) * 360.0,
                },
                scale: 1.0 + (rnd(i, 5) * 2.0 - 1.0) * c.vary as f32,
                delay: c.stagger as f32 * i as f32,
            }
        })
        .collect()
}

/// Springy 0 -> 1 that overshoots once and settles exactly at the end.
fn elastic(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    1.0 - (-5.2 * u).exp() * (8.6 * u).cos() * (1.0 - u * u * u)
}

/// Growth at progress `u`: scale and vertical offset in object units. `None` = not there yet.
fn grow_at(g: &Grow<u32>, u: f32, height: f32) -> Option<(Vec3, f32)> {
    if u <= 0.0 {
        return None;
    }
    let tiny = |v: f32| v.max(1e-3);
    Some(match g.mode {
        GrowMode::Pop => {
            let (z, xy) = (elastic(u), elastic((u - 0.05) / 0.95));
            (Vec3::new(tiny(xy), tiny(xy), tiny(z)), 0.0)
        }
        GrowMode::Rise => {
            let depth = g.depth.map_or(height, |d| d as f32);
            // Long, even climb with a soft start and stop.
            let e = smootherstep(u) * 0.55 + (u.min(1.0) * u.min(1.0) * (3.0 - 2.0 * u.min(1.0))) * 0.45;
            (Vec3::ONE, -depth * (1.0 - e))
        }
        GrowMode::Stretch => {
            let e = 1.0 + 2.1 * (u.min(1.0) - 1.0).powi(3) + 1.1 * (u.min(1.0) - 1.0).powi(2);
            (Vec3::new(1.0, 1.0, tiny(e)), 0.0)
        }
        GrowMode::Sprout => {
            let (z, xy) = (elastic(u / 0.85), elastic((u - 0.18) / 0.82) * 0.92 + 0.08 * smootherstep(u * 4.0));
            (Vec3::new(tiny(xy), tiny(xy), tiny(z)), 0.0)
        }
    })
}

/// Flight state of one swarm copy.
#[derive(Clone, Copy)]
struct Fly {
    pos: Vec3,
    spin: f32,
    scale: f32,
    /// Attitude of a sheet that sways down.
    turn: Quat,
}

impl SceneMotion {
    pub fn new(ir: &SceneIr, meshes: &[Vec<MeshPiece>]) -> Result<Self> {
        Self::from_slices(ir,&meshes.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }
    pub(crate) fn from_slices(ir:&SceneIr, meshes:&[&[MeshPiece]])->Result<Self>{
        let mut attachments=HashMap::<&str,std::sync::Arc<Attachment>>::new();
        let mut m = Self { fps: ir.fps as f32, clock: PhysicsClock::new(ir.fps), props: Vec::new(), targets: HashMap::new(), cuts: ir.shots.iter().map(|s| s.start).collect() };
        for (spec, &pieces) in ir.stage_props.iter().zip(meshes) {
            for ph in &spec.swarm {
                if let Target::Bone(name) = &ph.to {
                    if !m.targets.contains_key(name) {
                        m.targets.insert(name.clone(), bake_target(ir, name)?);
                    }
                }
            }
            let mut attachment=None;
            let follow = match &spec.follow {
                Some(f) if f.lag==0.0 => {
                    if !attachments.contains_key(f.to.as_str()){
                        attachments.insert(&f.to,std::sync::Arc::new(Attachment::bake(ir,&f.to,8,true)?));
                    }
                    attachment=Some(attachments[f.to.as_str()].clone());
                    Vec::new()
                }
                Some(f) => {
                    if !m.targets.contains_key(&f.to) {
                        m.targets.insert(f.to.clone(), bake_target(ir, &f.to)?);
                    }
                    trail(&m.targets[&f.to], f.lag as f32, &m.cuts)
                }
                None => Vec::new(),
            };
            let mut motion = None;
            if spec.is_procedural() {
                let (lo, hi) = if spec.rain.is_some() || spec.label.is_some() || spec.drawing.is_some() || spec.accent.is_some() { (Vec3::ZERO, Vec3::ZERO) } else if spec.critter.is_some() { (Vec3::ZERO, Vec3::new(0.2, 0.3, 0.9)) } else { bounds(pieces) };
                let mut chunks = spec.shatter.as_ref().map_or(Vec::new(), |s| fracture(pieces, s.pieces, s.seed));
                if let Some(r) = &spec.rain {
                    chunks = rain_meshes(r);
                }
                let mut letters = None;
                if let Some(l) = &spec.label {
                    let (known, meshes) = letter_meshes(l)?;
                    (letters, chunks) = (Some(known), meshes);
                }
                if let Some(d) = &spec.drawing {
                    chunks = drawing_meshes(d, &spec.name)?;
                }
                if let Some(c) = &spec.critter {
                    chunks = critter_meshes(c);
                }
                if let Some(a) = &spec.accent {
                    chunks = accent_meshes(a);
                }
                let rain = spec.rain.as_ref().map(|r| RainClock::new(r, ir.end, ir.fps));
                motion = Some(PropMotion { slots: layout(spec), lo, hi, tracks: Vec::new(), chunks, follow, attachment, rain, letters, pet: None });
            }
            m.props.push(motion);
        }
        for (i, spec) in ir.stage_props.iter().enumerate() {
            let Some(c) = &spec.critter else { continue };
            for (_, t) in &c.look {
                if let Target::Bone(name) = t {
                    if name != "ahead" && !m.targets.contains_key(name) {
                        m.targets.insert(name.clone(), bake_target(ir, name)?);
                    }
                }
            }
            let [a, b] = spec.window.unwrap_or([0, ir.end]);
            let Some(p) = &m.props[i] else { continue };
            let path: Vec<Option<Mat4>> = (a..b.max(a + 1)).map(|f| m.place(spec, p, 0, f as f32)).collect();
            let pet = Pet::new(c, spec, a, ir.fps, path, |t, f| match t {
                Target::Bone(n) if n == "ahead" => None,
                t => Some(m.target(t, f)),
            });
            if let Some(p) = &mut m.props[i] {
                p.pet = Some(pet);
            }
        }
        for set in &ir.stages {
            let live: Vec<usize> = (0..ir.stage_props.len())
                .filter(|&i| ir.stage_props[i].set == set.name)
                .filter(|&i| ir.stage_props[i].physics.is_some() || ir.stage_props[i].shatter.is_some())
                .collect();
            if live.iter().any(|&i| ir.stage_props[i].physics.as_ref().is_none_or(|p| p.body == Body::Dynamic)) {
                simulate(&mut m, ir, meshes, &set.name, &live)?;
            }
        }
        Ok(m)
    }

    fn target(&self, t: &Target, frame: f32) -> Vec3 {
        match t {
            Target::Point(p) => Vec3::from(p.map(|v| v as f32)),
            Target::Bone(name) => self.along(&self.targets[name], frame),
        }
    }

    fn along(&self, track: &[Vec3], frame: f32) -> Vec3 {
        let i = (frame.max(0.0) as usize).min(track.len() - 1);
        let j = (i + 1).min(track.len() - 1);
        // Never blend a position across a cut.
        let k = if self.cuts.contains(&(j as u32)) { 0.0 } else { (frame - i as f32).clamp(0.0, 1.0) };
        track[i].lerp(track[j], k)
    }

    /// Fly through every swarm phase up to `frame`.
    fn fly(&self, spec: &ResolvedStageProp, i: usize, home: Vec3, delay: f32, frame: f32) -> Fly {
        // What rains down does not exist before its turn.
        let hidden = spec.swarm.first().is_some_and(|p| p.mode == SwarmMode::Flutter);
        let rest = Fly { pos: home, spin: 0.0, scale: if hidden { 0.0 } else { 1.0 }, turn: Quat::IDENTITY };
        let current = spec.swarm.iter().rposition(|p| p.at as f32 + delay <= frame);
        current.map_or(rest, |k| self.phase(spec, k, i, home, delay, frame))
    }

    fn phase(&self, spec: &ResolvedStageProp, k: usize, i: usize, home: Vec3, delay: f32, frame: f32) -> Fly {
        let ph: &SwarmPhase<u32> = &spec.swarm[k];
        let t0 = ph.at as f32 + delay;
        let from = match k {
            0 => Fly { pos: home, spin: 0.0, scale: 1.0, turn: Quat::IDENTITY },
            _ => self.phase(spec, k - 1, i, home, delay, t0),
        };
        let rnd = |c: u32| hash01(k as u32 + 11, i as u32, c);
        let u = ((frame - t0) / ph.frames as f32).clamp(0.0, 1.0);
        let secs = (frame - t0) / self.fps;
        let to = self.target(&ph.to, frame);
        let radius = ph.radius as f32;
        let last = k + 1 == spec.swarm.len();
        let absorb = ph.absorb.unwrap_or(last && !matches!(ph.mode, SwarmMode::Orbit | SwarmMode::Flutter));
        // Land on a whole turn so the object rests the way it was modelled.
        let whole_turns = |n: f32, e: f32| from.spin + (((from.spin / TAU).round() + n) * TAU - from.spin) * e;
        let shrink = |v: f32| if absorb { from.scale * (1.0 - smootherstep((u - v) / (1.0 - v))) } else { from.scale };
        match ph.mode {
            SwarmMode::Stream => {
                // Peels off gently, then the target pulls it in.
                let e = (u * u * (3.0 - 2.0 * u)).powf(1.25);
                let wide = (PI * u).sin();
                let side = Vec3::new(rnd(0) - 0.5, rnd(1) - 0.5, rnd(2) - 0.35) * from.pos.distance(to) * 0.28;
                let pos = from.pos.lerp(to, e) + (side + Vec3::Z * ph.arc as f32) * wide;
                Fly { pos, spin: whole_turns(1.0 + (rnd(3) * 2.0).floor(), e), scale: shrink(0.78), turn: from.turn }
            }
            SwarmMode::Orbit => {
                let golden = i as f32 * 2.399_963;
                let r = radius * (0.72 + 0.5 * rnd(0));
                let rate = ph.turns as f32 / (ph.frames as f32 / self.fps);
                // Inner copies circle faster, like water around a drain.
                let a = golden + secs * rate * TAU * (radius / r).sqrt();
                let bob = (secs * 2.1 + rnd(4) * TAU).sin() * 0.06 * radius;
                let ring = to + Vec3::new(a.cos() * r, a.sin() * r, (rnd(1) - 0.5) * radius * 0.9 + bob);
                let join = smootherstep(secs / (ph.frames as f32 / self.fps * 0.35).min(22.0 / 30.0));
                let mut f = Fly { pos: from.pos.lerp(ring, join), spin: from.spin, scale: from.scale, turn: from.turn };
                f.spin += (secs - (1.0 - (-secs * 2.0).exp()) * 0.5) * (2.0 + 3.0 * rnd(2));
                if absorb {
                    f.scale = shrink(0.85);
                }
                f
            }
            SwarmMode::Vortex => {
                let d = from.pos - to;
                let (r0, a0) = (d.truncate().length(), d.y.atan2(d.x));
                let r = r0 + (radius * 0.12 - r0) * smootherstep(u.powf(0.85));
                let a = a0 + ph.turns as f32 * TAU * u.powf(1.7);
                let z = d.z * (1.0 - smootherstep(u * 1.5)) - radius * 0.55 * ((u - 0.55) / 0.45).max(0.0).powi(2);
                Fly { pos: to + Vec3::new(a.cos() * r, a.sin() * r, z), spin: whole_turns(2.0, u * u), scale: shrink(0.8), turn: from.turn }
            }
            SwarmMode::Burst => {
                let mut dir = Vec3::new(rnd(0) - 0.5, rnd(1) - 0.5, rnd(2) * 0.8) * 2.0;
                dir = (dir.normalize_or_zero() + (from.pos - to).normalize_or_zero() * 0.8).normalize_or(Vec3::Z);
                let life = ph.frames as f32 / self.fps;
                let speed = radius / life.min(0.7) * (0.55 + 0.75 * rnd(3));
                let (mut p, mut v) = (from.pos, dir * speed);
                let floor = from.pos.z.min(0.0) + 0.02;
                let (dt, mut left) = (1.0 / 120.0, secs.min(life));
                while left > 0.0 {
                    let h = left.min(dt);
                    v.z -= GRAVITY * h;
                    v *= 1.0 - 1.1 * h;
                    p += v * h;
                    if p.z < floor && v.z < 0.0 {
                        p.z = floor;
                        v = Vec3::new(v.x * 0.6, v.y * 0.6, -v.z * 0.38);
                    }
                    left -= h;
                }
                Fly { pos: p, spin: from.spin + (1.0 - (-secs * 1.4).exp()) * (4.0 + 9.0 * rnd(4)), scale: shrink(0.72), turn: from.turn }
            }
            SwarmMode::Flutter => {
                let count = spec.copies.as_ref().map_or(1, |c| c.count).max(2);
                let (r, a) = (radius * rnd(0).powf(0.62), rnd(1) * TAU);
                let slope = 1.0 - (r / radius.max(0.01)).powi(2);
                let rise = ph.arc as f32 * slope * i as f32 / (count - 1) as f32;
                let end = to + Vec3::new(a.cos() * r, a.sin() * r, rise + 0.012 + 0.02 * rnd(2));
                // Lets go gently and soon falls as fast as the air allows.
                let gentle = |x: f32| x - (1.0 - (-6.0 * x).exp()) / 6.0;
                let e = gentle(u) / gentle(1.0);
                let free = (1.0 - e).max(0.0).powf(0.35) * (u * 7.0).min(1.0);
                let (heading, beat) = (rnd(3) * TAU, TAU * (0.55 + 0.45 * rnd(4)));
                let swing = secs.min(ph.frames as f32 / self.fps) * beat + rnd(5) * TAU;
                let side = Vec3::new(heading.cos(), heading.sin(), 0.0);
                let reach = (0.16 + 0.3 * rnd(6)) * free;
                let pos = from.pos.lerp(end, e) + side * swing.sin() * reach - Vec3::Z * (2.0 * swing).cos() * reach * 0.22;
                // Leans into each swing; one in three also rolls over and over.
                let lean = Quat::from_axis_angle(Vec3::new(-side.y, side.x, 0.0), swing.cos() * 0.95 * free);
                let halves = if rnd(7) < 0.36 { (ph.frames as f32 / self.fps * (2.0 + 2.5 * rnd(8))).round() } else { 0.0 };
                let roll = Quat::from_rotation_x(halves * PI * e);
                let bed = Quat::from_rotation_x((rnd(9) - 0.5) * 0.5 * (rise * 6.0).min(1.0)) * Quat::from_rotation_y((rnd(10) - 0.5) * 0.5 * (rise * 6.0).min(1.0));
                let yaw = Quat::from_rotation_z(rnd(11) * TAU + (rnd(12) - 0.5) * 5.0 * e);
                let turn = lean * Quat::IDENTITY.slerp(bed, e) * yaw * roll;
                let settle = smootherstep(u * 5.0);
                Fly { pos, spin: from.spin * (1.0 - settle), scale: shrink(0.8), turn: from.turn.slerp(turn, if k == 0 { 1.0 } else { settle }) }
            }
        }
    }

    /// Transform of copy `i` from everything except rigid physics.
    fn place(&self, spec: &ResolvedStageProp, m: &PropMotion, i: usize, frame: f32) -> Option<Mat4> {
        let slot = &m.slots[i];
        let (loc, rot, scale) = eval_stage_prop_pose(spec, if spec.poses.is_empty() { frame } else { frame - slot.delay });
        let mut loc = loc;
        let mut rotation=Quat::IDENTITY;
        if let Some(follow)=&spec.follow {
            if let Some(track)=&m.attachment {
                let (at,q)=track.at(frame,&self.cuts);
                if follow.rotate {rotation=q;}
                loc=at+rotation*loc;
            }else{loc+=self.along(&m.follow,frame);}
        }
        let mut tilt = [0.0; 2];
        if let Some(b) = &spec.bob {
            // Neighbours ride the same swell slightly out of step.
            let here = loc + slot.offset;
            let phase = frame / self.fps / b.period.max(0.1) as f32 * TAU - here.x * 0.55 - here.y * 0.8 + hash01(5, i as u32, 0) * 0.9;
            loc.z += phase.sin() * b.height as f32;
            tilt = [(phase + 0.7).cos() * b.tilt as f32, (phase * 0.73 + 1.9).sin() * b.tilt as f32 * 0.8];
        }
        let size = scale * slot.scale;
        let height = (m.hi.z - m.lo.z) * size;
        let mut s = Vec3::ONE;
        let mut dz = 0.0;
        let mut stretch_from_base = false;
        let progress = |g: &Grow<u32>| (frame - g.at as f32 - slot.delay) / g.frames as f32;
        if let Some(g) = &spec.grow {
            (s, dz) = grow_at(g, progress(g), height)?;
            stretch_from_base = g.mode != GrowMode::Pop;
        }
        if let Some(g) = spec.vanish.as_ref().filter(|g| progress(g) > 0.0) {
            let back = 1.0 - progress(g);
            // Leaving is quicker to read without the wobble: swell slightly, then go.
            let quick = back.max(0.0).powf(0.6) * (1.0 + 0.55 * (1.0 - back) * back.max(0.0));
            let (vs, vz) = match g.mode {
                _ if back <= 0.0 => return None,
                GrowMode::Rise => grow_at(g, back, height)?,
                GrowMode::Stretch => (Vec3::new(1.0, 1.0, quick.max(1e-3)), 0.0),
                _ => (Vec3::splat(quick.max(1e-3)), 0.0),
            };
            s *= vs;
            dz += vz;
            stretch_from_base |= g.mode != GrowMode::Pop;
        }
        let group = Mat4::from_rotation_translation(rotation,loc) * euler_xyz_deg(rot);
        let mut pos = group.transform_point3(slot.offset * if spec.copies.is_some() { scale } else { 1.0 });
        let mut spin = Mat4::IDENTITY;
        let mut size = size;
        if !spec.swarm.is_empty() {
            let f = self.fly(spec, i, pos, slot.delay, frame);
            if f.scale < 0.004 {
                return None;
            }
            pos = f.pos;
            size *= f.scale;
            let axis = Vec3::new(hash01(3, i as u32, 0) - 0.5, hash01(3, i as u32, 1) - 0.5, hash01(3, i as u32, 2) - 0.2);
            spin = Mat4::from_quat(f.turn) * Mat4::from_axis_angle(axis.normalize_or(Vec3::Z), f.spin);
        }
        let base = if stretch_from_base { m.lo.z } else { 0.0 };
        if let Some(own) = self.leaf(spec, m, i, frame) {
            spin *= Mat4::from_rotation_z(slot.yaw.to_radians()) * Mat4::from_scale(Vec3::splat(size)) * own
                * Mat4::from_scale(Vec3::splat(1.0 / size.max(1e-4))) * Mat4::from_rotation_z(-slot.yaw.to_radians());
        }
        Some(
            Mat4::from_translation(pos + Vec3::Z * dz)
                * Mat4::from_rotation_x(tilt[0].to_radians())
                * Mat4::from_rotation_y(tilt[1].to_radians())
                * Mat4::from_quat(rotation)
                * euler_xyz_deg(rot)
                * spin
                * Mat4::from_rotation_z(slot.yaw.to_radians())
                * Mat4::from_scale(Vec3::splat(size))
                * Mat4::from_translation(Vec3::Z * base)
                * Mat4::from_scale(s)
                * Mat4::from_translation(Vec3::Z * -base),
        )
    }

    /// What it turns about its own edge or middle: a hinge, a lamp in the wind, a fan.
    fn leaf(&self, spec: &ResolvedStageProp, m: &PropMotion, i: usize, frame: f32) -> Option<Mat4> {
        let mid = (m.lo + m.hi) * 0.5;
        let mut out = None;
        if let Some(h) = &spec.hinge {
            let deg = (h.angle(f64::from(frame)) as f32).to_radians();
            // A positive opening always swings towards whoever looks at its front.
            let (edge, turn) = match h.side {
                HingeSide::Left => (Vec3::new(m.lo.x, mid.y, 0.0), Mat4::from_rotation_z(-deg)),
                HingeSide::Right => (Vec3::new(m.hi.x, mid.y, 0.0), Mat4::from_rotation_z(deg)),
                HingeSide::Top => (Vec3::new(0.0, mid.y, m.hi.z), Mat4::from_rotation_x(-deg)),
                HingeSide::Bottom => (Vec3::new(0.0, mid.y, m.lo.z), Mat4::from_rotation_x(deg)),
            };
            out = Some(Mat4::from_translation(edge) * turn * Mat4::from_translation(-edge));
        }
        if let Some(s) = spec.sway.as_ref().filter(|s| s.stiff || s.pendulum.is_some()) {
            let [x, y] = self.breeze(s, i, frame);
            let pin = Vec3::new(mid.x, mid.y, if s.hangs || s.pendulum.is_some() { m.hi.z } else { m.lo.z });
            let turn = Mat4::from_rotation_y((-x * 5.0).to_radians()) * Mat4::from_rotation_x((y * 5.0).to_radians());
            out = Some(out.unwrap_or(Mat4::IDENTITY) * Mat4::from_translation(pin) * turn * Mat4::from_translation(-pin));
        }
        if let Some(r) = spec.spin {
            out = Some(out.unwrap_or(Mat4::IDENTITY) * euler_xyz_deg(r.map(|d| (d * f64::from(frame / self.fps)).rem_euclid(360.0) as f32)));
        }
        out
    }

    /// Push of the wind on copy `i`, along X and Y: a steady lean, slow gusts and a swing of its own.
    fn breeze(&self, s: &Sway, i: usize, frame: f32) -> [f32; 2] {
        let t = frame / self.fps / s.period as f32 * TAU;
        let p = hash01(41, i as u32, 0) * TAU;
        if let Some(length) = s.pendulum {
            // Small-angle damped pendulum under periodic wind. The closed form is
            // independent of playback order, shutter samples and the plan FPS.
            let natural = (9.81 / length as f32).sqrt();
            let ratio = TAU / (s.period as f32 * natural);
            let drag = 0.36 * ratio;
            let detune = 1.0 - ratio * ratio;
            let lag = drag.atan2(detune);
            let gain = 1.0 / detune.hypot(drag).max(0.5);
            let secs = frame / self.fps;
            let release = (-0.18 * natural * secs).exp() * (0.98367 * natural * secs).cos();
            let displacement = (gain * 0.6 * (t + p - lag).sin() + 0.45 * release) * s.amount as f32;
            let (sin,cos) = (s.to as f32).to_radians().sin_cos();
            let swing = displacement.clamp(-6.0,6.0);
            return [swing*cos,swing*sin];
        }
        let gust = 0.65 + 0.35 * (t * 0.31 + p).sin();
        let along = (0.35 * s.amount).min(0.8) as f32 * gust + (t + p).sin() * 0.75 * gust + (t * 2.13 + p * 1.7).sin() * 0.18;
        let across = (t * 0.83 + p * 2.3).sin() * 0.30;
        let (sin, cos) = (s.to as f32).to_radians().sin_cos();
        [(along * cos - across * sin) * s.amount as f32, (along * sin + across * cos) * s.amount as f32]
    }

    /// Everything prop `idx` shows at `frame`, in stage space.
    pub fn instances(&self, ir: &SceneIr, idx: usize, frame: f32) -> Vec<Placed> {
        let spec = &ir.stage_props[idx];
        let Some(m) = &self.props[idx] else { return Vec::new() };
        if let Some(sh) = &spec.shatter {
            let (t0, t1) = (sh.at as f32, (sh.at + sh.frames) as f32);
            let chunks = |f: f32| {
                m.tracks.iter().enumerate().map(|(k, t)| Placed::new(t.at(f, self.clock), Some(k))).collect::<Vec<_>>()
            };
            if !sh.reverse && frame >= t0 {
                return chunks(frame);
            }
            if sh.reverse && frame < t1 {
                // Slow lift-off, fast snap into place.
                let u = ((frame - t0) / (t1 - t0)).clamp(0.0, 1.0);
                return chunks(t1 - (t1 - t0) * (u * u * (1.6 - 0.6 * u)));
            }
        }
        if let (Some(r), Some(clock)) = (&spec.rain, &m.rain) {
            let Some(top) = self.place(spec, m, 0, frame) else { return Vec::new() };
            return rain_at(r, clock, spec.window, frame).into_iter().map(|(k, at)| Placed::new(top * at, Some(k))).collect();
        }
        if let (Some(l), Some(known)) = (&spec.label, &m.letters) {
            let Some(top) = self.place(spec, m, 0, frame) else { return Vec::new() };
            return placed(ir, spec, l, known, top, frame).into_iter().map(|(k, mat)| Placed::new(mat, Some(k))).collect();
        }
        if let Some(a) = &spec.accent {
            let Some(top) = self.place(spec, m, 0, frame) else { return Vec::new() };
            return accent_at(ir, spec, a, top, frame).into_iter().map(|(k, mat)| Placed::new(mat, Some(k))).collect();
        }
        if let Some(pet) = &m.pet {
            return pet.at(frame).into_iter().map(|(k, mat)| Placed::new(mat, Some(k))).collect();
        }
        if let Some(d) = &spec.drawing {
            let Some(top) = self.place(spec, m, 0, frame) else { return Vec::new() };
            return vec![Placed::new(facing(ir, d, top, frame), Some(if d.text.is_some() { 0 } else { d.card(frame) }))];
        }
        let one = |i: usize| {
            let simulated = spec.physics.is_some().then(|| m.tracks.get(i)).flatten().filter(|t| frame >= t.start);
            let mat = simulated.map(|t| t.at(frame, self.clock)).or_else(|| self.place(spec, m, i, frame))?;
            // Growth keeps playing if the object is let go halfway.
            let bend = if spec.flex > 0.0 { self.bend(spec, m, i, frame, mat) } else { None };
            let sway = spec.sway.as_ref().filter(|s| !s.stiff && s.pendulum.is_none()).map(|s| {
                let [x, y] = self.breeze(s, i, frame);
                let up = mat.z_axis.truncate().length();
                let tall = ((m.hi.z - m.lo.z) * up).max(0.05);
                let foot = mat.transform_point3(Vec3::new(0.0, 0.0, if s.hangs { m.hi.z } else { m.lo.z })).z;
                let reach = 0.055 * tall.min(4.0);
                let flutter = 0.010 * (s.amount as f32).min(2.5) * tall.min(2.0);
                [x * reach, y * reach, foot, if s.hangs { -1.0 } else { 1.0 } / tall, flutter, frame / self.fps * 5.5 + hash01(43, i as u32, 0) * TAU]
            });
            Some(Placed { mat, chunk: None, bend, sway })
        };
        if m.slots.len() > 512 {
            (0..m.slots.len()).into_par_iter().filter_map(one).collect()
        } else {
            (0..m.slots.len()).filter_map(one).collect()
        }
    }

    /// Paper gives way to the air it crosses, trembles with speed and keeps a crease when it lies still.
    fn bend(&self, spec: &ResolvedStageProp, m: &PropMotion, i: usize, frame: f32, now: Mat4) -> Option<[f32; 5]> {
        let track = spec.physics.is_some().then(|| m.tracks.get(i)).flatten().filter(|t| frame > t.start);
        let back = |lag: f32| match track {
            Some(t) => Some(t.at(frame - lag, self.clock)),
            None => self.place(spec, m, i, frame - lag),
        };
        let cut = self.cuts.iter().any(|c| frame - 1.5 < *c as f32 && frame >= *c as f32);
        let before = back(1.5).filter(|_| !cut).unwrap_or(now);
        let (_, turn, at) = now.to_scale_rotation_translation();
        let wind = turn.inverse() * (at - before.w_axis.truncate()) * (self.fps / 1.5);
        let long = (m.hi - m.lo).max_element().max(1e-3);
        let (speed, flex) = (wind.length(), spec.flex as f32);
        let r = |k: u32| hash01(29, i as u32, k);
        let lies = track.is_some() || !spec.swarm.is_empty();
        let across = -(wind.z * 0.42).clamp(-1.1, 1.1) * (0.6 + 0.8 * r(0)) + (r(1) - 0.5) * 0.7;
        let along = -(wind.z * 0.2).clamp(-0.5, 0.5) * (r(2) * 2.0 - 0.6) + (r(3) - 0.5) * 0.3;
        let ripple = 0.055 * (speed / 1.6).min(1.0) + if lies { 0.0 } else { 0.018 };
        let phase = frame / self.fps * (7.0 + 4.0 * r(4)) + r(5) * TAU;
        Some([flex * across / long, flex * along / long, flex * ripple * long, phase, 5.2 / long])
    }

    /// A crowd placed once and for all, without colour changes either: it can be prepared beforehand.
    pub fn never_moves(&self, ir: &SceneIr, idx: usize) -> bool {
        let spec = &ir.stage_props[idx];
        let Some(m) = &self.props[idx] else { return false };
        crate::is_crowd(ir, spec)
            && spec.grow.is_none()
            && spec.vanish.is_none()
            && spec.tint.is_empty()
            && spec.glow.is_empty()
            && !spec.kind.strip_prefix("model:").and_then(|n| ir.models.get(n))
                .is_some_and(|parts| parts.iter().any(|p| p.file.as_deref().and_then(crate::glb::animated).is_some()))
            && self.still(spec, m, 0.0, 0.0)
    }

    /// Nothing about this prop can move between two moments: no motion at all, or growth not begun or finished.
    fn still(&self, spec: &ResolvedStageProp, m: &PropMotion, fa: f32, fb: f32) -> bool {
        let last = m.slots.last().map_or(0.0, |s| s.delay);
        let rests = |g: &Option<Grow<u32>>| g.as_ref().is_none_or(|g| fb < g.at as f32 || fa > (g.at + 2 * g.frames) as f32 + last);
        spec.poses.is_empty()
            && spec.swarm.is_empty()
            && spec.physics.is_none()
            && spec.shatter.is_none()
            && spec.bob.is_none()
            && spec.follow.is_none()
            && spec.label.is_none()
            && spec.critter.is_none()
            && spec.flex == 0.0
            && spec.drawing.is_none()
            && spec.sketch.is_empty()
            && spec.erase.is_empty()
            && spec.rain.is_none()
            && spec.hinge.is_none()
            && spec.sway.is_none()
            && spec.spin.is_none()
            && spec.accent.is_none()
            && rests(&spec.grow)
            && rests(&spec.vanish)
    }

    /// Largest displacement of any copy between two moments, for the shutter.
    pub fn travel(&self, ir: &SceneIr, idx: usize, fa: f32, fb: f32) -> f32 {
        let Some(m) = &self.props[idx] else { return 0.0 };
        if m.rain.is_some() {
            return 0.0; // Drops are already modelled as streaks.
        }
        if ir.stage_props[idx].accent.is_some() {
            return 0.0; // Drawn on twos, like any accent.
        }
        if m.slots.len() > crate::batch::CROWD && self.still(&ir.stage_props[idx], m, fa.min(fb), fa.max(fb)) {
            return 0.0;
        }
        let (a, b) = (self.instances(ir, idx, fa), self.instances(ir, idx, fb));
        if a.len() != b.len() {
            return 0.0;
        }
        let c = (m.lo + m.hi) * 0.5;
        a.iter()
            .zip(&b)
            .map(|(p, q)| {
                [c, m.hi].iter().map(|v| p.mat.transform_point3(*v).distance(q.mat.transform_point3(*v))).fold(0.0, f32::max)
            })
            .fold(0.0, f32::max)
    }
}

/// Chase `track` taking about `lag` frames to catch up, starting settled on every cut.
fn trail(track: &[Vec3], lag: f32, cuts: &[u32]) -> Vec<Vec3> {
    let k = if lag <= 0.0 { 1.0 } else { 1.0 - (-1.0 / lag).exp() };
    let (mut p, mut mid) = (Vec3::ZERO, Vec3::ZERO);
    (track.iter().enumerate())
        .map(|(f, t)| {
            if f == 0 || cuts.contains(&(f as u32)) {
                (p, mid) = (*t, *t);
            }
            // Two steps, so it also starts moving softly.
            mid += (*t - mid) * k;
            p += (mid - p) * k;
            p
        })
        .collect()
}

fn shot_start(ir: &SceneIr, frame: u32) -> f32 {
    ir.shots.iter().find(|s| frame >= s.start && frame < s.end).map_or(0.0, |s| s.start as f32)
}

struct Attachment{
    first:u32,
    rate:u32,
    keys:Vec<(Vec3,Quat)>,
}

impl Attachment {
    fn bake(ir:&SceneIr,name:&str,rate:u32,windowed:bool)->Result<Self>{
        let (actor,bone)=name.split_once('.').unwrap_or((name,"root"));
        let Some(a)=ir.actors.iter().find(|a|a.name==actor) else{bail!("No existe el actor '{actor}'")};
        let comps=ir.stages.iter().find(|s|s.name==a.set).map(|s|s.components.as_slice()).unwrap_or_default();
        let [first,end]=if windowed{a.window.unwrap_or([0,ir.end])}else{[0,ir.end]};
        let n=end.saturating_sub(first).max(1)*rate;
        let keys=(0..n).map(|i|{
            let f=first as f32+i as f32/rate as f32;
            let pose=eval_actor_pose_ik(a,comps,f,shot_start(ir,first+i/rate),ir.ik);
            let b=compute_bones(Vec3::ZERO,&pose,SecondaryPose::default());
            let (at,m)=match bone{
                "hands"=>((b.palm_l.w_axis.truncate()+b.palm_r.w_axis.truncate())*0.5,b.torso),
                "head"=>(b.head.transform_point3(Vec3::Z*0.3),b.head),
                "torso"=>(b.torso.transform_point3(Vec3::Z*0.45),b.torso),
                _=>{let m=b.get(BoneId::from_name(bone));(m.w_axis.truncate(),m)}
            };
            (at,m.to_scale_rotation_translation().1.normalize())
        }).collect();
        Ok(Self{first,rate,keys})
    }
    fn at(&self,f:f32,cuts:&[u32])->(Vec3,Quat){
        let t=((f-self.first as f32)*self.rate as f32).clamp(0.0,(self.keys.len()-1) as f32);
        let i=t as usize;
        let j=(i+1).min(self.keys.len()-1);
        let next=j as u32;
        let u=if next%self.rate==0 && cuts.binary_search(&(self.first+next/self.rate)).is_ok(){0.0}else{t.fract()};
        let (p,a)=self.keys[i];let (q,b)=self.keys[j];
        if u == 0.0 { return (p, a); }
        (p.lerp(q,u),a.slerp(b,u))
    }
}
#[test]
fn follow_rotation_interpolates_in_place_and_never_blends_cuts() {
    let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let t = Attachment { first: 12, rate: 1, keys: vec![(Vec3::ZERO, Quat::IDENTITY), (Vec3::X, turn)] };
    let (at, rotation) = t.at(12.5, &[]);
    assert!((at.x - 0.5).abs() < 1e-5);
    assert!((rotation * Vec3::X).distance((Vec3::X + Vec3::Y).normalize()) < 1e-5);
    assert_eq!(t.at(12.5, &[13]), (Vec3::ZERO, Quat::IDENTITY));
    assert_eq!(t.at(13.0, &[13]), (Vec3::X, turn));
}

fn bake_target(ir:&SceneIr,name:&str)->Result<Vec<Vec3>>{
    Ok(Attachment::bake(ir,name,1,false)?.keys.into_iter().map(|k|k.0).collect())
}

// ---------- Rapier ----------

fn rv(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}
fn gv(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
fn rpose(p: Vec3, q: Quat) -> Pose {
    Pose::from_parts(rv(p), Rotation::from_xyzw(q.x, q.y, q.z, q.w))
}
fn gpose(p: &Pose) -> (Vec3, Quat) {
    (gv(p.translation), Quat::from_xyzw(p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w).normalize())
}

fn points(pieces: &[MeshPiece], scale: f32) -> Vec<Vector> {
    pieces
        .iter()
        .flat_map(|p| p.mesh.vertices.iter().map(|v| rv(p.local_mat.transform_point3(Vec3::from(v.pos)) * scale)))
        .collect()
}

fn collider(shape: Shape, pieces: &[MeshPiece], (lo, hi): (Vec3, Vec3), scale: f32) -> ColliderBuilder {
    let half = ((hi - lo) * 0.5 * scale).max(Vec3::splat(0.004));
    let centre = rv((lo + hi) * 0.5 * scale);
    match shape {
        Shape::Ball => ColliderBuilder::ball(half.max_element()).translation(centre),
        Shape::Hull => ColliderBuilder::convex_hull(&points(pieces, scale))
            .unwrap_or_else(|| ColliderBuilder::cuboid(half.x, half.y, half.z).translation(centre)),
        Shape::Box => ColliderBuilder::cuboid(half.x, half.y, half.z).translation(centre),
    }
}

struct Falling {
    prop: usize,
    copy: usize,
    /// Frame at which the solver takes over.
    release: f32,
    body: Option<RigidBodyHandle>,
    scale: f32,
}

struct Pushing {
    actor: usize,
    limbs: Vec<(RigidBodyHandle, BoneId, Vec3)>,
}

/// Move a kinematic body. Cuts and teleports must not hit anything like a train.
fn drive(w: &mut PhysicsWorld, h: RigidBodyHandle, p: Vec3, q: Quat) {
    let b = &mut w.bodies[h];
    let pose = rpose(p, q);
    if gv(b.translation()).distance(p) > 0.5 {
        b.set_position(pose, true);
    } else {
        b.set_next_kinematic_position(pose);
    }
}

fn simulate(m: &mut SceneMotion, ir: &SceneIr, meshes: &[&[MeshPiece]], set: &str, live: &[usize]) -> Result<()> {
    let clock = m.clock;
    let new_world = || {
        let mut w = PhysicsWorld::new();
        w.gravity = Vector::new(0.0, 0.0, -GRAVITY);
        w.integration_parameters.dt = clock.dt;
        let floor = ColliderBuilder::cuboid(200.0, 200.0, 5.0).translation(Vector::new(0.0, 0.0, -5.0));
        w.insert_collider(floor.friction(0.7).restitution(0.2), None);
        w
    };
    let mut w = new_world();
    let comps = ir.stages.iter().find(|s| s.name == set).map(|s| s.components.clone()).unwrap_or_default();
    // Objects also land on the scenery described with models (tables, steps, walls).
    let add_scenery = |w: &mut PhysicsWorld| {
        for part in comps.iter().filter_map(|c| ir.models.get(c.strip_prefix("model:")?)).flatten() {
            let solid = crate::models::build_model(std::slice::from_ref(part));
            let is_floor = bounds(&solid).1.z < 0.01;
            if let Some(c) = ColliderBuilder::convex_hull(&points(&solid, 1.0)).filter(|_| !is_floor) {
                w.insert_collider(c.friction(0.7).restitution(0.2), None);
            }
        }
    };
    add_scenery(&mut w);

    let mut falling: Vec<Falling> = Vec::new();
    let mut solids: Vec<(usize, usize, RigidBodyHandle)> = Vec::new();
    let mut breaking: Vec<usize> = Vec::new();
    for &idx in live {
        let spec = &ir.stage_props[idx];
        let motion = m.props[idx].as_ref().expect("prop con física");
        let Some(phy) = &spec.physics else {
            breaking.push(idx);
            continue;
        };
        for (copy, slot) in motion.slots.iter().enumerate() {
            let ready = spec.grow.as_ref().map_or(0, |g| g.at + g.frames).max(spec.window.map_or(0, |w| w[0]));
            let release = phy.at.unwrap_or(ready) as f32 + slot.delay;
            if phy.body == Body::Solid {
                let start = m.place(spec, motion, copy, release).unwrap_or(Mat4::from_translation(Vec3::Z * -50.0));
                let (s, q, p) = start.to_scale_rotation_translation();
                let h = w.insert_body(RigidBodyBuilder::kinematic_position_based().pose(rpose(p, q)));
                // Several convex pieces keep doorways and table legs open.
                for part in solid_parts(ir, spec, &meshes[idx]) {
                    let c = collider(Shape::Hull, &part, bounds(&part), s.x);
                    w.insert_collider(c.friction(phy.friction as Real).restitution(phy.bounce as Real), Some(h));
                }
                solids.push((idx, copy, h));
            } else {
                falling.push(Falling { prop: idx, copy, release, body: None, scale: 1.0 });
            }
        }
    }

    let mut pushing: Vec<Pushing> = Vec::new();
    for (ai, a) in ir.actors.iter().enumerate().filter(|(_, a)| a.solid && a.set == set) {
        let s = a.size as f32;
        let limb = |w: &mut PhysicsWorld, bone, half: [f32; 3], off: Vec3| {
            let h = w.insert_body(RigidBodyBuilder::kinematic_position_based().translation(Vector::new(0.0, 0.0, -80.0)));
            w.insert_collider(ColliderBuilder::cuboid(half[0] * s, half[1] * s, half[2] * s).friction(0.6), Some(h));
            (h, bone, off)
        };
        pushing.push(Pushing {
            actor: ai,
            limbs: vec![
                limb(&mut w, BoneId::Torso, [0.44, 0.23, 0.43], Vec3::Z * 0.43),
                limb(&mut w, BoneId::Head, [0.30, 0.30, 0.30], Vec3::Z * 0.30),
                limb(&mut w, BoneId::ArmL, [0.20, 0.21, 0.24], Vec3::Z * -0.18),
                limb(&mut w, BoneId::ArmR, [0.20, 0.21, 0.24], Vec3::Z * -0.18),
                limb(&mut w, BoneId::ForearmL, [0.20, 0.21, 0.21], Vec3::Z * -0.21),
                limb(&mut w, BoneId::ForearmR, [0.20, 0.21, 0.21], Vec3::Z * -0.21),
                limb(&mut w, BoneId::LegL, [0.20, 0.21, 0.21], Vec3::Z * -0.21),
                limb(&mut w, BoneId::LegR, [0.20, 0.21, 0.21], Vec3::Z * -0.21),
                limb(&mut w, BoneId::ShinL, [0.20, 0.23, 0.21], Vec3::Z * -0.22),
                limb(&mut w, BoneId::ShinR, [0.20, 0.23, 0.21], Vec3::Z * -0.22),
            ],
        });
    }

    // Reversed breaks run in a private world: they are a recording played backwards.
    for &idx in &breaking {
        let sh = ir.stage_props[idx].shatter.as_ref().unwrap();
        if sh.reverse {
            let mut own = new_world();
            add_scenery(&mut own);
            let bodies = break_apart(&mut own, m, ir, idx, (sh.at + sh.frames) as f32);
            let n = (sh.frames as f32 * clock.samples) as usize;
            let mut rec: Vec<Vec<(Vec3, Quat)>> = bodies.iter().map(|_| Vec::with_capacity(n + 1)).collect();
            for _ in 0..=n {
                for (r, (h, _)) in rec.iter_mut().zip(&bodies) {
                    r.push(gpose(own.bodies[*h].position()));
                }
                (0..clock.substeps).for_each(|_| own.step());
            }
            store(m, idx, sh.at as f32, bodies, rec);
        }
    }

    let first = falling
        .iter()
        .map(|f| f.release)
        .chain(breaking.iter().map(|&i| ir.stage_props[i].shatter.as_ref().unwrap()).filter(|s| !s.reverse).map(|s| s.at as f32))
        .fold(f32::MAX, f32::min);
    if first >= ir.end as f32 {
        return Ok(());
    }
    // A little run-up lets kinematic bodies pick up speed before the first contact.
    let begin = (first - 0.2 * m.fps).max(0.0).floor();
    let total = ((ir.end as f32 - begin) * clock.samples) as usize;
    let mut fall_rec: Vec<Vec<(Vec3, Quat)>> = vec![Vec::new(); falling.len()];
    let mut broken: Vec<(usize, f32, Vec<(RigidBodyHandle, f32)>, Vec<Vec<(Vec3, Quat)>>)> = Vec::new();

    for n in 0..=total {
        let f = begin + n as f32 / clock.samples;
        for (k, x) in falling.iter_mut().enumerate() {
            let spec = &ir.stage_props[x.prop];
            if x.body.is_none() && f >= x.release {
                let phy: &Physics<u32> = spec.physics.as_ref().unwrap();
                let motion = m.props[x.prop].as_ref().unwrap();
                let Some(now) = m.place(spec, motion, x.copy, f) else { continue };
                let (s, q, p) = now.to_scale_rotation_translation();
                // Keep the momentum of the keyframes: a thrown object leaves the hand moving.
                let before = m.place(spec, motion, x.copy, f - m.fps / 60.0).map_or(p, |b| b.w_axis.truncate());
                let carried = (p - before) * 60.0;
                let v = Vec3::from(phy.velocity.map(|v| v as f32)) + if carried.length() < 25.0 { carried } else { Vec3::ZERO };
                let spin = Vec3::from(phy.spin.map(|v| (v as f32).to_radians()));
                let h = w.insert_body(
                    RigidBodyBuilder::dynamic().pose(rpose(p, q)).linvel(rv(v)).angvel(rv(spin)).ccd_enabled(true),
                );
                let c = collider(phy.shape, &meshes[x.prop], (motion.lo, motion.hi), s.z);
                w.insert_collider(
                    c.friction(phy.friction as Real).restitution(phy.bounce as Real).density(phy.density as Real),
                    Some(h),
                );
                x.body = Some(h);
                x.scale = s.z;
                x.release = f;
            }
            if let Some(h) = x.body {
                fall_rec[k].push(gpose(w.bodies[h].position()));
            }
        }
        for &idx in &breaking {
            let sh = ir.stage_props[idx].shatter.as_ref().unwrap();
            if !sh.reverse && f >= sh.at as f32 && !broken.iter().any(|b| b.0 == idx) {
                let bodies = break_apart(&mut w, m, ir, idx, f);
                let rec = vec![Vec::new(); bodies.len()];
                broken.push((idx, f, bodies, rec));
            }
        }
        for (_, _, bodies, rec) in &mut broken {
            for (r, (h, _)) in rec.iter_mut().zip(bodies.iter()) {
                r.push(gpose(w.bodies[*h].position()));
            }
        }
        for step in 1..=clock.substeps {
            let g = f + step as f32 / (clock.samples * clock.substeps as f32);
            for (idx, copy, h) in &solids {
                let spec = &ir.stage_props[*idx];
                if spec.poses.is_empty() && spec.grow.is_none() && spec.vanish.is_none() && spec.bob.is_none() {
                    continue;
                }
                let hidden = spec.window.is_some_and(|[a, b]| g < a as f32 || g >= b as f32);
                let at = m.place(spec, m.props[*idx].as_ref().unwrap(), *copy, g).filter(|_| !hidden);
                let (_, q, p) = at.unwrap_or(Mat4::from_translation(Vec3::Z * -50.0)).to_scale_rotation_translation();
                drive(&mut w, *h, p, q);
            }
            for push in &pushing {
                let a = &ir.actors[push.actor];
                let hidden = a.window.is_some_and(|[s, e]| g < s as f32 || g >= e as f32);
                let pose = eval_actor_pose_ik(a, &comps, g, shot_start(ir, g as u32), ir.ik);
                let bones = compute_bones(Vec3::ZERO, &pose, SecondaryPose::default());
                for (i, (h, bone, off)) in push.limbs.iter().enumerate() {
                    let b = bones.get(*bone);
                    let (_, q, _) = b.to_scale_rotation_translation();
                    let p = if hidden { Vec3::new(i as f32 * 3.0, 0.0, -80.0) } else { b.transform_point3(*off) };
                    drive(&mut w, *h, p, q);
                }
            }
            w.step();
        }
        // Everything at rest and nothing left to disturb it: the last pose holds until the end.
        let pending = falling.iter().any(|x| x.body.is_none())
            || breaking.iter().any(|&i| !ir.stage_props[i].shatter.as_ref().unwrap().reverse && !broken.iter().any(|b| b.0 == i));
        let moving = w.bodies.iter().any(|(_, b)| b.body_type() == RigidBodyType::Dynamic && !b.is_sleeping());
        if !pending && !moving && pushing.is_empty() && solids.iter().all(|(i, ..)| ir.stage_props[*i].poses.is_empty()) {
            break;
        }
    }

    for (x, samples) in falling.iter().zip(fall_rec) {
        // Copies are pushed in order, so `tracks[copy]` lines up; never released = placed until the end.
        let start = if samples.is_empty() { f32::MAX } else { x.release };
        let samples = if samples.is_empty() { vec![(Vec3::ZERO, Quat::IDENTITY)] } else { samples };
        m.props[x.prop].as_mut().unwrap().tracks.push(Track { start, scale: x.scale, samples });
    }
    for (idx, start, bodies, rec) in broken {
        store(m, idx, start, bodies, rec);
    }
    Ok(())
}

/// Convex parts of a solid prop: each model part on its own, or the whole mesh for built-in kinds.
fn solid_parts(ir: &SceneIr, spec: &ResolvedStageProp, pieces: &[MeshPiece]) -> Vec<Vec<MeshPiece>> {
    match spec.kind.strip_prefix("model:").and_then(|k| ir.models.get(k)) {
        Some(parts) => parts.iter().map(|p| crate::models::build_model(std::slice::from_ref(p))).collect(),
        None => vec![pieces.to_vec()],
    }
}

fn store(m: &mut SceneMotion, idx: usize, start: f32, bodies: Vec<(RigidBodyHandle, f32)>, rec: Vec<Vec<(Vec3, Quat)>>) {
    m.props[idx].as_mut().unwrap().tracks =
        bodies.iter().zip(rec).map(|((_, scale), samples)| Track { start, scale: *scale, samples }).collect();
}

/// Replace a prop with its chunks at `frame`, flying away from its centre.
fn break_apart(w: &mut PhysicsWorld, m: &SceneMotion, ir: &SceneIr, idx: usize, frame: f32) -> Vec<(RigidBodyHandle, f32)> {
    let spec = &ir.stage_props[idx];
    let sh = spec.shatter.as_ref().unwrap();
    let motion = m.props[idx].as_ref().unwrap();
    let whole = m.place(spec, motion, 0, frame).unwrap_or(Mat4::IDENTITY);
    let (s, q, p) = whole.to_scale_rotation_translation();
    let centre = whole.transform_point3((motion.lo + motion.hi) * 0.5);
    motion
        .chunks
        .iter()
        .enumerate()
        .map(|(i, chunk)| {
            let r = |k: u32| hash01(sh.seed + 77, i as u32, k);
            let (lo, hi) = bounds(chunk);
            let mid = whole.transform_point3((lo + hi) * 0.5);
            let out = (mid - centre).normalize_or(Vec3::Z) + Vec3::new(r(0) - 0.5, r(1) - 0.5, 0.25 + r(2) * 0.5) * 0.7;
            let v = out * sh.force as f32 * (0.5 + 0.8 * r(3));
            let spin = (Vec3::new(r(4), r(5), r(6)) - 0.5) * 2.4 * sh.force as f32;
            // Spin about the chunk, not about the origin of the whole object.
            let v = v - spin.cross(mid - p);
            let h = w.insert_body(RigidBodyBuilder::dynamic().pose(rpose(p, q)).linvel(rv(v)).angvel(rv(spin)));
            // Slightly smaller colliders: neighbours start separated instead of exploding.
            let c = (lo + hi) * 0.5;
            let pts: Vec<Vector> = points(chunk, 1.0).iter().map(|v| rv((c + (gv(*v) - c) * 0.94) * s.x)).collect();
            let col = ColliderBuilder::convex_hull(&pts).unwrap_or_else(|| {
                ColliderBuilder::ball(((hi - lo).length() * 0.25 * s.x).max(0.01)).translation(rv(c * s.x))
            });
            w.insert_collider(col.friction(0.75).restitution(0.15), Some(h));
            (h, s.x)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use xrust3d_core::plan::compile_plan_spec;

    fn scene(extra: Value) -> (SceneIr, SceneMotion) {
        let mut plan = json!({
            "source":"demo", "end":180, "sets":{"A":["model:mesa"]},
            "models":{
                "mesa":[{"shape":"box","size":[2,2,0.1],"loc":[4,0,1.0],"color":"885533"}],
                "caja":[{"shape":"box","size":[0.4,0.4,0.4],"color":"cc8844"}],
                "torre":[{"shape":"box","size":[1,1,3],"loc":[0,0,1.5],"color":"999999"}]
            },
            "shots":[{"name":"P","set":"A","camera":[[0,[0,-9,2],[0,0,1],35,0],[179,[0,-8,2],[0,0,1],35,0]]}]
        });
        for (k, v) in extra.as_object().unwrap() {
            plan[k] = v.clone();
        }
        let ir = compile_plan_spec(&serde_json::from_value(plan).unwrap(), "demo", &[]).unwrap();
        let meshes: Vec<_> = ir
            .stage_props
            .iter()
            .map(|p| crate::models::build_model(&ir.models[p.kind.strip_prefix("model:").unwrap()]))
            .collect();
        let m = SceneMotion::new(&ir, &meshes).unwrap();
        (ir, m)
    }

    fn prop(kind: &str, extra: Value) -> Value {
        let mut p = json!({"name":"X","kind":format!("model:{kind}"),"set":"A"});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        json!({ "stage_props": [p] })
    }

    fn pos(p: &Placed) -> Vec3 {
        p.mat.w_axis.truncate()
    }

    #[test]
    fn pendulum_keeps_its_pin_and_real_time() {
        let sample = |fps, length| {
            let mut p = prop("torre", json!({"loc":[0,0,2],"sway":{"pendulum":length,"amount":2}}));
            p["fps"] = json!(fps);
            let (ir, m) = scene(p);
            let at = m.instances(&ir, 0, fps as f32 / 2.0)[0].mat;
            let top = at.transform_point3(Vec3::Z * 3.0);
            assert!(top.distance(Vec3::Z * 5.0) < 0.001, "{top:?}");
            at.transform_point3(Vec3::ZERO)
        };
        let a = sample(30, 0.5);
        assert!(a.distance(sample(60,0.5)) < 0.0001);
        assert!(a.distance(sample(30,1.8)) > 0.01);
    }

    #[test]
    fn falling_at_half_a_second_is_independent_of_authoring_fps() {
        let mut heights = Vec::new();
        for fps in [24, 30, 60, 120] {
            let mut p = prop("caja", json!({"loc":[0,0,6],"physics":{"at": fps / 2}}));
            p["fps"] = json!(fps);
            let (ir, m) = scene(p);
            let z = pos(&m.instances(&ir, 0, fps as f32)[0]).z;
            assert!((z - (6.0 - 0.5 * GRAVITY * 0.25)).abs() < 0.03, "{fps}: {z}");
            heights.push(z);
        }
        assert!(heights.windows(2).all(|pair| (pair[0]-pair[1]).abs() < 0.0001), "{heights:?}");
    }

    #[test]
    fn dropped_boxes_rest_on_the_floor_and_on_scenery() {
        let (ir, m) = scene(prop("caja", json!({"loc":[0,0,3],"physics":{"at":10}})));
        assert!((pos(&m.instances(&ir, 0, 5.0)[0]).z - 3.0).abs() < 1e-4, "waits until released");
        assert!((pos(&m.instances(&ir, 0, 179.0)[0]).z - 0.2).abs() < 0.02, "rests on the floor");
        // Free fall: 1/2 g t^2 after 15 frames.
        let fell = 3.0 - pos(&m.instances(&ir, 0, 25.0)[0]).z;
        assert!((fell - 0.5 * GRAVITY * 0.25).abs() < 0.06, "{fell}");
        let (ir, m) = scene(prop("caja", json!({"loc":[4,0,3],"physics":{"at":0}})));
        assert!((pos(&m.instances(&ir, 0, 179.0)[0]).z - 1.25).abs() < 0.03, "rests on the table");
    }

    #[test]
    fn thousands_of_scattered_copies_fill_the_area_without_clumps() {
        let spots = scattered(5000, Vec3::new(200.0, 100.0, 0.0), 3);
        assert_eq!(spots.len(), 5000);
        assert!(spots.iter().all(|p| p.x.abs() <= 100.0 && p.y.abs() <= 50.0 && p.z == 0.0));
        let mut quarters = [0; 4];
        spots.iter().for_each(|p| quarters[usize::from(p.x > 0.0) + 2 * usize::from(p.y > 0.0)] += 1);
        assert!(quarters.iter().all(|q| (1150..1350).contains(q)), "{quarters:?}");
        let near = (0..500).filter(|&i| spots[..500].iter().enumerate().any(|(j, q)| i != j && spots[i].distance(*q) < 0.35)).count();
        assert!(near < 10, "{near}");
    }

    #[test]
    fn stacks_do_not_interpenetrate() {
        let (ir, m) = scene(prop("caja", json!({
            "loc":[0,0,0.5],"physics":{},"copies":{"pattern":"stack","count":6,"size":[0,0,0.7],"jitter":0.03}
        })));
        let now = m.instances(&ir, 0, 179.0);
        for i in 0..now.len() {
            assert!(pos(&now[i]).z > 0.18);
            for j in 0..i {
                assert!(pos(&now[i]).distance(pos(&now[j])) > 0.38, "{i} and {j} overlap");
            }
        }
    }

    #[test]
    fn growth_starts_hidden_and_ends_exactly_at_the_authored_object() {
        for mode in ["pop", "rise", "stretch", "sprout"] {
            let (ir, m) = scene(prop("torre", json!({"loc":[1,2,0],"grow":{"mode":mode,"at":20,"frames":30}})));
            assert!(m.instances(&ir, 0, 20.0).is_empty(), "{mode}");
            assert_eq!(m.instances(&ir, 0, 30.0).len(), 1);
            let end = m.instances(&ir, 0, 50.0)[0].mat;
            assert!(end.abs_diff_eq(Mat4::from_translation(Vec3::new(1.0, 2.0, 0.0)), 1e-3), "{mode}: {end}");
        }
        let (ir, m) = scene(prop("torre", json!({"vanish":{"mode":"pop","at":20,"frames":10}})));
        assert_eq!((m.instances(&ir, 0, 19.0).len(), m.instances(&ir, 0, 31.0).len()), (1, 0));
    }

    #[test]
    fn swarm_is_continuous_through_every_phase() {
        let (ir, m) = scene(prop("caja", json!({
            "copies":{"pattern":"scatter","count":25,"size":[3,3,0.2],"stagger":0.6},
            "swarm":[
                {"mode":"stream","at":10,"frames":30,"to":[0,0,2],"arc":0.5},
                {"mode":"orbit","at":45,"frames":60,"to":[0,0,2],"radius":1.5},
                {"mode":"vortex","at":110,"frames":40,"to":[0,0,0.5],"radius":1.0}
            ]
        })));
        let mut prev: Option<Vec<Vec3>> = None;
        for k in 0..400 {
            let now: Vec<Vec3> = m.instances(&ir, 0, k as f32 * 0.25).iter().map(pos).collect();
            if let Some(p) = prev.filter(|p| p.len() == now.len()) {
                for (a, b) in p.iter().zip(&now) {
                    assert!(a.distance(*b) < 0.25, "jump of {} at f{}", a.distance(*b), k as f32 * 0.25);
                }
            }
            prev = Some(now);
        }
        assert!(m.instances(&ir, 0, 175.0).is_empty(), "the last phase swallows everything");
    }

    #[test]
    fn a_rain_of_paper_appears_in_turn_bends_in_the_air_and_rests_in_a_pile() {
        let mut plan = prop("hoja", json!({
            "loc":[0,0,6],"flex":1,"copies":{"pattern":"scatter","count":200,"size":[4,4,1],"stagger":0.3},
            "swarm":[{"mode":"flutter","at":10,"frames":60,"to":[0,0,0.02],"radius":2.0,"arc":0.5}]
        }));
        plan["models"] = json!({"hoja":[{"shape":"sheet","size":[0.3,0.13,0.004],"color":"66cc88"}],"mesa":[{"shape":"box","size":[2,2,0.1],"loc":[9,0,1.0],"color":"885533"}]});
        let (ir, m) = scene(plan);
        assert!(m.instances(&ir, 0, 5.0).is_empty(), "no paper waits in the sky before its turn");
        let falling = m.instances(&ir, 0, 45.0);
        assert!(falling.len() > 50 && falling.len() < 200);
        assert!(falling.iter().filter(|p| p.bend.is_some_and(|b| b[0].abs() > 0.02)).count() > falling.len() / 4, "it bends as it falls");
        let (a, b) = (m.instances(&ir, 0, 140.0), m.instances(&ir, 0, 170.0));
        assert_eq!(b.len(), 200);
        for (p, q) in a.iter().zip(&b) {
            assert!(pos(p).distance(pos(q)) < 1e-3, "once down it stays down");
            assert!((0.0..=0.75).contains(&pos(q).z) && pos(q).truncate().length() < 2.4, "{}", pos(q));
        }
        assert!(b.iter().any(|p| pos(p).z > 0.25), "it piles up in the middle");
    }

    #[test]
    fn breaking_starts_whole_and_reversed_breaking_ends_whole() {
        let (ir, m) = scene(prop("torre", json!({"shatter":{"at":30,"pieces":20}})));
        assert!(m.instances(&ir, 0, 29.0)[0].chunk.is_none());
        let first = m.instances(&ir, 0, 30.0);
        assert!(first.len() > 14 && first.iter().all(|p| p.mat.abs_diff_eq(Mat4::IDENTITY, 1e-3)));
        assert!(m.instances(&ir, 0, 179.0).iter().any(|p| pos(p).length() > 0.5));
        let (ir, m) = scene(prop("torre", json!({"shatter":{"at":30,"frames":50,"pieces":20,"reverse":true}})));
        assert!(m.instances(&ir, 0, 10.0).iter().any(|p| pos(p).length() > 0.5));
        assert!(m.instances(&ir, 0, 79.9).iter().all(|p| pos(p).length() < 0.08));
        assert!(m.instances(&ir, 0, 80.0)[0].chunk.is_none());
    }

    #[test]
    fn a_solid_actor_pushes_what_it_walks_into() {
        let mut plan = prop("caja", json!({"loc":[0,-1.5,0.21],"physics":{"at":0}}));
        plan["actors"] = json!([{"name":"I","kind":"star_isco","set":"A","rig":"articulated","solid":true,
            "poses":[[0,{"loc":[0,0.5,0]}],[90,{"loc":[0,-2.5,0]}]]}]);
        let (ir, m) = scene(plan);
        let end = pos(&m.instances(&ir, 0, 170.0)[0]);
        assert!((end - Vec3::new(0.0, -1.5, 0.2)).length() > 0.4, "the box did not move: {end}");
    }
}
