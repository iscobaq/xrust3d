//! Reads a plan the way an editor watches a cut: which shots are dead, and which cuts make the eye jump.
//! Needs no GPU.

use crate::anim::{eval_actor_pose_ik, eval_camera, project_world_to_canvas, EvalCamera};
use crate::cast::compute_bones;
use crate::physics::SecondaryPose;
use glam::{Vec2, Vec3};
use xrust3d_core::plan::{ResolvedActor, ResolvedShot};
use xrust3d_core::SceneIr;

/// Frame height share per frame below which a body reads as still.
const STILL: f32 = 0.0009;
const SCREEN: (u32, u32) = (1080, 1920);

#[derive(Debug, Clone)]
pub struct Note {
    pub frame: u32,
    pub shot: String,
    pub kind: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub shots: usize,
    /// Median length of a shot, in seconds.
    pub shot_secs: f32,
    /// Share of shots that open with somebody or something already moving.
    pub open_moving: f32,
    /// Median movement of the liveliest body, in thousandths of the frame height per frame.
    pub energy: f32,
    pub notes: Vec<Note>,
}

fn seen(a: &ResolvedActor, shot: &ResolvedShot, f: u32) -> bool {
    a.set == shot.set && a.window.is_none_or(|w| f >= w[0] && f < w[1])
}

/// Head, chest and hands on the stage.
fn points(ir: &SceneIr, a: &ResolvedActor, shot: &ResolvedShot, f: f32) -> [Vec3; 4] {
    let none = Vec::new();
    let stage = ir.stages.iter().find(|s| s.name == a.set).map_or(&none, |s| &s.components);
    let b = compute_bones(Vec3::ZERO, &eval_actor_pose_ik(a, stage, f, shot.start as f32, ir.ik), SecondaryPose::default());
    [b.head.transform_point3(Vec3::Z * 0.35), b.torso.transform_point3(Vec3::Z * 0.4), b.palm_l.transform_point3(Vec3::ZERO), b.palm_r.transform_point3(Vec3::ZERO)]
}

/// Position in units of the frame height, if it is inside the picture.
fn on_screen(cam: &EvalCamera, size: (u32, u32), p: Vec3) -> Option<Vec2> {
    let [u, v] = project_world_to_canvas(cam.view_proj, p, size.0 as f32, size.1 as f32)?;
    let inside = u > 0.0 && v > 0.0 && u < size.0 as f64 && v < size.1 as f64;
    inside.then(|| Vec2::new(u as f32, v as f32) / size.1 as f32)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

pub fn review(ir: &SceneIr) -> Report {
    let size = if ir.portrait { SCREEN } else { (SCREEN.1, SCREEN.0) };
    let wide = size.0 as f32 / size.1 as f32;
    let camera = |s: &ResolvedShot, f: f32| eval_camera(s, Vec3::ZERO, f, size.0, size.1);
    let secs = |f: u32| f as f32 / ir.fps.max(1) as f32;
    let mut r = Report { shots: ir.shots.len(), shot_secs: median(ir.shots.iter().map(|s| secs(s.end - s.start)).collect()), ..Default::default() };
    let (mut energy, mut opened) = (Vec::new(), 0);

    for s in &ir.shots {
        let mut note = |frame: u32, kind: &'static str, text: String| r.notes.push(Note { frame, shot: s.name.clone(), kind, text });
        // Things move too: keyed props, physics, swarms, rain, fire and changes of light count as life.
        let thing = |f: u32| {
            ir.stage_props.iter().filter(|p| p.set == s.set && p.window.is_none_or(|w| f >= w[0] && f < w[1])).any(|p| {
                let keyed = p.poses.windows(2).any(|w| f >= w[0].0 && f <= w[1].0);
                keyed || p.bob.is_some() || p.rain.is_some() || p.swarm.iter().any(|x| f >= x.at) || p.physics.as_ref().is_some_and(|x| { let at = x.at.or(p.window.map(|w| w[0])).unwrap_or(0); f >= at && f < at + 45 })
            }) || ir.actors.iter().any(|a| seen(a, s, f) && !a.auras.is_empty())
        };
        // Movement of the liveliest body, leaving the camera out: the same camera sees both instants.
        let life = |f: u32| -> f32 {
            let cam = camera(s, f as f32);
            ir.actors
                .iter()
                .filter(|a| seen(a, s, f) && seen(a, s, f + 1))
                .filter_map(|a| {
                    let (p, q) = (points(ir, a, s, f as f32), points(ir, a, s, f as f32 + 1.0));
                    let moves: Vec<f32> = p.iter().zip(&q).filter_map(|(p, q)| Some(on_screen(&cam, size, *p)?.distance(on_screen(&cam, size, *q)?))).collect();
                    (!moves.is_empty()).then(|| moves.iter().sum::<f32>() / moves.len() as f32)
                })
                .fold(0.0, f32::max)
        };
        let step = 2;
        let lives: Vec<(u32, f32, bool)> = (s.start..s.end - 1).step_by(step).map(|f| (f, life(f), thing(f))).collect();
        energy.extend(lives.iter().map(|l| l.1 * 1000.0));
        let opens = lives.iter().take(3).any(|l| l.1 > STILL || l.2);
        opened += opens as usize;
        if !opens {
            note(s.start, "abre quieto", "nada se mueve en los primeros cuadros: empieza el gesto antes del corte".into());
        }
        let (mut run, mut worst) = (0, (0, 0));
        for l in &lives {
            run = if l.1 < STILL && !l.2 { run + step } else { 0 };
            if run > worst.0 {
                worst = (run, l.0);
            }
        }
        if worst.0 >= 14 {
            note(worst.1 - worst.0 as u32 + step as u32, "tramo muerto", format!("{:.1} s sin que nadie se mueva: añade un gesto o corta antes", worst.0 as f32 / ir.fps.max(1) as f32));
        }
        let long = secs(s.end - s.start);
        if long > 4.0 {
            note(s.start, "plano largo", format!("dura {long:.1} s; los Shorts de referencia cambian cada 1-1.5 s"));
        }
    }

    for w in ir.shots.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.set != b.set {
            continue;
        }
        let mut note = |kind: &'static str, text: String| r.notes.push(Note { frame: b.start, shot: b.name.clone(), kind, text });
        let (fa, fb) = (a.end - 1, b.start);
        let (ca, cb) = (camera(a, fa as f32), camera(b, fb as f32));
        let look = |c: &EvalCamera| c.target - c.eye;
        let turn = look(&ca).angle_between(look(&cb)).to_degrees();
        let zoom = (look(&cb).length() / cb.lens_mm) / (look(&ca).length() / ca.lens_mm);
        let near = ca.target.distance(cb.target) < look(&ca).length() * 0.25;
        if near && turn < 18.0 && (0.72..1.38).contains(&zoom) {
            note("salto de cámara", format!("casi el mismo encuadre ({turn:.0}°, tamaño x{:.2}): gira más de 30° o cambia claramente el tamaño", 1.0 / zoom));
        }
        // The same people, before and after the cut.
        let pairs: Vec<(&ResolvedActor, Vec2, Vec2, Vec3, Vec3)> = ir
            .actors
            .iter()
            .filter(|x| seen(x, a, fa))
            .filter_map(|x| {
                let y = ir.actors.iter().find(|y| y.who == x.who && seen(y, b, fb))?;
                let (p, q) = (points(ir, x, a, fa as f32), points(ir, y, b, fb as f32));
                // Leave out the passers-by at the back.
                let close = |c: &EvalCamera, p: Vec3| c.eye.distance(p) < look(c).length() * 1.6;
                (close(&ca, p[0]) || close(&cb, q[0])).then_some(())?;
                Some((x, on_screen(&ca, size, p[0])?, on_screen(&cb, size, q[0])?, p[1], q[1]))
            })
            .collect();
        let moved: Vec<String> = pairs.iter().filter(|(_, _, _, p, q)| p.distance(*q) > 0.9).map(|(x, _, _, p, q)| format!("{} ({:.1} m)", x.who, p.distance(*q))).collect();
        if !moved.is_empty() {
            note("cambia de sitio", format!("{} no siguen donde estaban al cortar", moved.join(", ")));
        }
        if let [first, second] = pairs.as_slice() {
            // Both cameras on the same instant: people may cross each other, the camera may not.
            let side = |c: &EvalCamera| Some(on_screen(c, size, first.4)?.x - on_screen(c, size, second.4)?.x);
            let (before, after) = (side(&ca).unwrap_or(0.0), side(&cb).unwrap_or(0.0));
            if before * after < 0.0 && before.abs().min(after.abs()) > wide * 0.14 {
                note("cruza el eje", format!("{} y {} intercambian los lados de la pantalla: pon la cámara del mismo lado", first.0.who, second.0.who));
            }
        }
        if let [one] = pairs.as_slice() {
            let jump = (one.1.x - one.2.x).abs() / wide;
            if jump > 0.5 {
                note("la vista busca", format!("{} pasa de un lado a otro de la pantalla ({:.0} % del ancho)", one.0.who, jump * 100.0));
            }
        }
    }
    r.notes.sort_by_key(|n| n.frame);
    r.open_moving = opened as f32 / ir.shots.len().max(1) as f32;
    r.energy = median(energy);
    r
}
