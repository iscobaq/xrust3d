//! Continuity between shots, worked out when a plan is compiled: gestures that carry over a cut and
//! cameras that travel with an actor. The fluid motion itself lives in `xrust3d-render3d/src/flow.rs`.

use crate::plan::{ActorPose, CameraTrack, ResolvedActor, ResolvedCameraKey, ResolvedShot};
use anyhow::{bail, Result};

/// Value of one pose channel at `frame`, straight between keys.
fn channel<const N: usize>(a: &ResolvedActor, frame: f64, get: impl Fn(&ActorPose) -> Option<[f64; N]>) -> Option<[f64; N]> {
    let keys = a.poses.iter().filter_map(|(k, p)| get(p).map(|v| (*k as f64, v)));
    let mut prev: Option<(f64, [f64; N])> = None;
    for (k, v) in keys {
        if k > frame {
            let Some((k0, v0)) = prev else { return Some(v) };
            let u = (frame - k0) / (k - k0);
            return Some(std::array::from_fn(|i| v0[i] + (v[i] - v0[i]) * u));
        }
        prev = Some((k, v));
    }
    prev.map(|(_, v)| v)
}

/// Where an actor stands at `frame`.
pub fn place(a: &ResolvedActor, frame: f64) -> [f64; 3] {
    channel(a, frame, |p| p.loc).unwrap_or(a.loc)
}

/// A person whose next entry starts where the last one ended goes on with the same gesture.
pub fn carry_over_cuts(actors: &mut [ResolvedActor]) {
    let found: Vec<Option<ActorPose>> = actors
        .iter()
        .map(|b| {
            let [start, _] = b.window.filter(|w| b.flow > 0.0 && w[0] > 0)?;
            let here = place(b, start as f64);
            let a = actors.iter().find(|a| {
                let near = |e: u32| {
                    let there = place(a, e as f64);
                    (0..3).map(|i| (there[i] - here[i]).powi(2)).sum::<f64>().sqrt() < 1.6
                };
                a.who == b.who && a.name != b.name && a.set == b.set && a.window.is_some_and(|w| w[0] < start && w[1].abs_diff(start) <= 3 && near(w[1]))
            })?;
            let end = start as f64 - 1.0;
            Some(ActorPose {
                torso: channel(a, end, |p| p.torso),
                head: channel(a, end, |p| p.head),
                arm_l: channel(a, end, |p| p.arm_l),
                arm_r: channel(a, end, |p| p.arm_r),
                elbows: channel(a, end, |p| p.elbows),
                ..Default::default()
            })
        })
        .collect();
    for (a, carry) in actors.iter_mut().zip(found) {
        a.carry = carry;
    }
}

/// Rewrites the camera keys so that the shot travels with the actor.
pub fn track_camera(shot: &mut ResolvedShot, t: &CameraTrack, actors: &[ResolvedActor]) -> Result<()> {
    let Some(a) = actors.iter().find(|a| a.name == t.actor && a.set == shot.set) else {
        bail!("La cámara de '{}' sigue a '{}', que no está en ese escenario", shot.name, t.actor);
    };
    if !(0.0..=1.5).contains(&t.amount) || !(0.0..=30.0).contains(&t.lag) {
        bail!("La cámara de '{}': `amount` va de 0 a 1.5 y `lag` de 0 a 30", shot.name);
    }
    let (start, last) = (shot.start as f64, (shot.end - 1) as f64);
    // Average over a window: the camera has weight and does not copy every step.
    let smooth = |f: f64| -> [f64; 3] {
        let mut sum = [0.0; 3];
        for i in -4..=4 {
            let p = place(a, (f - t.lag + i as f64 * 1.5).clamp(start, last));
            (0..3).for_each(|k| sum[k] += p[k] / 9.0);
        }
        sum
    };
    let origin = smooth(start);
    let old = std::mem::take(&mut shot.camera);
    let mut f = shot.start;
    loop {
        let i = old.windows(2).position(|w| f <= w[1].frame).unwrap_or(old.len() - 2);
        let (a, b) = (&old[i], &old[i + 1]);
        let u = (f - a.frame) as f64 / (b.frame - a.frame) as f64;
        // Several keys ease one into the next; a single move is one steady glide.
        let u = if old.len() > 2 { u * u * (3.0 - 2.0 * u) } else { u };
        let now = smooth(f as f64);
        let move_ = |x: [f64; 3], y: [f64; 3]| std::array::from_fn(|k| x[k] + (y[k] - x[k]) * u + (now[k] - origin[k]) * t.amount);
        shot.camera.push(ResolvedCameraKey {
            frame: f,
            eye: move_(a.eye, b.eye),
            target: move_(a.target, b.target),
            lens_mm: a.lens_mm + (b.lens_mm - a.lens_mm) * u,
            roll_deg: a.roll_deg + (b.roll_deg - a.roll_deg) * u,
        });
        if f == shot.end - 1 {
            return Ok(());
        }
        f = if f + 6 > shot.end - 1 { shot.end - 1 } else { f + 3 };
    }
}
