use crate::ayudas::{AnchorTrackFile, CompiledTrack};
use crate::motion::ActionKind;
use crate::plan::{ActorPose, ResolvedActor, ResolvedShot, SceneIr};
use anyhow::Result;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct CoherenceIssue {
    pub gate: String,
    pub severity: String, // "ERROR" | "WARN"
    pub frame: u32,
    pub message: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CoherenceReport {
    pub issues: Vec<CoherenceIssue>,
}

impl CoherenceReport {
    pub fn errors(&self) -> impl Iterator<Item = &CoherenceIssue> {
        self.issues.iter().filter(|i| i.severity == "ERROR")
    }

    pub fn warnings(&self) -> impl Iterator<Item = &CoherenceIssue> {
        self.issues.iter().filter(|i| i.severity == "WARN")
    }

    pub fn has_errors(&self) -> bool {
        self.errors().next().is_some()
    }
}

/// Evaluate an actor's interpolated 3D position (stage-local) at frame `f`.
fn eval_actor_loc(actor: &ResolvedActor, f: u32) -> [f64; 3] {
    let loc_keys: Vec<(u32, [f64; 3])> = actor
        .poses
        .iter()
        .filter_map(|(kf, p)| p.loc.map(|l| (*kf, l)))
        .collect();
    if loc_keys.is_empty() {
        return actor.loc;
    }
    if f <= loc_keys[0].0 {
        return loc_keys[0].1;
    }
    let last = loc_keys.len() - 1;
    if f >= loc_keys[last].0 {
        return loc_keys[last].1;
    }
    for w in loc_keys.windows(2) {
        let (f0, p0) = w[0];
        let (f1, p1) = w[1];
        if f0 <= f && f <= f1 {
            let t = (f - f0) as f64 / (f1 - f0).max(1) as f64;
            return [
                p0[0] + (p1[0] - p0[0]) * t,
                p0[1] + (p1[1] - p0[1]) * t,
                p0[2] + (p1[2] - p0[2]) * t,
            ];
        }
    }
    actor.loc
}

/// Animated `scale` multiplier at frame `f`.
fn eval_actor_scale(actor: &ResolvedActor, f: u32) -> f64 {
    let keys: Vec<(u32, f64)> = actor.poses.iter().filter_map(|(k, p)| p.scale.map(|s| (*k, s))).collect();
    let Some(first) = keys.first() else { return 1.0 };
    if f <= first.0 {
        return first.1;
    }
    for w in keys.windows(2) {
        if f <= w[1].0 {
            let t = (f - w[0].0) as f64 / (w[1].0 - w[0].0).max(1) as f64;
            return w[0].1 + (w[1].1 - w[0].1) * t;
        }
    }
    keys[keys.len() - 1].1
}

fn actor_visible_at(actor: &ResolvedActor, f: u32) -> bool {
    match actor.window {
        Some([a, b]) => f >= a && f < b,
        None => true,
    }
}

fn eval_camera_at(shot: &ResolvedShot, f: u32) -> ([f64; 3], [f64; 3], f64) {
    let keys = &shot.camera;
    if f <= keys[0].frame {
        return (keys[0].eye, keys[0].target, keys[0].lens_mm);
    }
    let last = keys.len() - 1;
    if f >= keys[last].frame {
        return (keys[last].eye, keys[last].target, keys[last].lens_mm);
    }
    for w in keys.windows(2) {
        if w[0].frame <= f && f <= w[1].frame {
            let t = (f - w[0].frame) as f64 / (w[1].frame - w[0].frame).max(1) as f64;
            let lerp3 = |a: [f64; 3], b: [f64; 3]| {
                [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]
            };
            return (
                lerp3(w[0].eye, w[1].eye),
                lerp3(w[0].target, w[1].target),
                w[0].lens_mm + (w[1].lens_mm - w[0].lens_mm) * t,
            );
        }
    }
    (keys[0].eye, keys[0].target, keys[0].lens_mm)
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
#[inline]
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a).max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Project a 3D world point into normalized screen coords `[u, v]` (0..1 top-left) and depth `z`.
fn project_point(
    pt: [f64; 3],
    eye: [f64; 3],
    target: [f64; 3],
    lens_mm: f64,
    portrait: bool,
) -> (f64, f64, f64) {
    let fwd = norm3(sub3(target, eye));
    let world_up = [0.0, 0.0, 1.0];
    let right = norm3(cross3(fwd, world_up));
    let up = cross3(right, fwd);
    let d = sub3(pt, eye);
    let z = dot3(d, fwd);
    let x = dot3(d, right);
    let y = dot3(d, up);
    let aspect = if portrait { 9.0 / 16.0 } else { 16.0 / 9.0 };
    let sensor_w = if portrait { 36.0 * aspect } else { 36.0 };
    let sensor_h = sensor_w / aspect;
    let half_w = z * (sensor_w / (2.0 * lens_mm));
    let half_h = z * (sensor_h / (2.0 * lens_mm));
    let u = 0.5 + x / (2.0 * half_w.max(1e-6));
    let v = 0.5 - y / (2.0 * half_h.max(1e-6));
    (u, v, z)
}

/// Run all static 3D coherence & rhythm gates on a compiled `SceneIr`.
pub fn audit_scene_coherence(ir: &SceneIr) -> CoherenceReport {
    let mut rep = CoherenceReport::default();

    // ---------- GATE C1: Zero Actor-to-Actor Collisions ----------
    let min_sep = 1.22_f64;
    for sh in &ir.shots {
        let stage_actors: Vec<&ResolvedActor> = ir
            .actors
            .iter()
            .filter(|a| a.set == sh.set)
            .collect();
        if stage_actors.len() < 2 {
            continue;
        }
        // Check every 3 frames + exact endpoints inside the shot
        let mut frames: Vec<u32> = (sh.start..sh.end).step_by(3).collect();
        if sh.end > sh.start {
            frames.push(sh.end - 1);
        }
        let mut reported_pair = std::collections::HashSet::new();
        for f in frames {
            for i in 0..stage_actors.len() {
                if !actor_visible_at(stage_actors[i], f) {
                    continue;
                }
                let pi = eval_actor_loc(stage_actors[i], f);
                for j in (i + 1)..stage_actors.len() {
                    if !actor_visible_at(stage_actors[j], f) {
                        continue;
                    }
                    let pj = eval_actor_loc(stage_actors[j], f);
                    let dx = pi[0] - pj[0];
                    let dy = pi[1] - pj[1];
                    let dz = pi[2] - pj[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let packed = |a: &ResolvedActor| {
                        a.opts.get("mounted").and_then(|v| v.as_bool()).unwrap_or(false)
                            || a.opts.get("crowd_pack").and_then(|v| v.as_bool()).unwrap_or(false)
                    };
                    let pair_min = if packed(stage_actors[i]) && packed(stage_actors[j]) {
                        0.42
                    } else {
                        min_sep
                    };
                    if dist < pair_min && reported_pair.insert((i, j)) {
                        rep.issues.push(CoherenceIssue {
                            gate: "C1_ACTOR_COLLISION".into(),
                            severity: "ERROR".into(),
                            frame: f,
                            message: format!(
                                "Colisión en '{}' ({}): '{}' y '{}' están a solo {:.2}m (< {:.2}m)",
                                sh.name, sh.set, stage_actors[i].name, stage_actors[j].name, dist, pair_min
                            ),
                        });
                    }
                }
            }
        }
    }

    // ---------- GATE C2: Zero Ghost Sliding (moving without footwork) ----------
    for actor in &ir.actors {
        let loc_poses: Vec<(u32, [f64; 3], &ActorPose)> = actor
            .poses
            .iter()
            .filter_map(|(f, p)| p.loc.map(|l| (*f, l, p)))
            .collect();
        for w in loc_poses.windows(2) {
            let (f0, p0, pose0) = w[0];
            let (f1, p1, pose1) = w[1];
            let dt = f1.saturating_sub(f0);
            if dt <= 2 {
                continue; // Intentional cut teleport between shots
            }
            let horiz = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
            let airborne = (p1[2] - p0[2]).abs() > 0.15;
            let legs_moved = pose0
                .legs
                .map(|[a, b]| a.abs() > 5.0 || b.abs() > 5.0)
                .unwrap_or(false)
                || pose1
                    .legs
                    .map(|[a, b]| a.abs() > 5.0 || b.abs() > 5.0)
                    .unwrap_or(false);
            // Rust's grounded stride is distance driven. Only a genuinely unsupported
            // move should trigger the static warning, including slow drifting holds.
            let speed = horiz * 30.0 / dt as f64;
            let auto_stride = p0[2].abs().max(p1[2].abs()) < 0.08 && (0.38..14.0).contains(&speed);
            let visible = ir.shots.iter().any(|sh| sh.set == actor.set
                && sh.start.max(f0) + 2 < sh.end.min(f1));
            if horiz > 0.65 && !legs_moved && !airborne && !auto_stride && visible {
                rep.issues.push(CoherenceIssue {
                    gate: "C2_GHOST_SLIDING".into(),
                    severity: "WARN".into(),
                    frame: f0,
                    message: format!(
                        "'{}' desliza {:.2}m (f{f0}..f{f1}) sin animar piernas (`legs`)",
                        actor.name, horiz
                    ),
                });
            }
            // Catch accidental moonwalking / walking backwards unless explicitly tumbling/dodging.
            if horiz > 0.70 && !airborne && visible {
                let mid = (f0 + f1) / 2;
                let yaw_deg = actor
                    .poses
                    .iter()
                    .rev()
                    .find(|(kf, p)| *kf <= mid && p.yaw.is_some())
                    .and_then(|(_, p)| p.yaw)
                    .unwrap_or(actor.yaw);
                let tilted = pose0.root_rot.is_some_and(|r| r[0].abs() > 20.0 || r[1].abs() > 20.0)
                    || pose1.root_rot.is_some_and(|r| r[0].abs() > 20.0 || r[1].abs() > 20.0);
                let recoil_act = actor.actions.iter().any(|a| {
                    a.at <= f1
                        && a.end() >= f0
                        && matches!(
                            a.kind,
                            crate::motion::ActionKind::FallBack
                                | crate::motion::ActionKind::Backflip
                                | crate::motion::ActionKind::Dodge
                                | crate::motion::ActionKind::Pull
                        )
                });
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let rad = yaw_deg.to_radians();
                let along = (dx * rad.sin() + dy * (-rad.cos())) / horiz;
                if !tilted && !recoil_act && along < -0.45 {
                    let ideal = dx.atan2(-dy).to_degrees();
                    rep.issues.push(CoherenceIssue {
                        gate: "C2_WALKING_BACKWARDS".into(),
                        severity: "ERROR".into(),
                        frame: f0,
                        message: format!(
                            "'{}' camina hacia atrás {:.2}m (f{f0}..f{f1}, yaw={:.0}°, frente natural ~{:.0}°)",
                            actor.name, horiz, yaw_deg, ideal
                        ),
                    });
                }
            }
        }
    }

    // ---------- GATE C5: a knock must be able to touch its target ----------
    for actor in &ir.actors {
        for act in &actor.actions {
            let (ActionKind::Knock, Some(t)) = (act.kind, act.target) else { continue };
            let f = act.at + act.frames / 2;
            let size = actor.size * eval_actor_scale(actor, f);
            let loc = eval_actor_loc(actor, f);
            let shoulder = [loc[0], loc[1], loc[2] + 1.68 * size];
            let dist = len3(sub3(t, shoulder));
            // Arm (0.83) + shoulder half-width (0.635) in any direction + torso lean.
            if dist > 1.22 * size {
                rep.issues.push(CoherenceIssue {
                    gate: "C5_OUT_OF_REACH".into(),
                    severity: "WARN".into(),
                    frame: act.at,
                    message: format!(
                        "'{}' no alcanza el punto que golpea: está a {:.2}m del hombro. Acércalo o mueve `target`",
                        actor.name, dist
                    ),
                });
            }
        }
    }

    // ---------- GATE C3: Camera Rhythm, Fluidity, Sightline Occlusion & Headroom ----------
    for (idx, sh) in ir.shots.iter().enumerate() {
        let dur_frames = sh.end - sh.start;
        let dur_secs = dur_frames as f64 / ir.fps.max(1) as f64;
        if dur_secs > 3.95 {
            rep.issues.push(CoherenceIssue {
                gate: "C3_SLOW_SHOT".into(),
                severity: "WARN".into(),
                frame: sh.start,
                message: format!(
                    "Plano '{}' dura {:.2}s (> 3.95s); considera añadir movimiento continuo o cambio de ángulo",
                    sh.name, dur_secs
                ),
            });
        }
        if dur_secs < 0.45 && ir.shots.len() > 1 {
            rep.issues.push(CoherenceIssue {
                gate: "C3_GRASSHOPPER_CUT".into(),
                severity: "WARN".into(),
                frame: sh.start,
                message: format!(
                    "Plano '{}' dura solo {:.2}s (< 0.45s); corte demasiado brusco que rompe la fluidez",
                    sh.name, dur_secs
                ),
            });
        }
        // Detect 3 consecutive rapid cuts on the same set & subject (grasshopper chopping)
        if idx >= 2 {
            let s0 = &ir.shots[idx - 2];
            let s1 = &ir.shots[idx - 1];
            let d0 = (s0.end - s0.start) as f64 / ir.fps.max(1) as f64;
            let d1 = (s1.end - s1.start) as f64 / ir.fps.max(1) as f64;
            if s0.set == sh.set && s1.set == sh.set && d0 < 1.15 && d1 < 1.15 && dur_secs < 1.15 {
                let (_, t0, _) = eval_camera_at(s0, (s0.start + s0.end) / 2);
                let (_, t1, _) = eval_camera_at(s1, (s1.start + s1.end) / 2);
                let (_, t2, _) = eval_camera_at(sh, (sh.start + sh.end) / 2);
                if len3(sub3(t1, t0)) < 1.35 && len3(sub3(t2, t1)) < 1.35 {
                    rep.issues.push(CoherenceIssue {
                        gate: "C3_GRASSHOPPER_CUT".into(),
                        severity: "WARN".into(),
                        frame: sh.start,
                        message: format!(
                            "3 cortes seguidos <1.15s sobre el mismo sujeto ('{}'→'{}'→'{}'); unir en un paneo/dolly continuo para fluidez",
                            s0.name, s1.name, sh.name
                        ),
                    });
                }
            }
        }

        // Consecutive near-identical camera setup check
        if idx > 0 {
            let prev = &ir.shots[idx - 1];
            if prev.set == sh.set {
                let (e0, t0, l0) = eval_camera_at(prev, prev.end.saturating_sub(1));
                let (e1, t1, l1) = eval_camera_at(sh, sh.start);
                let eye_diff = len3(sub3(e1, e0));
                let dir0 = norm3(sub3(t0, e0));
                let dir1 = norm3(sub3(t1, e1));
                let ang_deg = dot3(dir0, dir1).clamp(-1.0, 1.0).acos().to_degrees();
                if eye_diff < 0.55 && ang_deg < 10.0 && (l1 - l0).abs() < 4.0 {
                    rep.issues.push(CoherenceIssue {
                        gate: "C3_DUPLICATE_SETUP".into(),
                        severity: "WARN".into(),
                        frame: sh.start,
                        message: format!(
                            "Plano '{}' repite casi el mismo encuadre que '{}' (Δeye={eye_diff:.2}m, Δang={ang_deg:.1}°)",
                            sh.name, prev.name
                        ),
                    });
                }
            }
        }

        // Sightline & Headroom check at shot midpoint
        let mid = (sh.start + sh.end) / 2;
        let (eye, target, lens) = eval_camera_at(sh, mid);
        let cam_to_tgt = sub3(target, eye);
        let tgt_dist = len3(cam_to_tgt).max(0.1);
        let ray_dir = norm3(cam_to_tgt);

        for actor in ir.actors.iter().filter(|a| a.set == sh.set && actor_visible_at(a, mid)) {
            let loc = eval_actor_loc(actor, mid);
            let head_top = [loc[0], loc[1], loc[2] + 2.18 * actor.size];
            let chest = [loc[0], loc[1], loc[2] + 1.35 * actor.size];

            // 1) Check if bystander blocks camera sightline to target
            let to_actor = sub3(chest, eye);
            let proj_d = dot3(to_actor, ray_dir);
            if proj_d > 0.35 && proj_d < tgt_dist - 0.85 {
                let perp = sub3(
                    to_actor,
                    [ray_dir[0] * proj_d, ray_dir[1] * proj_d, ray_dir[2] * proj_d],
                );
                let perp_dist = len3(perp);
                if perp_dist < 0.55 {
                    rep.issues.push(CoherenceIssue {
                        gate: "C3_SIGHTLINE_BLOCKED".into(),
                        severity: "ERROR".into(),
                        frame: mid,
                        message: format!(
                            "En '{}', '{}' bloquea la línea de visión de cámara a {:.2}m del lente",
                            sh.name, actor.name, proj_d
                        ),
                    });
                }
            }

            // 2) Check headroom for focused actor (within 1.0m of camera target, excluding macro wrist/detail close-ups)
            let dist_to_target = len3(sub3(chest, target));
            let sh_lower = sh.name.to_lowercase();
            let is_macro_closeup = (lens >= 45.0 && tgt_dist < 2.2)
                || sh_lower.contains("muneca")
                || sh_lower.contains("detalle")
                || sh_lower.contains("macro");
            if dist_to_target < 0.95 && !is_macro_closeup {
                let (u, v, z) = project_point(head_top, eye, target, lens, ir.portrait);
                if z > 0.5 && (0.1..=0.9).contains(&u) && v < 0.015 {
                    rep.issues.push(CoherenceIssue {
                        gate: "C3_HEAD_CROPPED".into(),
                        severity: "ERROR".into(),
                        frame: mid,
                        message: format!(
                            "En '{}', la cabeza de '{}' se recorta por el borde superior (v={v:.3})",
                            sh.name, actor.name
                        ),
                    });
                }
            }
        }
    }

    rep
}

/// Gate C4: Check if any large 2D HUD/counter overlay overlaps a character's head/face anchor.
pub fn audit_overlay_face_clearance(
    track: &CompiledTrack,
    anchors: &AnchorTrackFile,
) -> Result<Vec<CoherenceIssue>> {
    let mut issues = Vec::new();
    let head_tracks: Vec<(&String, &Vec<Option<[f64; 2]>>)> = anchors
        .tracks
        .iter()
        .filter(|(k, _)| {
            let kl = k.to_lowercase();
            kl.contains("cabeza") || kl.contains("head") || kl.contains("cara")
        })
        .collect();
    if head_tracks.is_empty() {
        return Ok(issues);
    }

    for ev in &track.events {
        if !matches!(ev.kind.as_str(), "contador" | "etiqueta" | "cargas") {
            continue;
        }
        let mid_idx = ev.xy.len() / 2;
        let f = ev.start + mid_idx as u32;
        let [ox, oy] = ev.xy[mid_idx];
        for (hname, htrack) in &head_tracks {
            if let Some(idx) = f.checked_sub(anchors.start) {
                if let Some(Some([hx, hy])) = htrack.get(idx as usize) {
                    let dist = ((ox - hx).powi(2) + (oy - hy).powi(2)).sqrt();
                    if dist < 135.0 {
                        issues.push(CoherenceIssue {
                            gate: "C4_OVERLAY_BLOCKS_FACE".into(),
                            severity: "WARN".into(),
                            frame: f,
                            message: format!(
                                "Ayuda '{}' ({}) se encima con el rostro '{}' (dist={dist:.0}px < 135px)",
                                ev.id, ev.kind, hname
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(issues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{compile_plan_spec, PlanSpec};

    #[test]
    fn catches_actor_collision_and_cropped_head() {
        let json = serde_json::json!({
            "source": "demo",
            "end": 60,
            "sets": { "Arena": ["sky", "floor"] },
            "actors": [
                { "name": "Isco", "kind": "isco_2d", "set": "Arena", "loc": [0.0, 0.0, 0.0] },
                { "name": "Kade", "kind": "kade_2d", "set": "Arena", "loc": [0.5, 0.0, 0.0] }
            ],
            "shots": [{
                "name": "Choque",
                "set": "Arena",
                "camera": [
                    [0, [0.0, -2.1, 1.0], [0.0, 0.0, 1.0], 40, 0],
                    [59, [0.0, -2.1, 1.0], [0.0, 0.0, 1.0], 40, 0]
                ]
            }]
        });
        let spec: PlanSpec = serde_json::from_value(json).unwrap();
        let ir = compile_plan_spec(&spec, "demo", &[]).unwrap();
        let rep = audit_scene_coherence(&ir);
        assert!(rep.issues.iter().any(|i| i.gate == "C1_ACTOR_COLLISION"));
        assert!(rep.issues.iter().any(|i| i.gate == "C3_HEAD_CROPPED"));
    }

    #[test]
    fn catches_grasshopper_cuts_on_same_subject() {
        let json = serde_json::json!({
            "source": "demo",
            "end": 90,
            "sets": { "Arena": ["sky", "floor"] },
            "actors": [
                { "name": "Isco", "kind": "isco_2d", "set": "Arena", "loc": [0.0, 0.0, 0.0] }
            ],
            "shots": [
                { "name": "A", "set": "Arena", "camera": [[0, [0.0, -4.5, 1.7], [0.0, 0.0, 1.5], 35, 0], [29, [0.2, -4.2, 1.7], [0.0, 0.0, 1.5], 35, 0]] },
                { "name": "B", "set": "Arena", "camera": [[30, [1.4, -4.2, 1.7], [0.0, 0.0, 1.5], 35, 0], [59, [1.2, -3.9, 1.7], [0.0, 0.0, 1.5], 35, 0]] },
                { "name": "C", "set": "Arena", "camera": [[60, [-1.4, -4.2, 1.7], [0.0, 0.0, 1.5], 35, 0], [89, [-1.2, -3.9, 1.7], [0.0, 0.0, 1.5], 35, 0]] }
            ]
        });
        let spec: PlanSpec = serde_json::from_value(json).unwrap();
        let ir = compile_plan_spec(&spec, "demo", &[]).unwrap();
        let rep = audit_scene_coherence(&ir);
        assert!(rep.issues.iter().any(|i| i.gate == "C3_GRASSHOPPER_CUT"));
    }
}
