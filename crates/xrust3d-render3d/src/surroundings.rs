//! Reads the sets of a plan: doors that go through people, walls or thin air, people and cameras inside a wall,
//! places where nothing breathes, and drawings that take over. Needs no GPU.

use crate::anim::{eval_camera, eval_stage_prop_pose};
use crate::continuity::Note;
use crate::models::build_model;
use crate::mesh::euler_xyz_deg;
use glam::{Mat4, Vec2, Vec3};
use xrust3d_core::alive::HingeSide;
use xrust3d_core::motion::PartShape;
use xrust3d_core::plan::{ResolvedActor, ResolvedStageProp};
use xrust3d_core::SceneIr;

/// Half the thickness of somebody.
const BODY: f32 = 0.30;

/// A solid box of the set.
struct Wall {
    inv: Mat4,
    half: Vec3,
    /// How far up and down it reaches.
    span: [f32; 2],
    transparent: bool,
}

impl Wall {
    // Clip the line of sight against the three local slabs of a rotated wall.
    fn blocks(&self, eye: Vec3, face: Vec3) -> bool {
        let start = self.inv.transform_point3(eye);
        let ray = self.inv.transform_vector3(face - eye);
        let (mut near, mut far) = (0.001_f32, 0.999_f32);
        for axis in 0..3 {
            if ray[axis].abs() < 1e-6 {
                if start[axis].abs() >= self.half[axis] { return false; }
                continue;
            }
            let a = (-self.half[axis] - start[axis]) / ray[axis];
            let b = (self.half[axis] - start[axis]) / ray[axis];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if near >= far { return false; }
        }
        true
    }

    fn holds(&self, p: Vec3, skin: f32) -> bool {
        let q = self.inv.transform_point3(p).abs();
        q.cmplt(self.half - Vec3::splat(skin).min(self.half * 0.45)).all()
    }
}

fn walls(ir: &SceneIr, set: &str) -> Vec<Wall> {
    let Some(stage) = ir.stages.iter().find(|s| s.name == set) else { return Vec::new() };
    let boxes = |model: &str, at: Mat4| -> Vec<Wall> {
        ir.models.get(model).into_iter().flatten().filter(|p| p.shape == PartShape::Box).filter_map(|p| {
            let m = at * Mat4::from_translation(Vec3::from(p.loc.map(|v| v as f32))) * euler_xyz_deg(p.rot.map(|v| v as f32));
            let half = Vec3::from(p.size.map(|v| v as f32)) * 0.5;
            let up = (m.x_axis.z * half.x).abs() + (m.y_axis.z * half.y).abs() + (m.z_axis.z * half.z).abs();
            (half.min_element() > 0.0).then(|| Wall { inv: m.inverse(), half, transparent: p.material == xrust3d_core::motion::PartMaterial::Glass, span: [m.w_axis.z - up, m.w_axis.z + up] })
        }).collect()
    };
    let mut out: Vec<Wall> = stage.components.iter().filter_map(|c| c.strip_prefix("model:")).flat_map(|m| boxes(m, Mat4::IDENTITY)).collect();
    // Walls put down as objects that never move.
    for p in ir.stage_props.iter().filter(|p| p.set == set && !p.is_procedural() && p.poses.is_empty() && p.window.is_none()) {
        if let Some(m) = p.kind.strip_prefix("model:") {
            out.extend(boxes(m, stand(p, 0.0)).into_iter().filter(|w| w.span[1] - w.span[0] > 1.8));
        }
    }
    out
}

fn stand(p: &ResolvedStageProp, f: f32) -> Mat4 {
    let (loc, rot, s) = eval_stage_prop_pose(p, f);
    Mat4::from_translation(loc) * euler_xyz_deg(rot) * Mat4::from_scale(Vec3::splat(s))
}

/// A leaf standing on its hinge: from the pin to the free edge, seen from above.
struct Leaf {
    pin: Vec2,
    along: Vec2,
    turn: f32,
    long: f32,
    foot: f32,
    tall: f32,
}

impl Leaf {
    fn of(ir: &SceneIr, p: &ResolvedStageProp, f: f32) -> Option<Self> {
        let h = p.hinge.as_ref()?;
        let parts = ir.models.get(p.kind.strip_prefix("model:")?)?;
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for piece in build_model(parts) {
            for v in &piece.mesh.vertices {
                let q = piece.local_mat.transform_point3(Vec3::from(v.pos));
                (lo, hi) = (lo.min(q), hi.max(q));
            }
        }
        let y = (lo.y + hi.y) * 0.5;
        let (pin, free, turn) = match h.side {
            HingeSide::Left => (lo.x, hi.x, -1.0),
            HingeSide::Right => (hi.x, lo.x, 1.0),
            _ => return None,
        };
        let m = stand(p, f);
        let (a, b) = (m.transform_point3(Vec3::new(pin, y, lo.z)), m.transform_point3(Vec3::new(free, y, lo.z)));
        let (a2, b2) = (a.truncate(), b.truncate());
        Some(Self { pin: a2, along: (b2 - a2).normalize_or(Vec2::X), turn, long: a2.distance(b2), foot: a.z, tall: (hi.z - lo.z) * m.z_axis.truncate().length() })
    }

    fn dir(&self, deg: f32) -> Vec2 {
        Vec2::from_angle((self.turn * deg).to_radians()).rotate(self.along)
    }

    /// Distance from `p` to the leaf open `deg`.
    fn gap(&self, p: Vec2, deg: f32) -> f32 {
        let d = self.dir(deg);
        p.distance(self.pin + d * (p - self.pin).dot(d).clamp(0.0, self.long))
    }
}

fn here(a: &ResolvedActor, f: u32) -> bool {
    a.window.is_none_or(|w| f >= w[0] && f < w[1])
}

fn at(a: &ResolvedActor, f: u32) -> Vec3 {
    Vec3::from(xrust3d_core::flow::place(a, f64::from(f)).map(|v| v as f32))
}

pub fn review(ir: &SceneIr) -> Vec<Note> {
    let mut out = Vec::new();
    let shot_at = |f: u32| ir.shots.iter().find(|s| f >= s.start && f < s.end);
    let mut note = |f: u32, kind: &'static str, text: String| out.push(Note { frame: f, shot: shot_at(f).map_or(String::new(), |s| s.name.clone()), kind, text });
    let sets: Vec<(String, Vec<Wall>)> = ir.stages.iter().map(|s| (s.name.clone(), walls(ir, &s.name))).collect();
    let on = |set: &str, f: u32| shot_at(f).is_some_and(|s| s.set == set);

    for p in &ir.stage_props {
        let solid = &sets.iter().find(|s| s.0 == p.set).expect("known set").1;
        let named = |w: &str| p.name.to_lowercase().contains(w) || p.kind.to_lowercase().contains(w);
        if p.hinge.is_none() && ["puerta", "door", "hoja_p"].iter().any(|w| named(w)) && p.poses.iter().filter(|k| k.1.rot.is_some()).count() > 1 {
            note(p.poses[0].0, "puerta a mano", format!("'{}' gira con `poses`: usa `hinge` (E.puerta) para que gire sobre su bisagra", p.name));
        }
        let (Some(h), [from, to]) = (&p.hinge, p.window.unwrap_or([0, ir.end])) else { continue };
        let Some(leaf) = Leaf::of(ir, p, from as f32) else { continue };
        let deg = |f: u32| h.angle(f64::from(f)) as f32;
        let seen = (from..to).find(|f| on(&p.set, *f)).unwrap_or(from);
        // The leaf against the walls: closed it fills a hole, open it stands in free air.
        let inside = |deg: f32, from: f32| {
            let d = leaf.dir(deg);
            [0.35, 0.6].iter().any(|z| (0..6).filter(|i| {
                let q = leaf.pin + d * leaf.long * (from + (0.95 - from) * *i as f32 / 5.0);
                solid.iter().any(|w| w.holds(q.extend(leaf.foot + leaf.tall * z), 0.03))
            }).count() >= 2)
        };
        if inside(0.0, 0.2) {
            note(seen, "puerta sin hueco", format!("'{}' cerrada queda dentro de la pared: abre el hueco en el modelo del escenario", p.name));
        } else if leaf.tall > 1.5 && !solid.is_empty() {
            let held = |deg_side: f32| {
                let (edge, away) = if deg_side < 0.0 { (leaf.pin, -leaf.along) } else { (leaf.pin + leaf.along * leaf.long, leaf.along) };
                [0.04, 0.08, 0.14, 0.22].iter().any(|r| [-0.12, 0.0, 0.12].iter().any(|y| solid.iter().any(|w| w.holds((edge + away * *r + leaf.along.perp() * *y).extend(leaf.foot + leaf.tall * 0.5), 0.0))))
            };
            let near = solid.iter().any(|w| w.span[1] > leaf.foot + leaf.tall * 0.8 && (0..9).any(|i| { let a = i as f32 / 8.0 * std::f32::consts::TAU; w.holds((leaf.pin + Vec2::from_angle(a) * 0.8).extend(leaf.foot + leaf.tall * 0.5), 0.0) }));
            if near && !(held(-1.0) && held(1.0)) {
                note(seen, "puerta suelta", format!("'{}' no llega a su marco: queda aire entre la hoja y la pared", p.name));
            }
        }
        for (f, open) in h.open.iter().filter(|k| k.1 != 0.0) {
            if inside(*open as f32, 0.3) {
                note(*f, "puerta en la pared", format!("'{}' abierta {open:.0}° se mete en la pared: ábrela menos o hacia el otro lado", p.name));
            }
        }
        for a in ir.actors.iter().filter(|a| a.set == p.set) {
            let (mut crossed, mut hit) = (false, false);
            for f in from.max(1)..to {
                if !on(&p.set, f) || !here(a, f) || !here(a, f - 1) || !on(&p.set, f - 1) {
                    continue;
                }
                let (was, now) = (at(a, f - 1), at(a, f));
                if (now.z - leaf.foot).abs() > leaf.tall * 0.8 || was.distance(now) > 1.5 {
                    continue;
                }
                let local = |q: Vec3| { let d = q.truncate() - leaf.pin; Vec2::new(d.dot(leaf.along), d.dot(leaf.along.perp())) };
                let (u, v) = (local(was), local(now));
                let through = u.y * v.y <= 0.0 && u.y != v.y && v.x > 0.0 && v.x < leaf.long;
                if through && deg(f).abs() < 65.0 && !crossed {
                    crossed = true;
                    note(f, "atraviesa la puerta", format!("{} cruza '{}' cuando solo está abierta {:.0}°: ábrela antes o entra más tarde", a.who_or_name(), p.name, deg(f).abs()));
                }
                let moving = (deg(f) - deg(f - 1)).abs() > 0.8;
                if moving && !hit && !through && leaf.gap(now.truncate(), deg(f)) < BODY {
                    hit = true;
                    note(f, "la puerta golpea", format!("la hoja de '{}' pasa por donde está {}: apártalo o abre hacia el otro lado", p.name, a.who_or_name()));
                }
            }
        }
    }

    for s in &ir.shots {
        let solid = &sets.iter().find(|x| x.0 == s.set).expect("known set").1;
        let size = if ir.portrait { (1080, 1920) } else { (1920, 1080) };
        if let Some(f) = (s.start..s.end).step_by(3).find(|f| { let eye = eval_camera(s, Vec3::ZERO, *f as f32, size.0, size.1).eye; solid.iter().any(|w| w.holds(eye, 0.0)) }) {
            note(f, "cámara en la pared", "la cámara queda dentro de una pared o un mueble: acércala o múevela de lado".into());
        }
        for a in ir.actors.iter().filter(|a| a.set == s.set) {
            // Dialogue and reaction shots can deliberately be over the shoulder.
            // Report persistent problems only, never flip a character automatically.
            let stage = ir.stages.iter().find(|st| st.name == a.set).map_or(&[][..], |st| st.components.as_slice());
            let mut shown = 0;
            let (mut covered, mut turned) = (Vec::new(), Vec::new());
            let mut previous: [Option<Vec3>; 2] = [None; 2];
            let mut drift = [0; 2];
            let mut slip = None;
            let reaction = a.faces.windows(2).any(|pair| {
                pair[1].0 >= s.start && pair[1].0 < s.end && pair[1].1 != pair[0].1
            });
            for f in (s.start..s.end).step_by(2).filter(|f| here(a, *f)) {
                let pose = crate::anim::eval_actor_pose_ik(a, stage, f as f32, s.start as f32, ir.ik);
                let b = crate::cast::compute_bones(Vec3::ZERO, &pose, Default::default());
                let cam = eval_camera(s, Vec3::ZERO, f as f32, size.0, size.1);
                let visible = |p| crate::anim::project_world_to_canvas(cam.view_proj, p, size.0 as f32, size.1 as f32)
                    .is_some_and(|[x, y]| x > 0.0 && x < size.0 as f64 && y > 0.0 && y < size.1 as f64);
                let face = b.head.transform_point3(Vec3::new(0.0, -0.29, 0.34));
                if !a.faces.is_empty() && visible(face) && cam.eye.distance(face) < 7.0 * pose.size {
                    shown += 1;
                    if solid.iter().any(|w| !w.transparent && w.blocks(cam.eye, face)) {
                        covered.push(f);
                    } else if reaction && b.head.transform_vector3(-Vec3::Y).normalize_or_zero().dot((cam.eye - face).normalize_or_zero()) < -0.36 {
                        turned.push(f);
                    }
                }
                for (i, shin) in [b.shin_l, b.shin_r].into_iter().enumerate() {
                    let foot = shin.transform_point3(-Vec3::Z * (pose.build.hip() - crate::rig::THIGH * pose.build.leg));
                    let planted = pose.gait > 0.4 && (foot.z - pose.loc.z).abs() < 0.055 * pose.size && visible(foot);
                    let sliding = planted && previous[i].is_some_and(|last| {
                        (foot.z - last.z).abs() < 0.018 * pose.size &&
                            foot.truncate().distance(last.truncate()) * ir.fps as f32 > 1.6 * pose.size
                    });
                    drift[i] = if sliding { drift[i] + 1 } else { 0 };
                    previous[i] = planted.then_some(foot);
                    if drift[i] >= 3 { slip.get_or_insert(f.saturating_sub(6)); }
                }
            }
            if shown >= 3 && covered.len() * 5 >= shown * 3 {
                note(covered[0], "cara tapada", format!("Una pared o un mueble tapa la cara de {}.", a.who_or_name()));
            } else if shown >= 3 && turned.len() * 5 >= shown * 3 {
                note(turned[0], "cara de espaldas", format!("{} cambia de expresión mirando de espaldas a cámara.", a.who_or_name()));
            }
            if let Some(f) = slip {
                note(f, "posible resbalón", format!("El pie de {} se desplaza cerca del suelo durante varios cuadros.", a.who_or_name()));
            }
            let stuck = (s.start..s.end).step_by(2).filter(|f| here(a, *f)).find(|f| {
                let p = at(a, *f);
                solid.iter().any(|w| w.span[1] > p.z + 1.3 && w.span[0] < p.z + 0.7 && w.holds(p + Vec3::Z, 0.02))
            });
            if let Some(f) = stuck {
                note(f, "dentro de la pared", format!("{} está dentro de una pared: revisa su camino o abre el hueco", a.who_or_name()));
            }
        }
    }

    if ir.actors.iter().any(|a| a.alive > 0.0) {
        for st in &ir.stages {
            let long: u32 = ir.shots.iter().filter(|s| s.set == st.name).map(|s| s.end - s.start).sum();
            let breathes = ir.stage_props.iter().any(|p| p.set == st.name && (p.sway.is_some() || p.spin.is_some() || p.bob.is_some() || p.critter.is_some() || p.rain.is_some() || !p.swarm.is_empty()
                || p.kind.strip_prefix("model:").and_then(|m| ir.models.get(m)).is_some_and(|m| m.iter().any(|x| !x.playback.is_empty()))))
                || st.components.iter().any(|c| c.contains("water") || c.contains("rain") || c.contains("snow"));
            if long > ir.fps * 4 && !breathes {
                let f = ir.shots.iter().find(|s| s.set == st.name).map_or(0, |s| s.start);
                note(f, "entorno quieto", format!("en '{}' solo se mueve la gente: una cortina, una planta, una lámpara, un ventilador o un animal", st.name));
            }
        }
        let shows = |f: u32| shot_at(f).is_some_and(|s| s.style.is_some() || ir.stage_props.iter().any(|p| p.set == s.set && p.drawing.as_ref().is_some_and(|d| d.text.is_none()) && p.window.is_none_or(|w| f >= w[0] && f < w[1])));
        let drawn = (0..ir.end).step_by(3).filter(|f| shows(*f)).count() as f32 * 3.0 / ir.end.max(1) as f32;
        if drawn > 0.12 {
            note(0, "demasiado dibujo", format!("hay dibujos en el {:.0} % del tiempo: uno suelto con motivo, y lo demás que pase en el mundo 3D", drawn * 100.0));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sight_line_rejects_obstacles_beyond_the_face_and_outside_the_ray() {
        let w = Wall { inv: Mat4::from_rotation_z(0.6), half: Vec3::new(1.0, 0.1, 2.0), span: [-2.0, 2.0], transparent: false };
        assert!(w.blocks(-Vec3::Y * 4.0, Vec3::Y));
        assert!(!w.blocks(-Vec3::Y * 4.0, -Vec3::Y));
        assert!(!w.blocks(Vec3::new(3.0, -3.0, 0.0), Vec3::new(3.0, 3.0, 0.0)));
    }

    fn kinds(open: serde_json::Value, path: serde_json::Value, hole: f64) -> Vec<&'static str> {
        let plan = serde_json::json!({"source": "x", "fps": 30, "end": 120, "flow": 1, "sets": {"A": ["model:cuarto"]},
            "models": {"cuarto": [{"shape": "box", "size": [3, 0.2, 3], "loc": [-1.5 - hole / 2.0, 0, 1.5], "color": "ffffff"}, {"shape": "box", "size": [3, 0.2, 3], "loc": [1.5 + hole / 2.0, 0, 1.5], "color": "ffffff"}],
                "hoja": [{"shape": "box", "size": [1.2, 0.08, 2.6], "loc": [0, 0, 1.3], "color": "aa5533"}]},
            "actors": [{"name": "Isco", "kind": "isco_v4", "set": "A", "rig": "articulated", "poses": path}],
            "shots": [{"name": "s", "set": "A", "camera": [[0, [0, -6, 1.5], [0, 0, 1], 35, 0], [119, [0, -5, 1.5], [0, 0, 1], 35, 0]]}],
            "stage_props": [{"name": "puerta", "kind": "model:hoja", "set": "A", "loc": [0, 0, 0], "hinge": {"open": open}}]});
        let ir = xrust3d_core::plan::compile_plan_spec(&serde_json::from_value(plan).unwrap(), "x", &[]).unwrap();
        review(&ir).into_iter().map(|n| n.kind).collect()
    }

    #[test]
    fn doors_are_checked_against_people_and_walls() {
        let walk = serde_json::json!([[0, {"loc": [0, 2.5, 0], "yaw": 0}], [50, {"loc": [0, 2.5, 0]}], [100, {"loc": [0, -2.5, 0]}]]);
        assert!(kinds(serde_json::json!([[20, -100]]), walk.clone(), 1.24).is_empty(), "{:?}", kinds(serde_json::json!([[20, -100]]), walk.clone(), 1.24));
        assert_eq!(kinds(serde_json::json!([[100, -100]]), walk.clone(), 1.24), ["atraviesa la puerta"]);
        assert_eq!(kinds(serde_json::json!([[20, -100]]), walk.clone(), 0.2)[0], "puerta sin hueco");
        assert_eq!(kinds(serde_json::json!([[20, -100]]), walk.clone(), 2.4), ["puerta suelta"]);
        assert!(kinds(serde_json::json!([[20, -175]]), walk, 1.24).contains(&"puerta en la pared"));
        let near = serde_json::json!([[0, {"loc": [0, -0.7, 0], "yaw": 0}]]);
        assert_eq!(kinds(serde_json::json!([[20, 100]]), near, 1.24), ["la puerta golpea"]);
    }
}
