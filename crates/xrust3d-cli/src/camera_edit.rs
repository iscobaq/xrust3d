//! Small, reversible camera edits. Preserve original bytes outside the affected key,
//! including symbolic frame references, formatting and the UTF-8 BOM.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, value::RawValue, Value};
use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use xrust3d_core::{plan::compile_project_text, SceneIr};
use xrust3d_render3d::live::View;

pub enum Action {
    Key(u32, View),
    Move(bool, usize, Option<u32>, [f64;3]),
    Undo,
    Redo,
}

#[derive(Deserialize)]
struct RawPlan<'a> {
    #[serde(borrow)]
    shots: Vec<RawShot<'a>>,
}

#[derive(Deserialize)]
struct RawShot<'a> {
    #[serde(borrow)]
    camera: Vec<&'a RawValue>,
    track: Option<Value>,
}

// Mutate only one object. Keep symbolic frame references and the rest of the document.
fn moved(text:&str, scene:&SceneIr, actor:bool, idx:usize, at:Option<u32>, xyz:[f64;3])->Result<String>{
    ensure!(xyz.iter().all(|n| n.is_finite() && n.abs()<1e6), "Coordenadas fuera de rango");
    #[derive(Deserialize)]
    struct Objects<'a>{
        #[serde(default,borrow)]
        actors:Vec<&'a RawValue>,
        #[serde(default,borrow)]
        stage_props:Vec<&'a RawValue>,
    }
    let raw:Objects=serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    let item=if actor{raw.actors}else{raw.stage_props};
    let old=item.get(idx).context("El objeto pertenece a una plantilla")?.get();
    let mut object:Value=serde_json::from_str(old)?;
    let (name,frames):(&str,Vec<u32>)=if actor{
        let a=scene.actors.get(idx).context("Actor desconocido")?;
        (&a.name,a.poses.iter().map(|p|p.0).collect())
    }else{
        let p=scene.stage_props.get(idx).context("Objeto desconocido")?;
        (&p.name,p.poses.iter().map(|p|p.0).collect())
    };
    ensure!(object["name"]==name,"El objeto procede de una plantilla");
    if let Some(frame)=at{
        ensure!(frame<scene.end,"Fotograma fuera de rango");
        if object.get("poses").is_none(){object["poses"]=json!([]);}
        let poses=object["poses"].as_array_mut().context("Poses no editables")?;
        ensure!(poses.len()==frames.len(),"Las poses proceden de una plantilla");
        let i=frames.partition_point(|&f|f<frame);
        if frames.get(i)==Some(&frame) {
            poses[i][1]["loc"]=json!(xyz);
        } else {
            poses.insert(i,json!([frame,{"loc":xyz}]));
        }
    }else{object["loc"]=json!(xyz);}
    let offset=old.as_ptr() as usize-text.as_ptr() as usize;
    let mut next=text.to_owned();
    next.replace_range(offset..offset+old.len(),&object.to_string());
    Ok(next)
}

fn changed(text: &str, scene: &SceneIr, frame: u32, view: View) -> Result<String> {
    let raw: RawPlan = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    let (index, shot) = scene
        .shots
        .iter()
        .enumerate()
        .find(|(_, s)| (s.start..s.end).contains(&frame))
        .context("Fotograma fuera del plan")?;
    let original = raw.shots.get(index).context("Falta el plano original")?;
    ensure!(
        original.track.is_none(),
        "El plano usa seguimiento automático. Edita la cámara base en el plan."
    );
    ensure!(
        original.camera.len() == shot.camera.len(),
        "La cámara procede de una plantilla"
    );
    ensure!(
        view.eye
            .iter()
            .chain(&view.target)
            .all(|x| x.is_finite() && x.abs() <= 1_000_000.0)
            && (8.0..=300.0).contains(&view.lens),
        "Cámara fuera de rango"
    );
    let distance = (0..3)
        .map(|i| (view.eye[i] - view.target[i]).powi(2))
        .sum::<f32>();
    ensure!(distance > 0.000001, "La cámara y su objetivo coinciden");
    let i = shot.camera.partition_point(|k| k.frame < frame);
    let old = original
        .camera
        .get(i)
        .context("Falta la clave de cierre")?
        .get();
    let mut key = json!([frame, view.eye, view.target, view.lens, 0]);
    let update = shot.camera[i].frame == frame;
    if update {
        let prior: Value = serde_json::from_str(old)?;
        key[0] = prior[0].clone();
        key[4] = prior[4].clone();
    }
    // RawValue borrows a slice of text. Duplicate keys elsewhere cannot move this span.
    let start = old.as_ptr() as usize - text.as_ptr() as usize;
    let mut next = text.to_owned();
    if update {
        next.replace_range(start..start + old.len(), &key.to_string());
    } else {
        next.insert_str(start, &format!("{key}, "));
    }
    Ok(next)
}

#[derive(Default)]
pub struct History {
    current: String,
    past: VecDeque<String>,
    future: Vec<String>,
}

impl History {
    pub fn loaded(&mut self, text: String) {
        if self.current != text {
            self.current = text;
            self.past.clear();
            self.future.clear();
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn apply(
        &mut self,
        path: &Path,
        episodes: &Path,
        scene: &SceneIr,
        action: Action,
    ) -> Result<()> {
        let next = match action {
            Action::Move(actor,idx,at,xyz) => moved(&self.current,scene,actor,idx,at,xyz)?,
            Action::Key(frame, view) => changed(&self.current, scene, frame, view)?,
            Action::Undo => self.past.back().context("Nada que deshacer")?.clone(),
            Action::Redo => self.future.last().context("Nada que rehacer")?.clone(),
        };
        if self.current == next {
            bail!("Ya existe esta clave");
        }
        compile_project_text(&next, path, episodes)?;
        let target = path.canonicalize()?;
        let tmp = target.with_extension(format!("xr-{}-tmp", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let write = (|| -> Result<()> {
            file.write_all(next.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::set_permissions(&tmp, std::fs::metadata(&target)?.permissions())?;
            ensure!(
                std::fs::read_to_string(&target)? == self.current,
                "El plan cambió fuera del visor. Espera a que se recargue."
            );
            std::fs::rename(&tmp, &target)?;
            Ok(())
        })();
        if let Err(e) = write {
            let _ = std::fs::remove_file(tmp);
            return Err(e);
        }
        let before = std::mem::replace(&mut self.current, next);
        match action {
            Action::Undo => {
                self.past.pop_back();
                self.future.push(before);
            }
            Action::Redo => {
                self.future.pop();
                self.past.push_back(before);
            }
            Action::Key(..) | Action::Move(..) => {
                self.future.clear();
                if self.past.len() == 24 {
                    self.past.pop_front();
                }
                self.past.push_back(before);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_insert_replace_undo_and_external_conflict() {
        let root = std::env::temp_dir();
        let path = root.join(format!("xr-camera-{}.json", std::process::id()));
        let raw = "\u{feff}".to_owned()
            + r#"{
          "source":"xr_cam_test","end":30,"sets":{"Escena":["day"]},
          "shots":[{"name":"Única","set":"Escena","camera":[
            [0,[1,-8,2],[0,0,1],35,6], [29,[1,-5,2],[0,0,1],40,0]]}]
        }"#;
        std::fs::write(&path, &raw).unwrap();
        let read = || xrust3d_core::compile_plan(&path, &root).unwrap();
        let mut history = History::default();
        history.loaded(raw.clone());
        let cam = View {
            eye: [3., -4., 2.],
            target: [0., 0., 1.],
            lens: 55.,
        };
        history
            .apply(&path, &root, &read(), Action::Key(12, cam))
            .unwrap();
        assert_eq!(read().shots[0].camera[1].frame, 12);
        history
            .apply(&path, &root, &read(), Action::Key(0, cam))
            .unwrap();
        assert_eq!(read().shots[0].camera[0].roll_deg, 6.0);
        history.apply(&path, &root, &read(), Action::Undo).unwrap();
        history.apply(&path, &root, &read(), Action::Undo).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
        history.apply(&path, &root, &read(), Action::Redo).unwrap();
        assert_eq!(read().shots[0].camera.len(), 3);
        let scene = read();
        std::fs::write(&path, &raw).unwrap();
        assert!(history.apply(&path, &root, &scene, Action::Undo).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
        std::fs::remove_file(path).unwrap();
    }
}
