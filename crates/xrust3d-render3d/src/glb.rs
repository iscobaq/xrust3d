//! Props and animated skinned characters modelled outside the engine (Bob 1.3, Blender...) and exported as GLB.
//!
//! `load` reads every file a plan mentions once, before the scene is built:
//! - Static meshes return via `pieces(file)` for zero-overhead GPU upload (with full PBR textures:
//!   albedo, normal map, metallic-roughness/AO, emissive map, alpha cutout & transparency).
//! - Animated / skinned GLB clips (e.g., Bob 1.3 `skeleton("biped")` + `bind(p)` + `render(frames=...)`)
//!   are evaluated smoothly at any sub-frame `time_sec` via `eval_animated(file, time_sec, scale)`.

use crate::cast::MeshPiece;
use crate::materials::{surface, MaterialSpec};
use crate::mesh::{gltf_mat_to_zup, gltf_to_zup, CpuMesh, Vertex};
use anyhow::{bail, Context, Result};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock};
use gltf::animation::Interpolation;
use xrust3d_core::motion::{ClipId, ClipCue, Models, PartShape};

/// A texture stored inside a GLB, ready to upload (sRGB for color/emissive, linear for normal/ORM).
pub struct Image {
    pub key: String,
    pub size: [u32; 2],
    pub rgba: Vec<u8>,
    pub srgb: bool,
}

#[derive(Clone)]
struct AnimNode {
    parent: Option<usize>,
    base_t: Vec3,
    base_r: Quat,
    base_s: Vec3,
}

#[derive(Clone)]
enum ChannelValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

#[derive(Clone)]
struct AnimChannel {
    node: usize,
    times: Vec<f32>,
    values: ChannelValues,
    curve: Interpolation,
}

#[derive(Clone)]
struct SkinData {
    joints: Vec<usize>,
    inv_bind: Vec<Mat4>,
}

#[derive(Clone)]
struct SkinnedPrim {
    node: usize,
    skin: Option<usize>,
    mat: MaterialSpec,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

/// Skeletal / node animation clip stored for animated GLB assets.
pub struct AnimatedGlb {
    nodes: Vec<AnimNode>,
    skins: Vec<SkinData>,
    prims: Vec<SkinnedPrim>,
    clips: Vec<Clip>,
}

struct Clip {
    name: Option<String>,
    channels: Vec<AnimChannel>,
    duration: f32,
}

type LocalPose = (Vec<Vec3>, Vec<Quat>, Vec<Vec3>);

/// A model part shares geometry and clips with other users of the same file.
pub struct Playback {
    asset: Arc<AnimatedGlb>,
    schedule: Vec<(ClipCue, usize)>,
}

impl Playback {
    pub fn new(asset: Arc<AnimatedGlb>, cues: &[ClipCue]) -> Result<Self> {
        let schedule = cues.iter().map(|cue| Ok((cue.clone(), asset.clip_index(&cue.clip)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { asset, schedule })
    }

    pub fn eval(&self, frame: f32, fps: u32, extra_mat: Mat4) -> Vec<MeshPiece> {
        if self.schedule.is_empty() {
            return self.asset.eval(frame / fps as f32, extra_mat);
        }
        let current = self.schedule.partition_point(|(c, _)| c.at as f32 <= frame).saturating_sub(1);
        let sample = |i: usize| {
            let (cue, idx) = &self.schedule[i];
            let clip = &self.asset.clips[*idx];
            let t = (frame - cue.at as f32).max(0.0) / fps as f32 * cue.speed as f32 + cue.offset_secs as f32;
            let t = if cue.repeat && clip.duration > 0.0 { t.rem_euclid(clip.duration) } else { t };
            self.asset.sample(clip, t)
        };
        let mut pose = sample(current);
        let cue = &self.schedule[current].0;
        let elapsed = frame - cue.at as f32;
        if current > 0 && elapsed < cue.fade as f32 && cue.fade > 0 {
            let prev = sample(current - 1);
            let u = (elapsed / cue.fade as f32).clamp(0.0, 1.0);
            let u = u * u * (3.0 - 2.0 * u);
            for j in 0..pose.0.len() {
                pose.0[j] = prev.0[j].lerp(pose.0[j], u);
                pose.1[j] = prev.1[j].slerp(pose.1[j], u).normalize();
                pose.2[j] = prev.2[j].lerp(pose.2[j], u);
            }
        }
        self.asset.deform(pose, extra_mat)
    }
}

impl AnimatedGlb {
    fn clip_index(&self, id: &ClipId) -> Result<usize> {
        let idx = match id {
            ClipId::Index(i) => Some(*i),
            ClipId::Name(name) => {
                let mut hits = self.clips.iter().enumerate()
                    .filter(|(_, c)| c.name.as_deref() == Some(name.as_str())).map(|(i, _)| i);
                let first = hits.next();
                if hits.next().is_some() { bail!("Clip '{name}' ambiguo, usa su índice"); }
                first
            }
        };
        if let Some(i) = idx.filter(|&i| i < self.clips.len()) {
            if self.clips[i].channels.is_empty() {
                bail!("El clip {id:?} no tiene canales de transformación compatibles");
            }
            return Ok(i);
        }
        let names = self.clips.iter().enumerate().map(|(i, c)| {
            format!("{i} ({})", c.name.as_deref().unwrap_or("sin nombre"))
        }).collect::<Vec<_>>().join(", ");
        bail!("No existe el clip {id:?}. Disponibles: {names}")
    }

    pub fn eval(&self, time_sec: f32, extra_mat: Mat4) -> Vec<MeshPiece> {
        self.deform(self.sample(&self.clips[0], time_sec), extra_mat)
    }

    fn sample(&self, clip: &Clip, time_sec: f32) -> LocalPose {
        let t = time_sec.clamp(0.0, clip.duration.max(0.0));
        let n = self.nodes.len();
        let mut loc_t: Vec<Vec3> = self.nodes.iter().map(|nd| nd.base_t).collect();
        let mut loc_r: Vec<Quat> = self.nodes.iter().map(|nd| nd.base_r).collect();
        let mut loc_s: Vec<Vec3> = self.nodes.iter().map(|nd| nd.base_s).collect();

        for ch in &clip.channels {
            if ch.node >= n || ch.times.is_empty() {
                continue;
            }
            let (i0, i1, alpha) = sample_key(&ch.times, t);
            let span = ch.times[i1] - ch.times[i0];
            if ch.curve == Interpolation::CubicSpline {
                match &ch.values {
                    ChannelValues::Translation(vs) => loc_t[ch.node] = hermite(vs, i0, i1, alpha, span),
                    ChannelValues::Rotation(vs) => {
                        let q: Vec<Vec4> = [i0, i1].iter().flat_map(|i| vs[i * 3..i * 3 + 3].iter().map(|q| Vec4::from(*q))).collect();
                        loc_r[ch.node] = Quat::from_vec4(hermite(&q, 0, 1, alpha, span)).normalize();
                    }
                    ChannelValues::Scale(vs) => loc_s[ch.node] = hermite(vs, i0, i1, alpha, span),
                }
                continue;
            }
            let alpha = if ch.curve == Interpolation::Step { 0.0 } else { alpha };
            match &ch.values {
                ChannelValues::Translation(vs) => loc_t[ch.node] = vs[i0].lerp(vs[i1], alpha),
                ChannelValues::Rotation(vs) => loc_r[ch.node] = vs[i0].slerp(vs[i1], alpha).normalize(),
                ChannelValues::Scale(vs) => loc_s[ch.node] = vs[i0].lerp(vs[i1], alpha),
            }
        }

        (loc_t, loc_r, loc_s)
    }

    fn deform(&self, (loc_t, loc_r, loc_s): LocalPose, extra_mat: Mat4) -> Vec<MeshPiece> {
        let n = self.nodes.len();
        // Compute world matrices in glTF Y-up space (resolve parents iteratively/memoized).
        let mut world: Vec<Option<Mat4>> = vec![None; n];
        fn resolve(i: usize, nodes: &[AnimNode], lt: &[Vec3], lr: &[Quat], ls: &[Vec3], world: &mut [Option<Mat4>]) -> Mat4 {
            if let Some(m) = world[i] {
                return m;
            }
            let local = Mat4::from_scale_rotation_translation(ls[i], lr[i], lt[i]);
            let m = match nodes[i].parent {
                Some(p) if p != i => resolve(p, nodes, lt, lr, ls, world) * local,
                _ => local,
            };
            world[i] = Some(m);
            m
        }
        let world_mats: Vec<Mat4> = (0..n).map(|i| resolve(i, &self.nodes, &loc_t, &loc_r, &loc_s, &mut world)).collect();

        // Precompute skin matrices per skin in glTF Y-up space.
        let skin_mats: Vec<Vec<Mat4>> = self
            .skins
            .iter()
            .map(|sk| {
                sk.joints
                    .iter()
                    .enumerate()
                    .map(|(ji, &node_idx)| {
                        let jm = world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
                        let ibm = sk.inv_bind.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                        jm * ibm
                    })
                    .collect()
            })
            .collect();

        let mut out: Vec<MeshPiece> = Vec::with_capacity(self.prims.len());
        let extra_nm = extra_mat.inverse().transpose();
        let flip_extra = extra_mat.determinant() < 0.0;

        for pr in &self.prims {
            let mut mesh = CpuMesh::new();
            mesh.vertices.reserve(pr.positions.len());
            mesh.indices = pr.indices.clone();

            if let Some(sk_idx) = pr.skin {
                let mats = &skin_mats[sk_idx];
                if flip_extra {
                    mesh.indices.chunks_exact_mut(3).for_each(|tri| tri.swap(1, 2));
                }
                for i in 0..pr.positions.len() {
                    let j = pr.joints[i];
                    let w = pr.weights[i];
                    let mut sm = Mat4::ZERO;
                    for k in 0..4 {
                        if w[k] > 0.0 {
                            let jm = mats.get(j[k] as usize).copied().unwrap_or(Mat4::IDENTITY);
                            sm += jm * w[k];
                        }
                    }
                    if sm.col(3).w.abs() < 1e-5 {
                        sm = Mat4::IDENTITY;
                    }
                    // Transform from glTF Y-up space -> Z-up -> extra_mat.
                    let p_y = sm.transform_point3(pr.positions[i]);
                    let n_y = sm.transform_vector3(pr.normals[i]).normalize_or(Vec3::Y);
                    let p_z = extra_mat.transform_point3(Vec3::from(gltf_to_zup(p_y.to_array())));
                    let n_z = extra_nm
                        .transform_vector3(Vec3::from(gltf_to_zup(n_y.to_array())))
                        .normalize_or(Vec3::Z);
                    mesh.vertices.push(Vertex {
                        pos: p_z.to_array(),
                        normal: n_z.to_array(),
                        uv: pr.uvs.get(i).copied().unwrap_or_default(),
                    });
                }
            } else {
                let m = extra_mat * gltf_mat_to_zup(world_mats.get(pr.node).copied().unwrap_or(Mat4::IDENTITY));
                if m.determinant() < 0.0 {
                    mesh.indices.chunks_exact_mut(3).for_each(|tri| tri.swap(1, 2));
                }
                let nm = m.inverse().transpose();
                for i in 0..pr.positions.len() {
                    let p = m.transform_point3(Vec3::from(gltf_to_zup(pr.positions[i].to_array())));
                    let n = nm
                        .transform_vector3(Vec3::from(gltf_to_zup(pr.normals[i].to_array())))
                        .normalize_or(Vec3::Z);
                    mesh.vertices.push(Vertex {
                        pos: p.to_array(),
                        normal: n.to_array(),
                        uv: pr.uvs.get(i).copied().unwrap_or_default(),
                    });
                }
            }

            out.push(MeshPiece { mesh, mat: pr.mat.clone(), local_mat: Mat4::IDENTITY });
        }
        out
    }
}

/// Cubic glTF curve. Every key holds three values: arriving tangent, value and leaving tangent.
fn hermite<V: Copy + std::ops::Mul<f32, Output = V> + std::ops::Add<Output = V>>(vs: &[V], i0: usize, i1: usize, u: f32, span: f32) -> V {
    let (u2, u3) = (u * u, u * u * u);
    vs[i0 * 3 + 1] * (2.0 * u3 - 3.0 * u2 + 1.0)
        + vs[i0 * 3 + 2] * ((u3 - 2.0 * u2 + u) * span)
        + vs[i1 * 3 + 1] * (3.0 * u2 - 2.0 * u3)
        + vs[i1 * 3] * ((u3 - u2) * span)
}

fn sample_key(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let idx = times.partition_point(|&kt| kt <= t).saturating_sub(1).min(last - 1);
    let t0 = times[idx];
    let t1 = times[idx + 1];
    let alpha = if (t1 - t0).abs() > 1e-6 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
    (idx, idx + 1, alpha)
}

static LOADED: LazyLock<RwLock<HashMap<String, Arc<Vec<MeshPiece>>>>> = LazyLock::new(Default::default);
static ANIMATED: LazyLock<RwLock<HashMap<String, Arc<AnimatedGlb>>>> = LazyLock::new(Default::default);

/// Read every GLB used by `models`. Relative paths start at the studio folder (`roblox3d`).
pub fn load(models: &Models, root: &Path, original: bool) -> Result<Vec<Image>> {
    let files: HashSet<&str> =
        models.values().flatten().filter(|p| p.shape == PartShape::Glb).filter_map(|p| p.file.as_deref()).collect();
    let mut images = Vec::new();
    for file in files {
        let (pieces, anim, mut imgs) = read(&root.join(file), file, original)?;
        for part in models.values().flatten().filter(|p| p.file.as_deref() == Some(file)) {
            for cue in &part.playback {
                let clip = anim.as_ref().with_context(|| format!("El modelo '{file}' no tiene animaciones compatibles"))?;
                clip.clip_index(&cue.clip).with_context(|| format!("En '{file}'"))?;
            }
        }
        images.append(&mut imgs);
        LOADED.write().unwrap().insert(file.to_string(), Arc::new(pieces));
        if let Some(clip) = anim {
            ANIMATED.write().unwrap().insert(file.to_string(), Arc::new(clip));
        } else {
            ANIMATED.write().unwrap().remove(file);
        }
    }
    Ok(images)
}

/// Meshes of a loaded file, one per material, in metres and Z up.
pub fn pieces(file: &str) -> Arc<Vec<MeshPiece>> {
    LOADED.read().unwrap().get(file).cloned().unwrap_or_default()
}

/// Optional skeletal/node animation clip for a loaded GLB.
pub fn animated(file: &str) -> Option<Arc<AnimatedGlb>> {
    ANIMATED.read().unwrap().get(file).cloned()
}

struct UsedImage {
    index: usize,
    srgb: bool,
    /// Roughness/metal map: its red channel is ambient occlusion, taken from image `occ_merge`, or none.
    orm: bool,
    occ_merge: Option<usize>,
}

fn read(path: &PathBuf, file: &str, original: bool) -> Result<(Vec<MeshPiece>, Option<AnimatedGlb>, Vec<Image>)> {
    let (doc, buffers, raw) = gltf::import(path).with_context(|| format!("No se pudo abrir el modelo GLB '{}'", path.display()))?;
    // A re-exported file must not reuse the textures of its previous version.
    let stamp = std::fs::metadata(path)?.modified()?.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let key_srgb = |i: usize| format!("glb:{file}@{stamp}#s{i}");
    let key_lin = |i: usize| format!("glb:{file}@{stamp}#l{i}");

    let mut by_material: Vec<(Option<usize>, MeshPiece)> = Vec::new();
    let mut used_imgs: HashMap<String, UsedImage> = HashMap::new();
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("El GLB no tiene ninguna escena")?;

    // A file with PBR maps asks for the realistic recipe; plain ones keep the studio's.
    let realistic = original || doc.materials().any(|m| {
        m.normal_texture().is_some()
            || m.emissive_texture().is_some()
            || m.transmission().is_some()
            || m.pbr_metallic_roughness().metallic_roughness_texture().is_some()
    });

    // Check if the GLB has animations (and build full node/skin table if so).
    let has_anim = doc.animations().next().is_some();
    let mut anim_nodes: Vec<AnimNode> = Vec::new();
    let mut anim_skins: Vec<SkinData> = Vec::new();
    let mut anim_prims: Vec<SkinnedPrim> = Vec::new();
    let mut clips = Vec::new();

    if has_anim {
        let node_count = doc.nodes().len();
        anim_nodes = vec![
            AnimNode { parent: None, base_t: Vec3::ZERO, base_r: Quat::IDENTITY, base_s: Vec3::ONE };
            node_count
        ];
        for node in doc.nodes() {
            let (t, r, s) = node.transform().decomposed();
            let idx = node.index();
            anim_nodes[idx].base_t = Vec3::from(t);
            anim_nodes[idx].base_r = Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize();
            anim_nodes[idx].base_s = Vec3::from(s);
            for child in node.children() {
                anim_nodes[child.index()].parent = Some(idx);
            }
        }
        for skin in doc.skins() {
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let reader = skin.reader(|b| buffers.get(b.index()).map(|d| &d[..]));
            let inv_bind: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
                Some(it) => it.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            anim_skins.push(SkinData { joints, inv_bind });
        }
        for anim in doc.animations() {
            let mut anim_channels = Vec::new();
            let mut anim_duration = 0.0_f32;
            for ch in anim.channels() {
                let node = ch.target().node().index();
                let reader = ch.reader(|b| buffers.get(b.index()).map(|d| &d[..]));
                let Some(inputs) = reader.read_inputs() else { continue };
                let times: Vec<f32> = inputs.collect();
                if let Some(&last) = times.last() {
                    anim_duration = anim_duration.max(last);
                }
                let Some(outputs) = reader.read_outputs() else { continue };
                let values = match outputs {
                    gltf::animation::util::ReadOutputs::Translations(it) => {
                        ChannelValues::Translation(it.map(Vec3::from).collect())
                    }
                    gltf::animation::util::ReadOutputs::Rotations(rot) => {
                        // Not normalised here: a cubic curve also stores tangents, which are not rotations.
                        ChannelValues::Rotation(rot.into_f32().map(Quat::from_array).collect())
                    }
                    gltf::animation::util::ReadOutputs::Scales(it) => {
                        ChannelValues::Scale(it.map(Vec3::from).collect())
                    }
                    _ => continue,
                };
                let curve = ch.sampler().interpolation();
                let count = match &values {
                    ChannelValues::Translation(v) | ChannelValues::Scale(v) => v.len(),
                    ChannelValues::Rotation(v) => v.len(),
                };
                if count != times.len() * if curve == Interpolation::CubicSpline { 3 } else { 1 } {
                    bail!("El GLB '{file}' está dañado: una animación no tiene un valor por cada tiempo");
                }
                anim_channels.push(AnimChannel { node, times, values, curve });
            }
            clips.push(Clip {
                name: anim.name().map(str::to_owned), channels: anim_channels, duration: anim_duration,
            });
        }
    }

    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        stack.extend(node.children().map(|c| (c, world)));
        let Some(mesh) = node.mesh() else { continue };
        let m = gltf_mat_to_zup(world);
        for prim in mesh.primitives().filter(|p| p.mode() == gltf::mesh::Mode::Triangles) {
            let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d[..]));
            let Some(pos_raw) = reader.read_positions() else { continue };
            let pos_raw: Vec<[f32; 3]> = pos_raw.collect();
            let pos: Vec<Vec3> = pos_raw.iter().map(|&p| m.transform_point3(Vec3::from(gltf_to_zup(p)))).collect();
            let mut idx: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..pos.len() as u32).collect(),
            };
            idx.truncate(idx.len() / 3 * 3);
            if idx.iter().any(|&i| i as usize >= pos.len()) {
                bail!("El GLB '{file}' está dañado: apunta a vértices que no existen");
            }
            let raw_normals: Vec<Vec3> = match reader.read_normals() {
                Some(n) => n.map(Vec3::from).collect(),
                None => {
                    let mut n = vec![Vec3::ZERO; pos_raw.len()];
                    for t in idx.chunks_exact(3) {
                        let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(pos_raw[i as usize]));
                        let face = (b - a).cross(c - a);
                        t.iter().for_each(|&i| n[i as usize] += face);
                    }
                    n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
                }
            };
            let uv: Vec<[f32; 2]> = reader.read_tex_coords(0).map_or(Vec::new(), |t| t.into_f32().collect());
            let (mat, imgs) = material(&prim.material(), realistic, original, &key_srgb, &key_lin);
            for (k, uimg) in imgs {
                used_imgs.entry(k).or_insert(uimg);
            }

            if has_anim {
                let joints: Vec<[u16; 4]> = reader.read_joints(0).map_or_else(Vec::new, |j| j.into_u16().collect());
                let weights: Vec<[f32; 4]> = reader.read_weights(0).map_or_else(Vec::new, |w| w.into_f32().collect());
                let skin_idx = node.skin().map(|s| s.index()).filter(|_| joints.len() == pos_raw.len() && weights.len() == pos_raw.len());
                anim_prims.push(SkinnedPrim {
                    node: node.index(),
                    skin: skin_idx,
                    mat: mat.clone(),
                    positions: pos_raw.iter().copied().map(Vec3::from).collect(),
                    normals: raw_normals.clone(),
                    uvs: uv.clone(),
                    joints,
                    weights,
                    indices: idx.clone(),
                });
            }

            // Static rest-pose mesh (also used for bounds() calculation!).
            let mut static_idx = idx;
            if m.determinant() < 0.0 {
                static_idx.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            }
            let nm = m.inverse().transpose();
            let normals: Vec<Vec3> = raw_normals
                .iter()
                .map(|&n| nm.transform_vector3(Vec3::from(gltf_to_zup(n.to_array()))).normalize_or(Vec3::Z))
                .collect();

            let id = prim.material().index();
            let slot = by_material.iter().position(|(k, _)| *k == id).unwrap_or_else(|| {
                by_material.push((id, MeshPiece { mesh: CpuMesh::new(), mat, local_mat: Mat4::IDENTITY }));
                by_material.len() - 1
            });
            let out = &mut by_material[slot].1.mesh;
            let base = out.vertices.len() as u32;
            out.vertices.extend(pos.iter().zip(&normals).enumerate().map(|(i, (p, n))| Vertex {
                pos: p.to_array(),
                normal: n.to_array(),
                uv: uv.get(i).copied().unwrap_or_default(),
            }));
            out.indices.extend(static_idx.iter().map(|i| base + i));
        }
    }
    if by_material.iter().all(|(_, p)| p.mesh.indices.is_empty()) {
        bail!("El GLB '{file}' no tiene ninguna malla de triángulos");
    }

    let mut images = Vec::with_capacity(used_imgs.len());
    for (k, uimg) in used_imgs {
        let Some(img) = raw.get(uimg.index) else { continue };
        let mut pixels = rgba(img, file)?;
        // Pack the declared occlusion map into `.r`. Without one, `.r` means nothing and must not darken.
        if !uimg.orm && uimg.occ_merge.is_some(){
            for pixel in pixels.chunks_exact_mut(4){pixel[1]=255;pixel[2]=255;}
        }
        if uimg.orm {
            match uimg.occ_merge.and_then(|o| raw.get(o)) {
                Some(occ) => {
                    let src = rgba(occ, file)?;
                    let (w, ow, oh) = (img.width as usize, occ.width as usize, occ.height as usize);
                    for (i, dst) in pixels.chunks_exact_mut(4).enumerate() {
                        let (x, y) = (i % w * ow / w, i / w * oh / img.height as usize);
                        dst[0] = src[(y * ow + x) * 4];
                    }
                }
                None => pixels.chunks_exact_mut(4).for_each(|p| p[0] = 255),
            }
        }
        images.push(Image { key: k, size: [img.width, img.height], rgba: pixels, srgb: uimg.srgb });
    }

    let anim_clip = if has_anim && !anim_prims.is_empty() && clips.iter().any(|clip| !clip.channels.is_empty()) {
        Some(AnimatedGlb {
            nodes: anim_nodes,
            skins: anim_skins,
            prims: anim_prims,
            clips,
        })
    } else {
        None
    };

    // If animated, evaluate t=0 for initial static bounds/fallback so rest pose matches frame 0!
    let pieces = if let Some(ref clip) = anim_clip {
        clip.eval(0.0, Mat4::IDENTITY)
    } else {
        by_material.into_iter().map(|(_, p)| p).collect()
    };

    Ok((pieces, anim_clip, images))
}

/// Full glTF 2.0 PBR material mapping (albedo, normal + scale, ORM, emissive + strength, mask/blend).
fn material(
    m: &gltf::Material,
    realistic: bool,
    original: bool,
    key_srgb: &impl Fn(usize) -> String,
    key_lin: &impl Fn(usize) -> String,
) -> (MaterialSpec, Vec<(String, UsedImage)>) {
    let pbr = m.pbr_metallic_roughness();
    let color = pbr.base_color_factor();
    let mut imgs: Vec<(String, UsedImage)> = Vec::new();

    let albedo_idx = pbr.base_color_texture().map(|t| t.texture().source().index());
    let normal_info = m.normal_texture();
    let orm_idx = pbr.metallic_roughness_texture().map(|t| t.texture().source().index());
    let occ_idx = m.occlusion_texture().map(|t| t.texture().source().index());
    let emissive_idx = m.emissive_texture().map(|t| t.texture().source().index());

    let glow = m.emissive_factor();
    // The studio recipe has its own glow level and has always left the exported strength out.
    let em_strength = if realistic { m.emissive_strength().unwrap_or(1.0) } else { 1.0 };
    let max_glow = glow.iter().fold(0.0_f32, |a, b| a.max(*b));
    let name = if original { String::new() } else { m.name().unwrap_or_default().to_lowercase() };
    let is_foliage_cutout = [
        "hoja", "follaje", "pino", "aguja", "helecho", "pasto", "leaf", "needle", "fern", "foliage", "grass", "branch",
    ]
    .iter()
    .any(|k| name.contains(k));

    let has_transmission = m.transmission().is_some_and(|t| t.transmission_factor() > 0.05);
    let is_blend = m.alpha_mode() == gltf::material::AlphaMode::Blend;
    let is_mask = m.alpha_mode() == gltf::material::AlphaMode::Mask;

    let mut out = if original {
        let mut mat = MaterialSpec::solid("ffffff", pbr.metallic_factor(), pbr.roughness_factor());
        mat.is_transparent = is_blend || has_transmission;
        mat.live[1][2] = m.occlusion_texture().map_or(1.0,|t|t.strength());
        mat.live[2][3] = -1.0; // No extra grazing opacity on imported BLEND materials.
        mat
    } else if (is_blend || has_transmission) && !is_foliage_cutout {
        let mut g = MaterialSpec::glass("ffffff");
        g.is_transparent = true;
        g.roughness = pbr.roughness_factor().clamp(0.03, 0.85);
        g
    } else if !realistic && pbr.metallic_factor() > 0.5 {
        // Same recipe as the studio's metal: there is no mirror environment to reflect.
        MaterialSpec::solid("ffffff", 0.30, pbr.roughness_factor().clamp(0.26, 0.6)).with_clearcoat(0.7)
    } else if !realistic {
        MaterialSpec::solid("ffffff", 0.02, pbr.roughness_factor().clamp(0.2, 0.95))
    } else if pbr.metallic_factor() > 0.5 && orm_idx.is_none() {
        MaterialSpec::solid("ffffff", pbr.metallic_factor().clamp(0.45, 0.92), pbr.roughness_factor().clamp(0.14, 0.65))
            .with_clearcoat(0.55)
    } else {
        MaterialSpec::solid(
            "ffffff",
            pbr.metallic_factor().clamp(0.0, 1.0),
            pbr.roughness_factor().clamp(0.08, 0.96),
        )
    };

    out.base_color = [color[0], color[1], color[2], if original && (is_blend || is_mask) { color[3] } else if out.is_transparent { color[3].clamp(0.08, 0.95) } else { 1.0 }];

    if is_mask {
        out.alpha_cutoff = m.alpha_cutoff().unwrap_or(if original { 0.5 } else { 0.45 });
    } else if is_blend && is_foliage_cutout {
        out.alpha_cutoff = 0.36;
        out.is_transparent = false;
        out.base_color[3] = 1.0;
    }

    // Procedural fallback surface by material prefix when NO explicit image/normal map is supplied.
    let by_name: [(&str, fn(&str) -> MaterialSpec); 14] = [
        ("teja", MaterialSpec::shingles),
        ("tabla", MaterialSpec::wood),
        ("estuco", MaterialSpec::stucco),
        ("piedra", MaterialSpec::stone),
        ("adoquin", |c| MaterialSpec::cobble(c, 0.0)),
        ("follaje", MaterialSpec::foliage),
        ("hojas", |c| MaterialSpec::solid(c, 0.0, 0.74).with_surface(surface::LEAVES, 1.4, 0.0)),
        ("corteza", |c| MaterialSpec::solid(c, 0.0, 0.86).with_surface(surface::BARK, 1.5, 0.0)),
        ("pasto", |c| MaterialSpec::solid(c, 0.0, 0.88).with_surface(surface::TURF, 1.2, 0.0)),
        ("tela", MaterialSpec::cloth),
        ("cristal", MaterialSpec::glass),
        ("baldosa", MaterialSpec::tile),
        ("nieve", MaterialSpec::snow),
        ("piel", MaterialSpec::skin),
    ];
    if albedo_idx.is_none() && normal_info.is_none() {
        if let Some((_, make)) = by_name.iter().find(|(k, _)| name.starts_with(k)) {
            let preserve_alpha = out.base_color[3];
            let preserve_trans = out.is_transparent;
            out = MaterialSpec { base_color: [out.base_color[0], out.base_color[1], out.base_color[2], preserve_alpha], ..make("ffffff") };
            out.is_transparent = preserve_trans;
        }
    } else if is_foliage_cutout {
        out.surface = surface::FOLIAGE;
    } else if name.contains("skin") || name.contains("piel") {
        out.surface = surface::SKIN;
    } else if name.contains("hair") || name.contains("pelo") {
        out.surface = surface::HAIR;
    } else if name.contains("cloth") || name.contains("hoodie") || name.contains("tela") || name.contains("denim") {
        out.surface = surface::CLOTH;
    } else if name.contains("water") || name.contains("agua") {
        out.surface = surface::WATER;
        out.wetness = 1.0;
        out.clearcoat = 1.0;
    }

    if let Some(i) = albedo_idx {
        let k = key_srgb(i);
        imgs.push((k.clone(), UsedImage { index: i, srgb: true, orm: false, occ_merge: None }));
        out.texture = Some(k);
    }
    if let Some(n) = normal_info {
        let i = n.texture().source().index();
        let k = key_lin(i);
        imgs.push((k.clone(), UsedImage { index: i, srgb: false, orm: false, occ_merge: None }));
        out.normal_tex = Some(k);
        out.normal_scale = n.scale();
    }
    if let Some(i) = orm_idx {
        let k = format!("{}:ao{}", key_lin(i), occ_idx.map_or("-".into(), |o| o.to_string()));
        imgs.push((k.clone(), UsedImage { index: i, srgb: false, orm: true, occ_merge: occ_idx }));
        out.orm_tex = Some(k);
    } else if let Some(i)=occ_idx.filter(|_|original) {
        let k=format!("{}:ao-only",key_lin(i));
        imgs.push((k.clone(), UsedImage{index:i,srgb:false,orm:false,occ_merge:Some(i)}));
        out.orm_tex=Some(k);
    }
    if max_glow > 0.0 {
        let mult = if original || emissive_idx.is_some() { em_strength } else { em_strength * 1.6 };
        out.emissive = [glow[0] * mult, glow[1] * mult, glow[2] * mult, max_glow * mult];
        if let Some(i) = emissive_idx {
            let k = key_srgb(i);
            imgs.push((k.clone(), UsedImage { index: i, srgb: true, orm: false, occ_merge: None }));
            out.emissive_tex = Some(k);
        } else {
            out.surface = surface::PLAIN;
        }
    }
    if ["lunar", "luna", "moon", "planeta", "planet"].iter().any(|k| name.starts_with(k)) && emissive_idx.is_some() {
        out.surface = surface::CELESTIAL;
    }
    out.realistic = realistic;

    (out, imgs)
}

fn rgba(img: &gltf::image::Data, file: &str) -> Result<Vec<u8>> {
    use gltf::image::Format;
    let expand = |n: usize, f: fn(&[u8]) -> [u8; 4]| img.pixels.chunks_exact(n).flat_map(f).collect();
    Ok(match img.format {
        Format::R8G8B8A8 => img.pixels.clone(),
        Format::R8G8B8 => expand(3, |p| [p[0], p[1], p[2], 255]),
        Format::R8 => expand(1, |p| [p[0], p[0], p[0], 255]),
        Format::R8G8 => expand(2, |p| [p[0], p[0], p[0], p[1]]),
        // 16-bit channels are little endian: keep the high byte.
        Format::R16 => expand(2, |p| [p[1],p[1],p[1],255]),
        Format::R16G16 => expand(4, |p| [p[1],p[1],p[1],p[3]]),
        Format::R16G16B16 => expand(6, |p| [p[1], p[3], p[5], 255]),
        Format::R16G16B16A16 => expand(8, |p| [p[1], p[3], p[5], p[7]]),
        other => bail!("El GLB '{file}' usa una textura en un formato no admitido: {other:?}"),
    })
}

#[test]
fn original_preserves_pbr_and_ignores_studio_names() {
    let gltf=gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"materials":[{"name":"Follaje","alphaMode":"BLEND","emissiveFactor":[0.4,0.2,0.1],"pbrMetallicRoughness":{"metallicFactor":0.99,"roughnessFactor":0.01,"baseColorFactor":[0.1,0.3,0.5,0.02]}}]}"#).unwrap();
    let m=gltf.materials().next().unwrap();
    let (a,_)=material(&m,true,true,&|_|String::new(),&|_|String::new());
    assert_eq!(a.base_color,[0.1,0.3,0.5,0.02]);
    assert!(a.is_transparent);
    assert_eq!((a.metallic,a.roughness,a.emissive[0]),(0.99,0.01,0.4));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{bounds, build_model};

    /// One red triangle, 2 m tall in glTF's Y-up space, without normals.
    fn triangle(animated: bool) -> Vec<u8> {
        let mut bin: Vec<u8> = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut json = serde_json::json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"translation":[0.0,1.0,0.0]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1.0,0.0,0.0,1.0],"metallicFactor":0.0}}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0.0,0.0,0.0],"max":[1.0,2.0,0.0]}],
            "bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]
        });
        if animated {
            use serde_json::json;
            // Same mesh, first clip moves up one metre, second starts at 3 m.
            let keys = [0.0_f32, 1.0, 0.0,0.0,0.0, 0.0,1.0,0.0, 0.0,3.0,0.0, 0.0,4.0,0.0];
            bin.extend(keys.iter().flat_map(|v| v.to_le_bytes()));
            json["buffers"][0]["byteLength"] = json!(bin.len());
            for (index, offset, bytes, ty) in [(1,36,8,"SCALAR"), (2,44,24,"VEC3"), (3,68,24,"VEC3")] {
                json["bufferViews"].as_array_mut().unwrap().push(json!({"buffer":0, "byteOffset":offset,"byteLength":bytes}));
                json["accessors"].as_array_mut().unwrap().push(json!({"bufferView":index,"componentType":5126,"count":2,"type":ty}));
            }
            let animation = |name: &str, output: usize| json!({
                "name":name, "samplers":[{"input":1,"output":output}],
                "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]
            });
            json["animations"] = json!([animation("Up",2), animation("High",3)]);
        }
        let mut json = json.to_string().into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut out = b"glTF".to_vec();
        for v in [2, (28 + json.len() + bin.len()) as u32, json.len() as u32, 0x4E4F_534A] {
            out.extend(v.to_le_bytes());
        }
        out.append(&mut json);
        out.extend((bin.len() as u32).to_le_bytes());
        out.extend(0x004E_4942_u32.to_le_bytes());
        out.append(&mut bin);
        out
    }

    #[test]
    fn a_glb_stands_up_keeps_its_colour_and_fits_the_requested_size() {
        let dir = std::env::temp_dir().join(format!("xrust3d_glb_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("t.glb"), triangle(false)).unwrap();
        let models: Models = serde_json::from_value(serde_json::json!({
            "propio":[{"shape":"glb","file":"t.glb"}], "alto":[{"shape":"glb","file":"t.glb","size":[0,0,1]}]
        }))
        .unwrap();
        load(&models, &dir, false).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let own = build_model(&models["propio"]);
        assert_eq!(own[0].mat.base_color, [1.0, 0.0, 0.0, 1.0]);
        let (lo, hi) = bounds(&own);
        assert!((lo - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5 && (hi - Vec3::new(1.0, 0.0, 3.0)).length() < 1e-5, "{lo} {hi}");
        let (lo, hi) = bounds(&build_model(&models["alto"]));
        assert!((hi - lo - Vec3::new(0.5, 0.0, 1.0)).length() < 1e-5, "{lo} {hi}");
        assert!(load(&models, Path::new("no_existe"), false).is_err());
    }

    #[test]
    fn multiple_glb_clips_loop_seek_and_blend_on_the_story_clock() {
        let path = std::env::temp_dir().join(format!("xr-clips-{}.glb", std::process::id()));
        std::fs::write(&path, triangle(true)).unwrap();
        let (_, asset, _) = read(&path, "two-clips", false).unwrap();
        std::fs::remove_file(&path).unwrap();
        let asset = Arc::new(asset.unwrap());
        assert!(asset.clip_index(&ClipId::Name("Missing".into())).is_err());
        assert!(asset.clip_index(&ClipId::Index(2)).is_err());
        let cues: Vec<ClipCue> = serde_json::from_value(serde_json::json!([
            {"clip":"Up","loop":true,"speed":2.0},
            {"clip":1,"at":30,"fade":12,"offset_secs":0.1}
        ])).unwrap();
        let play = Playback::new(asset.clone(), &cues).unwrap();
        let height = |f| play.eval(f, 30, Mat4::IDENTITY)[0].mesh.vertices[0].pos[2];
        assert!((height(18.0) - 0.2).abs() < 1e-5);
        assert!(height(30.0).abs() < 1e-5);
        assert!((height(36.0) - (0.4 + 3.3) * 0.5).abs() < 1e-5);
        assert!((height(42.0) - 3.5).abs() < 1e-5);
        assert!((height(18.0) - 0.2).abs() < 1e-5);
        let default = Playback::new(asset, &[]).unwrap();
        assert!((default.eval(30.0, 60, Mat4::IDENTITY)[0].mesh.vertices[0].pos[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn only_a_declared_occlusion_map_darkens() {
        // One green pixel: rough, not metallic, and an empty red channel.
        let read_with = |occlusion: serde_json::Value| {
            let mut mat = serde_json::json!({"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":0}}});
            if occlusion.is_object() {
                mat["occlusionTexture"] = occlusion.clone();
            }
            let doc = serde_json::json!({
                "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"materials":[mat],
                "images":[{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC"}],"textures":[{"source":0}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0.0,0.0,0.0],"max":[0.0,0.0,0.0]}],
                "bufferViews":[{"buffer":0,"byteLength":36}],
                "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}]
            });
            let path = std::env::temp_dir().join(format!("xrust3d_ao_{}_{}.gltf", std::process::id(), occlusion.is_object()));
            std::fs::write(&path, doc.to_string()).unwrap();
            let (pieces, _, images) = read(&path, "ao", false).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert!(pieces[0].mat.realistic && pieces[0].mat.orm_tex.as_deref() == Some(images[0].key.as_str()));
            images[0].rgba.clone()
        };
        assert_eq!(read_with(serde_json::Value::Null), [255, 255, 0, 255]);
        assert_eq!(read_with(serde_json::json!({"index":0})), [0, 255, 0, 255]);
    }

    #[test]
    fn curved_and_stepped_animations_reach_their_keys() {
        let clip = |curve, values: Vec<Vec3>| AnimatedGlb {
            nodes: vec![AnimNode { parent: None, base_t: Vec3::ZERO, base_r: Quat::IDENTITY, base_s: Vec3::ONE }],
            skins: vec![],
            prims: vec![SkinnedPrim {
                node: 0,
                skin: None,
                mat: MaterialSpec::solid("ffffff", 0.0, 0.5),
                positions: vec![Vec3::ZERO; 3],
                normals: vec![Vec3::Y; 3],
                uvs: vec![],
                joints: vec![],
                weights: vec![],
                indices: vec![0, 1, 2],
            }],
            clips: vec![Clip {
                name: None,
                channels: vec![AnimChannel { node: 0, times: vec![0.0, 1.0, 2.0], values: ChannelValues::Translation(values), curve }],
                duration: 2.0,
            }],
        };
        let up = Vec3::Y * 1.5;
        let height = |c: &AnimatedGlb, t| c.eval(t, Mat4::IDENTITY)[0].mesh.vertices[0].pos[2];
        // Each cubic key is tangent, value, tangent.
        let z = Vec3::ZERO;
        let cubic = clip(Interpolation::CubicSpline, vec![z, z, z, z, up, z, z, z, z]);
        assert!((height(&cubic, 1.0) - 1.5).abs() < 1e-5 && (height(&cubic, 0.5) - 0.75).abs() < 1e-5 && height(&cubic, 2.0).abs() < 1e-5);
        let step = clip(Interpolation::Step, vec![z, up, z]);
        assert!(height(&step, 0.9) == 0.0 && (height(&step, 1.9) - 1.5).abs() < 1e-5);
    }
}
