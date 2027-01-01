//! Approximate single diffuse bounce from static surfaces. Integrate once per loaded set.
//! Local virtual lights contribute to both the diffuse and specular lobes of the normal BRDF.
use crate::{
    worlds::{StageLight, StageLighting},
    MeshPiece,
};
use glam::Vec3;
use std::collections::BTreeMap;

#[derive(Default)]
struct Patch {
    flux: Vec3,
    weighted_position: Vec3,
    area: f32,
}

pub fn bake(geometry: &[MeshPiece], light: &StageLighting, origin: Vec3) -> Vec<StageLight> {
    let mut patches = BTreeMap::<[i32; 3], Patch>::new();
    for piece in geometry {
        let mat = &piece.mat;
        if mat.is_transparent || mat.is_decal || mat.metallic >= 0.98 {
            continue;
        }
        let diffuse = Vec3::from_slice(&mat.base_color) * (1.0 - mat.metallic);
        let mesh = &piece.mesh;
        for tri in mesh.indices.chunks_exact(3) {
            let point = |i: usize| {
                piece
                    .local_mat
                    .transform_point3(mesh.vertices[tri[i] as usize].pos.into())
            };
            let (a, b, c) = (point(0), point(1), point(2));
            let cross = (b - a).cross(c - a);
            let area = cross.length() * 0.5;
            if !area.is_finite() || area < 0.00001 {
                continue;
            }
            let normal = cross / (2.0 * area);
            let subdivisions = ((area / 3.0).sqrt().ceil() as usize).clamp(1, 8);
            for u in 0..subdivisions {
                for v in 0..subdivisions - u {
                    let p = a
                        + ((b - a) * (u as f32 + 0.33) + (c - a) * (v as f32 + 0.33))
                            / subdivisions as f32;
                    if p.distance_squared(origin) > 1600.0 {
                        continue;
                    }
                    let mut irradiance = Vec3::from(light.sun_color)
                        * light.sun_energy
                        * normal.dot(light.sun_dir).max(0.0);
                    for l in light.lights.iter().take(20) {
                        let to = l.pos - p;
                        if to.length_squared() < l.radius * l.radius {
                            irradiance += Vec3::from(l.color)
                                * l.energy
                                * normal.dot(to.normalize_or_zero()).max(0.0)
                                / (1.0 + 0.14 * to.length_squared());
                        }
                    }
                    let contribution = diffuse * irradiance + Vec3::from_slice(&mat.emissive);
                    let weight = 2.0 * area / (subdivisions * (subdivisions + 1)) as f32;
                    let patch = patches
                        .entry(((p - origin) * 0.45).floor().as_ivec3().to_array())
                        .or_default();
                    patch.flux += contribution * weight;
                    patch.weighted_position += (p + normal * 0.18) * weight;
                    patch.area += weight;
                }
            }
        }
    }
    let mut samples = patches
        .values()
        .filter_map(|p| {
            let color = p.flux / p.area;
            let intensity = color.max_element();
            if intensity < 0.001 {
                return None;
            }
            let pos = p.weighted_position / p.area;
            let energy = (intensity * p.area.min(5.0) * 0.026).min(0.24);
            Some(StageLight {
                pos,
                color: (color / intensity).to_array(),
                radius: 3.5,
                energy,
            })
        })
        .collect::<Vec<_>>();
    let score = |p: &StageLight| p.energy / (1.0 + 0.1 * p.pos.distance_squared(origin));
    samples.sort_by(|a, b| score(b).total_cmp(&score(a)));
    samples.truncate(6);
    samples
}

#[test]
fn patch_reflects_only_its_color() {
    use crate::mesh::{CpuMesh, Vertex};
    let geom = MeshPiece {
        mesh: CpuMesh {
            indices: vec![0, 1, 2],
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y]
                .map(|p| Vertex {
                    pos: p.to_array(),
                    normal: [0., 0., 1.],
                    uv: [0., 0.],
                })
                .to_vec(),
        },
        local_mat: glam::Mat4::IDENTITY,
        mat: crate::MaterialSpec::solid("ff0000", 0.0, 0.5),
    };
    let samples = bake(&[geom], &StageLighting::default(), Vec3::ZERO);
    assert_eq!(samples[0].color, [1., 0., 0.]);
    assert!(samples[0].pos.z > 0.);
}
