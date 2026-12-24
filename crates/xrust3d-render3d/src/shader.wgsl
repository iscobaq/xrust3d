// =============================================================================
// xRust3D (V38 IscoBox Cinema Engine) — Commercial Pure-Rust wgpu Shader Suite
//
// Full V38 Cinema Graphics Pipeline:
//   1. Multi-Lobe PBR (Charlie Cloth Sheen, Dual-Lobe Anisotropic Hair,
//      RGB Subsurface Skin Wrap, Wet Clearcoat, 13 Procedural Normal Surfaces)
//   2. 4096x4096 PCSS Soft Shadows (Blocker Search + Variable Penumbra Vogel Disk)
//      + Screen-Space Raymarched Micro-Contact Shadows
//   3. Global Illumination (32 Dynamic Bounce/Star Lights + 6-Axis Irradiance +
//      Real Screen-Space Global Illumination SSGI + Horizon HBAO)
//   4. Dynamic Reflections (20-Step Hierarchical GPU Screen-Space Reflections SSR
//      with Binary Refinement on Wet Cobblestones, Twilight Water, Glass & Brass)
//   5. Volumetric Lighting (16-Step Shadow-Occluded Sun/Moon God Rays with
//      Henyey-Greenstein Scattering + Analytic Lantern Halos + Height Valley Mist)
//   6. Temporal Anti-Aliasing (Halton Jitter + Reprojection + YCoCg Variance Clip)
//   7. 12-Tap Golden-Angle Bokeh DoF + 3-Tier Wide Creamy Bloom + ACES Filmic
// =============================================================================

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,        // xyz = eye world pos, w = time_sec
    sky_color: vec4<f32>,      // rgb = linear sky color, w = sky_strength
    ground_color: vec4<f32>,   // rgb = warm ground bounce, w = exposure_mult
    sun_dir: vec4<f32>,        // xyz = dir TO sun (normalized), w = sun_energy
    sun_color: vec4<f32>,      // rgb = linear sun color, w = light_count (as f32)
    shadow_params: vec4<f32>,  // x = bias, y = 1/shadow_res, z = shadow_strength, w = focus_dist
    fog_params: vec4<f32>,     // x = fog_start, y = fog_density, z = max_fog, w = contact_count
    v38_flags: vec4<f32>,      // x = gi_str, y = vol_str, z = ssr_str, w = taa_alpha
};

struct PointLight {
    pos_radius: vec4<f32>,     // xyz = world pos, w = effective range
    color_energy: vec4<f32>,   // rgb = linear color, w = intensity
};

struct LightsBuffer {
    lights: array<PointLight, 32>,
};

struct ContactsBuffer {
    discs: array<vec4<f32>, 24>, // xyz = world foot center, w = radius
};

struct DrawUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,     // rgba linear
    emissive: vec4<f32>,       // rgb linear * glow, w = glow scalar
    pbr: vec4<f32>,            // x = roughness, y = metallic, z = use_tex (0/1), w = alpha_mode (0=opaque, 1=decal)
    surface_fx: vec4<f32>,     // x = surface_id (0..13), y = detail_scale, z = wetness, w = clearcoat
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> lights_buf: LightsBuffer;
@group(0) @binding(2) var shadow_tex: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var<uniform> contacts_buf: ContactsBuffer;

@group(1) @binding(0) var<uniform> draw_u: DrawUniform;
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var albedo_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct ShadowOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_shadow(v: VertexIn) -> ShadowOut {
    var out: ShadowOut;
    let world_p = draw_u.model * vec4<f32>(v.pos, 1.0);
    out.pos = cam.light_view_proj * world_p;
    return out;
}

// =============================================================================
// NaN/Inf-PROOF MATH GUARDS (100% DX12/HLSL Safe!)
// =============================================================================

fn safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(max(l2, 1e-8)), l2 > 1e-8);
}

fn safe_pow(base: f32, exp_v: f32) -> f32 {
    return pow(max(base, 1e-5), exp_v);
}

fn finite_rgb(c: vec3<f32>) -> vec3<f32> {
    let ok = (c >= vec3<f32>(0.0)) & (c <= vec3<f32>(64.0));
    return select(vec3<f32>(0.0), c, ok);
}

// =============================================================================
// OCTAHEDRAL NORMAL ENCODING (Crisp 16-bit World Normals in G-Buffer .rg!)
// =============================================================================

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let n = n_in / max(abs(n_in.x) + abs(n_in.y) + abs(n_in.z), 0.0001);
    if n.z >= 0.0 {
        return n.xy;
    }
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    return vec2<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy);
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if n.z < 0.0 {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

// Reconstruct world-space position from screen UV + linear distance `cam_dist`
fn reconstruct_world(uv: vec2<f32>, linear_dist: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let wp = cam.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let far_p = wp.xyz / max(abs(wp.w), 0.0001);
    let ray = normalize(far_p - cam.eye_pos.xyz);
    return cam.eye_pos.xyz + ray * linear_dist;
}

// =============================================================================
// FAST PROCEDURAL HASH / VALUE NOISE / VORONOI FOR INFINITE-SHARP PBR DETAIL
// =============================================================================

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + 33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let q = p3 + vec3<f32>(dot(p3, p3.yzx + 33.33));
    return fract((q.xx + q.yz) * q.zy);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v = v + a * vnoise2(q);
        q = q * 2.03 + vec2<f32>(17.1, 31.7);
        a = a * 0.5;
    }
    return v;
}

fn voronoi_cobble(p: vec2<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    var best_id = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let cell = n + g;
            let o = hash22(cell) * 0.68 + vec2<f32>(0.16);
            let r = g + o - f;
            let d = dot(r, r);
            if d < md1 {
                md2 = md1;
                md1 = d;
                best_id = hash21(cell + vec2<f32>(7.3, 13.7));
            } else if d < md2 {
                md2 = d;
            }
        }
    }
    let edge = sqrt(md2) - sqrt(md1);
    return vec2<f32>(edge, best_id);
}

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// =============================================================================
// MRT FRAGMENT OUTPUT (Target 0 = HDR + Depth, Target 1 = World Normal + SSR Mask)
// =============================================================================

struct MainFragOut {
    @location(0) hdr: vec4<f32>,
    @location(1) gbuf: vec4<f32>,
};

// =============================================================================
// PROCEDURAL FAIRYTALE TWILIGHT SKY DOME (Volumetric Clouds, Horizon Glow & Stars)
// =============================================================================

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(2.0, 0.0),
    );
    var out: SkyOut;
    out.pos = vec4<f32>(pos[idx], 0.99999, 1.0);
    out.uv = uv[idx];
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> MainFragOut {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let wp = cam.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let world_far = wp.xyz / max(abs(wp.w), 0.0001);
    let ray = normalize(world_far - cam.eye_pos.xyz);
    let t_sec = cam.eye_pos.w;

    let elev = clamp(ray.z, -0.15, 1.0);
    let h_low = safe_pow(clamp(1.0 - max(elev, 0.0), 0.0, 1.0), 2.5);
    let h_mid = safe_pow(clamp(1.0 - max(elev, 0.0), 0.0, 1.0), 1.12);

    let zenith_col = cam.sky_color.rgb * vec3<f32>(0.54, 0.54, 0.88);
    let mid_col = mix(cam.sky_color.rgb * 1.12, vec3<f32>(0.76, 0.54, 0.84), 0.28);
    let horizon_col = mix(cam.sky_color.rgb * 1.18, cam.sun_color.rgb * vec3<f32>(1.32, 1.05, 0.86), 0.54);
    var col = mix(zenith_col, mid_col, h_mid);
    col = mix(col, horizon_col, h_low);

    // Layered sunlit twilight clouds
    if ray.z > 0.025 {
        let cloud_uv = ray.xy / (ray.z + 0.22) * 1.35 + vec2<f32>(t_sec * 0.006, 0.0);
        let c1 = fbm2(cloud_uv * 1.8);
        let c2 = fbm2(cloud_uv * 3.8 + vec2<f32>(4.2, -2.8));
        let cloud = smoothstep(0.45, 0.78, c1 * 0.65 + c2 * 0.35) * smoothstep(0.025, 0.22, ray.z) * smoothstep(0.86, 0.34, ray.z);
        let cloud_lit = mix(cam.sky_color.rgb * 1.15, cam.sun_color.rgb * 1.42, h_low * 0.78 + 0.22);
        col = mix(col, cloud_lit, cloud * 0.42);
    }

    // Crisp twinkling stars in upper dusk dome
    if ray.z > 0.14 {
        let star_uv = floor(ray.xy / (ray.z + 0.15) * 95.0);
        let sh = hash21(star_uv);
        if sh > 0.985 {
            let tw = 0.52 + 0.48 * sin(t_sec * 2.9 + sh * 80.0);
            let st_vis = smoothstep(0.14, 0.44, ray.z) * (1.0 - clamp(cam.sun_dir.w * 0.30, 0.0, 0.72));
            col = col + vec3<f32>(1.0, 0.96, 0.86) * tw * st_vis * 1.05;
        }
    }

    if cam.sun_dir.w > 0.05 {
        let s_dot = max(dot(ray, safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, 0.0, 1.0))), 0.0);
        let halo = safe_pow(s_dot, 7.0) * 0.30 + safe_pow(s_dot, 56.0) * 0.62 + safe_pow(s_dot, 320.0) * 1.45;
        col = col + cam.sun_color.rgb * halo;
    }

    var out: MainFragOut;
    out.hdr = vec4<f32>(finite_rgb(col * max(cam.sky_color.w, 0.20)), 80.0);
    out.gbuf = vec4<f32>(oct_encode(-ray), 0.0, 0.0);
    return out;
}

// =============================================================================
// MAIN V38 COMMERCIAL PBR PASS (Multi-Lobe BRDF + 4K PCSS + 32 GI/Star Lights)
// =============================================================================

struct MainOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_coord: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> MainOut {
    var out: MainOut;
    let world_p = draw_u.model * vec4<f32>(v.pos, 1.0);
    let n = safe_norm((draw_u.normal_mat * vec4<f32>(v.normal, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));
    out.clip_pos = cam.view_proj * world_p;
    out.world_pos = world_p.xyz;
    out.world_normal = n;
    out.uv = v.uv;
    let sp = cam.light_view_proj * vec4<f32>(world_p.xyz + n * 0.018, 1.0);
    out.shadow_coord = sp;
    return out;
}

const PI: f32 = 3.14159265359;

fn distribution_ggx(n_dot_h: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 0.0001);
}

// Estevez & Kulla "Charlie" inverted-Gaussian cloth sheen NDF (hoodies, scarves, sweaters!)
fn distribution_charlie(n_dot_h: f32, rough: f32) -> f32 {
    let inv_r = 1.0 / max(rough, 0.12);
    let cos2 = n_dot_h * n_dot_h;
    let sin2 = max(1.0 - cos2, 0.0001);
    return (2.0 + inv_r) * pow(sin2, inv_r * 0.5) / (2.0 * PI);
}

fn geometry_schlick_ggx(n_dot_v: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, rough: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, rough) * geometry_schlick_ggx(n_dot_l, rough);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * safe_pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Full V38 Multi-Lobe PBR Direct Evaluation:
// Supports Standard GGX, Charlie Cloth Sheen, RGB Subsurface Skin Wrap & Dielectric Clearcoat!
fn pbr_direct_v38(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metallic: f32,
    f0: vec3<f32>,
    wrap_rgb: vec3<f32>,
    clearcoat: f32,
    cloth_sheen: f32,
) -> vec3<f32> {
    let raw_ndotl = dot(n, l);
    let diff_rgb = clamp((vec3<f32>(raw_ndotl) + wrap_rgb) / (vec3<f32>(1.0) + wrap_rgb), vec3<f32>(0.0), vec3<f32>(1.0));
    let n_dot_l = max(raw_ndotl, 0.0);
    if max(diff_rgb.r, max(diff_rgb.g, diff_rgb.b)) <= 0.0001 {
        return vec3<f32>(0.0);
    }

    let h = safe_norm(v + l, n);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf = distribution_ggx(n_dot_h, rough);
    let g = geometry_smith(n_dot_v, max(n_dot_l, 0.001), rough);
    let f = fresnel_schlick(h_dot_v, f0);
    var spec = (ndf * g * f) / max(4.0 * n_dot_v * max(n_dot_l, 0.001), 0.001) * n_dot_l;

    // Optional Dielectric Clearcoat Lobe (wet cobbles, river water, glazed shingles, glass, ceramic!)
    if clearcoat > 0.01 && n_dot_l > 0.0 {
        let cc_ndf = distribution_ggx(n_dot_h, 0.09);
        let cc_f = 0.04 + 0.96 * safe_pow(clamp(1.0 - h_dot_v, 0.0, 1.0), 5.0);
        let cc_spec = (cc_ndf * cc_f) / max(4.0 * n_dot_v, 0.05) * n_dot_l * clearcoat * 0.42;
        spec = spec * (1.0 - 0.25 * clearcoat) + vec3<f32>(cc_spec);
    }

    // Optional Charlie Velvety Cloth Sheen Lobe (hoodies, sweaters, scarves, curtains!)
    var sheen = vec3<f32>(0.0);
    if cloth_sheen > 0.01 && n_dot_l > 0.0 {
        let d_c = distribution_charlie(n_dot_h, 0.58);
        let sheen_col = mix(albedo, vec3<f32>(1.0), 0.35);
        sheen = sheen_col * d_c * cloth_sheen * 0.14 * n_dot_l;
    }

    let k_d = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (k_d * albedo / PI * diff_rgb + spec + sheen) * radiance;
}

// =============================================================================
// V38 4096x4096 PCSS SOFT SHADOWS (12-Tap Blocker Search + 24-Tap Vogel Disk!)
// =============================================================================

fn vogel_disk(idx: i32, count: i32, phi: f32) -> vec2<f32> {
    let r = sqrt((f32(idx) + 0.5) / f32(count));
    let theta = f32(idx) * 2.3999632 + phi;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}

fn sample_shadow_pcss(sc: vec4<f32>, pixel_xy: vec2<f32>) -> f32 {
    if cam.shadow_params.z <= 0.001 {
        return 1.0;
    }
    let proj = sc.xyz / max(sc.w, 0.0001);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if uv.x <= 0.006 || uv.x >= 0.994 || uv.y <= 0.006 || uv.y >= 0.994 || proj.z <= 0.0 || proj.z >= 1.0 {
        return 1.0;
    }

    let texel = cam.shadow_params.y;
    let res = 1.0 / max(texel, 0.0001);
    let receiver_z = proj.z - cam.shadow_params.x;
    let phi = ign(pixel_xy) * 6.2831853;

    // Step 1: 12-Tap Blocker Search via exact textureLoad on 4096x4096 depth map!
    let search_r = texel * 11.0;
    var blocker_sum = 0.0;
    var blocker_cnt = 0.0;
    let max_coord = i32(res) - 1;
    for (var i = 0; i < 12; i = i + 1) {
        let off = vogel_disk(i, 12, phi) * search_r;
        let suv = clamp(uv + off, vec2<f32>(0.001), vec2<f32>(0.999));
        let px = clamp(vec2<i32>(suv * res), vec2<i32>(0), vec2<i32>(max_coord));
        let sd = textureLoad(shadow_tex, px, 0);
        if sd < receiver_z {
            blocker_sum = blocker_sum + sd;
            blocker_cnt = blocker_cnt + 1.0;
        }
    }
    if blocker_cnt < 0.5 {
        return 1.0; // Fast early-out: completely sunlit!
    }

    // Step 2: Estimate physical penumbra radius (contact hardening near shoes, wide soft far away!)
    let avg_blocker = blocker_sum / blocker_cnt;
    let penumbra_ratio = clamp((receiver_z - avg_blocker) / max(avg_blocker, 0.08), 0.0, 1.0);
    let filter_r = mix(texel * 1.4, texel * 13.5, clamp(penumbra_ratio * 14.0, 0.0, 1.0));

    // Step 3: 24-Tap IGN-Rotated Vogel Disk Hardware PCF!
    var vis_sum = 0.0;
    for (var i = 0; i < 24; i = i + 1) {
        let off = vogel_disk(i, 24, phi + 1.13) * filter_r;
        vis_sum = vis_sum + textureSampleCompare(shadow_tex, shadow_sampler, uv + off, receiver_z);
    }
    let vis = vis_sum / 24.0;
    return mix(1.0, vis, cam.shadow_params.z);
}

fn compute_contact_ao(world_p: vec3<f32>, n: vec3<f32>) -> f32 {
    if n.z < 0.35 {
        return 1.0;
    }
    let count = i32(cam.fog_params.w + 0.5);
    if count <= 0 {
        return 1.0;
    }
    var ao = 1.0;
    for (var i = 0; i < count; i = i + 1) {
        let disc = contacts_buf.discs[i];
        let dz = disc.z - world_p.z;
        if dz > -0.18 && dz < 0.72 {
            let dxy = length(world_p.xy - disc.xy);
            let r = max(disc.w, 0.25);
            if dxy < r {
                let radial = smoothstep(r, 0.0, dxy);
                let h_fade = 1.0 - clamp(abs(dz) / 0.65, 0.0, 1.0);
                ao = min(ao, 1.0 - 0.54 * radial * radial * h_fade);
            }
        }
    }
    return ao;
}

fn tri_uv(wp: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let an = abs(n);
    if an.z >= an.x && an.z >= an.y {
        return wp.xy;
    } else if an.y >= an.x {
        return vec2<f32>(wp.x, wp.z);
    }
    return vec2<f32>(wp.y, wp.z);
}

fn tangent_frame(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

struct SurfEval {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    rough: f32,
    extra_spec: vec3<f32>,
    wrap_rgb: vec3<f32>,
    clearcoat: f32,
    cloth_sheen: f32,
    ssr_mask: f32,
};

fn eval_surface(
    base_alb: vec3<f32>,
    base_n: vec3<f32>,
    base_rough: f32,
    base_cc: f32,
    wp: vec3<f32>,
    mesh_uv: vec2<f32>,
    has_tex: f32,
    v: vec3<f32>,
    sid: i32,
    scale: f32,
    wetness: f32,
    t_sec: f32,
) -> SurfEval {
    var out = SurfEval(base_alb, base_n, base_rough, vec3<f32>(0.0), vec3<f32>(0.18), base_cc, 0.0, 0.0);
    let uv = tri_uv(wp, base_n) * scale;
    let tf = tangent_frame(base_n);

    if sid == 1 {
        // 1: ORGANIC BEVELED COBBLESTONES + WET PUDDLE CLEARCOAT + RAIN RIPPLES + SSR MASK!
        let p = wp.xy * scale * 1.45;
        let v0 = voronoi_cobble(p);
        let vx = voronoi_cobble(p + vec2<f32>(0.06, 0.0)).x;
        let vy = voronoi_cobble(p + vec2<f32>(0.0, 0.06)).x;
        let h0 = smoothstep(0.03, 0.17, v0.x);
        let hx = smoothstep(0.03, 0.17, vx);
        let hy = smoothstep(0.03, 0.17, vy);
        let grain = fbm2(p * 3.8) - 0.5;
        let stone_tint = mix(vec3<f32>(0.84, 0.80, 0.92), vec3<f32>(1.14, 1.05, 0.96), v0.y);
        let mortar = base_alb * vec3<f32>(0.22, 0.20, 0.28);
        var alb = mix(mortar, base_alb * stone_tint * (0.92 + grain * 0.18), h0);
        var bump_xy = vec2<f32>((h0 - hx) * 2.2, (h0 - hy) * 2.2) + vec2<f32>(grain * 0.12);
        var r = mix(0.86, base_rough * (0.85 + 0.30 * v0.y), h0);

        if wetness > 0.12 {
            let puddle = smoothstep(0.28, 0.72, fbm2(wp.xy * 0.52));
            let w_fac = clamp(wetness * (0.50 + 0.50 * puddle), 0.0, 1.0);
            let storm_wet = smoothstep(0.40, 0.88, wetness);
            alb = alb * (1.0 - 0.26 * w_fac);
            r = mix(r, 0.09, w_fac * h0 * (0.35 + 0.65 * storm_wet));
            out.clearcoat = max(out.clearcoat, w_fac * (0.30 + 0.65 * storm_wet));
            out.ssr_mask = clamp(storm_wet * (0.38 + 0.60 * puddle * h0), 0.0, 0.95);

            // Animated concentric raindrop ripples across wet storm puddles!
            if wetness > 0.45 {
                let rp = wp.xy * 1.35;
                let rc = floor(rp);
                let rf = fract(rp) - vec2<f32>(0.5);
                let rh = hash21(rc);
                let phase = fract(t_sec * 1.65 + rh);
                let dist = length(rf - (hash22(rc) - vec2<f32>(0.5)) * 0.45);
                let ring = sin((dist - phase * 0.48) * 42.0) * exp(-dist * 7.5) * (1.0 - phase) * smoothstep(0.0, 0.08, phase);
                let ring_mask = smoothstep(0.45, 0.9, ring) * w_fac;
                bump_xy = bump_xy + normalize(rf + vec2<f32>(0.001)) * ring * 0.36 * w_fac;
                out.extra_spec = out.extra_spec + vec3<f32>(0.44, 0.56, 0.80) * ring_mask * 0.55;
            }
        }
        out.albedo = alb;
        out.normal = normalize(tf * vec3<f32>(bump_xy.x, bump_xy.y, 1.0));
        out.rough = r;
    } else if sid == 2 {
        // 2: WEATHERED STONE MASONRY
        let p = uv * 1.35;
        let row = floor(p.y * 2.2);
        let brick_uv = vec2<f32>(p.x * 1.15 + (row - floor(row * 0.5) * 2.0) * 0.5, p.y * 2.2);
        let bf = fract(brick_uv);
        let bid = hash21(floor(brick_uv));
        let seam = smoothstep(0.03, 0.10, min(min(bf.x, 1.0 - bf.x), min(bf.y, 1.0 - bf.y)));
        let n0 = fbm2(p * 3.4);
        let nx = fbm2(p * 3.4 + vec2<f32>(0.08, 0.0));
        let ny = fbm2(p * 3.4 + vec2<f32>(0.0, 0.08));
        let tint = mix(vec3<f32>(0.80, 0.80, 0.88), vec3<f32>(1.14, 1.08, 1.00), bid);
        out.albedo = mix(base_alb * 0.34, base_alb * tint * (0.82 + n0 * 0.36), seam);
        out.normal = normalize(tf * vec3<f32>((n0 - nx) * 2.8, (n0 - ny) * 2.8, 1.0));
        out.rough = mix(0.92, clamp(base_rough + (n0 - 0.5) * 0.25, 0.38, 0.94), seam);
    } else if sid == 3 {
        // 3: HAND-PAINTED WARM STORYBOOK STUCCO
        let p = uv * 1.1;
        let n0 = fbm2(p * 2.2);
        let nx = fbm2(p * 2.2 + vec2<f32>(0.09, 0.0));
        let ny = fbm2(p * 2.2 + vec2<f32>(0.0, 0.09));
        let paint_var = 0.91 + fbm2(p * 0.65) * 0.18;
        let warm_shift = mix(vec3<f32>(0.96, 0.94, 1.02), vec3<f32>(1.04, 1.01, 0.95), n0);
        out.albedo = base_alb * paint_var * warm_shift;
        out.normal = normalize(tf * vec3<f32>((n0 - nx) * 0.95, (n0 - ny) * 0.95, 1.0));
        out.rough = clamp(base_rough + (n0 - 0.5) * 0.14, 0.55, 0.92);
    } else if sid == 4 {
        // 4: VARNISHED OAK WOOD PLANKS (Grain + Plank Seams + Subtle Clearcoat!)
        let p = uv * vec2<f32>(0.9, 2.8);
        let grain = fbm2(vec2<f32>(p.x * 1.6, p.y * 5.2));
        let plank_id = floor(uv.y * 2.6);
        let seam = smoothstep(0.02, 0.07, abs(fract(uv.y * 2.6) - 0.5) * 2.0);
        let plank_var = 0.88 + 0.24 * hash21(vec2<f32>(plank_id, 3.1));
        let gx = fbm2(vec2<f32>(p.x * 1.6 + 0.08, p.y * 5.2));
        let gy = fbm2(vec2<f32>(p.x * 1.6, p.y * 5.2 + 0.08));
        out.albedo = mix(base_alb * 0.40, base_alb * plank_var * (0.86 + grain * 0.28), seam);
        out.normal = normalize(tf * vec3<f32>((grain - gx) * 1.35, (grain - gy) * 1.35, 1.0));
        out.rough = clamp(base_rough + (0.5 - grain) * 0.18, 0.30, 0.76);
        out.ssr_mask = 0.14 * seam;
    } else if sid == 5 {
        // 5: GLAZED SCALLOPED FAIRYTALE ROOF SHINGLES
        let p = uv * 2.4;
        let row = floor(p.y);
        let col_x = p.x + (row - floor(row * 0.5) * 2.0) * 0.5;
        let fx = fract(col_x) - 0.5;
        let fy = fract(p.y);
        let scallop = fy - (0.28 - fx * fx * 0.95);
        let tile_edge = smoothstep(0.0, 0.09, scallop) * smoothstep(0.0, 0.06, 0.5 - abs(fx));
        let tid = hash21(vec2<f32>(floor(col_x), row));
        let tile_tint = mix(vec3<f32>(0.86, 0.84, 0.96), vec3<f32>(1.14, 1.08, 0.98), tid);
        out.albedo = mix(base_alb * 0.46, base_alb * tile_tint * (0.88 + fy * 0.24), tile_edge);
        out.normal = normalize(tf * vec3<f32>(fx * 0.55, (0.5 - fy) * 0.65, 1.0));
        out.rough = mix(0.75, clamp(base_rough * (0.85 + 0.25 * tid), 0.28, 0.64), tile_edge);
    } else if sid == 6 {
        // 6: DEEP REFLECTIVE TWILIGHT RIVER WATER (Silky Ripples + Smooth Shimmering SSR Reflections!)
        let p1 = wp.xy * 1.15 + vec2<f32>(t_sec * 0.28, t_sec * 0.16);
        let p2 = wp.xy * 2.15 - vec2<f32>(t_sec * 0.22, -t_sec * 0.34);
        let w1 = fbm2(p1);
        let w2 = fbm2(p2);
        let wx = fbm2(p1 + vec2<f32>(0.18, 0.0)) + fbm2(p2 + vec2<f32>(0.18, 0.0));
        let wy = fbm2(p1 + vec2<f32>(0.0, 0.18)) + fbm2(p2 + vec2<f32>(0.0, 0.18));
        let wn = normalize(vec3<f32>((w1 + w2 - wx) * 0.44, (w1 + w2 - wy) * 0.44, 1.0));
        out.normal = wn;
        let fres = safe_pow(clamp(1.0 - dot(wn, v), 0.0, 1.0), 3.4);
        let sky_refl = mix(cam.sky_color.rgb * 0.56, cam.sun_color.rgb * 0.76, 0.22) * max(cam.sky_color.w, 0.26);
        let refl_spark = smoothstep(0.68, 0.92, w1 * 0.55 + w2 * 0.45);
        out.albedo = mix(base_alb * 0.52, sky_refl, clamp(fres * 0.32 + 0.06, 0.0, 0.48));
        out.extra_spec = sky_refl * (0.10 + fres * 0.36) + cam.sun_color.rgb * refl_spark * 0.20;
        out.rough = 0.07;
        out.clearcoat = 1.0;
        out.ssr_mask = 0.96;
    } else if sid == 7 {
        // 7: ADVANCED CLOTH / KNIT HOODIE (Micro-weave normal + Charlie Velvet Sheen!)
        let p = uv * 11.0;
        let wx = cos(p.x * 6.0) * sin(p.y * 6.0) * 0.16;
        let wy = sin(p.x * 6.0) * cos(p.y * 6.0) * 0.16;
        let weave = sin(p.x * 6.0) * sin(p.y * 6.0) * 0.036 + (vnoise2(uv * 3.8) - 0.5) * 0.065;
        let graze = safe_pow(clamp(1.0 - dot(base_n, v), 0.0, 1.0), 2.6);
        out.albedo = base_alb * (0.98 + weave);
        out.normal = normalize(tf * vec3<f32>(wx, wy, 1.0));
        out.extra_spec = mix(base_alb, vec3<f32>(1.0), 0.25) * graze * 0.14;
        out.rough = clamp(base_rough, 0.62, 0.88);
        out.wrap_rgb = vec3<f32>(0.24);
        out.cloth_sheen = 0.85;
    } else if sid == 8 {
        // 8: STYLIZED DUAL-LOBE ANISOTROPIC ANIME HAIR (Preserves painted UV strand textures + silk sheen!)
        let huv = select(uv, mesh_uv, has_tex > 0.5);
        let freq_x = select(18.0, 42.0, has_tex > 0.5);
        let freq_y = select(3.0, 2.0, has_tex > 0.5);
        let strand = (vnoise2(vec2<f32>(huv.x * freq_x, huv.y * freq_y)) - 0.5) * select(0.08, 0.03, has_tex > 0.5);
        let sx = (vnoise2(vec2<f32>(huv.x * freq_x + 0.2, huv.y * freq_y)) - vnoise2(vec2<f32>(huv.x * freq_x - 0.2, huv.y * freq_y))) * select(0.45, 0.28, has_tex > 0.5);
        let n_hair = normalize(tf * vec3<f32>(sx, 0.0, 1.0));
        let h_dir = safe_norm(v + safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, 0.0, 1.0)), n_hair);
        let lobe1 = safe_pow(max(1.0 - abs(dot(n_hair, h_dir) - 0.78) * 4.4, 0.0), 3.2);
        let lobe2 = safe_pow(max(1.0 - abs(dot(n_hair, h_dir) - 0.62) * 3.4, 0.0), 2.5);
        out.albedo = base_alb * (0.98 + strand);
        out.normal = n_hair;
        out.extra_spec = vec3<f32>(1.0, 0.98, 0.96) * lobe1 * 0.14 + base_alb * lobe2 * 0.16;
        out.rough = select(0.54, 0.42, has_tex > 0.5);
        out.wrap_rgb = vec3<f32>(0.24);
    } else if sid == 9 {
        // 9: SUBSURFACE PIXAR CHARACTER SKIN (Channel-separated warm rosy RGB wrap scatter!)
        let is_silver = clamp((base_alb.b - base_alb.r) * 4.0 + 0.25, 0.0, 1.0);
        let sss_wrap = mix(vec3<f32>(0.42, 0.26, 0.18), vec3<f32>(0.28, 0.30, 0.34), is_silver);
        let sss_rim = mix(vec3<f32>(1.0, 0.84, 0.78), vec3<f32>(0.95, 0.98, 1.04), is_silver);
        out.albedo = base_alb;
        out.extra_spec = sss_rim * safe_pow(clamp(1.0 - dot(base_n, v), 0.0, 1.0), 2.8) * 0.11;
        out.rough = 0.54;
        out.wrap_rgb = sss_wrap;
    } else if sid == 10 {
        // 10: SPARKLING WINTER SNOW
        let n0 = fbm2(wp.xy * 1.4);
        let nx = fbm2(wp.xy * 1.4 + vec2<f32>(0.12, 0.0));
        let ny = fbm2(wp.xy * 1.4 + vec2<f32>(0.0, 0.12));
        let glint_h = hash21(floor(wp.xy * 26.0 + vec2<f32>(floor(t_sec * 3.0) * 0.1)));
        let glint = smoothstep(0.984, 1.0, glint_h) * 0.90;
        out.albedo = base_alb * mix(vec3<f32>(0.88, 0.93, 1.06), vec3<f32>(1.04, 1.03, 1.02), n0);
        out.normal = normalize(tf * vec3<f32>((n0 - nx) * 0.78, (n0 - ny) * 0.78, 1.0));
        out.extra_spec = vec3<f32>(0.86, 0.94, 1.08) * glint;
        out.rough = 0.42;
        out.wrap_rgb = vec3<f32>(0.28, 0.30, 0.36);
    } else if sid == 11 {
        // 11: LUSH LAYERED PINE FOLIAGE
        let n0 = fbm2(uv * 3.2);
        let nx = fbm2(uv * 3.2 + vec2<f32>(0.1, 0.0));
        let ny = fbm2(uv * 3.2 + vec2<f32>(0.0, 0.1));
        out.albedo = base_alb * (0.76 + n0 * 0.44);
        out.normal = normalize(tf * vec3<f32>((n0 - nx) * 1.65, (n0 - ny) * 1.65, 1.0));
        out.rough = 0.72;
        out.wrap_rgb = vec3<f32>(0.24, 0.32, 0.20);
    } else if sid == 12 {
        // 12: ANIMATED FLICKERING FIRE
        let p = vec2<f32>(wp.x * 3.2, wp.z * 2.4 - t_sec * 4.5);
        let f = fbm2(p);
        out.albedo = mix(base_alb * 0.8, vec3<f32>(1.0, 0.85, 0.35), f);
        out.extra_spec = out.albedo * (1.2 + f * 1.6);
    } else if sid == 13 {
        // 13: REFLECTIVE GLASS / CRYSTAL (Full SSR + Clearcoat!)
        out.rough = 0.06;
        out.clearcoat = 1.0;
        out.ssr_mask = 0.92;
    } else if sid == 14 {
        // 14: SUNLIT ANIME ARCHITECTURAL CERAMIC FLOOR TILES (Crisp Hairline Grout + Subtle Sheen/SSR!)
        let p = wp.xy * scale;
        let cell = floor(p);
        let f = fract(p);
        let d_edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
        let seam = smoothstep(0.008, 0.022, d_edge);
        let tile_var = 0.965 + 0.055 * hash21(cell);
        let micro = (vnoise2(p * 4.5) - 0.5) * 0.025;
        let grout = base_alb * vec3<f32>(0.68, 0.64, 0.52);
        out.albedo = mix(grout, base_alb * tile_var + vec3<f32>(micro), seam);
        out.rough = mix(0.78, clamp(base_rough, 0.24, 0.42), seam);
        out.clearcoat = max(base_cc, 0.30 * seam);
        out.ssr_mask = 0.24 * seam;
    } else if base_cc > 0.3 || base_rough < 0.25 {
        out.ssr_mask = clamp((0.35 - base_rough) * 2.0 + base_cc * 0.35, 0.0, 0.65);
    }
    return out;
}

@fragment
fn fs_main(in: MainOut) -> MainFragOut {
    var albedo = draw_u.base_color.rgb;
    var alpha = draw_u.base_color.a;
    if draw_u.pbr.z > 0.5 {
        let t = textureSample(albedo_tex, albedo_sampler, in.uv);
        albedo = albedo * t.rgb;
        alpha = alpha * t.a;
    }
    if draw_u.pbr.w > 0.5 {
        if alpha < 0.04 {
            discard;
        }
    }

    let raw_n = safe_norm(in.world_normal, vec3<f32>(0.0, 0.0, 1.0));
    let to_eye = cam.eye_pos.xyz - in.world_pos;
    let cam_dist = length(to_eye);
    let v = to_eye / max(cam_dist, 0.0001);
    let metallic = clamp(draw_u.pbr.y, 0.0, 1.0);
    let sid = i32(draw_u.surface_fx.x + 0.5);

    var n = raw_n;
    var rough = clamp(draw_u.pbr.x, 0.06, 0.98);
    var extra_spec = vec3<f32>(0.0);
    var wrap_rgb = vec3<f32>(0.18);
    var clearcoat = draw_u.surface_fx.w;
    var cloth_sheen = 0.0;
    var ssr_mask = clamp(metallic * (1.0 - rough) * 0.85, 0.0, 0.9);

    if draw_u.pbr.w < 0.5 && draw_u.emissive.w < 0.5 {
        let se = eval_surface(
            albedo,
            raw_n,
            rough,
            clearcoat,
            in.world_pos,
            in.uv,
            draw_u.pbr.z,
            v,
            sid,
            max(draw_u.surface_fx.y, 0.25),
            draw_u.surface_fx.z,
            cam.eye_pos.w,
        );
        albedo = se.albedo;
        n = se.normal;
        rough = se.rough;
        extra_spec = se.extra_spec;
        wrap_rgb = se.wrap_rgb;
        clearcoat = se.clearcoat;
        cloth_sheen = se.cloth_sheen;
        ssr_mask = max(ssr_mask, se.ssr_mask);
    }

    let f0 = mix(vec3<f32>(0.032), albedo, metallic);
    let contact_ao = compute_contact_ao(in.world_pos, raw_n);
    var color = vec3<f32>(0.0);

    // 1. Primary Key Sun/Moon Light with 4096x4096 PCSS Soft Shadows!
    if cam.sun_dir.w > 0.001 {
        let l_sun = normalize(cam.sun_dir.xyz);
        let sh = sample_shadow_pcss(in.shadow_coord, in.clip_pos.xy) * mix(0.42, 1.0, contact_ao);
        let sh_lit = mix(0.14, 1.0, sh);
        color = color + pbr_direct_v38(
            n, v, l_sun, cam.sun_color.rgb * cam.sun_dir.w, albedo, rough, metallic, f0, wrap_rgb, clearcoat, cloth_sheen
        ) * sh_lit;
    }

    // 2. Dynamic Stage + GI Bounce + Glowing Chest-Star Point Lights (up to 32!)
    let count = i32(cam.sun_color.w + 0.5);
    for (var i = 0; i < count; i = i + 1) {
        let pl = lights_buf.lights[i];
        let to_l = pl.pos_radius.xyz - in.world_pos;
        let dist2 = dot(to_l, to_l);
        let dist = sqrt(max(dist2, 0.0001));
        let radius = max(pl.pos_radius.w, 1.0);
        if dist < radius * 2.5 {
            let l_dir = to_l / dist;
            let atten = 1.0 / (1.0 + 0.14 * dist2);
            let win = clamp(1.0 - safe_pow(dist / (radius * 2.5), 2.8), 0.0, 1.0);
            let rad = pl.color_energy.rgb * pl.color_energy.w * atten * win;
            color = color + pbr_direct_v38(n, v, l_dir, rad, albedo, rough, metallic, f0, wrap_rgb, clearcoat, cloth_sheen);
        }
    }

    // 3. 6-Axis Directional Indirect Irradiance Probe (Sky Zenith + Warm Sun-Side Bounce + Cool Shadow Fill + Ground Bounce!)
    let hemi = n.z * 0.5 + 0.5;
    let sun_side = clamp(dot(n.xy, normalize(cam.sun_dir.xy + vec2<f32>(0.0001))) * 0.5 + 0.5, 0.0, 1.0);
    let side_gi = mix(cam.sky_color.rgb * vec3<f32>(0.85, 0.82, 1.15), cam.sun_color.rgb * vec3<f32>(1.08, 0.95, 0.85), sun_side);
    let base_irr = mix(cam.ground_color.rgb, cam.sky_color.rgb, hemi);
    let ambient_light = mix(base_irr, side_gi, 0.28 * (1.0 - abs(n.z))) * cam.sky_color.w;
    let floor_ao = clamp(0.72 + 0.28 * clamp(in.world_pos.z * 0.85, 0.0, 1.0), 0.72, 1.0);
    let ambient = albedo * ambient_light * (1.0 - metallic * 0.52) * floor_ao * contact_ao;

    // Creamy twilight rim highlight separating character silhouettes cleanly
    let rim = safe_pow(clamp(1.0 - dot(n, v), 0.0, 1.0), 3.0) * 0.15;
    let rim_tint = mix(cam.sky_color.rgb * 1.05, cam.sun_color.rgb * 1.05, 0.40);
    let rim_col = rim_tint * max(cam.sky_color.w, 0.25) * rim * (1.0 - rough * 0.45);

    color = color + ambient + rim_col + extra_spec + draw_u.emissive.rgb;

    // 4. Layered Atmospheric Twilight Distance Mist
    if cam.fog_params.z > 0.001 && draw_u.emissive.w < 0.75 {
        let d_over = max(cam_dist - cam.fog_params.x, 0.0);
        let h_atten = exp(-max(in.world_pos.z - 0.5, 0.0) * 0.032);
        let fog_f = clamp((1.0 - exp(-d_over * cam.fog_params.y)) * h_atten, 0.0, cam.fog_params.z);
        let fog_col = mix(cam.sky_color.rgb * 1.06, cam.sun_color.rgb * 1.04, 0.36) * max(cam.sky_color.w, 0.28);
        color = mix(color, fog_col, fog_f);
    }

    let out_a = select(clamp(cam_dist, 0.15, 80.0), alpha, draw_u.pbr.w > 0.5);
    let surf_class = select(select(1.0, 2.0, ssr_mask > 0.35), 0.0, draw_u.emissive.w > 0.65);

    var out: MainFragOut;
    out.hdr = vec4<f32>(finite_rgb(color), out_a);
    out.gbuf = vec4<f32>(oct_encode(n), ssr_mask, surf_class);
    return out;
}

// =============================================================================
// V38 POST-PROCESSING PIPELINE (Group 0 = frame_bg, Group 1 = post_bg)
// =============================================================================

struct PostParams {
    dir_and_thresh: vec4<f32>, // xy = inv_res or step, z = focus_dist or thresh, w = dof_str or bloom_weight
    tone: vec4<f32>,           // x = exp_mult or weight, y = ssao/gi_str, z = vignette, w = misc
};

@group(1) @binding(0) var post_tex0: texture_2d<f32>;
@group(1) @binding(1) var post_tex1: texture_2d<f32>;
@group(1) @binding(2) var post_tex2: texture_2d<f32>;
@group(1) @binding(3) var post_tex3: texture_2d<f32>;
@group(1) @binding(4) var post_sampler: sampler;
@group(1) @binding(5) var<uniform> post_u: PostParams;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(2.0, 0.0),
    );
    var out: FullscreenOut;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = uv[idx];
    return out;
}

@fragment
fn fs_accum(in: FullscreenOut) -> @location(0) vec4<f32> {
    return textureSample(post_tex0, post_sampler, in.uv) * post_u.tone.x;
}

// =============================================================================
// PASS 4: HALF-RES GPU SSGI (Color-Bleeding Bounce) + HORIZON HBAO +
//         SCREEN-SPACE RAYMARCHED MICRO-CONTACT SHADOWS!
// Inputs: post_tex0 = hdr_accum (rgb + linear depth), post_tex1 = gbuf_center
// Output: rgb = indirect SSGI bounce light, a = combined (HBAO * contact_shadow)
// =============================================================================

@fragment
fn fs_ssgi_contact(in: FullscreenOut) -> @location(0) vec4<f32> {
    let inv_res = post_u.dir_and_thresh.xy;
    let c0 = textureSample(post_tex0, post_sampler, in.uv);
    let g0 = textureSample(post_tex1, post_sampler, in.uv);
    let d0 = clamp(c0.a, 0.15, 80.0);

    // Sky or emissive light sources need no occlusion or GI bounce
    if d0 > 38.0 || g0.a < 0.25 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let n0 = oct_decode(g0.rg);
    let p0 = reconstruct_world(in.uv, d0);
    let phi = ign(in.pos.xy) * 6.2831853;

    // 1) 12-Tap Normal-Aligned Horizon SSAO (HBAO) + Real SSGI Color Bounce!
    let rad_px = clamp(4.8 / max(d0, 1.1), 0.35, 1.35) * 28.0;
    var occ = 0.0;
    var gi_acc = vec3<f32>(0.0);
    let gi_enabled = cam.v38_flags.x;

    for (var i = 0; i < 12; i = i + 1) {
        let fi = (f32(i) + 0.5) / 12.0;
        let ang = phi + f32(i) * 2.3999632;
        let r = sqrt(fi) * rad_px;
        let suv = clamp(in.uv + vec2<f32>(cos(ang), sin(ang)) * r * inv_res, vec2<f32>(0.002), vec2<f32>(0.998));

        let cn = textureSample(post_tex0, post_sampler, suv);
        let gn = textureSample(post_tex1, post_sampler, suv);
        let dn = clamp(cn.a, 0.15, 80.0);
        if dn > 38.0 {
            continue;
        }
        let pn = reconstruct_world(suv, dn);
        let diff = pn - p0;
        let dist = length(diff);
        if dist < 0.03 || dist > 2.4 {
            continue;
        }
        let dir = diff / dist;
        let cos_r = dot(n0, dir);
        if cos_r > 0.08 {
            let falloff = 1.0 - smoothstep(0.15, 2.2, dist);
            // Geometric horizon occlusion (crevices, eaves, bangs, neck, shoes!)
            if dist < 1.15 {
                occ = occ + cos_r * (1.0 - smoothstep(0.08, 1.15, dist));
            }
            // Real Color-Bleeding Indirect Bounce (clamped to prevent fireflies)
            if gi_enabled > 0.01 {
                let nn = oct_decode(gn.rg);
                let emitter_face = select(max(dot(nn, -dir), 0.15), 1.0, gn.a < 0.25);
                let bounce_col = min(cn.rgb, vec3<f32>(3.2));
                gi_acc = gi_acc + bounce_col * cos_r * emitter_face * falloff;
            }
        }
    }

    let hbao = 1.0 - clamp((occ / 12.0) * 2.05, 0.0, 0.54);
    let ssgi = (gi_acc / 12.0) * 0.38 * gi_enabled;

    // 2) 8-Step Screen-Space Raymarched Micro-Contact Shadow toward Sun!
    var contact_vis = 1.0;
    if cam.sun_dir.w > 0.15 && d0 < 18.0 {
        let l_sun = normalize(cam.sun_dir.xyz);
        if dot(n0, l_sun) > 0.05 {
            let jitter = ign(in.pos.xy + vec2<f32>(17.3, 9.1));
            for (var s = 0; s < 8; s = s + 1) {
                let step_d = (f32(s) + 0.35 + jitter * 0.5) * 0.058;
                let ray_p = p0 + n0 * 0.02 + l_sun * step_d;
                let clip = cam.view_proj * vec4<f32>(ray_p, 1.0);
                if clip.w <= 0.05 {
                    break;
                }
                let ruv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                if ruv.x < 0.005 || ruv.x > 0.995 || ruv.y < 0.005 || ruv.y > 0.995 {
                    break;
                }
                let ray_dist = length(ray_p - cam.eye_pos.xyz);
                let scene_d = textureSample(post_tex0, post_sampler, ruv).a;
                let delta = ray_dist - scene_d;
                if delta > 0.018 && delta < 0.24 {
                    contact_vis = min(contact_vis, 0.52);
                    break;
                }
            }
        }
    }

    return vec4<f32>(finite_rgb(ssgi), clamp(hbao * contact_vis, 0.42, 1.0));
}

// Joint Depth+Normal-Aware Bilateral Filter (silky noise-free SSGI & HBAO with crisp edges!)
@fragment
fn fs_bilateral_gi(in: FullscreenOut) -> @location(0) vec4<f32> {
    let step_uv = post_u.dir_and_thresh.xy;
    let c0 = textureSample(post_tex0, post_sampler, in.uv);
    let d0 = textureSample(post_tex1, post_sampler, in.uv).a;
    var acc = c0 * 0.28;
    var wsum = 0.28;

    let offs = array<f32, 4>(-2.0, -1.0, 1.0, 2.0);
    let gw = array<f32, 4>(0.12, 0.24, 0.24, 0.12);
    for (var i = 0; i < 4; i = i + 1) {
        let suv = clamp(in.uv + step_uv * offs[i], vec2<f32>(0.002), vec2<f32>(0.998));
        let cn = textureSample(post_tex0, post_sampler, suv);
        let dn = textureSample(post_tex1, post_sampler, suv).a;
        let dw = exp(-abs(d0 - dn) * 2.4);
        let w = gw[i] * dw;
        acc = acc + cn * w;
        wsum = wsum + w;
    }
    return acc / max(wsum, 0.0001);
}

// =============================================================================
// PASS 5: HALF-RES GPU VOLUMETRIC GOD RAYS + ANALYTIC LANTERN HALOS + MIST!
// Inputs: post_tex0 = hdr_accum (linear depth in .a)
// Output: rgb = additive volumetric in-scattered light
// =============================================================================

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

@fragment
fn fs_volumetric(in: FullscreenOut) -> @location(0) vec4<f32> {
    let vol_str = cam.v38_flags.y;
    if vol_str <= 0.01 {
        return vec4<f32>(0.0);
    }

    let d_scene = clamp(textureSample(post_tex0, post_sampler, in.uv).a, 0.2, 32.0);
    let max_d = min(d_scene, 24.0);
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let wp_far = cam.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ray_dir = normalize((wp_far.xyz / max(abs(wp_far.w), 0.0001)) - cam.eye_pos.xyz);

    let jitter = ign(in.pos.xy + vec2<f32>(3.7, 19.3));
    let sun_l = normalize(cam.sun_dir.xyz);
    let phase = hg_phase(dot(ray_dir, sun_l), 0.58);
    let steps = 16;
    let step_len = max_d / f32(steps);

    var sun_scatter = vec3<f32>(0.0);
    var point_scatter = vec3<f32>(0.0);
    let l_count = min(i32(cam.sun_color.w + 0.5), 14); // top stage lamps + hero star lights!

    for (var s = 0; s < steps; s = s + 1) {
        let t = (f32(s) + jitter) * step_len;
        let p = cam.eye_pos.xyz + ray_dir * t;
        // Height-layered valley mist density (richer near street/river, airy overhead!)
        let density = 0.022 * exp(-max(p.z - 0.8, 0.0) * 0.15) + 0.006;

        // 1) Shadow-Map-Occluded Directional Sun/Moon Volumetric God Rays!
        if cam.sun_dir.w > 0.25 {
            let sp = cam.light_view_proj * vec4<f32>(p, 1.0);
            let proj = sp.xyz / max(sp.w, 0.0001);
            let suv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
            var lit = 1.0;
            if suv.x > 0.01 && suv.x < 0.99 && suv.y > 0.01 && suv.y < 0.99 && proj.z > 0.0 && proj.z < 1.0 {
                lit = textureSampleCompare(shadow_tex, shadow_sampler, suv, proj.z - 0.002);
            }
            sun_scatter = sun_scatter + cam.sun_color.rgb * (cam.sun_dir.w * lit * phase * density * step_len);
        }

        // 2) Local 3D Volumetric Mie Halos around Lamps, Lanterns, Oven & Glowing Stars!
        for (var i = 0; i < l_count; i = i + 1) {
            let pl = lights_buf.lights[i];
            let to_l = pl.pos_radius.xyz - p;
            let dist2 = dot(to_l, to_l);
            let rad = max(pl.pos_radius.w, 1.5);
            if dist2 < rad * rad * 1.4 {
                let att = 1.0 / (1.0 + 0.55 * dist2);
                point_scatter = point_scatter + pl.color_energy.rgb * (pl.color_energy.w * att * density * step_len * 0.36);
            }
        }
    }

    let total_vol = min((sun_scatter * 0.72 + point_scatter * 0.64) * vol_str, vec3<f32>(0.42));
    return vec4<f32>(total_vol, 1.0);
}

// =============================================================================
// PASS 6: FULL-RES GPU SCREEN-SPACE REFLECTIONS (SSR) + GI/AO/VOLUMETRIC COMPOSITE!
// Inputs:
//   post_tex0 = hdr_accum (rgb + linear depth)
//   post_tex1 = gbuf_center (oct normal .rg, ssr_mask .b, surf_class .a)
//   post_tex2 = gi_a (SSGI bounce .rgb, HBAO*ContactShadow .a)
//   post_tex3 = vol_a (Volumetric God Rays + Lantern Halos .rgb)
// Output: hdr_lit (full-res composited linear HDR + linear depth in .a!)
// =============================================================================

@fragment
fn fs_lighting_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c0 = textureSample(post_tex0, post_sampler, in.uv);
    let g0 = textureSample(post_tex1, post_sampler, in.uv);
    let gi = textureSample(post_tex2, post_sampler, in.uv);
    let vol = textureSample(post_tex3, post_sampler, in.uv).rgb;
    let d0 = clamp(c0.a, 0.15, 80.0);

    var col = c0.rgb;

    // 1) Apply Horizon HBAO + Micro-Contact Shadows (adaptive twilight-lavender vs clean anime daylight!) + SSGI!
    if d0 < 38.0 && g0.a >= 0.25 {
        let daylight = smoothstep(0.60, 0.85, cam.sky_color.b) * smoothstep(1.50, 1.90, cam.sun_dir.w);
        let shadow_tint = mix(vec3<f32>(0.54, 0.48, 0.76), vec3<f32>(0.76, 0.78, 0.86), daylight);
        let ao_tint = mix(shadow_tint, vec3<f32>(1.0), gi.a);
        col = col * ao_tint + gi.rgb;
    }

    // 2) Real GPU 20-Step Hierarchical Screen-Space Reflections (Wet Cobbles, Water, Glass, Brass!)
    let ssr_str = cam.v38_flags.z;
    let refl_mask = g0.b;
    if ssr_str > 0.01 && refl_mask > 0.12 && d0 < 28.0 && g0.a >= 0.25 {
        let n0 = oct_decode(g0.rg);
        let p0 = reconstruct_world(in.uv, d0);
        let v = normalize(cam.eye_pos.xyz - p0);
        let refl_dir = reflect(-v, n0);

        if refl_dir.z > -0.25 {
            let jitter = ign(in.pos.xy + vec2<f32>(29.1, 7.3));
            var hit = false;
            var hit_uv = vec2<f32>(0.0);
            var prev_t = 0.08;
            var cur_t = 0.12;

            for (var step_i = 0; step_i < 20; step_i = step_i + 1) {
                let frac = (f32(step_i) + 0.35 + jitter * 0.5) / 20.0;
                cur_t = 0.12 + frac * frac * 11.5;
                let rp = p0 + n0 * 0.03 + refl_dir * cur_t;
                let clip = cam.view_proj * vec4<f32>(rp, 1.0);
                if clip.w <= 0.05 {
                    break;
                }
                let ruv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                if ruv.x < 0.01 || ruv.x > 0.99 || ruv.y < 0.01 || ruv.y > 0.99 {
                    break;
                }
                let r_dist = length(rp - cam.eye_pos.xyz);
                let s_dist = textureSample(post_tex0, post_sampler, ruv).a;
                let dz = r_dist - s_dist;
                if dz > 0.03 && dz < (0.45 + cur_t * 0.12) && s_dist < 42.0 {
                    // 4-step binary refinement for crisp mirror reflections!
                    var lo = prev_t;
                    var hi = cur_t;
                    var best_uv = ruv;
                    for (var b = 0; b < 4; b = b + 1) {
                        let mid = 0.5 * (lo + hi);
                        let mp = p0 + n0 * 0.03 + refl_dir * mid;
                        let mc = cam.view_proj * vec4<f32>(mp, 1.0);
                        if mc.w <= 0.05 {
                            break;
                        }
                        let muv = vec2<f32>(mc.x / mc.w * 0.5 + 0.5, 0.5 - mc.y / mc.w * 0.5);
                        let md = length(mp - cam.eye_pos.xyz) - textureSample(post_tex0, post_sampler, clamp(muv, vec2<f32>(0.01), vec2<f32>(0.99))).a;
                        if md > 0.02 {
                            hi = mid;
                            best_uv = muv;
                        } else {
                            lo = mid;
                        }
                    }
                    hit = true;
                    hit_uv = best_uv;
                    break;
                }
                prev_t = cur_t;
            }

            if hit {
                let edge_x = min(hit_uv.x, 1.0 - hit_uv.x);
                let edge_y = min(hit_uv.y, 1.0 - hit_uv.y);
                let edge_fade = smoothstep(0.01, 0.14, min(edge_x, edge_y));
                let fres = 0.20 + 0.80 * safe_pow(clamp(1.0 - dot(n0, v), 0.0, 1.0), 3.4);
                // 3-tap silky vertical shimmer filter so river lantern reflections glow smoothly without dot noise!
                let step_y = vec2<f32>(0.0, post_u.dir_and_thresh.y * 2.4);
                let r0 = finite_rgb(textureSample(post_tex0, post_sampler, hit_uv).rgb);
                let r1 = finite_rgb(textureSample(post_tex0, post_sampler, clamp(hit_uv + step_y, vec2<f32>(0.005), vec2<f32>(0.995))).rgb);
                let r2 = finite_rgb(textureSample(post_tex0, post_sampler, clamp(hit_uv - step_y, vec2<f32>(0.005), vec2<f32>(0.995))).rgb);
                let refl_col = min(r0 * 0.50 + (r1 + r2) * 0.25, vec3<f32>(3.8));
                let blend = clamp(refl_mask * fres * edge_fade * 0.68 * ssr_str, 0.0, 0.76);
                col = mix(col, refl_col, blend);
            }
        }
    }

    // 3) Add Volumetric Sun God Rays & Local Lantern Scattering Halos!
    col = col + finite_rgb(vol);

    return vec4<f32>(finite_rgb(col), d0);
}

// =============================================================================
// PASS 7: TEMPORAL ANTI-ALIASING (TAA with Reprojection + YCoCg Variance Clip!)
// Inputs: post_tex0 = hdr_lit (current), post_tex1 = taa_history_prev
// =============================================================================

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let co = c.r - c.b;
    let t = c.b + co * 0.5;
    let cg = c.g - t;
    let y = t + cg * 0.5;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z * 0.5;
    let g = c.z + t;
    let b = t - c.y * 0.5;
    let r = b + c.y;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

@fragment
fn fs_taa(in: FullscreenOut) -> @location(0) vec4<f32> {
    let cur = textureSample(post_tex0, post_sampler, in.uv);
    let d0 = clamp(cur.a, 0.15, 80.0);
    let alpha_base = cam.v38_flags.w; // 1.0 on cut/first frame (reset), ~0.18 during continuous motion!
    if alpha_base >= 0.99 {
        return cur;
    }

    let inv_res = post_u.dir_and_thresh.xy;
    let wp = reconstruct_world(in.uv, d0);
    let prev_clip = cam.prev_view_proj * vec4<f32>(wp, 1.0);
    if prev_clip.w <= 0.05 {
        return cur;
    }
    let prev_uv = vec2<f32>(prev_clip.x / prev_clip.w * 0.5 + 0.5, 0.5 - prev_clip.y / prev_clip.w * 0.5);
    if prev_uv.x < 0.002 || prev_uv.x > 0.998 || prev_uv.y < 0.002 || prev_uv.y > 0.998 {
        return cur;
    }

    // 3x3 YCoCg Neighborhood Variance Clipping (Salvi/Karis commercial TAA anti-ghosting!)
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let suv = clamp(in.uv + vec2<f32>(f32(dx), f32(dy)) * inv_res, vec2<f32>(0.001), vec2<f32>(0.999));
            let ycc = rgb_to_ycocg(textureSample(post_tex0, post_sampler, suv).rgb);
            m1 = m1 + ycc;
            m2 = m2 + ycc * ycc;
        }
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let gamma = 1.25;
    let box_min = mean - sigma * gamma;
    let box_max = mean + sigma * gamma;

    let hist_raw = textureSample(post_tex1, post_sampler, prev_uv);
    let hist_clamped = ycocg_to_rgb(clamp(rgb_to_ycocg(hist_raw.rgb), box_min, box_max));

    // Increase current weight smoothly on fast screen velocity or depth disocclusion
    let vel_px = length((prev_uv - in.uv) / max(inv_res, vec2<f32>(0.0001)));
    let depth_diff = abs(d0 - hist_raw.a) / max(d0, 1.0);
    let blend = clamp(alpha_base + vel_px * 0.025 + smoothstep(0.08, 0.25, depth_diff) * 0.65, alpha_base, 0.92);

    return vec4<f32>(finite_rgb(mix(hist_clamped, cur.rgb, blend)), d0);
}

// =============================================================================
// PASS 8: CINEMATIC 12-TAP GOLDEN-ANGLE BOKEH DEPTH OF FIELD (DoF)
// =============================================================================

@fragment
fn fs_dof(in: FullscreenOut) -> @location(0) vec4<f32> {
    let inv_res = post_u.dir_and_thresh.xy;
    let focus_d = max(post_u.dir_and_thresh.z, 1.5);
    let dof_str = post_u.dir_and_thresh.w;

    let c0 = textureSample(post_tex0, post_sampler, in.uv);
    let d0 = clamp(c0.a, 0.2, 80.0);
    var col = c0.rgb;

    if dof_str > 0.01 {
        let dead_band = max(focus_d * 0.28, 1.00);
        let d_off = max(abs(d0 - focus_d) - dead_band, 0.0);
        let coc = clamp(d_off / max(focus_d * 1.48, 3.0), 0.0, 1.0) * dof_str;
        if coc > 0.025 {
            let max_r = coc * 8.2;
            let rot0 = ign(in.pos.xy + vec2<f32>(11.3, 27.1)) * 6.2831853;
            var acc_c = col;
            var acc_w = 1.0;
            for (var i = 0; i < 12; i = i + 1) {
                let fi = (f32(i) + 0.5) / 12.0;
                let ang = rot0 + f32(i) * 2.3999632;
                let r = sqrt(fi) * max_r;
                let off = vec2<f32>(cos(ang), sin(ang)) * r * inv_res;
                let sn = textureSample(post_tex0, post_sampler, clamp(in.uv + off, vec2<f32>(0.001), vec2<f32>(0.999)));
                let dn = clamp(sn.a, 0.2, 80.0);
                let cn = clamp(max(abs(dn - focus_d) - dead_band, 0.0) / max(focus_d * 1.48, 3.0), 0.0, 1.0);
                let depth_ok = select(smoothstep(0.10, 0.45, cn), 1.0, dn >= d0 - 0.55 || dn < focus_d - dead_band);
                let lum = dot(sn.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                let w = depth_ok * (1.0 + clamp(lum * 0.28, 0.0, 1.2));
                acc_c = acc_c + sn.rgb * w;
                acc_w = acc_w + w;
            }
            col = mix(col, acc_c / acc_w, smoothstep(0.025, 0.16, coc));
        }
    }

    return vec4<f32>(finite_rgb(col), d0);
}

// =============================================================================
// PASS 9: 3-TIER WIDE CREAMY BLOOM + ACES FILMIC TWILIGHT TONEMAP
// =============================================================================

@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = finite_rgb(textureSample(post_tex0, post_sampler, in.uv).rgb) * post_u.tone.x;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let thr = post_u.dir_and_thresh.z;
    let knee = thr * 0.45;
    let soft = clamp(lum - thr + knee, 0.0, 2.0 * knee);
    let contrib = max(lum - thr, (soft * soft) / max(4.0 * knee, 0.0001)) / max(lum, 0.0001);
    return vec4<f32>(c * clamp(contrib, 0.0, 1.5), 1.0);
}

@fragment
fn fs_bloom_blur(in: FullscreenOut) -> @location(0) vec4<f32> {
    let step_uv = post_u.dir_and_thresh.xy;
    var acc = textureSample(post_tex0, post_sampler, in.uv).rgb * 0.20236;
    let w = array<f32, 4>(0.179044, 0.124009, 0.067234, 0.028532);
    for (var i = 0; i < 4; i = i + 1) {
        let off = step_uv * f32(i + 1) * 1.65;
        acc = acc + textureSample(post_tex0, post_sampler, clamp(in.uv + off, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w[i];
        acc = acc + textureSample(post_tex0, post_sampler, clamp(in.uv - off, vec2<f32>(0.001), vec2<f32>(0.999))).rgb * w[i];
    }
    return vec4<f32>(acc, 1.0);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = finite_rgb(textureSample(post_tex0, post_sampler, in.uv).rgb) * post_u.tone.x;
    let bloom = finite_rgb(textureSample(post_tex1, post_sampler, in.uv).rgb) * post_u.dir_and_thresh.w;
    var mapped = aces_filmic(hdr + bloom);

    let luma = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sh_mask = safe_pow(clamp(1.0 - luma, 0.0, 1.0), 2.2);
    let hi_mask = safe_pow(clamp(luma, 0.0, 1.0), 1.6);
    // Adaptive cinema grade: lush lavender shadows at twilight, clean bright neutral-sky shadows in anime daylight!
    let daylight = smoothstep(0.60, 0.85, cam.sky_color.b) * smoothstep(1.50, 1.90, cam.sun_dir.w);
    let sh_tint = mix(vec3<f32>(0.012, 0.004, 0.034), vec3<f32>(0.003, 0.006, 0.014), daylight);
    mapped = mapped + sh_tint * sh_mask;
    mapped = mapped * mix(vec3<f32>(1.0), vec3<f32>(1.035, 1.010, 0.975), hi_mask);

    let lum2 = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3<f32>(lum2), mapped, 1.12), vec3<f32>(0.0), vec3<f32>(1.0));

    let vig_str = post_u.tone.z;
    if vig_str > 0.001 {
        let d = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.32, 1.12);
        let vig = 1.0 - clamp(dot(d, d) * vig_str, 0.0, 0.17);
        mapped = mapped * vig;
    }

    return vec4<f32>(mapped, 1.0);
}
