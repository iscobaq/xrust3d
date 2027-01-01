// =============================================================================
// xrust3d — Pure-Rust wgpu 3D PBR / glTF 2.0 Cinema Shader Suite
//
// Full GPU Graphics Pipeline:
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
    style: vec4<f32>,          // x = clear daytime sky, y = storm, z = clear air (1 - haze), w = cinema night (0..1)
    air: vec4<f32>,            // x = puffy clouds (0..1), y = height of the sea of clouds, z = there is a sea, w = height of the picture in pixels
    bank: vec4<f32>,           // wall of fog: x = y where it starts, y = height of its top, z = thickness (0 = none); w = soft light (0..1)
    rim_cfg: vec4<f32>,        // xyz = linear rim light tint, w = rim intensity (0 = off)
    polish: vec4<f32>,         // x = face_fill, y = cavity (bevel + crevice), z = ink_edge, w = bg_blur
    cutaway: vec4<f32>,        // xyz = clip-plane normal (kept half-space), w = world offset (len > 0.5 active)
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
    pbr: vec4<f32>,            // x = roughness, y = metallic, z = tex_mode (0..3), w = alpha_mode (0=opaque, 1=decal, 2=transparent)
    surface_fx: vec4<f32>,     // x = surface_id (0..14), y = detail_scale, z = wetness, w = clearcoat
    pbr2: vec4<f32>,           // x = use_normal_tex, y = normal_scale, z = use_orm_tex, w = alpha_cutoff
    look: vec4<f32>,           // x = realistic material (brings its own PBR maps), y = celestial body, z = share turned into crayon,
                               // w = share already drawn (crayon) or belongs to a character
    live0: vec4<f32>,          // face: box of one eye (centre, half size); else wind: push x, push y, fixed height, 1 / height
    live1: vec4<f32>,          // face: the other eye; else x = flutter, y = its phase
    live2: vec4<f32>,          // x = lids shut, yz = gaze, w = ink mode or 1 + jaw on a face
    mouth: vec4<f32>,          // centre, half width, rounding
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> lights_buf: LightsBuffer;
@group(0) @binding(2) var shadow_tex: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var<uniform> contacts_buf: ContactsBuffer;

// Light for large sets (shade.rs): street lamps and sun shadows beyond the sharp map.
struct Lamp {
    pos_range: vec4<f32>,
    color_energy: vec4<f32>,
    extra: vec4<f32>,          // x = shadow slot (-1 none), y = shadow strength, z = halo strength
};
struct WideBuffer {
    lamps: array<Lamp, 256>,
    cascades: array<mat4x4<f32>, 2>,
    info: vec4<f32>,           // x = lamp count, y = halo count, z = far sun shadows on
    texel: vec4<f32>,          // metres per texel of each cascade
};
@group(0) @binding(5) var<uniform> wide: WideBuffer;
@group(0) @binding(6) var far_shadow_tex: texture_depth_2d_array;
@group(0) @binding(7) var lamp_shadow_tex: texture_depth_cube_array;

// Shadow passes: the view being filled. x = 1 flattens what stands between the sun and the map.
struct ShadowView {
    view_proj: mat4x4<f32>,
    opts: vec4<f32>,
};
@group(0) @binding(8) var<uniform> shadow_view: ShadowView;

// Every object of the frame, and which of them each draw shows.
@group(1) @binding(0) var<storage, read> draws: array<DrawUniform>;
@group(1) @binding(1) var<storage, read> draw_ids: array<u32>;
var<private> draw_u: DrawUniform;
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var normal_tex: texture_2d<f32>;
@group(2) @binding(2) var orm_tex: texture_2d<f32>;
@group(2) @binding(3) var emissive_tex: texture_2d<f32>;
@group(2) @binding(4) var albedo_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) inst: u32,
};

struct ShadowOut {
    @builtin(position) pos: vec4<f32>,
};

// Paper giving way (objects.rs): curvature across and along, ripple, phase; waves per metre apart.
fn can_bend() -> bool {
    return dot(abs(draw_u.normal_mat[3].xyz), vec3<f32>(1.0)) > 0.0;
}

// The wind pushes the free end most; the end that is held does not move. Never for faces, which keep their eyes here.
fn blown(p: vec3<f32>) -> vec3<f32> {
    if draw_u.live0.w == 0.0 || (draw_u.pbr.w > 0.5 && draw_u.pbr.w < 1.5) {
        return p;
    }
    let h = clamp((p.z - draw_u.live0.z) * draw_u.live0.w, 0.0, 1.3);
    let wave = sin(draw_u.live1.y + p.x * 3.1 + p.y * 2.3 + p.z * 2.7) * draw_u.live1.x * h;
    let push = draw_u.live0.xy * h * h;
    // Leaning lowers the tip a little: it does not stretch.
    return p + vec3<f32>(push + vec2<f32>(wave, wave * 0.6), -dot(push, push) * abs(draw_u.live0.w) * 0.5 * sign(draw_u.live0.w));
}

fn arc(s: f32, k: f32) -> vec2<f32> {
    if abs(k) < 1e-3 {
        return vec2<f32>(s, 0.5 * k * s * s);
    }
    return vec2<f32>(sin(k * s) / k, (1.0 - cos(k * s)) / k);
}

fn bent(p: vec3<f32>) -> vec3<f32> {
    let b = draw_u.normal_mat[3];
    let x = arc(p.x, b.x);
    let y = arc(p.y, b.y);
    let w = draw_u.normal_mat[2].w;
    return vec3<f32>(x.x, y.x, p.z + x.y + y.y + b.z * sin(p.x * w + p.y * w * 0.6 + b.w));
}

fn shadow_pos(p: vec3<f32>) -> vec4<f32> {
    var q0 = p;
    if can_bend() {
        q0 = bent(p);
    }
    let world_p = vec4<f32>(blown((draw_u.model * vec4<f32>(q0, 1.0)).xyz), 1.0);
    var q = shadow_view.view_proj * world_p;
    if shadow_view.opts.x > 0.5 {
        q.z = max(q.z, 0.0);
    }
    return q;
}

@vertex
fn vs_shadow(v: VertexIn) -> ShadowOut {
    var out: ShadowOut;
    draw_u = draws[draw_ids[v.inst]];
    out.pos = shadow_pos(v.pos);
    return out;
}

struct ShadowAlphaOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) id: u32,
};

@vertex
fn vs_shadow_alpha(v: VertexIn) -> ShadowAlphaOut {
    var out: ShadowAlphaOut;
    out.id = draw_ids[v.inst];
    draw_u = draws[out.id];
    out.pos = shadow_pos(v.pos);
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_shadow_alpha(in: ShadowAlphaOut) {
    draw_u = draws[in.id];
    let a = textureSample(albedo_tex, albedo_sampler, in.uv).a;
    if a < draw_u.pbr2.w {
        discard;
    }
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

// Stones scattered on a plane: xy = slope of the dome, z = height (0 outside), w = which stone.
fn pebbles(p: vec2<f32>, share: f32) -> vec4<f32> {
    let n = floor(p);
    var best = vec4<f32>(0.0);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let c = n + vec2<f32>(f32(i), f32(j));
            let id = hash21(c + vec2<f32>(3.7, 9.1));
            if id > share { continue; }
            let r2 = hash22(c + vec2<f32>(11.3, 5.9));
            let rad = 0.14 + 0.30 * r2.x * r2.x;
            var d = p - c - vec2<f32>(0.2) - hash22(c) * 0.6;
            let a = r2.y * 6.283;
            d = vec2<f32>(d.x * cos(a) + d.y * sin(a), (d.y * cos(a) - d.x * sin(a)) * 1.45);
            // Rounded corners instead of a circle.
            let q = pow(pow(abs(d.x), 2.6) + pow(abs(d.y), 2.6), 1.0 / 2.6) / rad;
            let h = 1.0 - smoothstep(0.62, 1.0, q);
            if h > best.z {
                let slope = d / rad * (1.0 - h * 0.7);
                best = vec4<f32>(slope.x * cos(a) - slope.y * sin(a), slope.x * sin(a) + slope.y * cos(a), h, id / share);
            }
        }
    }
    return best;
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.zyx + 31.32));
    return fract((q.x + q.y) * q.z);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let lo = mix(mix(hash31(i), hash31(i + vec3<f32>(1.0, 0.0, 0.0)), u.x), mix(hash31(i + vec3<f32>(0.0, 1.0, 0.0)), hash31(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y);
    let hi = mix(mix(hash31(i + vec3<f32>(0.0, 0.0, 1.0)), hash31(i + vec3<f32>(1.0, 0.0, 1.0)), u.x), mix(hash31(i + vec3<f32>(0.0, 1.0, 1.0)), hash31(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y);
    return mix(lo, hi, u.z);
}

// Billows: round tops with creases between them.
fn billow(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.52;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v = v + a * (1.0 - abs(vnoise3(q) * 2.0 - 1.0));
        q = q * 2.17 + vec3<f32>(13.1, 7.7, 5.3);
        a = a * 0.47;
    }
    return v;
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

// Night sky of the `cinema` look: deep zenith, Milky Way, round stars and moonlit wisps.
fn cinema_sky(ray: vec3<f32>, elev: f32, t_sec: f32) -> vec3<f32> {
    // Hyperrealistic A24/IMAX midnight alpine sky: deep velvety obsidian zenith -> subtle misty indigo horizon + Milky Way + crisp jewel stars!
    let hor = exp(-max(elev, 0.0) * 8.2);
    let sky_base = mix(
        vec3<f32>(0.0005, 0.0012, 0.0038),
        cam.sky_color.rgb * vec3<f32>(0.55, 0.85, 1.45),
        hor,
    ) * max(cam.sky_color.w, 0.25);
    var col = sky_base;

    if ray.z > 0.015 {
        // Subtle diagonal Milky Way stardust band
        let sph_u = atan2(ray.y, ray.x) * 0.159155 + 0.5;
        let mw_band = exp(-abs(sin((sph_u * 2.0 + ray.z * 0.85 - 0.52) * PI)) * 5.0);
        let mw_tex = clamp(fbm2(vec2<f32>(sph_u * 14.0, ray.z * 8.0)) - 0.32, 0.0, 1.0);
        col = col + vec3<f32>(0.009, 0.018, 0.044) * mw_band * mw_tex * smoothstep(0.04, 0.26, ray.z);

        // Multi-scale crisp circular pinpoint stars (high-dynamic-range astronomical sparkle!)
        let sky_proj = ray.xy / (ray.z + 0.34);
        var star_col = vec3<f32>(0.0);
        for (var layer = 0; layer < 3; layer = layer + 1) {
            let scale = select(select(44.0, 84.0, layer == 1), 148.0, layer == 2);
            let p_s = sky_proj * scale + vec2<f32>(f32(layer) * 19.3, f32(layer) * 41.7);
            let cell = floor(p_s);
            let f = fract(p_s);
            let rnd = hash22(cell + vec2<f32>(f32(layer) * 7.1, 3.7));
            let prob = hash21(cell + vec2<f32>(13.9, f32(layer) * 29.3));
            let thr = select(select(0.942, 0.928, layer == 1), 0.916, layer == 2);
            if prob > thr {
                let center = vec2<f32>(0.22) + rnd * 0.56;
                let d_s = length(f - center);
                let r_s = select(select(0.115, 0.088, layer == 1), 0.068, layer == 2);
                let dot_m = smoothstep(r_s, 0.0, d_s);
                let mag = pow((prob - thr) / (1.0 - thr), 1.65) * select(4.8, 2.2, layer == 2) + 0.45;
                let tw = 0.85 + 0.15 * sin(t_sec * (1.8 + rnd.x * 2.5) + prob * 90.0);
                let tint = select(
                    select(vec3<f32>(0.72, 0.88, 1.0), vec3<f32>(1.0, 0.99, 0.96), rnd.y > 0.34),
                    vec3<f32>(1.0, 0.86, 0.64),
                    rnd.y > 0.80,
                );
                star_col = star_col + tint * dot_m * dot_m * mag * tw;
            }
        }
        col = col + star_col * smoothstep(0.03, 0.20, ray.z);

        // Drifting ethereal high-altitude moonlit night cirrus wisps catching pale silver lunar rim light!
        let c_uv = ray.xy / (ray.z + 0.28) * 1.15 + vec2<f32>(t_sec * 0.0085, -t_sec * 0.0025);
        let cn = fbm2(c_uv * 1.6) * 0.65 + fbm2(c_uv * 3.9 + vec2<f32>(5.1, -3.4)) * 0.35;
        let wisp = smoothstep(0.56, 0.84, cn) * smoothstep(0.05, 0.22, ray.z) * smoothstep(0.75, 0.24, ray.z);
        let s_dot_c = max(dot(ray, safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, -1.0, 0.4))), 0.0);
        let cloud_silver = mix(vec3<f32>(0.006, 0.012, 0.028), cam.sun_color.rgb * 0.14, safe_pow(s_dot_c, 4.5));
        col = mix(col, cloud_silver, wisp * 0.44);
    }

    // Soft ethereal atmospheric lunar corona right behind our 3D cratered Moon
    if cam.sun_dir.w > 0.05 {
        let s_dot = max(dot(ray, safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, 0.0, 1.0))), 0.0);
        let halo = safe_pow(s_dot, 8.0) * 0.032 + safe_pow(s_dot, 30.0) * 0.085;
        col = col + cam.sun_color.rgb * halo;
    }
    return finite_rgb(col);
}

// Clouds with volume: a layer of white cumulus overhead and, under the scene, a sea of them.
const CLOUD_LOW: f32 = 90.0;
const CLOUD_HIGH: f32 = 150.0;

fn cumulus(p: vec3<f32>, t_sec: f32) -> f32 {
    let h = (p.z - CLOUD_LOW) / (CLOUD_HIGH - CLOUD_LOW);
    if h <= 0.0 || h >= 1.0 { return 0.0; }
    let w = vec3<f32>(p.x + t_sec * 1.6, p.y, p.z);
    let where_ = vnoise2(w.xy * 0.0085 + vec2<f32>(3.1, 8.4)) * 0.7 + vnoise2(w.xy * 0.021) * 0.3;
    let cover = mix(0.78, 0.40, cam.air.x);
    // Flat base, tops that rise where the cloud is thick.
    let body = (where_ - cover) * 3.2 - h * 0.62 + smoothstep(0.0, 0.10, h) * 0.12 - 0.12;
    if body < -0.62 { return 0.0; }
    return clamp((body + (billow(w * 0.030) - 0.42) * 0.95) * 3.0, 0.0, 1.0);
}

// Union of balls resting on a plane: the round heads of a cloud seen from above or from the side.
fn balls(p: vec2<f32>) -> f32 {
    let n = floor(p);
    var h = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let c = n + vec2<f32>(f32(i), f32(j));
            let d = p - c - hash22(c);
            let r = 0.62 + 0.38 * hash21(c + 5.7);
            h = max(h, sqrt(max(r * r - dot(d, d), 0.0)));
        }
    }
    return h;
}

fn heads(p: vec2<f32>) -> f32 {
    return balls(p) * 0.62 + balls(p * 2.3 + 7.1) * 0.27 + balls(p * 5.1 + 3.3) * 0.11;
}

fn sea_height(p: vec2<f32>, t_sec: f32) -> f32 {
    let q = vec2<f32>(p.x + t_sec * 0.7, p.y);
    return vnoise2(q * 0.021) * 9.0 + heads(q * 0.062) * 11.0 - 14.0;
}

fn sky_clouds(sky: vec3<f32>, ray: vec3<f32>, t_sec: f32, px: vec2<f32>) -> vec3<f32> {
    let eye = cam.eye_pos.xyz;
    let sun = safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, -0.4, 0.9));
    let power = clamp(cam.sun_dir.w * 0.5, 0.0, 1.0);
    // Bright, but short of burning, so the relief is still seen.
    let lit = mix(cam.sky_color.rgb * 0.75, vec3<f32>(dot(cam.sun_color.rgb, vec3<f32>(0.33))) * 0.40 + cam.sun_color.rgb * 0.52, power);
    let shade = mix(cam.sky_color.rgb * 0.40, cam.sky_color.rgb * 0.74 + cam.sun_color.rgb * 0.05, power);
    var col = sky;
    if cam.air.x > 0.001 && ray.z > 0.03 && eye.z < CLOUD_LOW {
        let t0 = (CLOUD_LOW - eye.z) / ray.z;
        let t1 = min((CLOUD_HIGH - eye.z) / ray.z, t0 + 260.0);
        let step_len = (t1 - t0) / 30.0;
        var t = t0 + step_len * ign(px);
        var through = 1.0;
        var sum = vec3<f32>(0.0);
        for (var i = 0; i < 30 && through > 0.03; i = i + 1) {
            let p = eye + ray * t;
            let d = cumulus(p, t_sec);
            if d > 0.01 {
                let toward = cumulus(p + sun * 9.0, t_sec) * 0.65 + cumulus(p + sun * 22.0, t_sec) * 0.45;
                let light = exp(-toward * 1.5) * mix(0.72, 1.0, clamp((p.z - CLOUD_LOW) / 34.0, 0.0, 1.0));
                let a = 1.0 - exp(-d * step_len * 0.16);
                sum = sum + through * a * mix(shade, lit, light);
                through = through * (1.0 - a);
            }
            t = t + step_len;
        }
        // Far ones sink into the air of the horizon.
        let near = smoothstep(0.03, 0.16, ray.z);
        col = mix(col, sum + col * through, near);
    }
    if cam.air.z > 0.5 && eye.z > cam.air.y + 1.0 {
        let top = cam.air.y;
        let far_white = mix(shade, lit, 0.62);
        // The horizon of the sea is a bank of cloud, not a line.
        let az = atan2(ray.y, ray.x);
        for (var k = 0; k < 3; k = k + 1) {
            // Three rows of heads, each nearer one lower and brighter.
            let f = f32(k);
            let size = 9.0 + f * 1.5;
            let q = vec2<f32>(az * size + f * 7.7 + t_sec * 0.004, f * 5.3);
            let rise = 0.008 + 0.026 * vnoise2(vec2<f32>(az * 2.6 + f * 3.1, f));
            let crest = 0.030 - f * 0.022 + heads(q) * rise * 2.2;
            let body = smoothstep(crest, crest - 0.004, ray.z);
            if body <= 0.0 { continue; }
            // Relief of the row, lit from above and from the side of the sun.
            let w = vec2<f32>(q.x * 2.4, ray.z * size * 2.4 + f * 9.0);
            let g = vec2<f32>(heads(w - vec2<f32>(0.10, 0.0)) - heads(w + vec2<f32>(0.10, 0.0)), heads(w - vec2<f32>(0.0, 0.10)) - heads(w + vec2<f32>(0.0, 0.10))) * 2.4;
            let toward = select(-0.35, 0.35, sun.x * -sin(az) + sun.y * cos(az) > 0.0);
            let depth = clamp((crest - ray.z) / 0.085, 0.0, 1.0);
            let tone = clamp(0.62 + g.y * 0.42 + g.x * toward - depth * 0.42, 0.0, 1.0);
            col = mix(col, mix(mix(shade, lit, tone), cam.sky_color.rgb * 0.95, 0.34 - f * 0.12), body);
        }
        if ray.z < -0.012 {
            var t = (top + 3.0 - eye.z) / ray.z;
            let last = (top - 14.0 - eye.z) / ray.z;
            let step_len = (last - t) / 26.0;
            var p = eye + ray * t;
            for (var i = 0; i < 26; i = i + 1) {
                p = eye + ray * t;
                if p.z < top + sea_height(p.xy, t_sec) { break; }
                t = t + step_len;
            }
            var back = step_len * 0.5;
            t = t - back;
            for (var i = 0; i < 5; i = i + 1) {
                p = eye + ray * t;
                back = back * 0.5;
                t = t + select(back, -back, p.z < top + sea_height(p.xy, t_sec));
            }
            let e = 0.7 + t * 0.006;
            let h0 = sea_height(p.xy, t_sec);
            let n = normalize(vec3<f32>(h0 - sea_height(p.xy + vec2<f32>(e, 0.0), t_sec), h0 - sea_height(p.xy + vec2<f32>(0.0, e), t_sec), e * 1.5));
            let light = smoothstep(0.05, 1.0, dot(n, sun) * 0.62 + 0.38) * mix(0.12, 1.0, smoothstep(-9.0, 1.0, h0));
            let c = mix(shade, lit, light);
            col = mix(col, mix(c, far_white, 1.0 - exp(-t * 0.0022)), smoothstep(-0.012, -0.06, ray.z));
        }
    }
    return col;
}

// How thick the wall of fog is at a point: it leans forward and back in slow billows, and its top is ragged.
fn fog_wall_at(p: vec3<f32>) -> f32 {
    let t = cam.eye_pos.w;
    let big = vnoise3(vec3<f32>(p.x * 0.045 + t * 0.05, p.y * 0.05, p.z * 0.09 - t * 0.02));
    let small = vnoise3(vec3<f32>(p.x * 0.16 - t * 0.09, p.y * 0.15 + t * 0.04, p.z * 0.24));
    let lump = big * 0.68 + small * 0.32;
    let front = smoothstep(-9.0, 11.0, p.y - cam.bank.x + (lump - 0.5) * 26.0);
    let top = 1.0 - smoothstep(-5.0, 2.5, p.z - cam.bank.y - (lump - 0.5) * 11.0);
    return front * top * mix(0.35, 1.25, lump);
}

// Fog between the eye and `far_p`, walked in steps and lit by the sky from above and by the sun.
fn fog_wall(col: vec3<f32>, far_p: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    let eye = cam.eye_pos.xyz;
    let to = far_p - eye;
    let dist = length(to);
    let ray = to / max(dist, 0.001);
    let y0 = cam.bank.x - 23.0;
    let z1 = cam.bank.y + 9.0;
    var a = 0.0;
    var b = dist;
    if ray.y > 0.0001 { a = max(a, (y0 - eye.y) / ray.y); } else if ray.y < -0.0001 { b = min(b, (y0 - eye.y) / ray.y); } else if eye.y < y0 { return col; }
    if ray.z > 0.0001 { b = min(b, (z1 - eye.z) / ray.z); } else if ray.z < -0.0001 { a = max(a, (z1 - eye.z) / ray.z); } else if eye.z > z1 { return col; }
    if b <= a { return col; }
    // Beyond this much fog nothing is seen anyway.
    let reach = min(b - a, 95.0);
    let steps = 18;
    // A fixed ray offset keeps a stationary fog bank stable without frame blending.
    let jit = ign(px);
    let sun_l = safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let base = cam.sky_color.rgb * max(cam.sky_color.w, 0.25);
    let grey = vec3<f32>(dot(base, vec3<f32>(0.30, 0.52, 0.18)));
    let shade = mix(base, grey, 0.35) * 0.62;
    let lit = mix(base, grey, 0.55) * 1.30 + cam.sun_color.rgb * cam.sun_dir.w * 0.16;
    let through = cam.sun_color.rgb * cam.sun_dir.w * safe_pow(max(dot(ray, sun_l), 0.0), 14.0) * 0.42;
    var seen = 1.0;
    var light = vec3<f32>(0.0);
    var last = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
        // Short steps at first, long ones deep inside.
        let f = (f32(i) + jit) / f32(steps);
        let s = reach * f * f;
        let len = max(s - last, 0.0);
        last = s;
        let p = eye + ray * (a + s);
        let d = fog_wall_at(p);
        if d < 0.004 { continue; }
        let up = clamp(0.5 + (d - fog_wall_at(p + sun_l * 4.5 + vec3<f32>(0.0, 0.0, 2.0))) * 0.9, 0.0, 1.0);
        let high = smoothstep(cam.bank.y - 16.0, cam.bank.y + 2.0, p.z);
        let c = mix(shade, lit, clamp(up * 0.62 + high * 0.38, 0.0, 1.0)) + through;
        let keep = exp(-d * cam.bank.z * 0.20 * len);
        light = light + c * seen * (1.0 - keep);
        seen = seen * keep;
        if seen < 0.01 { break; }
    }
    if b - a > 95.0 && seen < 0.35 { light = light + shade * seen; seen = 0.0; }
    return col * seen + light;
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
    let day = cam.style.x > 0.5;
    if day {
        let blue = cam.sky_color.rgb;
        col = mix(blue * vec3<f32>(0.42, 0.62, 1.08), blue * vec3<f32>(0.92, 1.02, 1.12), h_mid);
        col = mix(col, mix(blue, vec3<f32>(1.0), 0.55 * (1.0 - cam.style.z * 0.75)), h_low * h_low);
    }

    // Layered sunlit twilight clouds
    if ray.z > 0.025 && cam.air.x < 0.001 {
        let cloud_uv = ray.xy / (ray.z + 0.22) * 1.35 + vec2<f32>(t_sec * 0.006, 0.0);
        let c1 = fbm2(cloud_uv * 1.8);
        let c2 = fbm2(cloud_uv * 3.8 + vec2<f32>(4.2, -2.8));
        let cloud = smoothstep(0.45, 0.78, c1 * 0.65 + c2 * 0.35) * smoothstep(0.025, 0.22, ray.z) * smoothstep(0.86, 0.34, ray.z);
        var cloud_lit = mix(cam.sky_color.rgb * 1.15, cam.sun_color.rgb * 1.42, h_low * 0.78 + 0.22);
        var cover = cloud * 0.42;
        if day {
            // In clear air the clouds take the colour of a night sky instead of glowing white.
            let night = 1.0 - smoothstep(0.50, 0.85, cam.sky_color.b);
            cloud_lit = mix(vec3<f32>(1.25), cam.sky_color.rgb * 1.7, cam.style.z * night);
            cover = cloud * 0.80;
        }
        col = mix(col, cloud_lit, cover);
    }

    // Storm: dark clouds wheeling around a point overhead.
    let storm = cam.style.y;
    if storm > 0.0 {
        let d = ray.xy / (max(ray.z, 0.0) + 0.24);
        let wind = 2.6 / (length(d) + 0.45) + t_sec * 0.35;
        let q = vec2<f32>(d.x * cos(wind) - d.y * sin(wind), d.x * sin(wind) + d.y * cos(wind));
        let n = fbm2(q * 1.5) * 0.62 + fbm2(q * 4.1 + vec2<f32>(3.1, 7.7)) * 0.38;
        var dark = cam.sky_color.rgb * mix(0.10, 1.25, smoothstep(0.26, 0.80, n));
        dark = mix(dark, cam.sky_color.rgb * vec3<f32>(1.25, 1.12, 1.05), h_low * h_low * 0.75);
        col = mix(col, dark, storm);
    }

    if ray.z > 0.14 && !day && storm < 0.5 {
        // Crisp twinkling stars in upper dusk dome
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

    var sky = finite_rgb(col * max(cam.sky_color.w, 0.20));
    let cinema = cam.style.w * (1.0 - clamp(storm * 2.0, 0.0, 1.0));
    if cinema > 0.0 {
        sky = mix(sky, cinema_sky(ray, elev, t_sec), cinema);
    }

    if cam.air.x > 0.001 || cam.air.z > 0.5 {
        sky = finite_rgb(sky_clouds(sky, ray, t_sec, in.pos.xy));
    }
    if cam.bank.z > 0.0 {
        sky = finite_rgb(fog_wall(sky, cam.eye_pos.xyz + ray * 900.0, in.pos.xy));
    }

    var out: MainFragOut;
    out.hdr = vec4<f32>(sky, 80.0);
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
    @location(4) object_pos: vec3<f32>,
    @location(5) @interpolate(flat) id: u32,
};

// Gusts that cross the lawn: the tip moves, the root stays.
fn blade_wind(p: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let t = cam.eye_pos.w;
    let gust = sin(p.x * 0.55 + p.y * 0.35 + t * 1.7) * 0.6 + sin(p.x * 2.1 - p.y * 1.3 + t * 3.1 + uv.x * 6.0) * 0.4;
    let bend = uv.y * uv.y * 0.035;
    return vec3<f32>(gust * bend, gust * bend * 0.4, 0.0);
}

// A drawing is redrawn eight times a second, never quite the same.
fn boil(p: vec3<f32>, size: f32, amount: f32) -> vec3<f32> {
    let t = floor(cam.eye_pos.w * 8.0) * 2.7;
    let q = p / max(size, 0.01);
    let x = sin(q.z * 7.0 + t) + 0.6 * sin(q.x * 15.0 - t * 1.7 + q.z * 5.0);
    let z = sin(q.x * 8.0 - t * 1.3) + 0.6 * sin(q.z * 17.0 + t * 2.1 + q.x * 4.0);
    return vec3<f32>(x, 0.0, z) * size * amount * 0.0045;
}

// Crayon over paper: how much of the paper a stroke leaves covered. `dark` = 0 (light tone) to 1.
fn hatch(px: vec2<f32>, dark: f32) -> f32 {
    let step_t = floor(cam.eye_pos.w * 8.0);
    let k = 1080.0 / max(cam.air.w, 1.0) * 1.7;
    let p = px * k + hash22(vec2<f32>(step_t, 3.0)) * 23.0;
    let bend = vnoise2(p * 0.012) * 26.0;
    let band = (p.x * 0.80 + p.y * 0.60 + bend) / 15.0;
    let id = floor(band);
    let across = abs(fract(band) - 0.5) * 2.0;
    let grain = vnoise2(p * 0.55) * 0.5 + vnoise2(p * 0.19 + vec2<f32>(id * 9.1, 0.0)) * 0.5;
    let first = smoothstep(1.16, 0.72, across + (grain - 0.5) * 0.8 - dark * 0.22);
    let cross_band = (p.x * 0.55 - p.y * 0.84 + bend) / 17.0;
    let second = smoothstep(1.1, 0.5, abs(fract(cross_band) - 0.5) * 2.0 + (grain - 0.5) * 0.9) * smoothstep(0.35, 0.85, dark);
    return clamp(max(max(first * 0.94, second), 0.30 + 0.25 * dark), 0.0, 1.0);
}

const PAPER: vec3<f32> = vec3<f32>(0.93, 0.905, 0.835);

// Colour that has to reach the screen as it is: undone by the exposure and kept out of the tone curve.
fn as_painted(c: vec3<f32>) -> vec3<f32> {
    return c / max(cam.ground_color.w, 0.001);
}

@vertex
fn vs_main(v: VertexIn) -> MainOut {
    var out: MainOut;
    out.id = draw_ids[v.inst];
    draw_u = draws[out.id];
    var world_p = draw_u.model * vec4<f32>(v.pos, 1.0);
    var facing = v.normal;
    if can_bend() {
        world_p = draw_u.model * vec4<f32>(bent(v.pos), 1.0);
        let b = draw_u.normal_mat[3];
        let w = draw_u.normal_mat[2].w;
        let wave = b.z * w * cos(v.pos.x * w + v.pos.y * w * 0.6 + b.w);
        let slope = vec2<f32>(tan(clamp(b.x * v.pos.x, -1.3, 1.3)) + wave, tan(clamp(b.y * v.pos.y, -1.3, 1.3)) + wave * 0.6);
        facing = normalize(v.normal - vec3<f32>(slope * v.normal.z, 0.0));
    }
    if abs(draw_u.surface_fx.x - 20.0) < 0.5 {
        world_p = world_p + vec4<f32>(blade_wind(world_p.xyz, v.uv), 0.0);
    }
    if draw_u.live0.w != 0.0 {
        world_p = vec4<f32>(blown(world_p.xyz), 1.0);
    }
    if draw_u.surface_fx.x > 21.5 && draw_u.surface_fx.x < 23.5 {
        world_p = draw_u.model * vec4<f32>(v.pos + boil(v.pos, draw_u.surface_fx.y, draw_u.surface_fx.z), 1.0);
    }
    let n = safe_norm((draw_u.normal_mat * vec4<f32>(facing, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));
    out.clip_pos = cam.view_proj * world_p;
    out.world_pos = world_p.xyz;
    out.object_pos = v.pos;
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
    let soft = cam.bank.w;
    let search_r = texel * mix(11.0, 20.0, soft);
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
    let filter_r = mix(texel * mix(1.4, 2.2, soft), texel * mix(13.5, 20.0, soft), clamp(penumbra_ratio * 14.0, 0.0, 1.0));

    // Step 3: 24-Tap IGN-Rotated Vogel Disk Hardware PCF!
    var vis_sum = 0.0;
    let taps = select(24, 56, soft > 0.0);
    for (var i = 0; i < taps; i = i + 1) {
        let off = vogel_disk(i, taps, phi + 1.13) * filter_r;
        vis_sum = vis_sum + textureSampleCompareLevel(shadow_tex, shadow_sampler, uv + off, receiver_z);
    }
    let vis = vis_sum / f32(taps);
    return mix(1.0, vis, cam.shadow_params.z);
}

fn cascade_shadow(c: i32, world_p: vec3<f32>, n: vec3<f32>, phi: f32) -> vec2<f32> {
    // x = light that gets through, y = 1 inside the map, fading at its border.
    let p = (wide.cascades[c] * vec4<f32>(world_p + (n * 1.7 + normalize(cam.sun_dir.xyz)) * wide.texel[c], 1.0)).xyz;
    let inside = 1.0 - smoothstep(0.86, 0.98, max(abs(p.x), abs(p.y)));
    if inside <= 0.0 || p.z >= 1.0 {
        return vec2<f32>(1.0, 0.0);
    }
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    // About 6 cm of softness, and never less than the texels need.
    let r = max(1.6 * cam.shadow_params.y, 0.06 * cam.shadow_params.y / wide.texel[c]);
    var sum = 0.0;
    for (var i = 0; i < 12; i = i + 1) {
        sum = sum + textureSampleCompareLevel(far_shadow_tex, shadow_sampler, uv + vogel_disk(i, 12, phi) * r, c, p.z);
    }
    return vec2<f32>(sum / 12.0, inside);
}

// Sun shadow of a large set: the sharp map near the subject, then wider and wider ones.
fn sun_shadow_wide(sharp: vec4<f32>, world_p: vec3<f32>, n: vec3<f32>, pixel_xy: vec2<f32>) -> f32 {
    let edge = max(max(abs(sharp.x), abs(sharp.y)), smoothstep(0.9, 1.0, sharp.z));
    let w = smoothstep(0.80, 0.96, edge);
    var vis = 1.0;
    if w < 1.0 {
        vis = sample_shadow_pcss(sharp, pixel_xy);
    }
    if w > 0.0 {
        let phi = ign(pixel_xy) * 6.2831853;
        let a = cascade_shadow(0, world_p, n, phi);
        var beyond = a.x;
        if a.y < 1.0 {
            let b = cascade_shadow(1, world_p, n, phi);
            beyond = mix(mix(1.0, b.x, b.y), a.x, a.y);
        }
        vis = mix(vis, mix(1.0, beyond, cam.shadow_params.z), w);
    }
    return vis;
}

const LAMP_NEAR: f32 = 0.1;

fn lamp_shadow(l: Lamp, world_p: vec3<f32>, n: vec3<f32>, pixel_xy: vec2<f32>) -> f32 {
    let d0 = distance(world_p, l.pos_range.xyz);
    let to = world_p + n * (0.012 + d0 * 0.005) - l.pos_range.xyz;
    let dist = length(to);
    let z = max(max(abs(to.x), max(abs(to.y), abs(to.z))) * 0.996 - 0.01, LAMP_NEAR);
    let depth = l.pos_range.w / (l.pos_range.w - LAMP_NEAR) * (1.0 - LAMP_NEAR / z);
    let dir = to / max(dist, 0.0001);
    let side = normalize(cross(dir, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.z) > 0.9)));
    let up = cross(dir, side);
    let phi = ign(pixel_xy) * 6.2831853;
    var sum = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let o = vogel_disk(i, 9, phi) * 0.011;
        sum = sum + textureSampleCompareLevel(lamp_shadow_tex, shadow_sampler, dir + side * o.x + up * o.y, i32(l.extra.x), depth);
    }
    return mix(1.0, sum / 9.0, l.extra.y);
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
                let radial = 1.0 - smoothstep(0.0, r, dxy);
                let h_fade = (1.0 - smoothstep(0.0, 0.65, abs(dz))) * smoothstep(-0.18, 0.0, dz) * smoothstep(0.35, 0.70, n.z);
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

// Per-pixel screen-space cotangent frame for exact OpenGL normal maps on static & skinned GLBs!
fn cotangent_frame(n: vec3<f32>, p: vec3<f32>, uv: vec2<f32>) -> mat3x3<f32> {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let max_l2 = max(dot(t, t), dot(b, b));
    if max_l2 < 1e-10 {
        return tangent_frame(n);
    }
    let invmax = inverseSqrt(max_l2);
    return mat3x3<f32>(t * invmax, b * invmax, n);
}

// Analytic physical sky-dome specular IBL for realistic reflections on water, wet bark, needles & metals!
fn eval_sky_ibl(r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let elev = clamp(r_dir.z, -0.2, 1.0);
    let hor = exp(-max(elev, 0.0) * 4.5);
    let sky_c = mix(cam.sky_color.rgb * 0.48, cam.sky_color.rgb * 1.45, hor);
    let gnd_c = cam.ground_color.rgb * 0.45;
    let env = mix(gnd_c, sky_c, smoothstep(-0.12, 0.14, elev)) * max(cam.sky_color.w, 0.25);
    let s_dir = safe_norm(cam.sun_dir.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let lobe_p = mix(96.0, 5.0, rough * rough);
    let spec_spot = safe_pow(max(dot(r_dir, s_dir), 0.0), lobe_p) * cam.sun_dir.w * mix(0.65, 0.06, rough);
    return env + cam.sun_color.rgb * spec_spot;
}

// Light that arrives from everywhere in a soft-lit set (`soft`): a pale dome above and the sunlit
// floor giving back its warmth below, so nothing in the shade goes black.
fn soft_irradiance(n: vec3<f32>) -> vec3<f32> {
    let day = cam.style.x;
    let up = n.z * 0.5 + 0.5;
    let pale = mix(cam.sky_color.rgb, vec3<f32>(1.0, 0.97, 0.95), 0.62 * day);
    let floor_lit = cam.ground_color.rgb * mix(1.0, 0.75, day) + cam.sun_color.rgb * cam.sun_dir.w * 0.075 * max(cam.sun_dir.z, 0.0);
    let facing = clamp(dot(n.xy, normalize(cam.sun_dir.xy + vec2<f32>(0.0001))) * 0.5 + 0.5, 0.0, 1.0);
    let dome = mix(floor_lit, pale, smoothstep(0.0, 1.0, up));
    return (dome + cam.sun_color.rgb * 0.10 * facing * (1.0 - abs(n.z))) * cam.sky_color.w * 0.60;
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
        // Softer warm storybook mortar when `soft` lighting is active so streets never steal focus from characters.
        let mortar = base_alb * mix(vec3<f32>(0.22, 0.20, 0.28), vec3<f32>(0.56, 0.54, 0.56), cam.bank.w);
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
        var slope = vec2<f32>(w1 + w2 - wx, w1 + w2 - wy) * 0.44;
        // Wave packet with gravity dispersion, spreading and viscous attenuation.
        let impact = draw_u.mouth;
        let elapsed = t_sec - impact.z;
        if impact.w > 0.0 && elapsed >= 0.0 {
            let offset = wp.xy - impact.xy;
            let r = max(0.001,length(offset));
            let k = 17.0;
            let omega = sqrt(9.81*k);
            let d = r - elapsed*omega/(2.0*k);
            let envelope = exp(-d*d*5.0 - elapsed*0.85) * smoothstep(0.0,0.09,elapsed) / sqrt(1.0+r*3.0);
            slope += offset/r * (impact.w*0.54*envelope*cos(k*r-omega*elapsed));
        }
        let wn = normalize(vec3<f32>(slope, 1.0));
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
    } else if sid == 16 {
        // 16: LAWN SEEN FROM ABOVE: short strokes in every direction
        let q = uv * 13.0;
        var shine = 0.0;
        var bump = vec2<f32>(0.0);
        for (var k = 0; k < 3; k = k + 1) {
            let o = q * (1.0 + f32(k) * 0.37) + vec2<f32>(f32(k) * 7.3, f32(k) * 3.9);
            let c = floor(o + (vec2<f32>(vnoise2(o * 1.7), vnoise2(o * 1.7 + 9.0)) - 0.5) * 0.9);
            let a = hash21(c + f32(k) * 17.0) * 6.283;
            let dir = vec2<f32>(cos(a), sin(a));
            let s = vnoise2(vec2<f32>(dot(o, dir) * 1.3, dot(o, vec2<f32>(-dir.y, dir.x)) * 7.5));
            shine = shine + (s - 0.5) * 0.62;
            bump = bump + vec2<f32>(-dir.y, dir.x) * (s - 0.5) * 0.55;
        }
        let patch_ = fbm2(uv * 0.55);
        let warm = mix(vec3<f32>(0.86, 0.96, 0.90), vec3<f32>(1.16, 1.06, 0.86), patch_);
        out.albedo = base_alb * warm * clamp(0.92 + shine * 0.95, 0.35, 1.7);
        out.normal = normalize(tf * vec3<f32>(bump, 1.0));
        out.rough = 0.9;
        out.wrap_rgb = vec3<f32>(0.24, 0.32, 0.18);
    } else if sid == 17 {
        // 17: EARTH: soft clods and pebbles of two sizes
        let n0 = fbm2(uv * 2.6);
        let fine = fbm2(uv * 11.0);
        let nx = fbm2(uv * 11.0 + vec2<f32>(0.22, 0.0));
        let ny = fbm2(uv * 11.0 + vec2<f32>(0.0, 0.22));
        var alb = base_alb * (0.66 + n0 * 0.44 + (fine - 0.5) * 0.50);
        var bump = vec2<f32>(fine - nx, fine - ny) * 2.4;
        let s1 = pebbles(uv * 1.9, 0.52);
        let s2 = pebbles(uv * 5.6 + 4.7, 0.30);
        let s = select(s2, s1, s1.z > 0.0);
        let stone = mix(vec3<f32>(0.20, 0.175, 0.16), vec3<f32>(0.40, 0.37, 0.34), s.w) * (0.86 + fine * 0.28);
        let k = smoothstep(0.02, 0.30, s.z);
        // A dark seam where the stone sinks into the earth.
        alb = alb * (1.0 - 0.45 * smoothstep(0.0, 0.05, s.z) * (1.0 - k));
        out.albedo = mix(alb, stone, k);
        out.normal = normalize(tf * vec3<f32>(mix(bump, s.xy * 0.75, k), 1.0));
        out.rough = mix(0.94, 0.70, k);
    } else if sid == 18 {
        // 18: THICK WOOL: columns of V stitches
        let q = uv * vec2<f32>(11.0, 14.0);
        let fx = fract(q.x) - 0.5;
        let row = fract(q.y - abs(fx) * 1.35);
        let across = 1.0 - pow(abs(row - 0.5) * 2.0, 2.4);
        let column = 1.0 - smoothstep(0.34, 0.50, abs(fx)) * 0.85;
        let middle = smoothstep(0.0, 0.07, abs(fx));
        let h = across * column * (0.45 + 0.55 * middle);
        let fibre = vnoise2(vec2<f32>(q.x * 9.0 + q.y * 9.0 * sign(fx), row * 5.0)) - 0.5;
        let slope = (row - 0.5) * -1.7;
        let side = select(1.0, -1.0, fx < 0.0);
        let graze = safe_pow(clamp(1.0 - dot(base_n, v), 0.0, 1.0), 2.4);
        out.albedo = base_alb * (0.42 + 0.66 * h + fibre * 0.14);
        out.normal = normalize(tf * vec3<f32>(-slope * 0.55 * side + fx * 0.5, slope, 1.35));
        out.extra_spec = mix(base_alb, vec3<f32>(1.0), 0.25) * graze * 0.10;
        out.rough = 0.92;
        out.wrap_rgb = vec3<f32>(0.26);
        out.cloth_sheen = 0.9;
    } else if sid == 26 {
        // 26: HAND-PAINTED STORYBOOK STRIPED FABRIC (horizontal crisp painted bands + soft cotton weave)
        let accent = select(vec3<f32>(0.96, 0.94, 0.90), draw_u.mouth.rgb, draw_u.mouth.w > 0.5);
        let band = fract(wp.z * 7.8 * scale + (vnoise2(uv * 5.0) - 0.5) * 0.04);
        let mask = smoothstep(0.42, 0.48, band) * (1.0 - smoothstep(0.92, 0.98, band));
        let brush = 0.96 + (vnoise2(uv * 8.0) - 0.5) * 0.08;
        let graze = safe_pow(clamp(1.0 - dot(base_n, v), 0.0, 1.0), 2.6);
        out.albedo = mix(base_alb, accent, mask) * brush;
        out.extra_spec = mix(out.albedo, vec3<f32>(1.0), 0.22) * graze * 0.12;
        out.rough = 0.80;
        out.wrap_rgb = vec3<f32>(0.24);
        out.cloth_sheen = 0.80;
    } else if sid == 27 {
        // 27: GINGHAM / PLAID CHECKERED CLOTH (classic chef trousers & cozy flannel shirts!)
        let accent = select(base_alb * 0.55, draw_u.mouth.rgb, draw_u.mouth.w > 0.5);
        let q = uv * 5.6;
        let sx = smoothstep(0.45, 0.52, fract(q.x));
        let sy = smoothstep(0.45, 0.52, fract(q.y));
        let c_mid = mix(base_alb, accent, 0.52);
        let c_dark = mix(base_alb, accent, 0.92) * 0.86;
        let pat = mix(mix(base_alb, c_mid, sx), mix(c_mid, c_dark, sx), sy);
        let weave = 0.97 + (vnoise2(uv * 18.0) - 0.5) * 0.06;
        let graze = safe_pow(clamp(1.0 - dot(base_n, v), 0.0, 1.0), 2.6);
        out.albedo = pat * weave;
        out.extra_spec = mix(out.albedo, vec3<f32>(1.0), 0.20) * graze * 0.11;
        out.rough = 0.82;
        out.wrap_rgb = vec3<f32>(0.24);
        out.cloth_sheen = 0.78;
    } else if sid == 28 {
        // 28: STORYBOOK FLORAL / DAISY PRINT FABRIC (like SoyGelo village dresses!)
        let accent = select(vec3<f32>(0.96, 0.95, 0.92), draw_u.mouth.rgb, draw_u.mouth.w > 0.5);
        let q = uv * 4.4;
        let cell = floor(q);
        let jitter = (hash22(cell) - 0.5) * 0.30;
        let d = fract(q) - 0.5 - jitter;
        let r = length(d);
        let ang = atan2(d.y, d.x);
        let petal_r = 0.14 + 0.055 * cos(ang * 5.0 + hash21(cell) * 6.28);
        let petals = 1.0 - smoothstep(petal_r - 0.025, petal_r + 0.025, r);
        let center = 1.0 - smoothstep(0.055, 0.075, r);
        let flower = mix(accent, vec3<f32>(0.98, 0.84, 0.30), center);
        let brush = 0.96 + (vnoise2(uv * 7.5) - 0.5) * 0.07;
        out.albedo = mix(base_alb, flower, petals) * brush;
        out.rough = 0.80;
        out.wrap_rgb = vec3<f32>(0.24);
        out.cloth_sheen = 0.80;
    } else if sid == 19 {
        // 19: CROWN OF A BLOCK TREE, leaf by leaf
        let a = voronoi_cobble(uv * 5.5 + (vec2<f32>(vnoise2(uv * 9.0), vnoise2(uv * 9.0 + 5.0)) - 0.5) * 0.5);
        let b = voronoi_cobble(uv * 11.5 + 3.3);
        let tilt = vec2<f32>(fract(a.y * 17.3) - 0.5, fract(a.y * 41.9) - 0.5) + vec2<f32>(fract(b.y * 23.1) - 0.5, fract(b.y * 57.7) - 0.5) * 0.7;
        let edge = smoothstep(0.0, 0.22, a.x) * 0.55 + smoothstep(0.0, 0.24, b.x) * 0.45;
        let tone = 0.62 + 0.36 * a.y + 0.26 * b.y;
        out.albedo = base_alb * mix(vec3<f32>(0.90, 0.98, 0.92), vec3<f32>(1.12, 1.05, 0.80), a.y) * tone * (0.68 + 0.38 * edge);
        out.normal = normalize(tf * vec3<f32>(tilt * 0.62, 1.0));
        out.rough = 0.82;
        out.wrap_rgb = vec3<f32>(0.26, 0.34, 0.20);
    } else if sid == 20 {
        // 20: BLADE OF GRASS: dark at the root, lit through at the tip
        let own = mix(vec3<f32>(0.80, 0.92, 0.84), vec3<f32>(1.22, 1.10, 0.78), fract(mesh_uv.x * 7.31));
        out.albedo = base_alb * own * mix(0.42, 1.30, mesh_uv.y);
        out.rough = 0.74;
        out.wrap_rgb = vec3<f32>(0.42, 0.50, 0.26);
    } else if sid == 25 {
        // Uncoursed natural rock. Object-space noise stays glued to a moving boulder.
        let p = wp * scale;
        let grain = vnoise3(p*8.0);
        let vein = vnoise3(p*vec3<f32>(2.7,2.7,12.0)+vec3<f32>(grain*0.52));
        let seam = 1.0-smoothstep(0.01,0.07,abs(vein-0.42));
        let fine = vnoise3(p*31.0);
        let detail = 1.0-smoothstep(0.008,0.06,length(fwidth(p)));
        let stratum = vnoise3(p*1.6);
        out.albedo = base_alb * (0.68+0.38*stratum+0.22*grain-0.22*seam+(fine-0.5)*0.20*detail);
        let bump = 0.018*grain+0.013*vein+detail*(0.003*fine-0.003*seam);
        let a = normalize(base_n);
        let dx = dpdx(wp);
        let dy = dpdy(wp);
        let cross_y = cross(dy,a);
        let cross_x = cross(a,dx);
        let det = dot(dx,cross_y);
        let grad = sign(det)*(dpdx(bump)*cross_y+dpdy(bump)*cross_x);
        out.normal = safe_norm(max(abs(det),0.00000001)*a-grad,a);
        out.rough = 0.80+0.14*grain;
    } else if sid == 21 {
        // 21: BARK: long ridges that split and join
        let q = vec2<f32>(uv.x * 7.0 + (vnoise2(uv * vec2<f32>(3.0, 1.1)) - 0.5) * 1.6, uv.y * 0.85);
        let n0 = fbm2(q * vec2<f32>(1.6, 1.3));
        let nx = fbm2((q + vec2<f32>(0.12, 0.0)) * vec2<f32>(1.6, 1.3));
        let ridge = abs(n0 * 2.0 - 0.94);
        let crack = smoothstep(0.0, 0.20, ridge);
        let fine = vnoise2(uv * vec2<f32>(46.0, 5.0)) - 0.5;
        out.albedo = base_alb * mix(0.46, 0.84 + n0 * 0.42, crack) * (1.0 + fine * 0.26);
        out.normal = normalize(tf * vec3<f32>((n0 - nx) * 3.4 + fine * 0.18, 0.0, 1.0));
        out.rough = 0.86;
    } else if base_cc > 0.3 || base_rough < 0.25 {
        out.ssr_mask = clamp((0.35 - base_rough) * 2.0 + base_cc * 0.35, 0.0, 0.65);
    }
    return out;
}

// Crayon drawings (drawing.rs): the part not drawn yet is not there.
fn wax(in: MainOut) -> MainFragOut {
    let drawn = draw_u.look.w;
    if drawn < 0.999 && in.uv.x > drawn * 1.02 - 0.01 { discard; }
    let paint = draw_u.base_color.rgb;
    let dist = length(cam.eye_pos.xyz - in.world_pos);
    var c = paint;
    if draw_u.live2.w > 1.5 {
        // Uniform vector strokes and unmodified fill, still honoring the reveal track.
        c = paint;
    } else if draw_u.live2.w > 0.5 {
        // One hard shadow away from the light, with a soft bend in its border.
        let bend = 0.035 * sin(in.object_pos.x / max(draw_u.surface_fx.y, 0.01) * 9.0);
        c = paint * mix(vec3<f32>(1.0), vec3<f32>(0.80, 0.70, 0.82), step(0.60 + bend, in.uv.y) * step(22.5, draw_u.surface_fx.x));
    } else if draw_u.surface_fx.x > 22.5 {
        let luma = dot(paint, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cover = max(hatch(in.clip_pos.xy, 0.35), step(0.90, luma));
        c = mix(PAPER, paint, cover);
    } else {
        let g = vnoise2(in.object_pos.xz / max(draw_u.surface_fx.y, 0.01) * 95.0 + vec2<f32>(floor(cam.eye_pos.w * 8.0) * 5.3, 0.0));
        if abs(in.uv.y) + (g - 0.5) * 0.75 > 1.08 { discard; }
        c = paint + vec3<f32>(0.05 * (g - 0.35));
    }
    var out: MainFragOut;
    out.hdr = vec4<f32>(as_painted(max(c, vec3<f32>(0.0)) * draw_u.surface_fx.w), clamp(dist, 0.15, 80.0));
    out.gbuf = vec4<f32>(oct_encode(safe_norm(in.world_normal, vec3<f32>(0.0, 0.0, 1.0))), 0.0, -0.5);
    return out;
}

// Flat ink: no light, no haze, no grain, and as sharp as whatever the lens looks at.
fn ink(in: MainOut) -> MainFragOut {
    let dist = length(cam.eye_pos.xyz - in.world_pos);
    var out: MainFragOut;
    out.hdr = vec4<f32>(as_painted(draw_u.base_color.rgb), clamp(select(dist, cam.shadow_params.w, dist < 1.2), 0.15, 80.0));
    out.gbuf = vec4<f32>(oct_encode(cam.eye_pos.xyz / max(length(cam.eye_pos.xyz), 0.001)), 0.0, -0.5);
    return out;
}

// One eye of a face: xy = where to read the drawing, z = share of closed lid drawn here, w = nothing here.
fn eye_at(uv: vec2<f32>, e: vec4<f32>) -> vec4<f32> {
    if e.w <= 0.0 { return vec4<f32>(uv, 0.0, 0.0); }
    let d = (uv - e.xy) / e.zw;
    if abs(d.x) > 1.0 || abs(d.y) > 1.0 { return vec4<f32>(uv, 0.0, 0.0); }
    let shut = draw_u.live2.x;
    let open = 1.0 - 0.94 * shut;
    // Lids meet a little under the middle, along a soft smile.
    let meet = 0.30 + 0.16 * (1.0 - d.x * d.x) * shut;
    let y = select(d.y, meet + (d.y - meet) / open, shut > 0.0);
    let gone = select(0.0, 1.0, abs(y) > 1.0);
    let room = max((1.0 - d.x * d.x) * (1.0 - min(y * y, 1.0)), 0.0);
    let src = vec2<f32>(d.x - draw_u.live2.y * 0.36 * room, y + draw_u.live2.z * 0.26 * room);
    let thick = 0.105 * sqrt(max(1.0 - d.x * d.x, 0.0)) + 0.01;
    let line = smoothstep(0.72, 0.92, shut) * (1.0 - smoothstep(thick * 0.75, thick, abs(d.y - meet))) * (1.0 - smoothstep(0.90, 0.97, abs(d.x)));
    return vec4<f32>(e.xy + src * e.zw, line, gone);
}

@fragment
fn fs_main(in: MainOut) -> MainFragOut {
    draw_u = draws[in.id];
    var cut_edge = 1.0;
    if dot(cam.cutaway.xyz, cam.cutaway.xyz) > 0.25 && draw_u.look.w < 0.5 && draw_u.look.y < 0.5 {
        let cut_d = dot(in.world_pos, cam.cutaway.xyz) - cam.cutaway.w;
        if cut_d < 0.0 {
            discard;
        }
        cut_edge = mix(0.36, 1.0, smoothstep(0.0, 0.032, cut_d));
    }
    if draw_u.surface_fx.x == 24.0 {
        return ink(in);
    }
    if draw_u.surface_fx.x == 22.0 || draw_u.surface_fx.x == 23.0 {
        return wax(in);
    }
    var albedo = draw_u.base_color.rgb;
    var alpha = draw_u.base_color.a;
    let tex_mode = draw_u.pbr.z;
    let has_albedo_tex = tex_mode > 0.5 && tex_mode < 2.5;
    let has_emissive_tex = tex_mode > 1.5;
    if has_albedo_tex {
        var t = textureSample(albedo_tex, albedo_sampler, in.uv);
        let live = draw_u.pbr.w > 0.5 && draw_u.pbr.w < 1.5 && draw_u.live0.w + draw_u.live1.w > 0.0;
        if live && (draw_u.live2.x > 0.001 || abs(draw_u.live2.y) + abs(draw_u.live2.z) > 0.004) {
            let l = eye_at(in.uv, draw_u.live0);
            let r = eye_at(in.uv, draw_u.live1);
            let e = select(r, l, in.uv.x < 0.5);
            let s = textureSampleGrad(albedo_tex, albedo_sampler, e.xy, dpdx(in.uv), dpdy(in.uv));
            if any(abs(e.xy - in.uv) > vec2<f32>(1e-5)) { t = s; }
            t = mix(t * vec4<f32>(1.0, 1.0, 1.0, 1.0 - e.w), vec4<f32>(0.006, 0.006, 0.010, 1.0), e.z);
        }
        if draw_u.mouth.z > 0.0 && draw_u.live2.w >= 1.0 && draw_u.pbr.w == 1.0 {
            // Local to the transparent face decal. Keep the brows, eyes and cheek paint.
            let p = (in.uv - draw_u.mouth.xy) / draw_u.mouth.z;
            let express = draw_u.live2.w >= 3.0;
            let jaw = draw_u.live2.w - select(1.0,3.0,express);
            if express && jaw > 0.001 {
                let eye = select(draw_u.live1, draw_u.live0, in.uv.x < 0.5);
                let brow_pos = select(vec2<f32>(0.225,0.28), vec2<f32>(abs(eye.x-0.5),eye.y-eye.w*1.35), eye.w>0.0);
                let q = vec2<f32>(abs(in.uv.x-0.5),in.uv.y);
                let brow = 1.0 - smoothstep(0.0,1.0,length((q-brow_pos)/vec2<f32>(0.17,0.11)));
                let cheek = 1.0 - smoothstep(0.0,1.0,length((q-vec2<f32>(0.27,draw_u.mouth.y-0.06))/vec2<f32>(0.14,0.12)));
                let uv = in.uv + vec2<f32>(0.0, jaw*(0.024*brow+0.013*cheek));
                if brow+cheek>0.0 { t=textureSampleLevel(albedo_tex,albedo_sampler,uv,0.0); }
            }
            let round_lips = draw_u.mouth.w;
            let aa = clamp(fwidth(p.x) + fwidth(p.y), 0.015, 0.26) * 0.5;
            let lip_region = max(abs(p.x) * 0.90, abs(p.y) * 1.32);
            t.a *= smoothstep(0.94, 1.06, lip_region);
            let half_w = 0.64 - 0.34 * round_lips;
            let half_h = 0.063 + 0.48 * jaw;
            let curve = p.y - jaw * 0.085 + 0.08 * p.x * p.x;
            let lips = (length(vec2<f32>(p.x / half_w, curve / half_h)) - 1.0) * min(half_h,half_w);
            let coverage = 1.0 - smoothstep(-aa,aa,lips);
            let inside = (1.0 - smoothstep(-0.09-aa,-0.09+aa,lips)) * smoothstep(0.04,0.22,jaw);
            let tongue = smoothstep(0.12-aa,0.12+aa,curve - p.x*p.x*0.65);
            let teeth = (1.0 - smoothstep(-half_h*0.40-aa,-half_h*0.40+aa,curve)) * (1.0 - max(round_lips,0.0));
            let color = mix(vec3<f32>(0.016,0.008,0.015),
                mix(mix(vec3<f32>(0.112,0.013,0.032),vec3<f32>(0.74,0.135,0.20),tongue),vec3<f32>(0.97,0.94,0.90),teeth),inside);
            if coverage > 0.0 { t = vec4<f32>(color,coverage); }
        }
        albedo = albedo * t.rgb;
        alpha = alpha * t.a;
    }
    if draw_u.pbr2.w > 0.001 && alpha < draw_u.pbr2.w {
        discard;
    }
    if draw_u.pbr.w > 0.5 && draw_u.pbr.w < 1.5 {
        if alpha < 0.04 {
            discard;
        }
    }

    // Rubbed out from the feet up, in strokes that slant like a hand's.
    var rubbed = 1.0;
    if draw_u.look.z > 50.0 {
        let p = in.world_pos;
        let stroke = vnoise3(vec3<f32>((p.x + p.y) * 9.0, p.z * 3.0, 0.5)) * 0.20;
        rubbed = in.world_pos.z - (draw_u.look.z - 100.0) - stroke;
        if rubbed < 0.0 { discard; }
        draw_u.look.z = 1.0;
    }

    let raw_n = safe_norm(in.world_normal, vec3<f32>(0.0, 0.0, 1.0));
    let to_eye = cam.eye_pos.xyz - in.world_pos;
    let cam_dist = length(to_eye);
    // Raindrops (alpha 2) right in front of the lens would fill the frame.
    if draw_u.base_color.a > 1.5 {
        if cam_dist < 1.7 { discard; }
        alpha = 1.0;
    }
    let v = to_eye / max(cam_dist, 0.0001);
    var metallic = clamp(draw_u.pbr.y, 0.0, 1.0);
    // The realistic recipe belongs to models with their own PBR maps and to the `cinema` night.
    // Everything else keeps the studio look, so earlier episodes render the same.
    let plain_albedo = albedo;
    let cinema = cam.style.w;
    let hd = max(cinema, draw_u.look.x);
    let is_celestial = draw_u.look.y > 0.5;
    // An emissive map lights only its own texels: the rest of the surface is shaded as usual.
    let glow_w = select(draw_u.emissive.w, 0.0, has_emissive_tex && !is_celestial);
    let original = draw_u.live2.w < 0.0;
    let rough_min = select(mix(0.06, 0.05, hd),0.001,original);
    let rough_max = select(0.98,1.0,original);
    var rough = clamp(draw_u.pbr.x, rough_min, rough_max);
    var mat_ao = 1.0;

    // Sample glTF ORM map (`.r` = AO, `.g` = roughness, `.b` = metallic) when present!
    if draw_u.pbr2.z > 0.5 {
        let orm = textureSample(orm_tex, albedo_sampler, in.uv);
        mat_ao = mix(1.0, orm.r, select(0.85,draw_u.live1.z,original));
        rough = clamp(rough * orm.g, rough_min, rough_max);
        metallic = clamp(metallic * orm.b, 0.0, 1.0);
    }

    // Sample glTF OpenGL tangent-space Normal Map via exact cotangent frame!
    var n = raw_n;
    if draw_u.pbr2.x > 0.5 {
        let nm = textureSample(normal_tex, albedo_sampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);
        let n_ts = normalize(vec3<f32>(nm.x * draw_u.pbr2.y, -nm.y * draw_u.pbr2.y, max(nm.z, 0.05)));
        let tbn = cotangent_frame(raw_n, in.world_pos, in.uv);
        n = safe_norm(tbn * n_ts, raw_n);
    }

    let sid = i32(draw_u.surface_fx.x + 0.5);
    var extra_spec = vec3<f32>(0.0);
    var wrap_rgb = vec3<f32>(0.18);
    var clearcoat = draw_u.surface_fx.w;
    var cloth_sheen = 0.0;
    var ssr_mask = clamp(metallic * (1.0 - rough) * 0.85, 0.0, 0.9);

    if !original && draw_u.pbr.w < 0.5 && glow_w < 0.5 && draw_u.pbr2.x < 0.5 {
        // Moving objects carry their own texture space: evaluate there and rotate the normal back.
        let anchored = draw_u.surface_fx.y < 0.0;
        let to_world = mat3x3<f32>(draw_u.model[0].xyz, draw_u.model[1].xyz, draw_u.model[2].xyz);
        var s_pos = in.world_pos;
        var s_n = raw_n;
        var s_v = v;
        if anchored {
            s_pos = in.object_pos;
            s_n = safe_norm(transpose(to_world) * raw_n, raw_n);
            s_v = safe_norm(transpose(to_world) * v, v);
        }
        var se = eval_surface(
            albedo,
            s_n,
            rough,
            clearcoat,
            s_pos,
            in.uv,
            select(0.0, 1.0, has_albedo_tex),
            s_v,
            sid,
            max(abs(draw_u.surface_fx.y), 0.25),
            draw_u.surface_fx.z,
            cam.eye_pos.w,
        );
        if anchored {
            se.normal = safe_norm((draw_u.normal_mat * vec4<f32>(se.normal, 0.0)).xyz, raw_n);
        }
        albedo = se.albedo;
        n = se.normal;
        rough = se.rough;
        extra_spec = se.extra_spec;
        wrap_rgb = se.wrap_rgb;
        clearcoat = se.clearcoat;
        cloth_sheen = se.cloth_sheen;
        ssr_mask = max(ssr_mask, se.ssr_mask);
    } else if draw_u.pbr2.x > 0.5 {
        // Preserve organic BRDF lobes (subsurface foliage/skin, cloth sheen, hair rim) alongside real PBR normal maps!
        if sid == 11 {
            wrap_rgb = vec3<f32>(0.24, 0.34, 0.22);
        } else if sid == 9 {
            wrap_rgb = vec3<f32>(0.42, 0.26, 0.18);
        } else if sid == 7 {
            cloth_sheen = 0.78;
            wrap_rgb = vec3<f32>(0.24);
        } else if sid == 6 {
            clearcoat = 1.0;
            ssr_mask = 0.96;
        }
    }

    let f0 = mix(vec3<f32>(mix(0.032, 0.036, hd)), albedo, metallic);
    let contact_ao = compute_contact_ao(in.world_pos, raw_n) * mat_ao;
    var color = vec3<f32>(0.0);

    // 1. Primary Key Sun/Moon Light with 4096x4096 PCSS Soft Shadows!
    if is_celestial {
        // Raking oblique 3/4 solar light across textured celestial bodies (NASA-LRO cratered Moon!)
        let l_solar = normalize(vec3<f32>(-0.74, 0.50, 0.44));
        let ndl = max(dot(n, l_solar), 0.0);
        // Subtle Lommel-Seeliger lunar regolith scattering + deep dark Mare basalt contrast!
        let contrast_alb = vec3<f32>(safe_pow(albedo.r, 1.22), safe_pow(albedo.g, 1.22), safe_pow(albedo.b, 1.20));
        let lunar_diff = contrast_alb * (ndl / (ndl + max(dot(n, v), 0.08) * 0.44 + 0.08)) * vec3<f32>(1.02, 0.99, 0.95) * 1.95;
        let terminator_rim = smoothstep(0.0, 0.26, ndl);
        color = color + lunar_diff * (0.14 + 0.86 * terminator_rim);
    } else if cam.sun_dir.w > 0.001 {
        let l_sun = normalize(cam.sun_dir.xyz);
        var sh_sun: f32;
        if wide.info.z > 0.5 {
            sh_sun = sun_shadow_wide(in.shadow_coord, in.world_pos, raw_n, in.clip_pos.xy);
        } else {
            sh_sun = sample_shadow_pcss(in.shadow_coord, in.clip_pos.xy);
        }
        let sh_cast = sh_sun * mix(0.42, 1.0, contact_ao);
        let sh = mix(sh_cast, 1.0, select(0.0, hd, glow_w > 0.20));
        let sh_lit = mix(mix(0.14, 0.10, hd), 1.0, sh);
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

    // Street lamps of large sets, the nearest ones with their own shadows.
    let lamp_count = i32(wide.info.x + 0.5);
    for (var i = 0; i < lamp_count; i = i + 1) {
        let to_l = wide.lamps[i].pos_range.xyz - in.world_pos;
        let dist2 = dot(to_l, to_l);
        let range = wide.lamps[i].pos_range.w;
        if dist2 < range * range {
            let dist = sqrt(max(dist2, 0.0001));
            var rad = wide.lamps[i].color_energy.rgb * (wide.lamps[i].color_energy.w / (1.0 + 0.14 * dist2) * (1.0 - safe_pow(dist / range, 2.8)));
            if wide.lamps[i].extra.y > 0.001 {
                rad = rad * lamp_shadow(wide.lamps[i], in.world_pos, raw_n, in.clip_pos.xy);
            }
            color = color + pbr_direct_v38(n, v, to_l / dist, rad, albedo, rough, metallic, f0, wrap_rgb, clearcoat, cloth_sheen);
        }
    }

    // 3. 6-Axis Directional Indirect Irradiance Probe + Specular Sky-Dome IBL!
    let hemi = n.z * 0.5 + 0.5;
    let sun_side = clamp(dot(n.xy, normalize(cam.sun_dir.xy + vec2<f32>(0.0001))) * 0.5 + 0.5, 0.0, 1.0);
    let side_gi = mix(cam.sky_color.rgb * vec3<f32>(0.85, 0.82, 1.15), cam.sun_color.rgb * vec3<f32>(1.08, 0.95, 0.85), sun_side);
    let base_irr = mix(cam.ground_color.rgb, cam.sky_color.rgb, hemi);
    let ambient_light = mix(base_irr, side_gi, 0.28 * (1.0 - abs(n.z))) * cam.sky_color.w;
    let floor_ao = clamp(0.72 + 0.28 * clamp(in.world_pos.z * 0.85, 0.0, 1.0), 0.72, 1.0);
    var ambient = albedo * ambient_light * (1.0 - metallic * mix(0.52, 0.58, hd)) * floor_ao * contact_ao;
    let soft = cam.bank.w;
    if soft > 0.0 {
        ambient = mix(ambient, albedo * soft_irradiance(n) * (1.0 - metallic * 0.40) * mix(0.80, 1.0, contact_ao), soft);
    }

    // Physical Fresnel specular IBL reflection from sky dome (physically attenuated on rough diffuse surfaces!)
    let n_dot_v = max(dot(n, v), 0.001);
    let smoothness = clamp(1.0 - rough, 0.0, 1.0);
    let f_ibl = f0 + (max(vec3<f32>(smoothness), f0) - f0) * safe_pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 4.5);
    let spec_ibl = eval_sky_ibl(reflect(-v, n), rough) * f_ibl * safe_pow(smoothness, 2.3) * contact_ao * hd;

    // Creamy rim highlight separating character & pine silhouettes cleanly
    let rim = safe_pow(clamp(1.0 - dot(n, v), 0.0, 1.0), 3.0) * 0.15 * (1.0 - 0.6 * soft);
    let rim_tint = mix(cam.sky_color.rgb * 1.05, cam.sun_color.rgb * 1.05, 0.40);
    var rim_col = rim_tint * max(cam.sky_color.w, 0.25) * rim * (1.0 - rough * 0.45);
    if cam.rim_cfg.w > 0.001 && !is_celestial {
        let fres_rim = safe_pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.5);
        let up_bias = clamp(n.z * 0.35 + 0.72, 0.28, 1.15);
        let sun_graze = clamp(dot(n, normalize(cam.sun_dir.xyz)) * 0.32 + 0.78, 0.38, 1.15);
        let actor_boost = select(0.58, 1.32, draw_u.look.w > 0.5);
        rim_col = rim_col + cam.rim_cfg.rgb * cam.rim_cfg.w * fres_rim * up_bias * sun_graze * actor_boost * (0.45 + 0.55 * contact_ao);
    }

    var face_fill_col = vec3<f32>(0.0);
    if cam.polish.x > 0.001 && draw_u.look.w > 0.5 && !is_celestial {
        let fill_dir = safe_norm(v * 0.82 + vec3<f32>(0.0, 0.0, 0.36), v);
        let ndf = clamp(dot(n, fill_dir) * 0.5 + 0.5, 0.0, 1.0);
        face_fill_col = albedo * vec3<f32>(1.04, 1.01, 0.97) * ndf * ndf * cam.polish.x * 0.42 * contact_ao;
    }

    var bevel_col = vec3<f32>(0.0);
    if cam.polish.y > 0.001 && !is_celestial && draw_u.pbr.w < 0.5 && glow_w < 0.25 {
        let dn = length(fwidth(raw_n));
        let edge_hi = smoothstep(0.18, 0.72, dn) * (1.0 - smoothstep(10.0, 26.0, cam_dist));
        let up_catch = clamp(n.z * 0.45 + 0.65, 0.20, 1.0);
        let hi_tint = mix(albedo * 0.55 + vec3<f32>(0.22), cam.sun_color.rgb * 0.75, 0.30);
        bevel_col = hi_tint * edge_hi * up_catch * cam.polish.y * 0.14 * contact_ao;
    }

    var em_rgb = draw_u.emissive.rgb;
    if has_emissive_tex {
        em_rgb = em_rgb * textureSample(emissive_tex, albedo_sampler, in.uv).rgb * select(1.0, 0.22, is_celestial);
    }

    if is_celestial {
        // Celestial body: solar crater lighting + subtle deep-blue Earthshine on dark terminator limb!
        let earthshine = albedo * vec3<f32>(0.022, 0.038, 0.075) + em_rgb * 0.55;
        let limb = safe_pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 4.0) * vec3<f32>(0.42, 0.58, 0.88) * 0.38;
        color = color + earthshine + limb;
    } else {
        color = (color + ambient + spec_ibl + rim_col + face_fill_col + bevel_col + extra_spec) * cut_edge + em_rgb;
    }

    // 4. Layered Atmospheric Twilight / Moonlit Mist (skip luminous celestial bodies!)
    if cam.fog_params.z > 0.001 && glow_w < 0.75 {
        let d_over = max(cam_dist - cam.fog_params.x, 0.0);
        let h_atten = exp(-max(in.world_pos.z - 0.5, 0.0) * mix(0.032, 0.11, cinema));
        let fog_f = clamp((1.0 - exp(-d_over * cam.fog_params.y)) * h_atten, 0.0, cam.fog_params.z) * select(1.0, 1.0 - hd, glow_w >= 0.20);
        let fog_col = mix(
            mix(cam.sky_color.rgb * 1.06, cam.sun_color.rgb * 1.04, 0.36) * max(cam.sky_color.w, 0.28),
            mix(cam.sky_color.rgb * 1.15, cam.sun_color.rgb * 0.22, 0.35) * max(cam.sky_color.w, 0.30),
            cinema,
        );
        color = mix(color, fog_col, fog_f);
    }

    if cam.bank.z > 0.0 {
        color = fog_wall(color, in.world_pos, in.clip_pos.xy);
    }

    let is_blend = draw_u.pbr.w > 0.5;
    let fres_alpha = select(alpha, clamp(alpha + safe_pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.0) * 0.55, 0.08, 0.96), draw_u.pbr.w > 1.5 && draw_u.live2.w >= 0.0);
    let out_a = select(clamp(cam_dist, 0.15, 80.0), fres_alpha, is_blend);
    var surf_class = select(select(1.0, 2.0, ssr_mask > 0.35), 0.0, glow_w > mix(0.65, 0.20, hd));
    if draw_u.look.w > 0.5 {
        surf_class = surf_class + 4.0;
    }
    if draw_u.look.z > 0.0 {
        // The paint spreads in blots until nothing solid is left.
        let blot = vnoise3(in.world_pos * 6.5) * 0.72 + vnoise3(in.world_pos * 21.0) * 0.24;
        if blot < draw_u.look.z * 1.02 {
            let raw = plain_albedo + min(em_rgb, vec3<f32>(1.0));
            let grey = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let vivid = clamp(mix(vec3<f32>(grey), raw, 1.25) * 1.12, vec3<f32>(0.0), vec3<f32>(1.0));
            let facing_light = dot(raw_n, normalize(vec3<f32>(-0.45, -0.60, 0.66)));
            let dark = smoothstep(0.35, -0.45, facing_light);
            let cover = max(hatch(in.clip_pos.xy, dark), step(0.80, grey) * (1.0 - dark));
            let sheet = mix(PAPER, vivid * mix(1.0, 0.66, dark), cover);
            color = as_painted(select(sheet, min(raw, vec3<f32>(1.0)), draw_u.pbr.w > 0.5));
            surf_class = -1.0;
            ssr_mask = 0.0;
        }
        if rubbed < 0.075 { color = as_painted(vec3<f32>(1.0, 0.62, 0.74)); }
    }

    var out: MainFragOut;
    out.hdr = vec4<f32>(finite_rgb(color), out_a);
    out.gbuf = vec4<f32>(oct_encode(n), ssr_mask, surf_class);
    return out;
}

// =============================================================================
// FIRE AND ENERGY (flames.rs): base_color = middle + cover, emissive = heart + brightness, pbr = outside
// =============================================================================

struct FlameOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // x = age + seed, y = opacity, z = 0 flame, 1 halo, 2 spark, 3 arc, 4 floor ring
    @location(1) @interpolate(flat) data: vec3<f32>,
    @location(2) @interpolate(flat) id: u32,
};

@vertex
fn vs_flame(v: VertexIn) -> FlameOut {
    var out: FlameOut;
    out.pos = cam.view_proj * vec4<f32>(v.pos, 1.0);
    out.uv = v.uv;
    out.data = v.normal;
    out.id = draw_ids[v.inst];
    return out;
}

@fragment
fn fs_flame(in: FlameOut) -> MainFragOut {
    draw_u = draws[in.id];
    let mid = draw_u.base_color.rgb;
    let cover = draw_u.base_color.a;
    let core = draw_u.emissive.rgb;
    let edge = draw_u.pbr.rgb;
    let bright = draw_u.emissive.w;
    var col = vec3<f32>(0.0);
    var a = 0.0;
    if in.data.z > 3.5 {
        // Rings of energy running outwards over the floor.
        let r = length(in.uv);
        let turn = atan2(in.uv.y, in.uv.x);
        let t = cam.eye_pos.w;
        let torn = fbm2(vec2<f32>(cos(turn), sin(turn)) * 2.4 + vec2<f32>(t * 0.9, -t * 0.7)) - 0.47;
        let wave = fract(r * 1.7 - t * 1.5 + torn * 0.5);
        let line = smoothstep(0.62, 0.92, wave) * smoothstep(1.0, 0.95, wave);
        let fade = smoothstep(1.0, 0.45, r) * smoothstep(0.10, 0.30, r);
        a = clamp((line * 0.9 + 0.16) * fade * in.data.x, 0.0, 1.0);
        col = mix(edge, mix(mid, core, 0.35), line) * bright * a;
    } else if in.data.z > 2.5 {
        let x = abs(in.uv.x);
        a = pow(1.0 - x, 2.0) * in.data.x;
        col = mix(mid, core, smoothstep(0.75, 0.35, x)) * bright * 1.5 * a;
    } else if in.data.z > 1.5 {
        let r = length(in.uv);
        a = smoothstep(1.0, 0.3, r) * smoothstep(0.0, 0.25, in.data.x);
        col = mix(mid, core, 0.6) * bright * 1.5 * a;
    } else if in.data.z > 0.5 {
        let r = min(length(in.uv), 1.0);
        let g = (1.0 - r) * (1.0 - r);
        col = mix(edge, mid, g) * g * in.data.x * bright * 1.4;
        a = g * in.data.x * 0.5;
    } else {
        let seed = in.data.x * 91.0;
        let t = cam.eye_pos.w;
        let y = in.uv.y;
        // Two noises climbing at different speeds: big licks and torn edges.
        let big = fbm2(vec2<f32>(in.uv.x * 0.9 + seed, y * 1.5 - t * 1.9 + seed * 1.7)) - 0.47;
        let fine = fbm2(vec2<f32>(in.uv.x * 2.6 - seed, y * 3.4 - t * 3.6)) - 0.47;
        let x = in.uv.x + big * 1.9 * y;
        let shape = pow(max(1.0 - y, 0.0), 0.85) * smoothstep(-0.10, 0.30, y) * 0.86;
        let d = shape - abs(x) - fine * (0.35 + 0.75 * y);
        // The foot melts into the flames around it.
        let foot = smoothstep(0.0, 0.34, y);
        let heat = clamp(d * 1.15, 0.0, 1.0) * (1.0 - 0.55 * y);
        a = smoothstep(0.0, 0.26, d) * foot * in.data.y;
        col = mix(edge, mid, smoothstep(0.04, 0.42, heat));
        col = mix(col, core, smoothstep(0.40, 0.95, heat)) * mix(0.62, 1.0, heat) * bright * a;
    }
    var out: MainFragOut;
    out.hdr = vec4<f32>(finite_rgb(col) * cover, a * cover);
    out.gbuf = vec4<f32>(0.0);
    return out;
}

// =============================================================================
// V38 POST-PROCESSING PIPELINE (Group 0 = frame_bg, Group 1 = post_bg)
// =============================================================================

struct PostParams {
    dir_and_thresh: vec4<f32>, // xy = inv_res or step, z = focus_dist or thresh, w = dof_str or bloom_weight
    tone: vec4<f32>,           // x = exp_mult or weight, y = ssao/gi_str, z = vignette, w = cinema finish (tonemap)
    look: vec4<f32>,           // only fs_tonemap: x = style of the shot (0 = none), y = amount, z = wipe, w = who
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

// Soft light keeps two sizes of shade: a tight one where things touch and a wide, faint one around
// them. The colour of what is near spills over the surface.
fn soft_shade(uv: vec2<f32>, px: vec2<f32>, p0: vec3<f32>, n0: vec3<f32>, d0: f32, phi: f32) -> vec4<f32> {
    let aspect = post_u.dir_and_thresh.x / post_u.dir_and_thresh.y;
    var tight = 0.0;
    var wide = 0.0;
    var spill = vec3<f32>(0.0);
    for (var i = 0; i < 32; i = i + 1) {
        let near = i % 2 == 0;
        let r = sqrt((f32(i) + 0.5) / 32.0) * clamp(select(0.62, 0.20, near) / max(d0, 1.2), 0.012, 0.20);
        let a = phi + f32(i) * 2.3999632;
        let suv = uv + vec2<f32>(cos(a) * aspect, sin(a)) * r;
        if any(suv < vec2<f32>(0.001)) || any(suv > vec2<f32>(0.999)) { continue; }
        let c = textureSampleLevel(post_tex0, post_sampler, suv, 0.0);
        if c.a > 60.0 { continue; }
        let to = reconstruct_world(suv, clamp(c.a, 0.15, 80.0)) - p0;
        let dist = length(to);
        if dist < 0.012 { continue; }
        let cosine = max(dot(n0, to / dist) - 0.06, 0.0);
        if near {
            tight = tight + cosine * (1.0 - smoothstep(0.10, 0.55, dist));
        } else {
            wide = wide + cosine * (1.0 - smoothstep(0.35, 2.4, dist));
            spill = spill + min(c.rgb, vec3<f32>(1.6)) * cosine * (1.0 - smoothstep(0.4, 2.6, dist));
        }
    }
    let open = (1.0 - clamp(tight / 16.0 * 1.9, 0.0, 0.62)) * (1.0 - clamp(wide / 16.0 * 1.35, 0.0, 0.42));
    return vec4<f32>(finite_rgb(spill / 16.0 * 0.55 * cam.v38_flags.x), clamp(open, 0.30, 1.0));
}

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
    let soft = cam.bank.w;
    if soft > 0.0 {
        return soft_shade(in.uv, in.pos.xy, p0, n0, d0, phi);
    }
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
                // Fade the ray hit at the surface and screen boundaries instead of flipping a bit.
                let thickness = smoothstep(0.012, 0.045, delta) * (1.0 - smoothstep(0.14, 0.24, delta));
                let edge = min(min(ruv.x,1.0-ruv.x),min(ruv.y,1.0-ruv.y));
                let fade = smoothstep(0.005,0.055,edge) * (1.0-smoothstep(12.0,18.0,d0))
                    * smoothstep(0.05,0.22,dot(n0,l_sun)) * (1.0-smoothstep(0.23,0.47,step_d))
                    * smoothstep(0.15,0.5,cam.sun_dir.w);
                contact_vis = min(contact_vis, 1.0 - 0.48 * thickness * fade);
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
    let cinema = cam.style.w;
    let phase = hg_phase(dot(ray_dir, sun_l), mix(0.58, 0.42, cinema));
    let steps = 16;
    let step_len = max_d / f32(steps);

    var sun_scatter = vec3<f32>(0.0);
    var point_scatter = vec3<f32>(0.0);
    let l_count = min(i32(cam.sun_color.w + 0.5), 14); // top stage lamps + hero star lights!

    for (var s = 0; s < steps; s = s + 1) {
        let t = (f32(s) + jitter) * step_len;
        let p = cam.eye_pos.xyz + ray_dir * t;
        // Height-layered valley mist density (richer near forest floor/stream, crisp clear night sky overhead!)
        let density = mix(
            0.022 * exp(-max(p.z - 0.8, 0.0) * 0.15) + 0.006,
            0.011 * exp(-max(p.z - 0.5, 0.0) * 0.24) + 0.0012,
            cinema,
        );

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
                point_scatter = point_scatter + pl.color_energy.rgb * (pl.color_energy.w * att * density * step_len * mix(0.36, 0.10, cinema));
            }
        }
    }

    // The same halos around street lamps, integrated in closed form: they are many and small.
    let halo_count = i32(wide.info.y + 0.5);
    let d_halo = clamp(textureSampleLevel(post_tex0, post_sampler, in.uv, 0.0).a, 0.2, 80.0);
    for (var i = 0; i < halo_count; i = i + 1) {
        let l = wide.lamps[i];
        let to_l = l.pos_range.xyz - cam.eye_pos.xyz;
        let mid = dot(to_l, ray_dir);
        let k = sqrt(1.0 + 0.55 * max(dot(to_l, to_l) - mid * mid, 0.0));
        let s = 0.7416;
        let seen = (atan(s * (d_halo - mid) / k) - atan(s * (0.2 - mid) / k)) / (s * k);
        point_scatter = point_scatter + l.color_energy.rgb * (l.color_energy.w * l.extra.z * max(seen, 0.0) * 0.016 * mix(0.36, 0.10, cinema));
    }

    let vol_cap = mix(vec3<f32>(0.42), vec3<f32>(0.032), cinema);
    // Keep upper midnight starry sky crystal-clear (attenuate volumetric mist sharply above the forest canopy!)
    let sky_clear = mix(1.0, select(1.0, exp(-max(ray_dir.z, 0.0) * 11.0), d_scene > 34.0), cinema);
    let total_vol = min((sun_scatter * mix(0.72, 0.22, cinema) + point_scatter * mix(0.64, 0.12, cinema)) * vol_str * sky_clear, vol_cap);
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
        // Sets marked `day` keep neutral shadows whatever the colour of their sky.
        let day_tint = mix(shadow_tint, vec3<f32>(0.74, 0.74, 0.77), step(0.5, cam.style.x));
        var ao_tint = mix(day_tint, vec3<f32>(1.0), gi.a);
        if cam.bank.w > 0.0 {
            // What light gets into a corner has bounced on its own walls: it comes out warmer, not grey.
            let own = col / max(max(col.r, max(col.g, col.b)), 0.05);
            let warm = pow(vec3<f32>(gi.a), mix(vec3<f32>(1.0), vec3<f32>(1.25) - own * 0.55, 0.8));
            ao_tint = mix(ao_tint, warm, cam.bank.w);
        }
        if cam.polish.y > 0.001 {
            let cav = clamp(cam.polish.y, 0.0, 1.5);
            let deep_ao = pow(clamp(gi.a, 0.0, 1.0), 1.0 + 0.55 * cav);
            let own = col / max(max(col.r, max(col.g, col.b)), 0.05);
            let cav_tint = mix(vec3<f32>(0.68, 0.64, 0.76) * (0.65 + 0.35 * own), vec3<f32>(1.0), deep_ao);
            ao_tint = ao_tint * mix(vec3<f32>(1.0), cav_tint, clamp(cav * 0.55, 0.0, 0.72));
        }
        // The spill lights the surface, it is not paint: on black cloth it hardly shows.
        let takes = mix(vec3<f32>(1.0), clamp(col * 1.5, vec3<f32>(0.0), vec3<f32>(1.0)), cam.bank.w);
        col = col * ao_tint + gi.rgb * takes;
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
            let jitter = 0.5;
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
                    // Reject silhouettes where the binary search crossed empty depth.
                    let surface = textureSampleLevel(post_tex0, post_sampler, best_uv, 0.0).a;
                    let residual = abs(length(p0 + n0 * 0.03 + refl_dir * hi - cam.eye_pos.xyz) - surface);
                    hit = residual < 0.09 + 0.015 * hi;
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
                // Never pull colour across an unrelated foreground silhouette.
                let step_y = vec2<f32>(0.0, post_u.dir_and_thresh.y * 1.25);
                let centre = textureSampleLevel(post_tex0, post_sampler, hit_uv, 0.0);
                let up = textureSampleLevel(post_tex0, post_sampler, hit_uv + step_y, 0.0);
                let down = textureSampleLevel(post_tex0, post_sampler, hit_uv - step_y, 0.0);
                let tolerance = 0.04 + 0.015 * centre.a;
                let weights = 0.25 * (vec2<f32>(1.0) - smoothstep(vec2<f32>(0.0), vec2<f32>(tolerance),
                    abs(vec2<f32>(up.a, down.a) - centre.a)));
                let refl_col = finite_rgb((centre.rgb + weights.x * up.rgb + weights.y * down.rgb) / (1.0 + weights.x + weights.y));
                let confidence = smoothstep(0.12,0.25,refl_mask) * (1.0-smoothstep(22.0,28.0,d0))
                    * smoothstep(-0.25,-0.05,refl_dir.z) * (1.0-smoothstep(8.5,11.6,cur_t));
                let blend = clamp(refl_mask * fres * edge_fade * 0.68 * ssr_str * confidence, 0.0, 0.76);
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
    let contrast = abs(rgb_to_ycocg(cur.rgb).x - rgb_to_ycocg(hist_raw.rgb).x) / max(0.12, abs(mean.x));
    let reject = max(smoothstep(0.025, 0.12, depth_diff), smoothstep(0.22, 0.85, contrast));
    let blend = mix(clamp(alpha_base + vel_px * 0.025, alpha_base, 0.92), 1.0, reject);

    return vec4<f32>(finite_rgb(mix(hist_clamped, cur.rgb, blend)), d0);
}

// =============================================================================
// PASS 8: CINEMATIC 12-TAP GOLDEN-ANGLE BOKEH DEPTH OF FIELD (DoF)
// =============================================================================

@fragment
fn fs_dof(in: FullscreenOut) -> @location(0) vec4<f32> {
    let inv_res = post_u.dir_and_thresh.xy;
    let focus_d = max(post_u.dir_and_thresh.z, 1.5);
    let c0 = textureSample(post_tex0, post_sampler, in.uv);
    let d0 = clamp(c0.a, 0.2, 80.0);
    let bg_only = post_u.tone.z > 0.5;
    // The cinema night keeps its stars and far trees sharp (unless bg_only bokeh is requested).
    let dof_str = post_u.dir_and_thresh.w * select(1.0, 1.0 - cam.style.w, d0 >= 28.0 && !bg_only);
    var col = c0.rgb;

    if dof_str > 0.01 {
        let dead_band = select(max(focus_d * 0.28, 1.00), max(focus_d * 0.16, 0.65), bg_only);
        let d_off = select(max(abs(d0 - focus_d) - dead_band, 0.0), max((d0 - focus_d) - dead_band, 0.0), bg_only);
        let coc = clamp(d_off / max(focus_d * select(1.48, 1.15, bg_only), 2.5), 0.0, 1.0) * dof_str;
        if coc > 0.025 {
            let max_r = coc * select(8.2, 10.5, bg_only);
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
                let depth_ok = select(
                    select(
                        smoothstep(0.10, 0.45, clamp(max(abs(dn - focus_d) - dead_band, 0.0) / max(focus_d * 1.48, 3.0), 0.0, 1.0)),
                        1.0,
                        dn >= d0 - 0.55 || dn < focus_d - dead_band
                    ),
                    smoothstep(focus_d + dead_band * 0.75, focus_d + dead_band * 1.35, dn),
                    bg_only
                );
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

// Blender / OpenColorIO AgX highlight-preserving cinema curve converted back to linear for Rgba8UnormSrgb!
fn agx_filmic(val: vec3<f32>) -> vec3<f32> {
    let agx_in = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_out = mat3x3<f32>(
        vec3<f32>( 1.1968790, -0.0528969, -0.0529716),
        vec3<f32>(-0.0980209,  1.1519031, -0.0980435),
        vec3<f32>(-0.0990297, -0.0989612,  1.1510737),
    );
    var x = max(agx_in * max(val, vec3<f32>(1e-6)), vec3<f32>(1e-6));
    x = clamp((log2(x) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = x * x;
    let x4 = x2 * x2;
    let y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    let srgb_out = clamp(agx_out * clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    // Convert AgX sRGB display output back to linear so hardware Rgba8UnormSrgb encodes ONCE (velvety deep blacks!)
    return vec3<f32>(safe_pow(srgb_out.r, 2.2), safe_pow(srgb_out.g, 2.2), safe_pow(srgb_out.b, 2.2));
}

// Adaptive cinema grade: lush lavender shadows at twilight, clean bright neutral-sky shadows in anime daylight!
fn studio_grade(c: vec3<f32>) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sh_mask = safe_pow(clamp(1.0 - luma, 0.0, 1.0), 2.2);
    let hi_mask = safe_pow(clamp(luma, 0.0, 1.0), 1.6);
    let daylight = smoothstep(0.60, 0.85, cam.sky_color.b) * smoothstep(1.50, 1.90, cam.sun_dir.w);
    let sh_tint = mix(vec3<f32>(0.012, 0.004, 0.034), vec3<f32>(0.003, 0.006, 0.014), daylight);
    var mapped = c + mix(sh_tint, vec3<f32>(0.002, 0.002, 0.003), step(0.5, cam.style.x)) * sh_mask;
    mapped = mapped * mix(vec3<f32>(1.0), vec3<f32>(1.035, 1.010, 0.975), hi_mask);
    let lum2 = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3<f32>(lum2), mapped, 1.12), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Picture of the soft light: colours stay as they were chosen and only the brightest ones roll off.
fn soft_grade(c_in: vec3<f32>) -> vec3<f32> {
    let start = 0.70;
    var c = max(c_in, vec3<f32>(0.0)) * 1.22;
    let peak = max(c.r, max(c.g, c.b));
    if peak > start {
        let room = 1.0 - start;
        let top = 1.0 - room * room / (peak + room - start);
        let pale = 1.0 - 1.0 / (0.16 * (peak - top) + 1.0);
        c = mix(c * top / peak, vec3<f32>(top), pale);
    }
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = mix(vec3<f32>(luma), c, 1.14) + vec3<f32>(0.0045, 0.004, 0.0055) * (1.0 - luma);
    return clamp(c * vec3<f32>(1.012, 1.0, 0.982), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Subtle cinema night split-grade: cool obsidian shadows, clean silver highlights and film grain.
fn cinema_grade(c: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    let sh_mask = safe_pow(clamp(1.0 - dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0), 2.2);
    let grain = (ign(px + vec2<f32>(cam.eye_pos.w * 47.0, cam.eye_pos.w * 83.0)) - 0.5) * 0.011;
    return clamp(c + vec3<f32>(0.001, 0.003, 0.009) * sh_mask + vec3<f32>(grain), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Picture as it always was, at any point of it.
fn photo(uv: vec2<f32>, px: vec2<f32>) -> vec3<f32> {
    let hdr = finite_rgb(textureSampleLevel(post_tex0, post_sampler, uv, 0.0).rgb) * post_u.tone.x;
    if post_u.tone.w < 0.5 {
        // Only map the HDR range. The sRGB output attachment does the single display encoding.
        // Authored flat ink comes directly from the pre-light surface, even in fog and sun shafts.
        let coverage = clamp(-kind_at(uv) * 2.0, 0.0, 1.0);
        var neutral = aces_filmic(hdr);
        // Keep the soft lighting authored in ISCO sets, independently of camera FX.
        if post_u.tone.w < -0.5 && cam.bank.w > 0.0 {
            neutral = mix(neutral,soft_grade(hdr),cam.bank.w);
        }
        if coverage <= 0.0 { return neutral; }
        let paint = finite_rgb(textureSampleLevel(post_tex3, post_sampler, uv, 0.0).rgb) * post_u.tone.x;
        return mix(neutral, clamp(paint, vec3<f32>(0.0), vec3<f32>(1.0)), coverage);
    }
    let bloom = finite_rgb(textureSampleLevel(post_tex1, post_sampler, uv, 0.0).rgb) * post_u.dir_and_thresh.w;
    let cinema = cam.style.w;
    var mapped = studio_grade(aces_filmic(hdr + bloom));
    if cinema > 0.0 {
        mapped = mix(mapped, cinema_grade(agx_filmic(hdr + bloom), px), cinema);
    }
    if cam.bank.w > 0.0 {
        mapped = mix(mapped, soft_grade(hdr + bloom * 0.45), cam.bank.w);
    }
    // Crayon reaches the screen in its own colour.
    let painted = clamp(-kind_at(uv) * 2.0, 0.0, 1.0);
    if painted > 0.0 {
        mapped = mix(mapped, clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)), painted);
    }
    return mapped;
}

fn kind_at(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(post_tex2, post_sampler, uv, 0.0).a;
}

fn far_at(uv: vec2<f32>) -> f32 {
    return clamp(textureSampleLevel(post_tex3, post_sampler, uv, 0.0).a, 0.15, 80.0);
}

fn grey_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Hand-drawn outlines. x = around whatever is crayon, y = around everything.
fn outlines(uv0: vec2<f32>, width: f32) -> vec2<f32> {
    let size = post_u.dir_and_thresh.xy;
    let t = floor(cam.eye_pos.w * 8.0);
    let q = uv0 * vec2<f32>(size.x / size.y, 1.0);
    // The hand trembles, and presses more in some places.
    let wander = vec2<f32>(vnoise2(q * 17.0 + vec2<f32>(t * 3.1, 0.0)), vnoise2(q * 17.0 + vec2<f32>(9.0, t * 2.3))) - 0.5;
    let uv = uv0 + wander * 0.0042 * vec2<f32>(size.y / size.x, 1.0);
    let r = width * (0.75 + 0.6 * vnoise2(q * 9.0 + vec2<f32>(t, 4.0))) * size.y / 1080.0 / size;
    let c = textureSampleLevel(post_tex2, post_sampler, uv, 0.0);
    let d = far_at(uv);
    let n = oct_decode(c.rg);
    let mine = clamp(-c.a * 4.0 - 3.0, 0.0, 1.0);
    var rim = 0.0;
    var crease = 0.0;
    var step_away = 0.0;
    var dirs = array<vec2<f32>, 4>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.71, 0.71), vec2<f32>(0.71, -0.71));
    for (var i = 0; i < 4; i = i + 1) {
        let a = uv + dirs[i] * r;
        let b = uv - dirs[i] * r;
        let ga = textureSampleLevel(post_tex2, post_sampler, a, 0.0);
        let gb = textureSampleLevel(post_tex2, post_sampler, b, 0.0);
        rim = max(rim, max(abs(clamp(-ga.a * 4.0 - 3.0, 0.0, 1.0) - mine), abs(clamp(-gb.a * 4.0 - 3.0, 0.0, 1.0) - mine)));
        crease = max(crease, 1.0 - dot(oct_decode(ga.rg), oct_decode(gb.rg)));
        crease = max(crease, 1.0 - dot(n, oct_decode(gb.rg)));
        step_away = max(step_away, abs(far_at(a) + far_at(b) - 2.0 * d));
    }
    let solid = max(smoothstep(0.035, 0.09, step_away / d), smoothstep(0.38, 0.75, crease)) * step(c.a, 40.0);
    // Flat crayon drawings already have their lines.
    let own = step(-0.8, c.a) * step(c.a, -0.2);
    return vec2<f32>(max(rim, solid * mine), solid * (1.0 - own));
}

// Thin dark details, such as the eyes and mouth of a face, that shapes alone do not tell.
fn details(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> f32 {
    let r = 5.0 / 1080.0 * vec2<f32>(post_u.dir_and_thresh.y / post_u.dir_and_thresh.x, 1.0);
    let around = grey_of(photo(uv + vec2<f32>(r.x, 0.0), px)) + grey_of(photo(uv - vec2<f32>(r.x, 0.0), px)) + grey_of(photo(uv + vec2<f32>(0.0, r.y), px)) + grey_of(photo(uv - vec2<f32>(0.0, r.y), px));
    let near = smoothstep(26.0, 14.0, far_at(uv));
    return smoothstep(0.10, 0.24, safe_pow(around * 0.25, 0.4545) - safe_pow(grey_of(c), 0.4545)) * near;
}

// Colour as a child sees it: hue without its light.
fn pure(c: vec3<f32>) -> vec3<f32> {
    let top = max(max(c.r, c.g), max(c.b, 0.02));
    let hue = c / top;
    return clamp(mix(vec3<f32>(grey_of(hue)), hue, 1.45), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn on_paper(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let k = 1080.0 / post_u.dir_and_thresh.y;
    let p = px * k;
    let far = far_at(uv) > 60.0;
    let tone = safe_pow(grey_of(c), 0.4545);
    let fibre = vnoise2(p * 0.9) * 0.05 + vnoise2(p * 0.07) * 0.04;
    var sheet = PAPER - vec3<f32>(fibre);
    let rule = smoothstep(1.6, 0.6, abs(fract(p.y / 44.0) - 0.5) * 44.0);
    sheet = mix(sheet, vec3<f32>(0.42, 0.62, 0.83), rule * 0.55);
    let dark = clamp(1.0 - tone * 1.25, 0.0, 1.0);
    var cover = max(hatch(px, dark), smoothstep(0.32, 0.16, tone));
    // Skies and bright walls are left almost blank.
    cover = cover * select(smoothstep(1.02, 0.70, tone), 0.28, far);
    // What is black in the picture is pressed hard with the black crayon.
    let ink_col = mix(pure(c) * mix(0.92, 0.42, dark), vec3<f32>(0.02, 0.02, 0.03), smoothstep(0.30, 0.16, tone));
    let line = max(outlines(uv, 2.0).y, details(uv, px, c));
    return mix(mix(sheet, ink_col, cover), vec3<f32>(0.012, 0.012, 0.02), line * 0.94);
}

fn as_comic(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let tone = safe_pow(grey_of(c), 0.4545);
    let steps = floor(tone * 4.0 + 0.5) / 4.0;
    let flat_c = pure(c) * safe_pow(clamp(steps * 1.12 + 0.05, 0.0, 1.0), 2.2);
    var col = clamp(mix(flat_c, c * 1.15, 0.22), vec3<f32>(0.0), vec3<f32>(1.0));
    let k = 1080.0 / post_u.dir_and_thresh.y;
    let q = mat2x2<f32>(0.7071, 0.7071, -0.7071, 0.7071) * (px * k) / 9.0;
    let dot_r = length(fract(q) - 0.5);
    let shade = clamp((0.62 - tone) * 1.5, 0.0, 0.62);
    col = col * mix(1.0, 0.42, smoothstep(shade + 0.06, shade - 0.06, dot_r));
    let line = max(outlines(uv, 2.6).y, details(uv, px, c) * 0.9);
    return mix(col, vec3<f32>(0.006, 0.005, 0.012), line);
}

fn as_pixels(uv: vec2<f32>) -> vec3<f32> {
    let size = post_u.dir_and_thresh.xy;
    let cell = max(floor(min(size.x, size.y) / 150.0 + 0.5), 2.0);
    let at = floor(uv * size / cell);
    let c = photo((at + 0.5) * cell / size, at);
    let bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    var table = bayer;
    let i = u32(at.x) % 4u + (u32(at.y) % 4u) * 4u;
    let shown = vec3<f32>(safe_pow(c.r, 0.4545), safe_pow(c.g, 0.4545), safe_pow(c.b, 0.4545));
    let bright = mix(vec3<f32>(grey_of(shown)), shown, 1.35);
    let q = clamp(floor(bright * 6.0 + table[i] / 16.0) / 6.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let inside = fract(uv * size / cell);
    let gap = 1.0 - 0.10 * step(0.82, max(inside.x, inside.y));
    return vec3<f32>(safe_pow(q.r, 2.2), safe_pow(q.g, 2.2), safe_pow(q.b, 2.2)) * gap;
}

fn on_screen(uv0: vec2<f32>, px: vec2<f32>) -> vec3<f32> {
    let t = cam.eye_pos.w;
    let size = post_u.dir_and_thresh.xy;
    let m = uv0 - 0.5;
    var uv = 0.5 + m * (1.0 + 0.10 * dot(m, m));
    // A band of bad signal runs down the picture.
    let band = smoothstep(0.05, 0.0, abs(uv.y - fract(t * 0.23)));
    let tear = (hash21(vec2<f32>(floor(uv.y * 130.0), floor(t * 15.0))) - 0.5) * band * 0.035;
    uv.x = uv.x + tear;
    let split = 0.0022 + band * 0.004;
    var c = vec3<f32>(photo(uv + vec2<f32>(split, 0.0), px).r, photo(uv, px).g, photo(uv - vec2<f32>(split, 0.0), px).b);
    let g = grey_of(c);
    c = mix(vec3<f32>(g), c, 0.45) * vec3<f32>(0.78, 1.10, 1.02) * 1.15;
    let line = 0.80 + 0.20 * sin(uv.y * 1080.0 * 0.95);
    let noise = (ign(px + vec2<f32>(t * 61.0, t * 97.0)) - 0.5) * 0.05;
    let border = smoothstep(0.52, 0.40, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
    return clamp((c * line + vec3<f32>(noise + band * 0.05)) * mix(0.15, 1.0, border), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn as_blueprint(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let p = px * 1080.0 / post_u.dir_and_thresh.y;
    let thin = max(smoothstep(1.3, 0.4, abs(fract(p.x / 27.0) - 0.5) * 27.0), smoothstep(1.3, 0.4, abs(fract(p.y / 27.0) - 0.5) * 27.0));
    let thick = max(smoothstep(2.0, 0.8, abs(fract(p.x / 135.0) - 0.5) * 135.0), smoothstep(2.0, 0.8, abs(fract(p.y / 135.0) - 0.5) * 135.0));
    let tone = safe_pow(grey_of(c), 0.4545);
    var col = vec3<f32>(0.010, 0.060, 0.215) + vec3<f32>(0.03, 0.075, 0.13) * tone + vec3<f32>(0.018, 0.034, 0.055) * thin + vec3<f32>(0.03, 0.055, 0.085) * thick;
    col = col + vec3<f32>(0.05, 0.10, 0.15) * hatch(px, 0.0) * smoothstep(0.55, 0.85, tone);
    return mix(col, vec3<f32>(0.86, 0.94, 1.0), max(outlines(uv, 1.7).y, details(uv, px, c)) * 0.95);
}

fn as_ink(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let tone = safe_pow(grey_of(c), 0.4545);
    let p = px * 1080.0 / post_u.dir_and_thresh.y;
    let sheet = PAPER - vec3<f32>(vnoise2(p * 0.8) * 0.045);
    let lines = smoothstep(0.10, -0.10, abs(fract((p.x + p.y) / 10.0) - 0.5) - (0.50 - tone) * 1.15);
    var col = mix(sheet, vec3<f32>(0.008), max(lines * step(tone, 0.50), smoothstep(0.26, 0.20, tone)));
    let hue = pure(c);
    // Skin and wood are reddish too: only a pure red counts.
    let red = smoothstep(0.72, 0.84, hue.r - max(hue.g, hue.b)) * smoothstep(0.10, 0.22, tone);
    col = mix(col, vec3<f32>(0.78, 0.018, 0.022) * mix(0.55, 1.0, smoothstep(0.25, 0.6, tone)), red);
    return mix(col, vec3<f32>(0.006), max(outlines(uv, 2.4).y, details(uv, px, c)));
}

fn as_neon(uv: vec2<f32>, px: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let line = outlines(uv, 1.6).y;
    let halo = outlines(uv, 6.5).y * 0.5 + outlines(uv, 13.0).y * 0.25;
    let along = 0.5 + 0.5 * sin(uv.y * 5.0 + uv.x * 3.0 + cam.eye_pos.w * 1.6);
    let glow = mix(mix(vec3<f32>(0.02, 0.85, 1.0), vec3<f32>(1.0, 0.05, 0.62), along), pure(c), 0.35);
    // Lit signs and numbers stay readable.
    let top = max(c.r, max(c.g, c.b));
    let signs = c * smoothstep(0.55, 0.85, top) * smoothstep(0.55, 0.85, top - min(c.r, min(c.g, c.b))) * 0.85;
    return clamp(c * vec3<f32>(0.10, 0.09, 0.20) + vec3<f32>(0.004, 0.003, 0.014) + signs + glow * halo * 0.55 + mix(glow, vec3<f32>(1.0), 0.45) * line, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Part of the picture the style already covers.
fn covered(uv: vec2<f32>, px: vec2<f32>) -> f32 {
    let a = post_u.look.y;
    if a >= 0.999 { return 1.0; }
    let size = post_u.dir_and_thresh.xy;
    let q = uv * vec2<f32>(size.x / size.y, 1.0);
    let how = i32(post_u.look.z + 0.5);
    if how == 0 {
        // Broad strokes that go and come back from the top to the bottom.
        let bend = (vnoise2(q * 3.0) - 0.5) * 0.09;
        let row = (uv.y * 0.93 + uv.x * 0.16 + bend) * 9.0;
        let id = floor(row);
        let along = select(uv.x, 1.0 - uv.x, i32(id) % 2 != 0);
        let mine = a * 11.6 - id - 0.4;
        let ragged = (vnoise2(vec2<f32>(q.x * 14.0, q.y * 90.0)) - 0.5) * 0.24;
        return smoothstep(-0.03, 0.03, mine - along - ragged);
    }
    if how == 1 {
        let edge = uv.x * 0.8 + uv.y * 0.2 + (fbm2(q * vec2<f32>(5.0, 11.0)) - 0.5) * 0.22;
        return smoothstep(-0.006, 0.006, a * 1.34 - 0.17 - edge);
    }
    if how == 2 {
        let d = length((uv - 0.5) * vec2<f32>(size.x / size.y, 1.0)) + (vnoise2(q * 9.0) - 0.5) * 0.05;
        return smoothstep(-0.008, 0.008, a * (0.5 * length(vec2<f32>(size.x / size.y, 1.0)) + 0.06) - d);
    }
    return a;
}

fn stylized(uv: vec2<f32>, px: vec2<f32>, plain: vec3<f32>) -> vec3<f32> {
    var m = covered(uv, px);
    let who = i32(post_u.look.w + 0.5);
    if who != 0 {
        let person = smoothstep(2.9, 3.9, kind_at(uv));
        m = m * select(person, 1.0 - person, who == 1);
    }
    // A drawing already is crayon: on paper it stays as it was drawn.
    let kind = kind_at(uv);
    if m <= 0.0 || (i32(post_u.look.x + 0.5) == 1 && kind < -0.02 && kind > -0.75) { return plain; }
    var c = plain;
    switch i32(post_u.look.x + 0.5) {
        case 1: { c = on_paper(uv, px, plain); }
        case 2: { c = as_comic(uv, px, plain); }
        case 3: { c = as_pixels(uv); }
        case 4: { c = on_screen(uv, px); }
        case 5: { c = as_blueprint(uv, px, plain); }
        case 6: { c = as_ink(uv, px, plain); }
        case 7: { c = as_neon(uv, px, plain); }
        case 8: { c = vec3<f32>(dot(plain,vec3<f32>(0.2126,0.7152,0.0722))); }
        case 9: {
            let y = dot(plain,vec3<f32>(0.2126,0.7152,0.0722));
            c = mix(vec3<f32>(0.008,0.026,0.082),vec3<f32>(1.0,0.71,0.33),sqrt(clamp(y,0.0,1.0)));
        }
        default: {}
    }
    return mix(plain, c, m);
}

// Crisp, ultra-thin material-tinted stylized outline (zero wobble, distance-attenuated).
fn crisp_ink(uv: vec2<f32>, strength: f32, mapped: vec3<f32>) -> vec3<f32> {
    let d = far_at(uv);
    let dist_fade = 1.0 - smoothstep(14.0, 28.0, d);
    if dist_fade <= 0.001 { return mapped; }
    let size = post_u.dir_and_thresh.xy;
    let px = (1.05 * (size.y / 1080.0)) / max(size, vec2<f32>(1.0));
    let c = textureSampleLevel(post_tex2, post_sampler, uv, 0.0);
    let n = oct_decode(c.rg);
    let is_actor = step(3.5, c.a);
    var sil = 0.0;
    var crease = 0.0;
    var actor_edge = 0.0;
    var dirs = array<vec2<f32>, 4>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.71, 0.71), vec2<f32>(0.71, -0.71));
    for (var i = 0; i < 4; i = i + 1) {
        let a = clamp(uv + dirs[i] * px, vec2<f32>(0.001), vec2<f32>(0.999));
        let b = clamp(uv - dirs[i] * px, vec2<f32>(0.001), vec2<f32>(0.999));
        let ga = textureSampleLevel(post_tex2, post_sampler, a, 0.0);
        let gb = textureSampleLevel(post_tex2, post_sampler, b, 0.0);
        let da = far_at(a);
        let db = far_at(b);
        sil = max(sil, abs(da + db - 2.0 * d) / max(d, 0.35));
        let ca = 1.0 - dot(n, oct_decode(ga.rg));
        let cb = 1.0 - dot(n, oct_decode(gb.rg));
        crease = max(crease, max(ca, cb));
        actor_edge = max(actor_edge, max(abs(step(3.5, ga.a) - is_actor), abs(step(3.5, gb.a) - is_actor)));
    }
    let e_sil = smoothstep(0.055, 0.14, sil);
    let e_crease = smoothstep(0.50, 0.92, crease) * mix(0.42, 0.78, is_actor);
    let e_actor = actor_edge * 0.95;
    let edge = clamp(max(max(e_sil, e_crease), e_actor) * dist_fade * strength * 0.78, 0.0, 0.82);
    let ink_tint = mapped * mapped * 0.24 + vec3<f32>(0.015, 0.012, 0.022);
    return mix(mapped, ink_tint, edge);
}

fn tone_result(in: FullscreenOut) -> vec4<f32> {
    let cinema = cam.style.w;
    var mapped = photo(in.uv, in.pos.xy);
    if cam.polish.z > 0.001 {
        mapped = crisp_ink(in.uv, cam.polish.z, mapped);
    }
    if post_u.tone.w > 0.5 && (kind_at(in.uv) < -0.02 || kind_at(in.uv + vec2<f32>(0.0, 4.0) / post_u.dir_and_thresh.xy) < -0.02 || kind_at(in.uv - vec2<f32>(0.0, 4.0) / post_u.dir_and_thresh.xy) < -0.02 || kind_at(in.uv + vec2<f32>(4.0, 0.0) / post_u.dir_and_thresh.xy) < -0.02 || kind_at(in.uv - vec2<f32>(4.0, 0.0) / post_u.dir_and_thresh.xy) < -0.02) {
        mapped = mix(mapped, vec3<f32>(0.012, 0.012, 0.02), outlines(in.uv, 2.3).x * 0.95);
    }
    if post_u.look.x > 0.5 && post_u.look.y > 0.0 {
        return vec4<f32>(stylized(in.uv, in.pos.xy, mapped), 1.0);
    }

    let vig_str = post_u.tone.z * (1.0 - cam.bank.w);
    if vig_str > 0.001 {
        let d = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.32, 1.12);
        let vig = 1.0 - clamp(dot(d, d) * vig_str, 0.0, mix(0.17, 0.28, cinema));
        mapped = mapped * vig;
    }

    return vec4<f32>(mapped, 1.0);
}

@fragment
fn fs_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    return tone_result(in);
}

@fragment
fn fs_master(in: FullscreenOut) -> @location(0) vec4<f32> {
    // RGB10A2 is UNORM. Encode the transfer once, before quantisation.
    let c = clamp(tone_result(in).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let srgb = select(12.92*c, 1.055*pow(c,vec3<f32>(1.0/2.4))-0.055, c > vec3<f32>(0.0031308));
    return vec4<f32>(srgb, 1.0);
}

@fragment
fn fs_alpha(in: FullscreenOut) -> @location(0) vec4<f32> {
    // Remove the sky using the centre sample's linear depth, never a chroma key.
    let depth = textureLoad(post_tex3, vec2<i32>(in.pos.xy), 0).a;
    return select(tone_result(in), vec4<f32>(0.0), depth >= 79.99);
}
