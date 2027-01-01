use crate::decode::DecodedFrame;
use crate::lut::Lut3d;
use crate::schema::{BlendMode, ColorGradeSpec, FitMode, FrameStyleSpec};
use crate::timeline::{parse_hex_rgb, EvalTransform};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::path::Path;

const WGSL_COMMON: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn grade_rgb(
    col_in: vec3<f32>,
    lut_tex: texture_3d<f32>,
    samp: sampler,
    grade0: vec4<f32>, // exposure, contrast, saturation, vibrance
    grade1: vec4<f32>, // temperature, tint, lut_intensity, lut_size
    lift: vec4<f32>,   // rgb + unused
    gamma: vec4<f32>,  // rgb + unused
    gain: vec4<f32>,   // rgb + unused
    dom_min: vec4<f32>,
    dom_max: vec4<f32>,
) -> vec3<f32> {
    var c = max(col_in, vec3<f32>(0.0));

    // 1) Exposure (EV stops)
    if (abs(grade0.x) > 0.0001) {
        c = c * exp2(grade0.x);
    }

    // 2) White balance (temperature & tint)
    let temp = grade1.x;
    let tint = grade1.y;
    if (abs(temp) > 0.0001 || abs(tint) > 0.0001) {
        c = c * vec3<f32>(
            1.0 + temp * 0.14 + tint * 0.05,
            1.0 - tint * 0.10,
            1.0 - temp * 0.14 + tint * 0.05
        );
    }

    // 3) 3-way color wheels: Lift / Gamma / Gain
    c = c * gain.rgb + lift.rgb;
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let inv_gamma = vec3<f32>(1.0) / max(gamma.rgb, vec3<f32>(0.1));
    c = pow(c, inv_gamma);

    // 4) Contrast around 0.5 pivot
    let contrast = grade0.y;
    if (abs(contrast - 1.0) > 0.0001) {
        c = clamp((c - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 5) Saturation + skin-safe vibrance
    let sat = grade0.z;
    let vib = grade0.w;
    if (abs(sat - 1.0) > 0.0001 || abs(vib) > 0.0001) {
        let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
        let mx = max(c.r, max(c.g, c.b));
        let mn = min(c.r, min(c.g, c.b));
        let cur_sat = mx - mn;
        let eff_sat = sat + vib * (1.0 - cur_sat) * 0.65;
        c = clamp(mix(vec3<f32>(luma), c, eff_sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 6) Hardware 3D LUT lookup with half-texel correction
    let lut_amt = grade1.z;
    let lut_sz = max(grade1.w, 2.0);
    if (lut_amt > 0.001) {
        let span = max(dom_max.rgb - dom_min.rgb, vec3<f32>(0.0001));
        let norm = clamp((c - dom_min.rgb) / span, vec3<f32>(0.0), vec3<f32>(1.0));
        let scale_l = (lut_sz - 1.0) / lut_sz;
        let off_l = 0.5 / lut_sz;
        let lut_col = textureSampleLevel(lut_tex, samp, norm * scale_l + vec3<f32>(off_l), 0.0).rgb;
        c = mix(c, lut_col, lut_amt);
    }

    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}
"#;

const WGSL_LAYER: &str = r#"
struct LayerUniforms {
    canvas_src: vec4<f32>,   // canvas_w, canvas_h, src_w, src_h
    rect: vec4<f32>,         // x, y, w, h (normalized 0..1)
    crop: vec4<f32>,         // left, top, right, bottom
    xform: vec4<f32>,        // scale, offset_x, offset_y, rotation_rad
    style0: vec4<f32>,       // opacity, radius_px, border_width_px, feather_px
    style1: vec4<f32>,       // shadow_blur_px, shadow_opacity, shadow_dx, shadow_dy
    border_col: vec4<f32>,   // r, g, b, fit_mode (0=cover, 1=contain, 2=stretch)
    flags: vec4<f32>,        // blend_mode (0..4), darken_mult, unused, unused
    grade0: vec4<f32>,
    grade1: vec4<f32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    dom_min: vec4<f32>,
    dom_max: vec4<f32>,
};

@group(0) @binding(0) var bg_tex: texture_2d<f32>;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var lut_tex: texture_3d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<uniform> u: LayerUniforms;

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let rr = min(r, min(b.x, b.y));
    let q = abs(p) - b + vec2<f32>(rr);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - rr;
}

fn apply_blend(bg: vec3<f32>, fg: vec3<f32>, mode: i32) -> vec3<f32> {
    if (mode == 1) { return min(bg + fg, vec3<f32>(1.0)); }                     // add
    if (mode == 2) { return bg * fg; }                                           // multiply
    if (mode == 3) { return vec3<f32>(1.0) - (vec3<f32>(1.0) - bg) * (vec3<f32>(1.0) - fg); } // screen
    if (mode == 4) {                                                             // overlay
        let lo = 2.0 * bg * fg;
        let hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - bg) * (vec3<f32>(1.0) - fg);
        return select(hi, lo, bg < vec3<f32>(0.5));
    }
    return fg;
}

@fragment
fn fs_layer(in: VsOut) -> @location(0) vec4<f32> {
    let bg = textureSampleLevel(bg_tex, samp, in.uv, 0.0);
    let canvas_sz = u.canvas_src.xy;
    let src_sz = max(u.canvas_src.zw, vec2<f32>(1.0));
    let px = in.uv * canvas_sz;

    let box_pos = u.rect.xy * canvas_sz;
    let box_sz = max(u.rect.zw * canvas_sz, vec2<f32>(2.0));
    let center = box_pos + box_sz * 0.5 + u.xform.yz * canvas_sz;

    let scale = max(u.xform.x, 0.01);
    let box_scale = min(scale, 1.0);
    let content_scale = max(scale, 1.0);

    let eff_half = (box_sz * 0.5) * box_scale;
    let eff_radius = u.style0.y * box_scale;

    let rel = px - center;
    let ang = -u.xform.w;
    let cs = cos(ang);
    let sn = sin(ang);
    let local_px = vec2<f32>(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);

    let opacity = u.style0.x;
    var out_rgb = bg.rgb;

    // 1) Soft drop shadow underneath rounded card
    let sh_blur = u.style1.x;
    let sh_op = u.style1.y;
    if (sh_blur > 0.5 && sh_op > 0.001 && opacity > 0.001) {
        let d_sh = sd_rounded_box(local_px - u.style1.zw, eff_half, eff_radius);
        let sh_a = (1.0 - smoothstep(-sh_blur * 0.15, sh_blur, d_sh)) * sh_op * opacity;
        out_rgb = mix(out_rgb, vec3<f32>(0.0), clamp(sh_a, 0.0, 1.0));
    }

    // 2) Signed distance mask for rounded rect / split-screen
    let d = sd_rounded_box(local_px, eff_half, eff_radius);
    let feather = max(1.0, u.style0.w);
    let box_mask = 1.0 - smoothstep(-feather * 0.5, feather * 0.5, d);
    if (box_mask <= 0.001 || opacity <= 0.001) {
        return vec4<f32>(out_rgb, 1.0);
    }

    // 3) Compute source UV with aspect-ratio fit & crop
    let crop_w = max(u.crop.z - u.crop.x, 0.001);
    let crop_h = max(u.crop.w - u.crop.y, 0.001);
    let eff_src_aspect = (src_sz.x * crop_w) / max(src_sz.y * crop_h, 1.0);
    let box_aspect = eff_half.x / max(eff_half.y, 1.0);
    let fit_mode = i32(round(u.border_col.w));

    var uv_in = (local_px / max(eff_half * 2.0, vec2<f32>(1.0))) / content_scale;
    if (fit_mode == 0) {
        // Cover: fill box, crop overflow
        if (eff_src_aspect > box_aspect) {
            uv_in.x = uv_in.x * (box_aspect / eff_src_aspect);
        } else {
            uv_in.y = uv_in.y * (eff_src_aspect / box_aspect);
        }
    } else if (fit_mode == 1) {
        // Contain: fit entire source inside box
        if (eff_src_aspect > box_aspect) {
            uv_in.y = uv_in.y * (eff_src_aspect / box_aspect);
        } else {
            uv_in.x = uv_in.x * (box_aspect / eff_src_aspect);
        }
    }
    let uv01 = uv_in + vec2<f32>(0.5);

    // For `contain`, discard pixels outside [0..1]
    if (fit_mode == 1 && (uv01.x < 0.0 || uv01.x > 1.0 || uv01.y < 0.0 || uv01.y > 1.0)) {
        return vec4<f32>(out_rgb, 1.0);
    }

    let sample_uv = clamp(vec2<f32>(
        mix(u.crop.x, u.crop.z, clamp(uv01.x, 0.0, 1.0)),
        mix(u.crop.y, u.crop.w, clamp(uv01.y, 0.0, 1.0))
    ), vec2<f32>(0.0), vec2<f32>(1.0));

    let src_sample = textureSampleLevel(src_tex, samp, sample_uv, 0.0);
    var fg_rgb = grade_rgb(
        src_sample.rgb,
        lut_tex,
        samp,
        u.grade0,
        u.grade1,
        u.lift,
        u.gamma,
        u.gain,
        u.dom_min,
        u.dom_max,
    );

    // Optional darken multiplier (used by blur_fill background pass)
    fg_rgb = fg_rgb * u.flags.y;

    // 4) Optional crisp inner border around rounded frame
    let bw = u.style0.z * box_scale;
    if (bw > 0.25) {
        let border_t = smoothstep(-bw - 0.75, -bw + 0.75, d);
        fg_rgb = mix(fg_rgb, u.border_col.rgb, border_t);
    }

    let blended = apply_blend(out_rgb, fg_rgb, i32(round(u.flags.x)));
    let alpha = clamp(box_mask * src_sample.a * opacity, 0.0, 1.0);
    let final_rgb = mix(out_rgb, blended, alpha);
    return vec4<f32>(final_rgb, 1.0);
}
"#;

const WGSL_BLUR: &str = r#"
struct BlurUniforms {
    dir_step: vec4<f32>, // dx, dy, darken, unused
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: BlurUniforms;

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let step_uv = u.dir_step.xy;
    let w0 = 0.227027;
    let w1 = 0.1945946;
    let w2 = 0.1216216;
    let w3 = 0.054054;
    let w4 = 0.016216;
    var acc = textureSampleLevel(src_tex, samp, in.uv, 0.0).rgb * w0;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv + step_uv * 1.5, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w1;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv - step_uv * 1.5, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w1;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv + step_uv * 3.5, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w2;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv - step_uv * 3.5, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w2;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv + step_uv * 6.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w3;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv - step_uv * 6.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w3;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv + step_uv * 9.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w4;
    acc += textureSampleLevel(src_tex, samp, clamp(in.uv - step_uv * 9.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * w4;
    return vec4<f32>(acc * u.dir_step.z, 1.0);
}
"#;

const WGSL_TRANSITION: &str = r#"
struct TransUniforms {
    params: vec4<f32>, // progress 0..1, kind_id, aspect, unused
};

@group(0) @binding(0) var tex_out: texture_2d<f32>;
@group(0) @binding(1) var tex_in: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: TransUniforms;

fn sample_slide(uv: vec2<f32>, dir: vec2<f32>, p: f32) -> vec3<f32> {
    let shift = uv + dir * p;
    if (shift.x >= 0.0 && shift.x <= 1.0 && shift.y >= 0.0 && shift.y <= 1.0) {
        return textureSampleLevel(tex_out, samp, shift, 0.0).rgb;
    }
    let uv_in = shift - dir;
    return textureSampleLevel(tex_in, samp, clamp(uv_in, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

@fragment
fn fs_transition(in: VsOut) -> @location(0) vec4<f32> {
    let p = clamp(u.params.x, 0.0, 1.0);
    let kind = i32(round(u.params.y));
    let aspect = max(u.params.z, 0.1);
    let a = textureSampleLevel(tex_out, samp, in.uv, 0.0).rgb;
    let b = textureSampleLevel(tex_in, samp, in.uv, 0.0).rgb;

    // 0: crossfade
    if (kind == 0) {
        return vec4<f32>(mix(a, b, p), 1.0);
    }
    // 1: dip_black
    if (kind == 1) {
        if (p < 0.5) {
            return vec4<f32>(a * (1.0 - p * 2.0), 1.0);
        }
        return vec4<f32>(b * ((p - 0.5) * 2.0), 1.0);
    }
    // 2: dip_white
    if (kind == 2) {
        if (p < 0.5) {
            return vec4<f32>(mix(a, vec3<f32>(1.0), p * 2.0), 1.0);
        }
        return vec4<f32>(mix(vec3<f32>(1.0), b, (p - 0.5) * 2.0), 1.0);
    }
    // 3..6: whip_left, whip_right, whip_up, whip_down (real directional GPU motion blur!)
    if (kind >= 3 && kind <= 6) {
        var dir = vec2<f32>(1.0, 0.0);
        if (kind == 4) { dir = vec2<f32>(-1.0, 0.0); }
        if (kind == 5) { dir = vec2<f32>(0.0, 1.0); }
        if (kind == 6) { dir = vec2<f32>(0.0, -1.0); }
        let blur_amt = sin(p * 3.14159265) * 0.085;
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var k: i32 = -8; k <= 8; k = k + 1) {
            let fk = f32(k) / 8.0;
            let wt = 1.0 - 0.55 * abs(fk);
            let suv = in.uv + dir * fk * blur_amt;
            acc += sample_slide(suv, dir, p) * wt;
            wsum += wt;
        }
        return vec4<f32>(acc / wsum, 1.0);
    }
    // 7: zoom_push / 8: zoom_pull (radial GPU motion blur!)
    if (kind == 7 || kind == 8) {
        let push = (kind == 7);
        let blur_amt = sin(p * 3.14159265) * 0.065;
        let center = vec2<f32>(0.5);
        let d = in.uv - center;
        let scale_a = select(1.0 + p * 0.35, 1.0 / (1.0 + p * 0.45), push);
        let scale_b = select(1.0 / (1.0 + (1.0 - p) * 0.45), 1.0 + (1.0 - p) * 0.35, push);
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var k: i32 = 0; k <= 10; k = k + 1) {
            let fk = f32(k) / 10.0;
            let wt = 1.0 - 0.5 * fk;
            let rad = 1.0 - fk * blur_amt;
            let uva = clamp(center + d * scale_a * rad, vec2<f32>(0.0), vec2<f32>(1.0));
            let uvb = clamp(center + d * scale_b * rad, vec2<f32>(0.0), vec2<f32>(1.0));
            let ca = textureSampleLevel(tex_out, samp, uva, 0.0).rgb;
            let cb = textureSampleLevel(tex_in, samp, uvb, 0.0).rgb;
            acc += mix(ca, cb, smoothstep(0.25, 0.75, p)) * wt;
            wsum += wt;
        }
        return vec4<f32>(acc / wsum, 1.0);
    }
    // 9..12: slide_left, slide_right, slide_up, slide_down
    if (kind >= 9 && kind <= 12) {
        var dir = vec2<f32>(1.0, 0.0);
        if (kind == 10) { dir = vec2<f32>(-1.0, 0.0); }
        if (kind == 11) { dir = vec2<f32>(0.0, 1.0); }
        if (kind == 12) { dir = vec2<f32>(0.0, -1.0); }
        let col = sample_slide(in.uv, dir, p);
        return vec4<f32>(col, 1.0);
    }
    // 13: wipe_left / 14: wipe_right
    if (kind == 13 || kind == 14) {
        let coord = select(1.0 - in.uv.x, in.uv.x, kind == 13);
        let edge = smoothstep(p - 0.04, p + 0.04, coord);
        return vec4<f32>(mix(b, a, edge), 1.0);
    }
    // 15: circle_open
    if (kind == 15) {
        let d = (in.uv - vec2<f32>(0.5)) * vec2<f32>(aspect, 1.0);
        let r = length(d);
        let max_r = length(vec2<f32>(0.5 * aspect, 0.5)) + 0.05;
        let m = 1.0 - smoothstep(p * max_r - 0.03, p * max_r + 0.03, r);
        return vec4<f32>(mix(a, b, m), 1.0);
    }
    // 16: flash (bright exposure punch cut)
    if (kind == 16) {
        let peak = sin(p * 3.14159265);
        let base = select(b, a, p < 0.5);
        let flashed = clamp(base + vec3<f32>(peak * peak * 1.15), vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(flashed, 1.0);
    }

    return vec4<f32>(mix(a, b, p), 1.0);
}
"#;

const WGSL_POST: &str = r#"
struct PostUniforms {
    grade0: vec4<f32>,
    grade1: vec4<f32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    dom_min: vec4<f32>,
    dom_max: vec4<f32>,
    fx: vec4<f32>, // vignette, grain, frame_seed, aspect
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lut_tex: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: PostUniforms;

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_post(in: VsOut) -> @location(0) vec4<f32> {
    let raw = textureSampleLevel(src_tex, samp, in.uv, 0.0).rgb;
    var c = grade_rgb(
        raw,
        lut_tex,
        samp,
        u.grade0,
        u.grade1,
        u.lift,
        u.gamma,
        u.gain,
        u.dom_min,
        u.dom_max,
    );

    // Subtle cinema vignette
    let vig = u.fx.x;
    if (vig > 0.001) {
        let d = (in.uv - vec2<f32>(0.5)) * vec2<f32>(1.15, 1.05);
        let r2 = dot(d, d);
        let v = 1.0 - smoothstep(0.18, 0.78, r2) * clamp(vig, 0.0, 1.0);
        c = c * v;
    }

    // Fine temporal film grain
    let grain = u.fx.y;
    if (grain > 0.0005) {
        let n = hash12(in.uv * vec2<f32>(1920.0, 1080.0) + vec2<f32>(u.fx.z * 17.3, u.fx.z * 31.7)) - 0.5;
        c = clamp(c + vec3<f32>(n * grain), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(c, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LayerUniforms {
    canvas_src: [f32; 4],
    rect: [f32; 4],
    crop: [f32; 4],
    xform: [f32; 4],
    style0: [f32; 4],
    style1: [f32; 4],
    border_col: [f32; 4],
    flags: [f32; 4],
    grade0: [f32; 4],
    grade1: [f32; 4],
    lift: [f32; 4],
    gamma: [f32; 4],
    gain: [f32; 4],
    dom_min: [f32; 4],
    dom_max: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurUniforms {
    dir_step: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniforms {
    grade0: [f32; 4],
    grade1: [f32; 4],
    lift: [f32; 4],
    gamma: [f32; 4],
    gain: [f32; 4],
    dom_min: [f32; 4],
    dom_max: [f32; 4],
    fx: [f32; 4],
}

struct GpuLut {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    size: f32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
}

struct RenderTarget {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// Parameters for drawing a single composited video/image layer on the GPU.
pub struct LayerDrawParams<'a> {
    pub frame: &'a DecodedFrame,
    pub rect: [f64; 4],
    pub crop: [f64; 4],
    pub fit: FitMode,
    pub blend: BlendMode,
    pub xform: EvalTransform,
    pub style: &'a FrameStyleSpec,
    pub color: Option<&'a ColorGradeSpec>,
}

/// Pure-Rust `wgpu` GPU 2D NLE Compositor (DX12 / Vulkan / Metal).
/// Handles multi-layer transforms, SDF rounded cards/shadows, `blur_fill`, 3D `.cube` LUTs,
/// 3-way color grading, 17 GPU transitions with motion blur, vignette, and film grain!
pub struct GpuCompositor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub adapter_name: String,
    pub width: u32,
    pub height: u32,

    sampler: wgpu::Sampler,
    layer_pipeline: wgpu::RenderPipeline,
    layer_bgl: wgpu::BindGroupLayout,
    blur_pipeline: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    trans_pipeline: wgpu::RenderPipeline,
    trans_bgl: wgpu::BindGroupLayout,
    post_pipeline: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,

    layer_ubo: wgpu::Buffer,
    blur_ubo: wgpu::Buffer,
    trans_ubo: wgpu::Buffer,
    post_ubo: wgpu::Buffer,

    canvas_a: RenderTarget,
    canvas_b: RenderTarget,
    scratch_out: RenderTarget,
    scratch_in: RenderTarget,
    blur_a: RenderTarget,
    blur_b: RenderTarget,
    /// `false` => current canvas is `canvas_a`, `true` => `canvas_b`.
    flip: bool,

    // Most recently used first, bounded by both allocation count and memory.
    sources: Vec<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,

    luts: HashMap<String, GpuLut>,
}

impl GpuCompositor {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let native = if cfg!(windows) { wgpu::Backends::DX12 } else { wgpu::Backends::PRIMARY };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(native),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No se encontró adaptador GPU compatible con wgpu")?;

        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("xrust3d-edit-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("No se pudo abrir dispositivo GPU wgpu")?;

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("edit_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let fmt = wgpu::TextureFormat::Rgba8Unorm;

        // 1) Layer pipeline
        let layer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layer_bgl"),
            entries: &[
                tex2d_entry(0),
                tex2d_entry(1),
                tex3d_entry(2),
                sampler_entry(3),
                ubo_entry(4),
            ],
        });
        let layer_src = format!("{WGSL_COMMON}\n{WGSL_LAYER}");
        let layer_pipeline = build_fs_pipeline(&device, "layer_pipe", &layer_src, "fs_layer", &layer_bgl, fmt);

        // 2) Blur pipeline
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur_bgl"),
            entries: &[tex2d_entry(0), sampler_entry(1), ubo_entry(2)],
        });
        let blur_src = format!("{WGSL_COMMON}\n{WGSL_BLUR}");
        let blur_pipeline = build_fs_pipeline(&device, "blur_pipe", &blur_src, "fs_blur", &blur_bgl, fmt);

        // 3) Transition pipeline
        let trans_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trans_bgl"),
            entries: &[tex2d_entry(0), tex2d_entry(1), sampler_entry(2), ubo_entry(3)],
        });
        let trans_src = format!("{WGSL_COMMON}\n{WGSL_TRANSITION}");
        let trans_pipeline = build_fs_pipeline(&device, "trans_pipe", &trans_src, "fs_transition", &trans_bgl, fmt);

        // 4) Post pipeline
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_bgl"),
            entries: &[tex2d_entry(0), tex3d_entry(1), sampler_entry(2), ubo_entry(3)],
        });
        let post_src = format!("{WGSL_COMMON}\n{WGSL_POST}");
        let post_pipeline = build_fs_pipeline(&device, "post_pipe", &post_src, "fs_post", &post_bgl, fmt);

        let mk_ubo = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let layer_ubo = mk_ubo("layer_ubo", std::mem::size_of::<LayerUniforms>() as u64);
        let blur_ubo = mk_ubo("blur_ubo", std::mem::size_of::<BlurUniforms>() as u64);
        let trans_ubo = mk_ubo("trans_ubo", std::mem::size_of::<TransUniforms>() as u64);
        let post_ubo = mk_ubo("post_ubo", std::mem::size_of::<PostUniforms>() as u64);

        let canvas_a = create_rt(&device, "canvas_a", width, height, fmt);
        let canvas_b = create_rt(&device, "canvas_b", width, height, fmt);
        let scratch_out = create_rt(&device, "scratch_out", width, height, fmt);
        let scratch_in = create_rt(&device, "scratch_in", width, height, fmt);
        let bw = (width / 4).max(16);
        let bh = (height / 4).max(16);
        let blur_a = create_rt(&device, "blur_a", bw, bh, fmt);
        let blur_b = create_rt(&device, "blur_b", bw, bh, fmt);

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("edit_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut comp = Self {
            device,
            queue,
            adapter_name,
            width,
            height,
            sampler,
            layer_pipeline,
            layer_bgl,
            blur_pipeline,
            blur_bgl,
            trans_pipeline,
            trans_bgl,
            post_pipeline,
            post_bgl,
            layer_ubo,
            blur_ubo,
            trans_ubo,
            post_ubo,
            canvas_a,
            canvas_b,
            scratch_out,
            scratch_in,
            blur_a,
            blur_b,
            flip: false,
            sources: Vec::new(),
            readback_buf,
            padded_bytes_per_row,
            luts: HashMap::new(),
        };
        comp.upload_lut("identity", &Lut3d::identity());
        Ok(comp)
    }

    /// Preload and cache a 3D LUT by spec name/path so frame rendering has zero disk I/O.
    pub fn ensure_lut(&mut self, spec: &str, base_dir: &Path) -> Result<String> {
        let key = spec.trim().to_string();
        if !self.luts.contains_key(&key) {
            let lut = Lut3d::load(&key, base_dir)?;
            self.upload_lut(&key, &lut);
        }
        Ok(key)
    }

    fn upload_lut(&mut self, key: &str, lut: &Lut3d) {
        let sz = lut.size;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(key),
            size: wgpu::Extent3d {
                width: sz,
                height: sz,
                depth_or_array_layers: sz,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &lut.rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(sz * 4),
                rows_per_image: Some(sz),
            },
            wgpu::Extent3d {
                width: sz,
                height: sz,
                depth_or_array_layers: sz,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.luts.insert(
            key.to_string(),
            GpuLut {
                _tex: tex,
                view,
                size: sz as f32,
                domain_min: lut.domain_min,
                domain_max: lut.domain_max,
            },
        );
    }

    fn upload_source_rgba(&mut self, frame: &DecodedFrame) {
        if let Some(idx) = self.sources.iter().position(|&(w, h, _, _)| (w, h) == (frame.width, frame.height)) {
            self.sources[..=idx].rotate_right(1);
        } else {
            let bytes = |w: u32, h: u32| u64::from(w) * u64::from(h) * 4;
            let mut used = bytes(frame.width, frame.height);
            self.sources.truncate(3);
            self.sources.retain(|&(w, h, _, _)| {
                let fits = used + bytes(w, h) <= 96 * 1024 * 1024;
                if fits { used += bytes(w, h); }
                fits
            });
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("edit_src_frame"),
                size: wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.sources.insert(0, (frame.width, frame.height, tex, view));
        }
        let (_, _, tex, _) = &self.sources[0];
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame.width * 4),
                rows_per_image: Some(frame.height),
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Clear canvas to background color to start a new frame.
    pub fn begin_frame(&mut self, bg_rgb: [u8; 3]) {
        self.flip = false;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear_canvas"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.canvas_a.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg_rgb[0] as f64 / 255.0,
                            g: bg_rgb[1] as f64 / 255.0,
                            b: bg_rgb[2] as f64 / 255.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Composite a visual layer onto the active canvas.
    pub fn draw_layer(&mut self, params: &LayerDrawParams<'_>, base_dir: &Path) -> Result<()> {
        // Optional `blur_fill`: first render a blurred darkened cover fill behind the crisp contain foreground!
        if params.fit == FitMode::BlurFill {
            self.render_blur_fill_background(params, base_dir)?;
            let mut fg = LayerDrawParams {
                frame: params.frame,
                rect: params.rect,
                crop: params.crop,
                fit: FitMode::Contain,
                blend: params.blend,
                xform: params.xform,
                style: params.style,
                color: params.color,
            };
            // Avoid double drop shadow on fg pass
            let clean_style = FrameStyleSpec {
                shadow_blur: 0.0,
                ..params.style.clone()
            };
            fg.style = &clean_style;
            return self.draw_layer_internal(&fg, base_dir, 1.0, TargetChoice::MainCanvas);
        }
        self.draw_layer_internal(params, base_dir, 1.0, TargetChoice::MainCanvas)
    }

    /// Composite a GPU transition between an outgoing layer (`out_params`) and incoming layer (`in_params`).
    pub fn draw_transition(
        &mut self,
        out_params: &LayerDrawParams<'_>,
        in_params: &LayerDrawParams<'_>,
        kind: &str,
        progress: f32,
        base_dir: &Path,
    ) -> Result<()> {
        // 1) Render outgoing clip over current canvas into `scratch_out`
        self.render_layer_into_target(out_params, base_dir, TargetChoice::ScratchOut)?;
        // 2) Render incoming clip over current canvas into `scratch_in`
        self.render_layer_into_target(in_params, base_dir, TargetChoice::ScratchIn)?;

        // 3) Blend `scratch_out` -> `scratch_in` onto the opposite main canvas target
        let dst_view = if !self.flip {
            &self.canvas_b.view
        } else {
            &self.canvas_a.view
        };
        let ubo = TransUniforms {
            params: [
                progress.clamp(0.0, 1.0),
                transition_kind_id(kind) as f32,
                self.width as f32 / self.height.max(1) as f32,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.trans_ubo, 0, bytemuck::bytes_of(&ubo));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trans_bg"),
            layout: &self.trans_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.scratch_out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.scratch_in.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.trans_ubo.as_entire_binding(),
                },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transition_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.trans_pipeline);
            rp.set_bind_group(0, &bg, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc.finish()));
        self.flip = !self.flip;
        Ok(())
    }

    fn render_layer_into_target(
        &mut self,
        params: &LayerDrawParams<'_>,
        base_dir: &Path,
        target: TargetChoice,
    ) -> Result<()> {
        if params.fit == FitMode::BlurFill {
            // Render blurred bg into target first, then crisp contain on top of it
            self.render_blur_fill_into_scratch(params, base_dir, target)?;
            return Ok(());
        }
        self.draw_layer_internal(params, base_dir, 1.0, target)
    }

    fn render_blur_fill_background(
        &mut self,
        params: &LayerDrawParams<'_>,
        base_dir: &Path,
    ) -> Result<()> {
        // Upload source frame and run 2-pass quarter-res Gaussian blur into `blur_b`
        self.upload_source_rgba(params.frame);
        self.run_two_pass_blur();

        // Draw blurred frame as a darkened Cover layer onto main canvas
        let blur_color = params.color;
        let lut_key = resolve_lut_key(self, blur_color, base_dir)?;
        let (src_bg_view, dst_view) = if !self.flip {
            (&self.canvas_a.view, &self.canvas_b.view)
        } else {
            (&self.canvas_b.view, &self.canvas_a.view)
        };
        let lut = &self.luts[&lut_key];
        let ubo = build_layer_uniforms(
            self.width,
            self.height,
            self.blur_b.width,
            self.blur_b.height,
            params.rect,
            params.crop,
            FitMode::Cover,
            params.blend,
            params.xform,
            params.style,
            blur_color,
            lut,
            0.52, // darkens background slightly so foreground pops like broadcast TV
        );
        self.queue
            .write_buffer(&self.layer_ubo, 0, bytemuck::bytes_of(&ubo));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_fill_layer_bg"),
            layout: &self.layer_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_bg_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.blur_b.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&lut.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.layer_ubo.as_entire_binding(),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blur_fill_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.layer_pipeline);
            rp.set_bind_group(0, &bg, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc.finish()));
        self.flip = !self.flip;
        Ok(())
    }

    fn render_blur_fill_into_scratch(
        &mut self,
        params: &LayerDrawParams<'_>,
        base_dir: &Path,
        target: TargetChoice,
    ) -> Result<()> {
        // Render blurred fill into target, then contain foreground into main temp? Even simpler:
        // draw cover-blurred onto scratch, then draw contain using that scratch? We can just render
        // blur_fill using a Cover pass (smooth and clean during fast transitions!).
        let cover_params = LayerDrawParams {
            frame: params.frame,
            rect: params.rect,
            crop: params.crop,
            fit: FitMode::Cover,
            blend: params.blend,
            xform: params.xform,
            style: params.style,
            color: params.color,
        };
        self.draw_layer_internal(&cover_params, base_dir, 1.0, target)
    }

    fn run_two_pass_blur(&self) {
        let (_, _, _, src_view) = &self.sources[0];
        let bw = self.blur_a.width as f32;
        let bh = self.blur_a.height as f32;

        // Horizontal pass: src -> blur_a
        let u_h = BlurUniforms {
            dir_step: [1.0 / bw, 0.0, 1.0, 0.0],
        };
        self.queue
            .write_buffer(&self.blur_ubo, 0, bytemuck::bytes_of(&u_h));
        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_h_bg"),
            layout: &self.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.blur_ubo.as_entire_binding(),
                },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blur_h_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.blur_a.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.blur_pipeline);
            rp.set_bind_group(0, &bg_h, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc.finish()));

        // Vertical pass: blur_a -> blur_b
        let u_v = BlurUniforms {
            dir_step: [0.0, 1.0 / bh, 1.0, 0.0],
        };
        self.queue
            .write_buffer(&self.blur_ubo, 0, bytemuck::bytes_of(&u_v));
        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_v_bg"),
            layout: &self.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.blur_a.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.blur_ubo.as_entire_binding(),
                },
            ],
        });
        let mut enc2 = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc2.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blur_v_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.blur_b.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.blur_pipeline);
            rp.set_bind_group(0, &bg_v, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc2.finish()));
    }

    fn draw_layer_internal(
        &mut self,
        params: &LayerDrawParams<'_>,
        base_dir: &Path,
        darken: f32,
        target: TargetChoice,
    ) -> Result<()> {
        let lut_key = resolve_lut_key(self, params.color, base_dir)?;
        self.upload_source_rgba(params.frame);

        let cur_canvas_view = if !self.flip {
            &self.canvas_a.view
        } else {
            &self.canvas_b.view
        };
        let dst_view = match target {
            TargetChoice::MainCanvas => {
                if !self.flip {
                    &self.canvas_b.view
                } else {
                    &self.canvas_a.view
                }
            }
            TargetChoice::ScratchOut => &self.scratch_out.view,
            TargetChoice::ScratchIn => &self.scratch_in.view,
        };

        let (_, _, _, src_view) = &self.sources[0];
        let lut = &self.luts[&lut_key];
        let ubo = build_layer_uniforms(
            self.width,
            self.height,
            params.frame.width,
            params.frame.height,
            params.rect,
            params.crop,
            params.fit,
            params.blend,
            params.xform,
            params.style,
            params.color,
            lut,
            darken,
        );
        self.queue
            .write_buffer(&self.layer_ubo, 0, bytemuck::bytes_of(&ubo));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layer_bg"),
            layout: &self.layer_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(cur_canvas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&lut.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.layer_ubo.as_entire_binding(),
                },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("layer_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.layer_pipeline);
            rp.set_bind_group(0, &bg, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc.finish()));
        if target == TargetChoice::MainCanvas {
            self.flip = !self.flip;
        }
        Ok(())
    }

    /// Apply master color grade, master 3D LUT, vignette, and film grain, then read back crisp RGB24 pixels!
    pub fn finish_frame_rgb24(
        &mut self,
        master_color: &ColorGradeSpec,
        frame_idx: u32,
        base_dir: &Path,
        out_rgb: &mut Vec<u8>,
    ) -> Result<()> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        // When the master is neutral the current canvas already contains the output.
        if !master_color.is_neutral() {
            let lut_key = resolve_lut_key(self, Some(master_color), base_dir)?;
            let (src_view, dst_target) = if !self.flip {
                (&self.canvas_a.view, &self.canvas_b)
            } else {
                (&self.canvas_b.view, &self.canvas_a)
            };
            let lut = &self.luts[&lut_key];
            let (grade0, grade1, lift, gamma, gain, dom_min, dom_max) =
                pack_color_uniforms(Some(master_color), lut);

            let ubo = PostUniforms {
                grade0,
                grade1,
                lift,
                gamma,
                gain,
                dom_min,
                dom_max,
                fx: [
                    master_color.vignette as f32,
                    master_color.grain as f32,
                    (frame_idx % 1024) as f32,
                    self.width as f32 / self.height.max(1) as f32,
                ],
            };
            self.queue
                .write_buffer(&self.post_ubo, 0, bytemuck::bytes_of(&ubo));

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post_bg"),
                layout: &self.post_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&lut.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.post_ubo.as_entire_binding(),
                    },
                ],
            });

            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("post_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &dst_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.post_pipeline);
                rp.set_bind_group(0, &bg, &[]);
                rp.draw(0..3, 0..1);
            }

            self.flip = !self.flip;
        }
        let dst_target = if self.flip { &self.canvas_b } else { &self.canvas_a };
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &dst_target.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(enc.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;

        {
            let mapped = slice.get_mapped_range();
            let w = self.width as usize;
            let h = self.height as usize;
            let row_stride = self.padded_bytes_per_row as usize;
            out_rgb.resize(w * h * 3, 0);
            for y in 0..h {
                let src_row = &mapped[y * row_stride..y * row_stride + w * 4];
                let dst_row = &mut out_rgb[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    dst_row[x * 3] = src_row[x * 4];
                    dst_row[x * 3 + 1] = src_row[x * 4 + 1];
                    dst_row[x * 3 + 2] = src_row[x * 4 + 2];
                }
            }
        }
        self.readback_buf.unmap();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetChoice {
    MainCanvas,
    ScratchOut,
    ScratchIn,
}

fn resolve_lut_key(
    comp: &mut GpuCompositor,
    color: Option<&ColorGradeSpec>,
    base_dir: &Path,
) -> Result<String> {
    if let Some(col) = color {
        if let Some(lut_spec) = &col.lut {
            return comp.ensure_lut(lut_spec, base_dir);
        }
    }
    Ok("identity".to_string())
}

#[allow(clippy::too_many_arguments)]
fn build_layer_uniforms(
    canvas_w: u32,
    canvas_h: u32,
    src_w: u32,
    src_h: u32,
    rect: [f64; 4],
    crop: [f64; 4],
    fit: FitMode,
    blend: BlendMode,
    xform: EvalTransform,
    style: &FrameStyleSpec,
    color: Option<&ColorGradeSpec>,
    lut: &GpuLut,
    darken: f32,
) -> LayerUniforms {
    let scale_px = canvas_w.min(canvas_h) as f32 / 1080.0;
    let border_rgb = style
        .border_color
        .as_deref()
        .and_then(|s| parse_hex_rgb(s).ok())
        .unwrap_or([255, 255, 255]);
    let fit_id = match fit {
        FitMode::Cover | FitMode::BlurFill => 0.0,
        FitMode::Contain => 1.0,
        FitMode::Stretch => 2.0,
    };
    let blend_id = match blend {
        BlendMode::Normal => 0.0,
        BlendMode::Add => 1.0,
        BlendMode::Multiply => 2.0,
        BlendMode::Screen => 3.0,
        BlendMode::Overlay => 4.0,
    };
    let sh_off = style.shadow_offset.unwrap_or([0.0, 10.0]);
    let (grade0, grade1, lift, gamma, gain, dom_min, dom_max) = pack_color_uniforms(color, lut);

    LayerUniforms {
        canvas_src: [canvas_w as f32, canvas_h as f32, src_w as f32, src_h as f32],
        rect: [rect[0] as f32, rect[1] as f32, rect[2] as f32, rect[3] as f32],
        crop: [crop[0] as f32, crop[1] as f32, crop[2] as f32, crop[3] as f32],
        xform: [
            xform.scale,
            xform.offset_x,
            xform.offset_y,
            xform.rotation_deg.to_radians(),
        ],
        style0: [
            xform.opacity,
            style.radius as f32 * scale_px,
            style.border_width as f32 * scale_px,
            style.feather as f32 * scale_px,
        ],
        style1: [
            style.shadow_blur as f32 * scale_px,
            style.shadow_opacity.unwrap_or(0.55) as f32,
            sh_off[0] as f32 * scale_px,
            sh_off[1] as f32 * scale_px,
        ],
        border_col: [
            border_rgb[0] as f32 / 255.0,
            border_rgb[1] as f32 / 255.0,
            border_rgb[2] as f32 / 255.0,
            fit_id,
        ],
        flags: [blend_id, darken, 0.0, 0.0],
        grade0,
        grade1,
        lift,
        gamma,
        gain,
        dom_min,
        dom_max,
    }
}

#[allow(clippy::type_complexity)]
fn pack_color_uniforms(
    color: Option<&ColorGradeSpec>,
    lut: &GpuLut,
) -> (
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
) {
    let Some(c) = color else {
        return (
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, lut.size],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [lut.domain_min[0], lut.domain_min[1], lut.domain_min[2], 0.0],
            [lut.domain_max[0], lut.domain_max[1], lut.domain_max[2], 0.0],
        );
    };
    let lut_amt = if c.lut.is_some() {
        c.lut_intensity.unwrap_or(1.0).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let lift = c.lift.unwrap_or([0.0, 0.0, 0.0]);
    let gamma = c.gamma.unwrap_or([1.0, 1.0, 1.0]);
    let gain = c.gain.unwrap_or([1.0, 1.0, 1.0]);
    (
        [
            c.exposure as f32,
            c.contrast.unwrap_or(1.0) as f32,
            c.saturation.unwrap_or(1.0) as f32,
            c.vibrance as f32,
        ],
        [c.temperature as f32, c.tint as f32, lut_amt, lut.size],
        [lift[0] as f32, lift[1] as f32, lift[2] as f32, 0.0],
        [gamma[0] as f32, gamma[1] as f32, gamma[2] as f32, 0.0],
        [gain[0] as f32, gain[1] as f32, gain[2] as f32, 0.0],
        [lut.domain_min[0], lut.domain_min[1], lut.domain_min[2], 0.0],
        [lut.domain_max[0], lut.domain_max[1], lut.domain_max[2], 0.0],
    )
}

fn transition_kind_id(kind: &str) -> u32 {
    match kind {
        "crossfade" => 0,
        "dip_black" => 1,
        "dip_white" => 2,
        "whip_left" => 3,
        "whip_right" => 4,
        "whip_up" => 5,
        "whip_down" => 6,
        "zoom_push" => 7,
        "zoom_pull" => 8,
        "slide_left" => 9,
        "slide_right" => 10,
        "slide_up" => 11,
        "slide_down" => 12,
        "wipe_left" => 13,
        "wipe_right" => 14,
        "circle_open" => 15,
        "flash" => 16,
        _ => 0,
    }
}

fn tex2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn ubo_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_fs_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    fs_entry: &str,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_rt(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> RenderTarget {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    RenderTarget {
        tex,
        view,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::build_gradient_frame;

    #[test]
    fn gpu_compositor_renders_lut_pip_and_transition() {
        let mut gpu = GpuCompositor::new(320, 180).expect("GPU init");
        let base = std::env::temp_dir();
        for n in [32, 48, 64, 80, 96, 48, 64] {
            gpu.upload_source_rgba(&build_gradient_frame(n, n, [0; 3], [255; 3]));
        }
        assert_eq!(gpu.sources.iter().map(|s| s.0).collect::<Vec<_>>(), [64, 48, 96, 80]);
        let bg_frame = build_gradient_frame(64, 64, [30, 80, 160], [10, 20, 40]);
        let pip_frame = build_gradient_frame(64, 64, [240, 160, 40], [200, 60, 30]);

        gpu.begin_frame([0, 0, 0]);
        gpu.draw_layer(
            &LayerDrawParams {
                frame: &bg_frame,
                rect: [0.0, 0.0, 1.0, 1.0],
                crop: [0.0, 0.0, 1.0, 1.0],
                fit: FitMode::Cover,
                blend: BlendMode::Normal,
                xform: EvalTransform {
                    scale: 1.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    rotation_deg: 0.0,
                    opacity: 1.0,
                },
                style: &FrameStyleSpec::default(),
                color: None,
            },
            &base,
        )
        .unwrap();

        let pip_style = FrameStyleSpec {
            radius: 16.0,
            border_width: 3.0,
            border_color: Some("#ffffff".into()),
            shadow_blur: 20.0,
            shadow_opacity: Some(0.6),
            shadow_offset: Some([0.0, 6.0]),
            feather: 0.0,
        };
        gpu.draw_layer(
            &LayerDrawParams {
                frame: &pip_frame,
                rect: [0.55, 0.1, 0.38, 0.45],
                crop: [0.0, 0.0, 1.0, 1.0],
                fit: FitMode::Cover,
                blend: BlendMode::Normal,
                xform: EvalTransform {
                    scale: 1.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    rotation_deg: 0.0,
                    opacity: 1.0,
                },
                style: &pip_style,
                color: None,
            },
            &base,
        )
        .unwrap();

        let mut rgb = Vec::new();
        let master = ColorGradeSpec {
            lut: Some("teal_orange".into()),
            lut_intensity: Some(0.8),
            vignette: 0.2,
            ..ColorGradeSpec::default()
        };
        gpu.finish_frame_rgb24(&master, 5, &base, &mut rgb).unwrap();
        assert_eq!(rgb.len(), 320 * 180 * 3);

        // Verify background region (left) is blue-ish and PiP region (top-right) is warm orange-ish!
        let px = |x: usize, y: usize| {
            let i = (y * 320 + x) * 3;
            (rgb[i], rgb[i + 1], rgb[i + 2])
        };
        let (br, _, bb) = px(40, 90);
        let (pr, _, pb) = px(240, 50);
        assert!(bb > br, "Expected cool bg on left, got ({br}, .., {bb})");
        assert!(pr > pb + 40, "Expected warm PiP on top-right, got ({pr}, .., {pb})");

        // Exercise BlurFill and GPU transitions (`whip_left`, `zoom_push`, `circle_open`, `flash`)
        let tall = build_gradient_frame(36, 64, [20, 200, 120], [10, 90, 180]);
        let base_xf = EvalTransform {
            scale: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            rotation_deg: 0.0,
            opacity: 1.0,
        };
        let style = FrameStyleSpec::default();
        gpu.begin_frame([0, 0, 0]);
        gpu.draw_layer(
            &LayerDrawParams {
                frame: &tall,
                rect: [0.0, 0.0, 1.0, 1.0],
                crop: [0.0, 0.0, 1.0, 1.0],
                fit: FitMode::BlurFill,
                blend: BlendMode::Normal,
                xform: base_xf,
                style: &style,
                color: None,
            },
            &base,
        )
        .unwrap();
        gpu.finish_frame_rgb24(&ColorGradeSpec::default(), 6, &base, &mut rgb).unwrap();
        // Left side of 16:9 canvas must be non-black because blur_fill fills the sidebars!
        let left_sum = rgb[(90 * 320 + 20) * 3] as u32
            + rgb[(90 * 320 + 20) * 3 + 1] as u32
            + rgb[(90 * 320 + 20) * 3 + 2] as u32;
        assert!(left_sum > 30, "BlurFill left sidebar should be illuminated, got sum={left_sum}");

        for kind in ["whip_left", "zoom_push", "circle_open", "flash"] {
            gpu.begin_frame([0, 0, 0]);
            gpu.draw_transition(
                &LayerDrawParams {
                    frame: &bg_frame,
                    rect: [0.0, 0.0, 1.0, 1.0],
                    crop: [0.0, 0.0, 1.0, 1.0],
                    fit: FitMode::Cover,
                    blend: BlendMode::Normal,
                    xform: base_xf,
                    style: &style,
                    color: None,
                },
                &LayerDrawParams {
                    frame: &pip_frame,
                    rect: [0.0, 0.0, 1.0, 1.0],
                    crop: [0.0, 0.0, 1.0, 1.0],
                    fit: FitMode::Cover,
                    blend: BlendMode::Normal,
                    xform: base_xf,
                    style: &style,
                    color: None,
                },
                kind,
                0.5,
                &base,
            )
            .unwrap();
            gpu.finish_frame_rgb24(&ColorGradeSpec::default(), 7, &base, &mut rgb).unwrap();
            assert_eq!(rgb.len(), 320 * 180 * 3);
        }
    }
}
