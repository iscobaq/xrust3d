//! Procedural High-Resolution SVG -> RGBA8 Texture Generator for xRust3D V39 Anime Academy Style.
//!
//! Generates razor-sharp vector-antialiased 512x512 Roblox R6 patterned outfits, expressive anime
//! face decals, and 1024x256 architectural signage directly via `xrust3d_render2d::OverlayRenderer`
//! (zero external PNG assets, zero pixelation, uploaded straight to GPU `TextureCache`).
//!
//! R6 UV Box Layout (`mesh::r6_uv_box`, 512x512 canvas):
//!   - FRONT (-Y): x =   0..192  (u = 0.000..0.375)
//!   - BACK  (+Y): x = 192..384  (u = 0.375..0.750)
//!   - LEFT  (-X): x = 384..448  (u = 0.750..0.875)
//!   - RIGHT (+X): x = 448..512  (u = 0.875..1.000)
//!   - TOP   (+Z): y = 0..16, BOTTOM (-Z): y = 496..512

use anyhow::Result;
use std::fmt::Write;
use xrust3d_render2d::OverlayRenderer;

/// If `key` is a procedural `acad_tex:*` or `acad_face:*` texture, render it to `(w, h, rgba8)`!
pub fn try_generate_academy_texture(
    key: &str,
    renderer: &OverlayRenderer,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    if let Some((px, svg)) = crate::isco::texture_svg(key) {
        return Ok(Some((px, px, renderer.render_svg_to_rgba(&svg, px, px)?)));
    }
    if let Some(name) = key.strip_prefix("acad_tex:") {
        let (w, h, svg) = match name {
            "sign_practice_hall" => (1024, 256, svg_sign_practice_hall()),
            "mc_torso" => (512, 512, svg_mc_torso()),
            "mc_arm" => (512, 512, svg_mc_arm()),
            "mc_leg" => (512, 512, svg_mc_leg()),
            "ryu_torso" => (512, 512, svg_ryu_torso()),
            "ryu_arm" => (512, 512, svg_ryu_arm()),
            "ryu_leg" => (512, 512, svg_ryu_leg()),
            "sailor_torso" => (512, 512, svg_sailor_torso()),
            "sailor_arm" => (512, 512, svg_sailor_arm()),
            "sailor_leg" => (512, 512, svg_sailor_leg()),
            "plaid_red_torso" => (512, 512, svg_plaid_torso("#b91c1c", "#ef4444", "#111318")),
            "plaid_red_arm" => (512, 512, svg_plaid_arm("#b91c1c", "#ef4444", "#111318", "#f3c7a6")),
            "plaid_blue_torso" => (512, 512, svg_plaid_torso("#1d4ed8", "#3b82f6", "#0f172a")),
            "plaid_blue_arm" => (512, 512, svg_plaid_arm("#1d4ed8", "#3b82f6", "#0f172a", "#f2c6a2")),
            "varsity_torso" => (512, 512, svg_varsity_torso()),
            "varsity_arm" => (512, 512, svg_varsity_arm()),
            "orange_hoodie_torso" => (512, 512, svg_hoodie_torso("#ea580c", "#fb923c", "#ffffff")),
            "orange_hoodie_arm" => (512, 512, svg_hoodie_arm("#ea580c", "#c2410c", "#e8b994")),
            "goth_purple_torso" => (512, 512, svg_goth_purple_torso()),
            "goth_purple_arm" => (512, 512, svg_goth_purple_arm()),
            "dark_jeans" => (512, 512, svg_dark_jeans("#1e2433", "#3b82f6", "#e5e7eb")),
            _ => return Ok(None),
        };
        let rgba = renderer.render_svg_to_rgba(&svg, w, h)?;
        return Ok(Some((w, h, rgba)));
    }

    if let Some(hair) = key.strip_prefix("acad_hair:") {
        if let Some(svg) = svg_anime_hair_tex(hair) {
            let rgba = renderer.render_svg_to_rgba(&svg, 512, 512)?;
            return Ok(Some((512, 512, rgba)));
        }
    }

    if let Some(face) = key.strip_prefix("acad_face:") {
        if let Some(svg) = svg_anime_face(face) {
            let rgba = renderer.render_svg_to_rgba(&svg, 512, 512)?;
            return Ok(Some((512, 512, rgba)));
        }
    }

    Ok(None)
}

// =============================================================================
// ARCHITECTURAL SIGNAGE (1024 x 256)
// =============================================================================

fn svg_sign_practice_hall() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="256" viewBox="0 0 1024 256">
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#193368"/>
    <stop offset="100%" stop-color="#102148"/>
  </linearGradient>
</defs>
<rect x="0" y="0" width="1024" height="256" fill="#d9aa38"/>
<rect x="14" y="14" width="996" height="228" rx="6" fill="url(#bg)" stroke="#f6d878" stroke-width="5"/>
<text x="512" y="162" font-family="'Segoe UI Black','Arial Black',sans-serif" font-weight="900" font-size="104" letter-spacing="5" text-anchor="middle" fill="#09132b">PRACTICE HALL</text>
<text x="512" y="156" font-family="'Segoe UI Black','Arial Black',sans-serif" font-weight="900" font-size="104" letter-spacing="5" text-anchor="middle" fill="#ffffff">PRACTICE HALL</text>
</svg>"##
        .to_string()
}

// =============================================================================
// ROBLOX CLASSIC R6 OUTFIT TEXTURES (512 x 512)
// =============================================================================

/// MC: Sleek black zip jacket with luminous electric purple-violet ombre waist/side aura & crisp white zipper!
fn svg_mc_torso() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs>
  <linearGradient id="purp" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#12111a"/>
    <stop offset="52%" stop-color="#19132a"/>
    <stop offset="80%" stop-color="#6b1ee6"/>
    <stop offset="100%" stop-color="#b44cff"/>
  </linearGradient>
  <radialGradient id="glow" cx="50%" cy="85%" r="55%">
    <stop offset="0%" stop-color="#e09eff" stop-opacity="0.72"/>
    <stop offset="65%" stop-color="#7c1eff" stop-opacity="0.35"/>
    <stop offset="100%" stop-color="#12111a" stop-opacity="0"/>
  </radialGradient>
</defs>
<rect width="512" height="512" fill="url(#purp)"/>
<rect x="0" y="210" width="512" height="302" fill="url(#glow)"/>
<!-- Side vertical purple neon edge piping on Front (0..192) & Back (192..384) -->
<rect x="0" y="0" width="22" height="512" fill="#8b2cf5" opacity="0.52"/>
<rect x="170" y="0" width="22" height="512" fill="#8b2cf5" opacity="0.52"/>
<rect x="384" y="0" width="128" height="512" fill="#7c22eb" opacity="0.45"/>
<!-- Crisp central white jacket zipper & subtle collar seam on FRONT (center x=96) -->
<path d="M58 0 L96 58 L134 0" fill="#1e1b2c" stroke="#c48cff" stroke-width="4"/>
<line x1="96" y1="48" x2="96" y2="486" stroke="#f5f3ff" stroke-width="5"/>
<line x1="91" y1="48" x2="91" y2="486" stroke="#312e47" stroke-width="2" stroke-dasharray="6,6"/>
<line x1="101" y1="48" x2="101" y2="486" stroke="#312e47" stroke-width="2" stroke-dasharray="6,6"/>
<rect x="89" y="54" width="14" height="20" rx="3" fill="#e5e7eb"/>
<!-- Diagonal pocket seams + subtle jacket folds -->
<path d="M24 350 L72 396 M168 350 L120 396" stroke="#c89eff" stroke-width="3.5" opacity="0.7"/>
<path d="M26 260 Q96 276 166 260 M216 250 Q288 268 360 250" fill="none" stroke="#090710" stroke-width="6" opacity="0.45"/>
<!-- Bottom hem ribbing -->
<rect x="0" y="476" width="512" height="36" fill="#14111f" opacity="0.88"/>
<!-- Glowing violet stardust micro-dots -->
<circle cx="34" cy="410" r="3" fill="#ffffff" opacity="0.9"/>
<circle cx="58" cy="442" r="2.2" fill="#f0abfc" opacity="0.85"/>
<circle cx="144" cy="424" r="3.2" fill="#ffffff" opacity="0.9"/>
<circle cx="160" cy="382" r="2.4" fill="#e9d5ff" opacity="0.8"/>
<circle cx="240" cy="430" r="3" fill="#ffffff" opacity="0.85"/>
<circle cx="332" cy="412" r="2.8" fill="#f0abfc" opacity="0.85"/>
</svg>"##
        .to_string()
}

fn svg_mc_arm() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs>
  <linearGradient id="slv" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#171324"/>
    <stop offset="28%" stop-color="#5a18d6"/>
    <stop offset="56%" stop-color="#a83dff"/>
    <stop offset="76%" stop-color="#6416de"/>
    <stop offset="100%" stop-color="#2a104f"/>
  </linearGradient>
</defs>
<rect width="512" height="390" fill="url(#slv)"/>
<!-- Dark inner cuff + neon edge -->
<rect x="0" y="346" width="512" height="28" fill="#141122"/>
<rect x="0" y="340" width="512" height="6" fill="#e0a8ff" opacity="0.85"/>
<!-- Warm anime skin hand bottom (y = 374..512) -->
<rect x="0" y="374" width="512" height="138" fill="#f4cdb0"/>
<rect x="0" y="374" width="512" height="10" fill="#c79779" opacity="0.45"/>
<!-- Vertical sleeve crease shading + stardust energy -->
<path d="M96 40 L96 336 M288 40 L288 336" stroke="#ffffff" stroke-width="4" opacity="0.22"/>
<circle cx="62" cy="180" r="3" fill="#ffffff" opacity="0.9"/>
<circle cx="132" cy="240" r="2.5" fill="#f5d0fe" opacity="0.85"/>
<circle cx="88" cy="296" r="3.5" fill="#ffffff" opacity="0.9"/>
<circle cx="264" cy="212" r="3" fill="#ffffff" opacity="0.85"/>
</svg>"##
        .to_string()
}

fn svg_mc_leg() -> String {
    svg_dark_jeans("#171922", "#8b5cf6", "#d4d8e2")
}

/// Ryu: Rich crimson-maroon satin hoodie crisscrossed with sharp glowing white anime lightning cracks!
fn svg_ryu_torso() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs>
  <linearGradient id="crim" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#9e111b"/>
    <stop offset="55%" stop-color="#7c0a12"/>
    <stop offset="100%" stop-color="#4c050a"/>
  </linearGradient>
</defs>
<rect width="512" height="512" fill="url(#crim)"/>
<!-- Satin vertical shadow folds & hoodie kangaroo pocket -->
<rect x="0" y="0" width="24" height="512" fill="#2e0306" opacity="0.45"/>
<rect x="168" y="0" width="24" height="512" fill="#2e0306" opacity="0.45"/>
<path d="M36 334 L156 334 L172 456 L20 456 Z" fill="#63080f" stroke="#3b0408" stroke-width="4" opacity="0.72"/>
<path d="M62 0 Q96 42 130 0" fill="#260306" stroke="#b91c1c" stroke-width="4"/>
<!-- Jagged white anime lightning cracks (double pass: pink aura + razor white core!) -->
<g fill="none" stroke-linecap="round" stroke-linejoin="round">
  <g stroke="#ff8fa3" stroke-width="11" opacity="0.52">
    <polyline points="18,62 56,128 38,162 88,238 66,276 124,368 106,422 146,478"/>
    <polyline points="164,46 128,118 148,154 96,216 138,284 176,340"/>
    <polyline points="222,74 268,144 246,198 312,282 288,354 342,442"/>
    <polyline points="354,60 310,148 334,202 274,292 224,398"/>
    <polyline points="402,88 430,180 408,260 440,380"/>
    <polyline points="464,66 492,160 470,270 498,400"/>
  </g>
  <g stroke="#ffffff" stroke-width="4.8">
    <polyline points="18,62 56,128 38,162 88,238 66,276 124,368 106,422 146,478"/>
    <polyline points="56,128 96,112 114,88"/>
    <polyline points="164,46 128,118 148,154 96,216 138,284 176,340"/>
    <polyline points="96,216 54,232 24,268"/>
    <polyline points="222,74 268,144 246,198 312,282 288,354 342,442"/>
    <polyline points="354,60 310,148 334,202 274,292 224,398"/>
    <polyline points="402,88 430,180 408,260 440,380"/>
    <polyline points="464,66 492,160 470,270 498,400"/>
  </g>
</g>
<!-- Bottom ribbed hem -->
<rect x="0" y="472" width="512" height="40" fill="#3a0408"/>
</svg>"##
        .to_string()
}

fn svg_ryu_arm() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs>
  <linearGradient id="crim_a" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#9e111b"/>
    <stop offset="100%" stop-color="#58070d"/>
  </linearGradient>
</defs>
<rect width="512" height="378" fill="url(#crim_a)"/>
<g fill="none" stroke-linecap="round" stroke-linejoin="round">
  <g stroke="#ff8fa3" stroke-width="10" opacity="0.50">
    <polyline points="24,42 74,118 52,168 118,248 92,316"/>
    <polyline points="154,68 112,150 144,218 82,300"/>
    <polyline points="224,48 278,136 254,208 326,306"/>
    <polyline points="408,58 432,174 410,278"/>
    <polyline points="468,84 494,190 472,296"/>
  </g>
  <g stroke="#ffffff" stroke-width="4.4">
    <polyline points="24,42 74,118 52,168 118,248 92,316"/>
    <polyline points="154,68 112,150 144,218 82,300"/>
    <polyline points="224,48 278,136 254,208 326,306"/>
    <polyline points="408,58 432,174 410,278"/>
    <polyline points="468,84 494,190 472,296"/>
  </g>
</g>
<rect x="0" y="348" width="512" height="30" fill="#3b0509"/>
<!-- Warm anime skin hand bottom -->
<rect x="0" y="378" width="512" height="134" fill="#f3c6a3"/>
<rect x="0" y="378" width="512" height="9" fill="#b88463" opacity="0.45"/>
</svg>"##
        .to_string()
}

fn svg_ryu_leg() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs>
  <linearGradient id="dn" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#191a21"/>
    <stop offset="48%" stop-color="#272a36"/>
    <stop offset="100%" stop-color="#14151c"/>
  </linearGradient>
</defs>
<rect width="512" height="512" fill="url(#dn)"/>
<!-- Red streetwear belt + metallic buckle + crimson pocket trim -->
<rect x="0" y="14" width="512" height="34" fill="#111116"/>
<rect x="0" y="18" width="512" height="24" fill="#b91c1c"/>
<rect x="78" y="14" width="36" height="34" rx="4" fill="#d4d4d8" stroke="#111116" stroke-width="4"/>
<path d="M18 58 Q74 110 174 58" fill="none" stroke="#dc2626" stroke-width="5"/>
<path d="M214 58 Q288 106 362 58" fill="none" stroke="#dc2626" stroke-width="4"/>
<!-- Denim thigh wash + knee fold shading -->
<ellipse cx="96" cy="210" rx="52" ry="92" fill="#4b5563" opacity="0.22"/>
<path d="M28 242 Q96 258 164 242 M32 266 Q96 278 160 266" fill="none" stroke="#090a0f" stroke-width="5" opacity="0.55"/>
<!-- Black streetwear boots + red sole accent -->
<rect x="0" y="424" width="512" height="88" fill="#131318"/>
<rect x="0" y="484" width="512" height="28" fill="#991b1b"/>
<rect x="38" y="440" width="116" height="10" rx="4" fill="#e5e7eb" opacity="0.75"/>
</svg>"##
        .to_string()
}

/// Blue-Haired Friend: Midnight-navy Japanese anime sailor school uniform with white stripes & ribbon bow!
fn svg_sailor_torso() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="512" fill="#141e38"/>
<!-- Subtle uniform fabric pleats & shading -->
<rect x="0" y="0" width="16" height="512" fill="#0b1122" opacity="0.55"/>
<rect x="176" y="0" width="16" height="512" fill="#0b1122" opacity="0.55"/>
<!-- FRONT Sailor V-Collar (0..192, center x=96) -->
<polygon points="10,0 96,176 182,0" fill="#10182f"/>
<polygon points="56,0 96,108 136,0" fill="#f8fafc"/>
<!-- Crisp double white sailor collar stripes! -->
<polyline points="18,0 96,162 174,0" fill="none" stroke="#ffffff" stroke-width="7"/>
<polyline points="32,0 96,138 160,0" fill="none" stroke="#ffffff" stroke-width="5"/>
<!-- Classic navy ribbon bow tie with white border centered at chest! -->
<polygon points="96,142 54,124 60,174" fill="#1e3a8a" stroke="#ffffff" stroke-width="3"/>
<polygon points="96,142 138,124 132,174" fill="#1e3a8a" stroke="#ffffff" stroke-width="3"/>
<polygon points="96,154 70,248 92,238" fill="#172554" stroke="#ffffff" stroke-width="2.5"/>
<polygon points="96,154 122,248 100,238" fill="#172554" stroke="#ffffff" stroke-width="2.5"/>
<rect x="86" y="132" width="20" height="24" rx="5" fill="#1e3a8a" stroke="#ffffff" stroke-width="3"/>
<!-- BACK Sailor Square Flap Collar (192..384) -->
<rect x="206" y="0" width="164" height="168" fill="#10182f"/>
<rect x="216" y="8" width="144" height="150" fill="none" stroke="#ffffff" stroke-width="6"/>
<rect x="228" y="20" width="120" height="126" fill="none" stroke="#ffffff" stroke-width="4"/>
<!-- Waist sailor stripe hem -->
<rect x="0" y="468" width="512" height="44" fill="#0f172e"/>
<line x1="0" y1="474" x2="512" y2="474" stroke="#ffffff" stroke-width="4" opacity="0.65"/>
</svg>"##
        .to_string()
}

fn svg_sailor_arm() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="376" fill="#141e38"/>
<!-- Double crisp white sailor cuff stripes! -->
<rect x="0" y="330" width="512" height="10" fill="#ffffff"/>
<rect x="0" y="352" width="512" height="10" fill="#ffffff"/>
<!-- Warm anime skin hand bottom -->
<rect x="0" y="376" width="512" height="136" fill="#f7d3b8"/>
<rect x="0" y="376" width="512" height="8" fill="#c79779" opacity="0.4"/>
</svg>"##
        .to_string()
}

fn svg_sailor_leg() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<!-- Navy pleated school uniform skirt top -->
<rect x="0" y="0" width="512" height="170" fill="#141e38"/>
<g stroke="#0b1122" stroke-width="6">
  <line x1="36" y1="0" x2="36" y2="170"/><line x1="76" y1="0" x2="76" y2="170"/>
  <line x1="116" y1="0" x2="116" y2="170"/><line x1="156" y1="0" x2="156" y2="170"/>
  <line x1="230" y1="0" x2="230" y2="170"/><line x1="288" y1="0" x2="288" y2="170"/>
  <line x1="346" y1="0" x2="346" y2="170"/>
</g>
<line x1="0" y1="156" x2="512" y2="156" stroke="#ffffff" stroke-width="6"/>
<!-- Skin knee gap + crisp white knee-high socks + dark school loafers -->
<rect x="0" y="170" width="512" height="90" fill="#f7d3b8"/>
<rect x="0" y="260" width="512" height="178" fill="#f1f5f9"/>
<rect x="0" y="274" width="512" height="8" fill="#1e3a8a"/>
<rect x="0" y="438" width="512" height="74" fill="#1e1b24"/>
</svg>"##
        .to_string()
}

fn svg_plaid_torso(main_hex: &str, hi_hex: &str, dark_hex: &str) -> String {
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="512" fill="{main_hex}"/>"##
    );
    for i in (0..512).step_by(48) {
        let _ = write!(
            s,
            r##"<rect x="{i}" y="0" width="20" height="512" fill="{dark_hex}" opacity="0.62"/>
<rect x="0" y="{i}" width="512" height="20" fill="{dark_hex}" opacity="0.58"/>
<rect x="{}" y="0" width="6" height="512" fill="{hi_hex}" opacity="0.55"/>
<rect x="0" y="{}" width="512" height="6" fill="{hi_hex}" opacity="0.55"/>"##,
            i + 28,
            i + 28
        );
    }
    // Open flannel front panel revealing clean dark inner tee (`x = 66..126` on FRONT 0..192)
    s.push_str(
        r##"<rect x="64" y="0" width="64" height="512" fill="#161822"/>
<line x1="64" y1="0" x2="64" y2="512" stroke="#0b0c12" stroke-width="5"/>
<line x1="128" y1="0" x2="128" y2="512" stroke="#0b0c12" stroke-width="5"/>
<circle cx="54" cy="110" r="5" fill="#e5e7eb"/><circle cx="54" cy="210" r="5" fill="#e5e7eb"/>
<circle cx="54" cy="310" r="5" fill="#e5e7eb"/><circle cx="54" cy="410" r="5" fill="#e5e7eb"/>
</svg>"##,
    );
    s
}

fn svg_plaid_arm(main_hex: &str, hi_hex: &str, dark_hex: &str, skin_hex: &str) -> String {
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="376" fill="{main_hex}"/>"##
    );
    for i in (0..512).step_by(48) {
        let _ = write!(
            s,
            r##"<rect x="{i}" y="0" width="20" height="376" fill="{dark_hex}" opacity="0.62"/>
<rect x="0" y="{i}" width="512" height="18" fill="{dark_hex}" opacity="0.55"/>
<rect x="{}" y="0" width="5" height="376" fill="{hi_hex}" opacity="0.50"/>"##,
            i + 28
        );
    }
    let _ = write!(
        s,
        r##"<rect x="0" y="352" width="512" height="24" fill="{dark_hex}"/>
<rect x="0" y="376" width="512" height="136" fill="{skin_hex}"/>
</svg>"##
    );
    s
}

fn svg_varsity_torso() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="512" fill="#161820"/>
<!-- Open bomber front showing crisp white inner tee -->
<rect x="60" y="0" width="72" height="486" fill="#f8fafc"/>
<rect x="52" y="0" width="12" height="486" fill="#272b38"/>
<rect x="128" y="0" width="12" height="486" fill="#272b38"/>
<circle cx="58" cy="110" r="5" fill="#f8fafc"/><circle cx="58" cy="210" r="5" fill="#f8fafc"/>
<circle cx="58" cy="310" r="5" fill="#f8fafc"/><circle cx="58" cy="410" r="5" fill="#f8fafc"/>
<rect x="0" y="476" width="512" height="36" fill="#111319"/>
<rect x="0" y="486" width="512" height="8" fill="#ffffff"/>
</svg>"##
        .to_string()
}

fn svg_varsity_arm() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="378" fill="#181a24"/>
<rect x="0" y="128" width="512" height="22" fill="#ffffff"/>
<rect x="0" y="166" width="512" height="14" fill="#ffffff"/>
<rect x="0" y="346" width="512" height="32" fill="#111319"/>
<rect x="0" y="356" width="512" height="8" fill="#ffffff"/>
<rect x="0" y="378" width="512" height="134" fill="#f1c5a4"/>
</svg>"##
        .to_string()
}

fn svg_hoodie_torso(main_hex: &str, hi_hex: &str, string_hex: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<defs><linearGradient id="hd" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{hi_hex}"/><stop offset="100%" stop-color="{main_hex}"/></linearGradient></defs>
<rect width="512" height="512" fill="url(#hd)"/>
<path d="M54 0 Q96 52 138 0" fill="#1f2937"/>
<line x1="74" y1="26" x2="72" y2="178" stroke="{string_hex}" stroke-width="8" stroke-linecap="round"/>
<line x1="118" y1="26" x2="120" y2="178" stroke="{string_hex}" stroke-width="8" stroke-linecap="round"/>
<path d="M36 336 L156 336 L172 462 L20 462 Z" fill="#000000" opacity="0.16"/>
<rect x="0" y="476" width="512" height="36" fill="#000000" opacity="0.28"/>
</svg>"##
    )
}

fn svg_hoodie_arm(main_hex: &str, cuff_hex: &str, skin_hex: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="378" fill="{main_hex}"/>
<rect x="0" y="346" width="512" height="32" fill="{cuff_hex}"/>
<rect x="0" y="378" width="512" height="134" fill="{skin_hex}"/>
</svg>"##
    )
}

fn svg_goth_purple_torso() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="512" fill="#171422"/>
<polygon points="34,0 96,170 158,0" fill="#2e1d4a"/>
<polyline points="34,0 96,170 158,0" fill="none" stroke="#c084fc" stroke-width="7"/>
<line x1="96" y1="168" x2="96" y2="482" stroke="#a855f7" stroke-width="5"/>
<rect x="0" y="476" width="512" height="36" fill="#0f0c18"/>
</svg>"##
        .to_string()
}

fn svg_goth_purple_arm() -> String {
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="378" fill="#191626"/>
<rect x="0" y="342" width="512" height="10" fill="#c084fc"/>
<rect x="0" y="352" width="512" height="26" fill="#0f0c18"/>
<rect x="0" y="378" width="512" height="134" fill="#f3ccb0"/>
</svg>"##
        .to_string()
}

fn svg_dark_jeans(denim_hex: &str, accent_hex: &str, sole_hex: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
<rect width="512" height="512" fill="{denim_hex}"/>
<rect x="0" y="14" width="512" height="28" fill="#0c0d14"/>
<rect x="82" y="14" width="28" height="28" rx="3" fill="#cbd5e1"/>
<path d="M18 56 Q96 96 174 56" fill="none" stroke="{accent_hex}" stroke-width="4" opacity="0.65"/>
<path d="M26 246 Q96 260 166 246" fill="none" stroke="#05060a" stroke-width="5" opacity="0.45"/>
<!-- Crisp sneakers with laces & gray/white soles -->
<rect x="0" y="424" width="512" height="88" fill="#181b24"/>
<rect x="44" y="438" width="104" height="12" rx="5" fill="#ffffff"/>
<rect x="52" y="458" width="88" height="9" rx="4" fill="#e2e8f0"/>
<rect x="0" y="478" width="512" height="34" fill="{sole_hex}"/>
</svg>"##
    )
}

// =============================================================================
// EXPRESSIVE ANIME ACADEMY FACES (512 x 512 Transparent Decals!)
// Matches `baam_classic_happy.png` UV anchor geometry:
//   Eyes: xL=144, xR=368, y=200 | Blush/Bandage: y=288 | Mouth: y=335..410
// =============================================================================

fn svg_anime_face(name: &str) -> Option<String> {
    let body = match name {
        "dizzy_spiral" => r##"
<path d="M84 114 Q144 90 198 112" fill="none" stroke="#18181b" stroke-width="14" stroke-linecap="round"/>
<path d="M314 112 Q368 90 428 114" fill="none" stroke="#18181b" stroke-width="14" stroke-linecap="round"/>
<g fill="none" stroke="#18181b" stroke-width="11" stroke-linecap="round">
  <path d="M144 206 m0 0 a12 12 0 1 1 14 -12 a24 24 0 1 1 -28 24 a38 38 0 1 1 42 -36 a52 52 0 1 1 -56 46"/>
  <path d="M368 206 m0 0 a12 12 0 1 0 -14 -12 a24 24 0 1 0 28 24 a38 38 0 1 0 -42 -36 a52 52 0 1 0 56 46"/>
</g>
<path d="M188 352 Q212 324 236 352 T284 352 T328 352" fill="none" stroke="#18181b" stroke-width="15" stroke-linecap="round"/>
"##,
        "closed_tired" => r##"
<path d="M90 132 Q144 118 198 134" fill="none" stroke="#18181b" stroke-width="13" stroke-linecap="round"/>
<path d="M314 134 Q368 118 422 132" fill="none" stroke="#18181b" stroke-width="13" stroke-linecap="round"/>
<line x1="94" y1="218" x2="196" y2="218" stroke="#18181b" stroke-width="16" stroke-linecap="round"/>
<line x1="316" y1="218" x2="418" y2="218" stroke="#18181b" stroke-width="16" stroke-linecap="round"/>
<path d="M214 354 Q256 342 298 356" fill="none" stroke="#18181b" stroke-width="13" stroke-linecap="round"/>
"##,
        "wince_pain" => r##"
<polyline points="96,158 194,206 96,254" fill="none" stroke="#18181b" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
<polyline points="416,158 318,206 416,254" fill="none" stroke="#18181b" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="192" y="330" width="128" height="58" rx="22" fill="#ffffff" stroke="#18181b" stroke-width="13"/>
<line x1="198" y1="359" x2="314" y2="359" stroke="#9ca3af" stroke-width="6"/>
"##,
        "ryu_smirk" => r##"
<path d="M80 120 L206 146" fill="none" stroke="#18181b" stroke-width="15" stroke-linecap="round"/>
<path d="M432 120 L306 146" fill="none" stroke="#18181b" stroke-width="15" stroke-linecap="round"/>
<!-- Sharp anime crimson eyes -->
<path d="M84 196 Q144 156 204 192 L196 244 Q144 256 96 240 Z" fill="#ffffff" stroke="#111116" stroke-width="11"/>
<ellipse cx="150" cy="208" rx="34" ry="38" fill="#dc2626"/>
<ellipse cx="152" cy="212" rx="17" ry="20" fill="#18181b"/>
<circle cx="136" cy="192" r="11" fill="#ffffff"/>
<path d="M78 194 Q144 148 210 190" fill="none" stroke="#111116" stroke-width="18" stroke-linecap="round"/>
<path d="M308 192 Q368 156 428 196 L416 240 Q368 256 316 244 Z" fill="#ffffff" stroke="#111116" stroke-width="11"/>
<ellipse cx="362" cy="208" rx="34" ry="38" fill="#dc2626"/>
<ellipse cx="360" cy="212" rx="17" ry="20" fill="#18181b"/>
<circle cx="348" cy="192" r="11" fill="#ffffff"/>
<path d="M302 190 Q368 148 434 194" fill="none" stroke="#111116" stroke-width="18" stroke-linecap="round"/>
<!-- Confident cocky smirk -->
<path d="M206 356 Q268 370 326 322" fill="none" stroke="#111116" stroke-width="15" stroke-linecap="round"/>
"##,
        "ryu_talk" => r##"
<path d="M80 118 L206 144" fill="none" stroke="#18181b" stroke-width="15" stroke-linecap="round"/>
<path d="M432 118 L306 144" fill="none" stroke="#18181b" stroke-width="15" stroke-linecap="round"/>
<path d="M84 196 Q144 156 204 192 L196 244 Q144 256 96 240 Z" fill="#ffffff" stroke="#111116" stroke-width="11"/>
<ellipse cx="150" cy="208" rx="34" ry="38" fill="#dc2626"/>
<ellipse cx="152" cy="212" rx="17" ry="20" fill="#18181b"/>
<circle cx="136" cy="192" r="11" fill="#ffffff"/>
<path d="M78 194 Q144 148 210 190" fill="none" stroke="#111116" stroke-width="18" stroke-linecap="round"/>
<path d="M308 192 Q368 156 428 196 L416 240 Q368 256 316 244 Z" fill="#ffffff" stroke="#111116" stroke-width="11"/>
<ellipse cx="362" cy="208" rx="34" ry="38" fill="#dc2626"/>
<ellipse cx="360" cy="212" rx="17" ry="20" fill="#18181b"/>
<circle cx="348" cy="192" r="11" fill="#ffffff"/>
<path d="M302 190 Q368 148 434 194" fill="none" stroke="#111116" stroke-width="18" stroke-linecap="round"/>
<path d="M188 326 Q256 336 328 318 Q318 402 256 402 Q196 402 188 326 Z" fill="#7f1d1d" stroke="#111116" stroke-width="13"/>
<path d="M196 332 Q256 340 318 326 L312 356 L202 356 Z" fill="#ffffff"/>
"##,
        "girl_cheerful" => r##"
<path d="M88 106 Q144 82 198 106" fill="none" stroke="#1e293b" stroke-width="11" stroke-linecap="round"/>
<path d="M314 106 Q368 82 424 106" fill="none" stroke="#1e293b" stroke-width="11" stroke-linecap="round"/>
<!-- Glossy sapphire anime eyes -->
<ellipse cx="144" cy="204" rx="54" ry="62" fill="#ffffff" stroke="#111827" stroke-width="10"/>
<ellipse cx="148" cy="208" rx="40" ry="48" fill="#2563eb"/>
<ellipse cx="148" cy="220" rx="28" ry="26" fill="#60a5fa"/>
<ellipse cx="148" cy="206" rx="18" ry="22" fill="#0f172a"/>
<circle cx="130" cy="184" r="15" fill="#ffffff"/>
<circle cx="164" cy="228" r="8" fill="#ffffff"/>
<path d="M78 176 Q144 128 206 178" fill="none" stroke="#111827" stroke-width="19" stroke-linecap="round"/>
<ellipse cx="368" cy="204" rx="54" ry="62" fill="#ffffff" stroke="#111827" stroke-width="10"/>
<ellipse cx="364" cy="208" rx="40" ry="48" fill="#2563eb"/>
<ellipse cx="364" cy="220" rx="28" ry="26" fill="#60a5fa"/>
<ellipse cx="364" cy="206" rx="18" ry="22" fill="#0f172a"/>
<circle cx="348" cy="184" r="15" fill="#ffffff"/>
<circle cx="380" cy="228" r="8" fill="#ffffff"/>
<path d="M306 178 Q368 128 434 176" fill="none" stroke="#111827" stroke-width="19" stroke-linecap="round"/>
<ellipse cx="82" cy="288" rx="34" ry="16" fill="#fda4af" opacity="0.65"/>
<ellipse cx="430" cy="288" rx="34" ry="16" fill="#fda4af" opacity="0.65"/>
<path d="M204 334 Q256 348 308 334 Q298 408 256 408 Q214 408 204 334 Z" fill="#f43f5e" stroke="#111827" stroke-width="12"/>
<path d="M218 378 Q256 356 294 378 Q276 402 256 402 Q236 402 218 378 Z" fill="#fda4af"/>
"##,
        "girl_happy_closed" => r##"
<path d="M90 112 Q144 88 198 112" fill="none" stroke="#1e293b" stroke-width="11" stroke-linecap="round"/>
<path d="M314 112 Q368 88 422 112" fill="none" stroke="#1e293b" stroke-width="11" stroke-linecap="round"/>
<path d="M88 220 Q144 152 200 220" fill="none" stroke="#111827" stroke-width="18" stroke-linecap="round"/>
<path d="M312 220 Q368 152 424 220" fill="none" stroke="#111827" stroke-width="18" stroke-linecap="round"/>
<ellipse cx="82" cy="282" rx="38" ry="18" fill="#fda4af" opacity="0.72"/>
<ellipse cx="430" cy="282" rx="38" ry="18" fill="#fda4af" opacity="0.72"/>
<path d="M204 330 Q256 346 308 330 Q296 398 256 398 Q216 398 204 330 Z" fill="#f43f5e" stroke="#111827" stroke-width="12"/>
"##,
        "excited_bandage" => r##"
<path d="M86 104 Q144 76 202 104" fill="none" stroke="#18181b" stroke-width="13" stroke-linecap="round"/>
<path d="M310 104 Q368 76 426 104" fill="none" stroke="#18181b" stroke-width="13" stroke-linecap="round"/>
<!-- Big golden sparkling anime excitement eyes! -->
<polygon points="144,126 164,178 216,184 174,218 188,268 144,238 100,268 114,218 72,184 124,178" fill="#facc15" stroke="#18181b" stroke-width="11" stroke-linejoin="round"/>
<polygon points="368,126 388,178 440,184 398,218 412,268 368,238 324,268 338,218 296,184 348,178" fill="#facc15" stroke="#18181b" stroke-width="11" stroke-linejoin="round"/>
<!-- Tan adhesive bandage on left cheek! -->
<g transform="translate(396 306) rotate(-14)">
  <rect x="-54" y="-22" width="108" height="44" rx="14" fill="#e7c39a" stroke="#7c5330" stroke-width="7"/>
  <rect x="-20" y="-16" width="40" height="32" rx="4" fill="#f5dfc4"/>
  <circle cx="-36" cy="-6" r="3" fill="#b08055"/><circle cx="-36" cy="6" r="3" fill="#b08055"/>
  <circle cx="36" cy="-6" r="3" fill="#b08055"/><circle cx="36" cy="6" r="3" fill="#b08055"/>
</g>
<path d="M188 328 Q256 342 324 328 Q312 418 256 418 Q200 418 188 328 Z" fill="#dc2626" stroke="#18181b" stroke-width="13"/>
<path d="M206 384 Q256 360 306 384 Q284 412 256 412 Q228 412 206 384 Z" fill="#fda4af"/>
"##,
        "crowd_laugh" => r##"
<path d="M88 218 Q144 150 200 218" fill="none" stroke="#111827" stroke-width="18" stroke-linecap="round"/>
<path d="M312 218 Q368 150 424 218" fill="none" stroke="#111827" stroke-width="18" stroke-linecap="round"/>
<ellipse cx="82" cy="276" rx="34" ry="15" fill="#fda4af" opacity="0.65"/>
<ellipse cx="430" cy="276" rx="34" ry="15" fill="#fda4af" opacity="0.65"/>
<path d="M172 316 Q256 334 340 316 Q326 426 256 426 Q186 426 172 316 Z" fill="#991b1b" stroke="#111827" stroke-width="13"/>
<path d="M182 324 Q256 338 330 324 L322 356 L190 356 Z" fill="#ffffff"/>
"##,
        "crowd_shock" => r##"
<circle cx="144" cy="204" r="56" fill="#ffffff" stroke="#111827" stroke-width="13"/>
<circle cx="148" cy="204" r="14" fill="#111827"/>
<circle cx="368" cy="204" r="56" fill="#ffffff" stroke="#111827" stroke-width="13"/>
<circle cx="364" cy="204" r="14" fill="#111827"/>
<path d="M446 78 C462 106 470 124 470 136 C470 150 459 160 446 160 C433 160 422 150 422 136 C422 124 430 106 446 78 Z" fill="#60d5ff" stroke="#111827" stroke-width="7"/>
<ellipse cx="256" cy="364" rx="28" ry="38" fill="#7f1d1d" stroke="#111827" stroke-width="12"/>
"##,
        "crowd_smile" => r##"
<path d="M88 112 Q144 90 198 112" fill="none" stroke="#18181b" stroke-width="12" stroke-linecap="round"/>
<path d="M314 112 Q368 90 424 112" fill="none" stroke="#18181b" stroke-width="12" stroke-linecap="round"/>
<ellipse cx="144" cy="202" rx="38" ry="54" fill="#111827"/>
<circle cx="156" cy="182" r="15" fill="#ffffff"/><circle cx="132" cy="226" r="7" fill="#ffffff"/>
<ellipse cx="368" cy="202" rx="38" ry="54" fill="#111827"/>
<circle cx="380" cy="182" r="15" fill="#ffffff"/><circle cx="356" cy="226" r="7" fill="#ffffff"/>
<ellipse cx="82" cy="284" rx="34" ry="15" fill="#fda4af" opacity="0.60"/>
<ellipse cx="430" cy="284" rx="34" ry="15" fill="#fda4af" opacity="0.60"/>
<path d="M182 326 Q256 340 330 326 Q312 418 256 418 Q200 418 182 326 Z" fill="#ffffff" stroke="#111827" stroke-width="13"/>
"##,
        _ => return None,
    };

    Some(format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">{body}</svg>"##
    ))
}

// =============================================================================
// ROBLOX UGC PAINTED ANIME HAIR STRAND TEXTURES (512 x 512, U=across, V=root->tip)
// =============================================================================

/// Generates a silky, glossy Roblox UGC anime hair strand texture (`512x512`).
/// - X (`u = 0..1`): across the curved V-blade width (soft clean AO edge separation!)
/// - Y (`v = 0..1`): root at crown (`0`) -> luminous anime halo shine band -> tapered tip (`512`)
/// - Optional two-tone root color (e.g. Ryu's jet-black crown fading smoothly into ruby-crimson tips!)
fn svg_anime_hair_tex(name: &str) -> Option<String> {
    // (root_hex, mid_hex, tip_hex, dark_line_hex, light_line_hex, shine_hex, shine_op, two_tone_cut_y)
    let spec = match name {
        "silver" => ("#b4bfd0", "#eef3fa", "#dae2ef", "#8b98ae", "#ffffff", "#ffffff", 0.55, 0.0_f32),
        "silver_long" => ("#b9c3d4", "#f2f6fc", "#dfe6f2", "#919eb4", "#ffffff", "#ffffff", 0.58, 0.0),
        "ryu_black_red" => ("#100e14", "#d61824", "#ed2633", "#690b12", "#ff7a82", "#ff9ea5", 0.34, 195.0),
        "ryu_black_spike" => ("#0d0c12", "#1b1822", "#28151d", "#07060a", "#4a4358", "#685e7a", 0.24, 0.0),
        "sky_blue" => ("#59a7ea", "#8cd2ff", "#6ebbf7", "#3f86cc", "#e8f7ff", "#f0faff", 0.52, 0.0),
        "purple" => ("#5d24b8", "#904bf7", "#7630e0", "#42158c", "#e4c9ff", "#f2e4ff", 0.46, 0.0),
        "emerald" => ("#144a38", "#248060", "#1a664b", "#0d3527", "#79e2bc", "#b2f5dc", 0.38, 0.0),
        "orange" => ("#b84a14", "#f58c36", "#db671c", "#8c340b", "#ffe0bd", "#fff0db", 0.48, 0.0),
        "blonde" => ("#c98f1e", "#fad258", "#e5ac2e", "#9c6b0e", "#fff5cc", "#fffbe6", 0.50, 0.0),
        "jet_black" => ("#0f1119", "#242838", "#181b26", "#08090e", "#5b637d", "#8e99b5", 0.36, 0.0),
        _ => return None,
    };
    let (root_c, mid_c, tip_c, dark_c, light_c, shine_c, shine_op, cut_y) = spec;

    let mut s = String::with_capacity(6144);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><defs>"##
    );

    if cut_y > 1.0 {
        // Seamless anime two-tone gradient (Ryu: jet-black crown top -> deep crimson mid -> bright ruby bangs/tips!)
        let _ = write!(
            s,
            r##"<linearGradient id="vg" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="{root_c}"/>
  <stop offset="32%" stop-color="#151018"/>
  <stop offset="46%" stop-color="#870d17"/>
  <stop offset="64%" stop-color="{mid_c}"/>
  <stop offset="100%" stop-color="{tip_c}"/>
</linearGradient>"##
        );
    } else {
        let _ = write!(
            s,
            r##"<linearGradient id="vg" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="{root_c}"/>
  <stop offset="24%" stop-color="{mid_c}"/>
  <stop offset="78%" stop-color="{mid_c}"/>
  <stop offset="100%" stop-color="{tip_c}"/>
</linearGradient>"##
        );
    }

    // Soft silky edge AO shading across blade width (`u=0` & `u=1` gentle crevice, `u=0.5` bright crest!)
    let _ = write!(
        s,
        r##"<linearGradient id="edgeAO" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0%" stop-color="{dark_c}" stop-opacity="0.34"/>
  <stop offset="14%" stop-color="{dark_c}" stop-opacity="0.06"/>
  <stop offset="50%" stop-color="{light_c}" stop-opacity="0.16"/>
  <stop offset="86%" stop-color="{dark_c}" stop-opacity="0.06"/>
  <stop offset="100%" stop-color="{dark_c}" stop-opacity="0.34"/>
</linearGradient>
<linearGradient id="shineBand" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="{shine_c}" stop-opacity="0"/>
  <stop offset="40%" stop-color="{shine_c}" stop-opacity="{shine_op:.2}"/>
  <stop offset="56%" stop-color="{shine_c}" stop-opacity="{shine_op:.2}"/>
  <stop offset="100%" stop-color="{shine_c}" stop-opacity="0"/>
</linearGradient>
</defs>
<rect width="512" height="512" fill="url(#vg)"/>"##
    );

    // Organic feathered two-tone overlap at the black->crimson boundary (no harsh straight line!)
    if cut_y > 1.0 {
        for i in 0..14 {
            let x = i as f32 * 36.6;
            let dip = cut_y + 18.0 + ((i * 53) % 58) as f32;
            let _ = write!(
                s,
                r##"<polygon points="{x:.0},0 {:.0},0 {:.0},{dip:.0}" fill="{root_c}" opacity="0.82"/>"##,
                x + 38.0,
                x + 19.0
            );
        }
    }

    // 44 Subtle silky vertical Roblox UGC hair fiber strokes (soft & glossy, never harsh stripes!)
    for i in 0..44 {
        let fx = (i as f32 + 0.5) * (512.0 / 44.0);
        let h = ((i * 37 + 13) % 100) as f32 / 100.0;
        let is_light = i % 2 == 1;
        let stroke_c = if is_light { light_c } else { dark_c };
        let w = if is_light { 2.4 + h * 2.2 } else { 2.0 + h * 2.0 };
        let op = if is_light { 0.14 + h * 0.12 } else { 0.10 + h * 0.09 };
        let y0 = if is_light { 72.0 + h * 40.0 } else { 0.0 };
        let y1 = if is_light { 445.0 - h * 35.0 } else { 512.0 };
        let _ = write!(
            s,
            r##"<line x1="{fx:.1}" y1="{y0:.1}" x2="{fx:.1}" y2="{y1:.1}" stroke="{stroke_c}" stroke-width="{w:.1}" opacity="{op:.2}"/>"##
        );
    }

    // Glossy anime halo silk highlight band across upper-mid shaft!
    let hy = if cut_y > 1.0 { 305.0 } else { 172.0 };
    let _ = write!(
        s,
        r##"<rect x="0" y="{:.0}" width="512" height="118" fill="url(#shineBand)"/>"##,
        hy - 52.0
    );
    for i in 0..12 {
        let x0 = i as f32 * 42.7;
        let dy = if i % 2 == 0 { -12.0 } else { 10.0 };
        let _ = write!(
            s,
            r##"<polygon points="{x0:.0},{:.0} {:.0},{:.0} {:.0},{:.0} {x0:.0},{:.0}" fill="{shine_c}" opacity="{:.2}"/>"##,
            hy + dy - 10.0,
            x0 + 43.0,
            hy - dy - 10.0,
            x0 + 43.0,
            hy - dy + 16.0,
            hy + dy + 16.0,
            shine_op * 0.45
        );
    }

    // Soft blade edge definition + gentle crown root shadow
    let _ = write!(
        s,
        r##"<rect width="512" height="512" fill="url(#edgeAO)"/>
<rect x="0" y="0" width="512" height="34" fill="{dark_c}" opacity="0.16"/>
</svg>"##
    );
    Some(s)
}
