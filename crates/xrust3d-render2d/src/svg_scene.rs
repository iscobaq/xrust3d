use xrust3d_core::{CompiledCue, CompiledTrack, WordTiming};
use std::f64::consts::{PI, TAU};
use std::fmt::Write;

const INK: &str = "#101730";
const GOLD: &str = "#ffd365";
const GREEN: &str = "#4effb4";
const RED: &str = "#ff4253";
const CYAN: &str = "#4ef2ff";
pub(crate) const FONT_FAMILY: &str = "'Segoe UI Black', 'Segoe UI', 'Arial Black', Arial, sans-serif";

#[inline]
fn ease(t: f64, in_min: f64, in_max: f64) -> f64 {
    ((t - in_min) / (in_max - in_min)).clamp(0.0, 1.0)
}

#[inline]
fn lerp(a: f64, b: f64, u: f64) -> f64 {
    a + (b - a) * u
}

#[inline]
fn interpolate(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    for i in 0..last {
        if x <= xs[i + 1] {
            let u = (x - xs[i]) / (xs[i + 1] - xs[i]);
            return lerp(ys[i], ys[i + 1], u);
        }
    }
    ys[last]
}

#[inline]
fn pop(t: f64) -> f64 {
    interpolate(t, &[0.0, 2.4, 5.6, 8.0], &[0.45, 1.12, 0.97, 1.0])
}

fn is_emoji_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(cp, 0x2600..=0x27BF | 0x1F000..=0x1FAFF)
}

fn xml_escape_with_emoji(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    let mut in_emoji = false;
    for ch in s.chars() {
        // Strip variation selectors (U+FE0E/U+FE0F) to avoid an upstream usvg 0.51
        // multi-codepoint cluster panic while preserving full-color Segoe UI Emoji glyphs.
        if matches!(ch as u32, 0xFE0E | 0xFE0F) {
            continue;
        }
        let em = is_emoji_char(ch);
        if em && !in_emoji {
            out.push_str(r##"<tspan font-family="'Segoe UI Emoji'" font-weight="400">"##);
            in_emoji = true;
        } else if !em && in_emoji {
            out.push_str("</tspan>");
            in_emoji = false;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    if in_emoji {
        out.push_str("</tspan>");
    }
    out
}

/// Emit text with an outline strictly behind the fill (universally crisp in resvg/usvg).
#[allow(clippy::too_many_arguments)]
fn emit_outlined_text(
    s: &mut String,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    fill: &str,
    stroke: Option<(&str, f64)>,
    anchor: &str,
    letter_spacing: f64,
) {
    let esc = xml_escape_with_emoji(text);
    if let Some((sc, sw)) = stroke {
        if sw > 0.0 {
            let _ = write!(
                s,
                r##"<text x="{x:.2}" y="{y:.2}" font-family="{FONT_FAMILY}" font-weight="900" font-size="{font_size:.2}" text-anchor="{anchor}" letter-spacing="{letter_spacing:.2}" fill="none" stroke="{sc}" stroke-width="{sw:.2}" stroke-linejoin="round">{esc}</text>"##,
            );
        }
    }
    let _ = write!(
        s,
        r##"<text x="{x:.2}" y="{y:.2}" font-family="{FONT_FAMILY}" font-weight="900" font-size="{font_size:.2}" text-anchor="{anchor}" letter-spacing="{letter_spacing:.2}" fill="{fill}">{esc}</text>"##,
    );
}

fn emit_cross(s: &mut String, x: f64, y: f64, r: f64, opacity: f64, angle: f64, color: &str) {
    let _ = write!(
        s,
        r##"<g opacity="{opacity:.3}" transform="translate({x:.2} {y:.2}) rotate({angle:.2}) scale({r:.4})">
<path d="M-12 -32H12V-12H32V12H12V32H-12V12H-32V-12H-12Z" stroke="#092436" stroke-width="13" stroke-linejoin="round" fill="{color}"/>
<path d="M-11 -30H11V-10H29M-29 -10H-11V-29" stroke="#dbfff5" stroke-width="4" fill="none" stroke-linejoin="round"/>
</g>"##
    );
}

fn emit_diamond(s: &mut String, x: f64, y: f64, r: f64, opacity: f64, color: &str) {
    let _ = write!(
        s,
        r##"<g opacity="{opacity:.3}" transform="translate({x:.2} {y:.2}) scale({r:.4})">
<path d="M0 -34L28 0L0 34L-28 0Z" stroke="#092436" stroke-width="13" stroke-linejoin="round" fill="{color}"/>
<path d="M0 -24L16 0L0 24L-16 0Z" fill="#e6ffff" opacity="0.45"/>
</g>"##
    );
}

fn emit_gem(s: &mut String, x: f64, y: f64, r: f64, color: &str) {
    let _ = write!(
        s,
        r##"<path transform="translate({x:.2} {y:.2}) scale({r:.4})" fill="{color}" d="M0 -31Q3 -3 23 0Q3 3 0 31Q-3 3 -23 0Q-3 -3 0 -31"/>"##
    );
}

fn emit_icon(s: &mut String, name: &str) {
    match name {
        "heart" => {
            s.push_str(
                r##"<g><path fill="#4effb4" d="M0 37C-5 30 -47 5 -40 -18C-34 -43 -11 -41 0 -24C12 -40 35 -43 40 -18C46 6 8 28 0 37Z"/><path d="M-15 -4H15M0 -19V11" stroke="#07382f" stroke-width="9" stroke-linecap="round"/></g>"##,
            );
        }
        "shield" => {
            s.push_str(
                r##"<path d="M0 -39L35 -25V-5Q35 18 0 40Q-35 18 -35 -5V-25Z M0 -22V22Q24 5 21 -15Z" fill-rule="evenodd" fill="#9fcaff"/>"##,
            );
        }
        "bolt" => {
            s.push_str(r##"<path d="M-4 -40H31L4 -9H28L-22 44L-8 7H-32Z" fill="#ffe354"/>"##);
        }
        _ => {
            s.push_str(
                r##"<g><path d="M-5 -44C22 -27 13 -15 20 -10Q27 -17 24 -25C54 7 28 39 1 39C-36 39 -45 11 -23 -19Q-20 -7 -12 -6Q0 -18 -5 -44" fill="#ff6741"/><path d="M-1 -11C-6 7 -20 11 -16 23C-10 42 21 40 17 18Q16 10 -1 -11" fill="#ffdf62"/></g>"##,
            );
        }
    }
}

fn emit_emblem(s: &mut String, rank: &str, r: f64) {
    let fill = match rank {
        "F" => RED,
        "S" => GOLD,
        "A" => "#ff9e54",
        _ => "#78c7ff",
    };
    let text_fill = if rank == "F" { "#ffffff" } else { INK };
    let _ = write!(
        s,
        r##"<g transform="scale({r:.4})"><path d="M0 -46L42 -25V23L0 48L-42 23V-25Z" stroke="{INK}" stroke-width="6" fill="{fill}"/><path d="M-35 -20L0 -37L35 -20" stroke="#ffffff" opacity="0.65" fill="none" stroke-width="4"/>"##
    );
    emit_outlined_text(s, rank, 0.0, 21.0, 59.0, text_fill, None, "middle", 0.0);
    s.push_str("</g>");
}

fn emit_hands(s: &mut String) {
    let skin = "#dce3ec";
    let sleeve = "#126341";
    let cuff = "#0a3627";
    for (tx, rot) in [(-345.0, -14.0), (345.0, 14.0)] {
        let _ = write!(
            s,
            r##"<g transform="translate({tx} 310) rotate({rot})">
<rect x="-78" y="-185" width="156" height="225" rx="26" fill="{skin}" stroke="{INK}" stroke-width="10"/>
<rect x="-82" y="20" width="164" height="260" rx="18" fill="{sleeve}" stroke="{INK}" stroke-width="10"/>
<rect x="-82" y="14" width="164" height="36" fill="{cuff}" stroke="{INK}" stroke-width="8"/>
<rect x="-78" y="112" width="156" height="26" fill="#f5f8ff"/>
</g>"##
        );
    }
}

fn sample_xy(points: &[[f64; 2]], time: f64) -> [f64; 2] {
    if points.is_empty(){return [0.0;2];}
    let i = (time as usize).min(points.len()-1);
    let next = points.get(i+1).unwrap_or(&points[i]);
    std::array::from_fn(|c| lerp(points[i][c], next[c], time.fract()))
}

#[test]
fn overlay_moves_at_delivery_rate(){
    let track=[[0.0,6.0],[40.0,10.0]];
    assert_eq!(sample_xy(&track,0.25),[10.0,7.0]);
    assert_eq!(sample_xy(&track,0.75),[30.0,9.0]);
    assert_eq!(sample_xy(&track,1.5),track[1]);
}

fn emit_cue(s: &mut String, e: &CompiledCue, f: u32, sample: f64, portrait: bool) {
    let t = (sample - e.start as f64).max(0.0);
    let n = (e.end - e.start) as f64;
    let f64_f = sample;
    let [x, y] = sample_xy(&e.xy,t);

    let _ = write!(
        s,
        r##"<g transform="translate({x:.2} {y:.2}) scale({:.4})">"##,
        e.size
    );

    match e.kind.as_str() {
        "tabla" => emit_tabla(s, e, t, portrait),
        "etiqueta" => emit_etiqueta(s, e, t, n),
        "cargas" => emit_cargas(s, e, t, n),
        "contador" => emit_contador(s, e, f, sample),
        "marcador" => emit_marcador(s, e, f, t, n),
        "mision" => emit_mision(s, e, t, n),
        "fuego" => emit_fuego(s, e, t, n, f64_f),
        "impacto" => emit_impacto(s, e, t, n, f64_f),
        "cura" => emit_cura(s, t, n),
        "trazo" => emit_trazo(s, t, n),
        "pulso" => emit_pulso(s, t, n),
        "sorpresa" => emit_sorpresa(s, t, n),
        "velocidad" => emit_velocidad(s, t, n),
        "huzz" => emit_huzz(s, e, t, f),
        "calendario" => emit_calendario(s, e, t),
        "movil" => emit_movil(s, e, t, n),
        "recibo" => emit_recibo(s, e, t, n),
        "corazon" => emit_corazon(s, t, f64_f),
        "ojos" => emit_ojos(s, e, t, n),
        "rayo" => emit_rayo(s, e, t, sample),
        "reloj" => emit_reloj(s, e, t),
        "version" => emit_version(s, e, t),
        "sello" => emit_sello(s, e, t, n),
        "cinta" => emit_cinta(s, e, t, n),
        "estrellas_mareo" => emit_estrellas_mareo(s, e, t, n),
        "reaccion_manga" => emit_reaccion_manga(s, e, t, n),
        _ => {}
    }

    s.push_str("</g>");
}

fn emit_tabla(s: &mut String, e: &CompiledCue, t: f64, portrait: bool) {
    let Some(rows) = &e.rows else { return };
    let index = e.focus.unwrap_or(rows.len().saturating_sub(1));
    let delta = t - 15.0;
    let title = e.title.as_deref().unwrap_or("");
    let title_chars = title.chars().count().max(1) as f64;

    if portrait {
        let zoom = (if rows.len() > 4 { 0.88 } else { 1.0 }) * (1.0 + 0.032 * ease(t, 13.0, 39.0));
        let gap = 196.0;
        let top = -((rows.len() as f64 - 1.0) * gap * 0.5) + 20.0;
        let title_y = top - 178.0;
        s.push_str(r##"<rect x="-1400" y="-2200" width="2800" height="4400" fill="url(#ac-bg)"/>"##);
        for i in 0..24 {
            let sw = if i % 3 == 0 { 36 } else { 4 };
            let px = -1600.0 + (i as f64) * 145.0 + t * 1.35;
            let _ = write!(
                s,
                r##"<path d="M{px:.1} 1600l900 -3200" stroke="#668dcc" opacity="0.074" stroke-width="{sw}"/>"##
            );
        }
        let _ = write!(
            s,
            r##"<circle cx="280" cy="-240" r="{:.1}" fill="none" stroke="#bce9ff" stroke-width="20" opacity="0.036"/>"##,
            440.0 + t * 0.3
        );
        let _ = write!(
            s,
            r##"<g transform="translate(0 {:.2}) scale({zoom:.4})">"##,
            -10.0 - 4.0 * ease(t, 14.0, 39.0)
        );
        let _ = write!(s, r##"<g transform="translate(0 {title_y:.1})">"##);
        let title_fs = 54.0_f64.min(900.0 / (title_chars * 0.58));
        emit_outlined_text(s, title, 0.0, 17.0, title_fs, GOLD, None, "middle", 1.4);
        s.push_str(r##"<path d="M-390 46H390" stroke="#ffd365" stroke-width="4" opacity="0.75"/>"##);
        emit_gem(s, -414.0, 46.0, 0.55, GOLD);
        emit_gem(s, 414.0, 46.0, 0.55, GOLD);
        s.push_str("</g>");

        for (i, row) in rows.iter().enumerate() {
            let focus = i == index;
            let marked = focus && delta >= 0.0;
            let arrive = ease(t + 2.0 - (i as f64) * 1.8, 0.0, 6.0);
            let sc = if marked {
                1.0 + 0.048 * (PI * ease(delta, 0.0, 6.0)).sin()
            } else {
                1.0
            };
            let fill = if marked { INK } else { "#f7faff" };
            let tx = -180.0 * (1.0 - arrive).powi(2);
            let ry = top + (i as f64) * gap;
            let _ = write!(
                s,
                r##"<g opacity="{arrive:.3}" transform="translate({tx:.2} {ry:.2}) scale({sc:.4}) skewX(-4)">
<rect x="-470" y="-72" width="940" height="154" rx="24" fill="#071029" opacity="0.82"/>
<rect x="-470" y="-78" width="940" height="148" rx="22" fill="{}" stroke="{}" stroke-width="{}"/>
<g transform="skewX(4)">
<rect x="-438" y="-44" width="94" height="88" rx="20" fill="#132449"/>
<g transform="translate(-391 0) scale(0.88)">"##,
                if marked { "#fff5d8" } else { "url(#ac-row)" },
                if marked { "#ffcd61" } else { "#526793" },
                if marked { 6 } else { 2 },
            );
            emit_icon(s, &row.icon);
            s.push_str("</g>");
            emit_outlined_text(
                s,
                &row.name.to_uppercase(),
                -316.0,
                -4.0,
                54.0,
                fill,
                None,
                "start",
                0.0,
            );
            let sub = format!("{} al día", row.value);
            emit_outlined_text(
                s,
                &sub,
                -316.0,
                48.0,
                38.0,
                if marked { "#6e5948" } else { "#a6bfe8" },
                None,
                "start",
                0.0,
            );
            s.push_str(r##"<g transform="translate(362 -2)">"##);
            emit_emblem(s, &row.rank, if marked { 1.18 } else { 1.06 });
            s.push_str("</g>");
            if marked {
                let len = 620.0;
                let off = len * (1.0 - ease(delta, 0.0, 7.0));
                let _ = write!(
                    s,
                    r##"<path d="M408 -70C340 -104 256 -26 294 44C320 102 474 56 444 -34Q421 -92 339 -68" fill="none" stroke="#e42b37" stroke-width="12" stroke-linecap="round" stroke-dasharray="{len:.1}" stroke-dashoffset="{off:.1}"/>"##
                );
            }
            s.push_str("</g></g>");
        }
        s.push_str("</g>");
    } else {
        let zoom = (if rows.len() > 4 { 0.84 } else { 1.0 }) * (1.0 + 0.034 * ease(t, 13.0, 39.0));
        let top = -((rows.len() as f64 - 1.0) * 77.0);
        let title_y = top - 134.0;
        s.push_str(r##"<rect x="-2200" y="-1400" width="4400" height="2800" fill="url(#ac-bg)"/>"##);
        for i in 0..34 {
            let sw = if i % 3 == 0 { 36 } else { 4 };
            let px = -2600.0 + (i as f64) * 143.0 + t * 1.35;
            let _ = write!(
                s,
                r##"<path d="M{px:.1} 1200l900 -2400" stroke="#668dcc" opacity="0.074" stroke-width="{sw}"/>"##
            );
        }
        let _ = write!(
            s,
            r##"<circle cx="640" cy="-85" r="{:.1}" fill="none" stroke="#bce9ff" stroke-width="22" opacity="0.034"/>"##,
            538.0 + t * 0.3
        );
        let _ = write!(
            s,
            r##"<g transform="translate(0 {:.2}) scale({zoom:.4})">"##,
            -18.0 - 4.0 * ease(t, 14.0, 39.0)
        );
        let _ = write!(s, r##"<g transform="translate(0 {title_y:.1})">"##);
        let title_fs = 63.0_f64.min(1610.0 / title_chars);
        emit_outlined_text(s, title, 0.0, 17.0, title_fs, GOLD, None, "middle", 1.6);
        for side in [-1, 1] {
            let _ = write!(
                s,
                r##"<g transform="scale({side} 1)"><path d="M619 -10H725" stroke="{GOLD}" stroke-width="4"/>"##
            );
            emit_gem(s, 596.0, -10.0, 0.7, GOLD);
            s.push_str("</g>");
        }
        s.push_str("</g>");

        for (i, row) in rows.iter().enumerate() {
            let focus = i == index;
            let marked = focus && delta >= 0.0;
            let arrive = ease(t + 2.0 - (i as f64) * 1.8, 0.0, 6.0);
            let sc = if marked {
                1.0 + 0.045 * (PI * ease(delta, 0.0, 6.0)).sin()
            } else {
                1.0
            };
            let fill = if marked { INK } else { "#f7faff" };
            let tx = -210.0 * (1.0 - arrive).powi(2);
            let ry = top + (i as f64) * 154.0;
            let _ = write!(
                s,
                r##"<g opacity="{arrive:.3}" transform="translate({tx:.2} {ry:.2}) scale({sc:.4}) skewX(-5)">
<rect x="-730" y="-62" width="1460" height="139" rx="22" fill="#071029" opacity="0.8"/>
<rect x="-730" y="-68" width="1460" height="132" rx="20" fill="{}" stroke="{}" stroke-width="{}"/>
<g transform="skewX(5)">"##,
                if marked { "#fff5d8" } else { "url(#ac-row)" },
                if marked { "#ffcd61" } else { "#526793" },
                if marked { 6 } else { 2 },
            );
            let idx_str = format!("{:02}", i + 1);
            emit_outlined_text(
                s,
                &idx_str,
                -634.0,
                21.0,
                57.0,
                if marked { "#6e5948" } else { "#a6bfe8" },
                None,
                "middle",
                0.0,
            );
            s.push_str(
                r##"<rect x="-555" y="-38" width="93" height="81" rx="19" fill="#132449"/><g transform="translate(-508 3) scale(0.86)">"##,
            );
            emit_icon(s, &row.icon);
            s.push_str("</g>");
            emit_outlined_text(
                s,
                &row.name.to_uppercase(),
                -415.0,
                21.0,
                63.0,
                fill,
                None,
                "start",
                0.0,
            );
            let val_str = format!("{} al día", row.value);
            emit_outlined_text(s, &val_str, 293.0, 18.0, 49.0, fill, None, "middle", 0.0);
            s.push_str(r##"<g transform="translate(602 0)">"##);
            emit_emblem(s, &row.rank, if marked { 1.13 } else { 1.04 });
            s.push_str("</g>");
            if marked {
                let len = 620.0;
                let off = len * (1.0 - ease(delta, 0.0, 7.0));
                let _ = write!(
                    s,
                    r##"<path d="M648 -67C580 -100 494 -25 533 44C560 102 714 56 684 -34Q661 -90 579 -66" fill="none" stroke="#e42b37" stroke-width="12" stroke-linecap="round" stroke-dasharray="{len:.1}" stroke-dashoffset="{off:.1}"/>"##
                );
            }
            s.push_str("</g></g>");
        }
        s.push_str("</g>");
    }
}

fn emit_etiqueta(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let label = e.label.as_deref().unwrap_or("");
    let rank = e.rank.as_deref().unwrap_or("F");
    let fs = 60.0_f64.min(320.0 / (label.chars().count().max(1) as f64 * 0.84));
    let _ = write!(
        s,
        r##"<g transform="scale({:.4})" opacity="{:.3}">
<path d="M-179 -49H142L162 0L142 49H-179L-155 0Z" fill="{INK}" stroke="{GOLD}" stroke-width="5" stroke-linejoin="round"/>"##,
        pop(t),
        ease(n - t, 0.0, 4.0)
    );
    emit_outlined_text(s, label, -21.0, 21.0, fs, "#ffffff", None, "middle", 0.0);
    s.push_str(r##"<g transform="translate(137 0)">"##);
    emit_emblem(s, rank, 1.21);
    s.push_str("</g>");
    let _ = write!(
        s,
        r##"<path d="M-14 62H14L0 81Z" stroke="{INK}" stroke-width="7" stroke-linejoin="round" fill="{GOLD}"/></g>"##
    );
}

fn emit_cargas(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let amount = e.amount.unwrap_or(8);
    let filled = e.filled.unwrap_or(amount);
    let step = 3.0_f64.min((n - 9.0) / (amount.max(1) as f64));
    let active_color = match e.theme.as_deref() {
        Some("cyan") => CYAN,
        Some("gold") => GOLD,
        _ => GREEN,
    };
    let is_diamond = e.icon.as_deref() == Some("diamond");
    let _ = write!(s, r##"<g opacity="{:.3}">"##, ease(n - t, 0.0, 5.0));
    for i in 0..amount {
        let on = i < filled;
        let elapsed = if on { t - (i as f64) * step } else { -1.0 };
        let cx = ((i as f64) - (amount as f64 - 1.0) * 0.5) * 104.0;
        let _ = write!(s, r##"<g transform="translate({cx:.2} 0)">"##);
        if is_diamond {
            let (col, op, r) = if elapsed < 0.0 {
                ("#526073", 0.58, 1.12 * 0.82)
            } else {
                (active_color, 1.0, 1.12 * pop(elapsed))
            };
            emit_diamond(s, 0.0, 0.0, r, op, col);
        } else {
            let (col, op, r) = if elapsed < 0.0 {
                ("#697889", 0.65, 1.14 * 0.80)
            } else {
                (active_color, 1.0, 1.14 * pop(elapsed))
            };
            emit_cross(s, 0.0, 0.0, r, op, 0.0, col);
        }
        if (0.0..8.0).contains(&elapsed) {
            emit_gem(s, 24.0, -30.0 - elapsed * 4.0, 1.0 - elapsed / 8.0, "#fff9cc");
        }
        s.push_str("</g>");
    }
    s.push_str("</g>");
}

fn emit_contador(s: &mut String, e: &CompiledCue, f: u32, sample: f64) {
    let Some(steps) = &e.steps else { return };
    let (change, val) = steps
        .iter()
        .rev()
        .find(|(a, _)| *a <= f)
        .copied()
        .unwrap_or(steps[0]);
    let fill = if e.danger {
        RED
    } else if e.theme.as_deref() == Some("cyan") {
        CYAN
    } else {
        GOLD
    };
    let rot = if e.danger { -9.0 } else { 5.0 };
    let _ = write!(
        s,
        r##"<g transform="scale({:.4}) rotate({rot:.1})">"##,
        pop((sample - change as f64).max(0.0))
    );
    if e.flame {
        s.push_str(r##"<g transform="translate(-134 -5) scale(1.31)">"##);
        emit_icon(s, "fire");
        s.push_str("</g>");
    }
    let val_str = val.to_string();
    emit_outlined_text(s, &val_str, 0.0, 66.0, 193.0, fill, Some((INK, 26.0)), "middle", -8.0);
    emit_outlined_text(s, &val_str, 0.0, 58.0, 193.0, fill, Some((INK, 18.0)), "middle", -8.0);
    if let Some(suf) = &e.suffix {
        emit_outlined_text(s, suf, 0.0, 120.0, 48.0, "#ffffff", Some((INK, 15.0)), "middle", 0.0);
    }
    s.push_str("</g>");
}

const PAPER: &str = "#fffdf3";

/// Slides in from outside the frame and leaves the same way; `from` is where it hides.
fn sticker(s: &mut String, t: f64, n: f64, from: [f64; 2], tilt: f64) {
    let u = interpolate(t, &[0.0, 7.0, 10.0], &[1.0, -0.06, 0.0]).max(interpolate(t, &[n - 7.0, n], &[0.0, 1.0]));
    let _ = write!(s, r##"<g transform="translate({:.2} {:.2}) rotate({:.2})">"##, from[0] * u, from[1] * u, tilt + 6.0 * u);
}

/// Badge that stays on screen: `mode: "reloj"` counts seconds as HH:MM:SS; without it, people watching.
/// Its value runs evenly from one step to the next.
fn emit_marcador(s: &mut String, e: &CompiledCue, f: u32, t: f64, n: f64) {
    let Some(steps) = &e.steps else { return };
    let next = steps.iter().position(|(a, _)| *a > f).unwrap_or(steps.len());
    let (a, x) = steps[next.max(1) - 1];
    let (b, y) = steps.get(next).copied().unwrap_or((a, x));
    let u = if b > a { (t + e.start as f64 - a as f64).max(0.0) / (b - a) as f64 } else { 0.0 };
    let val = (x as f64 + (y - x) as f64 * u).round() as i64;
    let speed = if b > a { ((y - x) as f64 / (b - a) as f64).abs() / (x.abs().max(y.abs()).max(1) as f64) } else { 0.0 };
    let clock = e.mode.as_deref() == Some("reloj");
    let text = if clock {
        format!("{:02}:{:02}:{:02}", val / 3600, val / 60 % 60, val % 60)
    } else {
        let digits = val.abs().to_string();
        let mut out = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        if val < 0 { format!("-{out}") } else { out }
    };
    let wide = 122.0 + 37.5 * text.chars().map(|c| if matches!(c, ':' | ',' | '-') { 0.5 } else { 1.0 }).sum::<f64>();
    // `rank: "d"` hangs it from its right edge, so it grows inwards.
    let x0 = if e.rank.as_deref() == Some("d") { -wide } else { 0.0 };
    sticker(s, t, n, [0.0, -170.0], if clock { -1.6 } else { 1.6 });
    let beat = if !clock && speed > 0.002 { 1.0 + 0.045 * (t * 1.3).sin().abs() } else { 1.0 };
    let ink = if e.danger { RED } else { INK };
    let _ = write!(
        s,
        r##"<g transform="scale({beat:.4})"><rect x="{:.1}" y="-34" width="{wide:.1}" height="84" rx="22" fill="{INK}" opacity="0.35"/><rect x="{x0:.1}" y="-42" width="{wide:.1}" height="84" rx="22" fill="{PAPER}" stroke="{INK}" stroke-width="7"/><g transform="translate({:.1} 0)">"##,
        x0 + 5.0,
        x0 + 52.0
    );
    if clock {
        let h = -(val as f64) * 6.0;
        let _ = write!(
            s,
            r##"<circle r="25" fill="#ffffff" stroke="{ink}" stroke-width="7"/><path d="M0 0V-16" stroke="{ink}" stroke-width="6" stroke-linecap="round" transform="rotate({h:.1})"/><path d="M0 0V-10" stroke="{ink}" stroke-width="6" stroke-linecap="round" transform="rotate({:.1})"/>"##,
            h / 12.0
        );
    } else {
        let shut = if t % 74.0 < 5.0 { 0.12 } else { 1.0 };
        let _ = write!(
            s,
            r##"<g transform="scale(1 {shut:.2})"><path d="M-31 0Q0 -33 31 0Q0 33 -31 0Z" fill="#ffffff" stroke="{ink}" stroke-width="7" stroke-linejoin="round"/><circle r="11" fill="#2f6bd8"/><circle r="5" fill="{INK}"/></g>"##
        );
    }
    s.push_str("</g>");
    emit_outlined_text(s, &text, x0 + 96.0, 20.0, 58.0, ink, None, "start", 0.0);
    s.push_str("</g></g>");
}

/// Paper card that opens a chapter: what the game is and what it takes to win.
fn emit_mision(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let (title, text) = (e.title.as_deref().unwrap_or(""), e.text.as_deref().unwrap_or(""));
    let wide = (text.chars().count() as f64 * 29.0 + 90.0).max(title.chars().count() as f64 * 25.0 + 130.0);
    let color = e.color.as_deref().unwrap_or("#2f9e5b");
    sticker(s, t, n, [-wide - 200.0, 0.0], -2.2);
    let _ = write!(
        s,
        r##"<rect x="9" y="-61" width="{wide:.1}" height="140" rx="16" fill="{INK}" opacity="0.35"/><rect x="0" y="-70" width="{wide:.1}" height="140" rx="16" fill="{PAPER}" stroke="{INK}" stroke-width="7"/><path d="M4 -52Q4 -66 18 -66H{:.1}V-16H4Z" fill="{color}"/>"##,
        title.chars().count() as f64 * 25.0 + 62.0
    );
    emit_outlined_text(s, title, 28.0, -28.0, 36.0, "#ffffff", None, "start", 1.0);
    emit_outlined_text(s, text, 28.0, 42.0, 48.0, INK, None, "start", 0.0);
    s.push_str("</g>");
}

fn emit_fuego(s: &mut String, e: &CompiledCue, t: f64, n: f64, f: f64) {
    let z = if e.held {
        pop(t * 0.58) * (0.95 + 0.042 * (f * 0.76).sin())
    } else {
        0.88 + 0.28 * t / n.max(1.0)
    };
    let tilt = if e.held {
        -74.0 + (f * 0.29).sin() * 8.0
    } else {
        4.0 * (f * 0.27).sin()
    };
    let flip = if !e.held && e.xy.len() > 1 && e.xy[e.xy.len() - 1][0] < e.xy[0][0] - 10.0 {
        -1.0
    } else {
        1.0
    };
    let is_cyan = e.theme.as_deref() == Some("cyan");
    let layers = if is_cyan {
        ["#0c7be8", "#35e8ff", "#b9fff8"]
    } else {
        ["#e63516", "#ff7820", "#ffcc37"]
    };
    let _ = write!(
        s,
        r##"<g transform="scale({:.4} {:.4}) rotate({tilt:.2})"><ellipse rx="367" ry="303" fill="{}"/>"##,
        z * flip,
        z,
        if is_cyan { "url(#ac-cyan)" } else { "url(#ac-hot)" }
    );
    let l = if e.held { 184.0 } else { 352.0 };
    for (i, sc) in [1.0, 0.79, 0.53].iter().enumerate() {
        let a = 32.0 * (f * 0.67 + i as f64).sin();
        let q = 46.0 * (f * 0.78 + i as f64).cos();
        let _ = write!(
            s,
            r##"<g transform="scale({sc})"><path d="M120 15C119 -84 32 -153 -107 -119Q-178 -95 {:.1} -162Q-253 -85 -195 -43Q-323 -32 {:.1} -90Q-331 11 -209 25Q-260 63 {:.1} 44C-226 189 122 210 120 15" fill="{}"/></g>"##,
            -l + a,
            -l - 104.0 + q,
            -l + a,
            layers[i]
        );
    }
    let _ = write!(
        s,
        r##"<circle cx="19" cy="6" r="{:.2}" fill="{}"/><circle cx="31" cy="-2" r="45" fill="#ffffff"/>"##,
        69.0 + 5.0 * f.sin(),
        if is_cyan { "#d8ffff" } else { "#ffef82" }
    );
    let fi = f as usize;
    for i in 0..11usize {
        let u = ((fi + i * 7) % 17) as f64 / 17.0;
        let rx = 27.0 * (1.0 - u);
        let ry = 11.0 * (1.0 - u);
        let cx = -180.0 - u * 349.0;
        let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
        let cy = sign * (48.0 + ((i * 91) % 133) as f64 + u * 41.0);
        let col = if is_cyan {
            if i % 2 == 1 { "#52f4ff" } else { "#ffd365" }
        } else if i % 2 == 1 {
            "#ffbd31"
        } else {
            "#ff6231"
        };
        let _ = write!(
            s,
            r##"<ellipse rx="{rx:.2}" ry="{ry:.2}" cx="{cx:.1}" cy="{cy:.1}" fill="{col}" opacity="{:.3}"/>"##,
            1.0 - u * 0.6
        );
    }
    s.push_str("</g>");
}

fn emit_impacto(s: &mut String, e: &CompiledCue, t: f64, n: f64, f: f64) {
    let p = ease(t, 0.0, n);
    let v = p.sqrt();
    let is_cyan = e.theme.as_deref() == Some("cyan");
    let _ = write!(
        s,
        r##"<g opacity="{:.3}"><circle r="{:.1}" fill="{}" opacity="{:.3}"/>"##,
        1.0 - p * p,
        138.0 + v * 285.0,
        if is_cyan { "url(#ac-cyan)" } else { "url(#ac-hot)" },
        1.0 - p
    );
    for i in 0..14usize {
        let deg = (TAU * (i as f64) / 14.0).to_degrees();
        let r = (276.0 + ((i * 17) % 137) as f64) * v;
        let ray_col = if is_cyan {
            if i % 2 == 1 { "#e6ffff" } else { "#4ef2ff" }
        } else if i % 2 == 1 {
            "#fffbe6"
        } else {
            "#ffd053"
        };
        let puff_scale = (1.0 - p) * (0.21 + v) * 1.23;
        let r1 = 68.0 + ((i * 27) % 47) as f64;
        let r2 = 66.0 + ((i * 27) % 47) as f64;
        let puff_bg = if is_cyan { "#3a8ec4" } else { "#d68553" };
        let puff_fg = if is_cyan {
            if i % 3 != 0 { "#c7f7ff" } else { "#f2ffff" }
        } else if i % 3 != 0 {
            "#ffe8cd"
        } else {
            "#fff8e6"
        };
        let _ = write!(
            s,
            r##"<g transform="rotate({deg:.2})"><path d="M{:.1} -10L{:.1} 0L{:.1} 13Z" fill="{ray_col}"/><g transform="translate({:.1} 0) scale({puff_scale:.4})"><circle r="{r1:.1}" fill="{puff_bg}"/><circle r="{r2:.1}" cx="14" cy="-9" fill="{puff_fg}"/></g></g>"##,
            r * 0.64,
            r + 128.0 * (1.0 - p),
            r * 0.71,
            r * 0.76
        );
    }
    let star_sc = (1.0 - p).powi(2) * 1.1;
    let _ = write!(
        s,
        r##"<g transform="scale({star_sc:.4}) rotate({:.1})"><path fill="{}" d="M0 -262L53 -102L192 -186L115 -41L311 20L95 69L178 213L35 103L0 272L-51 108L-196 207L-90 42L-236 -15L-105 -41L-170 -179L-36 -100Z"/></g>
<circle r="{:.1}" fill="none" stroke="{}" stroke-width="{:.2}"/></g>"##,
        f * 6.0,
        if is_cyan { "#e6ffff" } else { "#fff9c1" },
        31.0 + 447.0 * v,
        if is_cyan { "#9df9ff" } else { "#fff5c3" },
        21.0 * (1.0 - p)
    );
}

fn emit_cura(s: &mut String, t: f64, n: f64) {
    let _ = write!(
        s,
        r##"<g><ellipse cx="0" cy="-19" rx="448" ry="368" opacity="{:.3}" fill="url(#ac-heal)"/>"##,
        0.81 * (t / n.max(1.0) * PI).sin()
    );
    for j in 0..2 {
        let v = ease(t - (j as f64) * 4.0, 0.0, (n - 5.0).max(1.0));
        let _ = write!(
            s,
            r##"<g opacity="{:.3}" transform="translate(0 {:.1}) rotate({:.1}) scale({:.4} 0.214)"><ellipse rx="278" ry="216" stroke="#73ffc2" stroke-width="12" fill="none"/><ellipse rx="283" ry="228" stroke="#f8fff8" stroke-width="6" fill="none"/></g>"##,
            (v * PI).sin(),
            107.0 - 414.0 * v,
            -12.0 + 18.0 * v,
            1.0 + 0.15 * v
        );
    }
    for i in 0..11usize {
        let u = ease(t - ((i % 5) * 2) as f64, 0.0, (n - 8.0).max(1.0));
        let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
        let x = sign * (150.0 + ((i * 71) % 184) as f64 + 31.0 * (u * 2.7 + i as f64).cos());
        let y = 85.0 - u * (340.0 + ((i * 47) % 226) as f64);
        let k = (PI * u).sin();
        if i % 3 == 2 {
            emit_gem(s, x, y, k, "#c0fff0");
        } else {
            let r = k * (0.46 + 0.085 * ((i % 6) as f64));
            emit_cross(s, x, y, r, 1.0, if i % 2 == 1 { 9.0 } else { -9.0 }, GREEN);
        }
    }
    s.push_str("</g>");
}

fn emit_trazo(s: &mut String, t: f64, n: f64) {
    let op = ease(n - t, 0.0, 4.0);
    let len = 1360.0;
    let off = len * (1.0 - ease(t, 1.0, 11.0));
    let _ = write!(
        s,
        r##"<g transform="rotate(-13)" opacity="{op:.3}">
<path d="M167 -101C20 -213 -259 -132 -217 33C-179 188 208 178 228 3Q237 -102 81 -132" stroke="{INK}" stroke-width="19" stroke-linecap="round" fill="none" stroke-dasharray="{len:.1}" stroke-dashoffset="{off:.1}"/>
<path d="M167 -101C20 -213 -259 -132 -217 33C-179 188 208 178 228 3Q237 -102 81 -132" stroke="{GOLD}" stroke-width="11" stroke-linecap="round" fill="none" stroke-dasharray="{len:.1}" stroke-dashoffset="{off:.1}"/>"##
    );
    if t >= 8.0 {
        let _ = write!(
            s,
            r##"<g transform="scale({:.4})"><path d="M460 -194Q328 -216 226 -91L234 -160L226 -91L300 -85" stroke="{INK}" stroke-width="30" stroke-linejoin="round" stroke-linecap="round" fill="none"/><path d="M460 -194Q328 -216 226 -91L234 -160L226 -91L300 -85" stroke="{GOLD}" stroke-width="16" stroke-linejoin="round" stroke-linecap="round" fill="none"/></g>"##,
            pop(t - 8.0)
        );
    }
    s.push_str("</g>");
}

fn emit_pulso(s: &mut String, t: f64, n: f64) {
    let _ = write!(
        s,
        r##"<g opacity="{:.3}"><ellipse rx="255" ry="175" fill="url(#ac-heal)" opacity="0.51"/>"##,
        (PI * t / n.max(1.0)).sin()
    );
    for i in 0..4 {
        let ang = (i as f64) * 1.71 + 0.3;
        emit_gem(
            s,
            ang.cos() * (84.0 + t * 5.0),
            ang.sin() * (71.0 + t * 4.0),
            (t / n.max(1.0) * PI).sin() * 1.13,
            "#f0ffda",
        );
    }
    s.push_str("</g>");
}

fn emit_sorpresa(s: &mut String, t: f64, n: f64) {
    let _ = write!(
        s,
        r##"<g transform="rotate(18) scale({:.4})" opacity="{:.3}">"##,
        pop(t),
        ease(n - t, 0.0, 4.0)
    );
    for i in [-1, 0, 1] {
        let rot = 27 + 37 * i;
        let ty = -7 * if i == 0 { 4 } else { 1 };
        let _ = write!(
            s,
            r##"<path d="M0 -21L-15 -82L12 -96Z" transform="rotate({rot}) translate(0 {ty})" stroke="{INK}" stroke-linejoin="round" stroke-width="10" fill="{GOLD}"/>"##
        );
    }
    s.push_str("</g>");
}

fn emit_velocidad(s: &mut String, t: f64, n: f64) {
    let _ = write!(
        s,
        r##"<g opacity="{:.3}">"##,
        0.52 * (PI * t / n.max(1.0)).sin()
    );
    for i in 0..57usize {
        let r = 530.0 + ((71.0 * i as f64 - t * 32.0 + 1340.0).rem_euclid(290.0));
        let col = if i % 3 != 0 { "#fff7dd" } else { INK };
        let deg = (i as f64) * 360.0 / 57.0;
        let _ = write!(
            s,
            r##"<path d="M{r:.1} 0L1480 -26L1480 16Z" fill="{col}" transform="scale(1.5 0.79) rotate({deg:.2})"/>"##
        );
    }
    s.push_str("</g>");
}

fn emit_huzz(s: &mut String, e: &CompiledCue, t: f64, f: u32) {
    let txt = e.text.as_deref().unwrap_or("HUZZ");
    let beat = f % 5;
    let sc = (if beat < 2 { 1.16 } else { 0.98 }) * pop(t);
    let rot = (if f % 2 == 0 { -7.0 } else { 6.0 }) + (f as f64 * 1.4).sin() * 3.0;
    let dy = if beat < 2 { -12.0 } else { 4.0 };
    let _ = write!(
        s,
        r##"<g transform="translate(0 {dy:.1}) rotate({rot:.2}) scale({sc:.4})">"##
    );
    emit_outlined_text(s, txt, 0.0, 24.0, 136.0, "#ff2a38", Some(("#101020", 34.0)), "middle", -2.0);
    emit_outlined_text(s, txt, 0.0, 14.0, 136.0, "#ff2a38", Some(("#ffffff", 18.0)), "middle", -2.0);
    s.push_str("</g>");
}

fn emit_calendario(s: &mut String, e: &CompiledCue, t: f64) {
    s.push_str("<g>");
    if t < 2.0 {
        let op = if t < 0.5 { 0.78 } else { 0.30 };
        let _ = write!(
            s,
            r##"<rect x="-1400" y="-1400" width="2800" height="3600" fill="#ffffff" opacity="{op:.2}"/>"##
        );
    }
    let _ = write!(
        s,
        r##"<g transform="scale({:.4})">
<rect x="-112" y="-116" width="224" height="236" rx="28" fill="#0d1326" opacity="0.32" transform="translate(8 12)"/>
<rect x="-112" y="-116" width="224" height="236" rx="28" fill="#ffffff" stroke="{INK}" stroke-width="9"/>
<path d="M-112 -88Q-112 -116 -84 -116H84Q112 -116 112 -88V-42H-112Z" fill="#e9353f" stroke="{INK}" stroke-width="9"/>"##,
        pop(t)
    );
    emit_outlined_text(
        s,
        e.month.as_deref().unwrap_or("MAY"),
        0.0,
        -62.0,
        46.0,
        "#ffffff",
        None,
        "middle",
        2.0,
    );
    emit_outlined_text(
        s,
        e.day.as_deref().unwrap_or("04"),
        0.0,
        76.0,
        118.0,
        INK,
        None,
        "middle",
        -3.0,
    );
    s.push_str("</g></g>");
}

fn emit_corazon(s: &mut String, t: f64, f: f64) {
    let sc = pop(t) * (1.0 + 0.08 * (f * 0.45).sin());
    let bob = -10.0 * (f * 0.28).sin();
    let _ = write!(
        s,
        r##"<g transform="translate(0 {bob:.2}) scale({sc:.4})">
<path fill="#ff2e4c" stroke="{INK}" stroke-width="10" stroke-linejoin="round" d="M0 44C-6 36 -58 6 -50 -22C-42 -52 -14 -50 0 -29C14 -49 42 -52 50 -22C58 7 10 34 0 44Z"/>
<ellipse cx="-18" cy="-22" rx="11" ry="6" transform="rotate(-28 -18 -22)" fill="#ff9eb0"/>
</g>"##
    );
}

fn emit_movil(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let enter = ease(t, 0.0, 6.0);
    let prog = if n > 1.0 { t / (n - 1.0) } else { 0.0 };
    let y_off = 120.0 * (1.0 - enter).powi(2) + (t * 0.24).cos() * 8.0;
    let x_off = (t * 0.20).sin() * 10.0;
    let rot = (t * 0.26).sin() * 1.5;
    let sc = (0.95 + 0.05 * enter) * (1.0 + 0.05 * prog);
    let mode = e.mode.as_deref().unwrap_or("lista");
    let dark = e.theme.as_deref() == Some("dark");
    let bg = if mode == "llamada" {
        "#1f3056"
    } else if dark {
        "#0f172a"
    } else {
        "#f7f9fc"
    };

    s.push_str("<g>");
    if dark {
        s.push_str(
            r##"<rect x="-1400" y="-1800" width="2800" height="3600" fill="#091126" opacity="0.62"/>"##,
        );
    }
    let _ = write!(
        s,
        r##"<g transform="translate({x_off:.2} {y_off:.2}) rotate({rot:.2}) scale({sc:.4})">
<rect x="-330" y="-500" width="660" height="960" rx="54" fill="#182338" stroke="#0c1222" stroke-width="16"/>
<rect x="-306" y="-474" width="612" height="908" rx="38" fill="{bg}"/>
<rect x="-92" y="-456" width="184" height="22" rx="11" fill="#182338"/>"##
    );

    match mode {
        "chat" => {
            s.push_str(r##"<rect x="-306" y="-424" width="612" height="122" fill="#e9eff8"/><circle cx="-215" cy="-362" r="42" fill="#56a0c6" stroke="#101730" stroke-width="5"/>"##);
            emit_outlined_text(s, "N", -215.0, -346.0, 48.0, "#ffffff", None, "middle", 0.0);
            emit_outlined_text(s, e.title.as_deref().unwrap_or("Nina"), -152.0, -364.0, 48.0, INK, None, "start", 0.0);
            emit_outlined_text(s, e.subtitle.as_deref().unwrap_or("En línea"), -152.0, -324.0, 30.0, "#32a866", None, "start", 0.0);
            s.push_str(r##"<rect x="-268" y="-250" width="520" height="236" rx="30" fill="#ffffff" stroke="#d5dfee" stroke-width="4"/>"##);
            emit_outlined_text(s, e.text.as_deref().unwrap_or("Estudiando en la"), -232.0, -175.0, 44.0, INK, None, "start", 0.0);
            emit_outlined_text(s, e.label.as_deref().unwrap_or("biblioteca todavía"), -232.0, -115.0, 44.0, INK, None, "start", 0.0);
            emit_outlined_text(s, e.time.as_deref().unwrap_or("01:58 AM"), 220.0, -42.0, 32.0, "#7c8aa6", None, "end", 0.0);
            s.push_str(r##"<rect x="-60" y="32" width="320" height="106" rx="28" fill="#2543ef"/>"##);
            emit_outlined_text(s, "Te espero ❤️", 100.0, 98.0, 42.0, "#ffffff", None, "middle", 0.0);
        }
        "llamada" => {
            let r = 96.0 * (1.0 + 0.06 * (t * 0.45).sin());
            let _ = write!(
                s,
                r##"<circle cx="0" cy="-215" r="{r:.1}" fill="#324a7d"/><path fill="#ff7aa8" d="M0 -174C-5 -181 -48 -206 -42 -229C-35 -254 -11 -252 0 -234C11 -252 35 -254 42 -229C48 -206 6 -181 0 -174Z"/>"##
            );
            emit_outlined_text(s, e.title.as_deref().unwrap_or("Nina"), 0.0, -42.0, 72.0, "#ffffff", None, "middle", 0.0);
            emit_outlined_text(s, e.subtitle.as_deref().unwrap_or("Llamando..."), 0.0, 24.0, 40.0, "#b8cff5", None, "middle", 0.0);
            s.push_str(r##"<circle cx="0" cy="245" r="76" fill="#ef3b47" stroke="#ffffff" stroke-width="6"/><rect x="-34" y="233" width="68" height="24" rx="12" fill="#ffffff"/>"##);
        }
        "total" => {
            s.push_str(r##"<rect x="-306" y="-474" width="612" height="196" rx="38" fill="#e9353f"/><rect x="-306" y="-316" width="612" height="44" fill="#e9353f"/><rect x="-92" y="-456" width="184" height="22" rx="11" fill="#182338"/>"##);
            let store_title = format!("🐾 {}", e.store.as_deref().unwrap_or("Patitas"));
            emit_outlined_text(s, &store_title, 0.0, -342.0, 58.0, "#ffffff", None, "middle", 0.0);
            emit_outlined_text(s, e.title.as_deref().unwrap_or("Compraste"), 0.0, -194.0, 58.0, INK, None, "middle", 0.0);
            let _ = write!(
                s,
                r##"<g transform="translate(0 -24) scale({:.4})">"##,
                1.0 + 0.07 * (t * 0.48).sin()
            );
            emit_outlined_text(s, e.big_num.as_deref().unwrap_or("19"), 0.0, 68.0, 240.0, "#e9353f", None, "middle", -8.0);
            s.push_str("</g>");
            emit_outlined_text(s, e.subtitle.as_deref().unwrap_or("perros"), 0.0, 148.0, 64.0, INK, None, "middle", 0.0);
            s.push_str(r##"<rect x="-220" y="234" width="440" height="92" rx="46" fill="#182338"/>"##);
            emit_outlined_text(s, e.button.as_deref().unwrap_or("Volver a pedir"), 0.0, 294.0, 42.0, "#ffffff", None, "middle", 0.0);
        }
        _ => {
            emit_outlined_text(
                s,
                e.title.as_deref().unwrap_or("Recientes"),
                0.0,
                -340.0,
                64.0,
                if dark { "#f8fafc" } else { INK },
                None,
                "middle",
                0.0,
            );
            if let Some(sub) = &e.subtitle {
                emit_outlined_text(
                    s,
                    sub,
                    0.0,
                    -286.0,
                    36.0,
                    if dark { "#38bdf8" } else { "#5b6b88" },
                    None,
                    "middle",
                    0.0,
                );
            }
            if let Some(items) = &e.items {
                for (idx, it) in items.iter().enumerate() {
                    let r_in = ease(t, (idx * 4) as f64, (idx * 4 + 7) as f64);
                    let rx = 42.0 * (1.0 - r_in);
                    let iy = -190.0 + (idx as f64) * 146.0;
                    let _ = write!(
                        s,
                        r##"<g opacity="{r_in:.3}" transform="translate({rx:.1} {iy:.1})"><rect x="-274" y="-56" width="548" height="120" rx="24" fill="{}" stroke="{}" stroke-width="4"/><circle cx="-204" cy="4" r="38" fill="{}"/>"##,
                        if dark { "#1e293b" } else { "#ffffff" },
                        if dark { "#334155" } else { "#dce4f2" },
                        it.color.as_deref().unwrap_or("#ff8c7a")
                    );
                    emit_outlined_text(s, it.badge.as_deref().unwrap_or("•"), -204.0, 20.0, 44.0, "#ffffff", None, "middle", 0.0);
                    emit_outlined_text(s, &it.label, -144.0, 18.0, 44.0, if dark { "#f8fafc" } else { INK }, None, "start", 0.0);
                    emit_outlined_text(s, &it.right, 246.0, 16.0, 36.0, if dark { "#fbbf24" } else { "#64748b" }, None, "end", 0.0);
                    s.push_str("</g>");
                }
            }
        }
    }

    emit_hands(s);
    s.push_str("</g></g>");
}

fn emit_recibo(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let enter = ease(t, 0.0, 6.0);
    let prog = if n > 1.0 { t / (n - 1.0) } else { 0.0 };
    let y_off = 120.0 * (1.0 - enter).powi(2) + (t * 0.26).cos() * 12.0;
    let x_off = (t * 0.22).sin() * 16.0;
    let rot = (t * 0.28).sin() * 2.4;
    let sc = (0.94 + 0.06 * enter) * (1.0 + 0.12 * prog);
    let st_pop = if t < 22.0 { 0.0 } else { pop(t - 22.0) };
    let hi = ease(t, 52.0, 68.0);
    let _ = write!(
        s,
        r##"<g transform="translate({x_off:.2} {y_off:.2}) rotate({rot:.2}) scale({sc:.4})">
<rect x="-310" y="-470" width="620" height="860" rx="18" fill="#fffdf7" stroke="{INK}" stroke-width="10"/>
<circle cx="0" cy="-372" r="32" fill="#ef3b47"/>
<circle cx="-34" cy="-408" r="13" fill="#ef3b47"/><circle cx="0" cy="-422" r="13" fill="#ef3b47"/><circle cx="34" cy="-408" r="13" fill="#ef3b47"/>"##
    );
    emit_outlined_text(s, e.store.as_deref().unwrap_or("PATITAS"), 0.0, -270.0, 68.0, INK, None, "middle", 3.0);
    emit_outlined_text(s, e.subtitle.as_deref().unwrap_or("Tienda de mascotas"), 0.0, -212.0, 38.0, "#64748b", None, "middle", 0.0);
    s.push_str(r##"<path d="M-256 -170H256" stroke="#cbd5e1" stroke-width="6" stroke-dasharray="14 12"/>"##);
    emit_outlined_text(s, e.item.as_deref().unwrap_or("1 CACHORRO"), 0.0, -70.0, 66.0, INK, None, "middle", 0.0);
    if st_pop > 0.0 {
        let _ = write!(
            s,
            r##"<g transform="translate(0 20) rotate(-5) scale({st_pop:.4})"><rect x="-210" y="-56" width="420" height="106" rx="18" fill="#dcfce7" stroke="#16a34a" stroke-width="8"/>"##
        );
        emit_outlined_text(s, e.stamp.as_deref().unwrap_or("PAGADO"), 0.0, 22.0, 78.0, "#16a34a", None, "middle", 2.0);
        s.push_str("</g>");
    }
    s.push_str(r##"<g transform="translate(0 155)">"##);
    for i in 0..24 {
        let w = if i % 3 == 0 { 10 } else if i % 2 == 0 { 5 } else { 8 };
        let _ = write!(s, r##"<rect x="{}" y="-46" width="{w}" height="92" fill="{INK}"/>"##, -216 + i * 18);
    }
    s.push_str("</g>");
    if hi > 0.0 {
        let _ = write!(
            s,
            r##"<rect x="-190" y="224" width="{:.1}" height="58" rx="12" fill="#fde047" opacity="0.88"/>"##,
            380.0 * hi
        );
    }
    emit_outlined_text(s, e.order.as_deref().unwrap_or("Pedido #0019"), 0.0, 268.0, 42.0, INK, None, "middle", 0.0);
    emit_hands(s);
    s.push_str("</g>");
}

fn emit_ojos(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let half = (n / 2.0).floor().max(12.0);
    let open_count = e.eyes.unwrap_or(if t < half { 1 } else { 6 });
    let rnk = if open_count >= 6 {
        "S"
    } else if open_count <= 1 {
        "F"
    } else {
        "A"
    };
    let _ = write!(
        s,
        r##"<g transform="scale({:.4})"><rect x="-560" y="-270" width="1120" height="540" rx="34" fill="#182442" stroke="{GOLD}" stroke-width="9" opacity="0.96"/><rect x="-490" y="-215" width="440" height="430" rx="28" fill="#8b887e" stroke="#36342f" stroke-width="10"/>"##,
        pop(t)
    );
    for i in 0..6 {
        let cx = -360isize + ((i % 2) as isize) * 180;
        let cy = -125isize + ((i / 2) as isize) * 125;
        let _ = write!(s, r##"<g transform="translate({cx} {cy})">"##);
        if i < open_count {
            s.push_str(r##"<path d="M-56 0Q0 -42 56 0Q0 42 -56 0Z" fill="#ffe45e" stroke="#2c2414" stroke-width="7"/><ellipse cx="0" cy="0" rx="13" ry="26" fill="#181410"/>"##);
        } else {
            s.push_str(r##"<path d="M-52 0Q0 22 52 0" fill="none" stroke="#3c3a34" stroke-width="9" stroke-linecap="round"/>"##);
        }
        s.push_str("</g>");
    }
    emit_outlined_text(s, "RANGO", 240.0, -85.0, 56.0, "#d7e4ff", None, "middle", 3.0);
    emit_outlined_text(
        s,
        rnk,
        240.0,
        135.0,
        220.0,
        if rnk == "S" { GOLD } else { "#ff6b74" },
        Some((INK, 18.0)),
        "middle",
        0.0,
    );
    s.push_str("</g>");
}

fn emit_rayo(s: &mut String, e: &CompiledCue, t: f64, f: f64) {
    let [x0, y0] = sample_xy(&e.xy,t);
    let to = e
        .to_xy
        .as_ref()
        .filter(|v| !v.is_empty())
        .map(|v| sample_xy(v,t))
        .unwrap_or([x0 + 420.0, y0]);
    let dx = to[0] - x0;
    let dy = to[1] - y0;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
    let mut pts = String::new();
    for i in 0..9 {
        let u = i as f64 / 8.0;
        let jitter = if i == 0 || i == 8 {
            0.0
        } else {
            (f as f64 * 2.3 + i as f64 * 4.7).sin() * 42.0
        };
        let px = dx * u - (dy / dist) * jitter;
        let py = dy * u + (dx / dist) * jitter;
        if i > 0 {
            pts.push(' ');
        }
        let _ = write!(pts, "{px:.1},{py:.1}");
    }
    let op = 0.75 + 0.25 * (1.0 - (f % 2.0 - 1.0).abs());
    let _ = write!(
        s,
        r##"<g opacity="{op:.2}"><polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-width="28" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/><polyline points="{pts}" fill="none" stroke="#ffffff" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/></g>"##
    );
}

fn emit_reloj(s: &mut String, e: &CompiledCue, t: f64) {
    let _ = write!(
        s,
        r##"<g transform="scale({:.4})"><circle cx="0" cy="0" r="168" fill="#101a34" stroke="{GOLD}" stroke-width="12"/><circle cx="0" cy="0" r="144" fill="#19294d"/>"##,
        pop(t)
    );
    for i in 0..12 {
        let a = (i as f64) * PI / 6.0;
        let sw = if i % 3 == 0 { 8 } else { 4 };
        let _ = write!(
            s,
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#cfe2ff" stroke-width="{sw}"/>"##,
            a.sin() * 114.0,
            -a.cos() * 114.0,
            a.sin() * 132.0,
            -a.cos() * 132.0
        );
    }
    let _ = write!(
        s,
        r##"<line x1="0" y1="0" x2="0" y2="-82" stroke="#ffffff" stroke-width="11" stroke-linecap="round"/>
<line x1="0" y1="0" x2="18" y2="-106" stroke="#ff5964" stroke-width="8" stroke-linecap="round"/>
<circle cx="0" cy="0" r="12" fill="{GOLD}"/>
<rect x="-125" y="132" width="250" height="62" rx="16" fill="#0d1426" stroke="{CYAN}" stroke-width="5"/>"##
    );
    emit_outlined_text(s, e.time.as_deref().unwrap_or("00:01"), 0.0, 177.0, 46.0, CYAN, None, "middle", 3.0);
    s.push_str("</g>");
}

fn emit_version(s: &mut String, e: &CompiledCue, t: f64) {
    let _ = write!(
        s,
        r##"<g transform="scale({:.4})"><rect x="-220" y="-38" width="440" height="76" rx="16" fill="#131d36" stroke="{GOLD}" stroke-width="6" opacity="0.92"/>"##,
        pop(t)
    );
    emit_outlined_text(s, e.text.as_deref().unwrap_or("VERSIÓN DE KADE"), 0.0, 14.0, 36.0, GOLD, None, "middle", 2.0);
    s.push_str("</g>");
}

/// Non-modal tilted corner sticker badge (e.g., "LOSS #7" — crisp white card + bold colored border, zero backdrop!).
fn emit_sello(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let txt = e.text.as_deref().or(e.label.as_deref()).unwrap_or("LOSS #7");
    let accent = e.color.as_deref().unwrap_or(if e.danger { "#d92638" } else { "#1d4ed8" });
    let angle = e.angle.unwrap_or(-5.5);
    let fade_in = ease(t, 0.0, 2.5);
    let fade_out = 1.0 - ease(t, (n - 4.0).max(1.0), n);
    let op = (fade_in * fade_out).clamp(0.0, 1.0);
    let sc = interpolate(t, &[0.0, 2.0, 4.5, 7.0], &[1.32, 0.94, 1.03, 1.0]);
    let chars = txt.chars().count().max(3) as f64;
    let w = (chars * 54.0 + 96.0).clamp(320.0, 660.0);
    let h = 136.0;
    let hw = w * 0.5;
    let hh = h * 0.5;
    let _ = write!(
        s,
        r##"<g opacity="{op:.3}" transform="rotate({angle:.2}) scale({sc:.4})">
<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" rx="18" fill="#0d1324" opacity="0.32"/>
<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" rx="18" fill="#ffffff" stroke="{accent}" stroke-width="11"/>"##,
        -hw + 8.0,
        -hh + 10.0,
        -hw,
        -hh
    );
    emit_outlined_text(s, txt, 0.0, 28.0, 76.0, accent, None, "middle", 1.5);
    s.push_str("</g>");
}

/// Non-modal flush corner editorial tag (e.g., "REPLAY" — clean white ribbon with colored accent stripe, zero backdrop!).
fn emit_cinta(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let txt = e.text.as_deref().or(e.label.as_deref()).unwrap_or("REPLAY");
    let accent = e.color.as_deref().unwrap_or("#1d4ed8");
    let slide = ease(t, 0.0, 4.0);
    let fade_out = 1.0 - ease(t, (n - 4.0).max(1.0), n);
    let op = (slide * fade_out).clamp(0.0, 1.0);
    let tx = -120.0 * (1.0 - slide).powi(2);
    let chars = txt.chars().count().max(3) as f64;
    let w = (chars * 38.0 + 92.0).clamp(220.0, 480.0);
    let h = 84.0;
    let hw = w * 0.5;
    let hh = h * 0.5;
    let _ = write!(
        s,
        r##"<g opacity="{op:.3}" transform="translate({tx:.1} 0)">
<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" rx="10" fill="#0c1428" opacity="0.24"/>
<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" rx="10" fill="#ffffff" stroke="#dbe4f3" stroke-width="3"/>
<rect x="{:.1}" y="{:.1}" width="14" height="{h:.1}" rx="4" fill="{accent}"/>"##,
        -hw + 5.0,
        -hh + 6.0,
        -hw,
        -hh,
        -hw,
        -hh
    );
    emit_outlined_text(s, txt, 8.0, 17.0, 48.0, accent, None, "middle", 2.2);
    s.push_str("</g>");
}

/// World-anchored spinning golden cartoon dizzy stars orbiting a character's 3D head!
fn emit_estrellas_mareo(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let fade_in = ease(t, 0.0, 3.0);
    let fade_out = 1.0 - ease(t, (n - 7.0).max(1.0), n);
    let op = (fade_in * fade_out).clamp(0.0, 1.0);
    let accent = e.color.as_deref().unwrap_or("#ffe033");
    let count = e.amount.unwrap_or(2).clamp(1, 4);
    let _ = write!(s, r##"<g opacity="{op:.3}">"##);
    for i in 0..count {
        let ang = t * 0.22 + (i as f64) * TAU / (count as f64);
        let ox = ang.cos() * 102.0;
        let oy = ang.sin() * 54.0;
        let spin = (t * 10.0 + (i as f64) * 45.0) % 360.0;
        let sc = 0.84 + 0.22 * ang.sin();
        let _ = write!(
            s,
            r##"<g transform="translate({ox:.1} {oy:.1}) rotate({spin:.1}) scale({sc:.3})">
<polygon points="0,-44 12,-14 44,-14 18,6 28,38 0,18 -28,38 -18,6 -44,-14 -12,-14" fill="{accent}" stroke="#1c1917" stroke-width="6" stroke-linejoin="round"/>
<polygon points="0,-24 6,-8 22,-8 10,2 14,18 0,9 -14,18 -10,2 -22,-8 -6,-8" fill="#fff9c4" opacity="0.65"/>
</g>"##
        );
    }
    s.push_str("</g>");
}

/// World-anchored non-modal anime manga reaction marks (`gota`, `shock`, `brillo`, `risa`).
fn emit_reaccion_manga(s: &mut String, e: &CompiledCue, t: f64, n: f64) {
    let mode = e.mode.as_deref().unwrap_or("gota");
    let fade_in = ease(t, 0.0, 2.5);
    let fade_out = 1.0 - ease(t, (n - 4.0).max(1.0), n);
    let op = (fade_in * fade_out).clamp(0.0, 1.0);
    let sc = pop(t);
    match mode {
        "shock" => {
            let _ = write!(s, r##"<g opacity="{op:.3}" transform="scale({sc:.4})">"##);
            for (ang, len) in [(-48.0, 62.0), (-24.0, 78.0), (0.0, 64.0)] {
                let rad = (ang as f64).to_radians();
                let x1 = rad.cos() * 44.0;
                let y1 = rad.sin() * 44.0;
                let x2 = rad.cos() * (44.0 + len);
                let y2 = rad.sin() * (44.0 + len);
                let _ = write!(
                    s,
                    r##"<line x1="{x1:.1}" y1="{y1:.1}" x2="{x2:.1}" y2="{y2:.1}" stroke="#111827" stroke-width="14" stroke-linecap="round"/>
<line x1="{x1:.1}" y1="{y1:.1}" x2="{x2:.1}" y2="{y2:.1}" stroke="#fde047" stroke-width="7" stroke-linecap="round"/>"##
                );
            }
            s.push_str("</g>");
        }
        "brillo" => {
            let pulse = 0.86 + 0.18 * (t * 0.45).sin();
            let col = e.color.as_deref().unwrap_or("#ffe04a");
            let _ = write!(s, r##"<g opacity="{op:.3}" transform="scale({:.3})">"##, sc * pulse);
            for &(ox, oy, sr) in &[(-56.0, -34.0, 0.95), (62.0, -18.0, 0.72), (18.0, -72.0, 0.56)] {
                let _ = write!(
                    s,
                    r##"<path transform="translate({ox:.1} {oy:.1}) scale({sr:.2})" d="M0 -36Q6 -6 36 0Q6 6 0 36Q-6 6 -36 0Q-6 -6 0 -36Z" fill="{col}" stroke="#1c1917" stroke-width="5" stroke-linejoin="round"/>"##
                );
            }
            s.push_str("</g>");
        }
        "risa" => {
            let bob = (t * 0.65).sin() * 6.0;
            let _ = write!(s, r##"<g opacity="{op:.3}" transform="translate(0 {bob:.1}) scale({sc:.4})">"##);
            for &(ox, oy, rot) in &[(-62.0, -28.0, -18.0), (62.0, -28.0, 18.0)] {
                let _ = write!(
                    s,
                    r##"<g transform="translate({ox:.1} {oy:.1}) rotate({rot:.1})">
<path d="M-18 -14L18 0L-18 14" fill="none" stroke="#111827" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M-18 -14L18 0L-18 14" fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
</g>"##
                );
            }
            s.push_str("</g>");
        }
        _ => {
            // Classic glossy anime temple sweat drop (`gota`)
            let drop_y = (t * 0.9).min(18.0);
            let _ = write!(
                s,
                r##"<g opacity="{op:.3}" transform="translate(0 {drop_y:.1}) scale({sc:.4})">
<path d="M0 -42 C18 -14 26 8 26 20 C26 35 14 46 0 46 C-14 46 -26 35 -26 20 C-26 8 -18 -14 0 -42 Z" fill="#60d5ff" stroke="#101828" stroke-width="6" stroke-linejoin="round"/>
<ellipse cx="-8" cy="14" rx="5" ry="12" transform="rotate(-14 -8 14)" fill="#ffffff" opacity="0.88"/>
</g>"##
            );
        }
    }
}

fn emit_subtitle(
    s: &mut String,
    word: &WordTiming,
    f: f64,
    canvas: [u32; 2],
    cinema: bool,
    y_override: Option<f64>,
    text_scale: f64,
) {
    let [cw, ch] = canvas;
    let portrait = ch > cw;
    let dt = (f - word.start_frame as f64).max(0.0);
    let text = &word.word;
    let chars = text.chars().count().max(1) as f64;

    if cinema {
        let cy = y_override.unwrap_or(if portrait { 1480.0 } else { 904.0 });
        let size = interpolate(dt, &[0.0, 1.5, 4.0], &[0.88, 1.081, 1.0]);
        let max_w = if portrait { cw as f64 - 120.0 } else { 1470.0 };
        let is_upper = text == &text.to_uppercase() && text.chars().any(|c| c.is_alphabetic());
        let base_px: f64 = if portrait {
            if is_upper { 106.0 } else { 96.0 }
        } else if is_upper {
            111.0
        } else {
            102.0
        };
        let px = (base_px * text_scale).min(max_w / (chars * 0.62));
        let _ = write!(
            s,
            r##"<g transform="translate({:.1} {cy:.1}) scale({size:.4})">"##,
            cw as f64 / 2.0
        );
        // Deep drop-shadow pass + crisp outline + vibrant fill
        emit_outlined_text(
            s,
            text,
            0.0,
            39.0,
            px,
            "#101020",
            Some(("#101020", 21.0)),
            "middle",
            -1.6,
        );
        emit_outlined_text(
            s,
            text,
            0.0,
            33.0,
            px,
            &word.color,
            Some(("#101020", 15.0)),
            "middle",
            -1.6,
        );
        s.push_str("</g>");
    } else {
        // Classic bold style
        let cy = y_override.unwrap_or(if portrait {
            ch as f64 * 0.78
        } else {
            ch as f64 - cw as f64 * 0.053
        });
        let size = interpolate(dt, &[0.0, 1.5, 4.0], &[0.93, 1.049, 1.0]);
        let px = cw as f64 * if portrait { 0.088 } else { 0.053 };
        let _ = write!(
            s,
            r##"<g transform="translate({:.1} {cy:.1}) scale({size:.4})">"##,
            cw as f64 / 2.0
        );
        emit_outlined_text(s, text, 0.0, 6.0, px, "#110c1b", Some(("#110c1b", 22.0)), "middle", -1.7);
        emit_outlined_text(s, text, 0.0, 0.0, px, &word.color, Some(("#110c1b", 18.0)), "middle", -1.7);
        s.push_str("</g>");
    }
}

/// Two to four words at once, each in its own colour, on one line or two.
fn emit_phrase(s: &mut String, said: &[WordTiming], f: f64, canvas: [u32; 2], y: Option<f64>, text_scale: f64) {
    let [cw, ch] = canvas;
    let portrait = ch > cw;
    let cy = y.unwrap_or(if portrait { 1480.0 } else { 904.0 });
    let long = |ws: &[WordTiming]| ws.iter().map(|w| w.word.chars().count() + 1).sum::<usize>().max(2) - 1;
    // Portrait has no room for a long line: it breaks where both halves are closest in length.
    let split = (portrait && long(said) > 13).then(|| (1..said.len()).min_by_key(|&i| long(&said[..i]).abs_diff(long(&said[i..])))).flatten();
    let lines: Vec<&[WordTiming]> = match split {
        Some(i) => vec![&said[..i], &said[i..]],
        None => vec![said],
    };
    let widest = lines.iter().map(|l| long(l)).max().unwrap_or(1) as f64;
    let room = cw as f64 - if portrait { 120.0 } else { 450.0 };
    let px = (if portrait { 96.0 } else { 84.0 } * text_scale).min(room / (widest * 0.60));
    let pop = interpolate((f - said[0].start_frame as f64).max(0.0), &[0.0, 1.5, 4.0], &[0.86, 1.06, 1.0]);
    let _ = write!(s, r##"<g transform="translate({:.1} {cy:.1}) scale({pop:.4})" font-family="{FONT_FAMILY}" font-weight="900" font-size="{px:.2}" text-anchor="middle" letter-spacing="-1.2" stroke-linejoin="round">"##, cw as f64 / 2.0);
    for (dy, stroke) in [(px * 0.07, Some(0.24)), (0.0, Some(0.17)), (0.0, None)] {
        for (i, line) in lines.iter().enumerate() {
            let y = px * 0.34 + dy + (i as f64 - (lines.len() - 1) as f64) * px * 1.08;
            let _ = match stroke {
                Some(w) => write!(s, r##"<text x="0" y="{y:.1}" fill="none" stroke="#101020" stroke-width="{:.1}">"##, px * w),
                None => write!(s, r##"<text x="0" y="{y:.1}">"##),
            };
            for (k, w) in line.iter().enumerate() {
                let gap = if k > 0 { " " } else { "" };
                let text = xml_escape_with_emoji(&w.word);
                let _ = if stroke.is_some() { write!(s, "{gap}{text}") } else { write!(s, r##"<tspan fill="{}">{gap}{text}</tspan>"##, w.color) };
            }
            s.push_str("</text>");
        }
    }
    s.push_str("</g>");
}

/// Build the complete SVG overlay document for frame `f`, or `None` if nothing is visible on `f`.
pub fn build_frame_svg(
    f: u32,
    canvas: [u32; 2],
    track: Option<&CompiledTrack>,
    said: &[WordTiming],
    show_subs: bool,
) -> Option<String> {
    build_sample_svg(f, f as f64, canvas, track, said, show_subs)
}

pub fn build_sample_svg(
    f: u32,
    sample: f64,
    canvas: [u32; 2],
    track: Option<&CompiledTrack>,
    said: &[WordTiming],
    show_subs: bool,
) -> Option<String> {
    let active_cues: Vec<&CompiledCue> = track
        .map(|tr| {
            tr.events
                .iter()
                .filter(|e| e.start <= f && f < e.end)
                .collect()
        })
        .unwrap_or_default();

    let said = if show_subs { said } else { &[] };
    if active_cues.is_empty() && said.is_empty() {
        return None;
    }

    let [cw, ch] = canvas;
    let portrait = ch > cw;
    let mut s = String::with_capacity(8192);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">
<defs>
<linearGradient id="ac-bg" x1="0%" y1="0%" x2="95%" y2="100%"><stop offset="0%" stop-color="#0d173a"/><stop offset="60%" stop-color="#20396e"/><stop offset="100%" stop-color="#132340"/></linearGradient>
<linearGradient id="ac-row" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#304e85"/><stop offset="100%" stop-color="#223b70"/></linearGradient>
<radialGradient id="ac-hot"><stop offset="0%" stop-color="#fff59a"/><stop offset="35%" stop-color="#ff9940" stop-opacity="0.73"/><stop offset="100%" stop-color="#ff5322" stop-opacity="0"/></radialGradient>
<radialGradient id="ac-cyan"><stop offset="0%" stop-color="#ffffff"/><stop offset="35%" stop-color="#46f0ff" stop-opacity="0.78"/><stop offset="100%" stop-color="#0c86ff" stop-opacity="0"/></radialGradient>
<radialGradient id="ac-heal"><stop offset="0%" stop-color="#f4ffed" stop-opacity="0.76"/><stop offset="45%" stop-color="#38ffac" stop-opacity="0.43"/><stop offset="100%" stop-color="#48ffb5" stop-opacity="0"/></radialGradient>
</defs>"##
    );

    for cue in active_cues {
        emit_cue(&mut s, cue, f, sample, portrait);
    }

    let phrase = track.is_some_and(|tr| tr.caption.style.as_deref() == Some("frase"));
    if let (true, false, Some(tr)) = (phrase, said.is_empty(), track) {
        emit_phrase(&mut s, said, sample, canvas, tr.caption.y, tr.caption.scale.unwrap_or(1.0).clamp(0.5, 2.0));
    } else if let Some(w) = said.first() {
        let cinema = track
            .and_then(|tr| tr.caption.style.as_deref())
            .map(|st| st == "cinema")
            .unwrap_or(false);
        let y_override = track.and_then(|tr| tr.caption.y);
        let text_scale = track.and_then(|tr| tr.caption.scale).unwrap_or(1.0).clamp(0.5, 2.0);
        emit_subtitle(&mut s, w, sample, canvas, cinema, y_override, text_scale);
    }

    s.push_str("</svg>");
    Some(s)
}
