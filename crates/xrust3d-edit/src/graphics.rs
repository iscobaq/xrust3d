use crate::schema::{Easing, GraphicSpec, SubtitleSpec};
use crate::timeline::{eval_easing, resolve_asset_path, CompiledEdit, CompiledGraphic, TimedWord};
use anyhow::Result;
use std::fmt::Write;
use std::path::Path;
use xrust3d_core::{CompiledTrack, WordTiming};
use xrust3d_render2d::grade::composite_premul_rgba_over_rgb24;
use xrust3d_render2d::{overlay_rgb_frame_in_place, GradeParams, OverlayRenderer};

const FONT_STACK: &str = "'Segoe UI Black', 'Segoe UI', 'Arial Black', Arial, sans-serif";
const FONT_CLEAN: &str = "'Segoe UI', Arial, sans-serif";

#[derive(Debug, Clone)]
pub struct SubtitlePhrase {
    pub words: Vec<TimedWord>,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Vector 2D Motion Graphics + Dynamic Subtitles + optional `ayudas.json` compositor.
pub struct GraphicsEngine {
    renderer: OverlayRenderer,
    phrases: Vec<SubtitlePhrase>,
    ayudas_track: Option<CompiledTrack>,
    ayudas_words: Vec<WordTiming>,
}

impl GraphicsEngine {
    pub fn new(edit: &CompiledEdit, studio_root: Option<&Path>) -> Result<Self> {
        let renderer = OverlayRenderer::new()?;
        let phrases = if let Some(sub) = &edit.subtitles {
            if sub.enabled && !edit.timeline_words.is_empty() {
                group_words_into_phrases(&edit.timeline_words, sub, edit.portrait)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Optional compatibility with `ayudas.json` studio cues
        let mut ayudas_words = Vec::new();
        for w in &edit.timeline_words {
            let sf = (w.start_sec * edit.fps as f64).round() as u32;
            let ef = ((w.end_sec * edit.fps as f64).round() as u32).max(sf + 1);
            ayudas_words.push(WordTiming {
                word: w.word.clone(),
                start_frame: sf,
                end_frame: ef,
                color: w.color.clone().unwrap_or_else(|| "#ffffff".to_string()),
            });
        }
        let ayudas_track = if let Some(ap) = &edit.ayudas_path {
            let src_dir = ap.parent().unwrap_or(&edit.base_dir);
            let _ = studio_root;
            xrust3d_core::compile_track(
                src_dir,
                src_dir,
                edit.total_frames,
                &ayudas_words,
                Some([edit.width, edit.height]),
            )?
        } else {
            None
        };

        Ok(Self {
            renderer,
            phrases,
            ayudas_track,
            ayudas_words,
        })
    }

    /// Composite all active motion graphics, `ayudas.json` cues, and dynamic subtitles onto `rgb`.
    pub fn render_onto_rgb24(
        &self,
        edit: &CompiledEdit,
        frame_idx: u32,
        rgb: &mut [u8],
        show_graphics: bool,
        show_subs: bool,
    ) -> Result<bool> {
        let mut drew_any = false;

        // 1) Optional `ayudas.json` studio cues
        if show_graphics {
            if let Some(track) = &self.ayudas_track {
                let id_grade = GradeParams::default();
                let had = overlay_rgb_frame_in_place(
                    &self.renderer,
                    rgb,
                    edit.width,
                    edit.height,
                    frame_idx,
                    Some(track),
                    &self.ayudas_words,
                    false, // subtitles handled cleanly by our NLE engine below
                    &id_grade,
                )?;
                drew_any |= had;
            }
        }

        // 2) Build combined SVG for active motion graphics + dynamic subtitles
        let w = edit.width as f64;
        let h = edit.height as f64;
        let t_sec = frame_idx as f64 / edit.fps as f64;

        let mut body = String::new();

        if show_graphics {
            for g in &edit.graphics {
                if frame_idx >= g.start_frame && frame_idx < g.end_frame {
                    emit_graphic(&mut body, g, t_sec, edit.duration_secs, w, h, &edit.base_dir);
                }
            }
        }

        if show_subs {
            if let Some(sub) = &edit.subtitles {
                if sub.enabled {
                    if let Some(phrase) = find_active_phrase(&self.phrases, t_sec) {
                        emit_subtitle(&mut body, phrase, t_sec, sub, w, h, edit.portrait);
                    }
                }
            }
        }

        if !body.is_empty() {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{body}</svg>"##
            );
            let mut rgba = self.renderer.render_svg_to_rgba(&svg, edit.width, edit.height)?;
            // Premultiply straight alpha from `render_svg_to_rgba` for fast blend
            for px in rgba.chunks_exact_mut(4) {
                let a = px[3] as u32;
                if a == 0 {
                    px[0] = 0;
                    px[1] = 0;
                    px[2] = 0;
                } else if a < 255 {
                    px[0] = ((px[0] as u32 * a + 127) / 255) as u8;
                    px[1] = ((px[1] as u32 * a + 127) / 255) as u8;
                    px[2] = ((px[2] as u32 * a + 127) / 255) as u8;
                }
            }
            composite_premul_rgba_over_rgb24(rgb, &rgba);
            drew_any = true;
        }

        Ok(drew_any)
    }
}

/// Group timed words into natural readable phrases (punctuation & pause aware).
pub fn group_words_into_phrases(
    words: &[TimedWord],
    sub: &SubtitleSpec,
    portrait: bool,
) -> Vec<SubtitlePhrase> {
    let default_max = if sub.style == "pop" {
        1
    } else if portrait {
        3
    } else {
        5
    };
    let max_words = sub.max_words.unwrap_or(default_max).max(1);
    let max_chars: usize = if portrait { 24 } else { 42 };

    let mut phrases = Vec::new();
    let mut cur: Vec<TimedWord> = Vec::new();
    let mut cur_chars = 0usize;

    for w in words {
        let gap = cur
            .last()
            .map(|prev| w.start_sec - prev.end_sec)
            .unwrap_or(0.0);
        let prev_ended_sentence = cur.last().is_some_and(|p| {
            p.break_after || p.word.ends_with(['.', '?', '!', ':', ';'])
        });

        if !cur.is_empty()
            && (cur.len() >= max_words
                || cur_chars + w.word.chars().count() + 1 > max_chars
                || gap > 0.42
                || prev_ended_sentence)
        {
            let s = cur.first().unwrap().start_sec;
            let e = cur.last().unwrap().end_sec;
            phrases.push(SubtitlePhrase {
                words: std::mem::take(&mut cur),
                start_sec: s,
                end_sec: e,
            });
            cur_chars = 0;
        }
        cur_chars += w.word.chars().count() + 1;
        cur.push(w.clone());
    }
    if !cur.is_empty() {
        let s = cur.first().unwrap().start_sec;
        let e = cur.last().unwrap().end_sec;
        phrases.push(SubtitlePhrase {
            words: cur,
            start_sec: s,
            end_sec: e,
        });
    }
    phrases
}

fn find_active_phrase(phrases: &[SubtitlePhrase], t_sec: f64) -> Option<&SubtitlePhrase> {
    let idx = phrases.partition_point(|p| p.start_sec <= t_sec);
    if idx == 0 {
        return None;
    }
    let p = &phrases[idx - 1];
    if t_sec >= p.start_sec && t_sec <= p.end_sec + 0.06 {
        Some(p)
    } else {
        None
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if matches!(ch as u32, 0xFE0E | 0xFE0F) {
            continue;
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
    out
}

fn emit_outlined_text(
    s: &mut String,
    text: &str,
    x: f64,
    y: f64,
    size: f64,
    fill: &str,
    stroke: &str,
    stroke_w: f64,
    anchor: &str,
    font: &str,
    weight: u32,
) {
    let esc = xml_escape(text);
    if stroke_w > 0.1 {
        let _ = write!(
            s,
            r##"<text x="{x:.1}" y="{y:.1}" font-family="{font}" font-weight="{weight}" font-size="{size:.1}" text-anchor="{anchor}" fill="none" stroke="{stroke}" stroke-width="{stroke_w:.1}" stroke-linejoin="round">{esc}</text>"##
        );
    }
    let _ = write!(
        s,
        r##"<text x="{x:.1}" y="{y:.1}" font-family="{font}" font-weight="{weight}" font-size="{size:.1}" text-anchor="{anchor}" fill="{fill}">{esc}</text>"##
    );
}

fn emit_subtitle(
    s: &mut String,
    phrase: &SubtitlePhrase,
    t_sec: f64,
    sub: &SubtitleSpec,
    w: f64,
    h: f64,
    portrait: bool,
) {
    let unit = w.min(h) / 1080.0;
    let cy = sub
        .y
        .unwrap_or(if portrait { 0.77 } else { 0.875 })
        .clamp(0.1, 0.94)
        * h;
    let cx = w * 0.5;
    let hi_col = sub.highlight_color.as_deref().unwrap_or("#ffd84d");
    let tx_col = sub.text_color.as_deref().unwrap_or("#ffffff");

    let active_idx = phrase
        .words
        .iter()
        .position(|wd| t_sec >= wd.start_sec && t_sec <= wd.end_sec + 0.06)
        .unwrap_or_else(|| {
            phrase
                .words
                .iter()
                .rposition(|wd| wd.start_sec <= t_sec)
                .unwrap_or(0)
        });
    let active_word = &phrase.words[active_idx];
    let word_age = (t_sec - active_word.start_sec).max(0.0);
    let pop_scale = if word_age < 0.16 {
        0.92 + 0.12 * eval_easing(Easing::Spring, word_age / 0.16)
    } else {
        1.0
    };

    let format_word = |raw: &str| -> String {
        if sub.uppercase {
            raw.to_uppercase()
        } else {
            raw.to_string()
        }
    };

    match sub.style.as_str() {
        "pop" => {
            let txt = phrase
                .words
                .iter()
                .map(|wd| format_word(&wd.word))
                .collect::<Vec<_>>()
                .join(" ");
            let norm = active_word
                .word
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            let fill = sub
                .colors
                .get(&norm)
                .map(|c| c.as_str())
                .or(active_word.color.as_deref())
                .unwrap_or(hi_col);
            let fsize = (if portrait { 78.0 } else { 70.0 }) * sub.scale * unit;
            let _ = write!(
                s,
                r##"<g transform="translate({cx:.1} {cy:.1}) scale({pop_scale:.4})">"##
            );
            // Soft drop shadow
            emit_outlined_text(
                s,
                &txt,
                0.0,
                6.0 * unit,
                fsize,
                "rgba(0,0,0,0.45)",
                "rgba(0,0,0,0.45)",
                18.0 * unit,
                "middle",
                FONT_STACK,
                900,
            );
            emit_outlined_text(
                s,
                &txt,
                0.0,
                0.0,
                fsize,
                fill,
                "#0b0e17",
                15.0 * unit,
                "middle",
                FONT_STACK,
                900,
            );
            s.push_str("</g>");
        }
        "cinema" => {
            let txt = phrase
                .words
                .iter()
                .map(|wd| format_word(&wd.word))
                .collect::<Vec<_>>()
                .join(" ");
            let fsize = (if portrait { 52.0 } else { 48.0 }) * sub.scale * unit;
            emit_outlined_text(
                s,
                &txt,
                cx,
                cy + 3.0 * unit,
                fsize,
                "rgba(0,0,0,0.65)",
                "rgba(0,0,0,0.65)",
                10.0 * unit,
                "middle",
                FONT_STACK,
                900,
            );
            emit_outlined_text(
                s,
                &txt,
                cx,
                cy,
                fsize,
                tx_col,
                "#090c14",
                7.5 * unit,
                "middle",
                FONT_STACK,
                900,
            );
        }
        "box" | "karaoke" | _ => {
            let is_box = sub.style == "box";
            let fsize = (if portrait { 56.0 } else { 50.0 }) * sub.scale * unit;
            let rendered_words: Vec<String> = phrase
                .words
                .iter()
                .map(|wd| format_word(&wd.word))
                .collect();

            // Accurate weighted width estimate for the frosted backdrop pill
            let est_w: f64 = rendered_words
                .iter()
                .map(|rw| estimate_text_width(rw, fsize))
                .sum::<f64>()
                + (rendered_words.len().saturating_sub(1) as f64) * (fsize * 0.32);

            let pad_x = (if is_box { 38.0 } else { 30.0 }) * unit;
            let pad_y = (if is_box { 20.0 } else { 14.0 }) * unit;
            let pill_w = (est_w + pad_x * 2.0).min(w * 0.94);
            let pill_h = fsize * 1.38 + pad_y;
            let rx = cx - pill_w * 0.5;
            let ry = cy - fsize * 0.90 - pad_y * 0.45;
            let bg_op = if is_box { 0.82 } else { 0.66 };
            let _ = write!(
                s,
                r##"<rect x="{rx:.1}" y="{ry:.1}" width="{pill_w:.1}" height="{pill_h:.1}" rx="{rad:.1}" fill="#0a0e18" fill-opacity="{bg_op:.2}" stroke="#ffffff" stroke-opacity="0.16" stroke-width="{sw:.1}"/>"##,
                rad = 18.0 * unit,
                sw = 1.5 * unit,
            );

            // Use native HarfBuzz/skrifa SVG `<tspan>` layout inside a single `<text>`
            // for 100% accurate kerning and zero word collisions across mixed case!
            let active_size = fsize * (1.0 + 0.07 * pop_scale);
            let mut spans_stroke = String::new();
            let mut spans_fill = String::new();
            for (idx, rw) in rendered_words.iter().enumerate() {
                if idx > 0 {
                    spans_stroke.push(' ');
                    spans_fill.push(' ');
                }
                let esc = xml_escape(rw);
                let is_active = idx == active_idx;
                let norm = phrase.words[idx]
                    .word
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                let custom_col = sub
                    .colors
                    .get(&norm)
                    .map(|c| c.as_str())
                    .or(phrase.words[idx].color.as_deref());
                if is_active {
                    let fill = custom_col.unwrap_or(hi_col);
                    let _ = write!(
                        spans_stroke,
                        r##"<tspan font-size="{active_size:.1}">{esc}</tspan>"##
                    );
                    let _ = write!(
                        spans_fill,
                        r##"<tspan font-size="{active_size:.1}" fill="{fill}">{esc}</tspan>"##
                    );
                } else {
                    let fill = custom_col.unwrap_or(tx_col);
                    let _ = write!(spans_stroke, "<tspan>{esc}</tspan>");
                    let _ = write!(spans_fill, r##"<tspan fill="{fill}">{esc}</tspan>"##);
                }
            }

            let sw_px = 7.5 * unit;
            let _ = write!(
                s,
                r##"<text x="{cx:.1}" y="{cy:.1}" font-family="{FONT_STACK}" font-weight="900" font-size="{fsize:.1}" text-anchor="middle" fill="none" stroke="#090d16" stroke-width="{sw_px:.1}" stroke-linejoin="round">{spans_stroke}</text>"##
            );
            let _ = write!(
                s,
                r##"<text x="{cx:.1}" y="{cy:.1}" font-family="{FONT_STACK}" font-weight="900" font-size="{fsize:.1}" text-anchor="middle" fill="{tx_col}">{spans_fill}</text>"##
            );
        }
    }
}

fn emit_graphic(
    s: &mut String,
    g: &CompiledGraphic,
    t_sec: f64,
    total_dur: f64,
    w: f64,
    h: f64,
    base_dir: &Path,
) {
    let sp: &GraphicSpec = &g.spec;
    let unit = w.min(h) / 1080.0 * sp.scale;
    let age = (t_sec - g.start_sec).max(0.0);
    let rem = (g.end_sec - t_sec).max(0.0);
    let enter = eval_easing(Easing::ExpoOut, (age / 0.35).min(1.0));
    let exit = eval_easing(Easing::EaseInOut, (rem / 0.25).min(1.0));
    let alpha = (enter.min(exit)).clamp(0.0, 1.0);
    let accent = sp.accent.as_deref().unwrap_or("#ff9355");
    let text_col = sp.color.as_deref().unwrap_or("#ffffff");
    let bg_col = sp.bg_color.as_deref().unwrap_or("#101522");

    match g.kind.as_str() {
        "progress_bar" => {
            let pct = (t_sec / total_dur.max(0.01)).clamp(0.0, 1.0);
            let bar_h = 8.0 * (w.min(h) / 1080.0);
            let y = h - bar_h;
            let fill_w = w * pct;
            let _ = write!(
                s,
                r##"<rect x="0" y="{y:.1}" width="{w:.1}" height="{bar_h:.1}" fill="#ffffff" fill-opacity="0.18"/>
<rect x="0" y="{y:.1}" width="{fill_w:.1}" height="{bar_h:.1}" fill="{accent}"/>"##
            );
        }

        "lower_third" => {
            let title = sp.text.as_deref().unwrap_or("Nombre");
            let sub = sp.subtitle.as_deref().unwrap_or("");
            // Default Y=0.66 stays comfortably above subtitle safe-zone!
            let pos = sp.position.unwrap_or([0.048, 0.66]);
            let slide = (1.0 - enter) * -65.0 * unit;
            let x = pos[0] * w + slide;
            let y = pos[1] * h;
            let t_size = 38.0 * unit;
            let s_size = 22.0 * unit;
            let title_w = estimate_text_width(title, t_size);
            let sub_w = estimate_text_width(sub, s_size) * 0.92;
            let card_w = (title_w.max(sub_w) + 64.0 * unit).clamp(260.0 * unit, w * 0.78);
            let card_h = if sub.is_empty() { 76.0 * unit } else { 108.0 * unit };
            let bar_w = 8.0 * unit;
            let bar_h = card_h * enter;

            let _ = write!(
                s,
                r##"<g opacity="{alpha:.3}" transform="translate({x:.1} {y:.1})">
<rect x="0" y="0" width="{card_w:.1}" height="{card_h:.1}" rx="{rx:.1}" fill="{bg_col}" fill-opacity="0.86" stroke="#ffffff" stroke-opacity="0.14" stroke-width="1.5"/>
<rect x="0" y="{by:.1}" width="{bar_w:.1}" height="{bar_h:.1}" rx="{brx:.1}" fill="{accent}"/>"##,
                rx = 14.0 * unit,
                by = (card_h - bar_h) * 0.5,
                brx = 4.0 * unit,
            );
            emit_outlined_text(
                s,
                title,
                28.0 * unit,
                48.0 * unit,
                t_size,
                text_col,
                "#000000",
                0.0,
                "start",
                FONT_STACK,
                900,
            );
            if !sub.is_empty() {
                let esc_sub = xml_escape(sub);
                let _ = write!(
                    s,
                    r##"<text x="{sx:.1}" y="{sy:.1}" font-family="{FONT_CLEAN}" font-weight="600" font-size="{s_size:.1}" fill="#cfd6e6">{esc_sub}</text>"##,
                    sx = 28.0 * unit,
                    sy = 88.0 * unit,
                );
            }
            s.push_str("</g>");
        }

        "title" => {
            let title = sp.text.as_deref().unwrap_or("");
            let sub = sp.subtitle.as_deref().unwrap_or("");
            let pos = sp.position.unwrap_or([0.5, 0.44]);
            let cx = pos[0] * w;
            let cy = pos[1] * h + (1.0 - enter) * 42.0 * unit;
            let t_size = 86.0 * unit;
            let s_size = 34.0 * unit;
            let line_w = 180.0 * unit * enter;

            let _ = write!(s, r##"<g opacity="{alpha:.3}">"##);
            emit_outlined_text(
                s,
                title,
                cx,
                cy + 5.0 * unit,
                t_size,
                "rgba(0,0,0,0.45)",
                "rgba(0,0,0,0.45)",
                14.0 * unit,
                "middle",
                FONT_STACK,
                900,
            );
            emit_outlined_text(
                s,
                title,
                cx,
                cy,
                t_size,
                text_col,
                "#0a0e18",
                10.0 * unit,
                "middle",
                FONT_STACK,
                900,
            );
            let lx = cx - line_w * 0.5;
            let ly = cy + 20.0 * unit;
            let _ = write!(
                s,
                r##"<rect x="{lx:.1}" y="{ly:.1}" width="{line_w:.1}" height="{lh:.1}" rx="{lr:.1}" fill="{accent}"/>"##,
                lh = 7.0 * unit,
                lr = 3.5 * unit,
            );
            if !sub.is_empty() {
                emit_outlined_text(
                    s,
                    sub,
                    cx,
                    cy + 68.0 * unit,
                    s_size,
                    "#e4eaf8",
                    "#0a0e18",
                    6.0 * unit,
                    "middle",
                    FONT_CLEAN,
                    700,
                );
            }
            s.push_str("</g>");
        }

        "callout" => {
            let title = sp.text.as_deref().unwrap_or("");
            let sub = sp.subtitle.as_deref().unwrap_or("");
            let pos = sp.position.unwrap_or([0.5, 0.22]);
            let cx = pos[0] * w;
            let cy = pos[1] * h;
            let pop = 0.84 + 0.16 * eval_easing(Easing::Spring, (age / 0.30).min(1.0));
            let t_size = 44.0 * unit;
            let s_size = 24.0 * unit;
            let chars = title.chars().count().max(sub.chars().count() * 2 / 3).max(6);
            let cw = ((chars as f64) * 26.0 * unit + 76.0 * unit).clamp(220.0 * unit, w * 0.84);
            let ch = if sub.is_empty() { 82.0 * unit } else { 116.0 * unit };

            let _ = write!(
                s,
                r##"<g opacity="{alpha:.3}" transform="translate({cx:.1} {cy:.1}) scale({pop:.4})">
<rect x="{rx:.1}" y="{ry:.1}" width="{cw:.1}" height="{ch:.1}" rx="{rad:.1}" fill="{bg_col}" fill-opacity="0.90" stroke="{accent}" stroke-width="{sw:.1}"/>"##,
                rx = -cw * 0.5,
                ry = -ch * 0.5,
                rad = 20.0 * unit,
                sw = 3.5 * unit,
            );
            let ty = if sub.is_empty() { 14.0 * unit } else { -4.0 * unit };
            emit_outlined_text(s, title, 0.0, ty, t_size, text_col, "#000000", 0.0, "middle", FONT_STACK, 900);
            if !sub.is_empty() {
                let esc = xml_escape(sub);
                let _ = write!(
                    s,
                    r##"<text x="0" y="{sy:.1}" font-family="{FONT_CLEAN}" font-weight="600" font-size="{s_size:.1}" text-anchor="middle" fill="{accent}">{esc}</text>"##,
                    sy = 34.0 * unit,
                );
            }
            s.push_str("</g>");
        }

        "chapter" | "badge" => {
            let label = sp.text.as_deref().unwrap_or("");
            let pos = sp.position.unwrap_or(if g.kind == "chapter" {
                [0.045, 0.06]
            } else {
                [0.80, 0.06]
            });
            let x = pos[0] * w;
            let y = pos[1] * h + (1.0 - enter) * -20.0 * unit;
            let fsize = 26.0 * unit;
            let pw = ((label.chars().count().max(4) as f64) * 16.5 * unit + 58.0 * unit)
                .clamp(140.0 * unit, w * 0.65);
            let ph = 52.0 * unit;
            let _ = write!(
                s,
                r##"<g opacity="{alpha:.3}" transform="translate({x:.1} {y:.1})">
<rect x="0" y="0" width="{pw:.1}" height="{ph:.1}" rx="{rad:.1}" fill="{bg_col}" fill-opacity="0.86" stroke="{accent}" stroke-width="{sw:.1}"/>
<circle cx="{dx:.1}" cy="{dy:.1}" r="{dr:.1}" fill="{accent}"/>"##,
                rad = ph * 0.5,
                sw = 2.0 * unit,
                dx = 22.0 * unit,
                dy = ph * 0.5,
                dr = 6.5 * unit,
            );
            emit_outlined_text(
                s,
                label,
                40.0 * unit,
                ph * 0.68,
                fsize,
                text_col,
                "#000000",
                0.0,
                "start",
                FONT_STACK,
                800,
            );
            s.push_str("</g>");
        }

        "svg" => {
            if let Some(raw_or_path) = &sp.svg {
                let content = if raw_or_path.trim_start().starts_with('<') {
                    raw_or_path.clone()
                } else {
                    let p = resolve_asset_path(raw_or_path, base_dir, None);
                    std::fs::read_to_string(p).unwrap_or_default()
                };
                if !content.is_empty() {
                    let inner = strip_outer_svg_tags(&content);
                    let pos = sp.position.unwrap_or([0.0, 0.0]);
                    let tx = pos[0] * w;
                    let ty = pos[1] * h;
                    let _ = write!(
                        s,
                        r##"<g opacity="{alpha:.3}" transform="translate({tx:.1} {ty:.1}) scale({unit:.4})">{inner}</g>"##,
                    );
                }
            }
        }
        _ => {}
    }
}

fn estimate_text_width(text: &str, font_size: f64) -> f64 {
    let mut sum = 0.0;
    for ch in text.chars() {
        let f = match ch {
            ' ' => 0.30,
            'i' | 'l' | 'I' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' => 0.34,
            't' | 'f' | 'r' | 'j' | '(' | ')' | '-' => 0.44,
            'm' | 'w' | 'M' | 'W' => 0.88,
            c if c.is_uppercase() => 0.72,
            _ => 0.58,
        };
        sum += f * font_size;
    }
    sum
}

fn strip_outer_svg_tags(svg: &str) -> String {
    let trimmed = svg.trim();
    if let Some(start) = trimmed.find("<svg") {
        if let Some(gt) = trimmed[start..].find('>') {
            let after = &trimmed[start + gt + 1..];
            if let Some(end) = after.rfind("</svg>") {
                return after[..end].to_string();
            }
        }
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn groups_words_on_pauses_and_punctuation() {
        let words = vec![
            TimedWord { word: "Hola".into(), start_sec: 0.0, end_sec: 0.3, color: None, break_after: false },
            TimedWord { word: "mundo.".into(), start_sec: 0.31, end_sec: 0.6, color: None, break_after: true },
            TimedWord { word: "Nuevo".into(), start_sec: 0.65, end_sec: 0.9, color: None, break_after: false },
            TimedWord { word: "editor".into(), start_sec: 1.5, end_sec: 1.9, color: None, break_after: true },
        ];
        let sub = SubtitleSpec {
            enabled: true,
            style: "karaoke".into(),
            file: None,
            y: None,
            scale: 1.0,
            highlight_color: None,
            text_color: None,
            max_words: Some(4),
            uppercase: false,
            colors: HashMap::new(),
        };
        let phrases = group_words_into_phrases(&words, &sub, false);
        assert_eq!(phrases.len(), 3);
        assert_eq!(phrases[0].words.len(), 2);
        assert_eq!(phrases[1].words[0].word, "Nuevo");
        assert_eq!(phrases[2].words[0].word, "editor");
    }
}
