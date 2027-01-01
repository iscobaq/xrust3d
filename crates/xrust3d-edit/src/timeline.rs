use crate::media::{load_words_or_srt, probe_media, MediaInfo};
use crate::schema::{
    AnimFloat, BlendMode, ClipSpec, ColorGradeSpec, Easing, EditProject, FitMode, FrameStyleSpec,
    GraphicSpec, LayoutPreset, LayoutSpec, SourceSpec, SubtitleSpec, TransformSpec,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use xrust3d_core::paths::read_text_utf8_bom;

pub const VALID_TRANSITIONS: &[&str] = &[
    "crossfade",
    "dip_black",
    "dip_white",
    "whip_left",
    "whip_right",
    "whip_up",
    "whip_down",
    "zoom_push",
    "zoom_pull",
    "slide_left",
    "slide_right",
    "slide_up",
    "slide_down",
    "wipe_left",
    "wipe_right",
    "circle_open",
    "flash",
];

/// A timed word in exact floating-point seconds on the output timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimedWord {
    pub word: String,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub color: Option<String>,
    /// Optional explicit phrase break after this word (set automatically at SRT/VTT cue ends).
    #[serde(default)]
    pub break_after: bool,
}

/// Resolved media source ready for decoding & audio extraction.
#[derive(Debug, Clone)]
pub enum ResolvedSource {
    Video {
        path: PathBuf,
        info: MediaInfo,
        words_path: Option<PathBuf>,
    },
    Image {
        path: PathBuf,
        width: u32,
        height: u32,
    },
    Color {
        top_rgb: [u8; 3],
        bottom_rgb: [u8; 3],
    },
}

impl ResolvedSource {
    pub fn dimensions(&self, fallback: [u32; 2]) -> [u32; 2] {
        match self {
            ResolvedSource::Video { info, .. } => [info.width.max(2), info.height.max(2)],
            ResolvedSource::Image { width, height, .. } => [*width, *height],
            ResolvedSource::Color { .. } => fallback,
        }
    }

    /// A sound file used as a clip: it plays on the timeline and has no picture.
    pub fn is_audio_only(&self) -> bool {
        matches!(self, ResolvedSource::Video { info, .. } if info.kind == "audio")
    }

    pub fn natural_duration(&self) -> Option<f64> {
        match self {
            ResolvedSource::Video { info, .. } => Some(info.duration_secs),
            _ => None,
        }
    }

    pub fn has_audio(&self) -> bool {
        match self {
            ResolvedSource::Video { info, .. } => info.has_audio,
            _ => false,
        }
    }

    pub fn file_path(&self) -> Option<&Path> {
        match self {
            ResolvedSource::Video { path, .. } | ResolvedSource::Image { path, .. } => {
                Some(path.as_path())
            }
            ResolvedSource::Color { .. } => None,
        }
    }
}

/// Compiled clip with exact timeline frame boundaries and source mapping.
#[derive(Debug, Clone)]
pub struct CompiledClip {
    pub index: usize,
    pub id: String,
    pub source_key: String,
    pub track: i32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub trim_start: f64,
    pub source_duration: f64,
    pub speed: f64,
    pub layout_rect: [f64; 4],
    pub fit: FitMode,
    pub crop: [f64; 4],
    pub blend: BlendMode,
    pub transform: TransformSpec,
    pub frame_style: FrameStyleSpec,
    pub color: Option<ColorGradeSpec>,
    pub transition_in: Option<CompiledTransition>,
    pub audio_volume: f64,
    pub audio_bus: String,
    pub j_cut: f64,
    pub l_cut: f64,
    pub audio_fade: f64,
    pub carry_subtitles: bool,
}

#[derive(Debug, Clone)]
pub struct CompiledTransition {
    pub kind: String,
    pub duration_frames: u32,
    pub duration_secs: f64,
    pub ease: Easing,
    /// Index into `CompiledEdit::clips` of the clip that ends where this one starts, on the same
    /// track. `None`: nothing is there, so this clip enters over whatever lies below.
    pub from_clip: Option<usize>,
}

/// Renders one embedded 3D scene: plan, episode, output MP4, width, height, portrait.
pub type SceneRenderer<'a> = dyn FnMut(&Path, Option<&str>, &Path, u32, u32, bool) -> Result<()> + 'a;

/// What to do with a 3D scene whose cached video is missing or out of date.
enum Scenes<'a, 'b> {
    /// Render it now.
    Render(&'a mut SceneRenderer<'b>, bool),
    /// Fail: the picture is needed and there is nothing to draw it with.
    Require,
    /// Take its length from the plan and leave a note: only the timeline is being checked.
    Estimate,
}

#[derive(Debug, Clone)]
pub struct CompiledGraphic {
    pub id: String,
    pub kind: String,
    pub start_frame: u32,
    pub end_frame: u32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub spec: GraphicSpec,
}

/// Fully validated, deterministic compiled edit IR.
#[derive(Debug, Clone)]
pub struct CompiledEdit {
    pub base_dir: PathBuf,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub portrait: bool,
    pub fps: u32,
    pub total_frames: u32,
    pub duration_secs: f64,
    pub background_rgb: [u8; 3],
    pub sources: HashMap<String, ResolvedSource>,
    pub clips: Vec<CompiledClip>,
    pub color: ColorGradeSpec,
    pub graphics: Vec<CompiledGraphic>,
    pub ayudas_path: Option<PathBuf>,
    pub subtitles: Option<SubtitleSpec>,
    pub timeline_words: Vec<TimedWord>,
    pub project: EditProject,
    pub warnings: Vec<String>,
}

/// Evaluated scalar transform state for a clip at a specific output frame.
#[derive(Debug, Clone, Copy)]
pub struct EvalTransform {
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub rotation_deg: f32,
    pub opacity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct EditValidationReport {
    pub valid: bool,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub total_frames: u32,
    pub duration_secs: f64,
    pub source_count: usize,
    pub clip_count: usize,
    pub transition_count: usize,
    pub graphic_count: usize,
    pub word_count: usize,
    pub cuts_per_min: f64,
    pub warnings: Vec<String>,
}

pub fn load_edit_project(path: &Path) -> Result<EditProject> {
    let txt = read_text_utf8_bom(path)?;
    let raw: serde_json::Value =
        serde_json::from_str(&txt).with_context(|| format!("JSON inválido en {}", path.display()))?;
    parse_edit_project(raw).with_context(|| format!("Proyecto inválido en {}", path.display()))
}

/// Read a project and note every field that this version does not know.
pub fn parse_edit_project(raw: serde_json::Value) -> Result<EditProject> {
    let mut project: EditProject = serde_json::from_value(raw.clone())?;
    let known = serde_json::to_value(&project)?;
    unknown_fields("", &raw, &known, &mut project.notes);
    Ok(project)
}

/// Whatever was read comes back when the project is written; what does not come back was ignored.
fn unknown_fields(at: &str, raw: &serde_json::Value, known: &serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    match (raw, known) {
        (Value::Object(r), Value::Object(k)) => {
            for (key, value) in r {
                let here = if at.is_empty() { key.clone() } else { format!("{at}.{key}") };
                match k.get(key) {
                    Some(v) => unknown_fields(&here, value, v, out),
                    // `$schema`, `_nota`: conventional places for what is not part of the project.
                    None if key.starts_with(['$', '_']) => {}
                    None => out.push(format!(
                        "Campo desconocido '{here}': se ignora{}",
                        did_you_mean(key, k.keys().map(String::as_str))
                    )),
                }
            }
        }
        (Value::Array(r), Value::Array(k)) => {
            for (i, (a, b)) in r.iter().zip(k).enumerate() {
                unknown_fields(&format!("{at}[{i}]"), a, b, out);
            }
        }
        _ => {}
    }
}

/// ". ¿Quisiste decir 'x'?" when a valid name is close to the one written.
fn did_you_mean<'a>(word: &str, valid: impl Iterator<Item = &'a str>) -> String {
    let distance = |a: &str, b: &str| {
        let b: Vec<char> = b.chars().collect();
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.chars().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            for (j, &cb) in b.iter().enumerate() {
                let next = (diagonal + usize::from(ca != cb)).min(row[j] + 1).min(row[j + 1] + 1);
                diagonal = std::mem::replace(&mut row[j + 1], next);
            }
        }
        row[b.len()]
    };
    valid
        .map(|v| (distance(&word.to_lowercase(), v), v))
        .min()
        .filter(|(d, v)| *d <= 1 + v.len() / 5)
        .map(|(_, v)| format!(". ¿Quisiste decir '{v}'?"))
        .unwrap_or_default()
}

pub const ENTER_ANIMATIONS: &[&str] = &["pop", "slide_up", "slide_down", "slide_left", "slide_right", "fade"];
pub const EXIT_ANIMATIONS: &[&str] = &["pop", "slide_down", "slide_up", "fade"];
pub const GRAPHIC_KINDS: &[&str] = &["title", "lower_third", "callout", "chapter", "badge", "progress_bar", "svg"];
pub const SUBTITLE_STYLES: &[&str] = &["karaoke", "pop", "cinema", "box"];
const AUDIO_BUSES: &[&str] = &["voice", "spoken", "locucion", "sfx", "efectos", "music", "musica"];

/// A name nobody knows draws nothing (or the default): say so instead of leaving it to the eye.
fn check_name(what: &str, name: Option<&str>, valid: &[&str], effect: &str, warnings: &mut Vec<String>) {
    if let Some(n) = name.filter(|n| !valid.contains(n)) {
        warnings.push(format!(
            "{what} '{n}' no existe: {effect} (válidos: {}){}",
            valid.join(", "),
            did_you_mean(n, valid.iter().copied())
        ));
    }
}

/// Parse `#RRGGBB` hex string to RGB bytes.
pub fn parse_hex_rgb(hex: &str) -> Result<[u8; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 {
        bail!("Color hex inválido '{hex}' (usa #RRGGBB)");
    }
    let r = u8::from_str_radix(&s[0..2], 16).with_context(|| format!("Hex inválido '{hex}'"))?;
    let g = u8::from_str_radix(&s[2..4], 16).with_context(|| format!("Hex inválido '{hex}'"))?;
    let b = u8::from_str_radix(&s[4..6], 16).with_context(|| format!("Hex inválido '{hex}'"))?;
    Ok([r, g, b])
}

/// Resolve a relative asset path against `base_dir` (and optional `studio_root`).
pub fn resolve_asset_path(raw: &str, base_dir: &Path, studio_root: Option<&Path>) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let direct = base_dir.join(p);
    if direct.exists() {
        return direct;
    }
    if let Some(root) = studio_root {
        let from_root = root.join(p);
        if from_root.exists() {
            return from_root;
        }
        let from_assets = root.join("assets").join(p);
        if from_assets.exists() {
            return from_assets;
        }
    }
    direct
}

/// Compile and strictly validate an `EditProject` into a deterministic `CompiledEdit` IR.
/// `scene3d_renderer`: optional callback invoked when a `SourceSpec::Scene3d` needs to render its cached MP4.
pub fn compile_edit(
    project: &EditProject,
    base_dir: &Path,
    studio_root: Option<&Path>,
    scene3d_renderer: Option<&mut SceneRenderer<'_>>,
) -> Result<CompiledEdit> {
    compile_output(project, base_dir, studio_root, scene3d_renderer, false)
}

pub(crate) fn compile_output(
    project: &EditProject,
    base_dir: &Path,
    studio_root: Option<&Path>,
    scene3d_renderer: Option<&mut SceneRenderer<'_>>,
    lossless: bool,
) -> Result<CompiledEdit> {
    let scenes = match scene3d_renderer {
        Some(render) => Scenes::Render(render, lossless),
        None => Scenes::Require,
    };
    compile_with(project, base_dir, studio_root, scenes)
}

/// Same checks without needing the picture of the 3D scenes: they may not be rendered yet.
pub fn check_edit(project: &EditProject, base_dir: &Path, studio_root: Option<&Path>) -> Result<CompiledEdit> {
    compile_with(project, base_dir, studio_root, Scenes::Estimate)
}

fn compile_with(
    project: &EditProject,
    base_dir: &Path,
    studio_root: Option<&Path>,
    mut scenes: Scenes<'_, '_>,
) -> Result<CompiledEdit> {
    ensure!(
        project.version == 1,
        "Versión de edit.json no soportada: {} (esperada 1)",
        project.version
    );
    ensure!(
        (1..=120).contains(&project.fps),
        "FPS fuera de rango [1..120]: {}",
        project.fps
    );

    let width = project
        .width
        .unwrap_or(if project.portrait { 1080 } else { 1920 });
    let height = project
        .height
        .unwrap_or(if project.portrait { 1920 } else { 1080 });
    ensure!(
        width >= 160 && height >= 160 && width % 2 == 0 && height % 2 == 0,
        "Resolución inválida {width}x{height} (debe ser >= 160 y par)"
    );
    let portrait = height > width;
    let background_rgb = parse_hex_rgb(&project.background)?;

    if project.clips.is_empty() {
        bail!("edit.json no tiene clips en la línea de tiempo");
    }

    let mut warnings = project.notes.clone();
    let mut sources: HashMap<String, ResolvedSource> = HashMap::new();

    // 1) Resolve all explicitly declared sources
    for (key, spec) in &project.sources {
        let resolved = resolve_source_spec(
            key,
            spec,
            base_dir,
            studio_root,
            width,
            height,
            portrait,
            &mut scenes,
            &mut warnings,
        )?;
        sources.insert(key.clone(), resolved);
    }

    // 2) Auto-register any clip `source` that points directly to a file path on disk
    for clip in &project.clips {
        if !sources.contains_key(&clip.source) {
            let p = resolve_asset_path(&clip.source, base_dir, studio_root);
            if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let res = if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
                    let (iw, ih) = image::image_dimensions(&p)
                        .with_context(|| format!("No se pudo leer imagen {}", p.display()))?;
                    ResolvedSource::Image {
                        path: p,
                        width: iw,
                        height: ih,
                    }
                } else {
                    let info = probe_media(&p)?;
                    ResolvedSource::Video {
                        path: p,
                        info,
                        words_path: None,
                    }
                };
                sources.insert(clip.source.clone(), res);
            } else {
                bail!(
                    "Fuente '{}' no encontrada en `sources` ni como archivo ({})",
                    clip.source,
                    p.display()
                );
            }
        }
    }

    // 3) Resolve clips sequentially per track (auto-append on track 0 when `at` omitted)
    let fps_f = project.fps as f64;
    let mut cursor_by_track: HashMap<i32, f64> = HashMap::new();
    let mut compiled_clips: Vec<CompiledClip> = Vec::with_capacity(project.clips.len());

    for (idx, c) in project.clips.iter().enumerate() {
        ensure!(
            c.speed > 0.05 && c.speed <= 16.0 && c.speed.is_finite(),
            "Clip #{idx}: speed inválido {} (rango 0.05..16.0)",
            c.speed
        );
        ensure!(
            c.trim_start >= 0.0 && c.trim_start.is_finite(),
            "Clip #{idx}: trim_start negativo ({})",
            c.trim_start
        );
        let src = sources.get(&c.source).expect("validated above");

        let start_sec = match c.at {
            Some(t) => {
                ensure!(t >= 0.0 && t.is_finite(), "Clip #{idx}: at inválido ({t})");
                t
            }
            None => *cursor_by_track.get(&c.track).unwrap_or(&0.0),
        };

        let (timeline_dur, source_dur) = compute_clip_duration(idx, c, src)?;
        if let (Some(_), Some(nat)) = (c.duration, src.natural_duration()) {
            if timeline_dur * c.speed > nat - c.trim_start + 0.1 {
                warnings.push(format!(
                    "Clip #{idx} ('{}'): pide {timeline_dur:.2}s y al video solo le quedan {:.2}s; al final se congela la última imagen.",
                    c.source,
                    (nat - c.trim_start) / c.speed
                ));
            }
        }
        ensure!(
            timeline_dur >= 1.0 / fps_f,
            "Clip #{idx}: duración demasiado corta ({timeline_dur:.4}s)"
        );
        let end_sec = start_sec + timeline_dur;

        let start_frame = (start_sec * fps_f).round() as u32;
        let end_frame = ((end_sec * fps_f).round() as u32).max(start_frame + 1);

        let layout = c
            .layout
            .clone()
            .unwrap_or(LayoutSpec::Preset(LayoutPreset::Full));
        let layout_rect = layout.to_rect(portrait);

        let crop = c.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        ensure!(
            crop[0] >= 0.0
                && crop[1] >= 0.0
                && crop[2] <= 1.0
                && crop[3] <= 1.0
                && crop[2] > crop[0] + 0.01
                && crop[3] > crop[1] + 0.01,
            "Clip #{idx}: crop inválido {crop:?}"
        );

        // Validate transition_in
        let transition_in = if let Some(tr) = &c.transition_in {
            if !VALID_TRANSITIONS.contains(&tr.kind.as_str()) {
                bail!(
                    "Clip #{idx}: transición desconocida '{}' (válidas: {})",
                    tr.kind,
                    VALID_TRANSITIONS.join(", ")
                );
            }
            ensure!(
                tr.duration > 0.0 && tr.duration <= 3.0,
                "Clip #{idx}: duración de transición fuera de rango (0..3s): {}",
                tr.duration
            );
            let dur_frames = ((tr.duration * fps_f).round() as u32)
                .max(2)
                .min((end_frame - start_frame).max(2));
            Some(CompiledTransition {
                kind: tr.kind.clone(),
                duration_frames: dur_frames,
                duration_secs: dur_frames as f64 / fps_f,
                ease: tr.ease,
                from_clip: None, // found below, once every clip has its place
            })
        } else {
            None
        };

        let audio_volume = c
            .audio_volume
            .unwrap_or(if c.track == 0 { 1.0 } else { 0.0 });
        let audio_bus = c
            .audio_bus
            .clone()
            .unwrap_or_else(|| if c.track == 0 { "voice" } else { "sfx" }.to_string());
        let audio_fade = c.audio_fade.unwrap_or(0.020).clamp(0.0, 0.5);

        let id = c
            .id
            .clone()
            .unwrap_or_else(|| format!("clip_{idx:02}_{}", c.source));

        let color = c.color.as_ref().filter(|_| !xrust3d_core::clean_output());
        if let Some(col) = color {
            validate_color_spec(col, base_dir, &format!("clip '{id}'"))?;
        }
        let of = |field: &str| format!("Clip '{id}': {field}");
        check_name(&of("enter"), c.transform.enter.as_deref(), ENTER_ANIMATIONS, "entra sin animación", &mut warnings);
        check_name(&of("exit"), c.transform.exit.as_deref(), EXIT_ANIMATIONS, "sale sin animación", &mut warnings);
        check_name(&of("audio_bus"), c.audio_bus.as_deref(), AUDIO_BUSES, "suena como voz", &mut warnings);

        compiled_clips.push(CompiledClip {
            index: idx,
            id,
            source_key: c.source.clone(),
            track: c.track,
            start_frame,
            end_frame,
            start_sec,
            end_sec,
            trim_start: c.trim_start,
            source_duration: source_dur,
            speed: c.speed,
            layout_rect,
            fit: c.fit,
            crop,
            blend: c.blend,
            transform: c.transform.clone(),
            frame_style: c.frame.clone(),
            color: color.cloned(),
            transition_in,
            audio_volume,
            audio_bus,
            j_cut: c.j_cut.max(0.0),
            l_cut: c.l_cut.max(0.0),
            audio_fade,
            carry_subtitles: c.carry_subtitles,
        });

        cursor_by_track.insert(c.track, end_sec);
    }

    // A transition leaves from the clip that is on screen when the new one starts, wherever it sits
    // in the list. One that ended long before must not come back.
    let touching = (0.1 * fps_f).round() as u32;
    for i in 0..compiled_clips.len() {
        let (track, start) = (compiled_clips[i].track, compiled_clips[i].start_frame);
        let from = compiled_clips
            .iter()
            .filter(|p| p.index != i && p.track == track && !sources[&p.source_key].is_audio_only())
            .filter(|p| (p.start_frame, p.index) < (start, i) && p.end_frame + touching >= start)
            .max_by_key(|p| (p.start_frame, p.index))
            .map(|p| p.index);
        if let Some(tr) = &mut compiled_clips[i].transition_in {
            tr.from_clip = from;
        }
    }

    // Master color validation
    let master_color = if xrust3d_core::clean_output() {
        ColorGradeSpec::default()
    } else {
        project.color.clone()
    };
    validate_color_spec(&master_color, base_dir, "master color")?;

    let total_frames = compiled_clips
        .iter()
        .map(|c| c.end_frame)
        .max()
        .unwrap_or(1);
    let duration_secs = total_frames as f64 / fps_f;

    // 4) Compile graphics
    let mut graphics = Vec::with_capacity(project.graphics.len());
    for (i, g) in project.graphics.iter().enumerate() {
        check_name(&format!("Gráfico #{i}: kind"), Some(&g.kind), GRAPHIC_KINDS, "no se dibuja", &mut warnings);
        if g.kind == "svg" {
            match g.svg.as_deref().filter(|s| !s.trim().is_empty()) {
                None => warnings.push(format!("Gráfico #{i}: falta 'svg', no se dibuja")),
                Some(s) if s.trim_start().starts_with('<') => {}
                Some(s) => {
                    let p = resolve_asset_path(s, base_dir, studio_root);
                    if !p.is_file() {
                        warnings.push(format!("Gráfico #{i}: no se encontró {}, no se dibuja", p.display()));
                    }
                }
            }
        }
        let start_sec = g.start.max(0.0);
        let end_sec = g
            .end
            .unwrap_or(if g.kind == "progress_bar" {
                duration_secs
            } else {
                (start_sec + 3.0).min(duration_secs)
            })
            .min(duration_secs);
        ensure!(
            end_sec > start_sec,
            "Graphic #{i} ('{}'): end ({end_sec:.2}s) debe ser mayor que start ({start_sec:.2}s)",
            g.kind
        );
        let start_frame = (start_sec * fps_f).round() as u32;
        let end_frame = ((end_sec * fps_f).round() as u32)
            .min(total_frames)
            .max(start_frame + 1);
        graphics.push(CompiledGraphic {
            id: g
                .id
                .clone()
                .unwrap_or_else(|| format!("gfx_{i:02}_{}", g.kind)),
            kind: g.kind.clone(),
            start_frame,
            end_frame,
            start_sec,
            end_sec,
            spec: g.clone(),
        });
    }

    // 5) Resolve subtitles (explicit timeline file OR automatic source-to-timeline remapping!)
    let mut timeline_words = Vec::new();
    if let Some(sub) = &project.subtitles {
        if sub.enabled {
            check_name("Subtítulos: style", Some(&sub.style), SUBTITLE_STYLES, "se usa karaoke", &mut warnings);
            if let Some(explicit_file) = &sub.file {
                let p = resolve_asset_path(explicit_file, base_dir, studio_root);
                ensure!(
                    p.is_file(),
                    "Archivo de subtítulos no encontrado: {}",
                    p.display()
                );
                timeline_words = load_words_or_srt(&p, project.fps)?;
            } else {
                // Automatically remap words from raw source videos through every edited clip!
                timeline_words =
                    remap_source_words_to_timeline(&sources, &compiled_clips, project.fps)?;
            }
            // Clamp words to timeline duration
            timeline_words.retain(|w| w.start_sec < duration_secs && w.end_sec > 0.0);
            for w in &mut timeline_words {
                w.start_sec = w.start_sec.max(0.0);
                w.end_sec = w.end_sec.min(duration_secs).max(w.start_sec + 0.04);
            }
            timeline_words.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
            if timeline_words.is_empty() {
                warnings.push("Subtítulos activados pero sin palabras: pon 'words' en la fuente o 'file' en subtitles.".into());
            }
        }
    }

    // 6) Optional ayudas.json path
    let ayudas_path = project.ayudas.as_ref().map(|a| {
        resolve_asset_path(a, base_dir, studio_root)
    });
    if let Some(ap) = &ayudas_path {
        ensure!(ap.is_file(), "No se encontró ayudas.json en {}", ap.display());
    }

    // 7) Validate music & external SFX paths
    if let Some(master) = &project.audio.master_override {
        let p = resolve_asset_path(master, base_dir, studio_root);
        ensure!(p.is_file(), "Falta el audio de master_override: {}", p.display());
    }
    for m in &project.audio.music {
        let p = resolve_asset_path(&m.path, base_dir, studio_root);
        ensure!(p.is_file(), "Falta archivo de música: {}", p.display());
    }
    for s in &project.audio.sfx {
        if !crate::audio_mix::is_builtin_sfx(&s.sound) {
            let p = resolve_asset_path(&s.sound, base_dir, studio_root);
            ensure!(
                p.is_file(),
                "Efecto de sonido '{}' no es preset integrado ni archivo existente ({})",
                s.sound,
                p.display()
            );
        }
    }

    // 8) Rhythm diagnostics (gentle warnings for AI self-review)
    let track0_clips: Vec<&CompiledClip> = compiled_clips.iter().filter(|c| c.track == 0).collect();
    for c in &track0_clips {
        let dur = c.end_sec - c.start_sec;
        let has_overlay_during = compiled_clips
            .iter()
            .any(|o| o.track > 0 && o.start_sec < c.end_sec && o.end_sec > c.start_sec);
        if dur > 8.0 && !has_overlay_during && c.transform.scale.is_none() {
            warnings.push(format!(
                "Ritmo: clip '{}' dura {:.1}s sin B-roll ni movimiento de cámara (considera añadir B-roll o un punch-in suave).",
                c.id, dur
            ));
        }
    }

    Ok(CompiledEdit {
        base_dir: base_dir.to_path_buf(),
        name: project.name.clone(),
        width,
        height,
        portrait,
        fps: project.fps,
        total_frames,
        duration_secs,
        background_rgb,
        sources,
        clips: compiled_clips,
        color: master_color,
        graphics,
        ayudas_path,
        subtitles: project.subtitles.clone(),
        timeline_words,
        project: project.clone(),
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_source_spec(
    key: &str,
    spec: &SourceSpec,
    base_dir: &Path,
    studio_root: Option<&Path>,
    width: u32,
    height: u32,
    portrait: bool,
    scenes: &mut Scenes<'_, '_>,
    warnings: &mut Vec<String>,
) -> Result<ResolvedSource> {
    match spec {
        SourceSpec::Video { path, words } => {
            let full = resolve_asset_path(path, base_dir, studio_root);
            ensure!(
                full.is_file(),
                "Fuente video '{key}' no encontrada: {}",
                full.display()
            );
            let info = probe_media(&full)?;
            let words_path = match words {
                Some(w) => {
                    let wp = resolve_asset_path(w, base_dir, studio_root);
                    ensure!(
                        wp.is_file(),
                        "Archivo de palabras para '{key}' no encontrado: {}",
                        wp.display()
                    );
                    Some(wp)
                }
                None => None,
            };
            Ok(ResolvedSource::Video {
                path: full,
                info,
                words_path,
            })
        }
        SourceSpec::Image { path } => {
            let full = resolve_asset_path(path, base_dir, studio_root);
            ensure!(
                full.is_file(),
                "Fuente imagen '{key}' no encontrada: {}",
                full.display()
            );
            let (iw, ih) = image::image_dimensions(&full)
                .with_context(|| format!("No se pudo abrir imagen {}", full.display()))?;
            Ok(ResolvedSource::Image {
                path: full,
                width: iw,
                height: ih,
            })
        }
        SourceSpec::Color {
            color,
            color_bottom,
        } => {
            let top = parse_hex_rgb(color)?;
            let bottom = match color_bottom {
                Some(cb) => parse_hex_rgb(cb)?,
                None => top,
            };
            Ok(ResolvedSource::Color {
                top_rgb: top,
                bottom_rgb: bottom,
            })
        }
        SourceSpec::Scene3d {
            plan,
            cached_mp4,
            episode,
        } => {
            let plan_path = resolve_asset_path(plan, base_dir, studio_root);
            ensure!(
                plan_path.is_file(),
                "Escena 3D '{key}' no encontrada: {}",
                plan_path.display()
            );
            let mp4_path = match cached_mp4 {
                Some(c) => resolve_asset_path(c, base_dir, studio_root),
                None => base_dir.join("_cache_3d").join(format!("{key}.mp4")),
            };
            let stamp = mp4_path.with_extension("mp4.xr-cache");
            // A supplied, pre-rendered file without a manifest is user-managed.
            let external = cached_mp4.is_some() && mp4_path.is_file() && !stamp.is_file();
            let mut fingerprint = if external { None } else {
                Some(crate::scene_cache::fingerprint(&plan_path, studio_root, episode.as_deref(), portrait)?)
            };
            if matches!(scenes, Scenes::Render(_, true)) {
                if let Some((signature, _)) = &mut fingerprint { signature.push_str("+rgb"); }
            }
            let needs_render = !mp4_path.is_file() || fingerprint.as_ref().is_some_and(|(expected, _)| {
                !std::fs::read_to_string(&stamp)
                    .is_ok_and(|s| crate::scene_cache::is_fresh(&s, expected, width, height))
            });
            if needs_render {
                match scenes {
                    Scenes::Render(render, _) => {
                        if let Some(parent) = mp4_path.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        // A failed render must never leave a valid-looking cache marker.
                        std::fs::write(&stamp, "")?;
                        render(&plan_path, episode.as_deref(), &mp4_path, width, height, portrait)?;
                    }
                    Scenes::Require => bail!(
                        "Caché 3D ausente o desactualizada para '{key}' en {}. Ejecuta `xrust3d edit render` para generarla.",
                        mp4_path.display()
                    ),
                    Scenes::Estimate => {
                        warnings.push(format!("La escena 3D '{key}' aún no está renderizada: se hará al exportar."));
                        let duration_secs = fingerprint.map_or(0.0, |(_, secs)| secs);
                        let info = MediaInfo {
                            path: mp4_path.display().to_string(),
                            kind: "video".into(),
                            width,
                            height,
                            fps: 30.0,
                            duration_secs,
                            has_audio: false,
                            video_codec: None,
                            audio_codec: None,
                        };
                        return Ok(ResolvedSource::Video { path: mp4_path, info, words_path: None });
                    }
                }
            }
            let info = probe_media(&mp4_path)?;
            if needs_render {
                if let Some((signature, _)) = fingerprint {
                    std::fs::write(stamp, format!("{signature} {width}x{height}"))?;
                }
            }
            Ok(ResolvedSource::Video {
                path: mp4_path,
                info,
                words_path: None,
            })
        }
    }
}

fn compute_clip_duration(idx: usize, c: &ClipSpec, src: &ResolvedSource) -> Result<(f64, f64)> {
    match src.natural_duration() {
        Some(nat) => {
            ensure!(
                c.trim_start < nat,
                "Clip #{idx} ('{}'): trim_start ({:.2}s) supera la duración del video ({:.2}s)",
                c.source,
                c.trim_start,
                nat
            );
            if let Some(te) = c.trim_end {
                ensure!(
                    te > c.trim_start,
                    "Clip #{idx}: trim_end ({te:.2}s) debe ser mayor que trim_start ({:.2}s)",
                    c.trim_start
                );
                let clamped_end = te.min(nat);
                let src_dur = (clamped_end - c.trim_start).max(0.01);
                let tl_dur = c.duration.unwrap_or(src_dur / c.speed);
                // A shorter `duration` also ends the sound and the subtitles there.
                Ok((tl_dur, src_dur.min(tl_dur * c.speed)))
            } else if let Some(d) = c.duration {
                let max_src = (nat - c.trim_start).max(0.01);
                let src_dur = (d * c.speed).min(max_src);
                Ok((d, src_dur))
            } else {
                let src_dur = (nat - c.trim_start).max(0.01);
                Ok((src_dur / c.speed, src_dur))
            }
        }
        None => {
            let d = c.duration.unwrap_or(3.0);
            ensure!(d > 0.0, "Clip #{idx}: duración inválida ({d})");
            Ok((d, d))
        }
    }
}

fn validate_color_spec(col: &ColorGradeSpec, base_dir: &Path, label: &str) -> Result<()> {
    if let Some(lut_spec) = &col.lut {
        let _ = crate::lut::Lut3d::load(lut_spec, base_dir)
            .with_context(|| format!("Error en LUT de {label}"))?;
    }
    Ok(())
}

/// Automatically remap raw source-video word timestamps through every edited clip!
/// Even after jump-cutting 40 silences and speeding up clips, subtitles stay 100% lip-synced.
fn remap_source_words_to_timeline(
    sources: &HashMap<String, ResolvedSource>,
    clips: &[CompiledClip],
    fps: u32,
) -> Result<Vec<TimedWord>> {
    let mut raw_cache: HashMap<String, Vec<TimedWord>> = HashMap::new();
    for (key, src) in sources {
        if let ResolvedSource::Video {
            words_path: Some(wp),
            ..
        } = src
        {
            raw_cache.insert(key.clone(), load_words_or_srt(wp, fps)?);
        }
    }
    if raw_cache.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for clip in clips {
        if !clip.carry_subtitles {
            continue;
        }
        let Some(src_words) = raw_cache.get(&clip.source_key) else {
            continue;
        };
        let src_start = clip.trim_start;
        let src_end = clip.trim_start + clip.source_duration;
        for w in src_words {
            // Include words whose midpoint lies inside this clip's trimmed window
            let mid = 0.5 * (w.start_sec + w.end_sec);
            if mid < src_start || mid > src_end {
                continue;
            }
            let ws = ((w.start_sec.max(src_start) - src_start) / clip.speed) + clip.start_sec;
            let we = ((w.end_sec.min(src_end) - src_start) / clip.speed) + clip.start_sec;
            if we > ws + 0.02 {
                out.push(TimedWord {
                    word: w.word.clone(),
                    start_sec: ws,
                    end_sec: we.min(clip.end_sec),
                    color: w.color.clone(),
                    break_after: w.break_after,
                });
            }
        }
    }
    Ok(out)
}

impl CompiledEdit {
    pub fn validation_report(&self) -> EditValidationReport {
        let transitions = self
            .clips
            .iter()
            .filter(|c| c.transition_in.is_some())
            .count();
        let track0_count = self.clips.iter().filter(|c| c.track == 0).count();
        let cuts_per_min = if self.duration_secs > 0.1 {
            (track0_count.saturating_sub(1) as f64) / (self.duration_secs / 60.0)
        } else {
            0.0
        };
        EditValidationReport {
            valid: true,
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            fps: self.fps,
            total_frames: self.total_frames,
            duration_secs: (self.duration_secs * 1000.0).round() / 1000.0,
            source_count: self.sources.len(),
            clip_count: self.clips.len(),
            transition_count: transitions,
            graphic_count: self.graphics.len(),
            word_count: self.timeline_words.len(),
            cuts_per_min: (cuts_per_min * 10.0).round() / 10.0,
            warnings: self.warnings.clone(),
        }
    }

    /// Return all clips active at `frame` ordered from bottom track to top track.
    pub fn active_clips_at(&self, frame: u32) -> Vec<&CompiledClip> {
        let mut active: Vec<&CompiledClip> = self
            .clips
            .iter()
            .filter(|c| frame >= c.start_frame && frame < c.end_frame)
            .collect();
        active.sort_by_key(|c| (c.track, c.index));
        active
    }
}

/// Evaluate an easing function for normalized `u` in `[0.0, 1.0]`.
pub fn eval_easing(ease: Easing, u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    match ease {
        Easing::Linear => t,
        Easing::EaseIn => t * t * t,
        Easing::EaseOut | Easing::CubicOut => 1.0 - (1.0 - t).powi(3),
        Easing::EaseInOut => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
            }
        }
        Easing::ExpoOut => {
            if t >= 1.0 {
                1.0
            } else {
                1.0 - 2.0_f64.powf(-10.0 * t)
            }
        }
        Easing::Smoothstep => t * t * (3.0 - 2.0 * t),
        Easing::Spring => {
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                // Underdamped spring with crisp settle (~5% overshoot)
                1.0 - (-6.5 * t).exp() * (t * 10.5).cos()
            }
        }
    }
}

/// Evaluate an animated scalar track at local clip time `local_sec`.
pub fn eval_anim_float(track: Option<&AnimFloat>, default: f64, local_sec: f64) -> f64 {
    let Some(tr) = track else {
        return default;
    };
    match tr {
        AnimFloat::Const(v) => *v,
        AnimFloat::Keys(keys) => {
            if keys.is_empty() {
                return default;
            }
            if keys.len() == 1 || local_sec <= keys[0].t {
                return keys[0].v;
            }
            let last = keys.len() - 1;
            if local_sec >= keys[last].t {
                return keys[last].v;
            }
            for i in 0..last {
                let a = &keys[i];
                let b = &keys[i + 1];
                if local_sec <= b.t {
                    let span = (b.t - a.t).max(1e-6);
                    let u = eval_easing(b.ease, (local_sec - a.t) / span);
                    return a.v + (b.v - a.v) * u;
                }
            }
            keys[last].v
        }
    }
}

/// Evaluate complete transform (keyframes + enter/exit motion + subtle handheld shake) at `frame`.
pub fn eval_clip_transform(clip: &CompiledClip, frame: u32, fps: u32) -> EvalTransform {
    let local_sec = (frame.saturating_sub(clip.start_frame)) as f64 / fps as f64;
    let clip_dur = (clip.end_frame.saturating_sub(clip.start_frame)) as f64 / fps as f64;
    let rem_sec = (clip_dur - local_sec).max(0.0);

    let mut scale = eval_anim_float(clip.transform.scale.as_ref(), 1.0, local_sec);
    let mut ox = eval_anim_float(clip.transform.x.as_ref(), 0.0, local_sec);
    let mut oy = eval_anim_float(clip.transform.y.as_ref(), 0.0, local_sec);
    let mut rot = eval_anim_float(clip.transform.rotation.as_ref(), 0.0, local_sec);
    let mut opacity = eval_anim_float(clip.transform.opacity.as_ref(), 1.0, local_sec);

    // Optional enter animation (ideal for PiP cards & B-roll pop-ins)
    if let Some(enter) = clip.transform.enter.as_deref() {
        let dur = clip.transform.enter_dur.unwrap_or(0.28).max(0.04);
        if local_sec < dur {
            let p = eval_easing(Easing::Spring, local_sec / dur);
            let p_smooth = eval_easing(Easing::CubicOut, local_sec / dur);
            match enter {
                "pop" => {
                    scale *= 0.82 + 0.18 * p;
                    opacity *= (local_sec / (dur * 0.45)).min(1.0);
                }
                "slide_up" => {
                    oy += 0.14 * (1.0 - p_smooth);
                    opacity *= p_smooth;
                }
                "slide_down" => {
                    oy -= 0.14 * (1.0 - p_smooth);
                    opacity *= p_smooth;
                }
                "slide_left" => {
                    ox += 0.16 * (1.0 - p_smooth);
                    opacity *= p_smooth;
                }
                "slide_right" => {
                    ox -= 0.16 * (1.0 - p_smooth);
                    opacity *= p_smooth;
                }
                "fade" => {
                    opacity *= p_smooth;
                }
                _ => {}
            }
        }
    }

    // Optional exit animation
    if let Some(exit) = clip.transform.exit.as_deref() {
        let dur = clip.transform.exit_dur.unwrap_or(0.22).max(0.04);
        if rem_sec < dur {
            let p = eval_easing(Easing::EaseInOut, rem_sec / dur);
            match exit {
                "pop" => {
                    scale *= 0.86 + 0.14 * p;
                    opacity *= p;
                }
                "slide_down" => {
                    oy += 0.12 * (1.0 - p);
                    opacity *= p;
                }
                "slide_up" => {
                    oy -= 0.12 * (1.0 - p);
                    opacity *= p;
                }
                "fade" => {
                    opacity *= p;
                }
                _ => {}
            }
        }
    }

    // Smooth deterministic organic handheld shake
    if clip.transform.shake > 1e-4 {
        let s = clip.transform.shake;
        let t = frame as f64 / fps as f64;
        ox += s * 0.0045 * ((t * 3.1).sin() + 0.5 * (t * 7.3 + 1.1).sin());
        oy += s * 0.0045 * ((t * 2.7 + 0.7).cos() + 0.5 * (t * 6.9 + 2.3).cos());
        rot += s * 0.35 * (t * 2.1 + 0.4).sin();
        // Slight scale bump so handheld shake never reveals canvas edges
        scale *= 1.0 + s * 0.015;
    }

    EvalTransform {
        scale: scale.clamp(0.05, 8.0) as f32,
        offset_x: ox as f32,
        offset_y: oy as f32,
        rotation_deg: rot as f32,
        opacity: opacity.clamp(0.0, 1.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::FloatKey;

    #[test]
    fn keyframe_easing_interpolates_smoothly() {
        let tr = AnimFloat::Keys(vec![
            FloatKey { t: 0.0, v: 1.0, ease: Easing::Linear },
            FloatKey { t: 2.0, v: 1.2, ease: Easing::EaseInOut },
        ]);
        assert!((eval_anim_float(Some(&tr), 1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((eval_anim_float(Some(&tr), 1.0, 1.0) - 1.1).abs() < 1e-6);
        assert!((eval_anim_float(Some(&tr), 1.0, 2.0) - 1.2).abs() < 1e-6);
    }

    #[test]
    fn remaps_source_words_across_jump_cuts_and_speed() {
        let mut sources = HashMap::new();
        let tmp = std::env::temp_dir().join(format!("xrust3d_remap_words_{}.json", std::process::id()));
        std::fs::write(
            &tmp,
            r#"{"words":[
                {"word":"Hola","start":0.2,"end":0.6},
                {"word":"silencio","start":1.5,"end":2.5},
                {"word":"mundo","start":3.2,"end":3.8}
            ]}"#,
        )
        .unwrap();
        sources.insert(
            "main".to_string(),
            ResolvedSource::Video {
                path: tmp.clone(),
                info: MediaInfo {
                    path: tmp.display().to_string(),
                    kind: "video".to_string(),
                    width: 1920,
                    height: 1080,
                    fps: 30.0,
                    duration_secs: 5.0,
                    has_audio: true,
                    video_codec: Some("h264".into()),
                    audio_codec: Some("aac".into()),
                },
                words_path: Some(tmp.clone()),
            },
        );

        // Clip 1: [0..1.0s] -> timeline [0..1.0s]
        // Clip 2: [3.0..4.0s] @ 2.0x -> timeline [1.0..1.5s]
        let make_clip = |idx: usize, start_sec: f64, end_sec: f64, trim_start: f64, src_dur: f64, speed: f64| CompiledClip {
            index: idx,
            id: format!("c{idx}"),
            source_key: "main".into(),
            track: 0,
            start_frame: (start_sec * 30.0) as u32,
            end_frame: (end_sec * 30.0) as u32,
            start_sec,
            end_sec,
            trim_start,
            source_duration: src_dur,
            speed,
            layout_rect: [0.0, 0.0, 1.0, 1.0],
            fit: FitMode::Cover,
            crop: [0.0, 0.0, 1.0, 1.0],
            blend: BlendMode::Normal,
            transform: TransformSpec::default(),
            frame_style: FrameStyleSpec::default(),
            color: None,
            transition_in: None,
            audio_volume: 1.0,
            audio_bus: "voice".into(),
            j_cut: 0.0,
            l_cut: 0.0,
            audio_fade: 0.02,
            carry_subtitles: true,
        };
        let clips = vec![
            make_clip(0, 0.0, 1.0, 0.0, 1.0, 1.0),
            make_clip(1, 1.0, 1.5, 3.0, 1.0, 2.0),
        ];
        let words = remap_source_words_to_timeline(&sources, &clips, 30).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "Hola");
        assert!((words[0].start_sec - 0.2).abs() < 1e-4);
        assert_eq!(words[1].word, "mundo");
        // (3.2 - 3.0) / 2.0 + 1.0 = 1.1s
        assert!((words[1].start_sec - 1.1).abs() < 1e-4);
        assert!((words[1].end_sec - 1.4).abs() < 1e-4);
    }
}
