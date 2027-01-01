use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Declarative NLE video editing project (`edit.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditProject {
    /// Schema version (currently 1).
    #[serde(default = "default_version")]
    pub version: u32,
    /// Human-readable project / output name.
    #[serde(default = "default_name")]
    pub name: String,
    /// Output width in pixels (default 1920, or 1080 when `portrait: true`).
    #[serde(default)]
    pub width: Option<u32>,
    /// Output height in pixels (default 1080, or 1920 when `portrait: true`).
    #[serde(default)]
    pub height: Option<u32>,
    /// Shorthand for 9:16 vertical video (`1080x1920` unless width/height set).
    #[serde(default)]
    pub portrait: bool,
    /// Output frame rate (e.g. 30 or 60; defaults to 30).
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// Canvas background color in `#RRGGBB` hex (default `#000000`).
    #[serde(default = "default_bg")]
    pub background: String,
    /// Named media sources referenced by clips (`sources["main"]`, `sources["broll1"]`, ...).
    #[serde(default)]
    pub sources: HashMap<String, SourceSpec>,
    /// Visual timeline clips (A-roll, B-roll, PiP, split-screen, images, color cards, 3D scenes).
    #[serde(default)]
    pub clips: Vec<ClipSpec>,
    /// Project-wide master color grading, LUT, vignette, and film grain.
    #[serde(default)]
    pub color: ColorGradeSpec,
    /// Free-form vector motion graphics layers (titles, lower-thirds, callouts, chapters, progress bar, custom SVG).
    #[serde(default)]
    pub graphics: Vec<GraphicSpec>,
    /// Optional path to an existing `ayudas.json` studio 2D cue file.
    #[serde(default)]
    pub ayudas: Option<String>,
    /// Dynamic subtitle configuration (auto-remapped from source words or timeline words/SRT).
    #[serde(default)]
    pub subtitles: Option<SubtitleSpec>,
    /// Audio tracks (music, external voiceover, SFX, vocal processing, auto-transition SFX, mastering targets).
    #[serde(default)]
    pub audio: AudioProjectSpec,
    /// Notes found while reading the file (misspelled fields); never saved.
    #[serde(skip)]
    pub notes: Vec<String>,
}

fn default_version() -> u32 {
    1
}
fn default_name() -> String {
    "edit_project".to_string()
}
fn default_fps() -> u32 {
    30
}
fn default_bg() -> String {
    "#000000".to_string()
}
fn default_one() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}

/// A named media asset that can be referenced by one or more clips.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceSpec {
    /// Video file (`.mp4`, `.mov`, `.mkv`, `.webm`, etc.).
    Video {
        path: String,
        /// Optional path to raw word timings (`words.json`, `.srt`, `.vtt`) aligned to THIS raw video.
        #[serde(default)]
        words: Option<String>,
    },
    /// Still image (`.png`, `.jpg`, `.jpeg`).
    Image { path: String },
    /// Procedural solid or vertical gradient card.
    Color {
        color: String,
        #[serde(default)]
        color_bottom: Option<String>,
    },
    /// Native `xrust3d` 3D scene (`plan.json` path or episode slug) rendered & cached as an MP4 clip.
    Scene3d {
        /// Path to `plan.json` (relative to edit.json or studio root).
        plan: String,
        /// Optional pre-rendered MP4 path; if omitted, cached automatically next to the edit workspace.
        #[serde(default)]
        cached_mp4: Option<String>,
        /// Optional episode name for studio paths.
        #[serde(default)]
        episode: Option<String>,
    },
}

/// Fit strategy when source aspect ratio differs from the target slot / canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitMode {
    /// Fill target area completely, cropping overflow (no black bars).
    #[default]
    Cover,
    /// Fit entire source inside target area (letterbox/pillarbox if needed).
    Contain,
    /// Stretch source to exact target area.
    Stretch,
    /// Draw blurred darkened source behind a crisp `contain` foreground (broadcast/Shorts look).
    BlurFill,
}

/// Layer blending mode in the GPU compositor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Add,
    Multiply,
    Screen,
    Overlay,
}

/// Easing curve for keyframe interpolation and transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Easing {
    Linear,
    EaseIn,
    EaseOut,
    #[default]
    EaseInOut,
    CubicOut,
    ExpoOut,
    Smoothstep,
    Spring,
}

/// Layout preset or custom normalized rectangle `[x, y, w, h]` (in `0..1` canvas coordinates).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayoutSpec {
    Preset(LayoutPreset),
    Rect {
        /// Center or top-left X in normalized `0..1` (top-left of box).
        x: f64,
        /// Top-left Y in normalized `0..1`.
        y: f64,
        /// Width in normalized `0..1`.
        w: f64,
        /// Height in normalized `0..1`.
        h: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutPreset {
    Full,
    PipTopRight,
    PipTopLeft,
    PipBottomRight,
    PipBottomLeft,
    SplitLeft,
    SplitRight,
    SplitTop,
    SplitBottom,
    CenterCard,
}

impl LayoutSpec {
    /// Resolve layout into normalized `[x, y, w, h]` top-left box in `0..1`.
    pub fn to_rect(&self, portrait: bool) -> [f64; 4] {
        match self {
            LayoutSpec::Rect { x, y, w, h } => [*x, *y, (*w).max(0.01), (*h).max(0.01)],
            LayoutSpec::Preset(p) => match p {
                LayoutPreset::Full => [0.0, 0.0, 1.0, 1.0],
                LayoutPreset::PipTopRight => {
                    if portrait {
                        [0.54, 0.06, 0.41, 0.25]
                    } else {
                        [0.64, 0.05, 0.32, 0.32]
                    }
                }
                LayoutPreset::PipTopLeft => {
                    if portrait {
                        [0.05, 0.06, 0.41, 0.25]
                    } else {
                        [0.04, 0.05, 0.32, 0.32]
                    }
                }
                LayoutPreset::PipBottomRight => {
                    if portrait {
                        [0.54, 0.56, 0.41, 0.25]
                    } else {
                        [0.64, 0.61, 0.32, 0.32]
                    }
                }
                LayoutPreset::PipBottomLeft => {
                    if portrait {
                        [0.05, 0.56, 0.41, 0.25]
                    } else {
                        [0.04, 0.61, 0.32, 0.32]
                    }
                }
                LayoutPreset::SplitLeft => [0.0, 0.0, 0.5, 1.0],
                LayoutPreset::SplitRight => [0.5, 0.0, 0.5, 1.0],
                LayoutPreset::SplitTop => [0.0, 0.0, 1.0, 0.5],
                LayoutPreset::SplitBottom => [0.0, 0.5, 1.0, 0.5],
                LayoutPreset::CenterCard => {
                    if portrait {
                        [0.07, 0.16, 0.86, 0.48]
                    } else {
                        [0.14, 0.10, 0.72, 0.72]
                    }
                }
            },
        }
    }
}

/// Scalar keyframe along a clip's local normalized progress (`t` in seconds from clip start) or constant value.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnimFloat {
    Const(f64),
    Keys(Vec<FloatKey>),
}

impl AnimFloat {
    pub fn constant(v: f64) -> Self {
        Self::Const(v)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloatKey {
    /// Local time in seconds relative to clip start (`0.0` = clip start).
    pub t: f64,
    pub v: f64,
    #[serde(default)]
    pub ease: Easing,
}

/// Per-clip animated 2D camera / transform controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TransformSpec {
    /// Zoom factor (`1.0` = normal, `1.12` = 12% punch-in).
    #[serde(default)]
    pub scale: Option<AnimFloat>,
    /// Horizontal offset in normalized canvas fraction (`-0.5..0.5`).
    #[serde(default)]
    pub x: Option<AnimFloat>,
    /// Vertical offset in normalized canvas fraction (`-0.5..0.5`).
    #[serde(default)]
    pub y: Option<AnimFloat>,
    /// Rotation in degrees.
    #[serde(default)]
    pub rotation: Option<AnimFloat>,
    /// Layer opacity (`0.0..1.0`).
    #[serde(default)]
    pub opacity: Option<AnimFloat>,
    /// Subtle handheld camera shake intensity (`0.0` = off, `1.0` = natural handheld).
    #[serde(default)]
    pub shake: f64,
    /// Optional entry animation for overlay / PiP clips (`pop`, `slide_up`, `slide_left`, `slide_right`, `fade`).
    #[serde(default)]
    pub enter: Option<String>,
    /// Entry animation duration in seconds (default `0.28`).
    #[serde(default)]
    pub enter_dur: Option<f64>,
    /// Optional exit animation (`fade`, `slide_down`, `pop`).
    #[serde(default)]
    pub exit: Option<String>,
    /// Exit animation duration in seconds (default `0.22`).
    #[serde(default)]
    pub exit_dur: Option<f64>,
}

/// Stylized card framing for PiP / B-roll / overlays (rounded corners, border, soft drop shadow).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameStyleSpec {
    /// Corner radius in pixels (at 1080p scale).
    #[serde(default)]
    pub radius: f64,
    /// Border thickness in pixels (`0` = no border).
    #[serde(default)]
    pub border_width: f64,
    /// Border color `#RRGGBB` (default `#ffffff`).
    #[serde(default)]
    pub border_color: Option<String>,
    /// Drop shadow softness in pixels (`0` = off).
    #[serde(default)]
    pub shadow_blur: f64,
    /// Drop shadow opacity `0..1` (default `0.55`).
    #[serde(default)]
    pub shadow_opacity: Option<f64>,
    /// Drop shadow pixel offset `[dx, dy]`.
    #[serde(default)]
    pub shadow_offset: Option<[f64; 2]>,
    /// Edge feather in pixels (great for soft split-screen or vignette cards).
    #[serde(default)]
    pub feather: f64,
}

/// GPU transition specification when entering a clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionSpec {
    /// Transition type: `crossfade`, `dip_black`, `dip_white`, `whip_left`, `whip_right`,
    /// `whip_up`, `whip_down`, `zoom_push`, `zoom_pull`, `slide_left`, `slide_right`,
    /// `slide_up`, `slide_down`, `wipe_left`, `wipe_right`, `circle_open`, `flash`.
    pub kind: String,
    /// Duration in seconds (default `0.30`).
    #[serde(default = "default_trans_dur")]
    pub duration: f64,
    /// Easing curve for the transition.
    #[serde(default)]
    pub ease: Easing,
}

fn default_trans_dur() -> f64 {
    0.30
}

/// Premiere-grade color grading parameters (usable both per-clip and at project master level).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ColorGradeSpec {
    /// Exposure adjustment in EV stops (`-2.0..+2.0`, default `0.0`).
    #[serde(default)]
    pub exposure: f64,
    /// Contrast multiplier (`0.5..2.0`, default `1.0`).
    #[serde(default)]
    pub contrast: Option<f64>,
    /// Saturation multiplier (`0.0..2.5`, default `1.0`).
    #[serde(default)]
    pub saturation: Option<f64>,
    /// Skin-safe vibrance (`-1.0..+1.0`, default `0.0`).
    #[serde(default)]
    pub vibrance: f64,
    /// White-balance temperature (`-1.0` cool blue .. `+1.0` warm amber).
    #[serde(default)]
    pub temperature: f64,
    /// White-balance tint (`-1.0` green .. `+1.0` magenta).
    #[serde(default)]
    pub tint: f64,
    /// Shadows RGB offset (`[-0.2..0.2]`).
    #[serde(default)]
    pub lift: Option<[f64; 3]>,
    /// Midtones gamma (`[0.5..2.0]`, `1.0` neutral).
    #[serde(default)]
    pub gamma: Option<[f64; 3]>,
    /// Highlights RGB multiplier (`[0.5..2.0]`, `1.0` neutral).
    #[serde(default)]
    pub gain: Option<[f64; 3]>,
    /// Optional 3D LUT: either a `.cube` file path OR a built-in preset name
    /// (`clean_pro`, `teal_orange`, `film_warm`, `moody_cinema`, `vivid_pop`, `bw_high_contrast`).
    #[serde(default)]
    pub lut: Option<String>,
    /// LUT blend intensity (`0.0..1.0`, default `1.0`).
    #[serde(default)]
    pub lut_intensity: Option<f64>,
    /// Edge vignette strength (`0.0..1.0`).
    #[serde(default)]
    pub vignette: f64,
    /// Subtle cinema film grain (`0.0..0.15`).
    #[serde(default)]
    pub grain: f64,
}

impl ColorGradeSpec {
    pub(crate) fn is_neutral(&self) -> bool {
        self.exposure == 0.0 && self.contrast.unwrap_or(1.0) == 1.0
            && self.saturation.unwrap_or(1.0) == 1.0 && self.vibrance == 0.0
            && self.temperature == 0.0 && self.tint == 0.0
            && self.lift.unwrap_or([0.0; 3]) == [0.0; 3]
            && self.gamma.unwrap_or([1.0; 3]) == [1.0; 3]
            && self.gain.unwrap_or([1.0; 3]) == [1.0; 3]
            && self.lut.is_none() && self.vignette == 0.0 && self.grain == 0.0
    }
}

/// A clip placed on the visual timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipSpec {
    /// Optional unique clip ID / label (shown in `vivo` and diagnostics).
    #[serde(default)]
    pub id: Option<String>,
    /// Key in `project.sources` (or direct file path if not found in `sources`).
    pub source: String,
    /// Track / layer index (`0` = main A-roll track, `1+` = B-roll / PiP / overlays above).
    #[serde(default)]
    pub track: i32,
    /// Timeline start time in seconds. If omitted on track `0`, appends immediately after the previous track-0 clip!
    #[serde(default)]
    pub at: Option<f64>,
    /// Start offset in seconds inside the source media (`in` point).
    #[serde(default)]
    pub trim_start: f64,
    /// End offset in seconds inside the source media (`out` point). Mutually optional with `duration`.
    #[serde(default)]
    pub trim_end: Option<f64>,
    /// Explicit duration on the output timeline in seconds (overrides `(trim_end - trim_start) / speed` if `trim_end` omitted).
    #[serde(default)]
    pub duration: Option<f64>,
    /// Playback speed multiplier (`1.0` = normal, `1.5` = 1.5x faster, `0.5` = slow-mo).
    #[serde(default = "default_one")]
    pub speed: f64,
    /// Layout preset or custom normalized `[x, y, w, h]` box (default `full`).
    #[serde(default)]
    pub layout: Option<LayoutSpec>,
    /// Aspect-ratio fit mode (`cover`, `contain`, `stretch`, `blur_fill`).
    #[serde(default)]
    pub fit: FitMode,
    /// Source normalized crop `[left, top, right, bottom]` in `0..1` (default `[0, 0, 1, 1]`).
    #[serde(default)]
    pub crop: Option<[f64; 4]>,
    /// GPU blend mode.
    #[serde(default)]
    pub blend: BlendMode,
    /// Keyframed transform (zoom, pan, rotation, opacity, shake, enter/exit).
    #[serde(default)]
    pub transform: TransformSpec,
    /// Optional rounded corners, border, drop shadow, and feathering.
    #[serde(default)]
    pub frame: FrameStyleSpec,
    /// Optional per-clip color grade / LUT.
    #[serde(default)]
    pub color: Option<ColorGradeSpec>,
    /// Optional GPU transition from the previous clip on the same track.
    #[serde(default)]
    pub transition_in: Option<TransitionSpec>,
    /// Audio volume multiplier for this clip's embedded audio (`0.0` mutes; default `1.0` on track 0, `0.0` on overlay tracks unless specified).
    #[serde(default)]
    pub audio_volume: Option<f64>,
    /// Audio bus for this clip's sound (`voice`, `sfx`, `music`; default `voice` on track 0, `sfx` on overlay tracks).
    #[serde(default)]
    pub audio_bus: Option<String>,
    /// J-cut lead-in in seconds: clip's audio starts this many seconds BEFORE its video cut!
    #[serde(default)]
    pub j_cut: f64,
    /// L-cut tail-out in seconds: clip's audio continues this many seconds AFTER its video cut!
    #[serde(default)]
    pub l_cut: f64,
    /// Audio fade-in/out at cut boundary in seconds (default `0.020` = 20 ms click-free crossfade).
    #[serde(default)]
    pub audio_fade: Option<f64>,
    /// Whether this clip's timeline range should contribute remapped subtitles if its source has `words`.
    #[serde(default = "default_true")]
    pub carry_subtitles: bool,
}

/// Free-form 2D motion graphic layer rendered cleanly in memory via `resvg`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphicSpec {
    #[serde(default)]
    pub id: Option<String>,
    /// Kind: `title`, `lower_third`, `callout`, `chapter`, `progress_bar`, `badge`, `svg`.
    pub kind: String,
    /// Start time on output timeline in seconds (for `progress_bar`, defaults to `0.0`).
    #[serde(default)]
    pub start: f64,
    /// End time on output timeline in seconds (if omitted for `progress_bar`, runs to end of video).
    #[serde(default)]
    pub end: Option<f64>,
    /// Primary text (title, speaker name, callout headline, badge text).
    #[serde(default)]
    pub text: Option<String>,
    /// Secondary text (subtitle, role/handle, detail line).
    #[serde(default)]
    pub subtitle: Option<String>,
    /// Normalized anchor position `[x, y]` in `0..1` (optional; each kind has a pro default).
    #[serde(default)]
    pub position: Option<[f64; 2]>,
    /// Scale multiplier (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Primary accent color `#RRGGBB`.
    #[serde(default)]
    pub accent: Option<String>,
    /// Text color `#RRGGBB`.
    #[serde(default)]
    pub color: Option<String>,
    /// Background color `#RRGGBB` or `none`.
    #[serde(default)]
    pub bg_color: Option<String>,
    /// Optional raw SVG body or path to `.svg` file (when `kind == "svg"`).
    #[serde(default)]
    pub svg: Option<String>,
    /// Optional alignment (`left`, `center`, `right`).
    #[serde(default)]
    pub align: Option<String>,
}

/// Dynamic subtitle styling & source mapping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubtitleSpec {
    /// Enable/disable subtitles (default `true`).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Visual style: `karaoke` (phrase with live highlighted word), `pop` (punchy 1-2 word viral),
    /// `cinema` (clean YouTube/Netflix outlined text), `box` (modern dark rounded pill).
    #[serde(default = "default_sub_style")]
    pub style: String,
    /// Explicit path to timeline-aligned `words.json`, `.srt`, or `.vtt`.
    /// If omitted, automatically remaps words from sources that declare `words` through the edited clips!
    #[serde(default)]
    pub file: Option<String>,
    /// Normalized vertical anchor `0.0..1.0` (default `0.86` landscape, `0.77` portrait safe-zone).
    #[serde(default)]
    pub y: Option<f64>,
    /// Font size scale multiplier (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Active word highlight color `#RRGGBB` (default `#ffd84d`).
    #[serde(default)]
    pub highlight_color: Option<String>,
    /// Default text color `#RRGGBB` (default `#ffffff`).
    #[serde(default)]
    pub text_color: Option<String>,
    /// Max words per displayed phrase (default `5` landscape, `3` portrait; `1` for `pop`).
    #[serde(default)]
    pub max_words: Option<usize>,
    /// Uppercase words for punchy Shorts look.
    #[serde(default)]
    pub uppercase: bool,
    /// Keyword color map (`{"rust": "#ff9355"}`).
    #[serde(default)]
    pub colors: HashMap<String, String>,
}

fn default_sub_style() -> String {
    "karaoke".to_string()
}

/// Broadcast vocal chain applied to extracted A-roll voice audio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceChainSpec {
    /// Enable studio voice processing (highpass 80 Hz + presence EQ + smooth compressor).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// High-pass cutoff Hz to remove rumble/AC hum (default `80.0`).
    #[serde(default = "default_hp")]
    pub highpass_hz: f64,
    /// Presence boost dB around 3.2 kHz for crisp vocal clarity (default `2.0`).
    #[serde(default = "default_presence")]
    pub presence_db: f64,
    /// Gentle warmth boost dB around 180 Hz (default `1.0`).
    #[serde(default = "default_warmth")]
    pub warmth_db: f64,
    /// Compressor ratio (default `2.6`).
    #[serde(default = "default_comp_ratio")]
    pub comp_ratio: f64,
}

impl Default for VoiceChainSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            highpass_hz: default_hp(),
            presence_db: default_presence(),
            warmth_db: default_warmth(),
            comp_ratio: default_comp_ratio(),
        }
    }
}

fn default_hp() -> f64 {
    80.0
}
fn default_presence() -> f64 {
    2.0
}
fn default_warmth() -> f64 {
    1.0
}
fn default_comp_ratio() -> f64 {
    2.6
}

/// Music track entry on the edit timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MusicTrackSpec {
    pub path: String,
    #[serde(default)]
    pub at: f64,
    #[serde(default)]
    pub trim_start: f64,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default = "default_music_vol")]
    pub volume: f64,
    #[serde(default = "default_true")]
    pub loop_to_end: bool,
    #[serde(default = "default_music_fade")]
    pub fade_in: f64,
    #[serde(default = "default_music_fade_out")]
    pub fade_out: f64,
}

fn default_music_vol() -> f64 {
    0.35
}
fn default_music_fade() -> f64 {
    0.8
}
fn default_music_fade_out() -> f64 {
    1.4
}

/// Sound effect cue (either external audio file or built-in procedural SFX!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfxCueSpec {
    /// Timeline timestamp in seconds.
    pub at: f64,
    /// External audio path OR built-in procedural preset:
    /// `whoosh`, `whoosh_fast`, `pop`, `riser`, `boom`, `chime`, `tick`, `shutter`, `swoosh`.
    pub sound: String,
    #[serde(default = "default_sfx_vol")]
    pub volume: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub duration: Option<f64>,
}

fn default_sfx_vol() -> f64 {
    0.45
}

/// Audio mixing and broadcast mastering configuration for `edit.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioProjectSpec {
    /// Voice processing chain applied to the voice bus.
    #[serde(default)]
    pub voice_chain: VoiceChainSpec,
    /// Automatic sidechain ducking of music whenever voice is active (default `true`).
    #[serde(default = "default_true")]
    pub sidechain_ducking: bool,
    /// Automatically trigger subtle `whoosh` / `pop` SFX on GPU transitions and graphic reveals!
    #[serde(default)]
    pub auto_transition_sfx: bool,
    /// Background music tracks.
    #[serde(default)]
    pub music: Vec<MusicTrackSpec>,
    /// Sound effect cues.
    #[serde(default)]
    pub sfx: Vec<SfxCueSpec>,
    /// Target integrated master loudness in LUFS (default `-14.5`, YouTube/Shorts broadcast standard).
    #[serde(default = "default_master_lufs")]
    pub master_lufs: f64,
    /// Target music bus LUFS relative leveling (default `-24.5`).
    #[serde(default = "default_music_lufs")]
    pub music_lufs: f64,
    /// Target SFX bus LUFS (default `-24.0`).
    #[serde(default = "default_sfx_lufs")]
    pub sfx_lufs: f64,
    /// True peak limiter ceiling in dBTP (default `-1.0`).
    #[serde(default = "default_ceiling")]
    pub ceiling_dbtp: f64,
    /// Optional external master WAV/MP3 overriding automatic mix.
    #[serde(default)]
    pub master_override: Option<String>,
}

impl Default for AudioProjectSpec {
    fn default() -> Self {
        Self {
            voice_chain: VoiceChainSpec::default(),
            sidechain_ducking: true,
            auto_transition_sfx: false,
            music: Vec::new(),
            sfx: Vec::new(),
            master_lufs: default_master_lufs(),
            music_lufs: default_music_lufs(),
            sfx_lufs: default_sfx_lufs(),
            ceiling_dbtp: default_ceiling(),
            master_override: None,
        }
    }
}

fn default_master_lufs() -> f64 {
    -14.5
}
fn default_music_lufs() -> f64 {
    -24.5
}
fn default_sfx_lufs() -> f64 {
    -24.0
}
fn default_ceiling() -> f64 {
    -1.0
}
