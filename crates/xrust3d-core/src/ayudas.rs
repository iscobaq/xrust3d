use crate::paths::read_text_utf8_bom;
use crate::plan::ShotCut;
use crate::time::{FrameRef, TimeResolver, WordTiming};
use anyhow::{bail, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

pub const VALID_CUE_KINDS: &[&str] = &[
    "tabla",
    "etiqueta",
    "cargas",
    "contador",
    "fuego",
    "impacto",
    "cura",
    "trazo",
    "pulso",
    "sorpresa",
    "velocidad",
    "huzz",
    "calendario",
    "movil",
    "recibo",
    "corazon",
    "ojos",
    "rayo",
    "reloj",
    "version",
    "sello",
    "cinta",
    "estrellas_mareo",
    "reaccion_manga",
    "marcador",
    "mision",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GradeSpec {
    #[serde(default)]
    pub brightness: Option<f64>,
    #[serde(default)]
    pub saturation: Option<f64>,
    #[serde(default)]
    pub contrast: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CaptionStyleSpec {
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub y: Option<f64>,
    /// Tamaño del texto (`1` normal). Solo con `style: "cinema"` o `"frase"`.
    #[serde(default)]
    pub scale: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PositionSpec {
    Coords([f64; 2]),
    Anchor(String),
    AnchorOffset {
        anchor: String,
        #[serde(default)]
        offset: [f64; 2],
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableRow {
    pub name: String,
    pub value: String,
    pub rank: String,
    pub icon: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhoneItem {
    #[serde(default)]
    pub badge: Option<String>,
    pub label: String,
    pub right: String,
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawCue {
    pub id: String,
    pub kind: String,
    pub start: FrameRef,
    pub end: FrameRef,
    #[serde(default)]
    pub at: Option<PositionSpec>,
    #[serde(default)]
    pub to: Option<PositionSpec>,
    #[serde(default)]
    pub size: Option<f64>,
    #[serde(default)]
    pub arc: Option<f64>,
    #[serde(rename = "acrossCuts", default)]
    pub across_cuts: bool,
    #[serde(default)]
    pub flame: bool,
    #[serde(default)]
    pub held: bool,
    #[serde(default)]
    pub danger: bool,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub rank: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub focus: Option<usize>,
    #[serde(default)]
    pub rows: Option<Vec<TableRow>>,
    #[serde(default)]
    pub amount: Option<usize>,
    #[serde(default)]
    pub filled: Option<usize>,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub steps: Option<Vec<(FrameRef, i64)>>,
    #[serde(default)]
    pub suffix: Option<String>,
    #[serde(default)]
    pub theme: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub month: Option<String>,
    #[serde(default)]
    pub day: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub items: Option<Vec<PhoneItem>>,
    #[serde(rename = "bigNum", default)]
    pub big_num: Option<String>,
    #[serde(default)]
    pub store: Option<String>,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default)]
    pub stamp: Option<String>,
    #[serde(default)]
    pub order: Option<String>,
    #[serde(default)]
    pub button: Option<String>,
    #[serde(default)]
    pub time: Option<String>,
    #[serde(default)]
    pub eyes: Option<usize>,
    #[serde(default)]
    pub angle: Option<f64>,
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AyudasSpec {
    pub version: u32,
    #[serde(default)]
    pub canvas: Option<[u32; 2]>,
    #[serde(default)]
    pub grade: GradeSpec,
    #[serde(default)]
    pub caption: CaptionStyleSpec,
    #[serde(default)]
    pub colors: HashMap<String, String>,
    pub events: Vec<RawCue>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnchorTrackFile {
    #[serde(default)]
    pub start: u32,
    #[serde(default)]
    pub end: Option<u32>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub tracks: HashMap<String, Vec<Option<[f64; 2]>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledCue {
    pub id: String,
    pub kind: String,
    pub start: u32,
    pub end: u32,
    pub xy: Vec<[f64; 2]>,
    #[serde(rename = "toXy", skip_serializing_if = "Option::is_none")]
    pub to_xy: Option<Vec<[f64; 2]>>,
    pub size: f64,
    pub flame: bool,
    pub held: bool,
    pub danger: bool,
    pub label: Option<String>,
    pub rank: Option<String>,
    pub title: Option<String>,
    pub focus: Option<usize>,
    pub rows: Option<Vec<TableRow>>,
    pub amount: Option<usize>,
    pub filled: Option<usize>,
    pub icon: Option<String>,
    pub steps: Option<Vec<(u32, i64)>>,
    pub suffix: Option<String>,
    pub theme: Option<String>,
    pub text: Option<String>,
    pub month: Option<String>,
    pub day: Option<String>,
    pub mode: Option<String>,
    pub subtitle: Option<String>,
    pub items: Option<Vec<PhoneItem>>,
    #[serde(rename = "bigNum")]
    pub big_num: Option<String>,
    pub store: Option<String>,
    pub item: Option<String>,
    pub stamp: Option<String>,
    pub order: Option<String>,
    pub button: Option<String>,
    pub time: Option<String>,
    pub eyes: Option<usize>,
    #[serde(default)]
    pub angle: Option<f64>,
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledTrack {
    pub events: Vec<CompiledCue>,
    pub colors: HashMap<String, String>,
    pub grade: GradeSpec,
    pub caption: CaptionStyleSpec,
    pub canvas: [u32; 2],
}

fn short_text(s: Option<&str>, max_len: usize) -> bool {
    match s {
        Some(v) => {
            let len = v.trim().chars().count();
            len > 0 && len <= max_len
        }
        None => false,
    }
}

fn is_valid_hex_color(s: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^#[0-9a-fA-F]{6}$").unwrap());
    re.is_match(s)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn resolve_pos(
    spec: &PositionSpec,
    frame: u32,
    anchors: &AnchorTrackFile,
) -> Result<[f64; 2]> {
    let check_xy = |p: [f64; 2]| -> Result<[f64; 2]> {
        if !p[0].is_finite() || !p[1].is_finite() {
            bail!("Posición no finita en el fotograma {frame}");
        }
        Ok(p)
    };

    match spec {
        PositionSpec::Coords(xy) => check_xy(*xy),
        PositionSpec::Anchor(name) => {
            let track = anchors
                .tracks
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("Falta el ancla '{name}'"))?;
            let idx = frame
                .checked_sub(anchors.start)
                .ok_or_else(|| anyhow::anyhow!("Fotograma {frame} anterior al inicio de anclas"))?
                as usize;
            let val = track
                .get(idx)
                .and_then(|v| *v)
                .ok_or_else(|| {
                    anyhow::anyhow!("Falta la posición del ancla '{name}' en el fotograma {frame}")
                })?;
            check_xy(val)
        }
        PositionSpec::AnchorOffset { anchor, offset } => {
            let base = resolve_pos(&PositionSpec::Anchor(anchor.clone()), frame, anchors)?;
            let off = check_xy(*offset)?;
            Ok([round2(base[0] + off[0]), round2(base[1] + off[1])])
        }
    }
}

/// Compile and strictly validate `ayudas.json` against `cuts.json`, `anclas.json`, and word timings.
pub fn compile_track(
    source_dir: &Path,
    frames_dir: &Path,
    length: u32,
    words: &[WordTiming],
    canvas_override: Option<[u32; 2]>,
) -> Result<Option<CompiledTrack>> {
    let path = source_dir.join("ayudas.json");
    if !path.is_file() {
        return Ok(None);
    }
    let spec: AyudasSpec = serde_json::from_str(&read_text_utf8_bom(&path)?)
        .map_err(|e| anyhow::anyhow!("Error parseando {}: {e}", path.display()))?;

    let cuts_path = frames_dir.join("cuts.json");
    let cuts: Vec<ShotCut> = if cuts_path.is_file() {
        serde_json::from_str(&read_text_utf8_bom(&cuts_path)?)?
    } else {
        vec![ShotCut {
            name: "Full".to_string(),
            start: 0,
            end: length,
        }]
    };

    let anchors_path = frames_dir.join("anclas.json");
    let anchors: AnchorTrackFile = if anchors_path.is_file() {
        serde_json::from_str(&read_text_utf8_bom(&anchors_path)?)?
    } else {
        AnchorTrackFile::default()
    };

    let compiled = compile_track_from_data(&spec, &cuts, &anchors, length, words, canvas_override)?;
    Ok(Some(compiled))
}

pub fn compile_track_from_data(
    spec: &AyudasSpec,
    cuts: &[ShotCut],
    anchors: &AnchorTrackFile,
    length: u32,
    words: &[WordTiming],
    canvas_override: Option<[u32; 2]>,
) -> Result<CompiledTrack> {
    if spec.version != 1 {
        bail!("Versión de ayudas desconocida: {}", spec.version);
    }

    for (k, v) in [
        ("brightness", spec.grade.brightness),
        ("saturation", spec.grade.saturation),
        ("contrast", spec.grade.contrast),
    ] {
        if let Some(val) = v {
            if !val.is_finite() || !(0.0..=3.0).contains(&val) {
                bail!("Grade '{k}' fuera de rango [0, 3]: {val}");
            }
        }
    }

    let mut normalized_colors = HashMap::with_capacity(spec.colors.len());
    for (k, v) in &spec.colors {
        if !is_valid_hex_color(v) {
            bail!("Color inválido para '{k}': '{v}' (usar #RRGGBB)");
        }
        normalized_colors.insert(k.to_lowercase(), v.clone());
    }

    let [cw, ch] = if let Some(c) = canvas_override {
        c
    } else if let Some(c) = spec.canvas {
        c
    } else {
        [
            anchors.width.unwrap_or(1920),
            anchors.height.unwrap_or(1080),
        ]
    };
    let portrait = ch > cw;
    let cap_y = spec
        .caption
        .y
        .unwrap_or(if portrait { 1480.0 } else { 904.0 });
    if !cap_y.is_finite() || cap_y < 80.0 || cap_y > (ch as f64 - 90.0) {
        bail!("Altura de subtítulos fuera de la zona visible: {cap_y}");
    }

    let starts: Vec<u32> = cuts.iter().map(|c| c.start).collect();
    let resolver = TimeResolver::from_prepared(words, cuts);

    let mut out = Vec::with_capacity(spec.events.len());
    let mut used_ids = HashSet::new();

    for e in &spec.events {
        if !short_text(Some(&e.id), 100) || !used_ids.insert(e.id.clone()) {
            bail!("Identificador ausente o repetido: '{}'", e.id);
        }
        if !VALID_CUE_KINDS.contains(&e.kind.as_str()) {
            bail!("Tipo de ayuda desconocido '{}' en '{}'", e.kind, e.id);
        }

        let a_i = resolver.resolve(&e.start)?;
        let b_i = resolver.resolve(&e.end)?;
        if a_i < 0 || b_i <= a_i || b_i > length as i64 {
            bail!(
                "Rango de fotogramas inválido en '{}': {}–{} (longitud {})",
                e.id,
                a_i,
                b_i,
                length
            );
        }
        let a = a_i as u32;
        let b = b_i as u32;

        let size = e.size.unwrap_or(1.0);
        let arc = e.arc.unwrap_or(0.0);
        if !size.is_finite() || size <= 0.0 || !arc.is_finite() {
            bail!("Escala o arco inválidos en '{}'", e.id);
        }

        let is_static_coords = matches!(e.at, None | Some(PositionSpec::Coords(_)));
        if e.across_cuts && (e.to.is_some() || !is_static_coords) {
            bail!(
                "Solo se puede mantener un gráfico fijo entre planos en '{}'",
                e.id
            );
        }

        // bisect_right check for cut crossing
        let cut_a = starts.partition_point(|&s| s <= a);
        let cut_b = starts.partition_point(|&s| s <= b - 1);
        if cut_a != cut_b && !e.across_cuts {
            bail!(
                "'{}' cruza un corte ({a}..{b}). Divídelo o indica acrossCuts para un elemento fijo.",
                e.id
            );
        }

        match e.kind.as_str() {
            "tabla" => {
                let rows = e
                    .rows
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Faltan filas en tabla '{}'", e.id))?;
                let focus = e
                    .focus
                    .ok_or_else(|| anyhow::anyhow!("Falta focus en tabla '{}'", e.id))?;
                if !short_text(e.title.as_deref(), 45)
                    || rows.is_empty()
                    || rows.len() > 5
                    || focus >= rows.len()
                {
                    bail!("Revisar el título, las filas y la selección de '{}'", e.id);
                }
                let mut row_names = HashSet::new();
                for r in rows {
                    if !matches!(r.icon.as_str(), "fire" | "bolt" | "heart" | "shield")
                        || !short_text(Some(&r.name), 14)
                        || !short_text(Some(&r.rank), 2)
                        || !short_text(Some(&r.value), 5)
                    {
                        bail!("Fila inválida '{}' en '{}'", r.name, e.id);
                    }
                    if !row_names.insert(r.name.as_str()) {
                        bail!("Fila duplicada '{}' en '{}'", r.name, e.id);
                    }
                }
            }
            "cargas" => {
                let amount = e.amount.unwrap_or(0);
                if !(1..=12).contains(&amount) || (b - a) < 10 {
                    bail!(
                        "Usar entre 1 y 12 cargas durante al menos 10 fotogramas en '{}'",
                        e.id
                    );
                }
                if let Some(filled) = e.filled {
                    if filled > amount {
                        bail!("Revisar cargas activas (filled > amount) en '{}'", e.id);
                    }
                }
            }
            "etiqueta" => {
                let rank = e.rank.as_deref().unwrap_or("F");
                if !short_text(e.label.as_deref(), 14) || !short_text(Some(rank), 2) {
                    bail!("Revisar texto y rango de '{}'", e.id);
                }
            }
            "mision" => {
                if !short_text(e.title.as_deref(), 24) || !short_text(e.text.as_deref(), 44) {
                    bail!("La misión '{}' lleva title (1..24) y text (1..44)", e.id);
                }
            }
            "sello" | "cinta" => {
                let txt = e.text.as_deref().or(e.label.as_deref());
                if !short_text(txt, 28) {
                    bail!("Falta texto corto (1..28 chars) en {} '{}'", e.kind, e.id);
                }
            }
            _ => {}
        }

        let compiled_steps = if matches!(e.kind.as_str(), "contador" | "marcador") {
            let raw_steps = e
                .steps
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Faltan steps en contador '{}'", e.id))?;
            if raw_steps.is_empty() {
                bail!("Contador '{}' sin pasos", e.id);
            }
            let mut cs = Vec::with_capacity(raw_steps.len());
            for (t_ref, val) in raw_steps {
                let tf = resolver.resolve(t_ref)?;
                if tf < a_i || tf >= b_i {
                    bail!("Paso fuera de rango en contador '{}'", e.id);
                }
                cs.push((tf as u32, *val));
            }
            if cs[0].0 != a {
                bail!("El primer paso del contador '{}' debe coincidir con start", e.id);
            }
            if cs.windows(2).any(|w| w[0].0 >= w[1].0) {
                bail!("Los pasos del contador '{}' deben ser crecientes", e.id);
            }
            Some(cs)
        } else {
            None
        };

        let pos_spec = e
            .at
            .clone()
            .unwrap_or(PositionSpec::Coords([cw as f64 / 2.0, ch as f64 / 2.0]));
        let mut xy = Vec::with_capacity((b - a) as usize);
        let mut to_xy = None;

        if e.kind == "rayo" {
            if let Some(to_spec) = &e.to {
                let mut dst = Vec::with_capacity((b - a) as usize);
                for f in a..b {
                    xy.push(resolve_pos(&pos_spec, f, anchors)?);
                    dst.push(resolve_pos(to_spec, f, anchors)?);
                }
                to_xy = Some(dst);
            } else {
                for f in a..b {
                    xy.push(resolve_pos(&pos_spec, f, anchors)?);
                }
            }
        } else if let Some(to_spec) = &e.to {
            let [x, y] = resolve_pos(&pos_spec, a, anchors)?;
            let [u, v] = resolve_pos(to_spec, b - 1, anchors)?;
            let span = (b - a).saturating_sub(1).max(1) as f64;
            for f in a..b {
                let t = (f - a) as f64 / span;
                let px = round2(x + (u - x) * t);
                let py = round2(y + (v - y) * t - 4.0 * t * (1.0 - t) * arc);
                xy.push([px, py]);
            }
        } else {
            for f in a..b {
                xy.push(resolve_pos(&pos_spec, f, anchors)?);
            }
        }

        let y_max = if portrait { ch as f64 - 360.0 } else { 795.0 };
        if matches!(e.kind.as_str(), "etiqueta" | "cargas" | "contador") {
            for [px, py] in &xy {
                if *px < 40.0 || *px > (cw as f64 - 40.0) || *py < 38.0 || *py > y_max {
                    bail!(
                        "Indicador '{}' fuera de la zona de lectura ([{px:.1}, {py:.1}])",
                        e.id
                    );
                }
            }
        }

        out.push(CompiledCue {
            id: e.id.clone(),
            kind: e.kind.clone(),
            start: a,
            end: b,
            xy,
            to_xy,
            size,
            flame: e.flame,
            held: e.held,
            danger: e.danger,
            label: e.label.clone(),
            rank: e.rank.clone(),
            title: e.title.clone(),
            focus: e.focus,
            rows: e.rows.clone(),
            amount: e.amount,
            filled: e.filled,
            icon: e.icon.clone(),
            steps: compiled_steps,
            suffix: e.suffix.clone(),
            theme: e.theme.clone(),
            text: e.text.clone(),
            month: e.month.clone(),
            day: e.day.clone(),
            mode: e.mode.clone(),
            subtitle: e.subtitle.clone(),
            items: e.items.clone(),
            big_num: e.big_num.clone(),
            store: e.store.clone(),
            item: e.item.clone(),
            stamp: e.stamp.clone(),
            order: e.order.clone(),
            button: e.button.clone(),
            time: e.time.clone(),
            eyes: e.eyes,
            angle: e.angle,
            color: e.color.clone(),
        });
    }

    Ok(CompiledTrack {
        events: out,
        colors: normalized_colors,
        grade: spec.grade.clone(),
        caption: spec.caption.clone(),
        canvas: [cw, ch],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::{prepare_words, RawWordTiming};

    fn sample_base() -> (Vec<ShotCut>, AnchorTrackFile, Vec<WordTiming>) {
        let cuts = vec![
            ShotCut {
                name: "Entrada".into(),
                start: 0,
                end: 20,
            },
            ShotCut {
                name: "Final".into(),
                start: 20,
                end: 40,
            },
        ];
        let mut tracks = HashMap::new();
        tracks.insert(
            "mano".into(),
            (0..40).map(|x| Some([(x * 2) as f64, 100.0])).collect(),
        );
        let anchors = AnchorTrackFile {
            start: 0,
            end: Some(40),
            width: Some(1920),
            height: Some(1080),
            tracks,
        };
        let words = prepare_words(
            &[
                RawWordTiming {
                    word: "¡Aquí!".into(),
                    start_frame: 3,
                    end_frame: 5,
                    color: None,
                },
                RawWordTiming {
                    word: "aquí".into(),
                    start_frame: 9,
                    end_frame: 11,
                    color: None,
                },
            ],
            40,
            None,
        )
        .unwrap();
        (cuts, anchors, words)
    }

    fn raw_cue(json: serde_json::Value) -> RawCue {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn resolves_symbolic_time_and_anchor_offset() {
        let (cuts, anchors, words) = sample_base();
        let spec = AyudasSpec {
            version: 1,
            canvas: None,
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            colors: HashMap::new(),
            events: vec![raw_cue(serde_json::json!({
                "id": "ejemplo",
                "kind": "trazo",
                "start": "@aquí#2-1",
                "end": "$Final",
                "at": {"anchor": "mano", "offset": [20, -40]}
            }))],
        };
        let compiled = compile_track_from_data(&spec, &cuts, &anchors, 40, &words, None).unwrap();
        let ev = &compiled.events[0];
        assert_eq!((ev.start, ev.end, ev.xy.len()), (8, 20, 12));
        assert_eq!(ev.xy[0], [36.0, 60.0]);
        assert_eq!(*ev.xy.last().unwrap(), [58.0, 60.0]);
    }

    #[test]
    fn parabolic_arc_matches_reference() {
        let (cuts, anchors, words) = sample_base();
        let spec = AyudasSpec {
            version: 1,
            canvas: None,
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            colors: HashMap::new(),
            events: vec![raw_cue(serde_json::json!({
                "id": "vuelo",
                "kind": "fuego",
                "start": 0,
                "end": 11,
                "at": [0, 100],
                "to": "mano",
                "arc": 40
            }))],
        };
        let compiled = compile_track_from_data(&spec, &cuts, &anchors, 40, &words, None).unwrap();
        let ev = &compiled.events[0];
        assert_eq!(ev.xy[0], [0.0, 100.0]);
        assert_eq!(ev.xy[5], [10.0, 60.0]);
        assert_eq!(ev.xy[10], [20.0, 100.0]);
    }

    #[test]
    fn rejects_cut_crossing_unless_static_across_cuts() {
        let (cuts, anchors, words) = sample_base();
        let bad = AyudasSpec {
            version: 1,
            canvas: None,
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            colors: HashMap::new(),
            events: vec![raw_cue(serde_json::json!({
                "id": "cruce",
                "kind": "trazo",
                "start": 0,
                "end": 21,
                "at": "mano"
            }))],
        };
        assert!(compile_track_from_data(&bad, &cuts, &anchors, 40, &words, None).is_err());

        let good = AyudasSpec {
            version: 1,
            canvas: None,
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            colors: HashMap::new(),
            events: vec![raw_cue(serde_json::json!({
                "id": "fijo",
                "kind": "trazo",
                "start": 0,
                "end": 21,
                "at": [80, 100],
                "acrossCuts": true
            }))],
        };
        let ok = compile_track_from_data(&good, &cuts, &anchors, 40, &words, None).unwrap();
        assert_eq!(ok.events[0].xy.len(), 21);
    }

    #[test]
    fn badges_need_steps_and_missions_need_words() {
        let (cuts, anchors, words) = sample_base();
        let run = |cue: serde_json::Value| {
            let spec: AyudasSpec = AyudasSpec {
                version: 1,
                canvas: None,
                grade: GradeSpec::default(),
                caption: CaptionStyleSpec::default(),
                colors: HashMap::new(),
                events: vec![raw_cue(cue)],
            };
            compile_track_from_data(&spec, &cuts, &anchors, 40, &words, None)
        };
        let badge = |steps: serde_json::Value| serde_json::json!({
            "id": "r", "kind": "marcador", "mode": "reloj", "start": 0, "end": 30, "at": [60, 300], "acrossCuts": true, "steps": steps
        });
        let ok = run(badge(serde_json::json!([[0, 86400], [29, 0]]))).unwrap();
        assert_eq!(ok.events[0].steps.as_deref(), Some(&[(0, 86400), (29, 0)][..]));
        assert!(run(badge(serde_json::json!([]))).is_err());
        assert!(run(badge(serde_json::json!([[5, 10]]))).is_err());
        let card = |text: &str| serde_json::json!({
            "id": "m", "kind": "mision", "start": 0, "end": 30, "at": [60, 300], "acrossCuts": true, "title": "JUEGO 1", "text": text
        });
        assert!(run(card("Que mil te miren")).is_ok());
        assert!(run(card("")).is_err());
        assert!(run(card(&"largo ".repeat(12))).is_err());
    }

    #[test]
    fn enforces_portrait_reading_zone() {
        let (cuts, anchors, words) = sample_base();
        let bad = AyudasSpec {
            version: 1,
            canvas: None,
            grade: GradeSpec::default(),
            caption: CaptionStyleSpec::default(),
            colors: HashMap::new(),
            events: vec![raw_cue(serde_json::json!({
                "id": "bad",
                "kind": "etiqueta",
                "label": "ISCO",
                "rank": "F",
                "start": 0,
                "end": 15,
                "at": [540, 1700]
            }))],
        };
        assert!(
            compile_track_from_data(&bad, &cuts, &anchors, 40, &words, Some([1080, 1920])).is_err()
        );
    }
}
