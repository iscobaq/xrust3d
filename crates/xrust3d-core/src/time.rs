use crate::paths::read_text_utf8_bom;
use crate::plan::ShotCut;
use anyhow::{bail, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// A frame reference in plans or 2D overlay tracks:
/// - Exact frame index (`42`)
/// - Word anchor (`"@cinta-2"`, `"@luz#2+3"`)
/// - Shot start anchor (`"$Rivales"`, `"$Clasificación+4"`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FrameRef {
    Frame(i64),
    Token(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawWordTiming {
    pub word: String,
    #[serde(rename = "startFrame")]
    pub start_frame: i64,
    #[serde(rename = "endFrame")]
    pub end_frame: i64,
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordTiming {
    pub word: String,
    #[serde(rename = "startFrame")]
    pub start_frame: u32,
    #[serde(rename = "endFrame")]
    pub end_frame: u32,
    pub color: String,
}

#[derive(Debug, Deserialize)]
struct ThreePropsWordsFile {
    #[serde(default)]
    words: Vec<RawWordTiming>,
}

const TRIM_CHARS: &[char] = &[' ', '¿', '?', '¡', '!', '.', ':', ',', ';'];

pub fn normalize_word_token(word: &str) -> String {
    word.trim_matches(TRIM_CHARS).to_lowercase()
}

pub fn default_keyword_color(normalized: &str) -> &'static str {
    match normalized {
        "oro" | "doradas" | "cinco" | "400" => "#ffdf49",
        "hierro" | "cinta" | "5" => "#9edcff",
        "gris" => "#c8e5ff",
        "30" | "golpes" => "#ff9e54",
        _ => "#ffffff",
    }
}

/// Load raw word timings from `three_props.json` or `words.json` if present.
pub fn load_words(source_dir: &Path) -> Result<Vec<RawWordTiming>> {
    let words_json = source_dir.join("words.json");
    let three_props = source_dir.join("three_props.json");
    let path = if words_json.is_file() {
        words_json
    } else if three_props.is_file() {
        three_props
    } else {
        return Ok(Vec::new());
    };
    let txt = read_text_utf8_bom(&path)?;
    let parsed: ThreePropsWordsFile = serde_json::from_str(&txt)
        .map_err(|e| anyhow::anyhow!("JSON inválido en {}: {e}", path.display()))?;
    Ok(parsed.words)
}

/// Validate strictly increasing word timestamps, clamp to `[0, length]`,
/// join micro-gaps (`<= 4` frames), and apply default/palette colors.
pub fn prepare_words(
    raw: &[RawWordTiming],
    length: u32,
    palette: Option<&HashMap<String, String>>,
) -> Result<Vec<WordTiming>> {
    let mut out: Vec<WordTiming> = Vec::with_capacity(raw.len());
    for w in raw {
        if w.start_frame < 0 || w.start_frame >= length as i64 {
            continue;
        }
        let start = w.start_frame as u32;
        if let Some(prev) = out.last_mut() {
            if start <= prev.start_frame {
                bail!("Tiempos de palabra no crecientes cerca de '{}'", w.word);
            }
            // Join tiny gaps (<= 4 frames) so subtitles don't flicker during rapid speech
            prev.end_frame = start.min(prev.end_frame.saturating_add(4));
        }
        let end = (w.end_frame.max(w.start_frame + 1) as u32).min(length);
        let norm = normalize_word_token(&w.word);
        let color = palette
            .and_then(|p| p.get(&norm).cloned())
            .or_else(|| w.color.clone())
            .unwrap_or_else(|| default_keyword_color(&norm).to_string());
        out.push(WordTiming {
            word: w.word.clone(),
            start_frame: start,
            end_frame: end,
            color,
        });
    }
    Ok(out)
}

/// Resolves exact frame integers, `@word#occ±offset`, and `$ShotName±offset`.
pub struct TimeResolver {
    words: HashMap<String, Vec<i64>>,
    shots: HashMap<String, i64>,
}

impl TimeResolver {
    pub fn new(words: &[RawWordTiming], cuts: &[ShotCut]) -> Self {
        let mut word_map: HashMap<String, Vec<i64>> = HashMap::new();
        for w in words {
            let norm = normalize_word_token(&w.word);
            if !norm.is_empty() {
                word_map.entry(norm).or_default().push(w.start_frame);
            }
        }
        let mut shot_map = HashMap::new();
        for c in cuts {
            shot_map.insert(c.name.clone(), c.start as i64);
        }
        Self {
            words: word_map,
            shots: shot_map,
        }
    }

    pub fn from_prepared(words: &[WordTiming], cuts: &[ShotCut]) -> Self {
        let mut word_map: HashMap<String, Vec<i64>> = HashMap::new();
        for w in words {
            let norm = normalize_word_token(&w.word);
            if !norm.is_empty() {
                word_map.entry(norm).or_default().push(w.start_frame as i64);
            }
        }
        let mut shot_map = HashMap::new();
        for c in cuts {
            shot_map.insert(c.name.clone(), c.start as i64);
        }
        Self {
            words: word_map,
            shots: shot_map,
        }
    }

    pub fn resolve(&self, r: &FrameRef) -> Result<i64> {
        match r {
            FrameRef::Frame(n) => Ok(*n),
            FrameRef::Token(tok) => self.resolve_token(tok),
        }
    }

    pub fn resolve_token(&self, token: &str) -> Result<i64> {
        static RE: OnceLock<Regex> = OnceLock::new();
        let re = RE.get_or_init(|| {
            Regex::new(r"^([@$])([^#+-]+)(?:#([1-9]\d*))?([+-]\d+)?$").unwrap()
        });
        let Some(caps) = re.captures(token) else {
            bail!("Tiempo inválido '{token}' (usa entero, @palabra#n±k o $Plano±k)");
        };
        let sym = &caps[1];
        let key = &caps[2];
        let occ: usize = caps
            .get(3)
            .map(|m| m.as_str().parse().unwrap_or(1))
            .unwrap_or(1);
        let step: i64 = caps
            .get(4)
            .map(|m| m.as_str().parse().unwrap_or(0))
            .unwrap_or(0);

        let base = if sym == "@" {
            let norm = key.to_lowercase();
            let list = self
                .words
                .get(&norm)
                .ok_or_else(|| anyhow::anyhow!("No se encontró la palabra '{token}'"))?;
            *list
                .get(occ - 1)
                .ok_or_else(|| anyhow::anyhow!("No existe la aparición #{occ} en '{token}'"))?
        } else {
            *self
                .shots
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("No se encontró el plano '{token}'"))?
        };
        Ok(base + step)
    }
}
