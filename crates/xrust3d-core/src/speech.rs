use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Relative frame numbers at the plan's rate. A separate voice take can drive the jaw.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Speech {
    #[serde(default)]
    pub start: u32,
    #[serde(default)]
    pub wav: Option<String>,
    /// Optional Spanish transcript. Explicit viseme keys take precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    #[serde(default)]
    pub expression: bool,
    #[serde(default)]
    pub visemes: Vec<(u32, Viseme)>,
    /// Centre and half-width of the original mouth in face UV space.
    #[serde(default = "mouth")]
    pub mouth: [f32; 3],
}

fn mouth() -> [f32; 3] {
    [0.5, 0.70, 0.19]
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Viseme {
    Rest,
    M,
    A,
    E,
    I,
    O,
    U,
    F,
}

impl Speech {
    pub fn resolve(&mut self, actor: &str, fps: u32, end: u32) -> Result<()> {
        if let Some(text) = &self.text {
            ensure!(!text.trim().is_empty(), "{actor}: speech.text vacío");
            let available = end.saturating_sub(self.start);
            let default =
                (text.chars().count() as u64 * fps as u64 / 13).clamp(2, u32::MAX as u64) as u32;
            let frames = self.frames.unwrap_or(default.min(available));
            ensure!(
                frames >= 2 && frames <= available,
                "{actor}: duración del diálogo fuera del plan"
            );
            if self.visemes.is_empty() {
                self.visemes = spanish(text, frames);
            }
        }
        self.validate(actor)
    }

    pub fn validate(&self, actor: &str) -> Result<()> {
        let [x, y, r] = self.mouth;
        ensure!(
            (0.025..=0.35).contains(&r)
                && (r..=1.0 - r).contains(&x)
                && (r * 0.7..=1.0 - r * 0.7).contains(&y),
            "{actor}: speech.mouth fuera de la cara"
        );
        ensure!(
            self.wav.is_some() || !self.visemes.is_empty(),
            "{actor}: speech requiere wav o visemes"
        );
        if let Some(file) = &self.wav {
            ensure!(
                file.to_ascii_lowercase().ends_with(".wav")
                    && std::path::Path::new(file).components().all(|c| matches!(
                        c,
                        std::path::Component::Normal(_) | std::path::Component::CurDir
                    )),
                "{actor}: speech.wav debe ser una ruta WAV relativa al estudio"
            );
        }
        ensure!(
            self.visemes.windows(2).all(|p| p[0].0 < p[1].0),
            "{actor}: speech.visemes necesita fotogramas crecientes sin duplicados"
        );
        Ok(())
    }
}

/// Deterministic letter-to-mouth approximation for Spanish, timed by syllable weight.
/// The audio envelope can additionally attenuate the jaw through pauses.
pub fn spanish(text: &str, frames: u32) -> Vec<(u32, Viseme)> {
    use Viseme::*;
    let letters: Vec<char> = text
        .to_lowercase()
        .chars()
        .map(|c| match c {
            'á' => 'a',
            'é' => 'e',
            'í' => 'i',
            'ó' => 'o',
            'ú' => 'u',
            _ => c,
        })
        .collect();
    let mut shapes = Vec::new();
    for (i, &c) in letters.iter().enumerate() {
        let next = letters.get(i + 1).copied();
        let prev = i.checked_sub(1).and_then(|j| letters.get(j)).copied();
        let shape = match c {
            'h' | '¿' | '¡' => continue,
            'u' if matches!(prev, Some('q' | 'g')) && matches!(next, Some('e' | 'i')) => continue,
            'l' if prev == Some('l') => continue,
            'm' | 'p' | 'b' | 'v' => (M, 7),
            'f' => (F, 8),
            'a' => (A, 13),
            'e' => (E, 12),
            'i' | 'y' => (I, 11),
            'o' => (O, 13),
            'u' | 'ü' => (U, 12),
            '!' | '?' | '.' => (Rest, 24),
            ',' | ';' | ':' => (Rest, 16),
            c if c.is_whitespace() => (Rest, 4),
            'r' | 's' | 't' | 'z' | 'd' | 'n' | 'ñ' | 'l' => (I, 5),
            _ => (E, 5),
        };
        shapes.push(shape);
    }
    let total: u64 = shapes.iter().map(|s| s.1).sum::<u64>().max(1);
    let mut out = std::collections::BTreeMap::new();
    let mut elapsed = 0;
    for (v, w) in shapes {
        let at = (elapsed * frames.saturating_sub(1) as u64 / total) as u32;
        out.insert(at, v);
        elapsed += w;
    }
    out.insert(frames.saturating_sub(1), Rest);
    out.into_iter().collect()
}

#[test]
fn spanish_pairs_and_pauses() {
    use Viseme::*;
    let keys = spanish("¡Mamá! Qué pingüino.", 120);
    assert!(matches!(keys[0].1, M));
    assert_eq!(keys.iter().filter(|x| matches!(x.1, U)).count(), 1);
    assert!(keys.windows(2).all(|p| p[0].0 < p[1].0));
    assert!(matches!(keys.last(), Some((119, Rest))));
}

#[test]
fn cues_require_order_and_an_input() {
    for s in [
        r#"{}"#,
        r#"{"wav":"../file.wav"}"#,
        r#"{"visemes":[[3,"a"],[3,"u"]]}"#,
    ] {
        assert!(serde_json::from_str::<Speech>(s)
            .unwrap()
            .validate("a")
            .is_err());
    }
}
