//! Hand-drawn 2D inside the 3D world: crayon drawings that draw themselves (`"kind": "drawing"`) and
//! whole shots seen as paper, comic, pixels… (`"style"` of a shot).

use crate::motion::{check_hex, resolve_track, Track};
use crate::time::{FrameRef, TimeResolver};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Hand that draws it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hand {
    /// Omitted hand follows the plan's finish.
    #[default]
    Auto,
    /// Constant strokes, original fill, no procedural texture.
    Clean,
    /// Wax over paper: grain, hatching and a line that trembles.
    Crayon,
    /// Brush line that swells and thins, flat colour and one hard shadow. Still.
    Anime,
}

fn automatic(h: &Hand) -> bool {
    *h == Hand::Auto
}

/// A drawing, a cartoon of several drawings or handwriting.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct Drawing<F> {
    /// What it shows from each moment on: a stock name, an SVG file of the studio or `<svg …>` itself.
    #[serde(default = "Vec::new")]
    pub shows: Vec<(F, String)>,
    /// Shortcut for a single drawing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show: Option<String>,
    /// Drawings that take turns, like a flip book.
    #[serde(default)]
    pub cycle: Vec<String>,
    /// Frames each drawing of `cycle` stays.
    #[serde(default = "every")]
    pub every: u32,
    /// Handwriting, instead of a drawing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Metres from top to bottom; of one line when it is text.
    #[serde(default = "one")]
    pub height: f64,
    #[serde(default, skip_serializing_if = "automatic")]
    pub hand: Hand,
    /// Colour of whatever the drawing leaves to you (`currentColor`) and of the text.
    #[serde(default = "color")]
    pub color: String,
    /// Share already drawn: 0 to 1 draws it stroke by stroke, 1 to 0 rubs it out.
    #[serde(default)]
    pub reveal: Track<F>,
    /// How much the line trembles.
    #[serde(default = "one")]
    pub boil: f64,
    /// Brightness of the paint: 1 = as on paper.
    #[serde(default = "one")]
    pub light: f64,
    /// Turns to the camera, like a cut-out.
    #[serde(default)]
    pub billboard: bool,
    /// Width of the white paper left around it, as a share of the height (0 = painted on the wall).
    #[serde(default)]
    pub paper: f64,
    /// SVG of every drawing named above, found while the plan is read.
    #[serde(default, skip_deserializing)]
    pub cards: Vec<(String, String)>,
}

fn one() -> f64 {
    1.0
}
fn every() -> u32 {
    4
}
fn color() -> String {
    "e8463c".into()
}

/// Drawings every studio has.
pub const STOCK: &[(&str, &str)] = &[
    ("ojo", include_str!("../dibujos/ojo.svg")),
    ("ojo_cerrado", include_str!("../dibujos/ojo_cerrado.svg")),
    ("corazon", include_str!("../dibujos/corazon.svg")),
    ("corazon_roto", include_str!("../dibujos/corazon_roto.svg")),
    ("estrella", include_str!("../dibujos/estrella.svg")),
    ("flecha", include_str!("../dibujos/flecha.svg")),
    ("circulo", include_str!("../dibujos/circulo.svg")),
    ("tachon", include_str!("../dibujos/tachon.svg")),
    ("corona", include_str!("../dibujos/corona.svg")),
    ("calavera", include_str!("../dibujos/calavera.svg")),
    ("movil", include_str!("../dibujos/movil.svg")),
    ("reloj", include_str!("../dibujos/reloj.svg")),
    ("casa", include_str!("../dibujos/casa.svg")),
    ("sol", include_str!("../dibujos/sol.svg")),
    ("nube", include_str!("../dibujos/nube.svg")),
    ("rayo", include_str!("../dibujos/rayo.svg")),
    ("monstruo", include_str!("../dibujos/monstruo.svg")),
    ("monstruo_boca", include_str!("../dibujos/monstruo_boca.svg")),
    ("monigote", include_str!("../dibujos/monigote.svg")),
    ("monigote_corre1", include_str!("../dibujos/monigote_corre1.svg")),
    ("monigote_corre2", include_str!("../dibujos/monigote_corre2.svg")),
    ("monigote_salta", include_str!("../dibujos/monigote_salta.svg")),
];

fn read(name: &str, folders: &[&Path], who: &str) -> Result<String> {
    if name.trim_start().starts_with("<svg") {
        return Ok(name.to_string());
    }
    if let Some((_, svg)) = STOCK.iter().find(|(n, _)| *n == name) {
        return Ok(svg.to_string());
    }
    let safe = !name.contains("..") && !Path::new(name).is_absolute() && !name.contains(':');
    let file = safe.then(|| {
        let tries = [name.to_string(), format!("assets/dibujos/{name}.svg")];
        folders.iter().flat_map(|f| tries.iter().map(move |t| f.join(t))).find(|p| p.is_file() && p.extension().is_some_and(|e| e == "svg"))
    });
    match file.flatten() {
        Some(p) => std::fs::read_to_string(&p).with_context(|| format!("No se pudo leer {}", p.display())),
        None => {
            let names: Vec<&str> = STOCK.iter().map(|s| s.0).collect();
            bail!("Dibujo '{who}': no existe '{name}'. Usa un .svg del estudio (assets/dibujos/) o uno de: {}", names.join(", "))
        }
    }
}

impl Drawing<FrameRef> {
    /// `folders`: where the SVG files may be.
    pub fn resolve(&self, r: &TimeResolver, folders: &[&Path], who: &str) -> Result<Drawing<u32>> {
        check_hex(&self.color, who)?;
        let sources = [!self.shows.is_empty(), self.show.is_some(), !self.cycle.is_empty(), self.text.is_some()];
        if sources.iter().filter(|x| **x).count() != 1 {
            bail!("Dibujo '{who}': usa uno solo de `show`, `shows`, `cycle` o `text`");
        }
        if self.text.as_ref().is_some_and(|t| t.trim().is_empty()) {
            bail!("Dibujo '{who}': `text` está vacío");
        }
        if !(self.height > 0.0) || self.every == 0 || !(0.0..=4.0).contains(&self.boil) || !(0.0..=2.0).contains(&self.light) || !(0.0..=0.3).contains(&self.paper) {
            bail!("Dibujo '{who}': height > 0, every desde 1, boil de 0 a 4, light de 0 a 2 y paper de 0 a 0.3");
        }
        if self.reveal.iter().any(|(_, v)| !(0.0..=1.0).contains(v)) {
            bail!("Dibujo '{who}': `reveal` va de 0 a 1");
        }
        let mut shows = self.shows.iter().map(|(f, s)| Ok((r.resolve(f)?.max(0) as u32, s.clone()))).collect::<Result<Vec<_>>>()?;
        shows.extend(self.show.iter().map(|s| (0, s.clone())));
        shows.sort_by_key(|(f, _)| *f);
        let mut cards: Vec<(String, String)> = Vec::new();
        for name in shows.iter().map(|(_, s)| s).chain(&self.cycle) {
            if !cards.iter().any(|(n, _)| n == name) {
                cards.push((name.clone(), read(name, folders, who)?.replace("currentColor", &format!("#{}", self.color.trim_start_matches('#')))));
            }
        }
        Ok(Drawing {
            shows,
            show: None,
            cycle: self.cycle.clone(),
            every: self.every,
            text: self.text.clone(),
            height: self.height,
            hand: self.hand,
            color: self.color.clone(),
            reveal: resolve_track(r, &self.reveal)?,
            boil: self.boil,
            light: self.light,
            billboard: self.billboard,
            paper: self.paper,
            cards,
        })
    }
}

impl Drawing<u32> {
    /// Card on view at a frame.
    pub fn card(&self, frame: f32) -> usize {
        let name = if self.cycle.is_empty() {
            self.shows.iter().rev().find(|(f, _)| *f as f32 <= frame).or(self.shows.first()).map(|(_, s)| s)
        } else {
            self.cycle.get((frame.max(0.0) as usize / self.every as usize) % self.cycle.len())
        };
        name.and_then(|n| self.cards.iter().position(|(c, _)| c == n)).unwrap_or(0)
    }
}

/// How a whole shot is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Look {
    /// Crayon on a notebook page.
    Papel,
    /// Flat colours, thick ink and printed dots.
    Comic,
    /// A console with big pixels.
    Pixel,
    /// Security camera or old screen.
    Pantalla,
    /// White lines on a blueprint.
    Plano,
    /// Black ink on white with one colour left.
    Tinta,
    /// Glowing outlines in the dark.
    Neon,
    /// Neutral black and white, using linear luminance.
    Plata,
    /// A two-tone print in blue and amber.
    Duotono,
}

/// How the look comes in while its `amount` grows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wipe {
    /// Crayon strokes that cover the picture.
    #[default]
    Trazos,
    /// A torn edge that crosses the picture.
    Barrido,
    /// A circle that opens from the centre.
    Circulo,
    Fundido,
}

/// Who is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum On {
    #[default]
    Todo,
    /// Everything but the characters.
    Mundo,
    /// Only the characters.
    Personajes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: Deserialize<'de>"))]
pub struct ShotStyle<F> {
    pub kind: Look,
    /// From 0 (3D) to 1 (drawn). Empty: drawn all along.
    #[serde(default)]
    pub amount: Track<F>,
    #[serde(default)]
    pub wipe: Wipe,
    #[serde(default)]
    pub on: On,
}

impl ShotStyle<FrameRef> {
    pub fn resolve(&self, r: &TimeResolver, who: &str) -> Result<ShotStyle<u32>> {
        if self.amount.iter().any(|(_, v)| !(0.0..=1.0).contains(v)) {
            bail!("Plano '{who}': `amount` de `style` va de 0 a 1");
        }
        Ok(ShotStyle { kind: self.kind, amount: resolve_track(r, &self.amount)?, wipe: self.wipe, on: self.on })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drawing(v: serde_json::Value) -> Result<Drawing<u32>> {
        let d: Drawing<FrameRef> = serde_json::from_value(v)?;
        d.resolve(&TimeResolver::new(&[], &[]), &[], "x")
    }

    #[test]
    fn a_flip_book_takes_turns() {
        let d = drawing(serde_json::json!({"cycle": ["monigote_corre1", "monigote_corre2"], "every": 3})).unwrap();
        assert_eq!([0.0, 2.9, 3.0, 5.0, 6.0].map(|f| d.card(f)), [0, 0, 1, 1, 0]);
        let d = drawing(serde_json::json!({"shows": [[10, "ojo_cerrado"], [0, "ojo"]], "color": "00ff00"})).unwrap();
        assert_eq!([d.card(0.0), d.card(9.0), d.card(10.0)], [0, 0, 1]);
        assert!(d.cards.iter().all(|c| !c.1.contains("currentColor")));
    }

    #[test]
    fn mistakes_are_told() {
        for bad in [
            serde_json::json!({"show": "no_existe"}),
            serde_json::json!({"show": "../../secreto.svg"}),
            serde_json::json!({"show": "ojo", "text": "hola"}),
            serde_json::json!({"show": "ojo", "reveal": [[0, 2]]}),
            serde_json::json!({}),
        ] {
            assert!(drawing(bad.clone()).is_err(), "{bad}");
        }
    }
}
