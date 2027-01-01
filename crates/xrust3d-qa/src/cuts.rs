//! Classify abrupt changes against local motion, without editing the video.
use anyhow::{ensure, Context, Result};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Default)]
pub(crate) struct Events {
    pub cuts: Vec<f64>,
    pub flashes: Vec<f64>,
}

#[derive(Default, Clone, Copy)]
struct Change {
    mean: f64,
    coverage: f64,
}

fn difference(a: &[u8], b: &[u8]) -> Change {
    let (mut sum, mut changed) = (0u64, 0usize);
    for (x, y) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let d = u64::from(x[0].abs_diff(y[0]))
            + u64::from(x[1].abs_diff(y[1]))
            + u64::from(x[2].abs_diff(y[2]));
        sum += d;
        changed += usize::from(d >= 36);
    }
    Change {
        mean: sum as f64 / a.len() as f64,
        coverage: (changed * 3) as f64 / a.len() as f64,
    }
}

fn scan(mut stream: impl Read, bytes: usize, fps: f64) -> Result<Events> {
    let mut result = Events::default();
    let mut older = vec![0; bytes];
    let mut prev = vec![0; bytes];
    let mut cur = vec![0; bytes];
    let mut changes = Vec::<Change>::new();
    let mut i = 0;
    while stream.read(&mut cur[..1])? > 0 {
        stream
            .read_exact(&mut cur[1..])
            .context("Fotograma de QA incompleto")?;
        if i >= 1 {
            let d = difference(&prev, &cur);
            if i >= 2
                && d.mean > 15.0
                && changes[i - 2].mean > 15.0
                && difference(&older, &cur).mean < 0.25 * d.mean.min(changes[i - 2].mean)
            {
                result.flashes.push((i - 1) as f64 / fps);
            }
            changes.push(d);
        }
        std::mem::swap(&mut older, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
        i += 1;
    }
    ensure!(i > 0, "Sin fotogramas para evaluar los cortes");
    let mut flash = 0;
    let mut candidates: Vec<(f64, f64)> = Vec::new();
    let radius = (fps * 0.12).ceil().max(2.0) as usize;
    for (i, d) in changes.iter().enumerate() {
        if d.mean < 8.0 || d.coverage < 0.14 {
            continue;
        }
        let t = (i + 1) as f64 / fps;
        while flash < result.flashes.len() && result.flashes[flash] < t - 1.1 / fps {
            flash += 1;
        }
        if result
            .flashes
            .get(flash)
            .is_some_and(|&f| f <= t + 0.1 / fps)
        {
            continue;
        }
        let mut neighbors: Vec<_> = (i.saturating_sub(radius)..(i + 1 + radius).min(changes.len()))
            .filter(|&j| j != i)
            .map(|j| changes[j].mean)
            .collect();
        neighbors.sort_unstable_by(f64::total_cmp);
        let typical = neighbors
            .get(neighbors.len() / 2)
            .copied()
            .unwrap_or_default();
        let adjacent = [i.checked_sub(1), Some(i + 1)]
            .into_iter()
            .flatten()
            .filter_map(|j| changes.get(j))
            .map(|d| d.mean)
            .fold(0.0, f64::max);
        if d.mean < 6.0 + 2.4 * typical || d.mean < 1.45 * adjacent {
            continue;
        }
        if let Some(last) = candidates.last_mut().filter(|last| t - last.0 < 0.12) {
            if d.mean > last.1 {
                *last = (t, d.mean);
            }
        } else {
            candidates.push((t, d.mean));
        }
    }
    result.cuts = candidates.into_iter().map(|(t, _)| t).collect();
    Ok(result)
}

pub(crate) fn analyze(path: &Path, rate: &str, portrait: bool) -> Result<Events> {
    let fps = rate
        .split_once('/')
        .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?))
        .filter(|n| n.is_finite() && *n > 0.0)
        .unwrap_or(30.0)
        .min(120.0);
    let (w, h) = if portrait { (54, 96) } else { (96, 54) };
    // Small RGB frames retain isoluminant cuts. Exclude the bottom caption band.
    let mut proc = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(path)
        .args([
            "-an",
            "-vf",
            &format!(
                "fps={fps:.9},scale={w}:{h},format=rgb24,crop={w}:{}:0:0",
                h * 4 / 5
            ),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context("No se pudo analizar el ritmo")?;
    let result = scan(proc.stdout.take().unwrap(), w * (h * 4 / 5) * 3, fps);
    ensure!(
        proc.wait()?.success(),
        "Error al decodificar los cortes de {}",
        path.display()
    );
    result
}

#[test]
fn distinguishes_low_contrast_cuts_motion_and_a_one_frame_flash() {
    let mut frames = vec![];
    for i in 0..60 {
        let level = if i == 12 {
            255
        } else {
            40 + i + if i >= 30 { 18 } else { 0 }
        };
        frames.extend([level; 12]);
    }
    let report = scan(frames.as_slice(), 12, 30.0).unwrap();
    assert_eq!(report.cuts, [1.0]);
    assert_eq!(report.flashes, [0.4]);
    assert!(scan(&frames[..frames.len() - 1], 12, 30.0).is_err());
}

#[test]
fn ignores_a_small_graphic_and_sustained_fast_motion() {
    let mut frames = vec![];
    for i in 0..40 {
        frames.extend([if i >= 10 { 255 } else { 0 }; 3]);
        frames.extend([if i < 20 { i * 10 } else { (40 - i) * 10 }; 57]);
    }
    assert!(scan(frames.as_slice(), 60, 30.0).unwrap().cuts.is_empty());
}
