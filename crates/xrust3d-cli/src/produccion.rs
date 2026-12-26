//! Preparación local de un episodio. FFmpeg decodifica los clips y aplica los filtros.
//! La cronología, las pausas, la validación y la selección de medios se resuelven aquí.
use anyhow::{bail, ensure, Context, Result};
use xrust3d_core::paths::read_text_utf8_bom;
use xrust3d_core::plan::compile_plan_spec;
use xrust3d_core::{
    audit_scene_coherence, compile_track, load_words, prepare_words, PlanSpec, StudioPaths,
};
use xrust3d_qa::audit_audio_subtitle_sync;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

const HZ: usize = 48_000;
const BLOCK: usize = 6; // PCM estéreo de 24 bits.

#[derive(Deserialize)]
struct Proyecto {
    takes: Vec<(String, f64)>,
    lead: f64,
    tempo: f64,
    tail_frames: u32,
    music: String,
    music_start: f64,
    ambience: String,
    rain_start: f64,
    rain_duration: f64,
    cues: Vec<(u32, String, f64, f64)>,
}

#[derive(Deserialize)]
struct Toma {
    id: String,
    words: Vec<Marca>,
}

#[derive(Deserialize)]
struct Marca {
    word: String,
    start: f64,
    end: f64,
}

fn leer<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_str(&read_text_utf8_bom(path)?)
        .with_context(|| format!("Datos inválidos en {}", path.display()))
}

fn escribir(path: &Path, data: &impl serde::Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(data)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn ffmpeg() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-xerror", "-y"]);
    cmd
}

fn ejecutar(cmd: &mut Command) -> Result<()> {
    let status = cmd.status().context("No se pudo ejecutar FFmpeg")?;
    ensure!(status.success(), "FFmpeg terminó con {status}");
    Ok(())
}

fn pausa(buf: &mut Vec<u8>, seg: f64) -> Result<()> {
    ensure!(
        (0.0..=600.0).contains(&seg),
        "Pausa inválida de {seg} segundos"
    );
    let muestras = (seg * HZ as f64).round() as usize;
    buf.resize(buf.len() + muestras * BLOCK, 0);
    Ok(())
}

fn redondear(t: f64, factor: f64) -> f64 {
    (t * factor).round_ties_even() / factor
}

fn cuadro(t: f64, fps: u32) -> u32 {
    (t * fps as f64).round_ties_even() as u32
}

fn palabra(texto: &str, s: f64, e: f64, fps: u32) -> Value {
    let f = cuadro(s, fps);
    json!({"word": texto, "start":redondear(s, 10000.), "end":redondear(e, 10000.),
           "startFrame":f, "endFrame":cuadro(e, fps).max(f + 1)})
}

fn duracion(path: &Path) -> Result<f64> {
    let wav = hound::WavReader::open(path)?;
    Ok(f64::from(wav.duration()) / f64::from(wav.spec().sample_rate))
}

fn locucion(src: &Path, dir: &Path, p: &Proyecto, fps: u32) -> Result<u32> {
    ensure!(
        !p.takes.is_empty() && (0.5..=2.0).contains(&p.tempo),
        "Revisa las tomas y el tempo"
    );
    let mut audio = Vec::new();
    pausa(&mut audio, p.lead)?;
    let mut marcas = Vec::new();
    let mut rapido = Vec::new();
    let mut tramos = Vec::new();
    let segundos = |bytes: usize| bytes as f64 / (BLOCK * HZ) as f64;
    for (nombre, espera) in &p.takes {
        let toma: Toma = leer(&src.join(format!("{nombre}.json")))?;
        ensure!(
            &toma.id == nombre && !toma.words.is_empty(),
            "Toma sin alinear: {nombre}"
        );
        let clip = src.join(format!("{nombre}.mp3"));
        let pcm = ffmpeg().arg("-i").arg(&clip)
            .args(["-af","highpass=f=85,acompressor=threshold=-18dB:ratio=2.6:attack=8:release=110:makeup=2,aresample=48000",
                "-ac","2","-f","s24le","pipe:1"]).output()?;
        ensure!(
            pcm.status.success() && !pcm.stdout.is_empty() && pcm.stdout.len() % BLOCK == 0,
            "No se pudo leer {}: {}",
            clip.display(),
            String::from_utf8_lossy(&pcm.stderr)
        );
        let inicio = segundos(audio.len());
        audio.extend_from_slice(&pcm.stdout);
        let fin = segundos(audio.len());
        let mut anterior = -1.;
        for w in toma.words {
            ensure!(
                w.start >= 0.
                    && w.start > anterior
                    && w.end > w.start
                    // El último subtítulo puede continuar dentro de la pausa de su toma.
                    && w.start < fin - inicio
                    && w.end <= fin - inicio + espera + 1. / HZ as f64,
                "Tiempo incorrecto en {nombre} para «{}»",
                w.word
            );
            anterior = w.start;
            let (s, e) = (inicio + w.start, inicio + w.end);
            marcas.push(palabra(&w.word, s, e, fps));
            // Anclar las palabras a la misma precisión de 0,1 ms del guion original.
            rapido.push(palabra(
                &w.word,
                redondear(s, 10000.) / p.tempo,
                redondear(e, 10000.) / p.tempo,
                fps,
            ));
        }
        tramos.push(
            json!({"id":nombre,"startSec":redondear(inicio,1000.), "endSec":redondear(fin,1000.),
            "startFrame":cuadro(inicio,fps), "endFrame":cuadro(fin,fps)}),
        );
        pausa(&mut audio, *espera)?;
    }
    let raw = dir.join("locucion.wav");
    let edit = dir.join("locucion_editada.wav");
    let mut child = ffmpeg()
        .args([
            "-f",
            "s24le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "pcm_s24le",
        ])
        .arg(&raw)
        .stdin(Stdio::piped())
        .spawn()?;
    let escrito = child
        .stdin
        .take()
        .context("Falta la entrada de FFmpeg")?
        .write_all(&audio);
    let status = child.wait()?;
    escrito?;
    ensure!(status.success(), "Error al unir las tomas");
    ejecutar(
        ffmpeg()
            .arg("-i")
            .arg(&raw)
            .args([
                "-af",
                &format!("atempo={},aresample=48000", p.tempo),
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
            ])
            .arg(&edit),
    )?;

    let total = cuadro(duracion(&edit)?, fps) + p.tail_frames;
    let base = segundos(audio.len());
    escribir(
        &dir.join("words_raw_100.json"),
        &json!({"fps":fps,"durationSec":redondear(base,10000.),
        "totalFrames":cuadro(base,fps),"words":marcas}),
    )?;
    escribir(
        &dir.join("takes_timing.json"),
        &json!({"durationSec":redondear(base,10000.),
        "totalFrames":cuadro(base,fps),"takes":tramos}),
    )?;
    escribir(
        &dir.join("words.json"),
        &json!({"fps":fps,"durationSec":redondear(total as f64/fps as f64,10000.),
        "totalFrames":total,"words":rapido}),
    )?;
    Ok(total)
}

fn mezclar(paths: &StudioPaths, dir: &Path, p: &Proyecto, total: u32, fps: u32) -> Result<()> {
    let dur = total as f64 / fps as f64;
    let sfx = paths.audio_assets.join("sfx");
    let mut cmd = ffmpeg();
    let temporal = dir.join("mezcla.tmp.wav");
    cmd.arg("-i")
        .arg(dir.join("locucion_editada.wav"))
        .arg("-i")
        .arg(paths.audio_assets.join("music").join(&p.music))
        .args(["-stream_loop", "-1", "-i"])
        .arg(sfx.join(&p.ambience));
    let formato = "aresample=48000,aformat=channel_layouts=stereo";
    // Los filtros pueden desplazar el PTS. Ajustar la salida por muestras reales.
    let muestras = (dur * HZ as f64).round() as u64;
    let largo = format!("asetpts=N/SR/TB,apad=whole_len={muestras},atrim=end_sample={muestras}");
    let ms = |s: f64| (1000. * s).round() as u64;
    let mut filtros = vec![
        format!("[0:a]{formato},{largo},asplit=2[voz][guia]"),
        format!(
            "[1:a]{formato},atrim=start={}:duration={dur:.8},asetpts=PTS-STARTPTS,\
            afade=t=in:st=0:d=1.2,afade=t=out:st={}:d=2.2,\
            volume='if(between(t,116.8,119.6),0.12,if(gt(t,122.0),0.27,0.22))':eval=frame[musica]",
            p.music_start,
            (dur - 2.2).max(0.)
        ),
        "[musica][guia]sidechaincompress=threshold=0.03:ratio=2.8:attack=25:release=340[fondo]"
            .to_string(),
        format!(
            "[2:a]{formato},atrim=0:{},highpass=f=450,lowpass=f=3200,\
            afade=t=in:st=0:d=1.4,afade=t=out:st={}:d=1.8,volume=0.14,adelay={}:all=1[lluvia]",
            p.rain_duration,
            (p.rain_duration - 1.8).max(0.),
            ms(p.rain_start)
        ),
    ];
    let mut canales = String::from("[voz][fondo][lluvia]");
    for (i, (f, nombre, vol, len)) in p.cues.iter().enumerate() {
        let clip = sfx.join(nombre);
        ensure!(
            clip.is_file() && *f < total && *vol >= 0. && *len > 0.,
            "Revisa efecto {nombre} en f{f}"
        );
        cmd.arg("-i").arg(clip);
        filtros.push(format!(
            "[{}:a]{formato},atrim=0:{len},afade=t=out:st={}:d=0.14,\
            volume={vol},adelay={}:all=1[fx{i}]",
            i + 3,
            (len - 0.14).max(0.),
            ms(*f as f64 / fps as f64)
        ));
        canales.push_str(&format!("[fx{i}]"));
    }
    filtros.push(format!("{canales}amix=inputs={}:duration=first:normalize=0,\
        loudnorm=I=-14.5:TP=-1.0:LRA=7.0:linear=false,alimiter=limit=0.89:attack=3:release=50:latency=1,\
        aresample=48000,{largo}[salida]",p.cues.len()+3));
    ejecutar(
        cmd.args([
            "-filter_complex",
            &filtros.join(";"),
            "-map",
            "[salida]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
        ])
        .arg(&temporal),
    )?;
    let medida = duracion(&temporal)?;
    ensure!(
        (medida - dur).abs() <= 1. / HZ as f64,
        "Duración de mezcla incorrecta, {medida} s para un plan de {dur} s"
    );
    fs::rename(temporal, dir.join("mezcla.wav"))?;
    println!(
        "[OK] Mezcla local de {dur:.3} s con {} efectos",
        p.cues.len()
    );
    Ok(())
}

pub fn preparar(paths: &StudioPaths, episodio: &str, remix: bool, aplicar: bool) -> Result<()> {
    let src = paths.episode_source(episodio);
    let p: Proyecto = leer(&src.join("produccion.json"))?;
    let spec: PlanSpec = serde_json::from_value(xrust3d_core::presets::read_plan(&src.join("plan.json"))?).context("Plan inválido")?;
    ensure!(
        spec.fps > 0 && spec.source == episodio,
        "Revisa fps y source en plan.json"
    );
    let dir = paths.episode_work(episodio).join("preparado");
    fs::create_dir_all(&dir)?;
    let total = locucion(&src, &dir, &p, spec.fps)?;
    let raw = load_words(&dir)?;
    let ir = compile_plan_spec(&spec, episodio, &raw)?;
    ensure!(
        total == ir.end,
        "El audio preparado tiene {total} cuadros y el plan tiene {}",
        ir.end
    );
    let words = prepare_words(&raw, total, None)?;
    ensure!(words.len() == raw.len(), "Hay palabras fuera del plan");
    for w in &raw {
        ensure!(
            w.end_frame <= i64::from(total),
            "La palabra «{}» excede el vídeo",
            w.word
        );
    }
    let informe = audit_scene_coherence(&ir);
    if informe.has_errors() {
        for error in informe.errors() {
            eprintln!("f{}: {}", error.frame, error.message);
        }
        bail!("Corrige la escena en plan.json");
    }
    let cortes: Vec<_> = ir
        .shots
        .iter()
        .map(|s| xrust3d_core::ShotCut {
            name: s.name.clone(),
            start: s.start,
            end: s.end,
        })
        .collect();
    escribir(&dir.join("cuts.json"), &cortes)?;
    let canvas = if ir.portrait {
        [1080, 1920]
    } else {
        [1920, 1080]
    };
    compile_track(&src, &dir, total, &words, Some(canvas))?;
    let sync = audit_audio_subtitle_sync(&dir.join("locucion_editada.wav"), &words, ir.fps)?;
    ensure!(
        sync.passed,
        "Solo {:.1}% de las palabras coinciden con la voz",
        sync.voiced_words_pct
    );
    escribir(&dir.join("scene_ir.json"), &ir)?;
    println!(
        "[OK] {} tomas, {} palabras ({:.1}% con voz), {} planos, {total} cuadros",
        p.takes.len(),
        words.len(),
        sync.voiced_words_pct,
        ir.shots.len()
    );
    if remix {
        mezclar(paths, &dir, &p, total, ir.fps)?;
    }
    if aplicar {
        let datos: Value = leer(&dir.join("words.json"))?;
        escribir(&src.join("words.json"), &datos)?;
        println!("[OK] Actualizado words.json del episodio");
    }
    println!("[OK] Archivos preparados en {}", dir.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pausa_exacta_a_48_khz() {
        let mut b = Vec::new();
        pausa(&mut b, 0.25).unwrap();
        assert_eq!(b.len(), 12000 * BLOCK);
        assert!(pausa(&mut b, -1.).is_err());
    }
    #[test]
    fn duracion_minima_y_empates() {
        let w = palabra("luz", 0.25, 0.251, 30);
        assert_eq!(w["startFrame"], 8);
        assert_eq!(w["endFrame"], 9);
        assert_eq!(cuadro(0.75, 30), 22);
    }
}
