//! One complete shot per job. Shot boundaries reset TAA. Coordinates are always global.
use super::*;
use anyhow::ensure;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};

#[derive(clap::Args)]
pub struct Jobs {
    /// Plan de la escena.
    pub plan: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Carpeta de fragmentos compartida entre equipos.
    #[arg(long)]
    jobs: Option<PathBuf>,
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    audio: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t=EncoderArg::Lossless)]
    encoder: EncoderArg,
    /// Número de equipo, empezando en 1. Ejemplo 1/3.
    #[arg(long)]
    worker: Option<String>,
    /// Verifica y une los planos ya terminados, sin iniciar la GPU.
    #[arg(long)]
    unir: bool,
    #[arg(long)]
    rapido: bool,
}

fn worker(s: &str) -> Result<(usize, usize)> {
    let (a, b) = s.split_once('/').context("Usa --worker 1/2")?;
    let (i, n): (usize, usize) = (a.parse()?, b.parse()?);
    ensure!(i > 0 && i <= n, "Equipo fuera de rango");
    Ok((i - 1, n))
}

fn digest(file: &Path) -> Result<String> {
    let mut f = std::fs::File::open(file)?;
    let mut state = DefaultHasher::new();
    let mut data = [0; 65536];
    loop {
        let n = f.read(&mut data)?;
        if n == 0 {
            break;
        }
        state.write(&data[..n]);
    }
    Ok(format!("{:016x}", state.finish()))
}

fn check(file: &Path, count: u32, w: u32, h: u32, fps: u32) -> Result<()> {
    let res = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate",
            "-of",
            "json",
        ])
        .arg(file)
        .output()?;
    ensure!(res.status.success(), "No se puede leer {}", file.display());
    let json: serde_json::Value = serde_json::from_slice(&res.stdout)?;
    let v = &json["streams"][0];
    ensure!(
        v["width"] == w
            && v["height"] == h
            && v["nb_frames"] == count.to_string()
            && v["r_frame_rate"] == format!("{fps}/1"),
        "Dimensiones, fps o número de fotogramas incorrectos en {}",
        file.display()
    );
    Ok(())
}

pub fn run(paths: &StudioPaths, opts: Jobs) -> Result<()> {
    ensure!(
        !(opts.unir && opts.worker.is_some()),
        "Elige --worker o --unir"
    );
    ensure!(
        opts.out
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("mp4")),
        "La entrega debe ser .mp4"
    );
    let (id, n) = worker(opts.worker.as_deref().unwrap_or("1/1"))?;
    let (ir, source) = compile_project(&opts.plan, &paths.episodes)?;
    let report = audit_scene_coherence(&ir);
    if let Some(err) = report.errors().next() {
        bail!("{} en f{}. {}", err.gate, err.frame, err.message);
    }
    let (w, h) = resolve_dimensions(opts.width, ir.portrait, false)?;
    let fps = ir.output_fps.unwrap_or(ir.fps);
    let rate = ir.render_window(None)?.rate;
    let enc = match VideoEncoder::from(opts.encoder) {
        VideoEncoder::Alpha | VideoEncoder::Graphics => {
            bail!("Las capas MOV se exportan con produce")
        }
        VideoEncoder::Auto => bail!("Usa un codificador fijo para todos los equipos"),
        v => v,
    };
    let signature = || -> Result<String> {
        let mut hash = DefaultHasher::new();
        xrust3d_edit::scene_cache::fingerprint(&opts.plan, Some(&paths.root), None, ir.portrait)?
            .0
            .hash(&mut hash);
        format!("{w}x{h}:{fps}:{enc:?}:{}:1", opts.rapido).hash(&mut hash);
        Ok(format!("{:016x}", hash.finish()))
    };
    let key = signature()?;
    let dir = opts
        .jobs
        .clone()
        .unwrap_or_else(|| opts.out.with_extension("jobs"))
        .join(&key);
    std::fs::create_dir_all(&dir)?;
    let mut engine = None;
    let mut list = String::new();
    let mut rendered = 0;
    for (i, s) in ir.shots.iter().enumerate() {
        let count = (s.end - s.start) * rate;
        let name = format!("{i:05}-{}-{}", s.start, s.end);
        let path = dir.join(format!("{name}.mp4"));
        let stamp = dir.join(format!("{name}.ok"));
        list.push_str(&format!("file '{name}.mp4'\n"));
        if i % n != id {
            continue;
        }
        let current = path.is_file()
            && std::fs::read_to_string(&stamp).ok().is_some_and(|sig| {
                digest(&path).is_ok_and(|d| d == sig) && check(&path, count, w, h, fps).is_ok()
            });
        if current {
            println!("[OK] Reutilizado {}", s.name);
            continue;
        }
        ensure!(
            !opts.unir,
            "Falta o está dañado el plano {}. Vuelve a ejecutar el lote.",
            s.name
        );
        if engine.is_none() {
            engine = Some(Render3dEngine::with_compiler(
                paths,
                w,
                h,
                opts.rapido,
                enc,
            )?);
        }
        let eng = engine.as_mut().unwrap();
        eng.only = Some([s.start, s.end]);
        eng.stream_render_and_compose(
            &ir,
            &dir.join(&name),
            &source,
            None,
            &path,
            enc,
            true,
            true,
        )?;
        check(&path, count, w, h, fps)?;
        let tmp = stamp.with_extension("writing");
        std::fs::write(&tmp, digest(&path)?)?;
        std::fs::rename(tmp, stamp)?;
        rendered += 1;
    }
    drop(engine);
    ensure!(
        signature()? == key,
        "El proyecto cambió durante el render. Ejecuta el lote actualizado."
    );
    println!("[OK] {rendered} planos nuevos en {}", dir.display());
    if opts.worker.is_some() {
        return Ok(());
    }
    let index = dir.join("lista.txt");
    std::fs::File::create(&index)?.write_all(list.as_bytes())?;
    if let Some(p) = opts.out.parent() {
        std::fs::create_dir_all(p)?;
    }
    let draft = opts.out.with_extension("joining.mp4");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y", "-f", "concat", "-safe", "1", "-i"])
        .arg(index);
    let audio = opts
        .audio
        .clone()
        .unwrap_or_else(|| paths.mix_wav(&ir.source));
    if opts.audio.is_some() || audio.is_file() {
        ensure!(audio.is_file(), "Falta {}", audio.display());
        cmd.arg("-i").arg(&audio).args([
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-af",
            &format!("atrim=duration={:.9}", ir.end as f64 / ir.fps as f64),
        ]);
    }
    ensure!(
        cmd.args(["-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart"])
            .arg(&draft)
            .status()?
            .success(),
        "No se pudo unir el lote"
    );
    check(&draft, ir.end * rate, w, h, fps)?;
    std::fs::rename(draft, &opts.out)?;
    println!(
        "[OK] {} fotogramas en {}",
        ir.end * rate,
        opts.out.display()
    );
    Ok(())
}

#[test]
fn assignments_are_disjoint() {
    assert_eq!(worker("2/3").unwrap(), (1, 3));
    for bad in ["0/2", "3/2", "1/0", "1"] {
        assert!(worker(bad).is_err());
    }
}
