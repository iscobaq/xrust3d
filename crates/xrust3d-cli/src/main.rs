mod direccion;
mod lotes;
mod edit_cmd;
mod camera_edit;
mod validation;
mod doctor;
mod mcp;
mod vivo;
mod produccion;
mod ropero;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use xrust3d_audio::render_audio_plan;
use xrust3d_blender::{find_blender, run_blender_render, BlenderRenderConfig, RenderFrames};
use xrust3d_core::paths::read_text_utf8_bom;
use xrust3d_core::{
    audit_overlay_face_clearance, audit_scene_coherence, compile_plan, compile_project, compile_track, load_words,
    prepare_words, AnchorTrackFile, CompiledTrack, ShotCut, StudioPaths, WordTiming,
};
use xrust3d_qa::{
    audit_audio_subtitle_sync, audit_video, make_contact_sheet, make_split_compare, QaThresholds,
};
use xrust3d_render2d::{ComposeConfig, Compositor, VideoEncoder};
use xrust3d_render3d::Render3dEngine;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum BackendArg {
    /// Motor 3D 100% Rust en GPU (wgpu Vulkan/DX12, cero Python, cero Blender)
    Rust,
    /// Puente legacy Blender 5.3 Cycles
    Blender,
}

#[derive(Parser)]
#[command(
    name = "xrust3d",
    version,
    about = "xrust3d — All-in-one GPU 3D, 2D vector, audio, and 60 fps video production engine in pure Rust"
)]
struct Cli {
    /// Explicit studio workspace root directory (auto-detected if omitted)
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    /// Omite filtros, estilos de plano y ajustes de color, también en escenas y montajes antiguos.
    #[arg(long, global = true)]
    limpio: bool,

    /// Acabado de escena. Original conserva materiales GLB. Master activa 10 bits en Auto.
    #[arg(long, global = true, value_parser = ["original", "clean", "cinema", "master", "isco"])]
    perfil: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum EncoderArg {
    /// Prueba NVENC y usa x264 si no se puede inicializar.
    Auto,
    Nvenc,
    X264,
    /// RGB 4:4:4 sin perdida de video para master (libx264rgb).
    Lossless,
    /// H.264 4:4:4 de 10 bits para edición.
    Master10,
    /// MOV con el cielo transparente (produce).
    Alpha,
    /// MOV de gráficos y subtítulos aislados (produce).
    Graphics,
}

impl From<EncoderArg> for VideoEncoder {
    fn from(value: EncoderArg) -> Self {
        match value {
            EncoderArg::Auto if std::env::var("XRUST3D_PROFILE").as_deref()==Ok("master") => VideoEncoder::Master10,
            EncoderArg::Auto => VideoEncoder::Auto,
            EncoderArg::Alpha => VideoEncoder::Alpha,
            EncoderArg::Graphics => VideoEncoder::Graphics,
            EncoderArg::Nvenc => VideoEncoder::Nvenc,
            EncoderArg::X264 => VideoEncoder::X264,
            EncoderArg::Lossless => VideoEncoder::Lossless,
            EncoderArg::Master10 => VideoEncoder::Master10,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Renderiza por plano, reanuda y reparte la producción entre equipos.
    Lotes(lotes::Jobs),
    /// Ropero Roblox: instala camisas/pantalones/accesorios (.png/.glb/.obj/.mesh/.rbxmx/.rbxm) y crea repartos por lotes.
    Ropero(ropero::Cmd),
    /// Crea un plan desde acciones en español o ajusta el encuadre de una escena.
    Dirigir(direccion::Options),
    /// Muestra información de GPU y los 8 subsistemas cinematográficos V38 activos de xRust3D
    Info,

    /// Comprueba la GPU, FFmpeg, FFprobe y los codificadores con una imagen real.
    Doctor {
        #[arg(long)]
        json: bool,
    },

    /// Lista los efectos listos para usar en un plan (fuego, trueno, lluvia…) o explica uno
    Presets {
        /// Nombre del efecto. Sin él, los lista todos.
        nombre: Option<String>,
    },
    /// Inicia el servidor MCP nativo (JSON-RPC 2.0 sobre stdio) para usar xRust3D desde asistentes IA
    Mcp,

    /// Inspecciona videos/imágenes (resolución, FPS, silencios de voz y hojas de contacto JPEG para IA)
    Inspect {
        /// Archivo multimedia o carpeta de videos/fotos
        path: PathBuf,
        /// Analiza segmentos de voz y silencios muertos en la pista de audio
        #[arg(long)]
        silences: bool,
        /// Umbral dB para voz (por defecto -34.0)
        #[arg(long, default_value_t = -34.0)]
        silence_db: f64,
        /// Duración mínima de silencio en segundos (por defecto 0.45)
        #[arg(long, default_value_t = 0.45)]
        min_silence: f64,
        /// Carpeta donde guardar hojas de contacto JPEG con marcas de tiempo
        #[arg(long)]
        sheets: Option<PathBuf>,
        /// Salida estructurada en JSON
        #[arg(long)]
        json: bool,
    },

    /// Editor de video NLE acelerado por GPU (timeline multipista, LUTs .cube, transiciones, subtítulos y audio broadcast)
    Edit {
        #[command(subcommand)]
        command: edit_cmd::EditCommand,
    },

    /// Reconstruye locución, tiempos y escena en la caché desde las tomas de produccion.json.
    Preparar {
        episode: String,
        /// Mezcla también los archivos locales de música, efectos y ambiente.
        #[arg(long)]
        remix: bool,
        /// Actualiza words.json del episodio tras validar la nueva sincronización.
        #[arg(long)]
        aplicar: bool,
    },

    /// Crea la plantilla limpia vNext (`plan.json`, `ayudas.json`, `audio.json`, `words.json`)
    Init {
        episode: String,
        #[arg(long)]
        portrait: bool,
        #[arg(long, default_value_t = 10)]
        duration_secs: u32,
    },

    /// Genera `words.json` y `three_props.json` alineados exactamente a la voz real desde `sync.json`
    Sync {
        episode: String,
        #[arg(long)]
        from_sync: PathBuf,
        #[arg(long, default_value_t = 0)]
        start_beat: usize,
        #[arg(long)]
        end_beat: usize,
        #[arg(long)]
        source_audio: Option<PathBuf>,
    },

    /// Revisa el ritmo y la continuidad: planos quietos, tramos muertos y cortes que marean
    Fluidez {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
    },

    /// Valida estáticamente plan 3D, tiempos de palabras, ayudas 2D y reglas del estudio
    Validate {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        #[arg(long)]
        length: Option<u32>,
        #[arg(long)]
        portrait: bool,
    },

    /// Sintetiza, mezcla, normaliza a -14.5 LUFS (-1 dBTP) y exporta stems + WAV maestro
    Audio {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Compila `plan.json` -> `scene_ir.json` y renderiza en GPU 100% Rust (`wgpu`) o Blender legacy
    Render3d {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        samples: Option<u32>,
        #[arg(long)]
        board: bool,
        #[arg(long)]
        frames: Option<String>,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        save: bool,
        #[arg(long)]
        refresh_cast: bool,
        #[arg(long, value_enum, default_value_t = BackendArg::Rust)]
        backend: BackendArg,
        #[arg(long, value_enum, default_value_t = EncoderArg::Auto)]
        encoder: EncoderArg,
        #[arg(long)]
        blender: Option<PathBuf>,
    },

    /// Pipeline 100% Rust de principio a fin (wgpu 3D GPU -> resvg 2D -> NVENC, cero Python, cero JPEGs en disco)
    Produce {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
        #[arg(long)]
        skip_validate: bool,
        /// Solo un tramo sin audio. --tramo 300 450 incluye 300 y termina antes de 450.
        #[arg(long, num_args = 2)]
        tramo: Option<Vec<u32>>,
        /// Renderiza un plano por su nombre exacto, sin audio.
        #[arg(long, conflicts_with = "tramo")]
        plano: Option<String>,
        /// Compilación rápida de shaders para iterar en previsualizaciones.
        #[arg(long)]
        rapido: bool,
        #[arg(long, value_enum, default_value_t = EncoderArg::Auto)]
        encoder: EncoderArg,
    },

    /// Unifica múltiples capítulos MP4 + audio maestro + capítulos FFMETADATA en un único video maestro
    Unify {
        /// Lista de rutas MP4 separadas por coma en orden exacto
        #[arg(long, value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        chapters: Option<PathBuf>,
    },

    /// Compositor 2D nativo en Rust (ayudas + subtítulos + color grade + pipe directo a FFmpeg)
    Compose {
        episode: String,
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        length: Option<u32>,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
        #[arg(long, value_enum, default_value_t = EncoderArg::Auto)]
        encoder: EncoderArg,
        #[arg(long, default_value_t = 24)]
        batch: usize,
    },

    /// Abre el episodio 3D o proyecto `edit.json` en el navegador y lo actualiza al guardar
    Vivo {
        episode: Option<String>,
        #[arg(long)]
        plan: Option<PathBuf>,
        /// Proyecto NLE `edit.json` para vista previa interactiva en vivo
        #[arg(long)]
        edit: Option<PathBuf>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long, default_value_t = 7878)]
        puerto: u16,
        /// No abre el navegador; solo muestra la dirección.
        #[arg(long)]
        no_abrir: bool,
    },

    /// Renderiza un único fotograma compuesto a PNG en <50 ms para inspección visual inmediata
    Preview {
        episode: String,
        #[arg(long)]
        frame: u32,
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
    },

    /// Auditoría QA estricta sobre un MP4 decodificado (movimiento 6-FPS, cortes, luma, motion.json, decoded.jpg)
    Qa {
        video: PathBuf,
        #[arg(long)]
        cuts: Option<PathBuf>,
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        relaxed: bool,
        #[arg(long)]
        compare: Option<PathBuf>,
    },

    /// Pipeline completo extremo a extremo: validate -> audio -> render3d -> compose -> qa
    Build {
        episode: String,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        portrait: bool,
        #[arg(long)]
        samples: Option<u32>,
        #[arg(long)]
        post_only: bool,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        save: bool,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
        #[arg(long, value_enum, default_value_t = EncoderArg::Auto)]
        encoder: EncoderArg,
        #[arg(long)]
        compare: bool,
        #[arg(long)]
        strict_qa: bool,
        #[arg(long)]
        blender: Option<PathBuf>,
    },
}

fn cmd_presets(nombre: Option<&str>, near: &Path) -> Result<()> {
    use xrust3d_core::presets;
    let dirs = presets::folders(near);
    let all = presets::list(&dirs)?;
    let Some(name) = nombre else {
        for (name, (file, p)) in &all {
            let own = if file.parent().is_some_and(presets::is_private) { " (privado)" } else { "" };
            println!("{name:<12}{own} {}", p.about);
        }
        println!("\n{} efectos. `xrust3d presets <nombre>` enseña sus ajustes y un ejemplo.", all.len());
        return Ok(());
    };
    let (file, p) = all.get(name).with_context(|| format!("No existe el efecto '{name}'. Usa `xrust3d presets` para verlos"))?;
    println!("{name}: {}\n{}\n", p.about, file.display().to_string().trim_start_matches(r"\\?\"));
    for (k, q) in &p.params {
        let d = q.default.as_ref().map_or("obligatorio".to_string(), |d| format!("si falta, {d}"));
        println!("  {k:<10} {} ({d})", q.about);
    }
    println!("\nPara el plan.json:\n\n\"presets\": [\n  {}\n]", serde_json::to_string(&p.example)?);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(profile) = &cli.perfil {
        if profile == "cinema" && cli.limpio { bail!("--limpio es incompatible con --perfil cinema"); }
        std::env::set_var("XRUST3D_PROFILE", profile);
    }
    if cli.limpio || matches!(cli.perfil.as_deref(), Some("original" | "master" | "clean" | "isco")) {
        // Set at startup before worker threads, also inherited by embedded 3D renders.
        std::env::set_var("XRUST3D_CLEAN", "1");
    }
    if let Commands::Doctor { json } = &cli.command {
        return doctor::run(*json);
    }
    if let Commands::Presets { nombre } = &cli.command {
        return cmd_presets(nombre.as_deref(), &std::env::current_dir()?.join("plan.json"));
    }
    if let Commands::Inspect {
        path,
        silences,
        silence_db,
        min_silence,
        sheets,
        json,
    } = &cli.command
    {
        return edit_cmd::run_inspect(
            path,
            *silences,
            *silence_db,
            *min_silence,
            sheets.as_deref(),
            *json,
        );
    }
    let paths_opt = StudioPaths::discover(cli.root.as_deref()).ok();
    if let Commands::Edit { command } = cli.command {
        return edit_cmd::run_edit(command, paths_opt.as_ref());
    }
    if let Commands::Vivo {
        episode,
        edit,
        width,
        puerto,
        no_abrir,
        ..
    } = &cli.command
    {
        let edit_target = edit.clone().or_else(|| {
            episode
                .as_deref()
                .map(PathBuf::from)
                .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "json"))
        });
        if let Some(edit_json) = edit_target {
            return vivo::run_edit(
                &edit_json,
                paths_opt.as_ref().map(|p| p.root.as_path()),
                *width,
                *puerto,
                !*no_abrir,
            );
        }
    }
    let paths = match StudioPaths::discover(cli.root.as_deref()) {
        Ok(p) => p,
        // These only look at the machine, an MCP host, or a finished video: any folder will do.
        Err(_) if matches!(cli.command, Commands::Info | Commands::Qa { .. } | Commands::Mcp | Commands::Lotes(_) | Commands::Dirigir(_) | Commands::Ropero(_)) => StudioPaths::discover(Some(&std::env::current_dir()?))?,
        Err(e) => return Err(e),
    };

    match cli.command {
        Commands::Lotes(o) => lotes::run(&paths,o),
        Commands::Ropero(o) => ropero::run(&paths, o),
        Commands::Dirigir(o) => direccion::run(&paths,o),
        Commands::Info => {
            let eng = Render3dEngine::quick(&paths, 320, 180)?;
            println!("==============================================================");
            println!("  xrust3d v{} — Pure Rust GPU 3D + 2D + Video Engine", env!("CARGO_PKG_VERSION"));
            println!("==============================================================");
            println!("  GPU Adapter  : {}", eng.adapter_name());
            println!("  Workspace    : {}", paths.root.display());
            println!("  GPU Rendering Pipeline (wgpu DX12 / Vulkan / Metal):");
            println!("    1. Global Illumination        : 32 scene/bounce lights + 6-axis irradiance + GPU SSGI + HBAO");
            println!("    2. Soft & Large-World Shadows : 4096x4096 PCSS + 2 far cascades + 256 lamps (6x 768^2 cube maps)");
            println!("    3. PBR & glTF 2.0 Assets      : Multi-lobe BRDF, full GLB normal/ORM/emissive/MASK/BLEND + skinning");
            println!("    4. Inverse Kinematics (IK)    : Foot Grounding, analytical Hand Aim IK, Head Look-At IK");
            println!("    5. Volumetrics & Night Cinema : 16-step shadow god rays, Mie halos, sky-dome IBL, ACES / AgX");
            println!("    6. Temporal AA & Reflections  : Halton(2,3) TAA with YCoCg variance clipping + 20-step SSR");
            println!("    7. Physics & Instancing       : Rapier3D rigid bodies, Voronoi fracture, 60 Hz springs, GPU batching/LOD");
            println!("    8. 2D Vector & Video Output   : In-memory resvg SVG overlays + direct FFmpeg NVENC/x264 MP4 pipe");
            println!("    9. Live Preview & MCP         : `xrust3d vivo` hot-reload viewport + native JSON-RPC 2.0 `xrust3d mcp`");
            println!("   10. GPU Video Editor (NLE)     : `xrust3d edit` + `xrust3d inspect` (timeline, .cube LUTs, GPU transitions, broadcast audio)");
            println!("==============================================================");
            Ok(())
        }
        Commands::Doctor { .. } | Commands::Presets { .. } | Commands::Inspect { .. } | Commands::Edit { .. } => {
            unreachable!("atendido antes de exigir estudio")
        }
        Commands::Mcp => mcp::run_stdio_server(&paths),
        Commands::Preparar { episode, remix, aplicar } =>
            produccion::preparar(&paths, &episode, remix, aplicar),
        Commands::Init {
            episode,
            portrait,
            duration_secs,
        } => cmd_init(&paths, &episode, portrait, duration_secs),

        Commands::Sync {
            episode,
            from_sync,
            start_beat,
            end_beat,
            source_audio,
        } => cmd_sync(&paths, &episode, &from_sync, start_beat, end_beat, source_audio.as_deref()),

        Commands::Fluidez { episode, plan } => {
            let ir = compile_plan(&plan.unwrap_or_else(|| paths.episode_source(&episode).join("plan.json")), &paths.episodes)?;
            let r = xrust3d_render3d::continuity::review(&ir);
            for n in &r.notes {
                println!("{:7.2}s  {:<17} {:<18} {}", n.frame as f32 / ir.fps as f32, n.kind, n.shot, n.text);
            }
            println!("[FLUIDEZ] {} planos de {:.1} s | {:.0} % abre en movimiento | energía {:.1} | {:.1} novedades por segundo | {} estilos | {} encuadres | {} avisos", r.shots, r.shot_secs, r.open_moving * 100.0, r.energy, r.news, r.styles, r.framings, r.notes.len());
            Ok(())
        }
        Commands::Validate {
            episode,
            plan,
            frames_dir,
            length,
            portrait,
        } => cmd_validate(&paths, &episode, plan.as_deref(), frames_dir.as_deref(), length, portrait),

        Commands::Audio { episode, plan, out } => {
            cmd_audio(&paths, &episode, plan.as_deref(), out.as_deref())
        }

        Commands::Render3d {
            episode,
            plan,
            width,
            portrait,
            samples,
            board,
            frames,
            resume,
            save,
            refresh_cast,
            backend,
            encoder,
            blender,
        } => cmd_render3d(
            &paths,
            &episode,
            plan.as_deref(),
            width,
            portrait,
            samples,
            board,
            frames.as_deref(),
            resume,
            save,
            refresh_cast,
            backend,
            encoder.into(),
            blender.as_deref(),
        ),

        Commands::Produce {
            episode,
            plan,
            audio,
            out,
            width,
            portrait,
            no_subs,
            no_graficos,
            skip_validate,
            tramo,
            plano,
            rapido,
            encoder,
        } => cmd_produce(
            &paths,
            &episode,
            plan.as_deref(),
            audio.as_deref(),
            out.as_deref(),
            width,
            portrait,
            !no_subs,
            !no_graficos,
            skip_validate,
            tramo.map(|t| [t[0], t[1]]),
            plano.as_deref(),
            rapido,
            encoder.into(),
        ),

        Commands::Unify {
            inputs,
            out,
            audio,
            chapters,
        } => cmd_unify(&inputs, &out, audio.as_deref(), chapters.as_deref()),

        Commands::Compose {
            episode,
            frames_dir,
            audio,
            out,
            width,
            portrait,
            length,
            no_subs,
            no_graficos,
            encoder,
            batch,
        } => cmd_compose(
            &paths,
            &episode,
            frames_dir.as_deref(),
            audio.as_deref(),
            out.as_deref(),
            width,
            portrait,
            length,
            !no_subs,
            !no_graficos,
            encoder.into(),
            batch,
        ),

        Commands::Vivo { episode, plan, edit: _, audio, width, puerto, no_abrir } => {
            let ep = episode.context("Indica un episodio o usa `--edit <edit.json>`")?;
            vivo::run(
                &paths,
                vivo::Options { episode: &ep, plan: plan.as_deref(), audio: audio.as_deref(), width, port: puerto, open: !no_abrir },
            )
        }

        Commands::Preview {
            episode,
            frame,
            frames_dir,
            out,
            width,
            portrait,
            no_subs,
            no_graficos,
        } => cmd_preview(
            &paths,
            &episode,
            frame,
            frames_dir.as_deref(),
            out.as_deref(),
            width,
            portrait,
            !no_subs,
            !no_graficos,
        ),

        Commands::Qa {
            video,
            cuts,
            frames_dir,
            portrait,
            strict,
            relaxed,
            compare,
        } => cmd_qa(
            &video,
            cuts.as_deref(),
            frames_dir.as_deref(),
            portrait,
            strict,
            relaxed,
            compare.as_deref(),
        ),

        Commands::Build {
            episode,
            plan,
            width,
            portrait,
            samples,
            post_only,
            resume,
            save,
            no_subs,
            no_graficos,
            encoder,
            compare,
            strict_qa,
            blender,
        } => cmd_build(
            &paths,
            &episode,
            plan.as_deref(),
            width,
            portrait,
            samples,
            post_only,
            resume,
            save,
            !no_subs,
            !no_graficos,
            encoder.into(),
            compare,
            strict_qa,
            blender.as_deref(),
        ),
    }
}

fn resolve_dimensions(width: Option<u32>, portrait: bool, board: bool) -> Result<(u32, u32)> {
    let w = width.unwrap_or(if board {
        if portrait { 360 } else { 640 }
    } else if portrait {
        1080
    } else {
        1920
    });
    let h = if portrait { w * 16 / 9 } else { w * 9 / 16 };
    if w < 320 || w % 4 != 0 || h % 2 != 0 {
        bail!("Resolución inválida ({w}x{h}): ancho >= 320 múltiplo de 4, alto par");
    }
    Ok((w, h))
}

fn resolve_frames_dir(
    paths: &StudioPaths,
    episode: &str,
    explicit: Option<&Path>,
    width: u32,
) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let work = paths.episode_work(episode);
    let rust_exact = work.join(format!("rust_{width}"));
    if rust_exact.is_dir() {
        return rust_exact;
    }
    let exact = work.join(format!("full_{width}"));
    if exact.is_dir() {
        return exact;
    }
    for cand in ["rust_1920", "rust_1080", "full_1920", "full_1080", "board_640", "board_360"] {
        let p = work.join(cand);
        if p.is_dir() {
            return p;
        }
    }
    exact
}

fn infer_length(frames_dir: &Path, explicit: Option<u32>) -> Result<u32> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    let cuts_path = frames_dir.join("cuts.json");
    if cuts_path.is_file() {
        let cuts: Vec<ShotCut> = serde_json::from_str(&read_text_utf8_bom(&cuts_path)?)?;
        if let Some(last) = cuts.last() {
            return Ok(last.end);
        }
    }
    // Fall back to counting consecutive fXXXX.jpg files
    let mut n = 0u32;
    while frames_dir.join(format!("f{n:04}.jpg")).is_file() {
        n += 1;
    }
    if n == 0 {
        bail!("No se pudo determinar la duración en {}", frames_dir.display());
    }
    Ok(n)
}

fn load_overlays_and_words(
    source_dir: &Path,
    frames_dir: &Path,
    length: u32,
    width: u32,
    height: u32,
    want_graphics: bool,
) -> Result<(Option<CompiledTrack>, Vec<WordTiming>)> {
    let raw_words = load_words(source_dir)?;
    let initial_words = prepare_words(&raw_words, length, None)?;
    let canvas = if height > width {
        [1080, 1920]
    } else {
        [1920, 1080]
    };
    let track = if want_graphics {
        compile_track(source_dir, frames_dir, length, &initial_words, Some(canvas))?
    } else {
        None
    };
    let final_words = if let Some(tr) = &track {
        prepare_words(&raw_words, length, Some(&tr.colors))?
    } else {
        initial_words
    };
    Ok((track, final_words))
}

fn cmd_sync(
    paths: &StudioPaths,
    episode: &str,
    sync_path: &Path,
    start_beat: usize,
    end_beat: usize,
    source_audio: Option<&Path>,
) -> Result<()> {
    let ep_dir = paths.episode_source(episode);
    std::fs::create_dir_all(&ep_dir)?;

    let raw: serde_json::Value = serde_json::from_str(&read_text_utf8_bom(sync_path)?)?;
    let arr = raw
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("sync.json debe ser un arreglo JSON"))?;

    let selected: Vec<&serde_json::Value> = arr
        .iter()
        .filter(|b| {
            let id = b["beat"].as_u64().unwrap_or(usize::MAX as u64) as usize;
            id >= start_beat && id <= end_beat
        })
        .collect();
    if selected.is_empty() {
        bail!("Sin beats en el rango {start_beat}..={end_beat}");
    }

    let base_frame = selected[0]["frame"].as_u64().unwrap_or(0) as i64;
    let stop_frame = selected.last().unwrap()["stop"].as_u64().unwrap_or(0) as i64;
    let t0 = base_frame as f64 / 30.0;
    let dur = (stop_frame - base_frame) as f64 / 30.0;
    let n_frames = (stop_frame - base_frame).max(1) as u32;

    let mut words: Vec<serde_json::Value> = Vec::new();
    let mut cues: Vec<serde_json::Value> = Vec::new();

    for beat in &selected {
        let rows = beat["rows"]
            .as_array()
            .filter(|r| !r.is_empty())
            .cloned()
            .unwrap_or_else(|| {
                vec![serde_json::json!({
                    "a": beat["a"],
                    "b": beat["b"],
                    "text": beat["text"]
                })]
            });
        for row in rows {
            let a = (row["a"].as_f64().unwrap_or(t0) - t0).max(0.0);
            let b = (row["b"].as_f64().unwrap_or(a + 0.3) - t0).min(dur);
            let text = row["text"].as_str().unwrap_or("").trim();
            if text.is_empty() || b <= a + 0.02 {
                continue;
            }
            cues.push(serde_json::json!([
                (a * 30.0).round() as u32,
                (b * 30.0).round() as u32,
                text
            ]));
            let toks: Vec<&str> = text.split_whitespace().collect();
            let weights: Vec<f64> = toks
                .iter()
                .map(|w| {
                    let letters = w.chars().filter(|c| c.is_alphanumeric()).count();
                    let vowels = w
                        .chars()
                        .filter(|c| "aeiouáéíóúAEIOUÁÉÍÓÚ".contains(*c))
                        .count();
                    let pause = if w.ends_with(',') || w.ends_with('.') { 1.4 } else { 0.0 };
                    (letters as f64 + 0.7 * vowels as f64 + pause).max(2.0)
                })
                .collect();
            let total_w: f64 = weights.iter().sum();
            let mut cur = a;
            for (tok, wt) in toks.iter().zip(&weights) {
                let w_dur = (b - a) * (wt / total_w);
                let ws = cur;
                let we = (cur + w_dur).min(dur);
                cur = we;
                let mut sf = ((ws * 30.0).round() as u32).min(n_frames - 1);
                let mut ef = ((we * 30.0).round() as u32).max(sf + 1).min(n_frames);
                if let Some(prev) = words.last() {
                    let prev_sf = prev["startFrame"].as_u64().unwrap_or(0) as u32;
                    if sf <= prev_sf {
                        sf = (prev_sf + 1).min(n_frames - 1);
                        ef = ef.max(sf + 1).min(n_frames);
                    }
                }
                words.push(serde_json::json!({
                    "word": tok,
                    "startFrame": sf,
                    "endFrame": ef
                }));
            }
        }
    }

    let payload = serde_json::to_string_pretty(&serde_json::json!({ "words": words }))?;
    std::fs::write(ep_dir.join("words.json"), &payload)?;
    std::fs::write(ep_dir.join("three_props.json"), &payload)?;
    std::fs::write(ep_dir.join("cues.json"), serde_json::to_string_pretty(&cues)?)?;

    if let Some(src_audio) = source_audio {
        let out_wav = paths.mix_wav(episode);
        let st = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-ss", &format!("{t0:.4}"), "-t", &format!("{dur:.4}"), "-i"])
            .arg(src_audio)
            .args(["-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le"])
            .arg(&out_wav)
            .status()?;
        if !st.success() {
            bail!("FFmpeg falló extrayendo audio sincronizado");
        }
        println!("[OK] Audio sincronizado: {} ({dur:.2}s)", out_wav.display());
    }

    println!(
        "[OK] Sincronía generada desde {} (beats {start_beat}..={end_beat}, {n_frames}f, {} palabras)",
        sync_path.display(),
        words.len()
    );
    Ok(())
}

fn cmd_init(paths: &StudioPaths, episode: &str, portrait: bool, duration_secs: u32) -> Result<()> {
    let ep_dir = paths.episode_source(episode);
    std::fs::create_dir_all(&ep_dir)?;
    let end = duration_secs.max(2).checked_mul(30).context("Duración demasiado larga")?;
    let mid = end / 2;
    let q1 = (end / 4).max(8);
    let q3 = (mid + (end - mid) / 2).min(end - 4);

    let plan = serde_json::json!({
        "$schema": "./plan.v1.schema.json",
        "schema_version": 1,
        "source": episode,
        "output": format!("{episode}_vnext"),
        "portrait": portrait,
        "fps": 30,
        "end": end,
        "flow": 1,
        "alive": 1,
        "exposure": -0.52,
        "sky_color": "c3d6ff",
        "sky_strength": 0.55,
        "sets": {
            "Escenario": ["studio"]
        },
        "actors": [{
            "name": "Isco",
            "kind": "isco_v4",
            "rig": "articulated",
            "set": "Escenario",
            "loc": [0.0, 0.0, 0.0],
            "yaw": 0.0,
            "actions": [{ "do": "wave", "at": 4, "frames": 40 }, { "do": "talk", "at": mid, "frames": q1, "reps": 3 }],
            "anchors": {
                "pecho": { "bone": "torso", "offset": [0.0, -0.25, 0.45] },
                "cabeza": { "bone": "head", "offset": [0.0, 0.0, 0.55] }
            },
            "faces": [
                [0, "baam_classic_happy"],
                [mid, "baam_smug_side"]
            ],
            "poses": [
                [0, { "yaw": -10, "torso": [2, 0, 0], "head": [0, 0, 8], "L": [-15, 8, 4], "R": [-15, -8, -4] }],
                [mid, { "yaw": 8, "torso": [4, 0, 0], "head": [-4, 0, -6], "L": [-20, 10, 4], "R": [-75, -10, -8] }],
                [end - 1, { "yaw": 0, "torso": [2, 0, 0], "head": [0, 0, 0], "L": [-14, 8, 4], "R": [-18, -8, -4] }]
            ]
        }],
        "shots": [
            {
                "name": "Apertura",
                "set": "Escenario",
                "camera": [
                    [0, [-1.4, -5.2, 2.2], [0.0, 0.0, 1.5], 34, 0],
                    [mid - 1, [-0.6, -4.4, 2.0], [0.0, 0.0, 1.5], 36, 0]
                ]
            },
            {
                "name": "Reacción",
                "set": "Escenario",
                "camera": [
                    [mid, [1.2, -4.4, 2.15], [0.0, 0.0, 1.80], 34, -2],
                    [end - 1, [0.8, -4.0, 2.10], [0.0, 0.0, 1.82], 36, 0]
                ]
            }
        ]
    });

    let words = serde_json::json!({
        "words": [
            { "word": "Nuevo", "startFrame": 2, "endFrame": q1 },
            { "word": "motor", "startFrame": q1 + 1, "endFrame": mid - 1 },
            { "word": "Rust", "startFrame": mid + 1, "endFrame": q3 },
            { "word": "ISCO", "startFrame": q3 + 1, "endFrame": end - 2 }
        ]
    });

    let ayudas = serde_json::json!({
        "version": 1,
        "grade": {},
        "caption": { "style": "cinema", "y": if portrait { 1480 } else { 904 } },
        "colors": { "rust": "#ff9355", "isco": "#59ffc6" },
        "events": [
            {
                "id": "tag_isco",
                "kind": "etiqueta",
                "start": 8,
                "end": mid - 4,
                "at": if portrait { [540, 320] } else { [380, 180] },
                "label": "ISCO",
                "rank": "S",
                "size": 1.05
            }
        ]
    });

    let audio = serde_json::json!({
        "duration": duration_secs as f64,
        "seed": 137,
        "sidechain": true,
        "export_stems": true,
        "notes": [
            { "bus": "music", "time": 0.0, "freq": 52.0, "dur": 0.34, "mode": "kick", "vol": 0.85 },
            { "bus": "music", "time": 0.5, "midi": 38, "dur": 0.42, "mode": "bass", "vol": 0.60 },
            { "bus": "sfx", "time": (mid as f64) / 30.0, "midi": 74, "dur": 0.45, "mode": "spark", "vol": 0.35 }
        ],
        "clips": [],
        "music_drops": []
    });

    let schema = ep_dir.join("plan.v1.schema.json");
    if !schema.exists() {
        std::fs::write(schema, include_bytes!("../schema/plan.v1.schema.json"))?;
    }
    std::fs::write(ep_dir.join("plan.json"), serde_json::to_string_pretty(&plan)?)?;
    std::fs::write(ep_dir.join("words.json"), serde_json::to_string_pretty(&words)?)?;
    std::fs::write(ep_dir.join("ayudas.json"), serde_json::to_string_pretty(&ayudas)?)?;
    std::fs::write(ep_dir.join("audio.json"), serde_json::to_string_pretty(&audio)?)?;
    println!("[OK] Episodio vNext inicializado en {}", ep_dir.display());
    Ok(())
}

fn cmd_validate(
    paths: &StudioPaths,
    episode: &str,
    explicit_plan: Option<&Path>,
    explicit_frames: Option<&Path>,
    explicit_length: Option<u32>,
    portrait: bool,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let plan_path = explicit_plan
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.join("plan.json"));

    if explicit_plan.is_some() || plan_path.is_file() {
        let audit = validation::inspect(paths, &plan_path, portrait, explicit_frames)?;
        let ir = &audit.scene;
        println!("[OK] Plan 3D válido: {} ({}f, {} sets, {} actores, {} planos)",
            ir.output, ir.end, ir.stages.len(), ir.actors.len(), ir.shots.len());
        println!("[INFO] Recursos de episodio en {}", audit.source_dir.display());
        println!("[OK] Palabras válidas: {} tokens en {}f", audit.words, ir.end);
        if let Some((count, [w, h])) = audit.graphics {
            println!("[OK] Ayudas 2D válidas: {count} eventos sobre canvas {w}x{h}");
        } else {
            println!("[INFO] Sin ayudas.json en {}", audit.source_dir.display());
        }
        if let Some(sync) = audit.sync {
            println!("[{}] Sincronía audio↔subtítulos: {:.1}% palabras con voz activa ({} silenciosas / {})",
                if sync.passed { "OK" } else { "WARN" },
                sync.voiced_words_pct, sync.silent_words, sync.words_checked);
        }
        for issue in &audit.report.issues {
            println!("  [{}] {} @ f{}: {}", issue.severity, issue.gate, issue.frame, issue.message);
        }
        if audit.report.has_errors() {
            bail!("Coherencia 3D falló con {} errores críticos", audit.report.errors().count());
        }
        println!("[OK] Coherencia 3D: 0 errores críticos, {} avisos", audit.report.warnings().count());
        return Ok(());
    }

    // Legacy frame-only projects have no scene to project.
    let (length, is_portrait, fps) = (explicit_length, portrait, 30);
    let (w, h) = resolve_dimensions(None, is_portrait, false)?;
    let frames_dir = resolve_frames_dir(paths, episode, explicit_frames, w);
    let len = infer_length(&frames_dir, length)?;

    let (track, words) = load_overlays_and_words(&source_dir, &frames_dir, len, w, h, true)?;
    println!("[OK] Palabras válidas: {} tokens en {}f", words.len(), len);
    if let Some(tr) = &track {
        println!(
            "[OK] Ayudas 2D válidas: {} eventos sobre canvas {}x{}",
            tr.events.len(),
            tr.canvas[0],
            tr.canvas[1]
        );
        let anchors_path = frames_dir.join("anclas.json");
        if anchors_path.is_file() {
            let anchors: AnchorTrackFile = serde_json::from_str(&read_text_utf8_bom(&anchors_path)?)?;
            let ov_issues = audit_overlay_face_clearance(tr, &anchors)?;
            for iss in &ov_issues {
                println!("  [{}] {} @ f{}: {}", iss.severity, iss.gate, iss.frame, iss.message);
            }
        }
    } else {
        println!("[INFO] Sin ayudas.json en {}", source_dir.display());
    }

    let wav_path = paths.mix_wav(episode);
    if wav_path.is_file() && !words.is_empty() {
        let sync_rep = audit_audio_subtitle_sync(&wav_path, &words, fps)?;
        println!(
            "[{}] Sincronía audio↔subtítulos: {:.1}% palabras con voz activa ({} silenciosas / {})",
            if sync_rep.passed { "OK" } else { "WARN" },
            sync_rep.voiced_words_pct,
            sync_rep.silent_words,
            sync_rep.words_checked
        );
    }

    let audio_plan = source_dir.join("audio.json");
    if audio_plan.is_file() {
        let _: xrust3d_audio::AudioPlan = serde_json::from_str(&read_text_utf8_bom(&audio_plan)?)?;
        println!("[OK] Plan de audio válido: {}", audio_plan.display());
    }
    Ok(())
}

fn cmd_audio(
    paths: &StudioPaths,
    episode: &str,
    explicit_plan: Option<&Path>,
    explicit_out: Option<&Path>,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let plan_path = explicit_plan
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.join("audio.json"));
    if !plan_path.is_file() {
        bail!("No se encontró plan de audio en {}", plan_path.display());
    }
    let out_wav = explicit_out
        .map(PathBuf::from)
        .unwrap_or_else(|| paths.mix_wav(episode));

    let report = render_audio_plan(&plan_path, &source_dir, &paths.audio_assets, &out_wav)?;
    println!(
        "[OK] Audio maestro {} | {:.2}s | LUFS={:.2} | peak={:.2} dBFS | mono_corr={:.3} | {:.1} ms",
        report.output_wav.display(),
        report.duration_secs,
        report.master_lufs,
        report.peak_db,
        report.mono_correlation,
        report.elapsed_ms
    );
    if let Some(pct) = report.vocal_energy_pct {
        println!("[INFO] Voz enérgica proyectada: {pct:.1}% (meta >= 70%)");
        if pct < 70.0 {
            println!("[WARN] Por debajo del 70% de voz proyectada recomendado por reglas de acción.");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_render3d(
    paths: &StudioPaths,
    episode: &str,
    explicit_plan: Option<&Path>,
    width: Option<u32>,
    portrait: bool,
    samples: Option<u32>,
    board: bool,
    frames: Option<&str>,
    resume: bool,
    save: bool,
    refresh_cast: bool,
    backend: BackendArg,
    encoder: VideoEncoder,
    blender: Option<&Path>,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let plan_path = explicit_plan
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.join("plan.json"));
    let (ir, source_dir) = compile_project(&plan_path, &paths.episodes)?;
    let board = board || frames == Some("board");
    let is_portrait = portrait || ir.portrait;
    let (w, h) = resolve_dimensions(width, is_portrait, board)?;
    let s = samples.unwrap_or(if board { 3 } else { 6 });

    let tag = if board { "board" } else { "full" };
    let out_dir = paths.episode_work(episode).join(format!("{tag}_{w}"));

    if backend == BackendArg::Rust {
        let selection = if board { RenderFrames::Board } else { RenderFrames::parse(frames.unwrap_or("all"))? };
        let selected = match selection {
            RenderFrames::List(list) => list,
            RenderFrames::Range(start, end) => {
                if end >= ir.end { bail!("Fotograma {end} fuera del plan de {} fotogramas", ir.end); }
                (start..=end).collect()
            }
            _ => Vec::new(),
        };
        if let Some(f) = selected.iter().find(|&&f| f >= ir.end) {
            bail!("Fotograma {f} fuera del plan de {} fotogramas", ir.end);
        }
        let encoder = if ir.finish==xrust3d_core::plan::Finish::Master && encoder==VideoEncoder::Auto { VideoEncoder::Master10 }else{encoder};
        if matches!(encoder,VideoEncoder::Alpha|VideoEncoder::Graphics) { bail!("Usa produce para exportar capas MOV"); }
        let mut eng = if board || !selected.is_empty() { Render3dEngine::quick(paths, w, h)? } else { Render3dEngine::with_compiler(paths, w, h, false, encoder)? };
        if board {
            let board_jpg = paths.episode_work(episode).join("board_rust.jpg");
            let (n, secs) = eng.render_board(&ir, &out_dir, &board_jpg)?;
            println!(
                "[OK] Render 3D 100% Rust ({}) | {n} cuadros ({w}x{h}) en {:.2}s -> {}",
                eng.adapter_name(),
                secs,
                board_jpg.display()
            );
            return Ok(());
        }
        if !selected.is_empty() {
            let ms = eng.render_selected_pngs(&ir, &selected, &out_dir)?;
            println!("[OK] {} cuadros 3D Rust en {} ({ms:.1} ms)", selected.len(), out_dir.display());
            return Ok(());
        }
        let out_mp4 = paths.media.join(format!("{}_rust3d.mp4", ir.output));
        let wav = paths.mix_wav(&ir.source);
        let (n, secs, bytes) = eng.stream_render_and_compose(
            &ir,
            &out_dir,
            &source_dir,
            wav.is_file().then_some(wav.as_path()),
            &out_mp4,
            encoder,
            true,
            true,
        )?;
        println!(
            "[OK] {} | {n}f en {:.2}s ({:.1} fps) | {:.2} MB (100% Rust GPU)",
            out_mp4.display(),
            secs,
            n as f64 / secs.max(0.001),
            bytes as f64 / (1024.0 * 1024.0)
        );
        return Ok(());
    }

    let frame_mode = if board {
        RenderFrames::Board
    } else if let Some(spec) = frames {
        RenderFrames::parse(spec)?
    } else {
        RenderFrames::All
    };

    let blender_exe = find_blender(blender)?;
    let wav = paths.mix_wav(&ir.source);
    let cfg = BlenderRenderConfig {
        blender_exe,
        width: w,
        height: h,
        samples: s,
        out_dir: out_dir.clone(),
        frames: frame_mode,
        resume,
        save_blend: save,
        refresh_cast,
        guide_wav: wav.is_file().then_some(wav),
    };
    let ir_path = run_blender_render(paths, &ir, &cfg)?;
    println!("[OK] Render 3D completado ({}x{}, {s} spp) · IR: {}", w, h, ir_path.display());

    if board {
        let cuts: Vec<ShotCut> =
            serde_json::from_str(&read_text_utf8_bom(&out_dir.join("cuts.json"))?)?;
        let board_jpg = paths.episode_work(episode).join("board.jpg");
        make_contact_sheet(&out_dir, &cuts, &board_jpg, None, is_portrait)?;
        println!("[OK] Contact sheet: {}", board_jpg.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_produce(
    paths: &StudioPaths,
    episode: &str,
    explicit_plan: Option<&Path>,
    explicit_audio: Option<&Path>,
    explicit_out: Option<&Path>,
    width: Option<u32>,
    portrait: bool,
    show_subs: bool,
    show_graphics: bool,
    skip_validate: bool,
    only: Option<[u32; 2]>,
    shot: Option<&str>,
    quick: bool,
    encoder: VideoEncoder,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let plan_path = explicit_plan
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.join("plan.json"));
    let (ir, source_dir) = compile_project(&plan_path, &paths.episodes)?;

    let only = if let Some(name) = shot {
        let mut matches = ir.shots.iter().filter(|s| s.name == name);
        let s = matches.next().with_context(|| format!("No existe el plano '{name}'"))?;
        if matches.next().is_some() { bail!("Hay varios planos '{name}'. Usa --tramo."); }
        Some([s.start, s.end])
    } else { only };
    let window = ir.render_window(only)?;

    if !skip_validate {
        let coh = audit_scene_coherence(&ir);
        let errs = coh.errors().count();
        let warns = coh.warnings().count();
        for iss in &coh.issues {
            println!("  [{}] {} @ f{}: {}", iss.severity, iss.gate, iss.frame, iss.message);
        }
        if errs > 0 {
            bail!("Coherencia 3D falló con {errs} errores críticos (corrige colisiones/encuadres antes de renderizar)");
        }
        println!("[OK] Coherencia 3D: 0 errores críticos, {warns} avisos");
    }

    let is_portrait = portrait || ir.portrait;
    let (w, h) = resolve_dimensions(width, is_portrait, false)?;
    let work_dir = paths.episode_work(episode).join(match only {
        None => format!("rust_{w}"),
        Some([a,b]) => format!("rust_{w}_tramo_{a}_{b}"),
    });
    let audio_wav = explicit_audio
        .map(PathBuf::from)
        .unwrap_or_else(|| paths.mix_wav(&ir.source));
    if only.is_none() && !audio_wav.is_file() && (explicit_audio.is_some() || source_dir.join("produccion.json").is_file()) {
        bail!("Falta el audio {}. Usa preparar --remix y selecciona la mezcla con --audio.", audio_wav.display());
    }
    let out_mp4 = explicit_out
        .map(PathBuf::from)
        .unwrap_or_else(|| paths.media.join(match only {
            None => format!("{}.mp4", ir.output),
            Some(_) => format!("{}_tramo_{}_{}.mp4", ir.output, window.first, window.last),
        }));

    let encoder = if ir.finish == xrust3d_core::plan::Finish::Master && encoder == VideoEncoder::Auto {
        VideoEncoder::Master10
    } else { encoder };
    let out_mp4 = if matches!(encoder, VideoEncoder::Alpha | VideoEncoder::Graphics) {
        if explicit_out.is_some() && !out_mp4.extension().is_some_and(|s| s.eq_ignore_ascii_case("mov")) {
            bail!("El canal alfa requiere --out archivo.mov");
        }
        out_mp4.with_extension("mov")
    } else { out_mp4 };
    let mut eng = Render3dEngine::with_compiler(paths, w, h, quick, encoder)?;
    eng.only = only;
    if only.is_some() {
        println!("[INFO] Metadatos del tramo en {}", work_dir.display());
    }
    let (n, secs, bytes) = eng.stream_render_and_compose(
        &ir,
        &work_dir,
        &source_dir,
        (only.is_none() && audio_wav.is_file()).then_some(audio_wav.as_path()),
        &out_mp4,
        encoder,
        show_subs,
        show_graphics,
    )?;
    println!(
        "[OK] PRODUCIDO 100% RUST: {} | {n}f en {:.2}s ({:.1} fps) | {:.2} MB",
        out_mp4.display(),
        secs,
        n as f64 / secs.max(0.001),
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_unify(
    inputs: &[PathBuf],
    out_mp4: &Path,
    master_audio: Option<&Path>,
    chapters_meta: Option<&Path>,
) -> Result<()> {
    if inputs.is_empty() {
        bail!("Debes pasar al menos un MP4 en --inputs");
    }
    for p in inputs {
        if !p.is_file() {
            bail!("Falta capítulo MP4 para unificar: {}", p.display());
        }
    }
    if let Some(p) = out_mp4.parent() {
        std::fs::create_dir_all(p)?;
    }

    let list_path = out_mp4.with_extension("concat.txt");
    let mut list_body = String::new();
    for p in inputs {
        let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let clean = abs.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/").replace('\'', r"'\''");
        list_body.push_str(&format!("file '{clean}'\n"));
    }
    std::fs::write(&list_path, &list_body)?;

    let draft = out_mp4.with_extension("unify_partial.mp4");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path);

    let mut next_idx = 1usize;
    let audio_idx = if let Some(wav) = master_audio {
        if !wav.is_file() {
            bail!("Falta audio maestro: {}", wav.display());
        }
        cmd.arg("-i").arg(wav);
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let meta_idx = if let Some(ch) = chapters_meta {
        if !ch.is_file() {
            bail!("Falta archivo de capítulos FFMETADATA: {}", ch.display());
        }
        cmd.arg("-i").arg(ch);
        let idx = next_idx;
        Some(idx)
    } else {
        None
    };

    cmd.args(["-map", "0:v:0", "-c:v", "copy"]);
    if let Some(ai) = audio_idx {
        cmd.args([
            "-map",
            &format!("{ai}:a:0"),
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-shortest",
        ]);
    } else {
        cmd.args(["-map", "0:a:0", "-c:a", "copy"]);
    }
    if let Some(mi) = meta_idx {
        cmd.args(["-map_metadata", &mi.to_string()]);
    }
    cmd.args(["-movflags", "+faststart"]).arg(&draft);

    let status = cmd.status()?;
    let _ = std::fs::remove_file(&list_path);
    if !status.success() {
        let _ = std::fs::remove_file(&draft);
        bail!("FFmpeg falló al unificar los {} capítulos", inputs.len());
    }
    if out_mp4.exists() {
        let _ = std::fs::remove_file(out_mp4);
    }
    std::fs::rename(&draft, out_mp4)?;
    let bytes = std::fs::metadata(out_mp4)?.len();
    println!(
        "[OK] UNIFICADO ({} capítulos): {} ({:.2} MB)",
        inputs.len(),
        out_mp4.display(),
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_compose(
    paths: &StudioPaths,
    episode: &str,
    explicit_frames: Option<&Path>,
    explicit_audio: Option<&Path>,
    explicit_out: Option<&Path>,
    width: Option<u32>,
    portrait: bool,
    explicit_length: Option<u32>,
    show_subs: bool,
    show_graphics: bool,
    encoder: VideoEncoder,
    batch_size: usize,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let (w, h) = resolve_dimensions(width, portrait, false)?;
    let frames_dir = resolve_frames_dir(paths, episode, explicit_frames, w);
    let length = infer_length(&frames_dir, explicit_length)?;
    let audio_wav = explicit_audio
        .map(PathBuf::from)
        .unwrap_or_else(|| paths.mix_wav(episode));

    let (track, words) =
        load_overlays_and_words(&source_dir, &frames_dir, length, w, h, show_graphics)?;

    let out_mp4 = if let Some(p) = explicit_out {
        p.to_path_buf()
    } else {
        let mut stem = format!("{episode}_rust");
        if !show_subs {
            stem.push_str("_sin_subtitulos");
        }
        if !show_graphics {
            stem.push_str("_sin_graficos");
        }
        paths.media.join(format!("{stem}.mp4"))
    };

    println!(
        "[xrust3d-render2d] Componiendo {episode} ({w}x{h}, {length}f, encoder={encoder:?}, ayudas={}, subs={show_subs})",
        track.as_ref().map(|t| t.events.len()).unwrap_or(0)
    );
    let comp = Compositor::new();
    let cfg = ComposeConfig {
        frames_dir,
        audio_wav,
        output_mp4: out_mp4.clone(),
        width: w,
        height: h,
        fps: 30,
        length,
        show_subs,
        encoder,
        batch_size,
    };
    let report = comp.compose_to_mp4(&cfg, track.as_ref(), &words)?;
    println!(
        "[OK] {} | {}f ({} con overlay) en {:.2}s ({:.1} fps) | {:.2} MB",
        out_mp4.display(),
        report.frames_rendered,
        report.overlay_frames,
        report.elapsed_secs,
        report.effective_fps,
        report.output_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_preview(
    paths: &StudioPaths,
    episode: &str,
    frame: u32,
    explicit_frames: Option<&Path>,
    explicit_out: Option<&Path>,
    width: Option<u32>,
    portrait: bool,
    show_subs: bool,
    show_graphics: bool,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let (w, h) = resolve_dimensions(width, portrait, false)?;
    let frames_dir = resolve_frames_dir(paths, episode, explicit_frames, w);
    let length = infer_length(&frames_dir, None)?;
    let (track, words) =
        load_overlays_and_words(&source_dir, &frames_dir, length, w, h, show_graphics)?;
    let out_png = explicit_out
        .map(PathBuf::from)
        .unwrap_or_else(|| paths.episode_work(episode).join(format!("preview_f{frame:04}.png")));
    let t0 = std::time::Instant::now();
    let comp = Compositor::new();
    comp.render_single_frame_png(
        frame,
        &frames_dir,
        &out_png,
        w,
        h,
        track.as_ref(),
        &words,
        show_subs,
    )?;
    println!(
        "[OK] Preview cuadro {frame} -> {} ({:.1} ms)",
        out_png.display(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn cmd_qa(
    video: &Path,
    cuts_path: Option<&Path>,
    frames_dir: Option<&Path>,
    portrait: bool,
    strict: bool,
    relaxed: bool,
    compare_ref: Option<&Path>,
) -> Result<()> {
    let resolved_cuts_path = cuts_path
        .map(PathBuf::from)
        .or_else(|| frames_dir.map(|d| {
            let output = d.join("cuts_output.json");
            if output.is_file() { output } else { d.join("cuts.json") }
        }));
    let shots: Option<Vec<ShotCut>> = if let Some(cp) = &resolved_cuts_path {
        if cp.is_file() {
            Some(serde_json::from_str(&read_text_utf8_bom(cp)?)?)
        } else {
            None
        }
    } else {
        None
    };

    let mut thresholds = QaThresholds::default();
    if relaxed {
        thresholds.check_rhythm = false;
    }

    let t0 = std::time::Instant::now();
    let report = audit_video(video, shots.as_deref(), &thresholds, portrait)?;
    println!(
        "[INFO] {} ({}x{} @ {} | {:.2}s) auditado en {:.2}s",
        video.file_name().unwrap_or_default().to_string_lossy(),
        report.width,
        report.height,
        report.fps,
        report.duration_secs,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[GATE 1] Motion 6-FPS: avg={:.2} min={:.2} frozen={:?}",
        report.avg_sec_delta, report.min_sec_delta, report.frozen_secs
    );
    println!(
        "[GATE 2] Cut Rhythm: cuts={} ({:.1}/min) | median={:.2}s | max_hold={:.2}s",
        report.cuts_detected, report.cuts_per_min, report.median_shot_secs, report.max_shot_secs
    );
    println!(
        "[GATE 3] Exposure/Contrast: avgLuma={:.1} avgStd={:.1} black={} blown={}",
        report.avg_luma, report.avg_std, report.black_frames, report.blown_frames
    );

    println!("[QA] Cortes (s): {:.3?}", report.cut_times_secs);
    if !report.flash_times_secs.is_empty() {
        println!("[QA] Destellos de un fotograma (s): {:.3?}", report.flash_times_secs);
    }
    if let (Some(sh), Some(fd)) = (&shots, frames_dir) {
        let base = fd.parent().unwrap_or(fd);
        let motion_json = base.join("motion_rust.json");
        std::fs::write(base.join("qa_rust.json"), serde_json::to_string_pretty(&report)?)?;
        std::fs::write(&motion_json, serde_json::to_string_pretty(&report.shot_stats)?)?;
        let decoded_jpg = base.join("decoded_rust.jpg");
        make_contact_sheet(fd, sh, &decoded_jpg, Some(video), portrait)?;
        println!(
            "[OK] Artefactos QA: {} y {}",
            motion_json.display(),
            decoded_jpg.display()
        );
    }

    if let Some(ref_mp4) = compare_ref {
        let out_cmp = video.with_file_name(format!(
            "compare_{}",
            video.file_name().unwrap_or_default().to_string_lossy()
        ));
        make_split_compare(
            video,
            ref_mp4,
            &out_cmp,
            "REFERENCE",
            "XRUST3D",
        )?;
        println!("[OK] Comparativa: {}", out_cmp.display());
    }

    if report.failures.is_empty() {
        println!("[PASS] 0 fallos QA.");
    } else {
        println!("[SUMMARY] {} fallos QA:", report.failures.len());
        for f in &report.failures {
            println!("  [FAIL] {f}");
        }
        if strict {
            bail!("Auditoría QA estricta falló ({} gates)", report.failures.len());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_build(
    paths: &StudioPaths,
    episode: &str,
    explicit_plan: Option<&Path>,
    width: Option<u32>,
    portrait: bool,
    samples: Option<u32>,
    post_only: bool,
    resume: bool,
    save: bool,
    show_subs: bool,
    show_graphics: bool,
    encoder: VideoEncoder,
    compare: bool,
    strict_qa: bool,
    blender: Option<&Path>,
) -> Result<()> {
    let source_dir = paths.episode_source(episode);
    let plan_path = explicit_plan
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.join("plan.json"));

    let audio_plan = source_dir.join("audio.json");
    if audio_plan.is_file() {
        cmd_audio(paths, episode, Some(&audio_plan), None)?;
    }

    let mut is_portrait = portrait;
    if !post_only && plan_path.is_file() {
        let ir = compile_plan(&plan_path, &paths.episodes)?;
        is_portrait = portrait || ir.portrait;
        if blender.is_none() {
            let out_mp4 = paths.media.join(format!("{episode}_rust.mp4"));
            cmd_produce(
                paths,
                episode,
                Some(&plan_path),
                None,
                Some(&out_mp4),
                width,
                is_portrait,
                show_subs,
                show_graphics,
                false,
                None,
                None,
                false,
                encoder,
            )?;
            let (w, _) = resolve_dimensions(width, is_portrait, false)?;
            let work_dir = paths.episode_work(episode).join(format!("rust_{w}"));
            let ref_mp4 = paths.media.join("clips").join("parte_01.mp4");
            let cmp_ref = if compare && ref_mp4.is_file() { Some(ref_mp4.as_path()) } else { None };
            cmd_qa(&out_mp4, None, Some(&work_dir), is_portrait, strict_qa, false, cmp_ref)?;
            return Ok(());
        }
        cmd_render3d(
            paths,
            episode,
            Some(&plan_path),
            width,
            is_portrait,
            samples,
            false,
            None,
            resume,
            save,
            false,
            BackendArg::Blender,
            encoder,
            blender,
        )?;
    }

    let (w, _) = resolve_dimensions(width, is_portrait, false)?;
    let frames_dir = resolve_frames_dir(paths, episode, None, w);
    let out_mp4 = paths.media.join(format!("{episode}_rust.mp4"));

    cmd_compose(
        paths,
        episode,
        Some(&frames_dir),
        None,
        Some(&out_mp4),
        Some(w),
        is_portrait,
        None,
        show_subs,
        show_graphics,
        encoder,
        24,
    )?;

    let ref_mp4 = paths.media.join("clips").join("parte_01.mp4");
    let cmp_ref = if compare && ref_mp4.is_file() {
        Some(ref_mp4.as_path())
    } else {
        None
    };
    cmd_qa(
        &out_mp4,
        None,
        Some(&frames_dir),
        is_portrait,
        strict_qa,
        false,
        cmp_ref,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_episode_only_uses_parts_that_exist() {
        let root = std::env::temp_dir().join(format!("xrust3d_init_{}", std::process::id()));
        for portrait in [false, true] {
            let paths = StudioPaths::discover(Some(&root)).unwrap();
            cmd_init(&paths, "nuevo", portrait, 4).unwrap();
            let schema: serde_json::Value = serde_json::from_slice(
                &std::fs::read(paths.episode_source("nuevo").join("plan.v1.schema.json")).unwrap()
            ).unwrap();
            assert_eq!(schema["properties"]["schema_version"]["const"], 1);
            let ir = compile_plan(&paths.episode_source("nuevo").join("plan.json"), &paths.episodes).unwrap();
            for st in &ir.stages {
                xrust3d_render3d::worlds::build_stage(&st.name, Default::default(), &st.components, &ir.sky_color, 1.0, &paths.public_assets, &mut Vec::new(), &ir.models).unwrap();
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
