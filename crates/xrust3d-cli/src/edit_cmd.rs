use crate::EncoderArg;
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};
use std::process::Command;
use xrust3d_core::StudioPaths;
use xrust3d_edit::{
    edit_catalog_json, generate_auto_edit, inspect_path, keep_copy, render_edit_board,
    render_edit_preview_png, render_edit_to_mp4, validate_edit_file, AutoEditOptions,
};
use xrust3d_qa::{audit_video, QaThresholds};

#[derive(Subcommand)]
pub enum EditCommand {
    /// Muestra el catálogo completo de LUTs, transiciones GPU, layouts, gráficos, subtítulos y SFX
    Catalog {
        #[arg(long)]
        json: bool,
    },

    /// Genera un proyecto `edit.json` estilo Premiere desde un video principal + B-roll + música + subtítulos
    Auto {
        /// Video principal (tú hablando a cámara / A-roll)
        #[arg(long)]
        main: PathBuf,
        /// Clips o carpeta(s) de B-roll / imágenes de apoyo (repetible o separado por comas)
        #[arg(long, value_delimiter = ',')]
        broll: Vec<PathBuf>,
        /// Pista de música de fondo opcional
        #[arg(long)]
        music: Option<PathBuf>,
        /// Archivo de palabras/subtítulos del video principal (`words.json`, Whisper JSON, `.srt` o `.vtt`)
        #[arg(long)]
        words: Option<PathBuf>,
        /// Ruta donde guardar `edit.json` (por defecto `./edit.json`)
        #[arg(long, default_value = "edit.json")]
        out: PathBuf,
        /// Nombre del proyecto
        #[arg(long)]
        name: Option<String>,
        /// Formato vertical 9:16 (1080x1920)
        #[arg(long)]
        portrait: bool,
        /// FPS de salida (por defecto 30)
        #[arg(long, default_value_t = 30)]
        fps: u32,
        /// Estilo editorial: youtube | shorts | documentary
        #[arg(long, default_value = "youtube")]
        style: String,
        /// Desactiva el recorte automático de silencios muertos
        #[arg(long)]
        no_cut_silences: bool,
        /// Umbral dB para detectar voz (por defecto -34.0)
        #[arg(long, default_value_t = -34.0)]
        silence_db: f64,
        /// Duración mínima de silencio en segundos para cortar (por defecto 0.48)
        #[arg(long, default_value_t = 0.48)]
        min_silence: f64,
        /// Nombre del presentador para lower-third de entrada
        #[arg(long)]
        speaker: Option<String>,
        /// Rol/subtítulo del presentador en el lower-third
        #[arg(long)]
        role: Option<String>,
    },

    /// Escribe el esquema de `edit.json`: todos los campos, su valor por defecto y para qué sirven
    Schema,

    /// Valida un `edit.json` (archivos, LUTs, cortes, audio, remapeo de subtítulos y avisos de ritmo) sin abrir GPU
    Validate {
        edit: PathBuf,
        #[arg(long)]
        json: bool,
    },

    /// Genera una hoja de contacto rápida en GPU del montaje editado para inspección visual
    Board {
        edit: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        cols: u32,
        #[arg(long, default_value_t = 3)]
        rows: u32,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
    },

    /// Renderiza un único fotograma del montaje `edit.json` a PNG para revisión rápida
    Preview {
        edit: PathBuf,
        #[arg(long, default_value_t = 0)]
        frame: u32,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
    },

    /// Renderiza el montaje completo en GPU (wgpu + LUTs + resvg + audio -14.5 LUFS + NVENC/x264 MP4)
    Render {
        edit: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long, value_enum, default_value_t = EncoderArg::Auto)]
        encoder: EncoderArg,
        #[arg(long)]
        no_subs: bool,
        #[arg(long)]
        no_graficos: bool,
        /// Ejecuta auditoría QA automática sobre el MP4 resultante
        #[arg(long)]
        qa: bool,
    },
}

pub fn run_inspect(
    target: &Path,
    silences: bool,
    silence_db: f64,
    min_silence: f64,
    sheets: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let report = inspect_path(target, silences, silence_db, min_silence, sheets)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "[INSPECT] {} ({} archivo(s))",
        report.root, report.count
    );
    for a in &report.assets {
        println!(
            "  - {:<24} {:<6} {}x{} @ {:.2}fps | {:.2}s | audio={}",
            a.id,
            a.info.kind,
            a.info.width,
            a.info.height,
            a.info.fps,
            a.info.duration_secs,
            a.info.has_audio
        );
        if let Some(sp) = &a.speech {
            println!(
                "      voz: {:.0}% ({} segmentos, {} silencios, rms={:.1} dB, peak={:.1} dB)",
                sp.speech_ratio * 100.0,
                sp.speech_segments.len(),
                sp.silence_gaps.len(),
                sp.avg_rms_db,
                sp.peak_db
            );
        }
        if let Some(sh) = &a.contact_sheet {
            println!("      hoja: {sh}");
        }
    }
    Ok(())
}

pub fn run_edit(cmd: EditCommand, paths: Option<&StudioPaths>) -> Result<()> {
    let studio_root = paths.map(|p| p.root.as_path());
    match cmd {
        EditCommand::Catalog { json } => {
            let cat = edit_catalog_json();
            if json {
                println!("{}", serde_json::to_string_pretty(&cat)?);
            } else {
                println!("=== xrust3d-edit — Catálogo NLE GPU ===");
                println!("Fuentes     : video, image, color, scene3d (plan.json de xrust3d)");
                println!("Layouts     : full, pip_top_right/left, pip_bottom_right/left, split_left/right/top/bottom, center_card, o {{x,y,w,h}}");
                println!("Fit         : cover, contain, stretch, blur_fill");
                println!("Transiciones: crossfade, dip_black, dip_white, whip_left/right/up/down, zoom_push/pull, slide_*, wipe_*, circle_open, flash");
                println!("LUTs 3D     : clean_pro, teal_orange, film_warm, moody_cinema, vivid_pop, bw_high_contrast + cualquier .cube");
                println!("Gráficos 2D : title, lower_third, callout, chapter, badge, progress_bar, svg + ayudas.json");
                println!("Subtítulos  : karaoke, pop, cinema, box (words.json, Whisper JSON, .srt, .vtt + remapeo automático)");
                println!("SFX nativos : whoosh, whoosh_fast, swoosh, pop, riser, boom, chime, tick, shutter");
                println!("\nUsa `xrust3d edit catalog --json` para ver todos los parámetros.");
            }
            Ok(())
        }

        EditCommand::Auto {
            main,
            broll,
            music,
            words,
            out,
            name,
            portrait,
            fps,
            style,
            no_cut_silences,
            silence_db,
            min_silence,
            speaker,
            role,
        } => {
            let mut broll_files = Vec::new();
            for item in broll {
                if item.is_dir() {
                    let mut entries: Vec<PathBuf> = std::fs::read_dir(&item)?
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.is_file() && xrust3d_edit::media::is_media_file(p))
                        .collect();
                    entries.sort();
                    broll_files.extend(entries);
                } else if item.is_file() {
                    broll_files.push(item);
                } else {
                    bail!("B-roll no encontrado: {}", item.display());
                }
            }

            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let base_dir = out
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .canonicalize()
                .unwrap_or_else(|_| PathBuf::from("."));

            let proj_name = name.unwrap_or_else(|| {
                main.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("proyecto_edit")
                    .to_string()
            });

            let opts = AutoEditOptions {
                name: proj_name,
                main_video: main.canonicalize().unwrap_or(main),
                broll: broll_files
                    .into_iter()
                    .map(|p| p.canonicalize().unwrap_or(p))
                    .collect(),
                music: music.map(|p| p.canonicalize().unwrap_or(p)),
                words_file: words.map(|p| p.canonicalize().unwrap_or(p)),
                portrait,
                fps,
                style,
                cut_silences: !no_cut_silences,
                silence_db,
                min_silence_secs: min_silence,
                speaker_name: speaker,
                speaker_role: role,
            };
            let proj = generate_auto_edit(&opts, &base_dir)?;
            if let Some(copy) = keep_copy(&out)? {
                println!("[OK] El proyecto que había queda guardado en {}", copy.display());
            }
            std::fs::write(&out, serde_json::to_string_pretty(&proj)?)?;
            println!(
                "[OK] edit.json generado en {} ({} fuentes, {} clips, {} gráficos)",
                out.display(),
                proj.sources.len(),
                proj.clips.len(),
                proj.graphics.len()
            );
            Ok(())
        }

        EditCommand::Schema => {
            print!("{}", xrust3d_edit::EDIT_SCHEMA);
            Ok(())
        }

        EditCommand::Validate { edit, json } => {
            let (_, rep) = validate_edit_file(&edit, studio_root)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "[OK] {} | {}x{} @ {}fps | {:.2}s ({}f) | {} fuentes, {} clips, {} transiciones, {} gráficos, {} palabras | {:.1} cortes/min",
                    rep.name,
                    rep.width,
                    rep.height,
                    rep.fps,
                    rep.duration_secs,
                    rep.total_frames,
                    rep.source_count,
                    rep.clip_count,
                    rep.transition_count,
                    rep.graphic_count,
                    rep.word_count,
                    rep.cuts_per_min
                );
                for w in &rep.warnings {
                    println!("  [WARN] {w}");
                }
            }
            Ok(())
        }

        EditCommand::Board {
            edit,
            out,
            cols,
            rows,
            no_subs,
            no_graficos,
        } => {
            let out_jpg = out.unwrap_or_else(|| edit.with_extension("board.jpg"));
            let saved = render_edit_board(
                &edit,
                &out_jpg,
                cols,
                rows,
                !no_graficos,
                !no_subs,
                studio_root,
            )?;
            println!("[OK] Storyboard NLE -> {}", saved.display());
            Ok(())
        }

        EditCommand::Preview {
            edit,
            frame,
            out,
            width,
            no_subs,
            no_graficos,
        } => {
            let out_png = out.unwrap_or_else(|| {
                edit.with_file_name(format!("preview_f{frame:04}.png"))
            });
            let saved = render_edit_preview_png(
                &edit,
                frame,
                &out_png,
                width,
                !no_graficos,
                !no_subs,
                studio_root,
            )?;
            println!("[OK] Preview f{frame} -> {}", saved.display());
            Ok(())
        }

        EditCommand::Render {
            edit,
            out,
            width,
            encoder,
            no_subs,
            no_graficos,
            qa,
        } => {
            if matches!(encoder, EncoderArg::Alpha | EncoderArg::Graphics) {
                anyhow::bail!("Usa produce para exportar capas MOV");
            }
            let out_mp4 = out.unwrap_or_else(|| edit.with_extension("mp4"));
            let exe = std::env::current_exe().context("No se pudo ubicar binario xrust3d")?;
            let root_owned = studio_root.map(Path::to_path_buf);

            let mut render_3d_clip = |plan_path: &Path,
                                      episode: Option<&str>,
                                      cache_mp4: &Path,
                                      w: u32,
                                      _h: u32,
                                      portrait: bool|
             -> Result<()> {
                let ep = episode
                    .map(String::from)
                    .or_else(|| {
                        plan_path
                            .parent()
                            .and_then(|p| p.file_name())
                            .and_then(|s| s.to_str())
                            .map(String::from)
                    })
                    .unwrap_or_else(|| "scene3d_clip".to_string());
                println!(
                    "[xrust3d-edit] Renderizando escena 3D incrustada '{}' -> {}",
                    plan_path.display(),
                    cache_mp4.display()
                );
                let mut cmd = Command::new(&exe);
                if let Some(r) = &root_owned {
                    cmd.arg("--root").arg(r);
                }
                cmd.args(["produce", &ep, "--plan"])
                    .arg(plan_path)
                    .arg("--out")
                    .arg(cache_mp4)
                    .arg("--width")
                    .arg(w.to_string())
                    .arg("--encoder")
                    .arg(match encoder { EncoderArg::Auto => "auto", EncoderArg::Nvenc => "nvenc", EncoderArg::X264 => "x264", EncoderArg::Lossless => "lossless", EncoderArg::Master10 => "master10", EncoderArg::Alpha | EncoderArg::Graphics => anyhow::bail!("Usa produce para exportar capas MOV") })
                    .arg("--skip-validate");
                if portrait {
                    cmd.arg("--portrait");
                }
                let st = cmd.status().context("Error lanzando subproceso 3D xrust3d")?;
                if !st.success() {
                    bail!("Falló el render de la escena 3D '{}'", plan_path.display());
                }
                Ok(())
            };

            let rep = render_edit_to_mp4(
                &edit,
                &out_mp4,
                width,
                encoder.into(),
                !no_graficos,
                !no_subs,
                studio_root,
                Some(&mut render_3d_clip),
            )?;
            println!(
                "[OK] EDITADO EN GPU ({}): {} | {}x{} @ {}fps | {}f en {:.2}s ({:.1} fps) | {:.2} MB | LUFS={:.2} peak={:.2} dBFS",
                rep.gpu_adapter,
                rep.output_mp4,
                rep.width,
                rep.height,
                rep.fps,
                rep.frames_rendered,
                rep.elapsed_secs,
                rep.effective_fps,
                rep.output_bytes as f64 / (1024.0 * 1024.0),
                rep.master_lufs,
                rep.peak_db
            );
            for w in &rep.warnings {
                println!("  [WARN] {w}");
            }

            if qa {
                let mut th = QaThresholds::default();
                th.check_rhythm = false;
                let qa_rep = audit_video(Path::new(&rep.output_mp4), None, &th, rep.height > rep.width)?;
                println!(
                    "[QA] {}x{} @ {} | {:.2}s | motion={:.2} | cuts={} ({:.1}/min) | luma={:.1} std={:.1} | black={} blown={}",
                    qa_rep.width,
                    qa_rep.height,
                    qa_rep.fps,
                    qa_rep.duration_secs,
                    qa_rep.avg_sec_delta,
                    qa_rep.cuts_detected,
                    qa_rep.cuts_per_min,
                    qa_rep.avg_luma,
                    qa_rep.avg_std,
                    qa_rep.black_frames,
                    qa_rep.blown_frames
                );
                if !qa_rep.failures.is_empty() {
                    for f in &qa_rep.failures {
                        println!("  [QA-WARN] {f}");
                    }
                } else {
                    println!("[QA-PASS] 0 fallos.");
                }
            }
            Ok(())
        }
    }
}
