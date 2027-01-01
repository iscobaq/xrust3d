//! `xrust3d ropero` — Authentic Roblox Wardrobe Catalog, Asset Importer (`.png`, `.glb`, `.obj`,
//! `.mesh`, `.rbxmx`, `.rbxm`, `--id`), Batch Cast Generator (`lote`), and Visual QA (`probar`).

pub mod fashion;
pub mod glb_writer;
pub mod pack;
pub mod roblox;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Subcommand};
use glb_writer::{GlbBuilder, GlbMaterial};
use roblox::{
    download_roblox_asset, extract_asset_id, parse_obj, parse_rbxm, parse_rbxmx,
    parse_roblox_mesh, roblox_mesh_to_glb, RobloxAccessoryMeta,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use xrust3d_core::{compile_plan, StudioPaths};
use xrust3d_render3d::Render3dEngine;

const CATALOG_REL: &str = "assets/wardrobe/catalog.json";

#[derive(Args, Debug)]
pub struct Cmd {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// Crea el catálogo de vestuario Roblox y genera el paquete inicial de camisas, pantalones, cabellos y accesorios.
    Inicializar {
        /// Regenera los archivos iniciales aunque ya existan.
        #[arg(long)]
        forzar: bool,
    },

    /// Lista las prendas, cabellos y accesorios instalados en `assets/wardrobe/catalog.json`.
    Lista {
        /// Filtra por tipo: shirt, pants, tshirt, hair, hat, face, back, neck, waist, all.
        #[arg(long, default_value = "all")]
        tipo: String,
        /// Devuelve el catálogo en JSON.
        #[arg(long)]
        json: bool,
    },

    /// Instala una prenda o accesorio (.png, .glb, .obj, .mesh, .rbxmx, .rbxm o --id de Roblox).
    Instalar {
        /// Archivo a instalar (.png, .glb, .obj, .mesh, .rbxmx, .rbxm).
        archivo: Option<PathBuf>,
        /// Uno o varios IDs numéricos de Roblox (p.ej. --id 12875433848 --id 13935855895).
        #[arg(long)]
        id: Vec<u64>,
        /// Categoría: auto, shirt, pants, tshirt, hair, hat, face, back, neck, waist.
        #[arg(long, default_value = "auto")]
        tipo: String,
        /// Attachment de Roblox (HairAttachment, HatAttachment, FaceFrontAttachment, BodyBackAttachment, NeckAttachment, etc.).
        #[arg(long)]
        slot: Option<String>,
        /// Nombre identificador en el catálogo (sin espacios).
        #[arg(long)]
        nombre: Option<String>,
        /// Etiquetas separadas por coma (p.ej. ciudad,escuela,fem).
        #[arg(long)]
        tags: Option<String>,
        /// Escala multiplicadora adicional (por defecto 1.0).
        #[arg(long, default_value_t = 1.0)]
        escala: f32,
        /// Pivote en el motor: origin, center o bottom.
        #[arg(long)]
        pivot: Option<String>,
        /// Malla .mesh o .obj externa (útil al importar .rbxmx/.rbxm exportados sin descarga).
        #[arg(long)]
        mesh: Option<PathBuf>,
        /// Textura .png/.jpg externa para .obj, .mesh o .rbxmx.
        #[arg(long)]
        textura: Option<PathBuf>,
        /// Intenta descargar automáticamente las mallas/texturas referenciadas por un .rbxmx/.rbxm.
        #[arg(long)]
        descargar: bool,
    },

    /// Genera un reparto completo de N personajes Roblox únicos en un solo paso (y opcionalmente saca foto grupal).
    Lote {
        /// Número de personajes a crear.
        #[arg(long, default_value_t = 8)]
        cantidad: usize,
        /// Estilo del reparto: mixto, ciudad, escuela, verano, formal.
        #[arg(long, default_value = "mixto")]
        estilo: String,
        /// Semilla determinista para repetir o variar el reparto.
        #[arg(long, default_value_t = 42)]
        semilla: u64,
        /// Prefijo de nombre para los personajes (p.ej. Vecino -> Vecino_01, Vecino_02...).
        #[arg(long, default_value = "Persona")]
        prefijo: String,
        /// Nombre del escenario en el JSON resultante.
        #[arg(long, default_value = "Escena")]
        set: String,
        /// Ruta donde guardar el reparto JSON (si se omite, imprime en stdout).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Si se indica, renderiza una foto grupal de todo el reparto en un plató limpio.
        #[arg(long)]
        foto: Option<PathBuf>,
        /// Ancho en píxeles de la foto grupal.
        #[arg(long, default_value_t = 1440)]
        width: u32,
    },

    /// Renderiza una escena de control de calidad probando todos los tipos de ropa, articulaciones y accesorios.
    Probar {
        /// Archivo PNG de salida para inspeccionar el resultado.
        #[arg(long, default_value = "videos/fotos/ropero_qa.png")]
        out: PathBuf,
        /// Ancho en píxeles de la foto QA.
        #[arg(long, default_value_t = 1440)]
        width: u32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Catalog {
    pub version: u32,
    pub items: BTreeMap<String, CatalogEntry>,
}

impl Default for Catalog {
    fn default() -> Self {
        Self {
            version: 1,
            items: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub label: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    pub file: String,
    #[serde(default = "default_pivot")]
    pub pivot: String,
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default, skip_serializing_if = "is_zero3")]
    pub offset: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    #[serde(default)]
    pub tintable: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

fn default_pivot() -> String { "origin".into() }
fn default_one() -> f32 { 1.0 }
fn is_zero3(v: &[f32; 3]) -> bool { *v == [0.0, 0.0, 0.0] }

pub fn load_catalog(root: &Path) -> Result<Catalog> {
    let p = root.join(CATALOG_REL);
    if !p.is_file() {
        return Ok(Catalog::default());
    }
    let text = std::fs::read_to_string(&p)
        .with_context(|| format!("No se pudo leer {}", p.display()))?;
    serde_json::from_str(&text).with_context(|| format!("Catálogo inválido: {}", p.display()))
}

pub fn save_catalog(root: &Path, cat: &Catalog) -> Result<()> {
    let p = root.join(CATALOG_REL);
    if let Some(par) = p.parent() {
        std::fs::create_dir_all(par)?;
    }
    let text = serde_json::to_string_pretty(cat)?;
    std::fs::write(&p, text)?;
    Ok(())
}

pub fn run(paths: &StudioPaths, cmd: Cmd) -> Result<()> {
    match cmd.action {
        Action::Inicializar { forzar } => cmd_inicializar(&paths.root, forzar),
        Action::Lista { tipo, json } => cmd_lista(&paths.root, &tipo, json),
        Action::Instalar {
            archivo,
            id,
            tipo,
            slot,
            nombre,
            tags,
            escala,
            pivot,
            mesh,
            textura,
            descargar,
        } => {
            if !id.is_empty() {
                let mut ok_count = 0usize;
                for (k, asset_id) in id.iter().enumerate() {
                    let custom_name = if id.len() == 1 {
                        nombre.clone()
                    } else {
                        nombre.as_ref().map(|n| format!("{n}_{}", k + 1))
                    };
                    match cmd_instalar(
                        &paths.root,
                        None,
                        Some(*asset_id),
                        &tipo,
                        slot.as_deref(),
                        custom_name.as_deref(),
                        tags.as_deref(),
                        escala,
                        pivot.as_deref(),
                        mesh.as_deref(),
                        textura.as_deref(),
                        true,
                    ) {
                        Ok(()) => ok_count += 1,
                        Err(e) if id.len() > 1 => {
                            eprintln!("⚠ Saltando ID {asset_id}: {e}");
                        }
                        Err(e) => return Err(e),
                    }
                }
                ensure!(ok_count > 0, "Ninguno de los {} IDs pudo instalarse.", id.len());
                Ok(())
            } else {
                cmd_instalar(
                    &paths.root,
                    archivo.as_deref(),
                    None,
                    &tipo,
                    slot.as_deref(),
                    nombre.as_deref(),
                    tags.as_deref(),
                    escala,
                    pivot.as_deref(),
                    mesh.as_deref(),
                    textura.as_deref(),
                    descargar,
                )
            }
        }
        Action::Lote {
            cantidad,
            estilo,
            semilla,
            prefijo,
            set,
            out,
            foto,
            width,
        } => cmd_lote(paths, cantidad, &estilo, semilla, &prefijo, &set, out.as_deref(), foto.as_deref(), width),
        Action::Probar { out, width } => cmd_probar(paths, &out, width),
    }
}

pub fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_alphanumeric() {
            out.push(low);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "item".into()
    } else {
        trimmed.to_string()
    }
}

fn slot_to_kind(slot: &str) -> &'static str {
    match slot {
        "HairAttachment" | "hair" => "hair",
        "HatAttachment" | "hat" => "hat",
        "FaceFrontAttachment" | "FaceCenterAttachment" | "face" | "head" => "face",
        "BodyBackAttachment" | "back" => "back",
        "NeckAttachment" | "neck" => "neck",
        "WaistCenterAttachment" | "waist" => "waist",
        "BodyFrontAttachment" | "front" => "front",
        "RightShoulderAttachment" | "LeftShoulderAttachment" | "shoulderL" | "shoulderR" => "shoulder",
        _ => "hat",
    }
}

fn kind_to_default_slot(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "hair" => "HairAttachment",
        "hat" => "HatAttachment",
        "face" => "FaceFrontAttachment",
        "back" => "BodyBackAttachment",
        "neck" => "NeckAttachment",
        "waist" => "WaistCenterAttachment",
        "front" => "BodyFrontAttachment",
        "shoulder" => "RightShoulderAttachment",
        _ => return None,
    })
}

fn kind_subdir(kind: &str) -> &'static str {
    match kind {
        "shirt" => "shirts",
        "pants" => "pants",
        "tshirt" => "tshirts",
        "hair" => "hair",
        "hat" => "hats",
        "face" => "face",
        "back" => "back",
        "neck" => "neck",
        "waist" => "waist",
        _ => "accessories",
    }
}

fn cmd_inicializar(root: &Path, force: bool) -> Result<()> {
    let mut cat = load_catalog(root)?;
    let pack_items = pack::generate_starter_pack(root, force)?;
    for p in &pack_items {
        cat.items.insert(
            p.id.to_string(),
            CatalogEntry {
                id: p.id.to_string(),
                label: p.label.to_string(),
                kind: p.kind.to_string(),
                slot: p.slot.map(String::from),
                file: p.rel_path.clone(),
                pivot: p.pivot.to_string(),
                scale: 1.0,
                offset: [0.0; 3],
                width: None,
                tintable: p.tintable,
                tags: p.tags.iter().map(|s| s.to_string()).collect(),
                source: Some("starter-pack".into()),
            },
        );
    }

    // Also auto-register existing studio hats in `assets/models/ropa/*.glb` if present!
    // Studio hats in ropa.py are authored relative to head center z=0.30, so on HatAttachment (z=0.605)
    // offset=[0, 0, -0.305] seats them at the exact designed millimeter while still hiding built-in hats!
    let ropa_dir = root.join("assets/models/ropa");
    let studio_hats: [(&str, &str, &str); 10] = [
        ("boina_naranja.glb", "ropa_boina_naranja", "Boina naranja del estudio"),
        ("boina_verde.glb", "ropa_boina_verde", "Boina verde del estudio"),
        ("casco.glb", "ropa_casco_caballero", "Casco medieval del estudio"),
        ("chef.glb", "ropa_gorro_chef", "Gorro de chef del estudio"),
        ("copa_naranja.glb", "ropa_sombrero_copa_naranja", "Sombrero de copa naranja"),
        ("copa_verde.glb", "ropa_sombrero_copa_verde", "Sombrero de copa verde"),
        ("obra_amarillo.glb", "ropa_casco_obra_amarillo", "Casco de obra amarillo"),
        ("obra_blanco.glb", "ropa_casco_obra_blanco", "Casco de obra blanco"),
        ("paja.glb", "ropa_sombrero_paja", "Sombrero de paja del estudio"),
        ("panuelo.glb", "ropa_panuelo", "Pañuelo de cabeza del estudio"),
    ];
    let mut extra_count = 0usize;
    for (fname, id, label) in studio_hats {
        if ropa_dir.join(fname).is_file() {
            cat.items.insert(id.into(), CatalogEntry {
                id: id.into(),
                label: label.into(),
                kind: "hat".into(),
                slot: Some("HatAttachment".into()),
                file: format!("assets/models/ropa/{fname}"),
                pivot: "origin".into(),
                scale: 1.0,
                offset: [0.0, 0.0, -0.305],
                width: None,
                tintable: false,
                tags: vec!["estudio".into(), "mixto".into()],
                source: Some("studio-ropa".into()),
            });
            extra_count += 1;
        }
    }

    // Auto-register curated Blender/UGC sculpted Roblox hairs in `assets/wardrobe/hair/` if present!
    // Authored in Bone::Head space, so offset=[0, -0.035, -0.465] seats them on HairAttachment with mm precision.
    let hair_dir = root.join("assets/wardrobe/hair");
    let pro_hairs: [(&str, &str, &str, f32, bool, &[&str]); 12] = [
        ("baku_hair_hero_curtains.glb",     "ugc_hero_curtains",   "Cabello UGC cortina castaño",     1.02, false, &["pro_ugc", "masc", "mixto", "ciudad", "escuela"]),
        ("baku_hair_isco_white.glb",        "ugc_anime_fluffy",    "Cabello UGC anime esponjoso",     0.96, true,  &["pro_ugc", "masc", "mixto", "ciudad", "verano"]),
        ("baku_hair_queen_royal_waves.glb", "ugc_royal_waves",     "Cabello UGC ondas largas",        1.00, false, &["pro_ugc", "fem", "hat_ok", "mixto", "escuela", "formal"]),
        ("baku_hair_ulises_silver.glb",     "ugc_spiky_anime",     "Cabello UGC puntas anime pro",    0.94, true,  &["pro_ugc", "masc", "mixto", "ciudad", "verano"]),
        ("baku_hair_vargas_grey.glb",       "ugc_side_part",       "Cabello UGC peinado de lado",     1.02, true,  &["pro_ugc", "masc", "hat_ok", "mixto", "formal", "ciudad"]),
        ("gfx_hair_afro_curls.glb",         "ugc_afro_curls",      "Cabello UGC afro rizado pro",     0.98, true,  &["pro_ugc", "masc", "fem", "mixto", "ciudad", "verano"]),
        ("gfx_hair_tousled_blonde.glb",     "ugc_tousled_blonde",  "Cabello UGC despeinado rubio",    1.00, false, &["pro_ugc", "masc", "mixto", "verano", "escuela"]),
        ("gfx_hair_tousled_boy.glb",        "ugc_tousled_brown",   "Cabello UGC despeinado castaño",  1.00, false, &["pro_ugc", "masc", "mixto", "ciudad", "escuela"]),
        ("gfx_hair_wavy_bun_girl.glb",      "ugc_wavy_bun_blonde", "Cabello UGC chongo ondulado",     0.98, false, &["pro_ugc", "fem", "mixto", "verano", "ciudad"]),
        ("pro_hair_boy_fluffy.glb",         "ugc_boy_short_dark",  "Cabello UGC corto oscuro",        0.96, false, &["pro_ugc", "masc", "hat_ok", "mixto", "ciudad", "formal"]),
        ("rocco_hair_ugc.glb",              "ugc_classic_black",   "Cabello UGC clásico negro",       1.02, false, &["pro_ugc", "masc", "fem", "hat_ok", "mixto", "escuela", "ciudad"]),
        ("teacher_hair_ugc.glb",            "ugc_bun_brown",       "Cabello UGC moño castaño",        1.02, false, &["pro_ugc", "fem", "mixto", "escuela", "formal"]),
    ];
    for (fname, id, label, scale, tintable, tags) in pro_hairs {
        if hair_dir.join(fname).is_file() {
            cat.items.insert(id.into(), CatalogEntry {
                id: id.into(),
                label: label.into(),
                kind: "hair".into(),
                slot: Some("HairAttachment".into()),
                file: format!("assets/wardrobe/hair/{fname}"),
                pivot: "origin".into(),
                scale,
                offset: [0.0, -0.035, -0.465],
                width: None,
                tintable,
                tags: tags.iter().map(|s| s.to_string()).collect(),
                source: Some("roblox-ugc-pro".into()),
            });
            extra_count += 1;
        }
    }

    save_catalog(root, &cat)?;
    println!(
        "✓ Ropero Roblox listo: {} artículos base + {} sombreros del estudio ({} total en {CATALOG_REL})",
        pack_items.len(),
        extra_count,
        cat.items.len()
    );
    Ok(())
}

fn cmd_lista(root: &Path, tipo: &str, as_json: bool) -> Result<()> {
    let cat = load_catalog(root)?;
    let filtered: Vec<&CatalogEntry> = cat
        .items
        .values()
        .filter(|e| tipo == "all" || e.kind.eq_ignore_ascii_case(tipo))
        .collect();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&filtered)?);
        return Ok(());
    }
    if filtered.is_empty() {
        println!("No hay prendas instaladas (tipo='{tipo}'). Ejecuta: xrust3d ropero inicializar");
        return Ok(());
    }
    let mut by_kind: BTreeMap<&str, Vec<&CatalogEntry>> = BTreeMap::new();
    for e in filtered {
        by_kind.entry(e.kind.as_str()).or_default().push(e);
    }
    for (k, list) in by_kind {
        println!("\n[{}] ({})", k.to_uppercase(), list.len());
        for e in list {
            let slot_str = e.slot.as_deref().unwrap_or("classic-uv");
            let tint_str = if e.tintable { " [tintable]" } else { "" };
            println!("  {:28} {:22} {}{}", e.id, slot_str, e.file, tint_str);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_instalar(
    root: &Path,
    archivo: Option<&Path>,
    id: Option<u64>,
    tipo: &str,
    slot_opt: Option<&str>,
    nombre_opt: Option<&str>,
    tags_opt: Option<&str>,
    escala: f32,
    pivot_opt: Option<&str>,
    mesh_override: Option<&Path>,
    textura_override: Option<&Path>,
    descargar: bool,
) -> Result<()> {
    let tmp_dir = std::env::temp_dir().join(format!("xrust3d_ropero_{}", std::process::id()));
    let mut downloaded_file: Option<PathBuf> = None;

    let src_path: PathBuf = match (archivo, id) {
        (Some(p), _) => p.to_path_buf(),
        (None, Some(asset_id)) => {
            std::fs::create_dir_all(&tmp_dir)?;
            let raw_dl = tmp_dir.join(format!("asset_{asset_id}.bin"));
            download_roblox_asset(asset_id, &raw_dl)?;
            let bytes = std::fs::read(&raw_dl)?;
            let ext = detect_downloaded_ext(&bytes);
            let typed = tmp_dir.join(format!("roblox_{asset_id}.{ext}"));
            std::fs::rename(&raw_dl, &typed)?;
            downloaded_file = Some(typed.clone());
            typed
        }
        (None, None) => bail!("Indica un archivo (.png/.glb/.obj/.mesh/.rbxmx/.rbxm) o --id <RobloxAssetId>"),
    };

    ensure!(src_path.is_file(), "Archivo no encontrado: {}", src_path.display());
    let ext = src_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let tags: Vec<String> = tags_opt
        .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_else(|| vec!["custom".into(), "mixto".into()]);

    let mut cat = load_catalog(root)?;
    let mut installed = Vec::new();

    match ext.as_str() {
        "png" => {
            let (w, h) = image::image_dimensions(&src_path)
                .with_context(|| format!("PNG inválido: {}", src_path.display()))?;
            let resolved_kind = if tipo != "auto" {
                tipo.to_string()
            } else if (w, h) == (585, 559) {
                let low = src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if low.contains("pant") || low.contains("jean") || low.contains("short") || low.contains("falda") {
                    "pants".into()
                } else {
                    "shirt".into()
                }
            } else if w == h && w <= 4096 {
                "tshirt".into()
            } else {
                bail!("Tamaño PNG {w}x{h} no válido para ropa Roblox (usa 585x559 para camisa/pantalón o cuadrado hasta 4096 para camiseta).");
            };
            if resolved_kind == "shirt" || resolved_kind == "pants" {
                ensure!((w, h) == (585, 559), "Camisas y pantalones Roblox deben medir 585x559 (recibido {w}x{h}).");
            } else if resolved_kind == "tshirt" {
                ensure!(w == h && w > 0 && w <= 4096, "Camisetas T-Shirt deben ser cuadradas hasta 4096x4096 (recibido {w}x{h}).");
            }
            let slug = slugify(nombre_opt.unwrap_or_else(|| src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("prenda")));
            let rel = format!("assets/wardrobe/{}/{slug}.png", kind_subdir(&resolved_kind));
            let dst = root.join(&rel);
            if let Some(p) = dst.parent() { std::fs::create_dir_all(p)?; }
            std::fs::copy(&src_path, &dst)?;
            cat.items.insert(slug.clone(), CatalogEntry {
                id: slug.clone(),
                label: slug.replace('_', " "),
                kind: resolved_kind,
                slot: None,
                file: rel.clone(),
                pivot: "origin".into(),
                scale: 1.0,
                offset: [0.0; 3],
                width: None,
                tintable: false,
                tags,
                source: Some(src_path.file_name().unwrap_or_default().to_string_lossy().into()),
            });
            installed.push((slug, rel));
        }
        "glb" => {
            let slot = slot_opt
                .map(String::from)
                .or_else(|| kind_to_default_slot(tipo).map(String::from))
                .unwrap_or_else(|| "HatAttachment".into());
            let resolved_kind = if tipo != "auto" { tipo.to_string() } else { slot_to_kind(&slot).into() };
            let slug = slugify(nombre_opt.unwrap_or_else(|| src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("accesorio")));
            let rel = format!("assets/wardrobe/{}/{slug}.glb", kind_subdir(&resolved_kind));
            let dst = root.join(&rel);
            if let Some(p) = dst.parent() { std::fs::create_dir_all(p)?; }
            std::fs::copy(&src_path, &dst)?;
            cat.items.insert(slug.clone(), CatalogEntry {
                id: slug.clone(),
                label: slug.replace('_', " "),
                kind: resolved_kind,
                slot: Some(slot),
                file: rel.clone(),
                pivot: pivot_opt.unwrap_or("origin").into(),
                scale: escala,
                offset: [0.0; 3],
                width: None,
                tintable: false,
                tags,
                source: Some(src_path.file_name().unwrap_or_default().to_string_lossy().into()),
            });
            installed.push((slug, rel));
        }
        "obj" | "mesh" => {
            let slot = slot_opt
                .map(String::from)
                .or_else(|| kind_to_default_slot(tipo).map(String::from))
                .unwrap_or_else(|| "HatAttachment".into());
            let resolved_kind = if tipo != "auto" { tipo.to_string() } else { slot_to_kind(&slot).into() };
            let slug = slugify(nombre_opt.unwrap_or_else(|| src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("accesorio")));
            let rel = format!("assets/wardrobe/{}/{slug}.glb", kind_subdir(&resolved_kind));
            let dst = root.join(&rel);
            let tex_bytes = load_optional_texture_png(textura_override, &src_path)?;
            if ext == "mesh" {
                let raw = std::fs::read(&src_path)?;
                let mesh = parse_roblox_mesh(&raw)?;
                let meta = RobloxAccessoryMeta {
                    name: slug.clone(),
                    attachment_name: slot.clone(),
                    ..Default::default()
                };
                roblox_mesh_to_glb(&mesh, &meta, escala, tex_bytes, &dst)?;
            } else {
                let text = std::fs::read_to_string(&src_path)?;
                let mut mesh = parse_obj(&text)?;
                for p in &mut mesh.positions {
                    p[0] *= escala;
                    p[1] *= escala;
                    p[2] *= escala;
                }
                let mat = if let Some(png) = tex_bytes {
                    GlbMaterial::textured(&slug, png, 0.55)
                } else {
                    GlbMaterial::matte(&slug, "e4e4ea", 0.55)
                };
                let mut gb = GlbBuilder::new();
                gb.add_gltf(mesh, mat);
                gb.write(&dst)?;
            }
            cat.items.insert(slug.clone(), CatalogEntry {
                id: slug.clone(),
                label: slug.replace('_', " "),
                kind: resolved_kind,
                slot: Some(slot),
                file: rel.clone(),
                pivot: pivot_opt.unwrap_or(if ext == "mesh" { "origin" } else { "center" }).into(),
                scale: 1.0,
                offset: [0.0; 3],
                width: None,
                tintable: false,
                tags,
                source: Some(src_path.file_name().unwrap_or_default().to_string_lossy().into()),
            });
            installed.push((slug, rel));
        }
        "rbxmx" | "rbxm" => {
            let pkg = if ext == "rbxmx" {
                let text = std::fs::read_to_string(&src_path)?;
                parse_rbxmx(&text)?
            } else {
                let raw = std::fs::read(&src_path)?;
                parse_rbxm(&raw)?
            };
            let base_dir = src_path.parent().unwrap_or_else(|| Path::new("."));
            // Install any Shirt / Pants / T-Shirt found inside the Roblox package
            for (kind, maybe_ref, pkg_name) in [
                ("shirt", pkg.shirt_id.as_deref(), pkg.shirt_name.as_deref()),
                ("pants", pkg.pants_id.as_deref(), pkg.pants_name.as_deref()),
                ("tshirt", pkg.tshirt_id.as_deref(), None),
            ] {
                let Some(raw_ref) = maybe_ref else { continue };
                if let Some(png_path) = resolve_local_or_download(raw_ref, base_dir, &["png", "jpg", "jpeg"], descargar, &tmp_dir)? {
                    let base_stem = nombre_opt
                        .or(pkg_name.filter(|s| !s.eq_ignore_ascii_case("shirt") && !s.eq_ignore_ascii_case("pants")))
                        .unwrap_or_else(|| src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("roblox"));
                    let slug = slugify(&format!("{base_stem}_{kind}"));
                    let rel = format!("assets/wardrobe/{}/{slug}.png", kind_subdir(kind));
                    let dst = root.join(&rel);
                    if let Some(p) = dst.parent() { std::fs::create_dir_all(p)?; }
                    let img = image::open(&png_path)?;
                    // Guarantee classic Roblox Shirt/Pants dimensions (585x559)
                    let final_img = if matches!(kind, "shirt" | "pants") && (img.width(), img.height()) != (585, 559) {
                        img.resize_exact(585, 559, image::imageops::FilterType::Lanczos3)
                    } else {
                        img
                    };
                    final_img.save(&dst)?;
                    let mut item_tags = tags.clone();
                    if id.is_some() && !item_tags.iter().any(|t| t == "roblox_classic") {
                        item_tags.push("roblox_classic".into());
                    }
                    cat.items.insert(slug.clone(), CatalogEntry {
                        id: slug.clone(),
                        label: slug.replace('_', " "),
                        kind: kind.into(),
                        slot: None,
                        file: rel.clone(),
                        pivot: "origin".into(),
                        scale: 1.0,
                        offset: [0.0; 3],
                        width: None,
                        tintable: false,
                        tags: item_tags,
                        source: id.map(|aid| format!("roblox:{aid}")).or_else(|| Some(raw_ref.to_string())),
                    });
                    installed.push((slug, rel));
                }
            }

            // Install every Accessory inside the Roblox package!
            for (idx, acc) in pkg.accessories.iter().enumerate() {
                let slot = slot_opt
                    .map(String::from)
                    .unwrap_or_else(|| acc.attachment_name.clone());
                let resolved_kind = if tipo != "auto" { tipo.to_string() } else { slot_to_kind(&slot).into() };
                let raw_name = if let Some(n) = nombre_opt {
                    if pkg.accessories.len() == 1 { n.to_string() } else { format!("{n}_{}", idx + 1) }
                } else if let Some(aid) = id {
                    if pkg.accessories.len() == 1 {
                        format!("{}_{aid}", acc.name)
                    } else {
                        format!("{}_{aid}_{}", acc.name, idx + 1)
                    }
                } else if pkg.accessories.len() == 1 {
                    acc.name.clone()
                } else {
                    format!("{}_{}", acc.name, idx + 1)
                };
                let slug = slugify(&raw_name);
                let mesh_file = if let Some(m) = mesh_override {
                    Some(m.to_path_buf())
                } else if let Some(mref) = acc.mesh_ref.as_deref() {
                    resolve_local_or_download(mref, base_dir, &["mesh", "obj", "glb"], descargar, &tmp_dir)?
                } else {
                    find_sibling(base_dir, &acc.name, &["mesh", "obj"])
                };

                let Some(mesh_path) = mesh_file else {
                    bail!(
                        "El accesorio Roblox '{}' (slot: {}) apunta a malla '{}' que no está en local. \
                         Coloca el archivo .mesh/.obj junto al .rbxmx, pásalo con --mesh <archivo>, o usa --descargar.",
                        acc.name,
                        slot,
                        acc.mesh_ref.as_deref().unwrap_or("(sin MeshId)")
                    );
                };

                let tex_file = if let Some(t) = textura_override {
                    Some(t.to_path_buf())
                } else if let Some(tref) = acc.texture_ref.as_deref() {
                    resolve_local_or_download(tref, base_dir, &["png", "jpg", "jpeg"], descargar, &tmp_dir)?
                } else {
                    find_sibling(base_dir, &acc.name, &["png", "jpg", "jpeg"])
                };
                let tex_png = tex_file.as_deref().map(image_file_to_png_bytes).transpose()?;

                let rel = format!("assets/wardrobe/{}/{slug}.glb", kind_subdir(&resolved_kind));
                let dst = root.join(&rel);
                let mext = mesh_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if mext == "glb" {
                    if let Some(p) = dst.parent() { std::fs::create_dir_all(p)?; }
                    std::fs::copy(&mesh_path, &dst)?;
                } else {
                    let prim = if mext == "obj" {
                        parse_obj(&std::fs::read_to_string(&mesh_path)?)?
                    } else {
                        parse_roblox_mesh(&std::fs::read(&mesh_path)?)?
                    };
                    roblox_mesh_to_glb(&prim, acc, escala, tex_png, &dst)?;
                }

                let mut item_tags = tags.clone();
                if id.is_some() && !item_tags.iter().any(|t| t == "roblox_ugc") {
                    item_tags.push("roblox_ugc".into());
                }
                cat.items.insert(slug.clone(), CatalogEntry {
                    id: slug.clone(),
                    label: acc.name.clone(),
                    kind: resolved_kind,
                    slot: Some(slot),
                    file: rel.clone(),
                    pivot: pivot_opt.unwrap_or("origin").into(),
                    scale: 1.0,
                    offset: [0.0; 3],
                    width: None,
                    tintable: false,
                    tags: item_tags,
                    source: id
                        .map(|aid| format!("roblox:{aid}"))
                        .or_else(|| acc.mesh_ref.clone())
                        .or_else(|| Some(src_path.file_name().unwrap_or_default().to_string_lossy().into())),
                });
                installed.push((slug, rel));
            }
            if installed.is_empty() {
                bail!("No se encontraron prendas ni accesorios instalables dentro de {}", src_path.display());
            }
        }
        other => bail!("Formato no soportado: '.{other}'. Usa .png, .glb, .obj, .mesh, .rbxmx o .rbxm."),
    }

    save_catalog(root, &cat)?;
    if downloaded_file.is_some() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
    for (slug, rel) in installed {
        println!("✓ Instalado '{slug}' -> {rel}");
    }
    Ok(())
}

fn detect_downloaded_ext(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else if bytes.starts_with(b"glTF") {
        "glb"
    } else if bytes.starts_with(b"<roblox!") {
        "rbxm"
    } else if bytes.starts_with(b"<roblox") || bytes.starts_with(b"<?xml") {
        "rbxmx"
    } else if bytes.starts_with(b"version ") {
        "mesh"
    } else {
        "rbxmx"
    }
}

fn find_sibling(dir: &Path, stem: &str, exts: &[&str]) -> Option<PathBuf> {
    let clean = slugify(stem);
    for candidate in [stem.to_string(), clean] {
        for e in exts {
            let p = dir.join(format!("{candidate}.{e}"));
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn resolve_local_or_download(
    raw_ref: &str,
    base_dir: &Path,
    exts: &[&str],
    allow_download: bool,
    tmp_dir: &Path,
) -> Result<Option<PathBuf>> {
    // 1. Direct local path relative to .rbxmx
    let direct = base_dir.join(raw_ref);
    if direct.is_file() {
        return Ok(Some(direct));
    }
    // 2. Sibling file named `<assetId>.<ext>`
    if let Some(aid) = extract_asset_id(raw_ref) {
        for e in exts {
            let p = base_dir.join(format!("{aid}.{e}"));
            if p.is_file() {
                return Ok(Some(p));
            }
        }
        if allow_download {
            let dst = tmp_dir.join(format!("dl_{aid}.bin"));
            download_roblox_asset(aid, &dst)?;
            let bytes = std::fs::read(&dst)?;
            let ext = detect_downloaded_ext(&bytes);
            let typed = tmp_dir.join(format!("dl_{aid}.{ext}"));
            std::fs::rename(&dst, &typed)?;
            return Ok(Some(typed));
        }
    }
    Ok(None)
}

fn image_file_to_png_bytes(path: &Path) -> Result<Vec<u8>> {
    let img = image::open(path).with_context(|| format!("No se pudo leer textura {}", path.display()))?;
    let mut cursor = std::io::Cursor::new(Vec::new());
    img.write_to(&mut cursor, image::ImageFormat::Png)?;
    Ok(cursor.into_inner())
}

fn load_optional_texture_png(explicit: Option<&Path>, mesh_path: &Path) -> Result<Option<Vec<u8>>> {
    if let Some(t) = explicit {
        return Ok(Some(image_file_to_png_bytes(t)?));
    }
    let stem = mesh_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(sib) = find_sibling(mesh_path.parent().unwrap_or_else(|| Path::new(".")), stem, &["png", "jpg", "jpeg"]) {
        return Ok(Some(image_file_to_png_bytes(&sib)?));
    }
    Ok(None)
}

// ============================================================================
// Deterministic Batch Cast Generator (`xrust3d ropero lote`)
// ============================================================================

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)) }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = ((self.next() >> 16) as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = ((self.next() >> 16) as usize) % items.len();
        &items[idx]
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        ((self.next() >> 16) % den) < num
    }
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

const SKIN_TONES: &[&str] = &[
    "f5cba7", "f0c4a0", "e8b48a", "d99b6c", "c68652", "a86b3e", "8c522c", "fae0c8",
];
const HAIR_TINTS: &[&str] = &[
    "221f24", "4a2e1e", "6e4326", "a86c32", "d8a852", "7c2a24", "b8bcc6", "283a58", "8e4466",
];
// Valid, curated Baam faces (NEVER banned `baam_excited_spark`, `baam_feral_gremlin`, or empty `baam_deadpan_blank`!)
const MALE_FACES: &[&str] = &[
    "baam_classic_happy",
    "baam_chill_unbothered",
    "baam_smug_side",
    "baam_proud_closed",
    "baam_holding_laugh",
    "baam_chill_stare_bro",
    "baam_cute_bucktooth",
];
const FEMALE_FACES: &[&str] = &[
    "baam_fem_warm_smile",
    "baam_fem_neutral",
    "baam_fem_soft_laugh",
    "baam_fem_blush_shy",
    "baam_ugc_serene_smile",
    "baam_ugc_sweet_laugh",
    "baam_ugc_anime_cool",
];

pub fn build_batch_cast(
    cat: &Catalog,
    cantidad: usize,
    estilo: &str,
    semilla: u64,
    prefijo: &str,
    set_name: &str,
) -> Result<Vec<Value>> {
    ensure!(cantidad > 0 && cantidad <= 200, "Cantidad de lote debe estar entre 1 y 200");
    let by_kind = |k: &str, style_filter: bool| -> Vec<&CatalogEntry> {
        let all: Vec<&CatalogEntry> = cat.items.values().filter(|e| e.kind == k).collect();
        if !style_filter || estilo == "mixto" {
            return all;
        }
        let matching: Vec<&CatalogEntry> = all
            .iter()
            .copied()
            .filter(|e| e.tags.iter().any(|t| t.eq_ignore_ascii_case(estilo)))
            .collect();
        if matching.is_empty() { all } else { matching }
    };

    let shirts = by_kind("shirt", true);
    let pants = by_kind("pants", true);
    let tshirts = by_kind("tshirt", false);
    let all_hairs = by_kind("hair", false);
    let hats = by_kind("hat", true);
    let faces_acc = by_kind("face", true);
    let backs = by_kind("back", true);
    let necks = by_kind("neck", true);

    ensure!(
        !shirts.is_empty() && !pants.is_empty() && !all_hairs.is_empty(),
        "El catálogo está vacío o incompleto. Ejecuta primero: xrust3d ropero inicializar"
    );

    // Prefer real downloaded Roblox UGC hairs (`roblox_ugc`) first, then curated Blender/UGC (`pro_ugc`), then fallback!
    // Never hand ISCO's signature green-streaked hair to random background crowds!
    let real_ugc: Vec<&CatalogEntry> = all_hairs
        .iter()
        .copied()
        .filter(|e| e.tags.iter().any(|t| t == "roblox_ugc") && !e.id.contains("isco") && !e.file.contains("isco"))
        .collect();
    let pro_hairs: Vec<&CatalogEntry> = all_hairs
        .iter()
        .copied()
        .filter(|e| e.tags.iter().any(|t| t == "pro_ugc"))
        .collect();
    let hair_source = if real_ugc.len() >= 4 {
        real_ugc
    } else if !pro_hairs.is_empty() {
        pro_hairs
    } else {
        all_hairs
    };
    let mut fem_hair_deck: Vec<&CatalogEntry> = hair_source
        .iter()
        .copied()
        .filter(|e| e.tags.iter().any(|t| t == "fem"))
        .collect();
    let mut masc_hair_deck: Vec<&CatalogEntry> = hair_source
        .iter()
        .copied()
        .filter(|e| e.tags.iter().any(|t| t == "masc"))
        .collect();
    if fem_hair_deck.is_empty() { fem_hair_deck = hair_source.clone(); }
    if masc_hair_deck.is_empty() { masc_hair_deck = hair_source.clone(); }

    let mut rng = Lcg::new(semilla);
    // Prefer modern high-detail 2x HD studio fashion + verified modern denim (`398633584`),
    // filtering out dated flat 2012-2016 Roblox freebies so every crowd member looks cohesive & stylish!
    let is_dated_freebie = |e: &&CatalogEntry| -> bool {
        let id = e.id.as_str();
        id.contains("144076358")
            || id.contains("144076436")
            || id.contains("382537702")
            || id.contains("382538059")
            || id.contains("382538295")
            || id.contains("398634295")
            || id.contains("398635081")
            || id.contains("607785314")
    };
    let modern_shirts: Vec<&CatalogEntry> = shirts.iter().copied().filter(|e| !is_dated_freebie(e)).collect();
    let shirt_pool = if modern_shirts.len() >= 6 { modern_shirts } else { shirts.clone() };

    let mut masc_shirt_deck: Vec<&CatalogEntry> = shirt_pool
        .iter()
        .copied()
        .filter(|e| !e.tags.iter().any(|t| t == "fem") && !e.id.starts_with("crop_"))
        .collect();
    if masc_shirt_deck.is_empty() { masc_shirt_deck = shirt_pool.clone(); }

    let mut fem_shirt_deck: Vec<&CatalogEntry> = shirt_pool
        .iter()
        .copied()
        .filter(|e| {
            e.tags.iter().any(|t| t == "fem")
                || e.id.starts_with("crop_")
                || matches!(
                    e.id.as_str(),
                    "chaqueta_cuero_urbana"
                        | "chaqueta_mezclilla"
                        | "chaqueta_beige_trench"
                        | "bomber_oliva_urbana"
                        | "sueter_rayas_vintage"
                        | "hoodie_grafito_street"
                        | "sudadera_verde_esmeralda"
                        | "sudadera_gris_capucha"
                        | "uniforme_escolar"
                        | "camisa_cuadros_roja"
                )
                || e.id.contains("398633584")
        })
        .collect();
    if fem_shirt_deck.is_empty() { fem_shirt_deck = shirt_pool.clone(); }

    let mut fem_pant_deck: Vec<&CatalogEntry> = pants
        .iter()
        .copied()
        .filter(|e| {
            e.tags.iter().any(|t| t == "fem")
                || matches!(
                    e.id.as_str(),
                    "jeans_clasicos"
                        | "jeans_oscuros"
                        | "cargo_oliva"
                        | "cargo_negro_street"
                        | "pantalon_beige_chino"
                        | "joggers_gris"
                        | "shorts_mezclilla"
                )
        })
        .collect();
    let mut masc_pant_deck: Vec<&CatalogEntry> = pants
        .iter()
        .copied()
        .filter(|e| !e.tags.iter().any(|t| t == "fem"))
        .collect();
    if masc_pant_deck.is_empty() { masc_pant_deck = pants.clone(); }
    if fem_pant_deck.is_empty() { fem_pant_deck = pants.clone(); }

    rng.shuffle(&mut masc_shirt_deck);
    rng.shuffle(&mut fem_shirt_deck);
    rng.shuffle(&mut fem_pant_deck);
    rng.shuffle(&mut masc_pant_deck);
    rng.shuffle(&mut fem_hair_deck);
    rng.shuffle(&mut masc_hair_deck);
    let mut tint_deck: Vec<&str> = HAIR_TINTS.to_vec();
    rng.shuffle(&mut tint_deck);

    let mut used_combos: HashSet<String> = HashSet::new();
    let mut actors = Vec::with_capacity(cantidad);

    for i in 0..cantidad {
        let is_fem = i % 2 == 1;
        let shirt = if is_fem {
            fem_shirt_deck[(i / 2) % fem_shirt_deck.len()]
        } else {
            masc_shirt_deck[(i / 2) % masc_shirt_deck.len()]
        };
        let pant = if is_fem {
            fem_pant_deck[(i / 2) % fem_pant_deck.len()]
        } else {
            masc_pant_deck[(i / 2) % masc_pant_deck.len()]
        };
        let hair = if is_fem {
            fem_hair_deck[(i / 2) % fem_hair_deck.len()]
        } else {
            masc_hair_deck[(i / 2) % masc_hair_deck.len()]
        };
        let mut hair_tint = tint_deck[i % tint_deck.len()];
        for attempt in 0..HAIR_TINTS.len() {
            let candidate = tint_deck[(i + attempt) % tint_deck.len()];
            let key = format!("{}|{}|{}|{}", shirt.id, pant.id, hair.id, if hair.tintable { candidate } else { "" });
            hair_tint = candidate;
            if used_combos.insert(key) {
                break;
            }
        }
        let skin = *rng.pick(SKIN_TONES);
        let face = if is_fem { *rng.pick(FEMALE_FACES) } else { *rng.pick(MALE_FACES) };
        let size = (rng.range_f32(0.93, 1.05) * 100.0).round() / 100.0;

        let mut accessories: Vec<Value> = Vec::new();
        let mut hair_acc = json!({
            "file": hair.file,
            "slot": hair.slot.as_deref().unwrap_or("HairAttachment"),
            "pivot": hair.pivot,
            "scale": hair.scale,
        });
        if hair.offset != [0.0, 0.0, 0.0] {
            hair_acc["offset"] = json!(hair.offset);
        }
        if hair.tintable {
            hair_acc["tint"] = json!(hair_tint);
        }
        accessories.push(hair_acc);

        let hair_low = hair.id.to_ascii_lowercase();
        let hair_has_headgear = hair_low.contains("beanie")
            || hair_low.contains("bandana")
            || hair_low.contains("bow")
            || hair_low.contains("ponytail")
            || hair_low.contains("bun");
        // Never stack hats on hairstyles that already include beanies/bows/ponytails.
        let hat_friendly = !hair_has_headgear && hair.tags.iter().any(|t| t == "hat_ok");
        if !hats.is_empty() && hat_friendly && rng.chance(38, 100) {
            let hat = *rng.pick(&hats);
            let mut acc = json!({
                "file": hat.file,
                "slot": hat.slot.as_deref().unwrap_or("HatAttachment"),
                "pivot": hat.pivot,
                "scale": hat.scale,
            });
            if let Some(w) = hat.width {
                acc["width"] = json!(w);
            }
            if hat.offset != [0.0, 0.0, 0.0] {
                acc["offset"] = json!(hat.offset);
            }
            accessories.push(acc);
        }

        // Keep faces crisp & readable: only ~18% wear sleek glasses/shades (and never over beanie/bang-heavy hair!)
        let glasses_ok = !hair_has_headgear && !hair_low.contains("messy");
        if !faces_acc.is_empty() && glasses_ok && rng.chance(18, 100) {
            let f = *rng.pick(&faces_acc);
            accessories.push(json!({
                "file": f.file,
                "slot": f.slot.as_deref().unwrap_or("FaceFrontAttachment"),
                "pivot": f.pivot,
                "scale": f.scale,
            }));
        }

        // ~22% wear casual backpack (skip superhero capes & jetpacks so street crowds look authentic)
        let back_pool: Vec<&CatalogEntry> = backs
            .iter()
            .copied()
            .filter(|b| !b.id.contains("cohete") && !b.id.contains("capa"))
            .collect();
        if !back_pool.is_empty() && rng.chance(22, 100) {
            let b = *rng.pick(&back_pool);
            accessories.push(json!({
                "file": b.file,
                "slot": b.slot.as_deref().unwrap_or("BodyBackAttachment"),
                "pivot": b.pivot,
                "scale": b.scale,
            }));
        }

        // ~24% wear neck accessory (scarf, headphones, or real Roblox necklace on girls!)
        let neck_pool: Vec<&CatalogEntry> = necks
            .iter()
            .copied()
            .filter(|n| is_fem || !n.tags.iter().any(|t| t == "fem"))
            .collect();
        if !neck_pool.is_empty() && rng.chance(24, 100) {
            let n = *rng.pick(&neck_pool);
            accessories.push(json!({
                "file": n.file,
                "slot": n.slot.as_deref().unwrap_or("NeckAttachment"),
                "pivot": n.pivot,
                "scale": n.scale,
            }));
        }

        let mut wardrobe = json!({
            "shirt": shirt.file,
            "pants": pant.file,
            "body_colors": {
                "head": skin,
                "torso": skin,
                "armL": skin,
                "armR": skin,
                "legL": skin,
                "legR": skin
            },
            "accessories": accessories
        });

        // For female bodies (`bloque_mujer`): loose hoodies, jackets & cropped tops drape `holgada`
        // over the curved skin waist (never vacuum-tight!), while fitted tops stay `pegada`!
        if is_fem {
            let sid = shirt.id.to_ascii_lowercase();
            let is_loose_garment = shirt.tags.iter().any(|t| t == "holgada")
                || sid.starts_with("crop_")
                || sid.contains("sudadera")
                || sid.contains("chaqueta")
                || sid.contains("bomber")
                || sid.contains("hoodie")
                || sid.contains("uniforme")
                || sid.contains("398633584");
            if is_loose_garment {
                wardrobe["shirt_fit"] = json!("holgada");
            }
        }

        let _ = &tshirts;

        let name = format!("{prefijo}_{:02}", i + 1);
        let body_kind = if is_fem { "bloque_mujer" } else { "bloque" };
        actors.push(json!({
            "name": name,
            "kind": "vecino",
            "set": set_name,
            "rig": "articulated",
            "size": size,
            "loc": [0.0, 0.0, 0.0],
            "yaw": 0.0,
            "faces": [[0, face]],
            "opts": {
                "body": body_kind,
                "skin": skin,
                "hair": "nada",
                "wardrobe": wardrobe
            }
        }));
    }
    Ok(actors)
}

#[allow(clippy::too_many_arguments)]
fn cmd_lote(
    paths: &StudioPaths,
    cantidad: usize,
    estilo: &str,
    semilla: u64,
    prefijo: &str,
    set_name: &str,
    out: Option<&Path>,
    foto: Option<&Path>,
    width: u32,
) -> Result<()> {
    let cat = load_catalog(&paths.root)?;
    let actors = build_batch_cast(&cat, cantidad, estilo, semilla, prefijo, set_name)?;
    let payload = json!({
        "estilo": estilo,
        "semilla": semilla,
        "cantidad": actors.len(),
        "actors": actors
    });
    if let Some(out_path) = out {
        if let Some(p) = out_path.parent() { std::fs::create_dir_all(p)?; }
        std::fs::write(out_path, serde_json::to_string_pretty(&payload)?)?;
        println!("✓ Reparto de {} personajes guardado en {}", actors.len(), out_path.display());
    } else if foto.is_none() {
        println!("{}", serde_json::to_string_pretty(&payload)?);
    }

    if let Some(foto_path) = foto {
        render_lineup_photo(paths, &actors, foto_path, width, false)?;
        println!("✓ Foto grupal guardada en {}", foto_path.display());
    }
    Ok(())
}

/// Renders a studio QA lineup photo directly via `Render3dEngine`.
fn render_lineup_photo(
    paths: &StudioPaths,
    base_actors: &[Value],
    out_png: &Path,
    width: u32,
    qa_poses: bool,
) -> Result<()> {
    let n = base_actors.len().max(1);
    let cols = if n <= 6 { n } else { (n + 1) / 2 };
    let rows = (n + cols - 1) / cols;
    let spacing_x = 1.95_f64;
    let spacing_y = 2.15_f64;

    let mut placed_actors = Vec::with_capacity(n);
    for (i, a) in base_actors.iter().enumerate() {
        let mut actor = a.clone();
        let row = i / cols;
        let col = i % cols;
        let row_count = if row + 1 == rows { n - row * cols } else { cols };
        let stagger = if rows > 1 && row % 2 == 1 { spacing_x * 0.48 } else { 0.0 };
        let x = (col as f64 - (row_count as f64 - 1.0) * 0.5) * spacing_x + stagger;
        let y = (row as f64) * spacing_y;
        let z = if rows > 1 && row > 0 { 0.36 * (row as f64) } else { 0.0 };
        actor["set"] = json!("Plato");
        if !qa_poses {
            actor["loc"] = json!([x, y, z]);
            let yaw = if col % 2 == 0 { -8.0 } else { 8.0 };
            let elbow_l = if i % 3 == 0 { 42.0 } else { 14.0 };
            let elbow_r = if i % 3 == 1 { 38.0 } else { 14.0 };
            actor["yaw"] = json!(yaw);
            actor["poses"] = json!([
                [0, {"loc": [x, y, z], "yaw": yaw, "L": [-14, 5, 0], "R": [-10, -5, 0], "elbows": [elbow_l, elbow_r]}],
                [10, {"loc": [x, y, z], "yaw": yaw, "L": [-14, 5, 0], "R": [-10, -5, 0], "elbows": [elbow_l, elbow_r]}]
            ]);
        }
        placed_actors.push(actor);
    }

    let span_x = (cols as f64) * spacing_x + if rows > 1 { spacing_x * 0.5 } else { 0.0 };
    let cam_dist = (span_x * 1.08).max(6.8) + (rows as f64 - 1.0) * 1.1;
    let cam_z = 2.05 + (rows as f64 - 1.0) * 0.85;
    let target_y = (rows as f64 - 1.0) * spacing_y * 0.42;
    let target_z = 1.32 + (rows as f64 - 1.0) * 0.16;

    // Warm sunlit cinema photo studio (glossy ceramic tiles, white photo risers, pastel stucco backdrop & V42 GI/SSR/rim/cavity!)
    let mut set_parts = vec![
        json!({"shape": "box", "size": [34.0, 24.0, 0.30], "loc": [0.0, 2.0, -0.15], "color": "f2ebe0", "material": "tile", "bevel": 0.01}),
        json!({"shape": "box", "size": [34.0, 0.40, 12.0], "loc": [0.0, 5.4, 5.8], "color": "c9dff0", "material": "stucco", "bevel": 0.0}),
        json!({"shape": "box", "size": [34.0, 0.28, 0.32], "loc": [0.0, 5.15, 0.16], "color": "faf7f0", "material": "wood", "bevel": 0.02}),
    ];
    if rows > 1 {
        set_parts.push(json!({"shape": "box", "size": [22.0, 4.4, 0.36], "loc": [0.0, 3.1, 0.18], "color": "faf6ee", "material": "stucco", "bevel": 0.03}));
    } else {
        set_parts.push(json!({"shape": "box", "size": [22.0, 2.2, 0.28], "loc": [0.0, 3.2, 0.14], "color": "faf6ee", "material": "stucco", "bevel": 0.03}));
        set_parts.push(json!({"shape": "box", "size": [22.0, 1.4, 0.56], "loc": [0.0, 4.3, 0.28], "color": "f5efe4", "material": "stucco", "bevel": 0.03}));
    }

    let plan = json!({
        "schema_version": 1,
        "source": "_ropero_preview",
        "fps": 30,
        "end": 12,
        "finish": "clean",
        "sharp": 1.0,
        "gi": true,
        "ssr": true,
        "sets": { "Plato": ["day", "model:plato_set"] },
        "models": { "plato_set": set_parts },
        "lights": {
            "Plato": [[0, {
                "sky": "9ed6fb",
                "sky_strength": 1.02,
                "ground": "e6dac6",
                "sun": "fff4de",
                "sun_energy": 2.48,
                "sun_dir": [-0.46, -0.62, 0.90],
                "clouds": 0.35,
                "soft": 0.90,
                "exposure": -0.04,
                "shadow_reach": 45,
                "rim": 0.44,
                "rim_color": "fff5e0",
                "face_fill": 0.46,
                "cavity": 0.72,
                "ink_edge": 0.20
            }]]
        },
        "actors": placed_actors,
        "shots": [{
            "name": "reparto",
            "set": "Plato",
            "camera": [
                [0, [0.0, -cam_dist, cam_z], [0.0, target_y, target_z], 42.0, 0.0],
                [11, [0.0, -cam_dist, cam_z], [0.0, target_y, target_z], 42.0, 0.0]
            ]
        }]
    });

    let tmp_plan = std::env::temp_dir().join(format!("xrust3d_ropero_plan_{}.json", std::process::id()));
    std::fs::write(&tmp_plan, serde_json::to_string_pretty(&plan)?)?;
    let ir = compile_plan(&tmp_plan, &paths.episodes)?;
    let _ = std::fs::remove_file(&tmp_plan);

    let height = ((width as f64) * 9.0 / 16.0).round() as u32 & !1;
    let dst = if out_png.is_absolute() {
        out_png.to_path_buf()
    } else {
        paths.root.join(out_png)
    };
    let mut engine = Render3dEngine::new(paths, width, height)?;
    engine.render_single_frame_png(&ir, 2, &dst, None, &[], false)?;
    Ok(())
}

/// Dedicated 6-actor QA render testing ALL 4 engine wardrobe bug fixes + Roblox authenticity.
fn cmd_probar(paths: &StudioPaths, out: &Path, width: u32) -> Result<()> {
    let cat = load_catalog(&paths.root)?;
    ensure!(
        cat.items.contains_key("camiseta_rayas_azul") && cat.items.contains_key("shorts_deportivos"),
        "Ejecuta primero: xrust3d ropero inicializar"
    );

    let qa_actors = vec![
        // 1. Bug #1 test: Short sleeves + shorts + BENT elbows & BENT knee (no hollow joints!)
        json!({
            "name": "QA_Articulaciones",
            "kind": "vecino",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_classic_happy"]],
            "poses": [
                [0, {"loc": [-4.9, 0.0, 0.0], "yaw": -18.0, "L": [-55, 22, 0], "R": [-65, -24, 0], "elbows": [95, 105], "legs": [-42, 16], "knees": [75, 15]}],
                [10, {"loc": [-4.9, 0.0, 0.0], "yaw": -18.0, "L": [-55, 22, 0], "R": [-65, -24, 0], "elbows": [95, 105], "legs": [-42, 16], "knees": [75, 15]}]
            ],
            "opts": {
                "body": "bloque",
                "skin": "f0c4a0",
                "hair": "crimson_spiky",
                "hair_color": "2c1e16",
                "wardrobe": {
                    "shirt": "assets/wardrobe/shirts/camiseta_rayas_azul.png",
                    "pants": "assets/wardrobe/pants/shorts_deportivos.png",
                    "accessories": [
                        {"file": "assets/wardrobe/face/lentes_sol_oscuros.glb", "slot": "FaceFrontAttachment"}
                    ]
                }
            }
        }),
        // 2. Bug #2 test: Pants WITHOUT shirt + BodyColors + T-Shirt emblem + backpack
        json!({
            "name": "QA_SinCamisa_TShirt",
            "kind": "vecino",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_proud_closed"]],
            "poses": [
                [0, {"loc": [-2.95, 0.0, 0.0], "yaw": 16.0, "L": [-20, 10, 0], "R": [-35, -14, 0], "elbows": [55, 70]}],
                [10, {"loc": [-2.95, 0.0, 0.0], "yaw": 16.0, "L": [-20, 10, 0], "R": [-35, -14, 0], "elbows": [55, 70]}]
            ],
            "opts": {
                "body": "bloque",
                "skin": "e8b48a",
                "hair": "swept_silver",
                "hair_color": "d4a448",
                "wardrobe": {
                    "pants": "assets/wardrobe/pants/jeans_clasicos.png",
                    "tshirt": "assets/wardrobe/tshirts/emblema_rayo.png",
                    "body_colors": {
                        "head": "e8b48a",
                        "torso": "2c68b8",
                        "armL": "e8b48a",
                        "armR": "e8b48a",
                        "legL": "e8b48a",
                        "legR": "e8b48a"
                    },
                    "accessories": [
                        {"file": "assets/wardrobe/back/mochila_escolar.glb", "slot": "BodyBackAttachment"}
                    ]
                }
            }
        }),
        // 3. Bug #3 test on `isco_v4`: Varsity jacket + jeans + swapped cap & hair (built-in beanie/hair stripped!)
        json!({
            "name": "QA_IscoSwap",
            "kind": "isco_v4",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_smug_side"]],
            "poses": [
                [0, {"loc": [-0.98, 0.0, 0.0], "yaw": -8.0, "L": [-25, 10, 0], "R": [-15, -8, 0], "elbows": [40, 25]}],
                [10, {"loc": [-0.98, 0.0, 0.0], "yaw": -8.0, "L": [-25, 10, 0], "R": [-15, -8, 0], "elbows": [40, 25]}]
            ],
            "opts": {
                "body": "bloque",
                "wardrobe": {
                    "shirt": "assets/wardrobe/shirts/chaqueta_varsity_roja.png",
                    "pants": "assets/wardrobe/pants/jeans_oscuros.png",
                    "accessories": [
                        {"file": "assets/wardrobe/hair/pelo_corto_clasico.glb", "slot": "HairAttachment", "tint": "1c2028"},
                        {"file": "assets/wardrobe/hats/gorra_beisbol_roja.glb", "slot": "HatAttachment"},
                        {"file": "assets/wardrobe/face/lentes_cuadrados.glb", "slot": "FaceFrontAttachment"}
                    ]
                }
            }
        }),
        // 4. Female school uniform + pleated skirt + feminine hourglass silhouette (`bloque_mujer`)!
        json!({
            "name": "QA_ChicaEscuela",
            "kind": "vecino",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_fem_warm_smile"]],
            "poses": [
                [0, {"loc": [0.98, 0.0, 0.0], "yaw": 10.0, "L": [-16, 8, 0], "R": [-26, -12, 0], "elbows": [28, 48]}],
                [10, {"loc": [0.98, 0.0, 0.0], "yaw": 10.0, "L": [-16, 8, 0], "R": [-26, -12, 0], "elbows": [28, 48]}]
            ],
            "opts": {
                "body": "bloque_mujer",
                "skin": "f5cba7",
                "hair": "long_wave_silver",
                "hair_color": "6e3c24",
                "wardrobe": {
                    "shirt": "assets/wardrobe/shirts/uniforme_escolar.png",
                    "pants": "assets/wardrobe/pants/falda_cuadros_escuela.png",
                    "accessories": [
                        {"file": "assets/wardrobe/face/lentes_redondos_dorados.glb", "slot": "FaceFrontAttachment"},
                        {"file": "assets/wardrobe/back/mochila_escolar.glb", "slot": "BodyBackAttachment"}
                    ]
                }
            }
        }),
        // 5. Denim jacket + cargo pants + beanie + neck headphones
        json!({
            "name": "QA_CuelloYBeanie",
            "kind": "vecino",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_chill_unbothered"]],
            "poses": [
                [0, {"loc": [2.95, 0.0, 0.0], "yaw": -14.0, "L": [-18, 6, 0], "R": [-18, -6, 0], "elbows": [32, 32]}],
                [10, {"loc": [2.95, 0.0, 0.0], "yaw": -14.0, "L": [-18, 6, 0], "R": [-18, -6, 0], "elbows": [32, 32]}]
            ],
            "opts": {
                "body": "bloque",
                "skin": "c68652",
                "hair": "bob_orange",
                "hair_color": "201818",
                "wardrobe": {
                    "shirt": "assets/wardrobe/shirts/chaqueta_mezclilla.png",
                    "pants": "assets/wardrobe/pants/cargo_oliva.png",
                    "accessories": [
                        {"file": "assets/wardrobe/hats/gorro_lana_azul.glb", "slot": "HatAttachment"},
                        {"file": "assets/wardrobe/neck/audifonos_cuello.glb", "slot": "NeckAttachment"}
                    ]
                }
            }
        }),
        // 6. Sleeveless sport jersey + denim shorts + afro + cape + waving bent arm
        json!({
            "name": "QA_SinMangas_Afro",
            "kind": "vecino",
            "set": "Plato",
            "rig": "articulated",
            "faces": [[0, "baam_fem_soft_laugh"]],
            "poses": [
                [0, {"loc": [4.9, 0.0, 0.0], "yaw": 18.0, "L": [-115, 24, 0], "R": [-22, -10, 0], "elbows": [55, 30], "legs": [12, -32], "knees": [10, 62]}],
                [10, {"loc": [4.9, 0.0, 0.0], "yaw": 18.0, "L": [-115, 24, 0], "R": [-22, -10, 0], "elbows": [55, 30], "legs": [12, -32], "knees": [10, 62]}]
            ],
            "opts": {
                "body": "bloque_mujer",
                "skin": "a86b3e",
                "hair": "nada",
                "wardrobe": {
                    "shirt": "assets/wardrobe/shirts/top_cardigan_rosa.png",
                    "pants": "assets/wardrobe/pants/falda_mezclilla_fem.png",
                    "accessories": [
                        {"file": "assets/wardrobe/hair/pelo_afro_rizos.glb", "slot": "HairAttachment", "tint": "18161a"},
                        {"file": "assets/wardrobe/back/capa_roja.glb", "slot": "BodyBackAttachment"}
                    ]
                }
            }
        }),
    ];

    render_lineup_photo(paths, &qa_actors, out, width, true)?;
    println!("✓ Foto QA de vestuario guardada en {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_mesh_v2() -> Vec<u8> {
        let mut out = b"version 2.00\n".to_vec();
        // Header: cbSize=12, vStride=36, fStride=12, numVerts=3, numFaces=1
        out.extend_from_slice(&12u16.to_le_bytes());
        out.push(36u8);
        out.push(12u8);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        let verts: [[f32; 9]; 3] = [
            [0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        ];
        for v in verts {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in [0u32, 1, 2] {
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_roblox_mesh_v2_and_exports_valid_glb() {
        let mesh = parse_roblox_mesh(&sample_mesh_v2()).unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        // V coordinate flipped for glTF top-down convention
        assert!((mesh.uvs[0][1] - 1.0).abs() < 1e-5);
        assert!((mesh.uvs[2][1] - 0.0).abs() < 1e-5);

        let tmp = std::env::temp_dir().join(format!("xrust3d_test_rbx_mesh_{}.glb", std::process::id()));
        let mut meta = RobloxAccessoryMeta::default();
        // Attachment at (0, 0, -1) in Handle space -> vertex 0 (0, 0, -1) must map to [0, 0, 0]!
        meta.attachment_cframe = glam::Mat4::from_translation(glam::Vec3::new(0.0, 0.0, -1.0));
        roblox_mesh_to_glb(&mesh, &meta, 1.0, None, &tmp).unwrap();

        let bytes = std::fs::read(&tmp).unwrap();
        assert!(bytes.starts_with(b"glTF"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn parses_obj_and_computes_normals() {
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n";
        let m = parse_obj(obj).unwrap();
        assert_eq!(m.positions.len(), 3);
        assert_eq!(m.indices, vec![0, 1, 2]);
        assert!(m.normals[0][2] > 0.9);
    }

    #[test]
    fn parses_rbxmx_accessory_shirt_pants_and_body_colors() {
        let xml = r#"<roblox version="4">
          <Item class="Model">
            <Item class="Shirt"><Properties><Content name="ShirtTemplate"><url>rbxassetid://11111</url></Content></Properties></Item>
            <Item class="Pants"><Properties><Content name="PantsTemplate"><url>http://www.roblox.com/asset/?id=22222</url></Content></Properties></Item>
            <Item class="BodyColors"><Properties><int name="HeadColor">125</int></Properties></Item>
            <Item class="Accessory">
              <Properties><string name="Name">CoolCap</string></Properties>
              <Item class="Part">
                <Properties><string name="Name">Handle</string></Properties>
                <Item class="Attachment">
                  <Properties>
                    <string name="Name">HatAttachment</string>
                    <CoordinateFrame name="CFrame"><X>0</X><Y>-0.25</Y><Z>0</Z><R00>1</R00><R01>0</R01><R02>0</R02><R10>0</R10><R11>1</R11><R12>0</R12><R20>0</R20><R21>0</R21><R22>1</R22></CoordinateFrame>
                  </Properties>
                </Item>
                <Item class="SpecialMesh">
                  <Properties>
                    <Content name="MeshId"><url>rbxassetid://33333</url></Content>
                    <Content name="TextureId"><url>rbxassetid://44444</url></Content>
                    <Vector3 name="Scale"><X>1.1</X><Y>1.1</Y><Z>1.1</Z></Vector3>
                  </Properties>
                </Item>
              </Item>
            </Item>
          </Item>
        </roblox>"#;
        let pkg = parse_rbxmx(xml).unwrap();
        assert_eq!(extract_asset_id(pkg.shirt_id.as_deref().unwrap()), Some(11111));
        assert_eq!(extract_asset_id(pkg.pants_id.as_deref().unwrap()), Some(22222));
        assert_eq!(pkg.body_colors.get("head").map(String::as_str), Some("eab892"));
        assert_eq!(pkg.accessories.len(), 1);
        assert_eq!(pkg.accessories[0].attachment_name, "HatAttachment");
        assert!((pkg.accessories[0].attachment_cframe.w_axis.y - (-0.25)).abs() < 1e-5);
        assert!((pkg.accessories[0].mesh_scale.x - 1.1).abs() < 1e-5);
    }

    #[test]
    fn lz4_block_decompressor_roundtrips_repeated_bytes() {
        // Literal "ABCD" (4 bytes) + match offset 4, length 8 (4+4) -> "ABCDABCDABCD"
        let encoded = [0x44u8, b'A', b'B', b'C', b'D', 0x04, 0x00];
        let out = roblox::lz4_decompress_block(&encoded, 12).unwrap();
        assert_eq!(&out, b"ABCDABCDABCD");
    }

    #[test]
    fn starter_pack_and_batch_cast_produce_unique_valid_roblox_characters() {
        let root = std::env::temp_dir().join(format!("xrust3d_ropero_pack_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        cmd_inicializar(&root, true).unwrap();
        let cat = load_catalog(&root).unwrap();
        assert!(cat.items.len() >= 40, "expected >=40 starter items, got {}", cat.items.len());

        // Verify 2x HD R6 clothing PNG dimensions and 512x512 T-shirt emblem
        let (sw, sh) = image::image_dimensions(root.join("assets/wardrobe/shirts/camiseta_rayas_azul.png")).unwrap();
        assert_eq!((sw, sh), (1170, 1118));
        let (pw, ph) = image::image_dimensions(root.join("assets/wardrobe/pants/shorts_deportivos.png")).unwrap();
        assert_eq!((pw, ph), (1170, 1118));
        let (tw, th) = image::image_dimensions(root.join("assets/wardrobe/tshirts/emblema_rayo.png")).unwrap();
        assert_eq!((tw, th), (512, 512));

        // Generate 12-character batch cast & verify uniqueness + zero banned faces
        let batch = build_batch_cast(&cat, 12, "mixto", 77, "Vecino", "Plaza").unwrap();
        assert_eq!(batch.len(), 12);
        let mut outfits = HashSet::new();
        for a in &batch {
            let face = a["faces"][0][1].as_str().unwrap();
            assert!(!xrust3d_core::plan::BANNED_FACES.contains(&face));
            assert_ne!(face, "baam_deadpan_blank");
            let w = &a["opts"]["wardrobe"];
            let key = format!(
                "{}|{}|{}|{}",
                w["shirt"].as_str().unwrap(),
                w["pants"].as_str().unwrap(),
                w["accessories"][0]["file"].as_str().unwrap(),
                w["accessories"][0]["tint"].as_str().unwrap_or("")
            );
            assert!(outfits.insert(key), "batch cast repeated outfit combination");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
