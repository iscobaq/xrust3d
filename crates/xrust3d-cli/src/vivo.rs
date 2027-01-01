//! `xrust3d vivo`: the episode in a page of this computer, rendered on demand by the real engine
//! and loaded again every time one of its files is saved.

use crate::camera_edit::{Action, History};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use xrust3d_core::StudioPaths;
use xrust3d_render3d::live::{LiveScene, View};
use xrust3d_render3d::Render3dEngine;

const PAGE: &str = include_str!("vivo.html");

enum Job {
    Frame { frame: u32, free: Option<View>, graphics: bool, reply: Sender<Result<(u32, u32, Vec<u8>)>> },
    Camera { frame: u32, reply: Sender<Result<View>> },
    Edit { version: u32, action: Action, reply: Sender<Result<()>> },
}

#[derive(Default)]
struct Status {
    /// Grows with every version loaded; 0 while there is none.
    version: u32,
    loading: bool,
    error: Option<String>,
    /// Description of the loaded version for the page.
    info: serde_json::Value,
    audio: Option<PathBuf>,
}

type Shared = Arc<Mutex<Status>>;

pub struct Options<'a> {
    pub episode: &'a str,
    pub plan: Option<&'a Path>,
    pub audio: Option<&'a Path>,
    pub width: Option<u32>,
    pub port: u16,
    pub open: bool,
}

pub fn run(paths: &StudioPaths, o: Options) -> Result<()> {
    let source_dir = paths.episode_source(o.episode);
    let plan = o.plan.map_or_else(|| source_dir.join("plan.json"), PathBuf::from);
    if !plan.is_file() {
        bail!("No existe {}", plan.display());
    }
    let (listener, port) = (o.port..o.port.saturating_add(20))
        .find_map(|p| TcpListener::bind((Ipv4Addr::LOCALHOST, p)).ok().map(|l| (l, p)))
        .with_context(|| format!("No hay un puerto libre desde el {}", o.port))?;
    // Not `localhost`: Windows first tries IPv6 there, two seconds for each connection.
    let url = format!("http://127.0.0.1:{port}");
    println!("[vivo] {} en {url}", o.episode);
    println!("[vivo] Guarda plan.json, ayudas.json o words.json y la vista se actualiza. Ctrl+C para cerrar.");

    let status: Shared = Arc::default();
    let (jobs, work) = channel::<Job>();
    {
        let status = status.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (jobs, status) = (jobs.clone(), status.clone());
                // A page that closes halfway is not an error worth telling.
                std::thread::spawn(move || drop(serve(stream, port, &jobs, &status)));
            }
        });
    }
    if o.open {
        let _ = std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", &url]).spawn();
    }

    let mut studio = Studio { paths, o: &o, plan, source_dir, engine: None, live: None,
        files: Vec::new(), seen: Vec::new(), history: History::default() };
    let mut checked = Instant::now() - Duration::from_secs(1);
    let mut rgb = Vec::new();
    loop {
        if checked.elapsed() > Duration::from_millis(300) {
            studio.reload_if_changed(&status);
            checked = Instant::now();
        }
        match work.recv_timeout(Duration::from_millis(150)) {
            Ok(Job::Frame { frame, free, graphics, reply }) => {
                let _ = reply.send(match (&studio.engine, &studio.live) {
                    (Some((e, w, h)), Some(l)) => e.live_frame(l, frame, free, graphics, &mut rgb).map(|_| (*w, *h, rgb.clone())),
                    _ => Err(anyhow::anyhow!("El episodio aún no ha cargado")),
                });
            }
            Ok(Job::Camera { frame, reply }) => {
                let _ = reply.send(studio.live.as_ref().map(|l| l.view(frame)).context("El episodio aún no ha cargado"));
            }
            Ok(Job::Edit { version, action, reply }) => {
                let result = studio.edit(&status, version, action);
                let _ = reply.send(result);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

struct Studio<'a> {
    paths: &'a StudioPaths,
    o: &'a Options<'a>,
    plan: PathBuf,
    source_dir: PathBuf,
    engine: Option<(Render3dEngine, u32, u32)>,
    live: Option<LiveScene>,
    history: History,
    /// Models of the loaded plan, watched too.
    files: Vec<PathBuf>,
    seen: Vec<Option<SystemTime>>,
}

impl Studio<'_> {
    fn edit(&mut self, status: &Shared, version: u32, action: Action) -> Result<()> {
        {
            let s = status.lock().unwrap();
            if version != s.version || s.error.is_some() || s.loading || self.seen != self.stamps() {
                bail!("El plan cambió. Espera a que se recargue y vuelve a encuadrar.");
            }
        }
        let current = self.live.as_ref().context("El episodio aún no ha cargado")?;
        self.history.apply(&self.plan, &self.paths.episodes, current.ir(), action)?;
        self.seen.clear();
        self.reload_if_changed(status);
        Ok(())
    }

    fn stamps(&self) -> Vec<Option<SystemTime>> {
        let own = ["ayudas.json", "words.json", "three_props.json"].map(|f| self.source_dir.join(f));
        std::iter::once(&self.plan).chain(&own).chain(&self.files).map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok()).collect()
    }

    fn reload_if_changed(&mut self, status: &Shared) {
        let now = self.stamps();
        if now == self.seen {
            return;
        }
        // Textures and meshes of a model are kept by name: a new model needs a new engine.
        let fixed = 4;
        if self.seen.len() == now.len() && now[fixed..] != self.seen[fixed..] {
            self.engine = None;
        }
        status.lock().unwrap().loading = true;
        let t = Instant::now();
        let loaded = self.load();
        // Whatever was being written while loading counts as one more change.
        let models_changed = self.stamps().len() != now.len();
        self.seen = if models_changed { [&now[..fixed], &self.stamps()[fixed..]].concat() } else { now };
        let mut s = status.lock().unwrap();
        s.loading = false;
        match loaded {
            Ok((info, audio)) => {
                s.version += 1;
                (s.info, s.audio, s.error) = (info, audio, None);
                println!("[vivo] Versión {} lista en {:.1} s", s.version, t.elapsed().as_secs_f64());
            }
            Err(e) => {
                println!("[vivo] {e:#}");
                s.error = Some(format!("{e:#}"));
            }
        }
    }

    fn load(&mut self) -> Result<(serde_json::Value, Option<PathBuf>)> {
        let text = std::fs::read_to_string(&self.plan)?;
        let (ir, source_dir) = xrust3d_core::plan::compile_project_text(&text, &self.plan, &self.paths.episodes)?;
        self.source_dir = source_dir;
        self.files = ir.models.values().flatten().filter_map(|p| p.file.as_ref()).map(|f| self.paths.root.join(f)).collect();
        let external=self.files.iter().map(|p|xrust3d_edit::scene_cache::model_dependencies(p))
            .collect::<Result<Vec<_>>>()?;
        self.files.extend(external.into_iter().flatten());
        self.files.extend(ir.actors.iter().filter_map(|a|a.speech.as_ref()?.wav.as_ref()).map(|file|self.paths.root.join(file)));
        self.files.sort();
        self.files.dedup();
        let width = self.o.width.unwrap_or(if ir.portrait { 540 } else { 960 });
        let (w, h) = crate::resolve_dimensions(Some(width), ir.portrait, false)?;
        if self.engine.as_ref().is_none_or(|e| (e.1, e.2) != (w, h)) {
            self.live = None;
            self.engine = Some((Render3dEngine::quick(self.paths, w, h)?, w, h));
        }
        let audio = self.o.audio.map_or_else(|| self.paths.mix_wav(&ir.source), PathBuf::from);
        let audio = audio.is_file().then_some(audio);
        self.history.loaded(text);
        let mut issues = xrust3d_core::audit_scene_coherence(&ir).issues;
        issues.extend(xrust3d_render3d::continuity::review(&ir).notes.into_iter().map(|n| {
            xrust3d_core::CoherenceIssue {
                frame: n.frame, gate: n.kind.to_string(), severity: "NOTE".into(), message: n.text,
            }
        }));
        issues.sort_by_key(|i| (i.severity != "ERROR", i.frame));
        let info = serde_json::json!({
            "nombre": self.o.episode, "fps": ir.fps, "fin": ir.end, "audio": audio.is_some(),
            "avisos": issues,
            "objetos": ir.actors.iter().enumerate().map(|(i,a)|serde_json::json!({
                "actor":true,"id":i,"nombre":a.name,"set":a.set,"loc":a.loc,
                "poses":a.poses.iter().filter_map(|(f,p)|p.loc.map(|l|(*f,l))).collect::<Vec<_>>()
            })).chain(ir.stage_props.iter().enumerate().map(|(i,a)|serde_json::json!({
                "actor":false,"id":i,"nombre":a.name,"set":a.set,"loc":a.loc,
                "poses":a.poses.iter().filter_map(|(f,p)|p.loc.map(|l|(*f,l))).collect::<Vec<_>>()
            }))).collect::<Vec<_>>(),
            "camara": true, "deshacer": self.history.can_undo(), "rehacer": self.history.can_redo(),
            "claves": ir.shots.iter().flat_map(|s| s.camera.iter().map(|k| k.frame)).collect::<Vec<_>>(),
            "planos": ir.shots.iter().map(|s| serde_json::json!({"nombre": s.name, "inicio": s.start, "fin": s.end})).collect::<Vec<_>>(),
        });
        let work = self.paths.episode_work(self.o.episode).join("vivo");
        let engine = &mut self.engine.as_mut().expect("engine").0;
        self.live = Some(engine.open_live(ir, &self.source_dir, &work)?);
        Ok((info, audio))
    }
}

/// Interactive browser hot-reload live preview for NLE `edit.json` projects!
/// Watches `edit.json`, subtitle files, and `ayudas.json`, mixes real audio, and serves frames via GPU.
pub fn run_edit(
    edit_json: &Path,
    studio_root: Option<&Path>,
    width: Option<u32>,
    port: u16,
    open: bool,
) -> Result<()> {
    if !edit_json.is_file() {
        bail!("No existe {}", edit_json.display());
    }
    let (listener, port) = (port..port.saturating_add(20))
        .find_map(|p| TcpListener::bind((Ipv4Addr::LOCALHOST, p)).ok().map(|l| (l, p)))
        .with_context(|| format!("No hay un puerto libre desde el {port}"))?;
    let url = format!("http://127.0.0.1:{port}");
    println!("[vivo-edit] {} en {url}", edit_json.display());
    println!("[vivo-edit] Guarda edit.json o subtítulos y la vista se actualiza con audio real. Ctrl+C para cerrar.");

    let status: Shared = Arc::default();
    let (jobs, work) = channel::<Job>();
    {
        let status = status.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (jobs, status) = (jobs.clone(), status.clone());
                std::thread::spawn(move || drop(serve(stream, port, &jobs, &status)));
            }
        });
    }
    if open {
        let _ = std::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", &url])
            .spawn();
    }

    let work_dir = edit_json
        .parent()
        .unwrap_or(Path::new("."))
        .join("_vivo_edit");
    let mut session: Option<xrust3d_edit::EditLiveSession> = None;
    let mut watched: Vec<PathBuf> = vec![edit_json.to_path_buf()];
    let mut seen: Vec<Option<SystemTime>> = Vec::new();
    let mut checked = Instant::now() - Duration::from_secs(1);
    let mut rgb = Vec::new();

    loop {
        if checked.elapsed() > Duration::from_millis(350) {
            let now: Vec<Option<SystemTime>> = watched
                .iter()
                .map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
                .collect();
            if now != seen {
                status.lock().unwrap().loading = true;
                let t = Instant::now();
                let target_w = width.or(Some(960));
                match xrust3d_edit::EditLiveSession::open(
                    edit_json,
                    target_w,
                    studio_root,
                    &work_dir,
                ) {
                    Ok(sess) => {
                        let info = sess.vivo_info_json();
                        let audio = sess.preview_audio_wav.clone();
                        watched = sess.watched.clone();
                        seen = watched
                            .iter()
                            .map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
                            .collect();
                        session = Some(sess);
                        let mut s = status.lock().unwrap();
                        s.loading = false;
                        s.version += 1;
                        s.info = info;
                        s.audio = audio;
                        s.error = None;
                        println!(
                            "[vivo-edit] Versión {} lista en {:.2} s",
                            s.version,
                            t.elapsed().as_secs_f64()
                        );
                    }
                    Err(e) => {
                        seen = now;
                        let mut s = status.lock().unwrap();
                        s.loading = false;
                        s.error = Some(format!("{e:#}"));
                        println!("[vivo-edit] {e:#}");
                    }
                }
            }
            checked = Instant::now();
        }

        match work.recv_timeout(Duration::from_millis(120)) {
            Ok(Job::Frame {
                frame,
                free: _,
                graphics,
                reply,
            }) => {
                let res = match session.as_mut() {
                    Some(sess) => sess
                        .render_frame(frame, graphics, &mut rgb)
                        .map(|_| (sess.edit.width, sess.edit.height, rgb.clone())),
                    None => Err(anyhow::anyhow!("El proyecto edit.json aún no ha cargado")),
                };
                let _ = reply.send(res);
            }
            Ok(Job::Camera { reply, .. }) => {
                let _ = reply.send(Ok(View {
                    eye: [0.0, 0.0, 0.0],
                    target: [0.0, 0.0, 0.0],
                    lens: 35.0,
                }));
            }
            Ok(Job::Edit { reply, .. }) => {
                let _ = reply.send(Err(anyhow::anyhow!("El montaje no tiene cámara 3D")));
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

// ---------- The page's server: this computer only ----------

struct Request {
    post: bool,
    origin: String,
    edit: bool,
    path: String,
    query: HashMap<String, String>,
    range: Option<String>,
    host: String,
}

fn read_request(r: &mut BufReader<TcpStream>) -> Result<Option<Request>> {
    let mut line = String::new();
    if r.take(8192).read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (Some(method @ ("GET" | "POST")), Some(target)) = (parts.next(), parts.next()) else { bail!("petición no admitida") };
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let query = query.split('&').filter_map(|p| p.split_once('=')).map(|(k, v)| (k.to_string(), v.replace("%2C", ","))).collect();
    let mut req = Request { path: path.to_string(), query, range: None, host: String::new(),
        post: method == "POST", origin: String::new(), edit: false };
    for _ in 0..100 {
        let mut h = String::new();
        r.take(16384).read_line(&mut h)?;
        let h = h.trim();
        if h.is_empty() {
            return Ok(Some(req));
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.to_ascii_lowercase().as_str() {
                "range" => req.range = Some(v.trim().to_string()),
                "host" => req.host = v.trim().to_string(),
                "origin" => req.origin = v.trim().to_string(),
                "x-xrust3d-edit" => req.edit = v.trim() == "1",
                "content-length" if v.trim() != "0" => bail!("El visor no recibe archivos"),
                "transfer-encoding" => bail!("El visor no recibe archivos"),
                _ => {}
            }
        }
    }
    bail!("demasiadas cabeceras")
}

fn answer(out: &mut TcpStream, code: &str, kind: &str, extra: &str, body: &[u8]) -> Result<()> {
    let head = format!("HTTP/1.1 {code}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{extra}\r\n", body.len());
    out.write_all(head.as_bytes())?;
    out.write_all(body)?;
    Ok(())
}

fn serve(stream: TcpStream, port: u16, jobs: &Sender<Job>, status: &Shared) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let mut out = stream.try_clone()?;
    let mut input = BufReader::new(stream);
    while let Some(q) = read_request(&mut input)? {
        // Another site pointing its name at this computer gets nothing.
        if q.host != format!("localhost:{port}") && q.host != format!("127.0.0.1:{port}") {
            answer(&mut out, "403 Forbidden", "text/plain", "", b"")?;
            continue;
        }
        if q.post {
            if !q.edit || q.origin != format!("http://{}", q.host) || q.path != "/clave" {
                answer(&mut out, "403 Forbidden", "text/plain", "", b"")?;
                continue;
            }
            let result = (|| -> Result<()> {
                let version = q.query.get("v").context("Falta la versión")?.parse()?;
                let action = match q.query.get("accion").map(String::as_str) {
                    Some("deshacer") => Action::Undo,
                    Some("rehacer") => Action::Redo,
                    Some("mover") => {
                        let field=|key:&str|q.query.get(key).context("Falta un parámetro de posición");
                        let at=if field("base")?=="1"{None}else{Some(field("f")?.parse()?)};
                        Action::Move(field("tipo")?=="actor",field("id")?.parse()?,at,
                            [field("x")?.parse()?,field("y")?.parse()?,field("z")?.parse()?])
                    },
                    Some("guardar") => Action::Key(
                        q.query.get("f").context("Falta el fotograma")?.parse()?,
                        q.query.get("c").and_then(|c| parse_view(c)).context("Falta la cámara")?,
                    ),
                    _ => bail!("Acción de cámara desconocida"),
                };
                let (reply, wait) = channel();
                jobs.send(Job::Edit { version, action, reply })?;
                wait.recv()?
            })();
            match result {
                Ok(()) => answer(&mut out, "200 OK", "text/plain", "", b"OK")?,
                Err(e) => answer(&mut out, "409 Conflict", "text/plain; charset=utf-8", "", format!("{e:#}").as_bytes())?,
            }
            continue;
        }
        let frame = q.query.get("f").and_then(|f| f.parse().ok()).unwrap_or(0);
        match q.path.as_str() {
            "/" => answer(&mut out, "200 OK", "text/html; charset=utf-8", "X-Frame-Options: DENY\r\n", PAGE.as_bytes())?,
            "/estado" => {
                let s = status.lock().unwrap();
                let mut v = if s.info.is_object() { s.info.clone() } else { serde_json::json!({}) };
                v["version"] = s.version.into();
                v["cargando"] = s.loading.into();
                v["error"] = s.error.clone().into();
                drop(s);
                answer(&mut out, "200 OK", "application/json", "", v.to_string().as_bytes())?;
            }
            "/cuadro" => {
                let (reply, wait) = channel();
                let graphics = q.query.get("g").is_none_or(|g| g != "0");
                jobs.send(Job::Frame { frame, free: q.query.get("c").and_then(|c| parse_view(c)), graphics, reply })?;
                let png=q.query.get("png").is_some_and(|v|v=="1");
                match wait.recv()?.and_then(|(w, h, rgb)| {
                    if !png {return jpeg(w,h,&rgb);}
                    use image::ImageEncoder;
                    let mut data=Vec::new();
                    image::codecs::png::PngEncoder::new(&mut data).write_image(&rgb,w,h,image::ExtendedColorType::Rgb8)?;
                    Ok(data)
                }) {
                    Ok(j) => answer(&mut out, "200 OK", if png {"image/png"} else {"image/jpeg"}, "", &j)?,
                    Err(e) => answer(&mut out, "503 Service Unavailable", "text/plain; charset=utf-8", "", format!("{e:#}").as_bytes())?,
                }
            }
            "/camara" => {
                let (reply, wait) = channel();
                jobs.send(Job::Camera { frame, reply })?;
                match wait.recv()? {
                    Ok(v) => {
                        let v = serde_json::json!({"eye": v.eye, "target": v.target, "lens": v.lens});
                        answer(&mut out, "200 OK", "application/json", "", v.to_string().as_bytes())?;
                    }
                    Err(e) => answer(&mut out, "503 Service Unavailable", "text/plain; charset=utf-8", "", format!("{e:#}").as_bytes())?,
                }
            }
            "/audio" => {
                let file = status.lock().unwrap().audio.clone();
                match file.and_then(|p| std::fs::File::open(p).ok()) {
                    Some(f) => send_audio(&mut out, f, q.range.as_deref())?,
                    None => answer(&mut out, "404 Not Found", "text/plain", "", b"")?,
                }
            }
            _ => answer(&mut out, "404 Not Found", "text/plain", "", b"")?,
        }
    }
    Ok(())
}

fn parse_view(c: &str) -> Option<View> {
    let n: Vec<f32> = c.split(',').map(|v| v.parse().ok().filter(|v: &f32| v.is_finite())).collect::<Option<_>>()?;
    let [a, b, c, d, e, f, lens] = n[..] else { return None };
    Some(View { eye: [a, b, c], target: [d, e, f], lens: lens.clamp(8.0, 300.0) })
}

fn jpeg(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(rgb.len() / 8);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88).encode(rgb, w, h, image::ExtendedColorType::Rgb8)?;
    Ok(out)
}

/// First and last byte asked for, in a file of `len` bytes.
fn parse_range(range: Option<&str>, len: u64) -> Option<(u64, u64)> {
    let (a, b) = range?.strip_prefix("bytes=")?.split_once('-')?;
    let last = len.checked_sub(1)?;
    let (from, to) = match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(a), Ok(b)) => (a, b.min(last)),
        (Ok(a), Err(_)) => (a, last),
        (Err(_), Ok(n)) => (len.saturating_sub(n), last),
        _ => return None,
    };
    (from <= to).then_some((from, to))
}

fn send_audio(out: &mut TcpStream, mut f: std::fs::File, range: Option<&str>) -> Result<()> {
    let len = f.metadata()?.len();
    let part = parse_range(range, len);
    let (from, to) = part.unwrap_or((0, len.saturating_sub(1)));
    let size = if len == 0 { 0 } else { to - from + 1 };
    let code = if part.is_some() { "206 Partial Content" } else { "200 OK" };
    let where_ = if part.is_some() { format!("Content-Range: bytes {from}-{to}/{len}\r\n") } else { String::new() };
    write!(out, "HTTP/1.1 {code}\r\nContent-Type: audio/wav\r\nContent-Length: {size}\r\nAccept-Ranges: bytes\r\nCache-Control: no-store\r\n{where_}\r\n")?;
    f.seek(SeekFrom::Start(from))?;
    std::io::copy(&mut f.take(size), out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_ranges() {
        assert_eq!(parse_range(Some("bytes=0-"), 100), Some((0, 99)));
        assert_eq!(parse_range(Some("bytes=10-500"), 100), Some((10, 99)));
        assert_eq!(parse_range(Some("bytes=-20"), 100), Some((80, 99)));
        assert_eq!(parse_range(Some("bytes=200-"), 100), None);
        assert_eq!(parse_range(Some("bytes=0-"), 0), None);
        assert_eq!(parse_range(None, 100), None);
    }

    #[test]
    fn free_camera_comes_whole_or_not_at_all() {
        let v = parse_view("1,2,3,4,5,6,35").unwrap();
        assert_eq!((v.eye, v.target, v.lens), ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 35.0));
        assert!(parse_view("1,2,3").is_none() && parse_view("1,2,3,4,5,6,NaN").is_none());
    }
}
