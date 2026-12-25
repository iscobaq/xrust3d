//! `xrust3d vivo`: the episode in a page of this computer, rendered on demand by the real engine
//! and loaded again every time one of its files is saved.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use xrust3d_core::{compile_plan, StudioPaths};
use xrust3d_render3d::live::{LiveScene, View};
use xrust3d_render3d::Render3dEngine;

const PAGE: &str = include_str!("vivo.html");

enum Job {
    Frame { frame: u32, free: Option<View>, graphics: bool, reply: Sender<Result<(u32, u32, Vec<u8>)>> },
    Camera { frame: u32, reply: Sender<Result<View>> },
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

    let mut studio = Studio { paths, o: &o, plan, source_dir, engine: None, live: None, files: Vec::new(), seen: Vec::new() };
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
    /// Models of the loaded plan, watched too.
    files: Vec<PathBuf>,
    seen: Vec<Option<SystemTime>>,
}

impl Studio<'_> {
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
        let ir = compile_plan(&self.plan, &self.paths.episodes)?;
        self.files = ir.models.values().flatten().filter_map(|p| p.file.as_ref()).map(|f| self.paths.root.join(f)).collect();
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
        let info = serde_json::json!({
            "nombre": self.o.episode, "fps": ir.fps, "fin": ir.end, "audio": audio.is_some(),
            "planos": ir.shots.iter().map(|s| serde_json::json!({"nombre": s.name, "inicio": s.start, "fin": s.end})).collect::<Vec<_>>(),
        });
        let work = self.paths.episode_work(self.o.episode).join("vivo");
        let engine = &mut self.engine.as_mut().expect("engine").0;
        self.live = Some(engine.open_live(ir, &self.source_dir, &work)?);
        Ok((info, audio))
    }
}

// ---------- The page's server: this computer only ----------

struct Request {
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
    let (Some("GET"), Some(target)) = (parts.next(), parts.next()) else { bail!("petición no admitida") };
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let query = query.split('&').filter_map(|p| p.split_once('=')).map(|(k, v)| (k.to_string(), v.replace("%2C", ","))).collect();
    let mut req = Request { path: path.to_string(), query, range: None, host: String::new() };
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
        let frame = q.query.get("f").and_then(|f| f.parse().ok()).unwrap_or(0);
        match q.path.as_str() {
            "/" => answer(&mut out, "200 OK", "text/html; charset=utf-8", "", PAGE.as_bytes())?,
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
                match wait.recv()?.and_then(|(w, h, rgb)| jpeg(w, h, &rgb)) {
                    Ok(j) => answer(&mut out, "200 OK", "image/jpeg", "", &j)?,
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
