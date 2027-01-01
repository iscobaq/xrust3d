use crate::timeline::{CompiledClip, CompiledEdit, ResolvedSource};
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

/// Decoded RGBA8 frame ready to upload to GPU texture.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Sequential FFmpeg video pipe for blazing-fast streaming renders (zero temp files on disk!).
pub struct PipeVideoDecoder {
    child: Child,
    stdout: ChildStdout,
    pub width: u32,
    pub height: u32,
    next_frame_idx: u32,
    last_frame: Option<DecodedFrame>,
    eof: bool,
}

impl PipeVideoDecoder {
    pub fn open(
        path: &Path,
        trim_start: f64,
        speed: f64,
        out_fps: u32,
        target_w: u32,
        target_h: u32,
    ) -> Result<Self> {
        Self::open_from(path, trim_start, speed, out_fps, target_w, target_h, 0)
    }

    fn open_from(path: &Path, trim_start: f64, speed: f64, out_fps: u32,
                 target_w: u32, target_h: u32, first: u32) -> Result<Self> {
        // Hybrid seek: fast keyframe seek up to 2s before target, then exact decode seek!
        let pre_seek = (trim_start - 2.0).max(0.0);
        let mut fine_seek = (trim_start - pre_seek).max(0.0);

        let mut vf_parts = Vec::new();
        if (speed - 1.0).abs() > 1e-4 {
            vf_parts.push(format!("setpts=PTS/{speed:.6}"));
            // Frame trimming happens after speed adjustment.
            fine_seek /= speed;
        }
        vf_parts.push(format!("fps={out_fps}"));
        // Both preview and delivery seek on the same integer output grid, after speed and FPS.
        let skip = (fine_seek * f64::from(out_fps) - 1e-7).ceil().max(0.0) as u64 + u64::from(first);
        if skip != 0 { vf_parts.push(format!("trim=start_frame={skip},setpts=PTS-STARTPTS")); }
        vf_parts.push(format!("scale={target_w}:{target_h}:flags=lanczos"));

        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        if pre_seek > 0.001 {
            cmd.args(["-ss", &format!("{pre_seek:.6}")]);
        }
        cmd.arg("-i").arg(path);
        cmd.args([
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &vf_parts.join(","),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("No se pudo abrir decoder FFmpeg para {}", path.display()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("Decoder FFmpeg sin stdout"))?;

        Ok(Self {
            child,
            stdout,
            width: target_w,
            height: target_h,
            next_frame_idx: first,
            last_frame: None,
            eof: false,
        })
    }

    /// Read up to local frame `local_idx` (sequentially, skipping ahead if needed; holds last frame on EOF).
    pub fn frame_at(&mut self, local_idx: u32) -> Result<DecodedFrame> {
        let frame_bytes = (self.width as usize) * (self.height as usize) * 4;
        while !self.eof && self.next_frame_idx <= local_idx {
            let mut buf = vec![0u8; frame_bytes];
            match read_exact_or_eof(&mut self.stdout, &mut buf)? {
                true => {
                    self.last_frame = Some(DecodedFrame {
                        width: self.width,
                        height: self.height,
                        rgba: buf,
                    });
                    self.next_frame_idx += 1;
                }
                false => {
                    self.eof = true;
                    anyhow::ensure!(self.child.wait()?.success(), "Fallo de FFmpeg al leer el video");
                }
            }
        }
        if let Some(f) = &self.last_frame {
            Ok(f.clone())
        } else {
            bail!("No se pudo leer el primer fotograma del tramo solicitado")
        }
    }
}

impl Drop for PipeVideoDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_exact_or_eof(r: &mut impl Read, mut buf: &mut [u8]) -> Result<bool> {
    let mut read_any = false;
    while !buf.is_empty() {
        match r.read(buf) {
            Ok(0) => {
                anyhow::ensure!(!read_any, "Fotograma RGBA truncado");
                return Ok(false);
            }
            Ok(n) => {
                read_any = true;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(read_any)
}

/// Compute smart decode dimensions preserving exact source aspect ratio without wasting bandwidth on 4K→1080p.
pub fn compute_decode_dims(
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
) -> (u32, u32) {
    let sw = src_w.max(2);
    let sh = src_h.max(2);
    // Allow up to 1.5x canvas max edge so punch-ins stay razor sharp without decoding excessive 4K/8K
    let max_edge = (canvas_w.max(canvas_h) as f64 * 1.5).round() as u32;
    let cur_max = sw.max(sh);
    let (w, h) = if cur_max > max_edge {
        let s = max_edge as f64 / cur_max as f64;
        ((sw as f64 * s).round() as u32, (sh as f64 * s).round() as u32)
    } else {
        (sw, sh)
    };
    // Ensure even dimensions >= 2
    ((w & !1).max(2), (h & !1).max(2))
}

/// Unified frame provider supporting BOTH sequential streaming (`render_edit`)
/// AND random-access cached decoding (`vivo`, `preview`, `--board`).
pub struct FrameProvider {
    canvas_w: u32,
    canvas_h: u32,
    fps: u32,
    /// Preloaded static images & color cards keyed by `source_key`.
    static_frames: HashMap<String, DecodedFrame>,
    /// Active sequential pipe decoders keyed by `clip.index`.
    pipes: HashMap<usize, PipeVideoDecoder>,
    /// Last frame used by each pipe so we know when to close finished clips.
    pipe_last_needed: HashMap<usize, u32>,
    /// Random-access LRU cache for `vivo` / `preview` keyed by `(clip, local frame)`.
    lru_map: HashMap<(usize, u32), DecodedFrame>,
    lru_order: VecDeque<(usize, u32)>,
    cached_bytes: usize,
}

impl FrameProvider {
    pub fn new(edit: &CompiledEdit, streaming: bool) -> Result<Self> {
        let mut static_frames = HashMap::new();
        for (key, src) in &edit.sources {
            match src {
                ResolvedSource::Image { path, .. } => {
                    let img = image::open(path)
                        .with_context(|| format!("Error cargando imagen {}", path.display()))?
                        .to_rgba8();
                    let (w, h) = img.dimensions();
                    let (dw, dh) = compute_decode_dims(w, h, edit.width, edit.height);
                    let final_img = if (dw, dh) != (w, h) {
                        image::imageops::resize(
                            &img,
                            dw,
                            dh,
                            image::imageops::FilterType::Lanczos3,
                        )
                    } else {
                        img
                    };
                    static_frames.insert(
                        key.clone(),
                        DecodedFrame {
                            width: dw,
                            height: dh,
                            rgba: final_img.into_raw(),
                        },
                    );
                }
                ResolvedSource::Color {
                    top_rgb,
                    bottom_rgb,
                } => {
                    let frame = build_gradient_frame(64, 64, *top_rgb, *bottom_rgb);
                    static_frames.insert(key.clone(), frame);
                }
                ResolvedSource::Video { .. } => {}
            }
        }

        // In streaming mode, compute the last output frame each clip is ever needed
        // (including any outgoing transition overlap on the next clip of the same track!)
        let mut pipe_last_needed = HashMap::new();
        if streaming {
            for c in &edit.clips {
                let mut last = c.end_frame;
                for other in &edit.clips {
                    if let Some(tr) = &other.transition_in {
                        if tr.from_clip == Some(c.index) {
                            last = last.max(other.start_frame + tr.duration_frames);
                        }
                    }
                }
                pipe_last_needed.insert(c.index, last);
            }
        }

        Ok(Self {
            canvas_w: edit.width,
            canvas_h: edit.height,
            fps: edit.fps,
            static_frames,
            pipes: HashMap::new(),
            pipe_last_needed,
            lru_map: HashMap::new(),
            lru_order: VecDeque::new(),
            cached_bytes: 0,
        })
    }

    /// Release any streaming decoders whose clips have finished before `current_frame`.
    pub fn retire_finished(&mut self, current_frame: u32) {
        self.pipes.retain(|clip_idx, _| {
            self.pipe_last_needed
                .get(clip_idx)
                .is_none_or(|&last| current_frame < last)
        });
    }

    /// Fetch RGBA8 frame for `clip` at output timeline `frame` in sequential streaming mode.
    pub fn get_streaming_frame(
        &mut self,
        edit: &CompiledEdit,
        clip: &CompiledClip,
        frame: u32,
    ) -> Result<DecodedFrame> {
        if let Some(st) = self.static_frames.get(&clip.source_key) {
            return Ok(st.clone());
        }
        let local_idx = frame.saturating_sub(clip.start_frame);
        if !self.pipes.contains_key(&clip.index) {
            let ResolvedSource::Video { path, info, .. } = &edit.sources[&clip.source_key] else {
                bail!("Fuente inesperada '{}'", clip.source_key);
            };
            let (dw, dh) = compute_decode_dims(info.width, info.height, self.canvas_w, self.canvas_h);
            let dec = PipeVideoDecoder::open(
                path,
                clip.trim_start,
                clip.speed,
                self.fps,
                dw,
                dh,
            )?;
            self.pipes.insert(clip.index, dec);
        }
        let dec = self.pipes.get_mut(&clip.index).unwrap();
        dec.frame_at(local_idx)
    }

    /// Fetch RGBA8 frame for `clip` at arbitrary output timeline `frame` (random access with LRU cache).
    pub fn get_random_access_frame(
        &mut self,
        edit: &CompiledEdit,
        clip: &CompiledClip,
        frame: u32,
    ) -> Result<DecodedFrame> {
        if let Some(st) = self.static_frames.get(&clip.source_key) {
            return Ok(st.clone());
        }
        let ResolvedSource::Video { path, info, .. } = &edit.sources[&clip.source_key] else {
            bail!("Fuente inesperada '{}'", clip.source_key);
        };
        let local_idx = frame.saturating_sub(clip.start_frame);
        let cache_key = (clip.index, local_idx);
        if let Some(hit) = self.lru_map.get(&cache_key) {
            self.lru_order.retain(|k| k != &cache_key);
            self.lru_order.push_back(cache_key);
            return Ok(hit.clone());
        }

        let (dw, dh) = compute_decode_dims(info.width, info.height, self.canvas_w, self.canvas_h);
        // A random seek decodes to the requested point inside FFmpeg. Adjacent requests
        // continue on the existing pipe. Never quantize time into 60 Hz buckets.
        if self.pipes.get(&clip.index).is_none_or(|p| local_idx < p.next_frame_idx || local_idx > p.next_frame_idx.saturating_add(8)) {
            self.pipes.clear();
            let pipe = PipeVideoDecoder::open_from(path, clip.trim_start, clip.speed, self.fps, dw, dh, local_idx)?;
            self.pipes.insert(clip.index, pipe);
        }
        let decoded = match self.pipes.get_mut(&clip.index).unwrap().frame_at(local_idx) {
            Ok(f) => f,
            Err(_) if local_idx > 0 => {
                // A hold beyond EOF must resolve to the last frame, just like streaming.
                self.pipes.clear();
                self.get_streaming_frame(edit,clip,frame)?
            }
            Err(err) => return Err(err),
        };
        const LIMIT: usize = 96 * 1024 * 1024;
        while self.cached_bytes + decoded.rgba.len() > LIMIT || self.lru_order.len() >= 64 {
            let Some(old) = self.lru_order.pop_front() else { break };
            if let Some(out) = self.lru_map.remove(&old) { self.cached_bytes -= out.rgba.len(); }
        }
        if decoded.rgba.len() <= LIMIT {
            self.cached_bytes += decoded.rgba.len();
            self.lru_order.push_back(cache_key);
            self.lru_map.insert(cache_key, decoded.clone());
        }
        Ok(decoded)
    }
}

/// Convenience API for callers requesting a timestamp outside an edit timeline.
pub fn decode_single_video_frame(path: &Path, time_sec: f64, target_w: u32, target_h: u32) -> Result<DecodedFrame> {
    let mut pipe = PipeVideoDecoder::open(path, time_sec, 1.0, 120, target_w, target_h)?;
    pipe.frame_at(0)
}

/// Build a smooth vertical gradient RGBA8 texture for `SourceSpec::Color`.
pub fn build_gradient_frame(w: u32, h: u32, top: [u8; 3], bottom: [u8; 3]) -> DecodedFrame {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let denom = (h.saturating_sub(1)).max(1) as f32;
    for y in 0..h {
        let t = y as f32 / denom;
        let r = (top[0] as f32 * (1.0 - t) + bottom[0] as f32 * t).round() as u8;
        let g = (top[1] as f32 * (1.0 - t) + bottom[1] as f32 * t).round() as u8;
        let b = (top[2] as f32 * (1.0 - t) + bottom[2] as f32 * t).round() as u8;
        for _ in 0..w {
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    DecodedFrame {
        width: w,
        height: h,
        rgba,
    }
}

/// Helper to read all paths watched by `vivo` (edit.json + sources + LUTs + words + ayudas).
pub fn watched_files(edit: &CompiledEdit, edit_json: &Path) -> Vec<PathBuf> {
    let mut out = vec![edit_json.to_path_buf()];
    if let Some(ap) = &edit.ayudas_path {
        out.push(ap.clone());
    }
    if let Some(sub) = &edit.subtitles {
        if let Some(f) = &sub.file {
            out.push(crate::timeline::resolve_asset_path(f, &edit.base_dir, None));
        }
    }
    for src in edit.sources.values() {
        if let ResolvedSource::Video {
            words_path: Some(wp),
            ..
        } = src
        {
            out.push(wp.clone());
        }
    }
    out.sort();
    out.dedup();
    out
}
