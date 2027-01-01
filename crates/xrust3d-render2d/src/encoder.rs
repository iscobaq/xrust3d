use anyhow::{bail, Context, Result};
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoder {
    Auto,
    Nvenc,
    X264,
    Lossless,
    Master10,
    Alpha,
    Graphics,
}

const NVENC: &[&str] = &[
    "-c:v",
    "h264_nvenc",
    "-preset",
    "p4",
    "-cq",
    "16",
    "-b:v",
    "0",
    "-profile:v",
    "high",
];
const X264: &[&str] = &["-c:v", "libx264", "-preset", "fast", "-crf", "14"];

impl VideoEncoder {
    fn args(self) -> Result<&'static [&'static str]> {
        match self {
            Self::Nvenc => Ok(NVENC),
            Self::X264 => Ok(X264),
            Self::Master10 => Ok(&["-c:v","libx264","-preset","fast","-crf","0","-pix_fmt","yuv444p10le"]),
            Self::Alpha | Self::Graphics => Ok(&["-c:v","qtrle","-pix_fmt","argb"]),
            Self::Lossless => Ok(&[
                "-c:v",
                "libx264rgb",
                "-preset",
                "fast",
                "-crf",
                "0",
                "-pix_fmt",
                "rgb24",
                "-colorspace",
                "rgb",
                "-color_range",
                "pc",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "iec61966-2-1",
            ]),
            Self::Auto => bail!("Elige nvenc o x264 para la prueba individual"),
        }
    }

    /// Listing FFmpeg codecs cannot establish that the driver and hardware actually work.
    /// Send a single frame with the same encoder settings as the requested export.
    pub fn probe(self, w: u32, h: u32, fps: u32) -> Result<()> {
        let args = self.args()?;
        anyhow::ensure!(
            w > 0 && h > 0 && w % 2 == 0 && h % 2 == 0 && fps > 0,
            "H.264 requiere dimensiones pares positivas y fps > 0"
        );
        let mut proc = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                if self == Self::Lossless {
                    "rgb24"
                } else {
                    "yuv420p"
                },
                "-s",
                &format!("{w}x{h}"),
                "-framerate",
                &fps.to_string(),
                "-i",
                "pipe:0",
                "-frames:v",
                "1",
            ])
            .args(args)
            .args(["-f", "null", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("No se pudo iniciar ffmpeg")?;
        let mut stdin = proc.stdin.take().context("FFmpeg sin entrada")?;
        let write = (|| -> std::io::Result<()> {
            let mut size = u64::from(w) * u64::from(h);
            let planes: &[u8] = if self == Self::Lossless {
                size *= 3;
                &[0]
            } else {
                &[16, 128]
            };
            for &value in planes {
                let bytes = [value; 16384];
                let mut left = size;
                while left > 0 {
                    let n = left.min(bytes.len() as u64) as usize;
                    stdin.write_all(&bytes[..n])?;
                    left -= n as u64;
                }
                size /= 2;
            }
            Ok(())
        })();
        drop(stdin);
        let out = proc.wait_with_output()?;
        if !out.status.success() {
            let msg = String::from_utf8_lossy(&out.stderr);
            bail!(
                "{self:?} {w}x{h} @ {fps} fps — {}",
                msg.lines().next().unwrap_or("falló el codificador")
            );
        }
        write?;
        Ok(())
    }

    fn resolve(self, probe: impl Fn(Self) -> Result<()>) -> Result<Self> {
        if self != Self::Auto {
            return Ok(self);
        }
        if let Err(nv_error) = probe(Self::Nvenc) {
            probe(Self::X264)
                .with_context(|| format!("No se pudo iniciar NVENC ({nv_error}) ni x264"))?;
            eprintln!("[xrust3d] {nv_error}. Se usará libx264.");
            return Ok(Self::X264);
        }
        Ok(Self::Nvenc)
    }

    pub(crate) fn configure(self, cmd: &mut Command, w: u32, h: u32, fps: u32) -> Result<()> {
        let selected = self.resolve(|enc| enc.probe(w, h, fps))?;
        // Set frame metadata as well as encoder options. Some FFmpeg builds prefer
        // the frame tags and otherwise emit unspecified transfer and primaries.
        if selected == Self::Master10 {
            cmd.args(["-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv444p10le,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",
                "-colorspace","bt709","-color_trc","iec61966-2-1","-color_primaries","bt709"]);
        } else if matches!(selected, Self::Alpha | Self::Graphics) {
            cmd.args(["-f", "mov"]);
        } else if selected == Self::Lossless {
            cmd.args(["-vf", "format=rgb24,setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=gbr"]);
        } else {
            cmd.args([
                "-vf",
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
            ]);
        }
        cmd.args(selected.args()?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_selection_respects_hardware_and_explicit_choice() {
        use VideoEncoder::*;
        assert_eq!(Auto.resolve(|_| Ok(())).unwrap(), Nvenc);
        assert_eq!(
            Auto.resolve(|enc| {
                anyhow::ensure!(enc == X264, "sin hardware");
                Ok(())
            })
            .unwrap(),
            X264
        );
        assert!(Auto.resolve(|_| bail!("sin FFmpeg")).is_err());
        for fixed in [Nvenc, X264, Lossless] {
            assert_eq!(
                fixed
                    .resolve(|_| panic!("explicit selection must skip probing"))
                    .unwrap(),
                fixed
            );
        }
    }
}
