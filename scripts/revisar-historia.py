"""Crea una hoja HTML local con un fotograma del vídeo por toma y los avisos de fluidez."""
import argparse
import base64
import html
import json
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def output(*args):
    return subprocess.check_output(args, encoding="utf-8", errors="replace")


def read_shots(directory, studio, engine):
    plans = [directory / "plan.json"]
    if not plans[0].is_file():
        plans = sorted(directory.glob("c[0-9]*/plan.json"),
                       key=lambda p: int(p.parent.name[1:]))
    if not plans:
        raise ValueError(f"No hay capítulos en {directory}")
    offset, result = 0.0, []
    for path in plans:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        chapter = path.parent.name
        fps = data.get("fps", 30)
        starts = [s["camera"][0][0] for s in data["shots"]] + [data["end"]]
        if starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:])):
            raise ValueError(f"{chapter} necesita planos en orden desde el cuadro cero")
        log = output(engine, "--root", studio, "fluidez", chapter, "--plan", path)
        warnings = []
        for line in log.splitlines():
            match = re.match(r"\s*(\d+\.\d+)s\s+(.+)", line)
            if match:
                warnings.append((float(match[1]), " ".join(match[2].split())))
        for shot, a, b in zip(data["shots"], starts, starts[1:]):
            # fluidez prints hundredths of a second. Resolve to the original frame.
            notes = [(offset + t, line) for t, line in warnings if a <= round(t * fps) < b]
            result.append((chapter, shot["name"], offset + a / fps, offset + (a + b) / (2 * fps), notes))
        offset += starts[-1] / fps
    return result, offset


def thumbnails(video, shots, total, tmp):
    raw = output("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=duration,avg_frame_rate,r_frame_rate", "-of", "json", video)
    stream = json.loads(raw)["streams"][0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    if abs(float(stream["duration"]) - total) > 2 / fps or abs(float(Fraction(stream["r_frame_rate"])) - fps) > 0.001:
        raise ValueError("El vídeo debe tener los mismos capítulos, duración y ritmo constante que los planes")
    frames = [int(mid * fps + 1e-5) for _, _, _, mid, _ in shots]
    if len(set(frames)) != len(shots):
        raise ValueError("Hay tomas más cortas que un fotograma del vídeo")
    # A balanced tree keeps the FFmpeg expression stack shallow on long films.
    def select(group):
        if len(group) < 12:
            return "(" + "+".join(f"eq(n,{n})" for n in group) + ")"
        i = len(group) // 2
        return f"if(lt(n,{group[i]}),{select(group[:i])},{select(group[i:])})"

    filters = "select='" + select(frames) + "',scale=400:-2:flags=lanczos"
    vf = tmp / "fotogramas.txt"
    vf.write_text(filters, encoding="ascii")
    args = ["-vf", filters] if len(filters) < 28000 else ["-/filter:v", vf]
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-an", "-sn", *args,
                    "-fps_mode", "vfr", "-q:v", "3", tmp / "%05d.jpg"], check=True)
    if len(list(tmp.glob("*.jpg"))) != len(frames):
        raise ValueError("Faltan miniaturas. Comprueba el montaje y la duración del vídeo")
    return [base64.b64encode((tmp / f"{n+1:05d}.jpg").read_bytes()).decode() for n in range(len(shots))]


def stamp(t):
    m, s = divmod(round(t * 100), 6000)
    return f"{m:02}:{s/100:05.2f}"


def report(title, video, shots, images):
    esc = html.escape
    chapters = dict.fromkeys(shot[0] for shot in shots)
    count = sum(bool(shot[4]) for shot in shots)
    cards = []
    for i, ((ch, name, start, mid, notes), image) in enumerate(zip(shots, images), 1):
        links = "".join(f'<button data-t="{t:.4f}"><b>{stamp(t)}</b> {esc(line)}</button>' for t, line in notes)
        cards.append(f'''<article data-cap="{esc(ch)}" data-aviso="{int(bool(notes))}">
<button class="foto" data-t="{start:.4f}"><img loading="lazy" alt="Plano {i}" src="data:image/jpeg;base64,{image}">
<strong>{i:03} · {esc(ch)} · {esc(name)}</strong><time>{stamp(start)}</time></button>{links}</article>''')
    return f'''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · ISCO</title>
<style>
*{{box-sizing:border-box}}body{{background:#101718;color:#f5f2e9;font:16px/1.45 system-ui;margin:auto;max-width:1550px;padding:2vw}}
h1{{line-height:1.1;margin:.3em 0}}header>small,b{{color:#f7ce79}}header>small{{letter-spacing:2px}}
header p{{max-width:76ch;color:#c5d3d0}}main{{display:grid;grid-template-columns:38% 1fr;gap:20px}}aside{{position:sticky;top:10px;align-self:start}}
video{{display:block;width:100%;max-height:52vh;background:black;object-fit:contain}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));align-items:start;gap:14px}}
article{{background:#1b282b;border-radius:8px;overflow:hidden}}img{{width:100%;display:block;max-height:365px;object-fit:contain;background:#111}}
button,select{{color:inherit;background:#203135;border:0;text-align:left;font:inherit;padding:.6em;cursor:pointer}}button{{width:100%;font-size:14px;border-top:1px solid #30494c}}button:hover,button:focus{{background:#285249}}.foto{{padding:0 0 .7em}}strong,time{{display:inline-block;margin:.65em 0 0 .7em}}time{{color:#85e0bb}}select,label{{margin:12px 9px 5px 0;display:inline-block}}#total{{color:#85e0bb}}
@media(max-width:850px){{main{{display:block}}aside{{background:#101718;top:0;padding:6px 0}}video{{max-height:29vh}}}}
</style>
<header><small>ISCO · REVISIÓN DEL MONTAJE</small><h1>{esc(title)}</h1>
<p>{len(shots)} planos en {len(chapters)} capítulos. Hay avisos en {count} planos. Son pistas para revisar la puesta en escena. La cámara, una puerta o una mesa pueden ocultar un movimiento a propósito.</p></header>
<main><aside><video controls preload="metadata" playsinline poster="data:image/jpeg;base64,{images[0]}" src="{esc(video.as_uri())}"></video>
<select id="cap" aria-label="Capítulo"><option value="">Todos los capítulos</option>{''.join(f'<option>{esc(ch)}</option>' for ch in chapters)}</select>
<label><input id="solo" type="checkbox"> Solo con avisos</label> <span id="total"></span>
<p>Pulsa una imagen para ver la toma desde el inicio o un aviso para saltar a ese instante.</p>
<details><summary>Abrir el vídeo en otro equipo</summary><p>Selecciona una copia de {esc(video.name)}. El vídeo se queda en tu dispositivo.</p><input type="file" id="archivo" accept="video/*"></details></aside>
<section>{''.join(cards)}</section></main>
<script>
const player=document.querySelector('video'),cap=document.querySelector('#cap'),solo=document.querySelector('#solo');
function filter(){{
 let n=0;
 for(const el of document.querySelectorAll('article')){{
  el.hidden=(!!cap.value&&el.dataset.cap!==cap.value)||(solo.checked&&el.dataset.aviso==="0");
  if(!el.hidden)n++;
 }}
 document.querySelector('#total').textContent=n+' planos';
}}
cap.onchange=solo.onchange=filter;filter();
let local;
document.querySelector('#archivo').onchange=e=>{{
 const file=e.target.files[0];if(!file)return;
 if(local)URL.revokeObjectURL(local);
 local=URL.createObjectURL(file);player.src=local;
}};
player.addEventListener('error',()=>{{document.querySelector('details').open=true;}});
document.querySelector('section').onclick=e=>{{
 const btn=e.target.closest('button');if(!btn)return;
 player.currentTime=+btn.dataset.t;player.play().catch(()=>{{}});
}};
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historia", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motor", type=Path, default=ENGINE / "target/release/xrust3d.exe")
    parser.add_argument("--titulo")
    args = parser.parse_args()
    folder = args.historia.resolve()
    video = args.video.resolve()
    studio = next((p.parent for p in folder.parents if p.name == "episodes"), None)
    if studio is None:
        parser.error("Elige una carpeta del estudio dentro de episodes")
    shots, duration = read_shots(folder, studio, args.motor.resolve())
    with tempfile.TemporaryDirectory() as work:
        images = thumbnails(video, shots, duration, Path(work))
    page = report(args.titulo or folder.name.replace("_", " ").capitalize(), video, shots, images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)
    print(f"{len(shots)} planos, {sum(len(s[4]) for s in shots)} avisos. {args.out}")


if __name__ == "__main__":
    main()
