# `examples/editor_demo` — Showcase NLE GPU de `xrust3d`

Demostración de 12 segundos en 1920×1080 que ejercita el editor de video por GPU (`xrust3d-edit`) sobre tres vídeos hechos con el motor. Los `.mp4` no van en el repositorio: para repetirla, cambia las rutas de `sources` en `edit.json` por vídeos tuyos.


- **Adaptación `blur_fill` en GPU** (clips verticales 9:16 integrados en lienzo 16:9 con fondo desenfocado).
- **Picture-in-Picture** con esquinas redondeadas SDF, borde, sombra suave y entrada `pop`.
- **Pantalla dividida** comparando 2 videos con LUTs 3D distintas (`film_warm` vs `vivid_pop`).
- **Transiciones GPU con motion blur** (`whip_left`, `zoom_push`, `circle_open`).
- **Gráficos vectoriales `resvg`** (`title`, `lower_third`, `chapter`, `callout`, `svg` personalizado y `progress_bar`).
- **Subtítulos `karaoke`** importados desde `subtitulos.srt`.
- **Mezcla de audio broadcast** con J/L-cuts, cadena vocal, SFX automáticos de transición, SFX sintetizados (`boom`, `chime`, `riser`) y normalización `-14.5 LUFS`.

## Comandos

```powershell
# Validar sin GPU
.\target\release\xrust3d.exe edit validate examples\editor_demo\edit.json

# Hoja de contacto rápida
.\target\release\xrust3d.exe edit board examples\editor_demo\edit.json --out examples\editor_demo\board.jpg

# Vista previa interactiva en navegador con audio real
.\target\release\xrust3d.exe vivo --edit examples\editor_demo\edit.json

# Render final GPU + NVENC + auditoría QA
.\target\release\xrust3d.exe edit render examples\editor_demo\edit.json --out examples\editor_demo\editor_demo.mp4 --encoder nvenc --qa
```
