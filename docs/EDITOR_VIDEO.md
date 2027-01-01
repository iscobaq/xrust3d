# xrust3d — Editor de Video NLE por GPU (`xrust3d-edit`)

Para un máster de vídeo RGB sin pérdida, usa `xrust3d edit render edit.json --limpio --encoder lossless --out master.mp4`. Requiere FFmpeg con `libx264rgb`. Las escenas 3D administradas por el editor se vuelven a renderizar si la caché usa compresión con pérdida o cambia el WAV de un personaje. Los archivos externos aportados por el usuario se conservan. El audio sigue en AAC.

`xrust3d` integra un motor completo de edición de video no lineal (**NLE**) acelerado por GPU (`wgpu`) + gráficos vectoriales (`resvg`) + mezcla de audio broadcast (`xrust3d-audio`, `-14.5 LUFS`) + codificación directa NVENC/x264 — **todo dentro del mismo binario Rust**, sin tocar nada del pipeline 3D y sin depender de Chromium ni archivos temporales de fotogramas.

Puedes editar tus propios videos reales (tú hablando a cámara + B-roll + fotos + música + SFX + subtítulos dinámicos) e incluso **intercalar escenas 3D nativas de `xrust3d`** (`"kind": "scene3d"`) dentro de la misma línea de tiempo.

Las escenas 3D generadas guardan una firma `.mp4.xr-cache` junto al vídeo. La firma incluye el plan compilado, sus modelos, palabras y ayudas, la mezcla de audio y la versión. Si cambian, la siguiente exportación regenera esa escena. También la regenera si la exportación es más grande que el vídeo guardado; una más pequeña, la hoja de contacto y la vista previa lo aprovechan. `edit validate` funciona aunque la escena aún no esté renderizada: toma la duración del plan y lo avisa. Un `cached_mp4` explícito que ya existe sin firma se trata como un vídeo aportado por el usuario y se conserva. El codificador elegido en `edit render` se pasa también a las escenas 3D. Con `--encoder auto` se prueba NVENC y, si falla al inicializarse, x264.

---

## Flujo rápido (3 pasos con o sin IA)

### 1. Inspeccionar tu material bruto (metadatos, silencios y hojas de contacto)

```powershell
xrust3d inspect .\mis_videos\ --silences --sheets .\mis_videos\_sheets
```

Esto detecta resolución, FPS, duración, segmentos de voz frente a silencios muertos y genera hojas de contacto JPEG con marcas de tiempo para que tú o una IA podáis ver exactamente qué pasa en cada segundo de cada clip.

### 2. Generar un montaje automático o editar `edit.json`

```powershell
xrust3d edit auto `
  --main .\mis_videos\yo_hablando.mp4 `
  --broll .\mis_videos\broll\ `
  --music .\musica\fondo.mp3 `
  --words .\mis_videos\yo_hablando.srt `
  --speaker "ISCO" `
  --role "Creador · xrust3d" `
  --style youtube `
  --out .\proyecto\edit.json
```

En el montaje automático, `--style` elige el ritmo y la composición. Puedes usar `youtube`, `shorts` o `documentary`. Los tres parten del color de origen, sin LUT, viñeta ni grano automáticos. Añade estos efectos en `color` cuando los necesites.

En un montaje que ya tiene corrección de color, usa `xrust3d edit render edit.json --limpio --out revision.mp4` para omitir el color de los clips y del proyecto, incluidas las LUT. Se conservan las transiciones del montaje, los recortes, el diseño, los gráficos y el audio. La opción se hereda en las escenas 3D generadas y su caché. Los filtros ya grabados en un archivo de vídeo forman parte de sus píxeles.

### 3. Previsualizar en vivo, revisar storyboard y renderizar el MP4 final

```powershell
# Validar sin GPU (archivos, LUTs, cortes, sincronía, avisos de ritmo)
xrust3d edit validate .\proyecto\edit.json

# Hoja de contacto rápida del montaje editado
xrust3d edit board .\proyecto\edit.json --out .\proyecto\board.jpg

# Vista previa interactiva en el navegador con recarga automática al guardar + audio real
xrust3d vivo --edit .\proyecto\edit.json

# Render final 100% GPU + NVENC + audio -14.5 LUFS + QA opcional
xrust3d edit render .\proyecto\edit.json --out .\proyecto\final.mp4 --encoder nvenc --qa
```

---

## Estructura de `edit.json`

```json
{
  "version": 1,
  "name": "mi_video_pro",
  "portrait": false,
  "fps": 30,
  "background": "#0b0d12",
  "sources": {
    "main": { "kind": "video", "path": "yo.mp4", "words": "yo.srt" },
    "broll1": { "kind": "video", "path": "clips/demo.mp4" },
    "foto1": { "kind": "image", "path": "fotos/esquema.png" },
    "intro3d": { "kind": "scene3d", "plan": "../episodes/mi_escena/plan.json" }
  },
  "clips": [
    {
      "id": "hook",
      "source": "main",
      "track": 0,
      "trim_start": 0.4,
      "trim_end": 4.8,
      "transform": {
        "scale": [
          { "t": 0.0, "v": 1.0, "ease": "linear" },
          { "t": 4.4, "v": 1.07, "ease": "smoothstep" }
        ]
      },
      "l_cut": 0.12
    },
    {
      "id": "broll_pip",
      "source": "broll1",
      "track": 1,
      "at": 1.5,
      "trim_start": 2.0,
      "duration": 2.8,
      "layout": "pip_top_right",
      "fit": "cover",
      "transform": { "enter": "pop", "exit": "fade" },
      "frame": {
        "radius": 24,
        "border_width": 3,
        "border_color": "#ffffff",
        "shadow_blur": 30,
        "shadow_opacity": 0.55,
        "shadow_offset": [0, 10]
      }
    }
  ],
  "color": {
    "lut": "teal_orange",
    "lut_intensity": 0.75,
    "exposure": 0.05,
    "contrast": 1.04,
    "vibrance": 0.12,
    "vignette": 0.16,
    "grain": 0.015
  },
  "graphics": [
    {
      "kind": "lower_third",
      "start": 0.5,
      "end": 3.8,
      "text": "ISCO",
      "subtitle": "Motor Rust NLE + 3D",
      "accent": "#ff9355"
    },
    { "kind": "progress_bar", "start": 0.0, "accent": "#ffd84d" }
  ],
  "subtitles": {
    "enabled": true,
    "style": "karaoke",
    "highlight_color": "#ffd84d",
    "max_words": 4
  },
  "audio": {
    "voice_chain": { "enabled": true, "highpass_hz": 80, "presence_db": 2.0, "warmth_db": 1.0, "comp_ratio": 2.6 },
    "sidechain_ducking": true,
    "auto_transition_sfx": true,
    "music": [{ "path": "musica.mp3", "volume": 0.35, "loop_to_end": true }],
    "sfx": [{ "at": 1.5, "sound": "whoosh_fast", "volume": 0.4 }],
    "master_lufs": -14.5,
    "ceiling_dbtp": -1.0
  }
}
```

Todos los campos, con su valor por defecto y para qué sirven, están en [`edit.v1.schema.json`](../crates/xrust3d-edit/schema/edit.v1.schema.json) (`xrust3d edit schema` lo escribe en pantalla). Si añades `"$schema"` con su ruta al principio de `edit.json`, VS Code completa los nombres mientras escribes.

`edit validate` avisa de los campos y nombres mal escritos, que antes se ignoraban sin decir nada: `Campo desconocido 'clips[0].trasition_in': se ignora. ¿Quisiste decir 'transition_in'?`. Los campos que empiezan por `$` o `_` quedan libres para tus notas.

`edit auto` no pierde lo que ya tenías: si el archivo existe, guarda antes una copia (`edit.json.bak1`, `bak2`…).

---

## Catálogo completo de capacidades

### Fuentes (`sources`)
- **`video`**: `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`. Acepta `"words"` (archivo `words.json`, Whisper JSON, `.srt` o `.vtt`): cuando cortas silencios o aceleras clips del video principal, **`xrust3d-edit` remapea los subtítulos automáticamente** para que sigan sincronizados al milisegundo.
- **Audio como fuente**: un `.mp3` o `.wav` con `"kind": "video"` se oye y no se ve. Sirve de voz en off: ponlo en la pista 1 con `"audio_volume": 1` y `"audio_bus": "voice"`.
- **`image`**: `.png`, `.jpg`, `.jpeg`.
- **`color`**: fondo sólido o degradado vertical (`color`, `color_bottom`).
- **`scene3d`**: referencia a cualquier `plan.json` de `xrust3d` para renderizarlo e incrustarlo directamente en el timeline como un clip más.

### Encuadre y Layouts (`layout`, `fit`, `frame`)
- **Presets de `layout`**: `full`, `pip_top_right`, `pip_top_left`, `pip_bottom_right`, `pip_bottom_left`, `split_left`, `split_right`, `split_top`, `split_bottom`, `center_card`, o rectángulo personalizado `{"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}`.
- **Modos de `fit`**: `cover`, `contain`, `stretch`, y **`blur_fill`** (fondo desenfocado en GPU + clip nítido delante para mezclar 16:9 y 9:16 con acabado de televisión/Shorts).
- **Estilo de tarjeta (`frame`)**: `radius` (esquinas redondeadas SDF antialiaseadas), `border_width`, `border_color`, `shadow_blur`, `shadow_opacity`, `shadow_offset`, `feather`.

### Movimiento y Transiciones GPU (`transform`, `transition_in`)
- **Keyframes animables** (`scale`, `x`, `y`, `rotation`, `opacity`) con curvas `linear`, `ease_in`, `ease_out`, `ease_in_out`, `cubic_out`, `expo_out`, `smoothstep`, `spring`.
- **Entradas/salidas rápidas**: `enter` (`pop`, `slide_up`, `slide_down`, `slide_left`, `slide_right`, `fade`), `exit` (`pop`, `slide_down`, `slide_up`, `fade`) y `shake` orgánico.
- **17 transiciones aceleradas en GPU con motion blur real**:
  `crossfade`, `dip_black`, `dip_white`, `whip_left`, `whip_right`, `whip_up`, `whip_down`, `zoom_push`, `zoom_pull`, `slide_left`, `slide_right`, `slide_up`, `slide_down`, `wipe_left`, `wipe_right`, `circle_open`, `flash`.

- Una transición sale del clip que termina donde empieza el nuevo, en su misma pista. Si ahí no hay ninguno (el primero, o un B-roll tras un hueco), entra sobre lo que haya debajo.
- Con `trim_end` y `duration` a la vez manda `duration`: imagen, sonido y subtítulos acaban juntos.

### Color cinematográfico y LUTs 3D (`.cube`)
- Ruedas de color de 3 vías (`lift`, `gamma`, `gain`), `exposure` (EV), `contrast`, `saturation`, `vibrance` (protege tonos de piel), `temperature`, `tint`, `vignette`, `grain`.
- **LUTs 3D por hardware (`Texture3d`)**: soporta cualquier archivo estándar **Adobe `.cube`** o los 6 presets integrados: `clean_pro`, `teal_orange`, `film_warm`, `moody_cinema`, `vivid_pop`, `bw_high_contrast`.

### Gráficos vectoriales (`graphics`) y Subtítulos (`subtitles`)
- **Gráficos**: `title`, `lower_third`, `callout`, `chapter`, `badge`, `progress_bar`, `svg` (cualquier SVG inline o archivo `.svg` externo), más compatibilidad total con `ayudas.json` (los 26 cues del estudio).
- **Estilos de subtítulo**: `karaoke`, `pop`, `cinema`, `box`.

### Audio broadcast (`audio`)
- Extracción automática del audio de cada clip respetando `trim`, `speed` (con `atempo` sin alterar el tono de la voz), **`j_cut`** (audio entra antes del corte), **`l_cut`** (audio continúa tras el corte) y micro-fades coseno de 20 ms sin *clicks*.
- Cadena vocal (`voice_chain`), *sidechain ducking* de música, `auto_transition_sfx` y 9 efectos sintetizados integrados (`whoosh`, `whoosh_fast`, `swoosh`, `pop`, `riser`, `boom`, `chime`, `tick`, `shutter`) además de archivos externos.
- Masterización automática ITU-R BS.1770-4 a **`-14.5 LUFS`** y limitador **`-1.0 dBTP`**.

---

## Herramientas MCP para editar con IA (`xrust3d mcp`)

Un asistente IA conectado por MCP dispone de estas herramientas nativas para editar videos de principio a fin:

| Herramienta MCP | Función |
|---|---|
| `inspect_media` | Inspecciona uno o varios videos/imágenes, detecta silencios y genera hojas de contacto JPEG |
| `edit_catalog` | Devuelve el catálogo JSON completo de LUTs, transiciones, layouts, gráficos y SFX. Con `schema: true`, también todos los campos de `edit.json` |
| `auto_edit` | Genera un primer borrador completo de `edit.json` quitando silencios (`silence_db`, `min_silence`) e intercalando B-roll |
| `read_edit` | Lee un proyecto |
| `save_edit` | Crea un proyecto (`project`) o cambia solo una parte (`patch`). No guarda uno con errores y deja el anterior en `edit.json.prev` |
| `validate_edit` | Valida `edit.json` y avisa de nombres mal escritos y del ritmo, sin abrir GPU |
| `render_edit_board` | Genera la hoja de contacto del montaje y devuelve la imagen |
| `render_edit_preview` | Renderiza un único fotograma PNG del montaje y devuelve la imagen |
| `render_edit` | Ejecuta el render final GPU + audio broadcast + NVENC/x264 MP4 |

Para cambiar un solo clip, `save_edit` acepta su `id` o su posición, y `null` quita:

```json
{ "edit": "proyecto/edit.json",
  "patch": { "clips": { "hook": { "trim_end": 5.2, "speed": 1.1 }, "broll_pip": null },
             "subtitles": { "style": "pop" } } }
```

Las rutas pueden ser absolutas o relativas a la carpeta del estudio. Recursos MCP: `xrust3d://docs/edit` (esta guía) y `xrust3d://docs/edit-schema` (los campos).
