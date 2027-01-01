# ISCO en xrust3d 0.42.0

El [plan de muestra](../examples/isco_estudio/plan.json) reúne a ISCO y al alcalde en cuatro tomas. Usa las caras del estudio local. Las expresiones cambian en los cortes. La insignia del sombrero gira con la cabeza.

## Probar la versión nueva

Los comandos se ejecutan desde la carpeta `xrust3d` en PowerShell. La copia de producción en `historias/motor` sigue independiente. Esta prueba usa los recursos del estudio, escribe su propia carpeta de trabajo y deja el vídeo en `target`. Si ya existe el nombre de salida, elige otro para conservarlo.

```powershell
cargo build --offline --locked --release -p xrust3d-cli
$motor = ".\target\release\xrust3d.exe"
$estudio = "..\historias"
$plan = ".\examples\isco_estudio\plan.json"
& $motor --root $estudio fluidez prueba_visita --plan $plan
& $motor --root $estudio render3d prueba_visita --plan $plan --board --width 480
& $motor --root $estudio produce prueba_visita --plan $plan --width 1280 --encoder x264 --out target/visita.mp4
```

Para generar un borrador editable, usa un archivo nuevo. El asistente reconoce un conjunto limitado de verbos en español. Revisa las manos, el encuadre y la continuidad de objetos antes de producir.

```powershell
& $motor --root $estudio dirigir "Isco saluda, piensa y asiente" --segundos 5 --out target/idea.json
& $motor --root $estudio vivo prueba_idea --plan target/idea.json
```

En `vivo` puedes cambiar la posición de un personaje u objeto, guardar una clave, deshacer y rehacer. Las ediciones guardadas cambian el JSON abierto. Trabaja sobre una copia para conservar una versión aprobada.

## Imagen y movimiento

- `"finish":"isco"` o `--perfil isco` conserva la luz suave del plan, la exposición del estudio y las caras de `isco_v4`. Desactiva los ajustes finales de color, el brillo difuso, la viñeta, la cámara automática, los estilos y las transiciones de posproducción. Las luces, los materiales y las claves de cámara siguen siendo parte de la escena. El trazo anime se elige con `"hand":"anime"` dentro del dibujo 2D.
- En este perfil ISCO cambia de expresión mediante `faces`. El texto de `--dice` queda como referencia. El sonido se añade con una grabación propia. En los demás personajes, `speech.text` aproxima las formas de boca en español. Las claves de `visemes` permiten ajustarlas a mano.
- `--limpio` sirve para retirar efectos y color de planes antiguos. El perfil `original` conserva los materiales importados de los GLB. Para un máster de ISCO usa `--perfil isco --encoder master10` o `--encoder lossless` según el formato que necesites.
- `--encoder lossless` guarda RGB de 8 bits sin pérdida. `master10` exporta SDR H.264 4:4:4 de 10 bits. El render 3D puede entregar esos 10 bits y los gráficos 2D conservan su precisión de origen. Para una copia de reproducción usa `x264` o `auto`.
- `produce --encoder alpha` genera MOV con el cielo transparente. La máscara usa profundidad y tiene límites con cristales y bordes semitransparentes. `--encoder graphics` aísla los gráficos 2D y subtítulos en MOV.
- `"follow":{"to":"Alcalde.head","rotate":true,"lag":0}` gira la pieza y su desplazamiento local junto con el hueso. Si la ropa ya lleva el giro calculado por un guion, conserva sus claves sin activar `rotate` dos veces.
- `sit_floor` mantiene al actor sentado si la acción alcanza el final de su ventana y respeta las posturas de brazos marcadas. Para los vecinos, `opts.top="traje"` admite `shirt`, `tie`, `banda_alcalde`, `borde_banda` y `lado_banda`. `sombrero` y `banda` controlan el color de la copa y la cinta.
- El material `rock` añade vetas y relieve a la geometría. La silueta de una roca la determina la malla. Reserva `stone` para mampostería.

## Revisar un capítulo y el vídeo terminado

La hoja `board_rust.jpg` se guarda en `episodes/_cine36/<episodio>`. Muestra inicio, centro y final de cada toma, con tiempo, número de toma y cuadro del plan. El vídeo conserva la imagen sin esos rótulos.

El informe HTML compara las tomas de los planes con miniaturas del vídeo final. Se puede abrir sin conexión, filtrar por capítulo y saltar a un aviso. Si cambias de equipo puedes seleccionar otra copia del vídeo en el mismo informe. Necesita Python, FFmpeg y FFprobe para generarse.

```powershell
python scripts/revisar-historia.py ../historias/episodes/el_hoyo_largo ../historias/videos/el_hoyo_largo.mp4 --out target/revision.html --titulo "El hoyo"
```

Usa un montaje de ritmo constante, con los mismos capítulos y sin introducciones intercaladas. El script comprueba la duración total y usa los tiempos del plan. El informe incrusta imágenes del vídeo y debe tratarse como material privado.

Los avisos de `fluidez` orientan la revisión. El análisis geométrico usa cajas estáticas para las obstrucciones y estima el apoyo del pie. Una caída, una mesa delante del actor o un contraplano pueden producir avisos deliberados. Las claves próximas se agrupan por objeto. Nada se corrige automáticamente en los episodios.

## Trabajar por planos

```powershell
& $motor --root $estudio lotes $plan --out target/visita_lotes.mp4 --width 1280 --encoder lossless
```

Al repetir el comando se reutilizan los fragmentos válidos. Para repartir el trabajo, añade `--worker 1/2` o `--worker 2/2` en dos procesos que compartan la carpeta `--jobs`. Repite después con `--unir` y las mismas opciones de salida. Usa la misma versión del motor, recursos y codificador en ambos procesos. Para comparar píxeles evita mezclar el compilador rápido y el normal.

El motor comparte mallas repetidas dentro de la escena y evita subir a la GPU personajes fuera del tramo elegido. `XRUST3D_STAGING_MB` limita la memoria de lectura de cuadros en tránsito. La opción `bake` aproxima la luz rebotada de la geometría fija y `ssr` calcula reflejos con la información que ve la cámara. Ambas son opcionales.

Ejecuta `./scripts/verificar-calidad.ps1` para probar el motor, la GPU y la exportación. La prueba incluye bordes de un píxel, colores 2D, composición 3D, movimiento, cara de ISCO, roca y legibilidad de la hoja de tomas.
