# Motor vivo: personaje, crecimiento y físicas

Cómo pedir en un `plan.json` todo lo que se mueve, crece, cae o se rompe.
Ejemplo completo: [`examples/motor_vivo/plan.json`](../examples/motor_vivo/plan.json).

```powershell
.\target\release\xrust3d.exe --root <estudio> validate motor_vivo --plan examples\motor_vivo\plan.json
.\target\release\xrust3d.exe --root <estudio> render3d motor_vivo --plan examples\motor_vivo\plan.json --board
.\target\release\xrust3d.exe --root <estudio> produce motor_vivo --plan examples\motor_vivo\plan.json --no-subs --no-graficos --out demo.mp4
```

### Vista en vivo

```powershell
.\target\release\xrust3d.exe --root <estudio> vivo mi_episodio
```

Abre el episodio en el navegador de este equipo, con el motor de verdad, voz, subtítulos y gráficos. Al guardar `plan.json`, `ayudas.json`, `words.json` o un modelo, la imagen se actualiza sola en el mismo momento del video. Si el plan tiene un error lo dice y deja puesta la última versión buena.

Cuando haya avisos, abre **Revisar**. La lista muestra primero los errores de coherencia y después las recomendaciones de continuidad y ritmo de `fluidez`. Elige una fila para pausar y saltar al fotograma señalado. Pulsa Esc para ocultar el mensaje. La revisión se actualiza al recargar el plan.

- Espacio reproduce y pausa. Flechas izquierda y derecha: una imagen (con Mayús, un segundo). Arriba y abajo: cambiar de plano.
- Arrastrar la imagen gira la cámara, la rueda acerca y el clic derecho mueve. **Copiar cámara** copia una clave `[cuadro, ojo, destino, lente, giro]` lista para pegar en `camera`.
- Los rombos marcan las claves de cámara. Pulsa uno o usa las flechas de la fila de cámara para ir a la clave anterior o siguiente.
- Pulsa **Ajustar cámara**, elige una focal y encuadra. **Guardar clave** escribe en el plan abierto. Si ya hay una clave en ese instante, **Actualizar clave** conserva la referencia de tiempo y el giro. Los planos con seguimiento automático (`track`) requieren editar la cámara base en el JSON.
- **Deshacer** y **Rehacer** guardan hasta 24 cambios de esta sesión. El historial se reinicia al detectar una modificación externa del plan. Si quieres experimentar sin cambiar el original, abre una copia.
- Opciones: `--width` (540 en vertical, 960 en horizontal), `--plan`, `--audio`, `--puerto`, `--no-abrir`. Se cierra con Ctrl+C.
- Muestra una sola toma por imagen: el desenfoque de movimiento solo aparece en el video final. Con cámara libre no se dibujan textos ni gráficos.

Los planes usan metros, grados y fotogramas. `fps` fija el reloj del plan (30 por defecto) y `output_fps` la frecuencia de entrega, un múltiplo entero de `fps` hasta 240. Para exportar a 60 fps manteniendo las claves y los subtítulos existentes de un plan a 30, usa `"fps": 30, "output_fps": 60`. Z es arriba. Con `yaw: 0` el personaje mira hacia -Y.

La CLI y MCP validan las claves, los modelos, las palabras y las ayudas con las anclas calculadas desde el plan. Si la carpeta del plan contiene `words.json`, `three_props.json` o `ayudas.json`, esa carpeta aporta las pistas de texto y gráficos. En otro caso se usa `episodes/<source>`. Un campo desconocido en la raíz interrumpe la compilación.

## 1. Personaje articulado

`"rig": "articulated"` en el actor le da codos, rodillas y hombros que giran sin despegarse.
Sin ese campo sigue siendo el cuerpo de una pieza, idéntico a los episodios anteriores.
Las manos son siempre de Roblox, sin dedos.

```json
{"name": "Isco", "kind": "isco_v4", "set": "Prado", "rig": "articulated",
 "poses": [[0, {"loc": [-6, 0, 0], "yaw": 90}], [60, {"loc": [4, 0, 0]}]],
 "actions": [{"do": "kneel", "at": 90, "frames": 40, "side": "R"}]}
```

- **Andar y correr salen solos** al mover `loc`. La zancada depende de la velocidad y el pie apoyado no resbala. Caminando, la pierna que pisa va recta y solo dobla la que avanza; al correr sí flexiona. Por encima de unos 3 m/s corre.
- **`elbows` y `knees`**: `[izquierda, derecha]`, de 0 (recto) a 150.
- **`scale`**: tamaño animado (`1` normal, `2` el doble).
- **`hand_l_target` / `hand_r_target`**: punto del escenario que toca la mano. El codo se dobla solo.
- **`actions`**: `knock` (llamar: necesita `target`; `reps` golpes) y `kneel` (rodilla al suelo). `side`: `L` o `R`.
- **`"solid": true`**: el personaje empuja los objetos con física.

### Personaje preconfigurado (`isco_v4`)

Cuerpo liso de estilo Roblox con gorro de punto acanalado, pelo plateado por mechones y tirantes con hebilla dorada.

- **Caras**: admite expresiones `faces: [[0, "baam_classic_happy"], [60, "baam_crying_laugh"]]` (o expresiones procedurales SVG `acad_face:*`).
- **Ropa opcional**: `"opts": {"outfit": "hoodie"}` activa sudadera, pantalón y zapatillas.
- **Camisa blanca**: `"opts": {"outfit": "camisa"}` pone camisa de manga larga con cuello y botones verdes, los tirantes encima, pantalón negro y zapatillas blancas. Se ajusta con `bottom_color` (`"none"` deja las piernas sin pantalón), `shoes`, `cuff_color` (puños) y `tie` (color de la pajarita; sin él no lleva).
- **Detalles para cualquier ropa**: `"badge": true` prende una insignia dorada con la «I» en el gorro y `"streak": "3f8f63"` tiñe unos mechones del flequillo.
- **Cuerpo unido**: `"opts": {"body": "unido"}` pega hombros y caderas al torso, redondea brazos y piernas y da forma a puños y pies. Vale para `isco_v4` y `vecino`, con cualquier ropa, y necesita `"rig": "articulated"`. Sin él, el cuerpo es el de siempre.
- **Cuerpo cuadrado**: `"opts": {"body": "bloque"}` da las proporciones de Roblox clásico: torso cuadrado, brazos y piernas de la mitad de su ancho y esquinas marcadas, sin huecos en las articulaciones. Vale para `isco_v4` y `vecino` con cualquier ropa y necesita `"rig": "articulated"`. Queda unos 10 cm más bajo: en primeros planos de ISCO, apuntar a `z` 2.2. Los brazos lucen mejor casi rectos (`"L": [0, 2, 0]`). Este cuerpo corre erguido: pierna de apoyo recta, torso casi vertical y un pequeño salto. No sumar `torso` inclinado al correr. El paso automático solo actúa en suelo plano (`loc.z` cerca de 0); en una escalera hay que escribir cada pisada.
- **Gorro a medida**: `"opts": {"beanie_fit": 1.1}` agranda o achica solo el gorro (1 = normal). Sirve para que le quede grande cuando la historia lo pide.
- **Estatura**: ~28 cm más alto que el resto del elenco base; para primeros planos apuntar la cámara a `z` 2.32 (`crates/xrust3d-render3d/src/isco.rs`).
- **Luz**: con `day` en el escenario las sombras son neutras; en el resto mantienen tinte ambiental.

## 2. Modelos propios

Se dibujan con piezas en `models` y se usan como `"kind": "model:nombre"`, también como parte de un escenario en `sets` o en la mano.

```json
"models": {"torre": [
  {"shape": "cylinder", "size": [1.5, 1.5, 3.2], "loc": [0, 0, 1.6], "color": "c9bfae", "material": "stone"},
  {"shape": "cone", "size": [2, 2, 1.4], "loc": [0, 0, 4.1], "color": "c8453b", "material": "shingles"}]}
```

- **`shape`**: `box`, `sphere`, `cylinder`, `cone`, `torus`, `gem`, `grass`.
- **`grass`**: hojas de pasto de verdad que se mecen con el viento y cuelgan por los bordes. `size` es `[ancho, fondo, alto de la hoja]` y `density`, las hojas por metro cuadrado (90 si no se dice). Va encima de una caja de `turf`.
- **`material`**: `plain`, `metal`, `wood`, `stone`, `cobble`, `stucco`, `shingles`, `cloth`, `foliage`, `water`, `glass`, `snow`, `tile`, `skin`, y los de naturaleza y ropa: `turf` (césped), `dirt` (tierra con piedritas), `bark` (tronco), `leaves` (copa de árbol en bloque) y `knit` (lana gruesa). `glass` es brillante pero no transparente.
- **Ejemplo** con todos los materiales de naturaleza y las nubes: [`examples/calidad/plan.json`](../examples/calidad/plan.json).
- **`glow`**: brillo propio; si el objeto no tiene `copies`, también ilumina la escena.
- **Escenarios**: `"day"` pone cielo azul con nubes; `"sky"`, el cielo del plan; `"studio"`, un plató.

![Antes y ahora: pasto, tierra, tronco, lana y nubes](media/calidad.jpg)

### Modelos de Bob 2.0, Blender u otro programa (`.glb`)

Con [Bob 2.0](https://github.com/Bndrwe/bob), guarda tus modelos exportados en `assets/models/bob/` dentro de tu workspace:

```bash
bob eval --scene --out cofre.glb --render cofre.png cofre.pipe
```

- `bob spec` enseña el lenguaje; `spec materials`, `spec nature`, `spec scene`, `spec anim`, `spec physics`, `spec rig` y `spec game`, el resto.
- `--scene` guarda todas las piezas; sin él solo sale la última. `--render` saca una foto para revisar.
- Metros, Z arriba, frente hacia `-Y` y base en `z=0`, como en xrust3d.
- Un material por pieza y colores lisos (si necesitas mapas de textura PBR, normal/ORM/emissive, `clearcoat`, `sheen`, morph targets o skinning, puedes importarlos directamente desde Bob 2.0, Blender o cualquier herramienta glTF 2.0).
- Leer su informe: `WT=ok` indica pieza cerrada, y `bbox` delata las piezas fuera de sitio.

En el plan:

```json
"models": {"arcade": [{"shape": "glb", "file": "assets/models/bob/arcade_cabinet.glb", "size": [0, 0, 2]}]}
```

- **`file`**: ruta relativa desde la raíz del workspace (`--root`).
- **`size`**: tamaño final. Un eje a `0` conserva las proporciones: `[0, 0, 2]` es "2 m de alto". Sin `size` queda como se exportó.
- El `.glb` conserva sus materiales PBR completos (`baseColor`, mapas de normales OpenGL, `metallicRoughness` + `occlusion`, `emissive` + `KHR_materials_emissive_strength`, `KHR_materials_clearcoat`, `KHR_materials_sheen`, `KHR_materials_ior`, recortes `MASK` como `tree()`/`leaves()`, transparencia `BLEND`/transmisión como `fluid()`/`water` y pistas `extras.bob_shader`). Se puede combinar con otras piezas en el mismo modelo.
- Crece, se copia, cae y se rompe como los demás. Si trae animación, esqueleto (`skins` + `animations`) o morph targets (`morph()`, `cloth()`, `soft()`), se reproduce sincronizado con el tiempo del video.
- **Aspecto realista**: se activa automáticamente en `.glb` con mapas PBR propios (`normal`, `metallicRoughness`, `emissive` o transparencia). Los de colores lisos conservan el acabado estilizado del estudio.
- Una textura de brillo enciende solo sus zonas pintadas. Una luna o planeta con luz propia necesita que su material empiece por `luna`, `lunar`, `moon` o `planet` y tenga textura de brillo.

## 3. Crecer y desaparecer

`grow` y `vanish` en cualquier objeto: `{"mode": "rise", "at": 20, "frames": 40}`

- **`pop`**: aparece con rebote.
- **`rise`**: sale del suelo o del mar (`depth`: cuánto).
- **`stretch`**: crece hacia arriba y rebota.
- **`sprout`**: brota fino y se abre, como una planta.

## 4. Muchos a la vez

`copies` repite un objeto hasta 20 000 veces (600 si llevan `physics`). Con `stagger` cada copia empieza unos fotogramas después.

```json
"copies": {"pattern": "ring", "count": 9, "size": [5.6, 4.1, 0], "stagger": 3, "vary": 0.2, "face": "random"}
```

`pattern`: `line`, `grid`, `ring`, `scatter`, `stack`. `jitter` los desordena y `vary` cambia su tamaño. La fila gira con el `rot` del objeto: con `rot: [0, 0, 90]`, una calle a lo largo de Y se pide con `size: [160, 0, 0]`.

Con más de 600 copias, las lejanas se dibujan con menos detalle y no se dibuja lo que queda fuera de cámara. Las que no se mueven ni cambian (sin `grow`, `vanish`, `swarm`, `physics`, `bob`, `tint` ni `glow`) son las más rápidas: conviene separar las que se mueven en otro objeto.

## 5. Enjambres (monedas, chispas, hojas)

`swarm` encadena fases sobre las copias:

```json
"swarm": [
  {"mode": "stream", "at": 325, "frames": 26, "to": "Isco.hands", "arc": 1.1, "absorb": false},
  {"mode": "orbit",  "at": 352, "frames": 62, "to": "Isco.torso", "radius": 1.75, "turns": 1.6},
  {"mode": "vortex", "at": 416, "frames": 26, "to": "Isco.hands", "radius": 0.7}]
```

`to` es un punto `[x, y, z]` o una parte de un personaje: `root`, `torso`, `head`, `palmL`, `palmR`, `hands`.
`burst` los hace estallar hacia fuera. Con `absorb` desaparecen al llegar.

`flutter` es para papel: cada copia baja balanceándose, se posa y se queda. `radius` es el ancho del montón y `arc` su altura. Con `stagger` en `copies` caen una tras otra; antes de su turno no se ven. Listo para usar: preset `billetes`.

### Hojas que se doblan (`sheet`, `flex`)

```json
"models": {"billete": [{"shape": "sheet", "size": [0.34, 0.15, 0.004], "file": "assets/hojas/billete.svg"}]}
```

- **`sheet`**: hoja fina con un dibujo `.svg` o `.png` por las dos caras. `curl` la enrosca, en grados. Sirve para billetes, cartas, periódicos, carteles y banderas.
- **`"flex": 1`** en el objeto (0 a 3): se dobla y ondea según se mueve, y se queda quieto al parar.

## 6. Física real

```json
{"kind": "model:bola", "physics": {"at": 474, "shape": "ball", "velocity": [13, 0.5, 1.2], "density": 5}}
```

- Los objetos `dynamic` caen, chocan, se apilan y ruedan desde el fotograma `at`; `solid` es una pared o mesa fija.
- Peso y rebote: `density`, `bounce`, `friction`.
- El resultado es siempre el mismo al repetir el render.

## 7. Romper y reconstruir

`"shatter": {"at": 586, "pieces": 70, "force": 3.4}` parte el objeto en trozos de verdad que caen al suelo.
Con `"reverse": true` los trozos vuelan y lo montan. Para romper y después reconstruir, usar dos objetos con `window` seguidas.

## 8. Clima, luz y objetos que acompañan

> Para fuego, truenos, lluvia, nieve o explosiones sin escribirlos a mano: [`presets/`](../presets/README.md).

```json
{"kind": "rain", "loc": [0, 0, 3], "follow": {"to": "Isco.root", "lag": 4},
 "rain": {"size": [0.95, 0.6, 3], "drops": 320, "speed": 7, "splash": true, "amount": [[0, 0], [10, 1]]}}
```

- **Lluvia** (`"kind": "rain"`): cae `size[2]` metros desde `loc`. `amount` va de 0 a 1. `flow` cambia la velocidad: `0` congela las gotas en el aire y un número negativo las hace subir. `slant` las inclina.
- **Rayo** (`"kind": "bolt"`): va desde `loc` hasta `opts.to`, medido desde `loc`. `opts`: `width`, `branches`, `seed`, `color`, `glow`.
- **`follow`**: el objeto acompaña a `"Actor.hueso"` y `loc` pasa a ser la distancia a ese hueso. `lag: 0` lo pega; `5` lo hace flotar detrás.
- **`tint`**: color que multiplica al objeto en el tiempo, `[[0, "ffffff"], [40, "3a3f55"]]`. **`glow`**: brillo en el tiempo.
- **`lights`** (en la raíz del plan): luz de cada escenario en el tiempo, `{"Plaza": [[0, {"storm": 0}], [60, {"storm": 1, "exposure": -0.5}]]}`. Admite `sky`, `sky_strength`, `ground`, `sun`, `sun_energy`, `sun_dir`, `exposure`, `storm` y `haze` (neblina clara de lo lejano: 1 = la de siempre, 0 = aire limpio; en calles largas usar 0–0.2 o el fondo se ve lavado) `clouds` (nubes blancas con volumen, de 0 a 1; sin él, el cielo de siempre), `cloud_sea` (altura en metros de un mar de nubes debajo de la escena; negativa) y `cinema` (noche realista con estrellas, bruma de luna y color de cine: 0 = aspecto del estudio, 1 = completa; hay que pedirla, entra poco a poco entre claves y de día no hace nada). Un relámpago son tres o cuatro claves seguidas de `exposure`.
- **`fog_bank`** (clave de `lights`): pared de neblina con cuerpo, `[y donde empieza, altura, espesor]`. Tapa lo que hay detrás, se traga lo que entra y la cámara puede meterse en ella. Espesor `1` esconde un bote en unos 15 m; `0` la quita. Lista para usar: preset `bruma`.
- **`soft`** (clave de `lights`, 0 a 1): luz grande y cálida, con sombras que se ven y tienen el borde blando. Sin él, la luz de siempre. Pide suelo claro y una paleta de pocos colores. Lista para usar: preset `luz_suave`.
- **`shadow_reach`** (clave de `lights`, de 40 a 400 metros): sombras del sol o la luna hasta esa distancia. Sin él solo hay sombra cerca de los personajes. Para calles, ciudades y bosques, `160`.
- **`lamp`** (en un objeto): luz que lleva él y cada una de sus copias, `{"color": "ffc983", "energy": 3.4, "range": 13, "at": [0, 0, 3.75]}`. `at` es el sitio de la bombilla dentro del objeto. Las seis más cercanas a la cámara dan sombra (`"shadows": false` lo quita) y se iluminan hasta 256 a la vez. `lamps` en `lights` las sube, baja o apaga: `0` de día, `1` de noche.
  Ejemplo: [`examples/ciudad_viva/plan.json`](../examples/ciudad_viva/plan.json), 13 262 objetos de día y de noche.
- **`shake`** (en cada plano): temblor de cámara, `[[0, 0], [8, 2.5], [30, 0]]`. `1` es cámara en mano y `3`, terremoto.
- **`"opts": {"smooth": true}`** en un objeto: gira en curva suave entre claves en vez de ir de una a otra en recta.

### Fuego y energía (`auras`)

En cualquier personaje:

```json
"auras": [{"style": "energy", "amount": [[0, 0], [24, 1], [30, 2.6], [59, 1.5]]}]
```

- **`style`**: `fire` o `energy`. La energía añade rayos y un anillo en el suelo.
- **`amount`** en el tiempo: `0` apagado, `0.3` unas llamitas, `1` ardiendo, `3` una hoguera. Un salto de 1 a 2.6 en seis fotogramas se lee como un estallido de poder.
- **`color`**: un solo color; el borde y el centro salen de él. Sin color, naranja o azul.
- **`on`**: `head`, `body`, `hands`, `feet`. Vacío, todo el cuerpo.
- **`size`** agranda cada llama, **`light`** cambia la luz que echa sobre la escena y **`"sparks": false`** quita las chispas.

Las llamas nacen del cuerpo en su postura real y se quedan atrás cuando corre. Casi todas arden detrás, para no tapar la cara. Ejemplo: [`examples/llamas`](../examples/llamas/plan.json).

### Números y letreros (`label`)

```json
{"kind": "label", "loc": [0, 0, 1.0], "follow": {"to": "Isco.head", "lag": 3},
 "label": {"count": [[0, 100], [90, 0]], "suffix": " %", "color": "7fe6ff"}}
```

- **`count`**: un número que corre entre claves. **`says`**: textos fijos, cada uno desde su momento, `[[0, "NO TOCAR"], [40, "¡YA!"]]`. Se usa uno de los dos.
- `prefix`, `suffix`, `decimals`, `height` (alto de la letra en metros), `color`, `edge` (borde), `glow`.
- Da un saltito al cambiar (`"pop": false` lo quita) y mira siempre a la cámara (`"billboard": false` lo deja fijo, para un cartel de pared).
- Admite `follow`, `tint`, `grow`, `vanish` y `poses`. No admite emojis.
- **`"style": "flap"`**: tablero de estación. Cada letra gira tarjeta a tarjeta hasta la siguiente. `cells` es el número de casillas y `edge` el color de la tarjeta. Solo letras, números y signos.

### Mascotas (`critter`)

```json
{"name": "Perro", "kind": "critter", "set": "Plaza", "loc": [-4, 0, 0],
 "poses": [[0, {"loc": [-4, 0, 0]}], [60, {"loc": [1, 0, 0]}]],
 "critter": {"species": "dog", "collar": "3f7fe0", "acts": [[0, "stand"], [66, "sit"], [80, "happy"]], "look": [[60, "Isco.head"]]}}
```

- Camina o galopa solo según la velocidad de `poses` y mira hacia donde va. Orejas, cola y lengua se mueven por inercia; parpadea.
- **`species`**: `dog` o `cat`. **`acts`**: `stand`, `sit`, `lie`, `sleep`, `happy`, `love`, `sad`, `alert`, `sniff`, `shake`, `jump`, `beg`. **`look`**: un punto, `"Actor.head"` o `"ahead"`.
- Colores: `coat` (pelo), `patch` (orejas y manchas), `light` (hocico y patas), `collar`.

### Personajes secundarios (`vecino`)

`"kind": "vecino"` con `"rig": "articulated"` hace a cualquier otra persona del mundo de ISCO. Se viste con `opts`: `skin`, `hair`, `hair_color`, `top` (`hoodie`, `sueter`, `camiseta`, `camisa`, `vestido`), `top_color`, `trim_color`, `bottom_color`, `shoes`, `belly`, `apron`, `shawl`, `glasses`, `beard` y `cap`.

- **El gorro de ISCO en otro personaje**: `"opts": {"beanie": "1f6b43"}` le pone a un `vecino` el mismo gorro de punto, del color que se pida.
- **Sin cara**: la cara `nada` deja la cabeza lisa. Ejemplo de los dos: la cosa de `episodes/noche_100`.

`"opts": {"crowd_pack": true}` en los dos personajes permite que se abracen o se sienten juntos sin que `validate` proteste.

### El gorro que salta (`hat`)

`"hat": [[60, 0], [64, 0.4], [67, 0.37], [73, 0]]` en un personaje con gorro o gorra: metros que se separa de la cabeza. Para sustos.

### Relieve en los modelos de Bob

Si el nombre del material empieza por `teja`, `tabla`, `estuco`, `piedra`, `adoquin`, `follaje`, `tela`, `cristal`, `baldosa`, `nieve` o `piel`, el motor le pone su propia superficie y conserva el color. No se aplica si el `.glb` ya trae textura.

### Subtítulos más grandes

En `ayudas.json`, `"caption": {"style": "cinema", "y": 1400, "scale": 1.25}`. `scale` agranda el texto y solo funciona con `cinema` y `frase`.

`"style": "frase"` enseña de dos a cuatro palabras a la vez en vez de una. No cruza un punto ni un silencio, y cada palabra sale con su color de `colors` (la clave va en minúsculas y sin signos).

## 9. Fluidez y continuidad (`flow`)

`"flow": 1` en la raíz del plan (0 a 2; sin él, el movimiento de siempre). Ejemplo: [`examples/fluidez`](../examples/fluidez/plan.json).

- **Nadie frena en cada pose.** El cuerpo pasa por ellas. La cabeza va primero, luego el pecho, y los brazos llegan tarde y se pasan un poco.
- **Peso.** Se inclina al arrancar y al frenar, da pasitos al girar, y se estira y se aplasta al saltar.
- **Nadie es una estatua.** Respira, cambia el peso de pie, mira a los lados y mueve las manos.
- **Gestos** en `actions`: `talk`, `point` (con `target` señala un punto), `startle`, `laugh`, `nod`, `deny`, `shrug`, `wave`, `jump`, `look_around` y `sigh`. `{"do": "talk", "at": 40, "frames": 60, "side": "R", "reps": 3}`.
- **Acciones de cuerpo entero**, también en `actions`:

  | Para | `do` |
  |---|---|
  | Emociones | `think`, `facepalm`, `cry`, `cheer`, `clap`, `stomp`, `shiver`, `cover` (manos a la cabeza), `stretch` |
  | Manos (también andando) | `bow`, `salute`, `beckon` (ven aquí), `phone`, `drink`, `type`, `hug`, `carry`, `lift` (algo sobre la cabeza) |
  | Suelo y asiento | `sit`, `sit_floor`, `lie`, `crouch`, `crawl`, `pick_up` |
  | Caídas | `fall_back`, `fall_forward`: cae, se queda aturdido y se levanta |
  | Esfuerzo | `climb`, `push`, `pull`, `throw` |
  | Pelea | `punch`, `kick`, `dodge`; cada `reps` es un golpe |
  | Espectáculo | `dance`, `groove`, `spin`, `backflip`, `float`, `fly` |

  - `side` elige el brazo o la pierna que manda. Con `climb`, `crawl` y `fly` el avance lo pone `loc`.
  - `sit` con `"target": [x, y, z]` lleva la cadera al centro de ese asiento, sea bajo o alto. Sin `target` se sienta en el aire, a la altura de una silla.
  - `"until": 200` mantiene la acción hasta ese fotograma; `frames` pasa a ser lo que dura una vuelta de `reps`. Se pueden sumar: `sit` con `until` y, encima, `talk`.
  - Una caída necesita unos 90 fotogramas para verse entera; un golpe, unos 20.
- **Estados de ánimo.** `"mood": [[0, "sad"], [90, "proud"]]` en el actor cambia cómo está de pie y cómo camina: `normal`, `sad`, `happy`, `proud`, `angry`, `scared`, `tired`, `sneaky`, `drunk`, `zombie`, `hurt`. El cambio tarda medio segundo.
- **El gesto cruza el corte.** Lo más seguro es un solo actor para toda la escena, con una ventana que cubra todos sus planos. Si hace falta partirlo, pon el mismo `"who": "Isco"` en cada parte.
- **Cámara que acompaña.** En un plano, `"track": {"actor": "Isco", "amount": 0.85, "lag": 5}`.

### Vida propia (`alive`)

`"alive": 1` en la raíz del plan (0 a 2; necesita `flow`). También se puede poner en un solo actor.

- **Ojos.** Parpadean cada tres segundos más o menos, cada uno a su ritmo, y toda cara nueva entra detrás de un parpadeo.
- **Miradas.** Primero van los ojos, luego la cabeza y un poco el pecho, hacia quien habla, se mueve o cambia de cara. Para mandar: `"watch": [[0, "Nina"], [90, "puerta"], [140, "camera"], [180, null]]`, con un personaje, un objeto, la cámara o un punto `[x, y, z]`. `null` = a quien quiera.
- **Esperas.** Quien no tiene nada que hacer cambia el peso, se rasca, se acomoda los tirantes. Esos gestos también se piden en `actions`: `shift_weight`, `hand_hip`, `scratch`, `straps`, `foot_tap`, `roll_shoulders`.
- **`"energy": 1.5`** en un actor agranda sus gestos; `0.6` los contiene.

### Puertas, viento y giros (`hinge`, `sway`, `spin`)

En un objeto:

```json
{"name": "puerta", "kind": "model:hoja", "set": "Sala", "loc": [1.45, 1.6, 0], "hinge": {"side": "left", "open": [[112, -104], [200, 0]], "frames": 12, "force": 0.8}},
{"name": "cortina", "kind": "model:cortina", "set": "Sala", "loc": [-1.5, 1.4, 1], "sway": {"amount": 1.5, "hangs": true}},
{"name": "aspas", "kind": "model:aspas", "set": "Sala", "loc": [0, 1.4, 2.7], "spin": [0, 220, 0]}
```

- **`hinge`**: el modelo es la hoja cerrada, con el frente hacia -Y. Grados positivos la abren hacia el frente y negativos hacia el fondo. `force: 1` es un portazo: llega con impulso y rebota. La pared necesita su hueco.
- **`sway`**: `0.3` dentro de casa, `1` brisa, `3` tormenta. `hangs` para lo que cuelga; `stiff` para lo que se balancea entero (lámpara, letrero). `to`: hacia dónde sopla, en grados.

### Trazos de anime (`accent`)

```json
{"name": "golpe", "kind": "accent", "set": "Calle", "loc": [0.4, -2.6, 1.3], "accent": {"do": "impact", "at": 97}},
{"name": "susto", "kind": "accent", "set": "Calle", "loc": [0, 0, 0], "follow": {"to": "Isco.head", "lag": 2}, "accent": {"do": "surprise", "at": 60}}
```

- Sobre el cuadro: `focus` (líneas hacia el centro) y `speed` (`angle` las inclina). En su sitio: `impact`, `slash`, `dust`, `wind`, `sparkle`. Junto a una cabeza: `sweat`, `anger`, `surprise`, `doubt`, `gloom`.
- Duran lo suyo; `frames` lo cambia. `color`, `amount` y `angle` son opcionales. Uno a la vez y solo cuando pasa algo.

### Revisar antes de dibujar

`xrust3d fluidez <episodio>` tarda un par de segundos y no usa la tarjeta gráfica. En el MCP es `check_flow`.

| Aviso | Qué hacer |
|---|---|
| `abre quieto` | Empieza el gesto unos cuadros antes del corte |
| `tramo muerto` | Añade un gesto o corta antes |
| `plano largo` | Pasa de 4 s: divídelo con otro ángulo |
| `salto de cámara` | El encuadre casi no cambia: gira más de 30° o cambia el tamaño |
| `cruza el eje` | Deja la cámara del mismo lado de los dos personajes |
| `cambia de sitio` | Alguien aparece en otro lugar: hazlo caminar o cambia de escenario |
| `atraviesa la puerta`, `la puerta golpea` | Ábrela antes, aparta a la persona o abre hacia el otro lado |
| `puerta sin hueco`, `puerta suelta`, `puerta en la pared` | Corrige el hueco, el tamaño de la hoja o los grados |
| `puerta a mano` | Gira con `poses`: usa `hinge` |
| `dentro de la pared`, `cámara en la pared` | Cambia el camino o la cámara |
| `entorno quieto` | Una cortina, una planta, una lámpara, un animal |
| `demasiado dibujo` | Pasan del 12 % del tiempo: deja uno con motivo |
| `la vista busca` | Pon a la persona cerca de donde estaba en el plano anterior |

### Dirigir una escena

El motor suaviza; el ritmo lo pone la dirección. Medido en un Short de referencia: un corte por segundo y todos los planos empiezan en movimiento.

1. Corta a mitad de una acción y sigue la misma acción desde otro ángulo.
2. Planos de 1 a 1.5 s, y uno de 2 a 3 s cuando algo debe doler o sorprender.
3. Que siempre haya dos o tres vecinos ocupados al fondo.
4. Un objeto que viaja de mano en mano une los planos mejor que cualquier transición.

## 10. Mezclar 2D y 3D

Hay tres maneras, y se pueden juntar en el mismo plano. Ejemplo: `examples/estilos/plan.json`.

### Un dibujo dentro del mundo (`drawing`)

```json
{"name": "aviso", "kind": "drawing", "set": "Calle", "loc": [2, 0, 1.2],
 "drawing": {"text": "NO MIRES", "height": 0.5, "color": "e8463c", "reveal": [[40, 0], [60, 1]]}}
```

| Campo | Para qué |
|---|---|
| `show` | Un dibujo: uno de serie o `assets/dibujos/nombre.svg` del estudio |
| `shows` | Cambia de dibujo: `[[0, "ojo"], [30, "ojo_cerrado"]]` |
| `cycle` + `every` | Dibujo animado: `["monigote_corre1", "monigote_corre2"]`, cada 4 fotogramas |
| `text` | Escritura a mano |
| `reveal` | De 0 a 1 se dibuja trazo a trazo; de 1 a 0 se borra |
| `paper` | Borde de papel recortado, de 0 a 0.3 |
| `billboard` | Mira siempre a la cámara |
| `hand` | `clean` mantiene el relleno sólido y el grosor estable. `crayon` añade textura de cera y `anime` usa un pincel de grosor variable y una sombra dura. `auto` sigue el acabado del plan. |
| `height`, `color`, `boil`, `light` | Altura en metros, color, temblor de la línea y brillo |

De serie: ojo, ojo_cerrado, corazon, corazon_roto, estrella, flecha, circulo, tachon, corona, calavera, movil, reloj, casa, sol, nube, rayo, monstruo, monstruo_boca, monigote, monigote_corre1, monigote_corre2 y monigote_salta. En un SVG propio, lo pintado con `currentColor` toma el `color` del plan.

### Un personaje que se vuelve dibujo (`sketch`)

`"sketch": [[60, 0], [80, 1]]` en un actor u objeto. Sigue actuando igual: solo cambia de qué está hecho.

### Borrar o aplastar a alguien (`erase`, `flat`)

- `"erase": [[60, 0], [100, 1.8]]`, en un actor u objeto: se borra desde los pies hasta esa altura, en metros sobre el suelo. Al revés, aparece.
- `"flat": [[60, 0], [70, 1]]`, solo en actores: queda plano, como una pegatina en la pared, y puede volver.

### Marcadores fijos y tarjetas de juego (`ayudas.json`)

```json
{"id": "reloj", "kind": "marcador", "mode": "reloj", "start": 0, "end": 900, "at": [52, 82], "rank": "i",
 "acrossCuts": true, "steps": [[0, 86400], [899, 82800]]},
{"id": "juego1", "kind": "mision", "start": 4, "end": 66, "at": [60, 262], "acrossCuts": true,
 "title": "JUEGO 1", "text": "Mil miradas antes de las 7", "color": "#2f9e5b"}
```

`marcador` se queda en pantalla y va contando de un paso al siguiente: con `mode: "reloj"` son segundos (HH:MM:SS); sin él, gente que mira. `rank` dice de qué borde cuelga: `i` izquierda, `d` derecha. `danger` lo pone en rojo. `mision` es la tarjeta que abre un capítulo: `title` hasta 24 letras y `text` hasta 44.

### El plano entero con otro estilo (`style`)

```json
"style": {"kind": "papel", "amount": [[30, 0], [42, 1]], "wipe": "trazos", "on": "mundo"}
```

| `kind` | Se ve como | Sirve para |
|---|---|---|
| `papel` | Crayón en una hoja de cuaderno | Explicar una regla, recuerdos |
| `comic` | Tinta gruesa y puntos de imprenta | Golpes, acción |
| `pixel` | Consola antigua | Pruebas, niveles, puntuaciones |
| `pantalla` | Cámara de seguridad | Alguien está mirando |
| `plano` | Líneas blancas sobre azul | Planes, cómo funciona algo |
| `tinta` | Blanco y negro; solo queda el rojo | Miedo, la verdad |
| `neon` | Contornos que brillan | Tecnología, noche |

`wipe` es cómo entra: `trazos`, `barrido`, `circulo` o `fundido`. `on` deja fuera a alguien: con `mundo` los personajes siguen en 3D; con `personajes`, al revés.

Que cada estilo signifique siempre lo mismo dentro de una historia. Si cambia porque sí, distrae.

`xrust3d fluidez` cuenta las novedades por segundo y avisa de cada «plano pobre». Buena medida: 1.5 o más. También cuenta los encuadres distintos y avisa de cada «cámara repetida»: cuatro planos seguidos con el mismo tamaño y desde la misma altura.

## 11. Imagen limpia y compatibilidad

Al omitir `finish` o indicar `"finish": "clean"`, se conserva el suavizado de bordes MSAA 4×, la iluminación de la escena, el material y la conversión de HDR a pantalla. La cámara sigue las claves del plan. Se omiten el temblor automático, los halos de lente, la viñeta, el grano de película y la corrección creativa de color. La luz de los objetos emisivos y los efectos del mundo siguen activos. Los dibujos SVG usan tinta estable y sin trama. Los gráficos y subtítulos se componen después de la imagen 3D.

Esta decisión afecta también a planes anteriores que omitan `finish`. Para recuperar el acabado anterior añade `"finish": "cinema"`. Ese modo activa por defecto el desenfoque de movimiento y la mezcla temporal de fotogramas (TAA). Ambos pueden elegirse por separado con `motion_blur` y `taa`. `sharp` entre 0 y 1 reduce los efectos de lente y movimiento que estén activos. A partir de 0,5 desactiva el historial temporal.

El motor respeta los estilos explícitos, las transiciones y el bloque `grade` de `ayudas.json`. Para revisar una entrega sin estos ajustes, añade `--limpio`. Esa opción fuerza la imagen limpia, desactiva TAA, desenfoque de movimiento, estilos y transiciones del plan 3D, usa trazo limpio y omite la corrección de color de las ayudas. Mantiene los textos, los dibujos, los gestos, los movimientos de cámara escritos y la iluminación. Los archivos originales se conservan. MCP acepta `"clean": true` en las herramientas de render y vista previa.

```powershell
.\target\release\xrust3d.exe --root studio produce demo --plan examples/academia_practica/plan.json --limpio --out demo-limpio.mp4
```

Evalúa los bordes al tamaño real de entrega. Una vista previa JPEG y el MP4 con compresión H.264 pueden perder detalle fino. Para comprobar un fotograma 3D antes de la compresión, usa `render3d --frames 15` y revisa el PNG.

### Máster RGB y copia para compartir

Para guardar todos los valores RGB de 8 bits que entrega el motor al codificador, usa `--encoder lossless`. Requiere FFmpeg con `libx264rgb`. El MP4 usa H.264 RGB 4:4:4 con CRF 0. Es más grande y algunos reproductores carecen de soporte para este perfil. Para distribución, `auto`, `nvenc` y `x264` siguen generando YUV 4:2:0 BT.709. La opción de vídeo sin pérdida no modifica la codificación de audio AAC ni recupera detalle perdido en una fuente ya comprimida.

```powershell
.\target\release\xrust3d.exe --root studio produce voz --plan examples/voz_y_movimiento/plan.json --limpio --encoder lossless --out master.mp4
```

### Voz y actuación

En cada actor con cara de textura se puede añadir `speech`. El [ejemplo de tres planos](../examples/voz_y_movimiento/plan.json) se puede ejecutar sin audios. Para sincronizar automáticamente una voz, guarda una toma WAV de ese personaje en el estudio y añade este bloque al actor.

```json
"speech": {
  "wav": "voces/luz.wav",
  "start": 0,
  "mouth": [0.50, 0.72, 0.17]
}
```

- `wav` se resuelve desde `--root`. La apertura sigue la energía de la señal en ventanas de 10 ms. Usa una voz aislada para evitar que otros sonidos muevan los labios. La pista guía solo controla la animación. Pasa la mezcla final a `produce --audio` cuando quieras oírla en el vídeo.
- `mouth` indica el centro horizontal, el centro vertical desde arriba y la mitad del ancho de la zona de la boca en coordenadas UV de la textura facial. Ajusta la zona en caras personalizadas. Funciona con las caras de los actores del motor. Las mallas GLB importadas necesitan su propia animación facial.
- `start` es el primer fotograma de la intervención. Las claves `"visemes": [[0,"m"], [4,"a"], [9,"o"], [15,"rest"]]` se cuentan desde ahí a los FPS del plan. Admite `m`, `a`, `e`, `i`, `o`, `u`, `f` y `rest`. Con WAV, la voz regula la apertura y las claves definen la forma. Sin WAV, las claves controlan ambas. El motor no reconoce fonemas automáticamente.

Con `secondary_physics`, los huesos de pelo y ropa se simulan a 60 Hz. `flow` permite conservar la inercia del mismo actor al cambiar de cámara. Para colgar un objeto por su borde superior, usa `"sway": {"pendulum": 1.3, "amount": 2, "period": 2.6}`. La longitud del péndulo se mide en metros y el periodo del viento en segundos.

### Estilos y comprobación

Los estilos de plano `"style": {"kind":"plata"}` y `"style": {"kind":"duotono"}` ofrecen blanco y negro y dos tintas azul y ámbar. Se activan únicamente al pedirlos. Admiten `amount`, `on` y `wipe`. Con `--limpio` quedan desactivados.

El comando `qa` indica los tiempos de corte y de los posibles destellos de un fotograma. Compara los cambios de color con el movimiento local y excluye la banda inferior de subtítulos. Los tiempos se expresan en segundos. Son estimaciones visuales y pueden variar en fundidos, movimientos muy rápidos o vídeos de frecuencia variable.

## 12. Probar y corregir un plano

`xrust3d doctor` comprueba la GPU, tres formatos de textura, FFmpeg y FFprobe. Prueba NVENC y x264 con un fotograma a 640 × 360. Con `--json` devuelve el informe estructurado. La herramienta `doctor` de MCP devuelve los mismos datos. Al exportar, `--encoder auto` prueba NVENC con el tamaño y los fps elegidos. Si falla, prueba x264. También puedes fijar `--encoder nvenc` o `--encoder x264`.

`init` instala [el esquema local v1](../crates/xrust3d-cli/schema/plan.v1.schema.json) junto al plan. En un proyecto anterior puedes copiar el archivo y añadir `"$schema": "./plan.v1.schema.json"` y `"schema_version": 1` al objeto raíz. Los planes anteriores siguen funcionando sin estos campos. Las sugerencias del editor cubren la estructura, las claves de cámara, poses, acciones y clips. Usa `validate` para comprobar tiempos, referencias y recursos.

```powershell
$xr = ".\target\release\xrust3d.exe"
$plan = "examples/academia_practica/plan.json"
& $xr --root studio validate academia --plan $plan
& $xr --root studio render3d academia --plan $plan --frames 0,15,30 --width 640
& $xr --root studio produce academia --plan $plan --plano S01b_Sneakers_Skid --rapido --encoder x264 --out prueba.mp4
```

`render3d --frames 10-25` guarda cada PNG del 10 al 25, ambos incluidos. Una lista permite elegir imágenes sueltas. Se reutiliza la escena cargada.

`produce --plano NOMBRE` y `produce --tramo 300 450` son alternativas para obtener un MP4 sin audio. El tramo incluye el inicio y excluye el final. El vídeo de prueba y sus metadatos se guardan por separado de la entrega completa salvo que elijas la misma ruta con `--out`. En la carpeta `rust_<ancho>_tramo_<inicio>_<fin>`, `cuts_output.json` comienza en cero y usa fotogramas del vídeo exportado. Los archivos `cuts.json` y `anclas.json` mantienen los tiempos del episodio para las ayudas. El filtro temporal empieza sin historial en el primer cuadro de un tramo.

`--rapido` usa el compilador de previsualización para reducir el arranque en DX12. En MCP, `produce_video` admite `plan`, `shot`, `range` y `quick`. Para medir los tiempos de CPU usa `$env:XRUST3D_DATOS=1`. La variable `XRUST3D_READBACKS` admite de 1 a 3 búferes de lectura de la GPU y usa 3 por defecto, acotados por el tamaño del lote.

## 13. Animaciones GLB

En una pieza GLB de un modelo colocado como `stage_prop`, usa `playback` para encadenar acciones. Cada entrada empieza en un fotograma del plan. El siguiente ejemplo requiere un GLB propio que contenga esos clips.

```json
{
  "shape": "glb",
  "file": "assets/personaje.glb",
  "playback": [
    { "clip": "Idle", "at": 0, "loop": true },
    { "clip": "Walk", "at": 45, "fade": 9, "speed": 1.15, "loop": true },
    { "clip": 2, "at": 120, "fade": 6, "offset_secs": 0.1 }
  ]
}
```

`clip` acepta el nombre exacto o un índice desde cero. El primer clip arranca en cero sin fundido. `fade` mezcla la posición, rotación, escala locales y los pesos de morph targets (`weights`: `morph()`, `cloth()`, `soft()`) durante ese número de fotogramas. Los fundidos no pueden solaparse. `speed` debe ser positivo. `offset_secs` adelanta el comienzo dentro del clip. Sin bucle se mantiene la última pose. Sin `playback` se reproduce el primer clip una vez. Los morph targets se aplican antes del skinning y admiten interpolación `LINEAR`, `STEP` y `CUBICSPLINE`.

## 14. Acabado cinematográfico estilizado (luces, vestuario, rig y VFX 3D)

Ejemplo completo listo para renderizar: [`examples/superacion_demo/plan.json`](../examples/superacion_demo/plan.json).

- **Iluminación y borde en `lights`** (todos opcionales, por defecto `0` para no alterar vídeos antiguos):
  - `rim` (`0..2.5`) y `rim_color` (`"hex"`): luz de contraluz en siluetas (más intensa en personajes).
  - `face_fill` (`0..1.5`): relleno frontal suave exclusivo para personajes, mantiene caras legibles a contraluz.
  - `cavity` (`0..1.5`): profundiza grietas con oclusión cálida y da brillo sutil en biseles cercanos.
  - `ink_edge` (`0..1`): contorno estilizado fino (~1 px, sin temblor) teñido por el color propio del material.
  - `bg_blur` (`0..1`, también por plano en `shots[].bg_blur`): desenfoque bokeh solo en el fondo detrás del plano de enfoque, manteniendo nítidos a los personajes.
- **Sección transversal por plano (`shots[].cutaway`)**: `[nx, ny, nz, d]` en coordenadas del escenario; conserva el semiespacio `dot(p, n) >= d` en arquitectura y utilería sin recortar personajes. Ideal para ver dos pisos de una casa a la vez.
- **Vestuario y manchas narrativas en `vecino`**:
  - `top`: se añaden `overol`, `chaleco`, `armadura` y `capa` (además de `hoodie`, `sueter`, `camiseta`, `camisa`, `traje`, `vestido`).
  - Sombreros y accesorios: `gorro_panadero`, `gorra_policia`, `boina`, `sombrero_paja`, `corona`, `casco` (con `banda` para penacho/cinta), `bigote`, `lentes_redondos`, `mochila`, `cinturon`.
  - Marcas narrativas: `palmas` (color en manos), `mancha_cara` (harina/tierra en mejilla), `curita` (`true` o color hex), `mancha_ropa` (salpicadura en pecho).
- **Rig 2.0 en poses**: `wrist_l` / `wrist_r` (`[rx, ry, rz]` en grados) orientan manos y props agarrados; `ease` (`smooth | snap | bounce | heavy | linear`) elige la curva exacta entre claves (en actores y props); clavícula/hombro articulado se eleva con suavidad al levantar brazos.
- **Cuatro VFX 3D en `stage_props`**:
  - `kind: "puff"` + `puff {style: burst|stream|ring, at, frames, count, radius, spread, rise, color, glow, seed, amount}`: humo/polvo 3D volumétrico estilizado.
  - `kind: "trail"` + `trail {to: "Actor.palmR", offset, frames, width, color, glow, amount}`: cinta luminosa 3D de corte de espada o velocidad.
  - `kind: "cape"` + `cape {actor, width, length, flare, color, trim, wind, billow}`: capa 3D de tela fluida atada a los hombros con inercia y viento.
  - `kind: "motes"` + `motes {style: dust|sparks|petals, size, count, scale, speed, color, glow, seed, amount}`: polvo solar, chispas ascendentes o pétalos flotantes.

## 15. Ropero Roblox (`opts.wardrobe`) y reparto por lotes (`xrust3d ropero`)

Cualquier actor con `"rig": "articulated"` y `"opts": {"body": "bloque"}` (`vecino` o `isco_v4`) puede vestir camisas y pantalones clásicos de Roblox (`585 × 559` px), camisetas cuadradas (`tshirt`), colores de piel por parte (`body_colors`) y accesorios 3D montados en los anclajes oficiales (`Attachment`) de Roblox.

```json
"opts": {
  "body": "bloque",
  "wardrobe": {
    "shirt": "assets/wardrobe/shirts/camiseta_rayas_azul.png",
    "pants": "assets/wardrobe/pants/shorts_deportivos.png",
    "tshirt": "assets/wardrobe/tshirts/emblema_rayo.png",
    "body_colors": { "head": "f0c4a0", "torso": "f0c4a0", "armL": "f0c4a0", "armR": "f0c4a0", "legL": "f0c4a0", "legR": "f0c4a0" },
    "accessories": [
      { "file": "assets/wardrobe/hair/pelo_puntas_anime.glb", "slot": "HairAttachment", "tint": "2b1e16" },
      { "file": "assets/wardrobe/hats/gorra_beisbol_roja.glb", "slot": "HatAttachment" },
      { "file": "assets/wardrobe/face/lentes_cuadrados.glb", "slot": "FaceFrontAttachment" },
      { "file": "assets/wardrobe/back/mochila_escolar.glb", "slot": "BodyBackAttachment" }
    ]
  }
}
```

- **Ropa clásica y articulaciones**: las mangas cortas y los shorts conservan tanto la piel del codo/rodilla como la tela recortada para que las articulaciones nunca queden huecas al doblarse.
- **Reemplazo automático de cabello y sombrero**: al montar `HairAttachment` o `HatAttachment`, el cabello o gorro de fábrica del personaje (incluido `isco_v4`) se oculta solo. Usa `keep_hair: true` / `keep_hat: true` para conservarlo, o `hide_hair: true` / `hide_hat: true` para quitarlo sin poner otro.
- **Anclajes Roblox soportados (`slot`)**: `HairAttachment`, `HatAttachment`, `FaceFrontAttachment`, `FaceCenterAttachment`, `NeckAttachment`, `BodyBackAttachment`, `BodyFrontAttachment`, `WaistCenterAttachment`, `RightShoulderAttachment`, `LeftShoulderAttachment`, `RightGripAttachment`, `LeftGripAttachment` (y alias cortos `hair`, `hat`, `face`, `head`, `neck`, `back`, `front`, `waist`, `shoulderL`, `shoulderR`, `palmL`, `palmR`).
- **Opciones por accesorio**: `file` (ruta directa `.glb` en `assets/`) o `model` (nombre en `plan.models`), `pivot` (`"origin"`, `"center"` o `"bottom"`), `scale`, `width`, `offset`, `rotation`, `tint` (color hex multiplicador, ideal para teñir cabello), `window` (`[inicio, fin]`).
- **Herramienta CLI `xrust3d ropero`**:
  - `xrust3d ropero inicializar`: genera el catálogo `assets/wardrobe/catalog.json` con el paquete inicial Roblox (camisas, pantalones, camisetas, cabellos, sombreros, lentes, mochilas y accesorios de cuello).
  - `xrust3d ropero lista [--tipo ...]`: lista el catálogo instalado.
  - `xrust3d ropero instalar <archivo> [--tipo ...] [--slot ...] [--textura ...] [--mesh ...] [--descargar]`: importa e instala `.png` (585×559 o cuadrado), `.glb`, `.obj`, Roblox `.mesh` (v1–v5), `.rbxmx` (XML de Roblox Studio), `.rbxm` (binario de Roblox) o `--id <RobloxAssetId>`, alineando automáticamente el `Attachment.CFrame` a escala `0.462` m/stud.
  - `xrust3d ropero lote --cantidad 10 --estilo mixto --semilla 42 --out reparto.json --foto reparto.png`: genera `N` personajes Roblox únicos sin repetir combinaciones y saca su foto grupal en un solo paso.
  - `xrust3d ropero probar --out qa.png`: renderiza una foto de control verificando articulaciones, reemplazo de cabello/gorro y todos los slots.

## 16. Lo que todavía no hace

Personajes que se derriten, trepar, simulación física de agua líquida en tiempo real y trazado de rayos por hardware (ray tracing). (Los cristales transparentes con `alphaMode: BLEND` en `.glb` y capas de tela dinámicas `cape` ya están soportados.)
