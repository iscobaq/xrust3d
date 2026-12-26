# Efectos listos para usar

Cada archivo `.json` de esta carpeta es un efecto. Se pide por su nombre en el `plan.json`:

```json
"presets": [
  {"use": "trueno", "set": "Calle", "at": 60, "plano": "Llegada"},
  {"use": "fuego", "actor": "Isco", "at": 90, "color": "39ff6a"}
]
```

`set`, `actor` y `plano` son los nombres que ya tienen tu escenario, tu personaje y tu plano. `at` es el cuadro en que empieza (30 por segundo) o una palabra de la voz, `"@luz"`.

![Once de los efectos](../docs/media/presets.jpg)

| Efecto | Qué hace | Lo mínimo que pide |
|---|---|---|
| `fuego` | El personaje arde | `actor`, `at` |
| `energia` | Poder alrededor del personaje | `actor`, `at` |
| `trueno` | Rayo doble y destello en toda la escena | `set`, `at` |
| `tormenta` | Cielo cerrado y lluvia fuerte | `set`, `at` |
| `lluvia` | Lluvia que salpica | `set`, `at` |
| `nieve` | Copos que caen despacio | `set`, `at` |
| `explosion` | Bola de fuego, humo, chispas y trozos | `set`, `at` |
| `remolino` | Partículas que giran y se meten en alguien | `set`, `at`, `destino` |
| `temblor` | La cámara tiembla | `plano`, `at` |
| `noche` | Noche de cine con estrellas | `set` |
| `nubes` | Día limpio con nubes con volumen | `set` |
| `atardecer` | Sol bajo, nubes rosadas y sombras largas | `set` |
| `mar_de_nubes` | Nubes debajo de la escena; se suma a los tres anteriores | `set` |
| `bruma` | Pared de neblina al fondo que esconde lo que hay detrás; la cámara puede entrar | `set`, `lejos`, `alto`, `espesor` |
| `contador` | Un número que corre sobre la cabeza | `actor`, `set`, `at` |
| `billetes` | Billetes o papeles que se doblan al caer y se amontonan | `set`, `at` |
| `mascota` | Un perro que llega, se sienta y mira a alguien | `set`, `at`, `actor` |
| `tablero` | Tablero de estación con letras que giran | `set`, `at`, `texto` |
| `luz_suave` | Luz cálida con sombras visibles de borde blando | `set` |

Para ver todos los ajustes de uno y un ejemplo para copiar:

```powershell
xrust3d presets trueno
```

Los once de la imagen: [`examples/presets/plan.json`](../examples/presets/plan.json). Las nubes y los materiales de naturaleza: [`examples/calidad/plan.json`](../examples/calidad/plan.json).

## Dónde va cada cosa

| Carpeta | Para qué | ¿Se sube a GitHub? |
|---|---|---|
| `presets/` | Efectos para todo el mundo | Sí |
| `privado/presets/` | Tus efectos | **Nunca** |
| `privado/` | Tu código, planes, pruebas y notas | **Nunca** |

- El motor busca primero en `privado/presets/` y después aquí. Si un efecto tuyo se llama igual que uno compartido, gana el tuyo.
- `privado/` está en `.gitignore`: `git add .` no la toca. GitHub tampoco guarda copia, así que haz la tuya.
- Un plan compartido (en `examples/`) no puede usar un efecto privado: a los demás les fallaría.
- Para compartir un efecto tuyo, muévelo de `privado/presets/` a `presets/`.

## Cómo añadir un efecto

1. Copia el que más se parezca y ponle un nombre en minúsculas, sin espacios ni acentos: `humo_verde.json`.
2. Rellena las cuatro partes:

```json
{
  "about": "Qué se ve, en una frase.",
  "params": {
    "set": {"about": "Escenario donde pasa"},
    "at": {"about": "Cuadro en que empieza"},
    "alto": {"about": "Altura en metros", "default": 6}
  },
  "example": {"use": "humo_verde", "set": "Escena", "at": 30},
  "adds": {
    "stage_props": [
      {"name": "humo", "kind": "rain", "set": "{set}", "loc": [0, 0, "{alto}"], "window": ["{at}", "{at+90}"]}
    ]
  }
}
```

- **`about`**: qué hace, para alguien que no conoce el motor.
- **`params`**: los ajustes. Con `default` es opcional; sin él, obligatorio.
- **`example`**: listo para copiar. Usa los nombres `Escena`, `Isco` y `Plano`.
- **`adds`**: lo que suma al plan. Admite `stage_props`, `models`, `lights`, `actors`, `shots` y `bursts`, igual que en un plan ([guía](../docs/MOTOR_VIVO.md)).

Entre llaves van los ajustes, con cuentas de izquierda a derecha: `"{at+4}"`, `"{alto*0.5+1}"`, `"{loc.2+3}"` (el tercer valor de `loc`). En `actors`, `shots` y `lights` el nombre también va entre llaves: `"actors": {"{actor}": {"auras": [...]}}`. Si ese nombre queda vacío, esa parte no se pone.

3. Comprueba que cumple las reglas (explicado, ejemplo que funciona y sin nombres repetidos al usarlo dos veces):

```powershell
cargo test -p xrust3d-core presets
```

4. Añádelo a la tabla de arriba.
