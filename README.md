# protoV3 — búsqueda, descarga y chunking de artículos científicos

`protoV3.py` busca artículos en arXiv, Science Direct, IEEE Xplore y Springer Nature, usa un LLM local (LM Studio) para decidir cuáles son relevantes para un tema, los organiza por fuente (y opcionalmente en Zotero), descarga el PDF disponible y, en arXiv, el código LaTeX, que trocea en chunks semánticos listos para RAG (`chunks_v3.json`).

Es un módulo independiente: no necesita protoRag. Su salida (`outputs/`) es la entrada de [protoRag](https://github.com/ruzzz05/protoRag).

## Requisitos

- Python 3.11 o superior (probado con 3.13).
- LM Studio con el modelo `nvidia/nemotron-3-nano-4b` cargado y el servidor en `http://localhost:1234`.
- Conexión a internet (arXiv y, si se usan, Science Direct, IEEE y Springer).
- Claves de API para las tres últimas (ver [Claves de API](#claves-de-api)).
- Opcional: Zotero 10 o posterior (ver [Zotero](#zotero)).

## Instalación

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```powershell
python protoV3.py
```

No hace falta nada más: lee los parámetros de [`busqueda.json`](busqueda.json), muestra el [menú de fuentes](#menú-inicial) y busca. Para cambiar de tema o de opciones, edita ese fichero.

```json
{
  "nombre": "MoE fine-tuning",
  "palabras_clave": ["fine-tuning", "large language models", "mixture of experts"],
  "contexto": "contextos/moe-peft.txt",
  "filtro_previo": ["mixture of expert", "MoE", "mixture of LoRA expert", "mixture of adapter"],
  "max_resultados": null,
  "zotero": true
}
```

| Clave | Qué es | Equivale a |
|---|---|---|
| `nombre` | Nombre de la búsqueda (carpeta de resultados y colección de Zotero) | `--name` |
| `palabras_clave` | Todas deben aparecer (AND) | `--keywords` |
| `contexto` | Fichero con el criterio de relevancia, relativo al JSON. El texto se edita en ese fichero | `--context-file` |
| `filtro_previo` | Términos del filtro sin LLM; `null` para desactivarlo | `--require` |
| `max_resultados` | Máximo por fuente; `null` = sin límite | `--max-results` |
| `zotero` | `true` envía los resultados a Zotero | `--zotero` |

Lo que se escriba en consola tiene prioridad sobre el fichero. `--no-zotero` y `--no-require` desactivan esas opciones, y `--config otro.json` usa otro fichero.

Se puede ejecutar desde cualquier carpeta: `.env`, `outputs/` y la clave de Zotero se buscan en la carpeta del proyecto (la superior si es un submódulo; si no, la del script).

Con argumentos:

```powershell
python protoV3.py --sources all --require "mixture of expert" "MoE" --zotero
python protoV3.py --sources all --keywords "fine-tuning" "large language models" "mixture of experts" --context-file contextos/moe-peft.txt
python protoV3.py --sources arxiv,ieee --keywords "mixture of experts" --max-results 50
python protoV3.py --sources all --keywords "mixture of experts" --name "MoE" --zotero
python zotero_local.py outputs\busquedas\<carpeta>  # enviar a Zotero una búsqueda ya hecha
python pdfs.py outputs\busquedas\<carpeta> --zotero # buscar los PDF que falten
python protoV3.py --rechunk [directorio]           # regenera chunks_v3.json sin LLM ni descargas (por defecto ./outputs)
```

| Argumento | Descripción |
|---|---|
| `--sources` | `arxiv`, `sciencedirect`, `ieee`, `springer`, varias separadas por coma, o `all`. Sin este argumento aparece el [menú inicial](#menú-inicial); si no hay terminal interactiva se usa `arxiv`. |
| `--keywords` | Palabras clave o frases; todas deben aparecer (AND). En inglés. Por defecto las de `busqueda.json`. |
| `--require` | Filtro previo sin LLM: descarta los artículos cuyo título y abstract no contengan ninguno de estos términos (espacio y guion equivalen, plural opcional). Los artículos sin abstract no se descartan. |
| `--max-results` | Máximo de resultados por fuente. Por defecto **sin límite**: se recogen todos. Con palabras clave amplias pueden ser miles (horas de LLM sin `--require`; Springer básico admite 500 peticiones al día, y Science Direct no pagina más allá de unos 6000: la fuente quedaría marcada como `parcial`). |
| `--context`, `--context-file` | Criterio de relevancia para el LLM. Por defecto el fichero indicado en `busqueda.json` (`contextos/moe-peft.txt`); sin configuración, `RESEARCH_CONTEXT` del código. `contextos/codigos-convolucionales.txt` guarda el tema anterior. |
| `--name` | Nombre de la búsqueda: carpeta de resultados y colección de Zotero. Por defecto el de `busqueda.json`; sin él, las palabras clave. |
| `--zotero`, `--no-zotero` | Enviar o no los resultados a Zotero (ver [Zotero](#zotero)). |
| `--no-require` | Desactiva el filtro previo. |
| `--config` | Usa otro fichero de parámetros en lugar de `busqueda.json`. |
| `--verbose` | Muestra en pantalla el detalle del log. |
| `--no-rag` | Solo tiene efecto en la copia de [protoRag](https://github.com/ruzzz05/protoRag): no generar chunks desde PDF ni rehacer el índice al terminar. |
| `--reevaluar` | Vuelve a evaluar con el LLM los artículos ya revisados (ver [Varias sesiones](#varias-sesiones)). |

## Menú inicial

Al ejecutar sin `--sources`:

```
=== protoV3: ¿dónde quieres buscar? ===

  1) arXiv            no necesita clave
  2) Science Direct   clave configurada
  3) IEEE             clave configurada
  4) Springer         clave configurada
  t) Todas
  s) Salir

Elige (por ejemplo 1, o 1,4, o t):
```

Se puede elegir una fuente (`1`), varias (`1,4` o `1 4`), todas (`t`) o salir (`s`). Si falta una clave, el menú indica cuál. "Clave configurada" solo significa que hay una clave en `.env`, no que el proveedor la haya aprobado. El resto de argumentos (`--keywords`, `--require`, `--zotero`…) se combinan con el menú.

## En pantalla

La consola muestra en qué paso va, a qué hora empezó cada uno y la consulta exacta enviada a cada fuente:

```
[10:29:43] PASO 1/4 · BÚSQUEDA (el LLM aún no trabaja)

  (1/4) arXiv
        consulta: search_query=(abs:fine-tuning AND abs:"large language models" AND abs:"mixture of experts")
        196 resultados en 4 s

  (2/4) Science Direct
        consulta: qs=fine-tuning AND "large language models" AND "mixture of experts"
        descargando abstracts 300/1087...

[10:48:10] PASO 2/4 · FILTRO PREVIO (sin LLM)
[10:48:11] PASO 3/4 · EVALUACIÓN CON EL LLM (500 artículos; solo se listan los relevantes)
  + [3/500] LoRA for mixture of experts LLMs  [arXiv]
        12/500 (2 %) · relevantes 5 · rechazados 7 · quedan ~60 min

[11:50:02] PASO 4/4 · RESULTADOS
```

(Cifras ilustrativas.) La línea de progreso se reescribe en el sitio. `Ctrl+C` detiene la búsqueda.

`process_rag_v3.log`, en la carpeta del proyecto, sigue el mismo guion con fecha y hora, y añade una línea por artículo evaluado (`[n/total] RELEVANTE | id | título | motivo`) y los errores. Cada ejecución empieza con una línea `NUEVA EJECUCIÓN`. Los mensajes internos de las librerías no se registran salvo avisos y errores. Con `--verbose` se ve todo en pantalla. `resumen.md` incluye también las consultas enviadas.

## Varias sesiones

Una búsqueda grande se puede hacer a trozos: para con `Ctrl+C` y vuelve a ejecutar cuando quieras. El **registro** (`outputs/registro.sqlite`) recuerda lo hecho y cada dato se guarda en cuanto se obtiene.

| Trabajo | En la siguiente ejecución |
|---|---|
| Abstracts de Science Direct | No se vuelven a pedir |
| Evaluación del LLM | No se repite si el criterio de relevancia y el modelo son los mismos |
| Artículos "sin evaluar" | Se reintentan |
| PDF y LaTeX | No se repiten; si faltan los de un relevante ya revisado, se descargan sin usar el LLM. Los PDF que sigan faltando se vuelven a buscar |
| Zotero | No duplica artículos |

- La búsqueda en sí (las consultas a cada fuente) se repite siempre, para ver artículos nuevos. Es rápida salvo la primera vez en Science Direct.
- Un artículo se reconoce por su DOI o su título, venga de la fuente que venga.
- Si cambias el texto del contexto (no solo espacios o saltos de línea) o el modelo, se vuelve a evaluar. `--reevaluar` lo fuerza.
- Al arrancar se recuperan los abstracts y veredictos de las búsquedas ya guardadas en `busquedas/`. Las hechas antes de existir el registro solo aportan veredictos si el fichero de contexto no se ha modificado después.
- En `resultados.csv`, la columna `revisado_antes` indica la fecha del veredicto reutilizado.
- Borrar `outputs/` borra también el registro.

## Salida

```
outputs/
├── arxiv/<id>/            metadata.json, document.pdf, source.tar.gz, chunks_v3.json
├── springer/<id>/         metadata.json y, si se consigue, document.pdf
├── sciencedirect/<id>/
├── ieee/<id>/
├── registro.sqlite        artículos ya revisados (ver Varias sesiones)
└── busquedas/<fecha_hora>_<nombre>/
    ├── resultados.csv     todos los encontrados, también los rechazados
    ├── resultados.json    los mismos datos completos
    ├── resumen.md         totales por fuente y por año
    └── pdf_pendientes.md  relevantes sin PDF (solo si falta alguno)
```

- Solo los artículos **relevantes** tienen carpeta. Los rechazados quedan en `resultados.csv` con el motivo del LLM.
- `resultados.csv` (separado por `;`, se abre en Excel): fuente, también en, id, título, autores, año, DOI, URL, relevante (`si`, `no`, `sin evaluar`), motivo, PDF, origen del PDF y carpeta.
- Un artículo encontrado en varias fuentes (mismo DOI o título) se evalúa una vez: se guarda en la carpeta de la primera y se anotan las demás en `tambien_en`. El título se compara sin mayúsculas, espacios ni puntuación; `&` y `and` no se igualan. Los repetidos dentro de una misma fuente también se unen, pero no se cuentan.
- "Sin evaluar" significa que el LLM falló (por ejemplo, LM Studio apagado).
- `no (filtro)` son los descartados por `--require` sin pasar por el LLM. No se envían a Zotero.
- Ante un corte de red o un error 5xx, las peticiones se reintentan con esperas de 5, 15, 30 y 60 s.
- Si una fuente falla a mitad de la búsqueda, se conserva lo obtenido y el resumen la marca como `parcial`.
- Springer y Science Direct buscan en el texto completo y devuelven mucho ruido: conviene usar `--require`. Referencia: en la búsqueda del tema MoE, solo 7 y 8 de los primeros 50 mencionaban MoE en título o abstract.
- Los artículos que no son de arXiv usan el id `<fuente>_<doi>`.

Solo arXiv publica el código LaTeX, así que solo arXiv genera chunks. De las demás fuentes se guardan metadatos, abstract y, si se consigue, el PDF.

## PDF

Solo se guarda un fichero si es de verdad un PDF (empieza por `%PDF`). Tras la evaluación, `pdfs.py` busca el de cada relevante que no lo tenga, en este orden:

| Vía | Cuándo funciona | `origen_pdf` |
|---|---|---|
| Carpeta del artículo | Ya hay un `document.pdf`, por ejemplo puesto a mano | `manual` |
| [API de Elsevier](https://dev.elsevier.com) | DOI `10.1016/…` con derecho a PDF (acceso abierto o suscripción). Si solo entrega la primera página, se descarta | `Elsevier API` |
| [PMC, datos abiertos](https://pmc-oa-opendata.s3.amazonaws.com) | Artículo de acceso abierto depositado en PMC | `PMC (acceso abierto)` |
| arXiv | Preprint con el mismo título (o muy parecido) y algún autor en común | `preprint arXiv` |
| Repositorios que indique [OpenAlex](https://openalex.org) | Copia en arXiv o Research Square | `preprint …` |

- No se descarga de las webs de las editoriales ni se saltan comprobaciones anti-bots.
- Un **preprint puede diferir de la versión publicada**: se marca en `origen_pdf`, en `metadata.json` y en el nombre del adjunto en Zotero.
- Los que queden sin PDF se listan en `pdf_pendientes.md` con su enlace y su carpeta. Descarga cada uno con tu acceso, guárdalo como `document.pdf` en esa carpeta y ejecuta `python pdfs.py <carpeta de la búsqueda> --zotero`.
- Elsevier limita su contenido a investigación no comercial y no permite compartirlo ([condiciones](https://www.elsevier.com/about/policies-and-standards/text-and-data-mining/license)).

## Zotero

Necesita [Zotero 10 o posterior](https://www.zotero.org/download/), abierto, con **Ajustes → Avanzadas → Permitir que otras aplicaciones de este equipo se comuniquen con Zotero**. Usa la [API local](https://www.zotero.org/support/dev/web_api/v3/local_api): no hace falta cuenta ni clave de zotero.org.

La primera vez Zotero muestra un diálogo de permiso: elige **Permitir siempre** (Always Allow). La clave local se guarda en `.zotero_key.json` (ignorado por git) en la carpeta del proyecto.

```
protoV3
└── <nombre>
    ├── arXiv
    ├── Science Direct
    ├── IEEE
    ├── Springer
    └── Rechazados
```

Las búsquedas con el mismo nombre comparten carpetas, aunque sean de días o fuentes distintos; la fecha queda en la nota de cada artículo.

Cada artículo lleva etiquetas (`protoV3`, `protoV3:relevante` o `protoV3:rechazado`, `fuente:<fuente>`), una nota con el motivo del LLM y su PDF si se consiguió. Solo se adjuntan PDF válidos; si el adjunto que ya había no lo es, se sustituye. Si un artículo ya está en la biblioteca no se duplica: se añade a las colecciones nuevas. Los artículos sin evaluar no se envían. Si Zotero está cerrado, la búsqueda se guarda igual y puedes enviarla después con `python zotero_local.py <carpeta>`.

## Claves de API

arXiv no necesita clave. Las otras tres sí. Se leen de variables de entorno o de un fichero `.env` en la carpeta del proyecto, la actual o la del script (ya está en `.gitignore`; no lo subas):

```
ELSEVIER_API_KEY=...
IEEE_API_KEY=...
SPRINGER_API_KEY=...
ELSEVIER_INSTTOKEN=...   # opcional, solo con acceso institucional
```

Si falta una clave, esa fuente se omite con un aviso y las demás siguen.

| Fuente | Cómo conseguir la clave | Notas |
|---|---|---|
| Science Direct | Cuenta en [dev.elsevier.com](https://dev.elsevier.com), "I want an API Key" y "Create API key" | La búsqueda no devuelve abstract: se pide aparte por DOI. Sin acceso institucional puede fallar. El token institucional lo da la biblioteca de tu universidad. |
| IEEE Xplore | Registro en [developer.ieee.org](https://developer.ieee.org), luego formulario de solicitud de clave; IEEE la revisa y la asigna | Gratis. Solo metadatos y abstract; el texto completo exige suscripción. |
| Springer Nature | Cuenta en [dev.springernature.com](https://dev.springernature.com), completar los pasos de activación y copiar la clave en API Management | Plan básico gratuito: 500 peticiones al día, 100 por minuto, 25 registros por petición. |

## Pruebas

```powershell
python -m unittest discover -s tests -v
```

Usan respuestas simuladas: no necesitan red, claves, LM Studio ni Zotero.

## Ficheros

| Fichero | Qué hace |
|---|---|
| `busqueda.json` | Parámetros de la búsqueda |
| `protoV3.py` | Búsqueda, filtro LLM, descarga y chunking |
| `resultados.py` | Registro por artículo, `resultados.csv`/`.json` y `resumen.md` |
| `zotero_local.py` | Envío a Zotero por su API local |
| `registro.py` | Registro SQLite de artículos ya revisados |
| `pdfs.py` | Busca por vías permitidas los PDF que falten |

## Configuración

En `protoV3.py`:

| Qué | Dónde | Descripción |
|---|---|---|
| Servidor y modelo | `provider`, `model` | LM Studio en `localhost:1234`, `nvidia/nemotron-3-nano-4b` |
| Criterio de relevancia | `RESEARCH_CONTEXT` | Texto que el LLM usa para decidir si un artículo es relevante |
| Búsqueda | línea de comandos | `--sources`, `--keywords`, `--max-results` (ver Uso) |
| Tamaño máximo de chunk | `MAX_CHUNK_CHARS` | `4000` caracteres |

## Licencia

PolyForm Noncommercial. Ver [LICENSE](LICENSE).
