# protoV3 — búsqueda, descarga y chunking de artículos arXiv

`protoV3.py` busca artículos en arXiv, usa un LLM local (LM Studio) para decidir cuáles son relevantes para un tema, descarga su PDF y su código fuente LaTeX, y trocea el LaTeX en chunks semánticos listos para RAG (`chunks_v3.json`).

Es un módulo independiente: no necesita protoRag. Su salida (`arxiv_output1/`) es la entrada de [protoRag](https://github.com/ruzzz05/protoRag).

## Requisitos

- Python 3.11 o superior (probado con 3.13).
- LM Studio con el modelo `nvidia/nemotron-3-nano-4b` cargado y el servidor en `http://localhost:1234`.
- Conexión a internet (arXiv).

## Instalación

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```powershell
python protoV3.py                                  # arXiv con las palabras clave por defecto
python protoV3.py --sources all --keywords "fine-tuning" "large language models" "mixture of experts" --context-file contextos/moe-peft.txt
python protoV3.py --sources arxiv,ieee --keywords "mixture of experts" --max-results 50
python protoV3.py --rechunk [directorio]           # regenera chunks_v3.json sin LLM ni descargas (por defecto ./arxiv_output1)
```

| Argumento | Descripción |
|---|---|
| `--sources` | `arxiv`, `sciencedirect`, `ieee`, `springer`, varias separadas por coma, o `all`. Por defecto `arxiv`. |
| `--keywords` | Palabras clave o frases; todas deben aparecer (AND). En inglés. |
| `--max-results` | Máximo de resultados por fuente. Por defecto 100. |
| `--context`, `--context-file` | Criterio de relevancia para el LLM. Si no se da, se usa `RESEARCH_CONTEXT` del código (hay que cambiarlo para cada tema). En `contextos/` hay ejemplos, como `moe-peft.txt` (ajuste fino de LLMs MoE). |

Salida en `./arxiv_output1/<id>/`: `metadata.json` (con el campo `source`), `document.pdf` si hay PDF abierto, y para arXiv también `source.tar.gz` y `chunks_v3.json`. Log en `process_rag_v3.log`. Los artículos que no son de arXiv se guardan con id `<fuente>_<doi>`.

Solo arXiv publica el código LaTeX, así que solo arXiv genera chunks. De las demás fuentes se guardan metadatos y abstract, y el PDF solo si la fuente da una URL de acceso abierto.

## Claves de API

arXiv no necesita clave. Las otras tres sí. Se leen de variables de entorno o de un fichero `.env` en la carpeta desde la que ejecutas (ya está en `.gitignore`; no lo subas):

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

Usan respuestas simuladas: no necesitan red ni claves.

## Configuración

Todo está en `protoV3.py`:

| Qué | Dónde | Descripción |
|---|---|---|
| Servidor y modelo | `provider`, `model` | LM Studio en `localhost:1234`, `nvidia/nemotron-3-nano-4b` |
| Criterio de relevancia | `RESEARCH_CONTEXT` | Texto que el LLM usa para decidir si un artículo es relevante |
| Búsqueda | línea de comandos | `--sources`, `--keywords`, `--max-results` (ver Uso) |
| Tamaño máximo de chunk | `MAX_CHUNK_CHARS` | `4000` caracteres |

## Licencia

PolyForm Noncommercial. Ver [LICENSE](LICENSE).
