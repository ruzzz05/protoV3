# protoV3 — búsqueda y descarga de artículos arXiv

`protoV3.py` busca artículos en arXiv, usa un LLM local (LM Studio) para decidir cuáles son relevantes para un tema, y descarga su PDF y su código fuente LaTeX.

Hay dos versiones:

| Versión | Carpeta | Qué hace de más |
|---|---|---|
| Sin chunking | `sin_chunking/` | Nada. Solo busca, filtra con LLM, descarga y guarda `metadata.json`. |
| Con chunking | `con_chunking/` | Además trocea el LaTeX en chunks semánticos (`chunks_v3.json`) listos para RAG. |

## Contenido

```
protoV3/
├── README.md
├── sin_chunking/
│   ├── protoV3.py
│   └── requirements.txt
└── con_chunking/
    ├── protoV3.py
    └── requirements.txt
```

## 1. Requisitos

- Windows 10/11.
- Python 3.11 o superior (probado con 3.13).
- LM Studio (https://lmstudio.ai).
- Conexión a internet (búsqueda y descargas van a arxiv.org).

## 2. Configurar LM Studio

Se necesita el modelo **`nvidia/nemotron-3-nano-4b`**, cuantización Q4_K_M (unos 2.7 GB).

1. En LM Studio, pestaña **Discover**, busca `NVIDIA-Nemotron-3-Nano-4B-GGUF` y descarga `lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF` con cuantización **Q4_K_M**.
2. Ve a la pestaña **Developer** (o **Local Server**), selecciona el modelo y cárgalo.
3. Comprueba que el identificador es `nvidia/nemotron-3-nano-4b` abriendo `http://localhost:1234/v1/models`. Si es otro, cambia la línea del modelo en `protoV3.py`.
4. Arranca el servidor local (puerto **1234**). Debe seguir en marcha mientras se ejecuta el script.

## 3. Instalar dependencias

Elige una versión y entra en su carpeta:

```powershell
cd sin_chunking      # o: cd con_chunking
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell bloquea la activación, usa `.venv\Scripts\activate.bat` desde `cmd`, o ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 4. Configuración

Todo está en `protoV3.py`:

| Qué | Dónde | Descripción |
|---|---|---|
| Servidor LM Studio | `provider = OpenAIProvider(...)` | `base_url="http://localhost:1234/v1"`, `api_key="lm-studio"` |
| Modelo | `model = OpenAIChatModel(...)` | `"nvidia/nemotron-3-nano-4b"` |
| Carpeta de salida | `output_dir` | `./arxiv_output1`, relativa al directorio de ejecución |
| Criterio de relevancia | `RESEARCH_CONTEXT` | Texto que el LLM usa para decidir si un artículo es relevante |
| Categorías | `CATEGORIES` | Mapa nombre → prefijo de categoría arXiv |
| Búsqueda | `main()` | `selected_category`, `keywords`, `search_field`, `max_results` |
| Tamaño máximo de chunk | `MAX_CHUNK_CHARS` (solo `con_chunking`) | `4000` caracteres |

Valores de ejemplo en `main()`:

```python
selected_category = "ALL"
keywords = ["convolutional codes", "erasure"]
search_field = "abs"
max_results = 100
```

Para otro tema, cambia `keywords` y `RESEARCH_CONTEXT`.

## 5. Ejecución

```powershell
python protoV3.py
```

Solo `con_chunking`: regenerar los chunks de artículos ya descargados, sin LLM ni descargas:

```powershell
python protoV3.py --rechunk [directorio]    # por defecto ./arxiv_output1
```

El log se escribe en `process_rag_v3.log` y en consola.

## 6. Flujo interno

1. Construye la consulta de arXiv y obtiene hasta `max_results` artículos.
2. Guarda `output1.csv` con la lista.
3. Por cada artículo (máximo 4 en paralelo), el LLM devuelve `is_relevant` y `reasoning`.
4. Si es relevante: descarga `document.pdf` y `source.tar.gz` y escribe `metadata.json`.
5. Solo `con_chunking`: si hay fuente LaTeX, genera `chunks_v3.json`.

Un artículo no relevante no deja ningún fichero.

## 7. Salida

```
arxiv_output1/
├── output1.csv
└── <arxiv_id>_<version>/        ← p. ej. 2302.08644v1/
    ├── document.pdf
    ├── source.tar.gz
    ├── metadata.json
    └── chunks_v3.json           ← solo con_chunking
```

Campos de `metadata.json`: `arxiv_id`, `version`, `title`, `authors`, `abstract`, `categories`, `published`, `updated`, `abs_url`, `pdf_url`, `doi`, `local_pdf`, `local_source`, `language`, `ingested_at`, `llm_evaluation`.

## 8. Chunking (solo `con_chunking`)

Trocea el LaTeX respetando su estructura:

- Un entorno `\begin{x}...\end{x}` completo es un chunk (teoremas, pruebas, ecuaciones, figuras, tablas, listas, algoritmos).
- Resuelve alias de teoremas (`thm`, `lem`, `defn`...) y su numeración desde el preámbulo.
- Elimina comentarios `%`, expande `\input`/`\include` e incorpora `.bbl`.
- Los chunks de más de `MAX_CHUNK_CHARS` se dividen y llevan `part` (`1/3`, `2/3`...).

Campos de cada chunk: `chunk_id`, `arxiv_id`, `version`, `section`, `subsection`, `section_title`, `section_role`, `type`, `subtype`, `label`, `title`, `numbered`, `labels`, `refs`, `cites`, `proves`, `proved_by`, `text`, `block_index`, `part`.

## 9. Limitaciones

- Si LM Studio no está cargado o el servidor no responde, las evaluaciones fallan.
- Algunos artículos no tienen fuente LaTeX: solo se descarga el PDF y no hay chunks.
- Las descargas no tienen reintentos.

## Licencia

[PolyForm Noncommercial 1.0.0](LICENSE): uso, copia y modificación libres para fines no comerciales. Uso comercial no permitido.
