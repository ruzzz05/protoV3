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
python protoV3.py                        # flujo completo: búsqueda, filtro LLM, descarga, chunking
python protoV3.py --rechunk [directorio] # regenera chunks_v3.json sin LLM ni descargas (por defecto ./arxiv_output1)
```

Salida en `./arxiv_output1/<id>/`: `metadata.json`, `document.pdf`, `source.tar.gz`, `chunks_v3.json`. Log en `process_rag_v3.log`.

## Configuración

Todo está en `protoV3.py`:

| Qué | Dónde | Descripción |
|---|---|---|
| Servidor y modelo | `provider`, `model` | LM Studio en `localhost:1234`, `nvidia/nemotron-3-nano-4b` |
| Criterio de relevancia | `RESEARCH_CONTEXT` | Texto que el LLM usa para decidir si un artículo es relevante |
| Búsqueda | `main()` | `selected_category`, `keywords`, `search_field`, `max_results` |
| Tamaño máximo de chunk | `MAX_CHUNK_CHARS` | `4000` caracteres |

## Licencia

PolyForm Noncommercial. Ver [LICENSE](LICENSE).
