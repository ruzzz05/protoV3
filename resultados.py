"""Resultados de una búsqueda: registro por artículo, CSV, JSON y resumen por fuente.

Cada búsqueda tiene su carpeta en <salida>/busquedas/<fecha>_<nombre>/ con:
  resultados.csv   todos los artículos encontrados, también los rechazados
  resultados.json  los mismos datos completos (lo usa zotero_local.py)
  resumen.md       totales por fuente y por año
"""
import csv
import json
import os
import re
from datetime import datetime

SOURCE_LABELS = {
    "arxiv": "arXiv",
    "sciencedirect": "Science Direct",
    "ieee": "IEEE",
    "springer": "Springer",
}

CSV_COLUMNS = [
    "fuente", "tambien_en", "id", "titulo", "autores", "año", "doi", "url",
    "relevante", "motivo", "pdf", "origen_pdf", "carpeta", "revisado_antes",
]


def project_dir():
    """Carpeta de .env, outputs y la clave de Zotero.

    Dentro de un proyecto con submódulos (la carpeta superior tiene .gitmodules)
    es esa carpeta superior; si no, la carpeta de estos scripts. Así da igual
    desde dónde se ejecute.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    return parent if os.path.isfile(os.path.join(parent, ".gitmodules")) else here


def source_label(source):
    return SOURCE_LABELS.get(source, source)


def new_record(paper):
    """Datos de un artículo antes de evaluarlo."""
    source = getattr(paper, "source", "arxiv")
    published = paper.published
    categories = list(paper.categories or [])
    return {
        "id": paper.get_short_id(),
        "source": source,
        "found_in": list(getattr(paper, "found_in", None) or [source]),
        "title": " ".join((paper.title or "").split()),
        "authors": [a.name for a in paper.authors],
        "year": published.year if published else None,
        "date": published.strftime("%Y-%m-%d") if published else None,
        "doi": paper.doi or None,
        "url": paper.entry_id or None,
        # En arXiv las categorías son áreas (cs.LG); en el resto, la publicación.
        "venue": categories[0] if source != "arxiv" and categories else None,
        "abstract": " ".join((paper.summary or "").split()),
        "relevant": None,
        "filtered": False,   # descartado por --require sin pasar por el LLM
        "reviewed": None,    # fecha del veredicto si viene de una sesión anterior
        "uid": None,         # identificador en el registro
        "reason": "",
        "pdf_path": None,
        "pdf_origin": None,  # vía por la que se consiguió, si no fue la propia fuente
        "folder": None,
    }


def make_run_dir(base_dir, name, now=None):
    """Crea y devuelve <base_dir>/busquedas/<fecha_hora>_<nombre>/."""
    now = now or datetime.now()
    slug = re.sub(r"[^\w-]+", "-", name.lower()).strip("-")[:60] or "busqueda"
    run_dir = os.path.join(base_dir, "busquedas", f"{now:%Y-%m-%d_%H%M%S}_{slug}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _relevance_text(value):
    return {True: "si", False: "no", None: "sin evaluar"}[value]


def _csv_row(r):
    return {
        "fuente": source_label(r["source"]),
        "tambien_en": ", ".join(source_label(s) for s in r["found_in"] if s != r["source"]),
        "id": r["id"],
        "titulo": r["title"],
        "autores": "; ".join(r["authors"]),
        "año": r["year"] or "",
        "doi": r["doi"] or "",
        "url": r["url"] or "",
        "relevante": "no (filtro)" if r.get("filtered") else _relevance_text(r["relevant"]),
        "motivo": r["reason"],
        "pdf": "si" if r["pdf_path"] else "no",
        "origen_pdf": r.get("pdf_origin") or "",
        "carpeta": r["folder"] or "",
        "revisado_antes": r.get("reviewed") or "",
    }


def source_stats(records, sources):
    """Totales por fuente. Un artículo repetido cuenta en cada fuente donde apareció."""
    stats = {}
    for source in sources:
        found = [r for r in records if source in r["found_in"]]
        stats[source] = {
            "encontrados": len(found),
            "repetidos": sum(1 for r in found if len(r["found_in"]) > 1),
            "relevantes": sum(1 for r in found if r["relevant"] is True),
            "rechazados": sum(1 for r in found
                              if r["relevant"] is False and not r.get("filtered")),
            "sin_termino": sum(1 for r in found if r.get("filtered")),
            "sin_evaluar": sum(1 for r in found if r["relevant"] is None),
            "con_pdf": sum(1 for r in found if r["pdf_path"]),
        }
    return stats


def summary_markdown(info, records):
    sources = info["sources"]
    status = info.get("status", {})
    stats = source_stats(records, sources)
    lines = [
        f"# Búsqueda: {info['name']}",
        "",
        f"- Fecha: {info['date']}",
        f"- Palabras clave: {', '.join(info['keywords'])}",
        f"- Máximo por fuente: {info.get('max_results', '')}",
    ]
    require = info.get("require")
    if info.get("context_file"):
        lines.append(f"- Criterio de relevancia: `{info['context_file']}`")
    if require:
        lines.append(f"- Filtro previo (título o abstract): {', '.join(require)}")
    extra = " Sin término |" if require else ""
    if info.get("queries"):
        lines += ["", "## Consultas enviadas", ""]
        for source in sources:
            lines += [f"{source_label(source)}:", "", "```",
                      info["queries"].get(source, ""), "```", ""]
        lines.pop()
    lines += [
        "",
        "## Por fuente",
        "",
        "| Fuente | Encontrados | En varias fuentes |" + extra
        + " Relevantes | Rechazados | Sin evaluar | Con PDF | Estado |",
        "|" + "---|" * (9 if require else 8),
    ]
    for source in sources:
        s = stats[source]
        filtered_cell = f" {s['sin_termino']} |" if require else ""
        lines.append(
            f"| {source_label(source)} | {s['encontrados']} | {s['repetidos']} |{filtered_cell} "
            f"{s['relevantes']} | {s['rechazados']} | {s['sin_evaluar']} | {s['con_pdf']} | "
            f"{status.get(source, 'ok')} |"
        )
    count = lambda value: sum(1 for r in records
                              if r["relevant"] is value and not r.get("filtered"))
    filtered = sum(1 for r in records if r.get("filtered"))
    reviewed = sum(1 for r in records if r.get("reviewed"))
    lines += [
        "",
        f"**Total sin repetidos: {len(records)}**. Relevantes: {count(True)}. "
        f"Rechazados por el LLM: {count(False)}. Sin evaluar: {count(None)}."
        + (f" Descartados por el filtro previo: {filtered}." if require else "")
        + (f" Ya revisados en sesiones anteriores: {reviewed}." if reviewed else ""),
        "",
        "## Por año",
        "",
        "| Año | " + " | ".join(source_label(s) for s in sources) + " | Total sin repetidos |",
        "|" + "---|" * (len(sources) + 2),
    ]
    years = sorted({r["year"] for r in records}, key=lambda y: (y is None, -(y or 0)))
    for year in years:
        same = [r for r in records if r["year"] == year]
        per_source = [str(sum(1 for r in same if s in r["found_in"])) for s in sources]
        lines.append(f"| {year or 'sin año'} | " + " | ".join(per_source) + f" | {len(same)} |")
    return "\n".join(lines) + "\n"


def save_run(run_dir, info, records):
    """Escribe resultados.csv, resultados.json y resumen.md. Devuelve el resumen."""
    with open(os.path.join(run_dir, "resultados.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        # ';' y BOM para que Excel en español lo abra en columnas y con acentos.
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(_csv_row(r) for r in records)
    with open(os.path.join(run_dir, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump({"info": info, "records": records}, f, ensure_ascii=False, indent=2)
    summary = summary_markdown(info, records)
    with open(os.path.join(run_dir, "resumen.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    return summary


def load_run(run_dir):
    with open(os.path.join(run_dir, "resultados.json"), encoding="utf-8") as f:
        data = json.load(f)
    return data["info"], data["records"]
