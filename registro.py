"""Registro de artículos ya revisados, para repartir una búsqueda en varias sesiones.

Base SQLite en <salida>/registro.sqlite. Cada escritura se confirma al momento, así
que interrumpir una ejecución no pierde lo hecho. Guarda:
  - cada artículo visto (se reconoce por DOI o por título) y su abstract;
  - el veredicto del LLM para cada combinación de criterio de relevancia y modelo;
  - dónde se descargó, si era relevante.
"""
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    uid INTEGER PRIMARY KEY, source TEXT, source_id TEXT, doi TEXT, title TEXT,
    abstract TEXT, folder TEXT, pdf_path TEXT, first_seen TEXT);
CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, uid INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS verdicts (
    uid INTEGER NOT NULL, context TEXT NOT NULL, model TEXT NOT NULL,
    relevant INTEGER NOT NULL, reason TEXT, date TEXT,
    PRIMARY KEY (uid, context, model));
"""


def aliases(doi, title):
    """Claves por las que dos apariciones son el mismo artículo."""
    keys = []
    if doi:
        keys.append("doi:" + doi.lower())
    normalized = re.sub(r"[^a-z0-9]+", "", (title or "").lower())
    if normalized:
        keys.append("title:" + normalized)
    return keys


def context_hash(text):
    """Huella del criterio de relevancia; ignora diferencias de espacios y saltos."""
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


class Registry:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---------------------------------------------------------------- artículos
    def find(self, doi, title):
        for alias in aliases(doi, title):
            row = self.db.execute(
                "SELECT uid FROM aliases WHERE alias = ?", (alias,)).fetchone()
            if row:
                return row[0]
        return None

    def add(self, doi=None, title="", source="", source_id="", abstract=""):
        """Registra el artículo si no estaba y completa lo que falte. Devuelve su uid."""
        uid = self.find(doi, title)
        if uid is None:
            uid = self.db.execute(
                "INSERT INTO articles (source, source_id, doi, title, abstract, first_seen)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (source, source_id, doi, title, abstract or "", _now())).lastrowid
        else:
            self.db.execute(
                "UPDATE articles SET"
                " doi = COALESCE(NULLIF(doi, ''), ?),"
                " abstract = COALESCE(NULLIF(abstract, ''), ?) WHERE uid = ?",
                (doi, abstract or "", uid))
        for alias in aliases(doi, title):
            self.db.execute("INSERT OR IGNORE INTO aliases VALUES (?, ?)", (alias, uid))
        return uid

    def abstract(self, doi):
        """Abstract guardado para ese DOI, o cadena vacía."""
        if not doi:
            return ""
        uid = self.find(doi, "")
        if uid is None:
            return ""
        row = self.db.execute("SELECT abstract FROM articles WHERE uid = ?", (uid,)).fetchone()
        return (row and row[0]) or ""

    # ---------------------------------------------------------------- veredictos
    def verdict(self, uid, context, model):
        """(relevante, motivo, fecha) ya guardado para ese criterio y modelo, o None."""
        row = self.db.execute(
            "SELECT relevant, reason, date FROM verdicts"
            " WHERE uid = ? AND context = ? AND model = ?", (uid, context, model)).fetchone()
        return (bool(row[0]), row[1] or "", row[2]) if row else None

    def save_verdict(self, uid, context, model, relevant, reason, replace=True):
        action = "REPLACE" if replace else "IGNORE"
        cursor = self.db.execute(
            f"INSERT OR {action} INTO verdicts VALUES (?, ?, ?, ?, ?, ?)",
            (uid, context, model, int(relevant), reason, _now()))
        return cursor.rowcount

    # ------------------------------------------------------------------ ficheros
    def save_files(self, uid, folder, pdf_path):
        self.db.execute("UPDATE articles SET folder = ?, pdf_path = ? WHERE uid = ?",
                        (folder, pdf_path, uid))

    def files(self, uid):
        row = self.db.execute(
            "SELECT folder, pdf_path FROM articles WHERE uid = ?", (uid,)).fetchone()
        return (row[0], row[1]) if row else (None, None)

    # --------------------------------------------------------------- importación
    def import_runs(self, runs_dir, base_dir, default_model):
        """Recupera abstracts y veredictos de búsquedas guardadas. No pisa nada.

        Las búsquedas antiguas no guardaban la huella del criterio: se usa la del
        fichero de contexto solo si no se ha modificado después de la búsqueda.
        Devuelve el número de veredictos añadidos.
        """
        if not os.path.isdir(runs_dir):
            return 0
        added = 0
        for name in sorted(os.listdir(runs_dir)):
            path = os.path.join(runs_dir, name, "resultados.json")
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            info = data.get("info", {})
            context = info.get("context_hash") or _legacy_context(info, name, base_dir)
            model = info.get("model") or default_model
            self.db.execute("BEGIN")
            for r in data.get("records", []):
                uid = self.add(doi=r.get("doi"), title=r.get("title", ""),
                               source=r.get("source", ""), source_id=r.get("id", ""),
                               abstract=r.get("abstract", ""))
                if context and r.get("relevant") is not None and not r.get("filtered"):
                    added += self.save_verdict(uid, context, model, r["relevant"],
                                               r.get("reason", ""), replace=False)
                    if r.get("folder") and not self.files(uid)[0]:
                        self.save_files(uid, r["folder"], r.get("pdf_path"))
            self.db.execute("COMMIT")
        return added


def _legacy_context(info, run_name, base_dir):
    context_file = info.get("context_file")
    if not context_file:
        return None
    path = os.path.join(base_dir, context_file)
    try:
        started = datetime.strptime(run_name[:17], "%Y-%m-%d_%H%M%S")
        if datetime.fromtimestamp(os.path.getmtime(path)) > started:
            return None
        with open(path, encoding="utf-8") as f:
            return context_hash(f.read())
    except (OSError, ValueError):
        return None
