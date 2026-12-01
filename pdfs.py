"""Consigue el PDF de los artículos relevantes que no lo tienen, solo por vías permitidas.

Orden de intento:
  1. Un PDF que ya esté en la carpeta del artículo (también uno puesto a mano).
  2. API de Elsevier. Solo se acepta si entrega el artículo entero: sin permiso
     devuelve la primera página, y se descarta.
  3. PMC, datos de acceso abierto (https://pmc-oa-opendata.s3.amazonaws.com).
  4. Preprint en arXiv con el mismo título y algún autor en común.
  5. Repositorios abiertos que indique OpenAlex (arXiv, Research Square).

No se descarga de las webs de las editoriales ni se saltan comprobaciones anti-bots.
Los que queden sin PDF se listan en <búsqueda>/pdf_pendientes.md: basta guardar cada
uno como document.pdf en la carpeta indicada y volver a ejecutar.

Uso para una búsqueda ya hecha:
    python pdfs.py <carpeta de la búsqueda> [--zotero]
"""
import json
import logging
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import resultados

logger = logging.getLogger(__name__)

PENDING_FILE = "pdf_pendientes.md"
USER_AGENT = "protoV3/1.0 (script de busqueda academica)"
TIMEOUT = 90
MAX_BYTES = 60 * 1024 * 1024
# Segundos mínimos entre dos peticiones al mismo servidor (arXiv pide 3).
PAUSES = {"export.arxiv.org": 3.0, "arxiv.org": 3.0}
DEFAULT_PAUSE = 0.5
# Únicos servidores de los que se descargan ficheros sugeridos por terceros.
OPEN_HOSTS = {
    "arxiv.org": "preprint arXiv",
    "export.arxiv.org": "preprint arXiv",
    "www.researchsquare.com": "preprint Research Square",
    "assets.researchsquare.com": "preprint Research Square",
    "assets-eu.researchsquare.com": "preprint Research Square",
}
PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
ATOM = "{http://www.w3.org/2005/Atom}"
SIMILAR_TITLE = 0.85  # fracción de palabras comunes para dar dos títulos por iguales


def is_pdf(path):
    """True si el fichero existe y empieza como un PDF."""
    if not path:
        return False
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


# ------------------------------------------------------------------------- red
class SafeRedirect(urllib.request.HTTPRedirectHandler):
    """No reenvía las claves de API si una redirección cambia de servidor."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(
                req.full_url).netloc:
            for name in list(new.headers):
                if name.lower().startswith("x-els"):
                    del new.headers[name]
        return new


_OPENER = urllib.request.build_opener(SafeRedirect())
_last_request = {}


def http_get(url, headers=None):
    """Devuelve (estado, cabeceras en minúsculas, cuerpo, URL final). Estado 0 = fallo."""
    host = urllib.parse.urlsplit(url).netloc
    wait = _last_request.get(host, 0) + PAUSES.get(host, DEFAULT_PAUSE) - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with _OPENER.open(request, timeout=TIMEOUT) as resp:
            body = resp.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                return 0, {}, b"", url
            lower = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, lower, body, resp.geturl()
    except urllib.error.HTTPError as e:
        return e.code, {}, b"", url
    except (OSError, ValueError) as e:
        logger.warning(f"[pdf] Fallo de red con {host}: {e}")
        return 0, {}, b"", url
    finally:
        _last_request[host] = time.monotonic()


def _get_json(url):
    status, _, body, _ = http_get(url)
    if status != 200:
        return {}
    try:
        return json.loads(body)
    except ValueError:
        return {}


def _save(body, folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "document.pdf")
    with open(path + ".part", "wb") as f:
        f.write(body)
    os.replace(path + ".part", path)


def _download_open(url, folder):
    """Descarga de un servidor de la lista. Devuelve su etiqueta de origen o None."""
    url = re.sub(r"^http://", "https://", url)
    if urllib.parse.urlsplit(url).netloc not in OPEN_HOSTS:
        return None
    status, _, body, final = http_get(url)
    origin = OPEN_HOSTS.get(urllib.parse.urlsplit(final).netloc)
    if status != 200 or not origin or not body.startswith(b"%PDF-"):
        return None
    _save(body, folder)
    return origin


# --------------------------------------------------------------------- fuentes
def _elsevier(record, folder):
    key = os.environ.get("ELSEVIER_API_KEY")
    doi = record.get("doi") or ""
    if not key or not doi.startswith("10.1016/"):
        return None
    headers = {"X-ELS-APIKey": key, "Accept": "application/pdf"}
    if os.environ.get("ELSEVIER_INSTTOKEN"):
        headers["X-ELS-Insttoken"] = os.environ["ELSEVIER_INSTTOKEN"]
    status, head, body, _ = http_get(
        "https://api.elsevier.com/content/article/doi/" + urllib.parse.quote(doi, safe="/"),
        headers)
    # "WARNING - Response limited to first page...": no es el artículo completo.
    if (status != 200 or head.get("x-els-status", "").upper().startswith("WARNING")
            or not body.startswith(b"%PDF-")):
        return None
    _save(body, folder)
    return "Elsevier API"


def _openalex(record):
    doi = record.get("doi")
    if not doi:
        return []
    work = _get_json("https://api.openalex.org/works/https://doi.org/"
                     + urllib.parse.quote(doi, safe="/"))
    return work.get("locations") or []


def _pmcid(record):
    doi = (record.get("doi") or "").lower()
    if not doi:
        return None
    query = urllib.parse.urlencode({"query": f'DOI:"{doi}"', "format": "json"})
    data = _get_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + query)
    for result in (data.get("resultList") or {}).get("result") or []:
        if result.get("pmcid") and str(result.get("doi", "")).lower() == doi:
            return result["pmcid"]
    return None


def _pmc(record, folder, locations):
    pmcid = _pmcid(record)
    if not pmcid:
        found = re.search(r"PMC\d+", " ".join(
            str(l.get(k)) for l in locations for k in ("pdf_url", "landing_page_url")
            if "ncbi.nlm.nih.gov" in str(l.get(k))))
        pmcid = found.group(0) if found else None
    if not pmcid:
        return None
    query = urllib.parse.urlencode({"list-type": 2, "prefix": pmcid + "."})
    status, _, listing, _ = http_get(f"{PMC_BUCKET}?{query}")
    if status != 200:
        return None
    versions = re.findall(rf"<Key>({pmcid}\.(\d+)/{pmcid}\.\2\.pdf)</Key>",
                          listing.decode("utf-8", "replace"))
    if not versions:
        return None
    key = max(versions, key=lambda v: int(v[1]))[0]
    status, _, body, _ = http_get(PMC_BUCKET + key)
    if status != 200 or not body.startswith(b"%PDF-"):
        return None
    _save(body, folder)
    return "PMC (acceso abierto)"


def _words(text):
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain.lower().replace("&", " and "))


def _surnames(authors):
    names = []
    for author in authors or []:
        if "," in author:                       # "Apellidos, Nombre"
            names += _words(author.split(",", 1)[0])
        else:                                   # "Nombre Apellido"
            names += _words(author)[-1:]
    return [n for n in names if len(n) > 1]


def _same_work(record, title, authors):
    mine, other = _words(record["title"]), _words(title)
    if not mine or not other:
        return False
    exact = "".join(mine) == "".join(other)
    similar = len(set(mine) & set(other)) / len(set(mine) | set(other)) >= SIMILAR_TITLE
    surnames = set(_surnames(record.get("authors")))
    if not surnames:
        return exact
    tokens = {w for a in authors for w in _words(a)}
    return (exact or similar) and bool(surnames & tokens)


def _arxiv_queries(record):
    words = _words(record["title"])
    yield f'ti:"{" ".join(words)}"'
    # Por si el preprint cambió algo el título: autor y las palabras más largas.
    surnames = _surnames(record.get("authors"))
    long_words = sorted(set(words), key=lambda w: (-len(w), w))[:3]
    if surnames and long_words:
        yield " AND ".join([f"au:{surnames[0]}"] + [f"ti:{w}" for w in long_words])


def _arxiv(record, folder):
    for query in _arxiv_queries(record):
        params = urllib.parse.urlencode({"search_query": query, "max_results": 5})
        status, _, body, _ = http_get("https://export.arxiv.org/api/query?" + params)
        if status != 200:
            continue
        try:
            entries = ET.fromstring(body).findall(ATOM + "entry")
        except ET.ParseError:
            continue
        for entry in entries:
            authors = [a.findtext(ATOM + "name", "") for a in entry.findall(ATOM + "author")]
            if _same_work(record, entry.findtext(ATOM + "title", ""), authors):
                ident = entry.findtext(ATOM + "id", "").split("/abs/")[-1]
                if ident and _download_open(f"https://arxiv.org/pdf/{ident}", folder):
                    return "preprint arXiv"
    return None


def obtain(record, folder):
    """Intenta guardar <folder>/document.pdf. Devuelve el origen o None."""
    locations = None

    def openalex():
        nonlocal locations
        if locations is None:
            locations = _openalex(record)
        return locations

    def repositories():
        for location in openalex():
            origin = location.get("pdf_url") and _download_open(location["pdf_url"], folder)
            if origin:
                return origin
        return None

    providers = (
        lambda: _elsevier(record, folder),
        lambda: _pmc(record, folder, openalex()),
        lambda: _arxiv(record, folder),
        repositories,
    )
    for provider in providers:
        try:
            origin = provider()
        except Exception as e:  # una fuente que falla no impide probar las demás
            logger.warning(f"[pdf] {record['id']}: {type(e).__name__}: {e}")
            continue
        if origin:
            return origin
    return None


# ------------------------------------------------------------------ búsqueda
def _folder_for(record, output_dir):
    return record.get("folder") or os.path.join(
        output_dir, record["source"], record["id"].replace("/", "_"))


def _metadata(folder):
    try:
        with open(os.path.join(folder, "metadata.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _update_metadata(folder, path, origin):
    data = _metadata(folder)
    if data is None:
        return
    data["local_pdf"] = os.path.relpath(path, resultados.project_dir()) if path else None
    data["pdf_origin"] = origin
    with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_pending(run_dir, pending):
    path = os.path.join(run_dir, PENDING_FILE)
    if not pending:
        if os.path.exists(path):
            os.remove(path)
        return
    lines = [
        "# Relevantes sin PDF",
        "",
        "Para añadir uno: descárgalo con tu acceso, guárdalo como `document.pdf` en su "
        "carpeta y ejecuta `python pdfs.py \"<carpeta de la búsqueda>\" --zotero`.",
        "",
    ]
    for record in pending:
        link = (f"https://doi.org/{record['doi']}" if record.get("doi")
                else record.get("url") or "sin enlace")
        lines += [f"- {record['title']}", f"  - Fuente: "
                  f"{resultados.source_label(record['source'])}", f"  - Enlace: {link}",
                  f"  - Carpeta: `{record['folder']}`"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def complete(records, run_dir, output_dir, status=None):
    """Completa el PDF de los relevantes y actualiza sus registros. Devuelve un recuento."""
    relevant = [r for r in records if r["relevant"] is True]
    counts = {"relevantes": len(relevant), "ya_estaban": 0, "obtenidos": 0, "sin_pdf": 0}
    pending = []
    for number, record in enumerate(relevant, start=1):
        folder = os.path.abspath(_folder_for(record, output_dir))
        record["folder"] = folder
        if is_pdf(record.get("pdf_path")):
            if not record.get("pdf_origin"):
                record["pdf_origin"] = (_metadata(folder) or {}).get("pdf_origin")
            counts["ya_estaban"] += 1
            continue
        if status:
            status(f"        PDF {number}/{len(relevant)}...")
        path = os.path.join(folder, "document.pdf")
        if is_pdf(path):
            origin = (_metadata(folder) or {}).get("pdf_origin") or "manual"
        else:
            origin = obtain(record, folder)
        if origin:
            record.update(pdf_path=path, pdf_origin=origin)
            counts["obtenidos"] += 1
            logger.info(f"[pdf] {record['id']}: {origin}")
        else:
            os.makedirs(folder, exist_ok=True)
            record.update(pdf_path=None, pdf_origin=None)
            counts["sin_pdf"] += 1
            pending.append(record)
            logger.info(f"[pdf] {record['id']}: sin PDF por vías permitidas")
        _update_metadata(folder, record["pdf_path"], record["pdf_origin"])
    _write_pending(run_dir, pending)
    return counts


def main(argv):
    arguments = [a for a in argv if a != "--zotero"]
    if len(arguments) != 1:
        raise SystemExit("Uso: python pdfs.py <carpeta de la búsqueda> [--zotero]")
    import protoV3      # aquí para no importar en círculo
    import registro
    import zotero_local

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in protoV3.NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    protoV3.load_env()
    run_dir = os.path.abspath(arguments[0])
    output_dir = os.path.dirname(os.path.dirname(run_dir))
    info, records = resultados.load_run(run_dir)
    counts = complete(records, run_dir, output_dir)
    resultados.save_run(run_dir, info, records)
    registry = registro.Registry(os.path.join(output_dir, "registro.sqlite"))
    try:
        for r in records:
            if r["relevant"] is True:
                uid = r.get("uid") or registry.find(r.get("doi"), r["title"])
                if uid:
                    registry.save_files(uid, r["folder"], r["pdf_path"])
    finally:
        registry.close()
    print(f"Relevantes: {counts['relevantes']}. Ya tenían PDF: {counts['ya_estaban']}. "
          f"Obtenidos ahora: {counts['obtenidos']}. Sin PDF: {counts['sin_pdf']}.")
    if counts["sin_pdf"]:
        print(f"Lista de pendientes: {os.path.join(run_dir, PENDING_FILE)}")
    if "--zotero" in argv:
        try:
            zotero_local.export_run(run_dir)
        except zotero_local.ZoteroError as e:
            raise SystemExit(f"[zotero] {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
