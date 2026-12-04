"""Envía los resultados de una búsqueda a Zotero mediante su API local (Zotero 10+).

Requisitos: Zotero abierto, con Ajustes → Avanzadas → "Permitir que otras
aplicaciones de este equipo se comuniquen con Zotero". La primera vez Zotero
pide permiso en un diálogo: hay que elegir "Permitir siempre" (Always Allow).

Uso directo (para una búsqueda ya hecha):
    python zotero_local.py outputs/busquedas/<carpeta>

Estructura en Zotero:
    protoV3 / <nombre> / arXiv, Springer, ... y Rechazados

Las búsquedas con el mismo nombre comparten carpetas, aunque sean de días distintos;
la fecha queda en la nota de cada artículo.

Un artículo que ya está en la biblioteca no se duplica: se añade a las colecciones.
Solo se adjuntan ficheros que sean PDF. Si el adjunto que ya había no lo es (por
ejemplo, una página web guardada como PDF), se sustituye su contenido.
Documentación: https://www.zotero.org/support/dev/web_api/v3/local_api
"""
import hashlib
import html
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

import pdfs
import resultados

logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:23119"
LIBRARY = "/api/users/0"          # 0 = el usuario local
ROOT_COLLECTION = "protoV3"
REJECTED_COLLECTION = "Rechazados"
# Clave local concedida por Zotero; no se sube a git.
KEY_FILE = os.path.join(resultados.project_dir(), ".zotero_key.json")
BATCH = 50                        # máximo de objetos por petición de escritura
AUTH_TIMEOUT = 300                # segundos para responder al diálogo de permiso


class ZoteroError(RuntimeError):
    pass


# Sin proxy: Zotero está en localhost.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urllib_transport(method, url, headers, body, timeout):
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _OPENER.open(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()
    except (urllib.error.URLError, OSError) as e:
        raise ZoteroError(
            "No se puede conectar con Zotero. Comprueba que está abierto y con la "
            f"API local activada ({e})") from None


class ZoteroClient:
    def __init__(self, transport=_urllib_transport, key_file=KEY_FILE, base_url=BASE_URL):
        self.transport = transport
        self.key_file = key_file
        self.base_url = base_url
        self.server_id = None
        self.key = None

    # ------------------------------------------------------------------ HTTP
    def _send(self, method, url, headers=None, body=None, timeout=60):
        # Zotero rechaza peticiones con User-Agent de navegador.
        hdrs = {"User-Agent": "protoV3/1.0", "Zotero-API-Version": "3"}
        if self.server_id:
            hdrs["Zotero-Server-ID"] = self.server_id
        hdrs.update(headers or {})
        if url.startswith("/"):
            url = self.base_url + url
        return self.transport(method, url, hdrs, body, timeout)

    def connect(self):
        status, headers, _ = self._send("GET", "/api/", timeout=10)
        if status == 403:
            raise ZoteroError(
                "La API local de Zotero está desactivada: actívala en Ajustes → Avanzadas.")
        if status != 200:
            raise ZoteroError(f"Zotero respondió HTTP {status} en /api/")
        lower = {k.lower(): v for k, v in headers.items()}
        self.server_id = lower.get("zotero-server-id")
        if not self.server_id:
            raise ZoteroError("Esta versión de Zotero no permite escribir: hace falta Zotero 10 o posterior.")
        self.key = self._load_key()

    def _load_key(self):
        try:
            with open(self.key_file, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        return data.get("key") if data.get("server_id") == self.server_id else None

    def authorize(self):
        logger.info("[zotero] Zotero muestra un diálogo de permiso: elige "
                    "«Permitir siempre» (Always Allow).")
        status, _, body = self._send(
            "POST", "/api/local/authorize", {"Content-Type": "application/json"},
            json.dumps({"appName": "protoV3"}).encode("utf-8"), timeout=AUTH_TIMEOUT)
        if status == 403:
            raise ZoteroError("Permiso denegado en Zotero.")
        if status != 200:
            raise ZoteroError(f"Zotero no concedió permiso (HTTP {status}).")
        data = json.loads(body)
        if not data.get("remember"):
            raise ZoteroError(
                "El permiso concedido es de un solo uso. Vuelve a ejecutar y elige "
                "«Permitir siempre» (Always Allow).")
        self.key = data["key"]
        with open(self.key_file, "w", encoding="utf-8") as f:
            json.dump({"server_id": self.server_id, "key": self.key}, f)

    def _write(self, method, path, headers=None, body=None, expected=(200,)):
        if not self.key:
            self.authorize()
        for attempt in (1, 2):
            status, _, data = self._send(
                method, path, {**(headers or {}), "Zotero-API-Key": self.key}, body)
            if status == 401 and attempt == 1:   # clave revocada: pedir otra
                self.authorize()
                continue
            if status not in expected:
                raise ZoteroError(
                    f"Zotero respondió HTTP {status} a {method} {path}: "
                    f"{data[:300].decode('utf-8', 'replace')}")
            return data

    def get_json(self, path):
        status, _, body = self._send("GET", path)
        if status != 200:
            raise ZoteroError(f"Zotero respondió HTTP {status} a GET {path}")
        return json.loads(body)

    # ------------------------------------------------------------ biblioteca
    def create(self, kind, objects):
        """Crea objetos ('items' o 'collections') y devuelve sus claves en orden."""
        keys = []
        for start in range(0, len(objects), BATCH):
            batch = objects[start:start + BATCH]
            data = json.loads(self._write(
                "POST", f"{LIBRARY}/{kind}", {"Content-Type": "application/json"},
                json.dumps(batch).encode("utf-8")))
            if data.get("failed"):
                raise ZoteroError(f"Zotero no pudo crear algunos {kind}: {data['failed']}")
            created = {**data.get("unchanged", {}), **data.get("success", {})}
            keys.extend(created[str(i)] for i in range(len(batch)))
        return keys

    def update_item(self, key, version, changes):
        self._write(
            "PATCH", f"{LIBRARY}/items/{key}",
            {"Content-Type": "application/json", "If-Unmodified-Since-Version": str(version)},
            json.dumps(changes).encode("utf-8"), expected=(200, 204))

    def attach_pdf(self, parent_key, path, title="PDF"):
        """Adjunta un PDF como archivo guardado en Zotero."""
        [key] = self.create("items", [{
            "itemType": "attachment", "parentItem": parent_key,
            "linkMode": "imported_file", "title": title,
            "filename": os.path.basename(path),
            "contentType": "application/pdf", "tags": [], "relations": {},
        }])
        self.upload_file(key, path)
        return key

    def stored_file(self, key):
        """Ruta local del fichero de un adjunto, o None si Zotero no la da."""
        status, _, body = self._send("GET", f"{LIBRARY}/items/{key}/file/view/url")
        url = body.decode("utf-8", "replace").strip()
        if status != 200 or not url.startswith("file:"):
            return None
        return urllib.request.url2pathname(urllib.parse.urlsplit(url).path)

    def upload_file(self, key, path, replaces_md5=None):
        """Sube el fichero de un adjunto. Con replaces_md5 sustituye el que ya haya."""
        with open(path, "rb") as f:
            content = f.read()
        filename = os.path.basename(path)
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        if replaces_md5:
            form["If-Match"] = replaces_md5
        else:
            form["If-None-Match"] = "*"
        upload = json.loads(self._write(
            "POST", f"{LIBRARY}/items/{key}/file", form,
            urllib.parse.urlencode({
                "md5": hashlib.md5(content).hexdigest(), "filename": filename,
                "filesize": len(content), "mtime": int(os.path.getmtime(path) * 1000),
            }).encode("ascii")))
        if upload.get("exists"):
            return
        body = upload.get("prefix", "").encode() + content + upload.get("suffix", "").encode()
        status, _, _ = self._send(
            "POST", upload["url"], {"Content-Type": upload["contentType"]}, body, timeout=300)
        if status not in (200, 201, 204):
            raise ZoteroError(f"Falló la subida de {filename} (HTTP {status})")
        self._write("POST", f"{LIBRARY}/items/{key}/file", form,
                    urllib.parse.urlencode({"upload": upload["uploadKey"]}).encode("ascii"),
                    expected=(200, 204))


# ---------------------------------------------------------------- conversión
def _match_keys(doi, title):
    keys = []
    if doi:
        keys.append("doi:" + doi.lower())
    normalized = re.sub(r"[^a-z0-9]+", "", (title or "").lower())
    if normalized:
        keys.append("title:" + normalized)
    return keys


def _creator(name):
    name = " ".join(name.split())
    if "," in name:                      # "Apellidos, Nombre"
        last, first = (p.strip() for p in name.split(",", 1))
    elif " " in name:                    # "Nombre Apellido"
        first, last = name.rsplit(" ", 1)
    else:
        return {"creatorType": "author", "name": name}
    return {"creatorType": "author", "firstName": first, "lastName": last}


def _tags(record):
    state = "relevante" if record["relevant"] else "rechazado"
    names = ["protoV3", f"protoV3:{state}"] + [f"fuente:{s}" for s in record["found_in"]]
    return [{"tag": n} for n in names]


def _pdf_title(record):
    origin = record.get("pdf_origin") or ""
    return f"PDF ({origin})" if origin.startswith("preprint") else "PDF"


def _broken_attachment(client, children):
    """Mira los adjuntos PDF de un artículo. Devuelve (hay_uno_correcto, el_roto)."""
    broken = None
    for child in children:
        if child["data"].get("contentType") != "application/pdf":
            continue
        path = client.stored_file(child["key"])
        # Sin fichero local no se puede saber (p. ej. sin sincronizar): no se toca.
        if not path or not os.path.isfile(path) or pdfs.is_pdf(path):
            return True, None
        broken = child
    return False, broken


def build_item(record, collections):
    item = {
        "title": record["title"],
        "creators": [_creator(a) for a in record["authors"] if a.strip()],
        "abstractNote": record["abstract"],
        "date": record["date"] or "",
        "DOI": record["doi"] or "",
        "url": record["url"] or "",
        "libraryCatalog": resultados.source_label(record["source"]),
        "collections": collections,
        "tags": _tags(record),
        "relations": {},
    }
    if record["source"] == "arxiv":
        item.update(itemType="preprint", repository="arXiv", archiveID=f"arXiv:{record['id']}")
    else:
        item.update(itemType="journalArticle", publicationTitle=record["venue"] or "")
    return item


def build_note(parent_key, record, search_name):
    state = "relevante" if record["relevant"] else "rechazado"
    text = (f"<p><b>protoV3</b> ({html.escape(search_name)}): {state}</p>"
            f"<p>{html.escape(record['reason'])}</p>")
    return {"itemType": "note", "parentItem": parent_key, "note": text,
            "tags": [], "relations": {}}


# ---------------------------------------------------------------- exportación
def export_run(run_dir, client=None):
    """Envía a Zotero los artículos evaluados de una búsqueda. Devuelve un recuento."""
    info, records = resultados.load_run(run_dir)
    # Los descartados por el filtro previo (--require) quedan solo en resultados.csv.
    evaluated = [r for r in records if r["relevant"] is not None and not r.get("filtered")]
    counts = {"nuevos": 0, "ya_estaban": 0, "pdf": 0,
              "sin_evaluar": sum(1 for r in records if r["relevant"] is None)}
    if counts["sin_evaluar"]:
        logger.warning(f"[zotero] {counts['sin_evaluar']} artículos sin evaluar no se envían.")
    if not evaluated:
        logger.warning("[zotero] No hay artículos evaluados que enviar.")
        return counts

    client = client or ZoteroClient()
    client.connect()

    known = {}
    for c in client.get_json(f"{LIBRARY}/collections"):
        known[(c["data"]["name"], c["data"].get("parentCollection") or None)] = c["key"]

    def collection(name, parent=None):
        if (name, parent) not in known:
            data = {"name": name}
            if parent:
                data["parentCollection"] = parent
            [known[(name, parent)]] = client.create("collections", [data])
        return known[(name, parent)]

    search_name = f"{info['date']} {info['name']}"
    search = collection(info["name"], collection(ROOT_COLLECTION))

    library = {}
    for item in client.get_json(f"{LIBRARY}/items/top"):
        data = item["data"]
        if data.get("itemType") in ("attachment", "note"):
            continue
        for k in _match_keys(data.get("DOI"), data.get("title")):
            library.setdefault(k, item)

    new, existing = [], []
    for record in evaluated:
        if record["relevant"]:
            targets = [collection(resultados.source_label(s), search) for s in record["found_in"]]
        else:
            targets = [collection(REJECTED_COLLECTION, search)]
        found = next((library[k] for k in _match_keys(record["doi"], record["title"])
                      if k in library), None)
        if found:
            existing.append((record, targets, found))
        else:
            new.append((record, targets))

    logger.info(f"[zotero] {len(new)} artículos nuevos y {len(existing)} que ya estaban...")
    keys = client.create("items", [build_item(r, t) for r, t in new]) if new else []
    counts["nuevos"] = len(keys)
    if keys:
        client.create("items", [build_note(k, r, search_name)
                                for k, (r, _) in zip(keys, new)])
    to_attach = [(k, r) for k, (r, _) in zip(keys, new)]
    to_replace = []

    for record, targets, item in existing:
        data = item["data"]
        collections = list(dict.fromkeys(data.get("collections", []) + targets))
        tags = {t["tag"]: t for t in data.get("tags", [])}
        for t in _tags(record):
            tags.setdefault(t["tag"], t)
        if collections != data.get("collections", []) or len(tags) != len(data.get("tags", [])):
            client.update_item(item["key"], item["version"],
                               {"collections": collections, "tags": list(tags.values())})
        counts["ya_estaban"] += 1
        if pdfs.is_pdf(record["pdf_path"]):
            children = client.get_json(f"{LIBRARY}/items/{item['key']}/children")
            has_pdf, broken = _broken_attachment(client, children)
            if broken:
                to_replace.append((broken, record))
            elif not has_pdf:
                to_attach.append((item["key"], record))

    to_attach = [(k, r) for k, r in to_attach if pdfs.is_pdf(r["pdf_path"])]
    for number, (key, record) in enumerate(to_attach, start=1):
        if number == 1 or number % 20 == 0:
            logger.info(f"[zotero] Adjuntando PDF {number}/{len(to_attach)}...")
        try:
            client.attach_pdf(key, record["pdf_path"], _pdf_title(record))
            counts["pdf"] += 1
        except (ZoteroError, OSError) as e:
            logger.warning(f"[zotero] No se pudo adjuntar el PDF de {record['id']}: {e}")

    for attachment, record in to_replace:
        try:
            client.upload_file(attachment["key"], record["pdf_path"],
                               replaces_md5=attachment["data"].get("md5"))
            if _pdf_title(record) != "PDF":
                current = client.get_json(f"{LIBRARY}/items/{attachment['key']}")
                client.update_item(attachment["key"], current["version"],
                                   {"title": _pdf_title(record)})
            counts["pdf"] += 1
            logger.info(f"[zotero] Sustituido el adjunto no válido de {record['id']}")
        except (ZoteroError, OSError) as e:
            logger.warning(f"[zotero] No se pudo sustituir el PDF de {record['id']}: {e}")

    logger.info(f"[zotero] Colección «{ROOT_COLLECTION} / {info['name']}»: "
                f"{counts['nuevos']} nuevos, {counts['ya_estaban']} ya estaban, "
                f"{counts['pdf']} PDF adjuntos.")
    return counts


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python zotero_local.py <carpeta de la búsqueda>")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        export_run(sys.argv[1])
    except (ZoteroError, FileNotFoundError) as e:
        raise SystemExit(f"[zotero] {e}")
