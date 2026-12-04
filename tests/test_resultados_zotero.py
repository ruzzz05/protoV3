"""Pruebas de carpetas por fuente, resultados/resumen y envío a Zotero (sin red ni LLM)."""
import asyncio
import csv
import importlib
import json
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.parse
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

_TMP = tempfile.mkdtemp(prefix="protoV3_tests_")
_PREV_CWD = os.getcwd()
os.chdir(_TMP)
m = importlib.import_module("protoV3")
os.chdir(_PREV_CWD)

import resultados  # noqa: E402
import zotero_local  # noqa: E402


def paper(source, ident, title, doi=None, pdf=None, year=2025):
    return m.PaperRecord(source, ident, title, summary="Abstract", authors=["Ana Pérez"],
                         categories=["Revista"], published=datetime(year, 3, 1),
                         doi=doi, pdf_url=pdf)


def offline(url, headers=None):
    """Sustituye a pdfs.http_get: las pruebas no salen a la red."""
    return 404, {}, b"", url


class Dedupe(unittest.TestCase):
    def test_records_every_source_where_found(self):
        a = paper("arxiv", "1v1", "Same Paper")
        b = paper("springer", "springer_x", "Same paper!", doi="10.1/x")
        c = paper("ieee", "ieee_x", "Different title", doi="10.1/X")
        with mock.patch.dict(m.SEARCHERS, {
            "arxiv": lambda k, n: [a], "springer": lambda k, n: [b],
            "ieee": lambda k, n: [c],
        }):
            out = m.collect_papers(["arxiv", "springer", "ieee"], ["k"], 5)
        self.assertEqual(out, [a])
        self.assertEqual(a.found_in, ["arxiv", "springer", "ieee"])

    def test_status_reports_errors_and_missing_keys(self):
        def boom(*_):
            raise RuntimeError("HTTP 403")

        status = {}
        with mock.patch.dict(m.SEARCHERS, {"ieee": boom, "springer": lambda k, n: []}), \
             mock.patch.dict(os.environ, {"IEEE_API_KEY": "k"}, clear=True):
            m.collect_papers(["ieee", "springer"], ["k"], 5, status=status)
        self.assertIn("403", status["ieee"])
        self.assertIn("SPRINGER_API_KEY", status["springer"])


class Pipeline(unittest.TestCase):
    def test_folders_by_source_csv_and_summary(self):
        relevant = paper("springer", "springer_10.1_a", "Relevant one", doi="10.1/a")
        rejected = paper("sciencedirect", "sciencedirect_b", "Rejected one", year=2024)
        broken = paper("arxiv", "3v1", "Broken one")

        async def fake_run(prompt):
            if "Broken one" in prompt:
                raise RuntimeError("LM Studio apagado")
            return SimpleNamespace(output=m.PaperEvaluation(
                is_relevant="Relevant one" in prompt, reasoning="motivo; con ; comas"))

        out = tempfile.mkdtemp(prefix="protoV3_out_")
        argv = ["protoV3.py", "--sources", "arxiv,springer,sciencedirect",
                "--keywords", "moe", "--name", "prueba"]
        with mock.patch.object(m, "output_dir", out), \
             mock.patch.object(m, "agent", SimpleNamespace(run=fake_run)), \
             mock.patch.object(m, "load_env", lambda: None), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.object(m.pdfs, "http_get", offline), \
             mock.patch.dict(m.SEARCHERS, {
                 "arxiv": lambda k, n: [broken], "springer": lambda k, n: [relevant],
                 "sciencedirect": lambda k, n: [rejected]}):
            asyncio.run(m.main())

        folder = os.path.join(out, "springer", "springer_10.1_a")
        self.assertTrue(os.path.isfile(os.path.join(folder, "metadata.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "sciencedirect")))

        runs = os.listdir(os.path.join(out, "busquedas"))
        self.assertEqual(len(runs), 1)
        run_dir = os.path.join(out, "busquedas", runs[0])
        with open(os.path.join(run_dir, "resultados.csv"), encoding="utf-8-sig") as f:
            rows = {r["titulo"]: r for r in csv.DictReader(f, delimiter=";")}
        self.assertEqual(rows["Relevant one"]["relevante"], "si")
        self.assertEqual(rows["Rejected one"]["relevante"], "no")
        self.assertEqual(rows["Rejected one"]["motivo"], "motivo; con ; comas")
        self.assertEqual(rows["Broken one"]["relevante"], "sin evaluar")
        self.assertEqual(rows["Rejected one"]["fuente"], "Science Direct")
        with open(os.path.join(run_dir, "resumen.md"), encoding="utf-8") as f:
            summary = f.read()
        self.assertIn("| Springer | 1 | 0 | 1 | 0 | 0 | 0 | ok |", summary)
        self.assertIn("| 2024 | 0 | 0 | 1 | 1 |", summary)


class Prefilter(unittest.TestCase):
    def test_mentions_any(self):
        terms = ["mixture of experts", "MoE"]
        self.assertTrue(m.mentions_any("A Mixture-of-Experts model", terms))
        self.assertTrue(m.mentions_any("Tuning LoRA-MoE layers", terms))
        self.assertTrue(m.mentions_any("sparse MoEs for language", terms))
        self.assertFalse(m.mentions_any("Expert rules for a model of machines", terms))
        self.assertFalse(m.mentions_any("Amoeba classification", terms))

    def test_require_skips_llm_and_zotero(self):
        keep = paper("springer", "springer_a", "Mixture of experts tuning")
        drop = paper("springer", "springer_b", "Stereo matching")
        asked = []

        async def fake_run(prompt):
            asked.append(prompt)
            return SimpleNamespace(output=m.PaperEvaluation(is_relevant=False, reasoning="r"))

        out = tempfile.mkdtemp(prefix="protoV3_req_")
        argv = ["protoV3.py", "--sources", "springer", "--name", "req",
                "--require", "mixture of experts"]
        with mock.patch.object(m, "output_dir", out), \
             mock.patch.object(m, "agent", SimpleNamespace(run=fake_run)), \
             mock.patch.object(m, "load_env", lambda: None), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(m.SEARCHERS, {"springer": lambda k, n: [keep, drop]}):
            asyncio.run(m.main())

        self.assertEqual(len(asked), 1)
        [name] = os.listdir(os.path.join(out, "busquedas"))
        run_dir = os.path.join(out, "busquedas", name)
        info, records = resultados.load_run(run_dir)
        self.assertEqual([r["filtered"] for r in records], [False, True])
        summary = resultados.summary_markdown(info, records)
        self.assertIn("| Springer | 2 | 0 | 1 | 0 | 1 | 0 | 0 | ok |", summary)
        fake = FakeZotero()
        client = zotero_local.ZoteroClient(
            transport=fake, key_file=os.path.join(out, "key.json"))
        counts = zotero_local.export_run(run_dir, client=client)
        self.assertEqual(counts["nuevos"], 1)

    def test_partial_results_are_kept(self):
        one = paper("springer", "springer_a", "T")

        def partial(*_):
            raise m.PartialResults([one], RuntimeError("HTTP 429"))

        status = {}
        with mock.patch.dict(m.SEARCHERS, {"springer": partial}):
            out = m.collect_papers(["springer"], ["k"], 5, status=status)
        self.assertEqual(out, [one])
        self.assertIn("parcial", status["springer"])


class FakeZotero:
    """Imita la parte de la API local que usa zotero_local."""

    def __init__(self, remember=True, items=None, files=None):
        self.remember = remember
        self.collections = []
        self.items = list(items or [])
        self.files = files or {}  # clave del adjunto -> ruta local
        self.uploads = []
        self.requests = []
        self.counter = 0

    def reply(self, status, data=None):
        return status, {}, json.dumps(data).encode() if data is not None else b""

    def __call__(self, method, url, headers, body, timeout):
        path = urllib.parse.urlsplit(url).path
        self.requests.append((method, path, headers))
        if path == "/api/":
            return 200, {"Zotero-Server-ID": "SERVER"}, b""
        if path == "/api/local/authorize":
            return self.reply(200, {"key": "K" * 32, "remember": self.remember})
        if path.startswith("/api/local/uploads/"):
            self.uploads.append(body)
            return self.reply(201)
        if method == "GET" and path.endswith("/collections"):
            return self.reply(200, self.collections)
        if method == "GET" and path.endswith("/items/top"):
            return self.reply(200, [i for i in self.items if not i["data"].get("parentItem")])
        if method == "GET" and path.endswith("/file/view/url"):
            key = path.split("/")[-4]
            if key not in self.files:
                return self.reply(404)
            return 200, {}, pathlib.Path(self.files[key]).as_uri().encode()
        if method == "GET" and path.endswith("/children"):
            key = path.split("/")[-2]
            return self.reply(200, [i for i in self.items
                                    if i["data"].get("parentItem") == key])
        assert headers["Zotero-API-Key"] == "K" * 32
        assert headers["Zotero-Server-ID"] == "SERVER"
        if path.endswith("/file"):
            if b"upload=" in body:
                return self.reply(204)
            return self.reply(200, {"url": "http://localhost:23119/api/local/uploads/U",
                                    "uploadKey": "U", "contentType": "application/pdf",
                                    "prefix": "", "suffix": ""})
        if method == "PATCH":
            key = path.split("/")[-1]
            item = next(i for i in self.items if i["key"] == key)
            item["data"].update(json.loads(body))
            return self.reply(204)
        target = self.collections if path.endswith("/collections") else self.items
        success = {}
        for index, data in enumerate(json.loads(body)):
            self.counter += 1
            key = f"KEY{self.counter:05d}"
            target.append({"key": key, "version": 1, "data": data})
            success[str(index)] = key
        return self.reply(200, {"success": success, "unchanged": {}, "failed": {}})


def make_run(pdf=True):
    out = tempfile.mkdtemp(prefix="protoV3_zot_")
    run_dir = resultados.make_run_dir(out, "MoE prueba", datetime(2026, 11, 27, 10, 0))
    pdf_path = None
    if pdf:
        pdf_path = os.path.join(out, "document.pdf")
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 prueba")
    a = resultados.new_record(paper("arxiv", "1v1", "Paper <A>"))
    a.update(relevant=True, reason="porque <sí>", pdf_path=pdf_path,
             found_in=["arxiv", "springer"])
    b = resultados.new_record(paper("springer", "springer_b", "Paper B", doi="10.1/b"))
    b.update(relevant=False, reason="no encaja")
    c = resultados.new_record(paper("ieee", "ieee_c", "Paper C"))
    info = {"name": "MoE prueba", "date": "2026-11-27", "keywords": ["moe"],
            "sources": ["arxiv", "springer", "ieee"]}
    resultados.save_run(run_dir, info, [a, b, c])
    return run_dir


class Zotero(unittest.TestCase):
    def client(self, fake):
        key_file = os.path.join(tempfile.mkdtemp(), "key.json")
        return zotero_local.ZoteroClient(transport=fake, key_file=key_file)

    def names(self, fake, keys):
        by_key = {c["key"]: c["data"]["name"] for c in fake.collections}
        return sorted(by_key[k] for k in keys)

    def test_creates_collections_items_notes_and_pdf(self):
        fake = FakeZotero()
        counts = zotero_local.export_run(make_run(), client=self.client(fake))
        self.assertEqual(counts, {"nuevos": 2, "ya_estaban": 0, "pdf": 1, "sin_evaluar": 1})
        top = {i["data"]["title"]: i["data"] for i in fake.items
               if not i["data"].get("parentItem")}
        self.assertEqual(self.names(fake, top["Paper <A>"]["collections"]),
                         ["Springer", "arXiv"])
        self.assertEqual(self.names(fake, top["Paper B"]["collections"]), ["Rechazados"])
        self.assertEqual(top["Paper <A>"]["itemType"], "preprint")
        self.assertEqual(top["Paper B"]["itemType"], "journalArticle")
        self.assertIn({"tag": "protoV3:rechazado"}, top["Paper B"]["tags"])
        notes = [i["data"]["note"] for i in fake.items if i["data"]["itemType"] == "note"]
        self.assertTrue(any("porque &lt;sí&gt;" in n for n in notes))
        self.assertEqual(fake.uploads, [b"%PDF-1.4 prueba"])
        names = [c["data"]["name"] for c in fake.collections]
        self.assertIn("protoV3", names)
        self.assertIn("MoE prueba", names)

    def test_same_search_on_another_day_reuses_the_folders(self):
        fake = FakeZotero()
        client = self.client(fake)
        zotero_local.export_run(make_run(), client=client)
        before = len(fake.collections)
        later = make_run()
        info, records = resultados.load_run(later)
        info["date"] = "2026-12-01"
        resultados.save_run(later, info, records)
        zotero_local.export_run(later, client=client)
        self.assertEqual(len(fake.collections), before)
        self.assertEqual(
            sum(c["data"]["name"] == "MoE prueba" for c in fake.collections), 1)

    def test_second_export_does_not_duplicate(self):
        fake = FakeZotero()
        run_dir = make_run()
        client = self.client(fake)
        zotero_local.export_run(run_dir, client=client)
        before = (len(fake.items), len(fake.collections))
        counts = zotero_local.export_run(run_dir, client=client)
        self.assertEqual(counts["nuevos"], 0)
        self.assertEqual(counts["ya_estaban"], 2)
        self.assertEqual((len(fake.items), len(fake.collections)), before)

    def test_remembered_key_is_reused(self):
        fake = FakeZotero()
        client = self.client(fake)
        zotero_local.export_run(make_run(), client=client)
        zotero_local.export_run(make_run(), client=client)
        asks = [r for r in fake.requests if r[1] == "/api/local/authorize"]
        self.assertEqual(len(asks), 1)

    def test_single_use_permission_stops_before_writing(self):
        fake = FakeZotero(remember=False)
        with self.assertRaises(zotero_local.ZoteroError):
            zotero_local.export_run(make_run(), client=self.client(fake))
        self.assertEqual((fake.items, fake.collections), ([], []))

    def test_creator_names(self):
        self.assertEqual(zotero_local._creator("Gómez, Luis")["lastName"], "Gómez")
        self.assertEqual(zotero_local._creator("Ana María Pérez")["lastName"], "Pérez")
        self.assertEqual(zotero_local._creator("Consortium")["name"], "Consortium")


if __name__ == "__main__":
    unittest.main()
