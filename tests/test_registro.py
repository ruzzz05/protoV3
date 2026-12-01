"""Pruebas del registro de revisados y de repartir una búsqueda en varias sesiones."""
import asyncio
import importlib
import json
import os
import sys
import tempfile
import unittest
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

import registro  # noqa: E402
import resultados  # noqa: E402


def paper(n, title=None, doi=None, source="springer", summary="Abstract"):
    return m.PaperRecord(source, f"{source}_{n}", title or f"Paper {n}", summary=summary,
                         doi=doi or f"10.1/{n}", published=datetime(2026, 1, 1))


class Store(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(prefix="protoV3_reg_"), "r.sqlite")

    def test_same_article_by_doi_or_title(self):
        reg = registro.Registry(self.path)
        uid = reg.add(doi="10.1/A", title="A Title")
        self.assertEqual(reg.add(doi="10.1/a", title="Otro"), uid)
        self.assertEqual(reg.add(title="a  title!"), uid)
        self.assertNotEqual(reg.add(title="Distinto"), uid)
        reg.close()

    def test_verdict_depends_on_context_and_model_and_survives_reopen(self):
        reg = registro.Registry(self.path)
        uid = reg.add(title="T")
        reg.save_verdict(uid, "c1", "m1", True, "porque sí")
        reg.close()
        reg = registro.Registry(self.path)
        self.assertEqual(reg.verdict(uid, "c1", "m1")[:2], (True, "porque sí"))
        self.assertIsNone(reg.verdict(uid, "c2", "m1"))
        self.assertIsNone(reg.verdict(uid, "c1", "m2"))
        reg.close()

    def test_context_hash_ignores_line_endings(self):
        self.assertEqual(registro.context_hash("a b\nc\n"), registro.context_hash("a  b\r\nc"))
        self.assertNotEqual(registro.context_hash("a"), registro.context_hash("b"))

    def test_abstract_cache(self):
        reg = registro.Registry(self.path)
        reg.add(doi="10.1/x", title="X", abstract="")
        self.assertEqual(reg.abstract("10.1/x"), "")
        reg.add(doi="10.1/x", title="X", abstract="guardado")
        self.assertEqual(reg.abstract("10.1/X"), "guardado")
        reg.close()


class ImportRuns(unittest.TestCase):
    def make_run(self, base, info_extra, name="2030-01-01_100000_vieja"):
        run = os.path.join(base, "busquedas", name)
        os.makedirs(run)
        record = {"id": "a", "source": "springer", "doi": "10.1/a", "title": "A",
                  "abstract": "abs", "relevant": False, "reason": "r", "filtered": False}
        pending = dict(record, id="b", doi="10.1/b", title="B", relevant=None)
        with open(os.path.join(run, "resultados.json"), "w", encoding="utf-8") as f:
            json.dump({"info": info_extra, "records": [record, pending]}, f)

    def test_new_runs_bring_their_context(self):
        base = tempfile.mkdtemp(prefix="protoV3_imp_")
        self.make_run(base, {"context_hash": "h1", "model": "m1"})
        reg = registro.Registry(os.path.join(base, "r.sqlite"))
        runs = os.path.join(base, "busquedas")
        self.assertEqual(reg.import_runs(runs, base, "m1"), 1)
        self.assertEqual(reg.import_runs(runs, base, "m1"), 0)  # no duplica
        self.assertIsNotNone(reg.verdict(reg.find("10.1/a", "A"), "h1", "m1"))
        self.assertEqual(reg.abstract("10.1/b"), "abs")  # sin veredicto, abstract sí
        reg.close()

    def test_old_run_only_if_context_file_unchanged(self):
        base = tempfile.mkdtemp(prefix="protoV3_old_")
        context = os.path.join(base, "ctx.txt")
        with open(context, "w", encoding="utf-8") as f:
            f.write("criterio")
        runs = os.path.join(base, "busquedas")
        self.make_run(base, {"context_file": "ctx.txt"})  # fecha futura: sin cambios
        reg = registro.Registry(os.path.join(base, "r.sqlite"))
        self.assertEqual(reg.import_runs(runs, base, "m1"), 1)
        uid = reg.find("10.1/a", "A")
        self.assertIsNotNone(reg.verdict(uid, registro.context_hash("criterio"), "m1"))
        reg.close()
        base2 = tempfile.mkdtemp(prefix="protoV3_old2_")
        os.replace(context, os.path.join(base2, "ctx.txt"))
        self.make_run(base2, {"context_file": "ctx.txt"}, "2000-01-01_100000_vieja")
        reg = registro.Registry(os.path.join(base2, "r.sqlite"))
        self.assertEqual(reg.import_runs(os.path.join(base2, "busquedas"), base2, "m1"), 0)
        reg.close()


class Sessions(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="protoV3_ses_")
        self.asked = []
        self.downloads = []
        self.broken = set()

    def run_search(self, papers, *extra):
        async def fake_run(prompt):
            self.asked.append(prompt)
            if any(f"Title: {title}\n" in prompt for title in self.broken):
                raise RuntimeError("LM Studio apagado")
            return SimpleNamespace(output=m.PaperEvaluation(
                is_relevant="Paper 1" in prompt, reasoning="motivo"))

        async def fake_download(p, _dir):
            self.downloads.append(p.get_short_id())

        argv = ["protoV3.py", "--sources", "springer", "--keywords", "k", "--name", "s", *extra]
        with mock.patch.object(m, "output_dir", self.out), \
             mock.patch.object(m, "agent", SimpleNamespace(run=fake_run)), \
             mock.patch.object(m, "load_env", lambda: None), \
             mock.patch.object(m, "download_pdf", fake_download), \
             mock.patch.object(m, "download_tar", fake_download), \
             mock.patch.object(m.pdfs, "http_get",
                               lambda url, headers=None: (404, {}, b"", url)), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(m.SEARCHERS, {"springer": lambda k, n: papers}):
            asyncio.run(m.main())
        runs = os.path.join(self.out, "busquedas")
        latest = max((os.path.join(runs, d) for d in os.listdir(runs)), key=os.path.getmtime)
        return resultados.load_run(latest)[1]

    def test_second_session_only_evaluates_new_articles(self):
        self.run_search([paper(1), paper(2)])
        self.assertEqual(len(self.asked), 2)
        self.asked.clear()
        self.downloads.clear()
        with mock.patch.object(resultados, "make_run_dir", self.unique_run_dir()):
            records = self.run_search([paper(1), paper(2), paper(3)])
        self.assertEqual(len(self.asked), 1)
        self.assertIn("Paper 3", self.asked[0])
        self.assertEqual(self.downloads, [])
        by_title = {r["title"]: r for r in records}
        self.assertTrue(by_title["Paper 1"]["relevant"])
        self.assertTrue(by_title["Paper 1"]["reviewed"])
        self.assertTrue(os.path.isdir(by_title["Paper 1"]["folder"]))
        self.assertIsNone(by_title["Paper 3"]["reviewed"])

    def unique_run_dir(self):
        original = resultados.make_run_dir
        return lambda base, name: original(base, name + "-otra", datetime(2031, 1, 1))

    def test_failed_ones_are_retried(self):
        self.broken = {"Paper 2"}
        self.run_search([paper(1), paper(2)])
        self.asked.clear()
        self.broken = set()
        with mock.patch.object(resultados, "make_run_dir", self.unique_run_dir()):
            self.run_search([paper(1), paper(2)])
        self.assertEqual(len(self.asked), 1)
        self.assertIn("Paper 2", self.asked[0])

    def test_context_change_or_flag_forces_evaluation(self):
        self.run_search([paper(1)])
        with mock.patch.object(resultados, "make_run_dir", self.unique_run_dir()):
            self.run_search([paper(1)], "--context", "otro criterio")
            self.run_search([paper(1)], "--context", "otro criterio", "--reevaluar")
        self.assertEqual(len(self.asked), 3)

    def test_missing_files_are_downloaded_without_llm(self):
        records = self.run_search([paper(1)])
        os.remove(os.path.join(records[0]["folder"], "metadata.json"))
        self.asked.clear()
        self.downloads.clear()
        with mock.patch.object(resultados, "make_run_dir", self.unique_run_dir()):
            records = self.run_search([paper(1)])
        self.assertEqual(self.asked, [])
        self.assertTrue(self.downloads)
        self.assertTrue(os.path.isfile(os.path.join(records[0]["folder"], "metadata.json")))


class ScienceDirectCache(unittest.TestCase):
    def test_cached_abstract_is_not_requested_again(self):
        reg = registro.Registry(os.path.join(tempfile.mkdtemp(), "r.sqlite"))
        search = {"resultsFound": 2, "results": [
            {"doi": "10.1016/a", "title": "A"}, {"doi": "10.1016/b", "title": "B"}]}
        article = {"full-text-retrieval-response": {"coredata": {"dc:description": "texto"}}}
        calls = []

        def fake(url, headers=None, body=None, method=None, retries=2):
            if method == "PUT":
                return search
            calls.append(url)
            return article

        with mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", side_effect=fake), \
             mock.patch.object(m, "PAGE_PAUSE", 0), \
             mock.patch.object(m, "ABSTRACT_CACHE", reg):
            m.search_sciencedirect(["k"], 5)
            self.assertEqual(len(calls), 2)
            again = m.search_sciencedirect(["k"], 5)
        self.assertEqual(len(calls), 2)
        self.assertEqual([p.summary for p in again], ["texto", "texto"])
        reg.close()


if __name__ == "__main__":
    unittest.main()
