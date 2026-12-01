"""Pruebas de la obtención de PDF y de su envío a Zotero (sin red)."""
import hashlib
import json
import os
import tempfile
import unittest
import urllib.request
from unittest import mock

from test_resultados_zotero import FakeZotero, m, paper, resultados, zotero_local

import pdfs

PDF = b"%PDF-1.7 articulo"
HTML = b"<!DOCTYPE html><title>Client Challenge</title>"


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)
    return path


def record(source="springer", title="LoRA for Mixture of Experts", doi="10.1007/x",
           authors=("Wang, Li",), **extra):
    r = resultados.new_record(paper(source, f"{source}_id", title, doi=doi))
    r.update(relevant=True, authors=list(authors), **extra)
    return r


def feed(title, author, ident="2509.00001v1"):
    return (f'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            f"<id>http://arxiv.org/abs/{ident}</id><title>{title}</title>"
            f"<author><name>{author}</name></author></entry></feed>").encode()


class Web:
    """Respuestas simuladas: la primera clave contenida en la URL manda."""

    def __init__(self, routes=None):
        self.routes = routes or {}
        self.asked = []

    def __call__(self, url, headers=None):
        self.asked.append((url, headers or {}))
        for part, reply in self.routes.items():
            if part in url:
                status, head, body = reply[:3]
                return status, head, body, (reply[3] if len(reply) > 3 else url)
        return 404, {}, b"", url


class Obtain(unittest.TestCase):
    def setUp(self):
        self.folder = os.path.join(tempfile.mkdtemp(prefix="protoV3_pdf_"), "art")
        self.target = os.path.join(self.folder, "document.pdf")
        patch = mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "secreta"})
        patch.start()
        self.addCleanup(patch.stop)

    def obtain(self, item, web):
        with mock.patch.object(pdfs, "http_get", web):
            return pdfs.obtain(item, self.folder)

    def test_is_pdf(self):
        self.assertTrue(pdfs.is_pdf(write(self.target, PDF)))
        self.assertFalse(pdfs.is_pdf(write(self.target, HTML)))
        self.assertFalse(pdfs.is_pdf(self.target + ".no"))
        self.assertFalse(pdfs.is_pdf(None))

    def test_elsevier_full_pdf_is_saved(self):
        web = Web({"api.elsevier.com": (200, {"x-els-status": "OK"}, PDF)})
        item = record("sciencedirect", doi="10.1016/j.a")
        self.assertEqual(self.obtain(item, web), "Elsevier API")
        self.assertTrue(pdfs.is_pdf(self.target))
        self.assertEqual(web.asked[0][1]["X-ELS-APIKey"], "secreta")

    def test_elsevier_first_page_only_is_rejected(self):
        warning = "WARNING - Response limited to first page because requestor not entitled"
        web = Web({"api.elsevier.com": (200, {"x-els-status": warning}, PDF)})
        self.assertIsNone(self.obtain(record("sciencedirect", doi="10.1016/j.a"), web))
        self.assertFalse(os.path.exists(self.target))

    def test_html_answer_is_not_saved(self):
        web = Web({"api.elsevier.com": (200, {"x-els-status": "OK"}, HTML)})
        self.assertIsNone(self.obtain(record("sciencedirect", doi="10.1016/j.a"), web))
        self.assertFalse(os.path.exists(self.target))

    def test_pmc_open_data(self):
        search = {"resultList": {"result": [{"doi": "10.1038/s1", "pmcid": "PMC9"}]}}
        listing = (b"<r><Key>PMC9.1/PMC9.1.pdf</Key><Key>PMC9.2/PMC9.2.pdf</Key>"
                   b"<Key>PMC9.2/fig.jpg</Key></r>")
        web = Web({"europepmc": (200, {}, json.dumps(search).encode()),
                   "list-type=2": (200, {}, listing),
                   "PMC9.2/PMC9.2.pdf": (200, {}, PDF)})
        self.assertEqual(self.obtain(record(doi="10.1038/s1"), web), "PMC (acceso abierto)")

    def test_arxiv_preprint_with_same_title_and_author(self):
        web = Web({"export.arxiv.org/api": (200, {}, feed(
            "LoRA for mixture-of-experts", "Li Wang")),
            "arxiv.org/pdf/2509.00001v1": (200, {}, PDF)})
        self.assertEqual(self.obtain(record(), web), "preprint arXiv")

    def test_ampersand_equals_and(self):
        web = Web({"export.arxiv.org/api": (200, {}, feed("Methods and Analysis", "Li Wang")),
                   "arxiv.org/pdf/": (200, {}, PDF)})
        self.assertEqual(self.obtain(record(title="Methods & Analysis"), web), "preprint arXiv")

    def test_other_authors_or_other_title_are_not_a_preprint(self):
        for title, author in (("LoRA for Mixture of Experts", "John Smith"),
                              ("LoRA for dense vision models", "Li Wang")):
            web = Web({"export.arxiv.org/api": (200, {}, feed(title, author)),
                       "arxiv.org/pdf/": (200, {}, PDF)})
            self.assertIsNone(self.obtain(record(), web), title)

    def test_open_repository_from_openalex_but_not_publisher_sites(self):
        work = {"locations": [
            {"pdf_url": "https://www.nature.com/articles/x.pdf"},
            {"pdf_url": "https://link.springer.com/content/pdf/x.pdf"},
            {"pdf_url": "https://www.researchsquare.com/article/rs-1/latest.pdf"}]}
        web = Web({"api.openalex.org": (200, {}, json.dumps(work).encode()),
                   "researchsquare.com/article": (200, {}, PDF)})
        self.assertEqual(self.obtain(record(), web), "preprint Research Square")
        asked = " ".join(url for url, _ in web.asked)
        self.assertNotIn("nature.com/articles", asked)
        self.assertNotIn("link.springer.com", asked)

    def test_redirect_outside_allowed_hosts_is_rejected(self):
        work = {"locations": [{"pdf_url": "https://arxiv.org/pdf/1"}]}
        web = Web({"api.openalex.org": (200, {}, json.dumps(work).encode()),
                   "arxiv.org/pdf/1": (200, {}, PDF, "https://example.com/1.pdf")})
        self.assertIsNone(self.obtain(record(), web))

    def test_failing_provider_does_not_stop_the_next(self):
        def web(url, headers=None):
            if "elsevier" in url:
                raise OSError("corte")
            if "export.arxiv.org/api" in url:
                return 200, {}, feed("LoRA for Mixture of Experts", "Li Wang"), url
            if "arxiv.org/pdf/" in url:
                return 200, {}, PDF, url
            return 404, {}, b"", url

        item = record("sciencedirect", doi="10.1016/j.a")
        self.assertEqual(self.obtain(item, web), "preprint arXiv")

    def test_api_key_is_not_forwarded_to_other_hosts(self):
        request = urllib.request.Request("https://api.elsevier.com/a",
                                         headers={"X-ELS-APIKey": "secreta"})
        handler = pdfs.SafeRedirect()
        other = handler.redirect_request(request, None, 302, "", {}, "https://otro.example/b")
        same = handler.redirect_request(request, None, 302, "", {},
                                        "https://api.elsevier.com/b")
        self.assertNotIn("secreta", other.headers.values())
        self.assertIn("secreta", same.headers.values())


class Complete(unittest.TestCase):
    def test_updates_records_metadata_and_pending_list(self):
        out = tempfile.mkdtemp(prefix="protoV3_comp_")
        run_dir = resultados.make_run_dir(out, "x")
        fake_folder = os.path.join(out, "springer", "springer_fake")
        fake = write(os.path.join(fake_folder, "document.pdf"), HTML)
        broken = record(title="Broken", doi="10.1007/b", folder=fake_folder, pdf_path=fake)
        broken["id"] = "springer_fake"
        manual_folder = os.path.join(out, "springer", "springer_manual")
        write(os.path.join(manual_folder, "document.pdf"), PDF)
        write(os.path.join(manual_folder, "metadata.json"), b'{"local_pdf": null}')
        manual = record(title="Manual", doi="10.1007/m", folder=manual_folder)
        found = record("sciencedirect", title="Found", doi="10.1016/f")
        rejected = record(title="Rejected", doi="10.1007/r")
        rejected["relevant"] = False
        web = Web({"10.1016/f": (200, {"x-els-status": "OK"}, PDF)})
        with mock.patch.object(pdfs, "http_get", web), \
             mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "k"}):
            counts = pdfs.complete([broken, manual, found, rejected], run_dir, out)
        self.assertEqual(counts, {"relevantes": 3, "ya_estaban": 0, "obtenidos": 2,
                                  "sin_pdf": 1})
        self.assertIsNone(broken["pdf_path"])
        self.assertEqual(manual["pdf_origin"], "manual")
        self.assertEqual(found["pdf_origin"], "Elsevier API")
        self.assertTrue(pdfs.is_pdf(found["pdf_path"]))
        self.assertIsNone(rejected["pdf_path"])
        with open(os.path.join(manual_folder, "metadata.json"), encoding="utf-8") as f:
            metadata = json.load(f)
        self.assertEqual(metadata["pdf_origin"], "manual")
        self.assertTrue(metadata["local_pdf"].endswith("document.pdf"))
        with open(os.path.join(run_dir, "pdf_pendientes.md"), encoding="utf-8") as f:
            pending = f.read()
        self.assertIn("https://doi.org/10.1007/b", pending)
        self.assertIn(fake_folder, pending)
        self.assertNotIn("Manual", pending)
        self.assertFalse(any("10.1007/r" in url for url, _ in web.asked))


class Download(unittest.TestCase):
    def test_pipeline_keeps_only_real_pdfs(self):
        out = tempfile.mkdtemp(prefix="protoV3_dl_")
        item = paper("springer", "springer_a", "T", pdf="http://link.example/a")
        for content, expected in ((HTML, False), (PDF, True)):
            with mock.patch.object(m.urllib.request, "urlretrieve",
                                   lambda url, path: write(path, content)):
                path = m._download_pdf_sync(item, out)
            self.assertEqual(path is not None, expected)
            self.assertEqual(os.listdir(os.path.join(out, "springer_a")),
                             ["document.pdf"] if expected else [])


class ZoteroPdfs(unittest.TestCase):
    def run_export(self, stored, new=PDF, origin="PMC (acceso abierto)"):
        out = tempfile.mkdtemp(prefix="protoV3_zpdf_")
        run_dir = resultados.make_run_dir(out, "z")
        path = write(os.path.join(out, "new", "document.pdf"), new)
        old = write(os.path.join(out, "old", "document.pdf"), stored)
        item = record(pdf_path=path, pdf_origin=origin)
        info = {"name": "z", "date": "2026-12-01", "keywords": ["k"], "sources": ["springer"]}
        resultados.save_run(run_dir, info, [item])
        fake = FakeZotero(items=[
            {"key": "TOP", "version": 1, "data": {
                "itemType": "journalArticle", "title": item["title"], "DOI": item["doi"]}},
            {"key": "ATT", "version": 1, "data": {
                "itemType": "attachment", "parentItem": "TOP",
                "contentType": "application/pdf",
                "md5": hashlib.md5(stored).hexdigest()}}],
            files={"ATT": old})
        client = zotero_local.ZoteroClient(
            transport=fake, key_file=os.path.join(out, "key.json"))
        return fake, zotero_local.export_run(run_dir, client=client)

    def attachments(self, fake):
        return [i for i in fake.items if i["data"].get("itemType") == "attachment"]

    def test_broken_attachment_is_replaced(self):
        fake, counts = self.run_export(HTML)
        self.assertEqual(counts["pdf"], 1)
        self.assertEqual(len(self.attachments(fake)), 1)
        self.assertEqual(fake.uploads, [PDF])
        matches = [h.get("If-Match") for method, path, h in fake.requests
                   if path.endswith("/ATT/file")]
        self.assertEqual(matches, [hashlib.md5(HTML).hexdigest()] * 2)

    def test_valid_attachment_is_left_alone(self):
        fake, counts = self.run_export(b"%PDF-1.4 anterior")
        self.assertEqual((counts["pdf"], fake.uploads), (0, []))

    def test_invalid_new_file_is_never_uploaded(self):
        fake, counts = self.run_export(HTML, new=HTML)
        self.assertEqual((counts["pdf"], fake.uploads), (0, []))

    def test_preprint_is_labelled(self):
        out = tempfile.mkdtemp(prefix="protoV3_pre_")
        run_dir = resultados.make_run_dir(out, "p")
        path = write(os.path.join(out, "document.pdf"), PDF)
        info = {"name": "p", "date": "2026-12-01", "keywords": ["k"], "sources": ["springer"]}
        resultados.save_run(run_dir, info,
                            [record(pdf_path=path, pdf_origin="preprint arXiv")])
        fake = FakeZotero()
        zotero_local.export_run(run_dir, client=zotero_local.ZoteroClient(
            transport=fake, key_file=os.path.join(out, "key.json")))
        self.assertEqual([a["data"]["title"] for a in self.attachments(fake)],
                         ["PDF (preprint arXiv)"])


class Pipeline(unittest.TestCase):
    def test_search_completes_missing_pdfs(self):
        import asyncio
        import sys
        from types import SimpleNamespace

        out = tempfile.mkdtemp(prefix="protoV3_full_")
        item = paper("sciencedirect", "sciencedirect_10.1016_z", "Z", doi="10.1016/z")

        async def fake_run(prompt):
            return SimpleNamespace(output=m.PaperEvaluation(is_relevant=True, reasoning="r"))

        web = Web({"10.1016/z": (200, {"x-els-status": "OK"}, PDF)})
        argv = ["protoV3.py", "--sources", "sciencedirect", "--keywords", "k", "--name", "f"]
        with mock.patch.object(m, "output_dir", out), \
             mock.patch.object(m, "agent", SimpleNamespace(run=fake_run)), \
             mock.patch.object(m, "load_env", lambda: None), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.object(pdfs, "http_get", web), \
             mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "k"}), \
             mock.patch.dict(m.SEARCHERS, {"sciencedirect": lambda k, n: [item]}):
            asyncio.run(m.main())
        [name] = os.listdir(os.path.join(out, "busquedas"))
        [saved] = resultados.load_run(os.path.join(out, "busquedas", name))[1]
        self.assertEqual(saved["pdf_origin"], "Elsevier API")
        self.assertTrue(pdfs.is_pdf(saved["pdf_path"]))


if __name__ == "__main__":
    unittest.main()
