"""Pruebas de las fuentes de búsqueda con respuestas simuladas (sin red ni claves).

Ejecutar desde cualquier carpeta:
    python -m unittest discover -s tests -v
"""
import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

# protoV3 crea ./outputs y un log al importarse: hacerlo en una carpeta temporal.
_TMP = tempfile.mkdtemp(prefix="protoV3_tests_")
_PREV_CWD = os.getcwd()
os.chdir(_TMP)
m = importlib.import_module("protoV3")
os.chdir(_PREV_CWD)

KW = ["fine-tuning", "mixture of experts"]


class SourceSelection(unittest.TestCase):
    def test_all_returns_every_source(self):
        self.assertEqual(
            m.resolve_sources("all"), ["arxiv", "sciencedirect", "ieee", "springer"]
        )

    def test_comma_list(self):
        self.assertEqual(m.resolve_sources("ieee, arxiv"), ["ieee", "arxiv"])

    def test_unknown_source_exits(self):
        with self.assertRaises(SystemExit):
            m.resolve_sources("foo")


class Menu(unittest.TestCase):
    def test_choices(self):
        every = ["arxiv", "sciencedirect", "ieee", "springer"]
        self.assertEqual(m.parse_source_choice("1"), ["arxiv"])
        self.assertEqual(m.parse_source_choice("1,4"), ["arxiv", "springer"])
        self.assertEqual(m.parse_source_choice(" 4 2 4 "), ["springer", "sciencedirect"])
        self.assertEqual(m.parse_source_choice("arxiv, ieee"), ["arxiv", "ieee"])
        self.assertEqual(m.parse_source_choice("t"), every)
        self.assertEqual(m.parse_source_choice("Todas"), every)

    def test_invalid_choices(self):
        for text in ("", "0", "5", "14", "1,x", "t,1"):
            self.assertIsNone(m.parse_source_choice(text), text)

    def test_menu_asks_again_until_valid(self):
        answers = iter(["9", "2,3"])
        shown = []
        chosen = m.choose_sources(ask=lambda _: next(answers), show=shown.append)
        self.assertEqual(chosen, ["sciencedirect", "ieee"])
        self.assertTrue(any("no válida" in line for line in shown))

    def test_menu_shows_missing_keys(self):
        shown = []
        with mock.patch.dict(os.environ, {"SPRINGER_API_KEY": "k"}, clear=True):
            m.choose_sources(ask=lambda _: "1", show=shown.append)
        text = "\n".join(shown)
        self.assertIn("FALTA IEEE_API_KEY", text)
        self.assertIn("clave configurada", text)

    def test_menu_exit(self):
        with self.assertRaises(SystemExit):
            m.choose_sources(ask=lambda _: "s", show=lambda _: None)


class Queries(unittest.TestCase):
    def test_exact_query_per_source(self):
        kw = ["fine-tuning", "mixture of experts"]
        self.assertEqual(m.describe_query("arxiv", kw),
                         'search_query=(abs:fine-tuning AND abs:"mixture of experts")')
        both = 'fine-tuning AND "mixture of experts"'
        self.assertEqual(m.describe_query("ieee", kw), f"querytext={both}")
        self.assertEqual(m.describe_query("springer", kw), f"q={both}")
        self.assertEqual(m.describe_query("sciencedirect", kw), f"qs={both}")

    def test_search_prints_query_before_results(self):
        shown = []
        with mock.patch.object(m.ui, "line", side_effect=lambda t="", **_: shown.append(t)), \
             mock.patch.dict(m.SEARCHERS, {"springer": lambda k, n: []}), \
             mock.patch.dict(os.environ, {"SPRINGER_API_KEY": "k"}):
            m.collect_papers(["springer"], ["mixture of experts"], 5)
        text = "\n".join(shown)
        self.assertIn('consulta: q="mixture of experts"', text)
        self.assertLess(text.index("consulta"), text.index("0 resultados"))


class NoLimit(unittest.TestCase):
    def test_default_has_no_limit(self):
        with mock.patch.object(sys, "argv", ["protoV3.py"]):
            self.assertIsNone(m.parse_args().max_results)

    def test_springer_reads_every_page(self):
        def page(url, **_):
            start = int(url.split("&s=")[1].split("&")[0])
            records = [{"doi": f"10.1/{i}", "title": f"T{i}"}
                       for i in range(start, min(start + 25, 131))]
            return {"result": [{"total": "130"}], "records": records}

        with mock.patch.dict(os.environ, {"SPRINGER_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", side_effect=page), \
             mock.patch.object(m, "PAGE_PAUSE", 0):
            self.assertEqual(len(m.search_springer(KW, m.NO_LIMIT)), 130)

    def test_arxiv_gets_no_max(self):
        with mock.patch.object(m.arxiv, "Search") as search, \
             mock.patch.object(m.arxiv, "Client") as client:
            client.return_value.results.return_value = []
            m.search_arxiv(KW, m.NO_LIMIT)
            self.assertIsNone(search.call_args.kwargs["max_results"])
            m.search_arxiv(KW, 7)
            self.assertEqual(search.call_args.kwargs["max_results"], 7)


class MissingKeys(unittest.TestCase):
    def test_sources_skip_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(m.search_ieee(KW, 5), [])
            self.assertEqual(m.search_springer(KW, 5), [])
            self.assertEqual(m.search_sciencedirect(KW, 5), [])


class Ieee(unittest.TestCase):
    PAGE = {
        "total_records": 1,
        "articles": [{
            "doi": "10.1109/ABC.2024.1",
            "article_number": "1",
            "title": "Fine-tuning MoE",
            "abstract": "We study PEFT on MoE.",
            "authors": {"authors": [{"full_name": "Ana Pérez"}]},
            "publication_year": "2024",
            "publication_title": "IEEE Access",
            "html_url": "https://ieeexplore.ieee.org/document/1",
            "pdf_url": "https://ieeexplore.ieee.org/stamp/1",
            "access_type": "LOCKED",
        }],
    }

    def test_parses_article(self):
        with mock.patch.dict(os.environ, {"IEEE_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", return_value=self.PAGE), \
             mock.patch.object(m, "PAGE_PAUSE", 0):
            papers = m.search_ieee(KW, 5)
        self.assertEqual(len(papers), 1)
        p = papers[0]
        self.assertEqual(p.source, "ieee")
        self.assertEqual(p.get_short_id(), "ieee_10.1109_ABC.2024.1")
        self.assertEqual(p.title, "Fine-tuning MoE")
        self.assertEqual(p.summary, "We study PEFT on MoE.")
        self.assertEqual(p.authors[0].name, "Ana Pérez")
        self.assertEqual(p.published.year, 2024)
        self.assertIsNone(p.pdf_url)  # solo se usa el PDF si es acceso abierto


class Springer(unittest.TestCase):
    PAGE = {
        "result": [{"total": "2"}],
        "records": [
            {
                "doi": "10.1007/s1",
                "title": "Open MoE paper",
                "abstract": "Abstract one.",
                "creators": [{"creator": "Gómez, Luis"}],
                "publicationDate": "2024-05-02",
                "publicationName": "Some Journal",
                "openaccess": "true",
                "url": [
                    {"format": "html", "value": "http://link.springer.com/article/10.1007/s1"},
                    {"format": "pdf", "value": "http://link.springer.com/content/pdf/10.1007/s1.pdf"},
                ],
            },
            {
                "identifier": "doi:10.1007/s2",
                "title": "Closed paper",
                "abstract": "Abstract two.",
                "openaccess": "false",
                "url": [{"format": "pdf", "value": "http://x/closed.pdf"}],
            },
        ],
    }

    def test_parses_records_and_open_access(self):
        with mock.patch.dict(os.environ, {"SPRINGER_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", return_value=self.PAGE), \
             mock.patch.object(m, "PAGE_PAUSE", 0):
            papers = m.search_springer(KW, 5)
        self.assertEqual(len(papers), 2)
        self.assertTrue(papers[0].pdf_url.endswith("s1.pdf"))
        self.assertEqual(papers[0].published.strftime("%Y-%m-%d"), "2024-05-02")
        self.assertIsNone(papers[1].pdf_url)
        self.assertEqual(papers[1].get_short_id(), "springer_doi_10.1007_s2")


class ScienceDirect(unittest.TestCase):
    SEARCH = {
        "resultsFound": 1,
        "results": [{
            "doi": "10.1016/j.x.2024.1",
            "pii": "S1",
            "title": "MoE tuning",
            "authors": [{"name": "Eva Ruiz"}],
            "sourceTitle": "Neural Networks",
            "publicationDate": "2024-03-01",
            "uri": "https://www.sciencedirect.com/science/article/pii/S1",
        }],
    }
    ARTICLE = {
        "full-text-retrieval-response": {
            "coredata": {"dc:description": "  Abstract   text\nhere.  "}
        }
    }

    def test_search_then_abstract_by_doi(self):
        calls = []

        def fake(url, headers=None, body=None, method=None, retries=2):
            calls.append((url, method))
            return self.SEARCH if method == "PUT" else self.ARTICLE

        with mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", side_effect=fake), \
             mock.patch.object(m, "PAGE_PAUSE", 0):
            papers = m.search_sciencedirect(KW, 5)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0].summary, "Abstract text here.")
        self.assertEqual(papers[0].categories, ["Neural Networks"])
        self.assertEqual(calls[0][1], "PUT")
        self.assertIn("view=META_ABS", calls[1][0])

    def test_abstract_failure_does_not_break_search(self):
        def fake(url, headers=None, body=None, method=None, retries=2):
            if method == "PUT":
                return self.SEARCH
            raise RuntimeError("HTTP 403")

        with mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "k"}), \
             mock.patch.object(m, "_http_json", side_effect=fake), \
             mock.patch.object(m, "PAGE_PAUSE", 0):
            papers = m.search_sciencedirect(KW, 5)
        self.assertEqual(papers[0].summary, "")


class Retries(unittest.TestCase):
    def test_network_failure_is_retried(self):
        import io
        import urllib.error

        attempts = []

        def flaky(*_a, **_k):
            attempts.append(1)
            if len(attempts) < 3:
                raise urllib.error.URLError("getaddrinfo failed")
            return io.BytesIO(b'{"ok": 1}')

        with mock.patch.object(m.urllib.request, "urlopen", side_effect=flaky), \
             mock.patch.object(m, "NETWORK_WAITS", (0, 0, 0)):
            self.assertEqual(m._http_json("https://example.invalid/x"), {"ok": 1})
        self.assertEqual(len(attempts), 3)

    def test_gives_up_after_all_waits(self):
        import urllib.error

        with mock.patch.object(m.urllib.request, "urlopen",
                               side_effect=urllib.error.URLError("sin red")), \
             mock.patch.object(m, "NETWORK_WAITS", (0, 0)):
            with self.assertRaises(RuntimeError):
                m._http_json("https://example.invalid/x?apikey=secreto")

    def test_403_is_not_retried(self):
        import urllib.error

        error = urllib.error.HTTPError("u", 403, "no", {}, None)
        with mock.patch.object(m.urllib.request, "urlopen", side_effect=error) as opened:
            with self.assertRaises(RuntimeError):
                m._http_json("https://example.invalid/x")
        self.assertEqual(opened.call_count, 1)


class Collect(unittest.TestCase):
    def test_dedupes_by_doi_and_survives_failing_source(self):
        a = m.PaperRecord("ieee", "ieee_1", "T1", doi="10.1/X")
        b = m.PaperRecord("springer", "springer_1", "Other title", doi="10.1/x")
        c = m.PaperRecord("springer", "springer_2", "Different", doi="10.1/y")

        def boom(*_a, **_k):
            raise RuntimeError("HTTP 500")

        with mock.patch.dict(m.SEARCHERS, {
            "ieee": lambda k, n: [a],
            "springer": lambda k, n: [b, c],
            "sciencedirect": boom,
        }):
            out = m.collect_papers(["ieee", "sciencedirect", "springer"], KW, 5)
        self.assertEqual([p.get_short_id() for p in out], ["ieee_1", "springer_2"])


class EnvFile(unittest.TestCase):
    def test_loads_without_overriding(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# comentario\nIEEE_API_KEY=\"abc\"\nSPRINGER_API_KEY=def\n")
            with mock.patch.dict(os.environ, {"SPRINGER_API_KEY": "keep"}, clear=True):
                m.load_env_file(path)
                self.assertEqual(os.environ["IEEE_API_KEY"], "abc")
                self.assertEqual(os.environ["SPRINGER_API_KEY"], "keep")


class MainTexFile(unittest.TestCase):
    def test_a_longer_template_does_not_replace_the_article(self):
        files = {
            "0_main.tex": "\\begin{document}\n\\input{body}\n\\end{document}",
            "body.tex": "The real article. " * 100,
            "conference_template.tex": ("\\begin{document}\n" + "Template text. " * 40
                                        + "\n\\end{document}"),
        }
        latex = m._assemble_latex(files)
        self.assertIn("The real article.", latex)
        self.assertNotIn("Template text.", latex)


if __name__ == "__main__":
    unittest.main()
