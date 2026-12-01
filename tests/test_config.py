"""Pruebas del fichero de configuración busqueda.json y de las rutas."""
import importlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

_TMP = tempfile.mkdtemp(prefix="protoV3_tests_")
_PREV_CWD = os.getcwd()
os.chdir(_TMP)
m = importlib.import_module("protoV3")
os.chdir(_PREV_CWD)


def args_for(*argv):
    with mock.patch.object(sys, "argv", ["protoV3.py", *argv]):
        return m.apply_config(m.parse_args())


def write_config(data, context=True):
    folder = tempfile.mkdtemp(prefix="protoV3_cfg_")
    if context:
        with open(os.path.join(folder, "ctx.txt"), "w", encoding="utf-8") as f:
            f.write("criterio")
    path = os.path.join(folder, "c.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))
    return path


class DefaultFile(unittest.TestCase):
    def test_no_arguments_uses_busqueda_json(self):
        args = args_for()
        self.assertEqual(args.name, "MoE fine-tuning")
        self.assertEqual(args.keywords[0], "fine-tuning")
        self.assertTrue(os.path.isfile(args.context_file))
        self.assertIn("MoE", args.require)
        self.assertIsNone(args.max_results)
        self.assertTrue(args.zotero)
        self.assertIsNone(args.sources)  # el menú sigue preguntando

    def test_command_line_wins(self):
        args = args_for("--name", "otra", "--keywords", "x", "--max-results", "5",
                        "--context", "mi criterio", "--require", "y")
        self.assertEqual((args.name, args.keywords, args.max_results, args.require),
                         ("otra", ["x"], 5, ["y"]))
        self.assertIsNone(args.context_file)

    def test_switches_off(self):
        args = args_for("--no-zotero", "--no-require")
        self.assertFalse(args.zotero)
        self.assertIsNone(args.require)


class OtherFiles(unittest.TestCase):
    def test_context_is_relative_to_the_config_file(self):
        path = write_config({"contexto": "ctx.txt", "max_resultados": 3})
        args = args_for("--config", path)
        self.assertEqual(args.context_file, os.path.join(os.path.dirname(path), "ctx.txt"))
        self.assertEqual(args.max_results, 3)
        self.assertFalse(args.zotero)
        self.assertIsNone(args.require)

    def test_errors_are_explained(self):
        for path in (write_config("{ mal"), write_config({"desconocida": 1}),
                     write_config({"contexto": "no.txt"}, context=False),
                     os.path.join(_TMP, "no_existe.json")):
            with self.assertRaises(SystemExit):
                args_for("--config", path)


class Paths(unittest.TestCase):
    def test_output_folder_is_called_outputs(self):
        self.assertEqual(os.path.basename(m.output_dir), "outputs")

    def test_paths_do_not_depend_on_current_folder(self):
        for path in (m.output_dir, m.CONFIG_FILE, m.zotero_local.KEY_FILE):
            self.assertTrue(os.path.isabs(path), path)
        self.assertEqual(os.path.dirname(m.output_dir), m.BASE_DIR)
        self.assertEqual(os.path.dirname(m.zotero_local.KEY_FILE), m.BASE_DIR)


if __name__ == "__main__":
    unittest.main()
