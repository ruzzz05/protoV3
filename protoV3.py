import asyncio
from datetime import datetime
import gzip
import http.client
import importlib.util
import json
import logging
import os
import re
import sys
import tarfile
import argparse
import shutil
import signal
import time
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

# Sin el anuncio de pydantic-ai al arrancar.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import arxiv
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import pdfs
import registro
import resultados
import zotero_local

# Configuración del bucle de eventos para evitar fallos de cierre en Windows
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ==============================================================================
# LOGS Y PANTALLA
# ==============================================================================
# El detalle (cada petición, cada decisión del LLM, errores) va al fichero de log.
# En pantalla solo se ve el avance. Con --verbose se ve también el detalle.
logger = logging.getLogger(__name__)
LOG_NAME = "process_rag_v3.log"


NOISY_LOGGERS = ("arxiv", "httpx", "httpcore", "openai", "pydantic_ai")


def setup_logging(log_path, verbose=False):
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    handlers = [logging.FileHandler(log_path, encoding="utf-8")]
    if verbose:
        screen = logging.StreamHandler(sys.stdout)
        # Lo que ya se pinta en pantalla no se repite.
        screen.addFilter(lambda record: not getattr(record, "ui", False))
        handlers.append(screen)
    for handler in handlers:
        handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    for name in NOISY_LOGGERS:  # sus avisos y errores sí se registran
        logging.getLogger(name).setLevel(logging.INFO if verbose else logging.WARNING)
    if not verbose:
        # Los mensajes de Zotero (diálogo de permiso, resumen) sí se muestran.
        screen = logging.StreamHandler(sys.stdout)
        screen.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger("zotero_local").addHandler(screen)


class Consola:
    """Líneas fijas y una línea de estado que se reescribe en el sitio."""

    def __init__(self, stream=None):
        self.stream = stream
        self._width = 0

    @property
    def out(self):
        return self.stream or sys.stdout

    def line(self, text="", log=True):
        self._clear()
        print(text, file=self.out, flush=True)
        if log and text.strip():  # el log sigue el mismo guion que la pantalla
            # El log ya lleva fecha y hora: se quita la de la cabecera.
            logger.info(re.sub(r"^\[\d\d:\d\d:\d\d\] ", "", text.rstrip()),
                        extra={"ui": True})

    def step(self, number, title):
        """Cabecera de un paso, con la hora."""
        self.line()
        self.line(f"[{datetime.now():%H:%M:%S}] PASO {number}/4 · {title}")

    def status(self, text):
        if not getattr(self.out, "isatty", lambda: False)():
            return  # al redirigir a un fichero no se reescriben líneas
        text = text[:shutil.get_terminal_size((100, 20)).columns - 1]
        self.out.write("\r" + text.ljust(self._width))
        self.out.flush()
        self._width = len(text)

    def _clear(self):
        if self._width:
            self.out.write("\r" + " " * self._width + "\r")
            self._width = 0


ui = Consola()


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


def short_error(error):
    """Mensaje de error sin la URL, para la pantalla."""
    text = " ".join(str(error).split())
    return re.sub(r" en \S+\.(com|org)/\S*", ":", text)[:150]

# Rutas: no dependen de la carpeta desde la que se ejecute.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = resultados.project_dir()
output_dir = os.path.join(BASE_DIR, "outputs")
# Parámetros de la búsqueda (editar este fichero en vez de escribirlos en consola)
CONFIG_FILE = os.path.join(SCRIPT_DIR, "busqueda.json")
CONFIG_KEYS = {
    "nombre", "palabras_clave", "contexto", "filtro_previo", "max_resultados", "zotero",
}

# Diccionario de Categorías Principales de arXiv
CATEGORIES = {
    "ALL": "",
    "Physics": "physics",
    "Mathematics": "math",
    "Quantitative Biology": "q-bio",
    "Computer Science": "cs",
    "Quantitative Finance": "q-fin",
    "Statistics": "stat",
    "Electrical Engineering and Systems Science": "eess",
    "Economics": "econ",
}

# CONTEXTO DE INVESTIGACIÓN (tema actual: ajuste fino de LLMs MoE)
# Para otro tema: --context / --context-file. Ejemplos en contextos/.
RESEARCH_CONTEXT = """
Topic of the review: FINE-TUNING METHODS FOR LARGE LANGUAGE MODELS (LLMs) BASED ON MIXTURE OF EXPERTS (MoE), with emphasis on parameter-efficient fine-tuning (PEFT).

Relevant (is_relevant = True) if the article proposes, analyses or compares methods to fine-tune or adapt an MoE language model, for example: LoRA or adapter variants applied to MoE LLMs, LoRA-MoE and other mixtures of low-rank adapters, tuning only the router or only some experts, expert specialization or load balancing during fine-tuning, instruction tuning or alignment (RLHF, DPO) of MoE LLMs, PEFT methods designed for sparse or expert-based architectures, or comparisons of PEFT methods on MoE models. Also relevant: surveys and benchmarks on PEFT or fine-tuning that include MoE models. When in doubt, answer True.

Not relevant (is_relevant = False) if it only studies MoE pre-training from scratch, MoE inference or serving systems, hardware acceleration, or quantization and compression without any fine-tuning; if it uses MoE only for non-language models (vision-only, speech-only, reinforcement learning agents); if it studies PEFT only on dense models with no MoE component or discussion; or if it mentions mixture of experts or fine-tuning only in passing.
"""



# Modelo Pydantic para estructurar la respuesta del LLM
class PaperEvaluation(BaseModel):
    is_relevant: bool = Field(
        description="True if the article is relevant to the research context, False otherwise."
    )
    reasoning: str = Field(
        description="Brief justification of why the article is or is not relevant."
    )


# Configuración de Pydantic AI y modelo OpenAIChatModel
provider = OpenAIProvider(
    base_url="http://localhost:1234/v1", api_key="lm-studio"
)
MODEL_NAME = "nvidia/nemotron-3-nano-4b"
model = OpenAIChatModel(MODEL_NAME, provider=provider)
agent = Agent(model=model, output_type=PaperEvaluation)


@agent.system_prompt
def set_evaluator_prompt() -> str:
    return (
        "You are an expert scientific evaluator. Your task is to strictly and objectively analyze the title and abstract of an article "
        "and determine whether it fits the provided research context, providing the reason for your decision."
    )


# ==============================================================================
# MÉTODOS DE PROCESAMIENTO Y CHUNKING SEMÁNTICO DE LATEX (V3)
#
# Mejoras respecto a V2:
#   - Segmentación por pila \begin{x}...\end{x}: un entorno completo = 1 chunk,
#     aunque contenga líneas en blanco o entornos anidados.
#   - Lee \newtheorem / \declaretheorem del preámbulo para resolver alias
#     (thm, lem, defn, rem...) y numeración (compartida / por sección).
#   - `type` + `subtype` (p. ej. math_result/lemma, equation/align).
#   - Campos nuevos: numbered, title, labels, refs, cites, proves, proved_by, part.
#   - Elimina comentarios %, resuelve \input/\include, \appendix, bibitems,
#     ecuaciones display \[ \] y $$ $$, y trocea chunks demasiado largos.
# ==============================================================================
MAX_CHUNK_CHARS = 4000

# alias habituales -> tipo canónico (se usan si el preámbulo no los redefine)
DEFAULT_THEOREM_ALIASES = {
    "theorem": "theorem", "thm": "theorem", "theo": "theorem",
    "lemma": "lemma", "lem": "lemma", "lemm": "lemma",
    "proposition": "proposition", "prop": "proposition", "propo": "proposition",
    "corollary": "corollary", "cor": "corollary", "coro": "corollary",
    "definition": "definition", "def": "definition", "defn": "definition",
    "defi": "definition", "dfn": "definition",
    "remark": "remark", "rem": "remark", "rmk": "remark",
    "example": "example", "ex": "example", "exa": "example", "exmp": "example",
    "conjecture": "conjecture", "conj": "conjecture",
    "claim": "claim", "notation": "notation", "assumption": "assumption",
    "hypothesis": "hypothesis", "observation": "observation", "fact": "fact",
    "problem": "problem", "question": "question", "axiom": "axiom",
    "exercise": "exercise", "property": "property", "condition": "condition",
    "principle": "principle",
}
_KIND_KEYWORDS = sorted(set(DEFAULT_THEOREM_ALIASES.values()))

_MATH_DISPLAY_ENVS = (
    "equation", "align", "alignat", "gather", "multline", "eqnarray",
    "flalign", "displaymath",
)
_STATIC_ENV_TYPES: Dict[str, tuple] = {}
for _e in _MATH_DISPLAY_ENVS:
    _STATIC_ENV_TYPES[_e] = ("equation", _e)
for _e in ("itemize", "enumerate", "description"):
    _STATIC_ENV_TYPES[_e] = ("list", _e)
for _e in ("lstlisting", "verbatim", "Verbatim", "minted"):
    _STATIC_ENV_TYPES[_e] = ("code", _e)
for _e in ("algorithm", "algorithmic", "algorithm2e"):
    _STATIC_ENV_TYPES[_e] = ("algorithm", _e)
_STATIC_ENV_TYPES.update(
    {
        "figure": ("figure", "figure"),
        "wrapfigure": ("figure", "wrapfigure"),
        "table": ("table", "table"),
        "abstract": ("abstract", None),
        "proof": ("proof", None),
        "thebibliography": ("bibliography", "thebibliography"),
    }
)
# entornos donde un [..] inmediato es argumento opcional (título, no contenido)
_OPT_ARG_TYPES = {"math_result", "proof", "figure", "table", "list", "algorithm"}
# entornos cuyo texto del chunk es el contenido interior (sin \begin/\end)
_INNER_TEXT_TYPES = {"math_result", "proof", "abstract"}

_LEVELS = ("chapter", "section", "subsection", "subsubsection", "paragraph", "subparagraph")
_NEWTHM_RE = re.compile(
    r"\\newtheorem(\*?)\s*\{([^}]+)\}\s*(?:\[([^\]]+)\])?\s*"
    r"\{((?:[^{}]|\{[^{}]*\})*)\}\s*(?:\[([^\]]+)\])?"
)
_DECLTHM_RE = re.compile(r"\\declaretheorem\s*(?:\[([^\]]*)\])?\s*\{([^}]+)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_RE = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref|vref|pageref)\*?\{([^}]+)\}")
_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_FRONT_RE = re.compile(
    r"^\\(title|author|date|affiliation|affil|address|email|keywords|"
    r"maketitle|thanks|institute|tableofcontents)\b"
)
_BIB_CMD_RE = re.compile(r"^\\(bibliography|bibliographystyle|printbibliography)\b")
_NOISE_RE = re.compile(
    r"^(\\(label|newpage|clearpage|pagebreak|noindent|vspace\*?|hspace\*?|"
    r"centering|bigskip|medskip|smallskip|appendix|par|FloatBarrier)\b"
    r"(\[[^\]]*\])?(\{[^}]*\})*\s*)+$"
)
_RUNIN_RE = re.compile(
    r"^(?:\\noindent\s*)?\\(?:textbf|emph|textit|textsc)\s*\{\s*"
    r"([A-Za-z][A-Za-z ]{1,30}?)\s*([.:])?\s*\}\s*([.:])?"
)
_RUNIN_WORDS = {k: k for k in _KIND_KEYWORDS}
_RUNIN_WORDS.update({"note": "note", "proof sketch": "proof_sketch",
                     "sketch of proof": "proof_sketch", "proof": "proof"})
_INPUT_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")


# ---------------------------------------------------------------- utilidades
def _strip_comments(text: str) -> str:
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    # entorno `comment` (paquete comment/verbatim): contenido desactivado
    return re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", text, flags=re.S)


# ----------------------------------------- subtipos de párrafo y rol de sección
_ROADMAP_RE = re.compile(
    r"^(?:the (?:rest|remainder) of (?:this|the) (?:paper|article|work|manuscript)"
    r"|(?:this|the) (?:paper|article|work|manuscript) is (?:organi[sz]ed|structured)"
    r"|the (?:paper|article) (?:is )?(?:organi[sz]ed|structured)"
    r"|the outline of (?:this|the) (?:paper|article))",
    re.I,
)
_LEADIN_START_RE = re.compile(
    r"^(?:then|thus|hence|therefore|so|here|we have|we find|we obtain|we get|"
    r"this gives|it follows|proceeding|consequently|in particular|using) ",
    re.I,
)
# arranca a media frase tras una ecuación: se pega a lo anterior
_CONT_START_RE = re.compile(
    r"^(?:where|with|such that|and|which|whose|for|if|since|as|at|in which) ",
    re.I,
)
_NOTATION_RE = re.compile(
    r"\$[^$]+\$\s*(?:is|are|denotes?|represents?|stands? for)\b"
)
_ACK_RE = re.compile(r"acknowledg|funding|data availability", re.I)

_ROLE_PATTERNS = (
    ("acknowledgements", re.compile(r"acknowledg|funding|data availability", re.I)),
    ("introduction", re.compile(r"introduc|motivation|overview", re.I)),
    ("conclusion", re.compile(r"conclu|summary|outlook|future work|final remarks", re.I)),
    ("background", re.compile(
        r"background|preliminar|related work|literature|state of the art|notation|"
        r"review|setting|setup|set-up", re.I)),
    ("results", re.compile(
        r"result|experiment|numeric|simulation|evaluat|validation|application|"
        r"case stud|benchmark|test", re.I)),
    ("discussion", re.compile(r"discussion|limitation", re.I)),
    ("method", re.compile(
        r"method|model|approach|derivation|formulation|framework|theor|analysis|"
        r"algorithm|construction|proof", re.I)),
)


def _section_role(title: Optional[str], appendix: bool) -> Optional[str]:
    if appendix:
        return "appendix"
    if not title:
        return None
    t = _clean_title(title)
    for role, rx in _ROLE_PATTERNS:
        if rx.search(t):
            return role
    return "other"


def _count_rows(eq_text: str) -> int:
    """Nº de líneas de una ecuación multilínea (cuenta los saltos \\\\)."""
    body = re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", "", eq_text)
    rows = [r for r in re.split(r"\\\\(?:\[[^\]]*\])?", body) if r.strip()]
    return max(len(rows), 1)


def _paragraph_subtype(text: str) -> Optional[str]:
    t = text.strip()
    plain = re.sub(r"\s+", " ", t)
    if _ROADMAP_RE.match(plain):
        return "roadmap"
    if re.match(r"^[a-z]", plain) or _CONT_START_RE.match(plain):
        return "continuation"
    if len(plain) < 200 and (
        re.search(r"[,:]$", plain)
        or _LEADIN_START_RE.match(plain)
        or not re.search(r"[.!?]\)?$", plain)
    ):
        return "lead_in"
    if len(_NOTATION_RE.findall(plain)) >= 2:
        return "notation"
    return None


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _read_group(text: str, i: int, open_ch: str = "{", close_ch: str = "}"):
    """Lee un grupo balanceado que empieza en text[i]. Devuelve (contenido, fin)."""
    if i >= len(text) or text[i] != open_ch:
        return None, i
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return None, i


def _find_env_end(text: str, start: int, name: str):
    """Busca el \\end{name} que cierra el entorno (cuenta anidamiento)."""
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    depth = 1
    for m in pat.finditer(text, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    return None


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> List[str]:
    if len(text) <= limit:
        return [text]
    tokens = re.split(r"((?<=[.!?])\s+|\n)", text)
    parts: List[str] = []
    cur = ""
    for tok in tokens:
        if cur and len(cur) + len(tok) > limit:
            parts.append(cur)
            cur = ""
        while len(tok) > limit:
            parts.append(tok[:limit])
            tok = tok[limit:]
        cur += tok
    if cur:
        parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _split_keys(found: List[str]) -> List[str]:
    out: List[str] = []
    for grp in found:
        for k in grp.split(","):
            k = k.strip()
            if k and k not in out:
                out.append(k)
    return out


def _clean_title(title: str) -> str:
    return re.sub(r"\\[A-Za-z]+\s*|[{}]", "", title).strip()


def _kind_from_title(title: str, alias: str) -> str:
    low = _clean_title(title).lower()
    for kind in _KIND_KEYWORDS:
        if kind in low:
            return kind
    if alias in DEFAULT_THEOREM_ALIASES:
        return DEFAULT_THEOREM_ALIASES[alias]
    slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
    return slug or alias


# --------------------------------------------------- preámbulo / teoremas
def _parse_theorem_defs(text: str) -> Dict[str, Dict[str, Any]]:
    defs: Dict[str, Dict[str, Any]] = {
        alias: {
            "kind": kind, "title": kind.capitalize(), "numbered": True,
            "counter": alias, "within": None,
        }
        for alias, kind in DEFAULT_THEOREM_ALIASES.items()
    }
    for m in _NEWTHM_RE.finditer(text):
        star, alias, shared, title, within = m.groups()
        alias = alias.strip()
        defs[alias] = {
            "kind": _kind_from_title(title, alias),
            "title": _clean_title(title) or alias,
            "numbered": not star,
            "counter": shared.strip() if shared else alias,
            "within": within.strip() if within else None,
        }
    for m in _DECLTHM_RE.finditer(text):
        opts, alias = m.group(1) or "", m.group(2).strip()
        nm = re.search(r"name\s*=\s*\{?([^,}\]]+)", opts)
        title = nm.group(1).strip() if nm else alias
        defs[alias] = {
            "kind": _kind_from_title(title, alias),
            "title": _clean_title(title) or alias,
            "numbered": not re.search(r"numbered\s*=\s*no", opts),
            "counter": alias,
            "within": None,
        }
    for alias, info in defs.items():  # contadores compartidos heredan "within"
        root = defs.get(info["counter"])
        if root and info["counter"] != alias and not info["within"]:
            info["within"] = root["within"]
    return defs


def _extract_body(text: str) -> str:
    m = re.search(r"\\begin\{document\}", text)
    body = text[m.end():] if m else text
    end = body.rfind("\\end{document}")
    return body[:end] if end != -1 else body


# ----------------------------------------------------------- segmentación
def _build_event_regex(env_names) -> re.Pattern:
    names = "|".join(re.escape(n) for n in sorted(env_names, key=len, reverse=True))
    return re.compile(
        r"(?P<sec>\\(?P<lvl>" + "|".join(_LEVELS) + r")(?![A-Za-z])(?P<star>\*?)"
        r"[ \t]*(?:\[[^\]\n]*\])?[ \t\n]*\{)"
        r"|(?P<begin>\\begin\{(?P<env>" + names + r")(?P<estar>\*?)\})"
        r"|(?P<disp>(?<!\\)\\\[|(?<!\\)\$\$)"
        r"|(?P<app>\\appendix(?![A-Za-z]))"
        r"|(?P<blank>\n[ \t]*\n)"
    )


def _segment_blocks(body: str, env_types: Dict[str, tuple]) -> List[Dict[str, Any]]:
    event = _build_event_regex(env_types)
    blocks: List[Dict[str, Any]] = []
    pos = 0
    text_start = 0

    def flush(upto: int) -> None:
        seg = body[text_start:upto].strip()
        if seg:
            blocks.append({"kind": "text", "text": seg})

    while True:
        m = event.search(body, pos)
        if not m:
            flush(len(body))
            break

        if m.group("blank"):
            flush(m.start())
            text_start = pos = m.end()

        elif m.group("sec"):
            title, end = _read_group(body, m.end() - 1)
            if title is None:
                pos = m.end()
                continue
            lm = re.match(r"\s*\\label\{([^}]+)\}", body[end:])
            labels = [lm.group(1)] if lm else []
            if lm:
                end += lm.end()
            flush(m.start())
            blocks.append(
                {
                    "kind": "heading", "level": m.group("lvl"),
                    "star": bool(m.group("star")), "title": title.strip(),
                    "labels": labels, "text": body[m.start():end].strip(),
                }
            )
            text_start = pos = end

        elif m.group("begin"):
            base, star = m.group("env"), bool(m.group("estar"))
            name = base + ("*" if star else "")
            ctype = env_types[base][0]
            opt = None
            inner_start = m.end()
            if ctype in _OPT_ARG_TYPES:
                j = _skip_ws(body, m.end())
                if j < len(body) and body[j] == "[":
                    opt_val, j2 = _read_group(body, j, "[", "]")
                    if opt_val is not None:
                        opt, inner_start = opt_val.strip(), j2
            found = _find_env_end(body, m.end(), name)
            if not found:
                pos = m.end()
                continue
            end_start, end_end = found
            flush(m.start())
            blocks.append(
                {
                    "kind": "env", "base": base, "star": star, "opt": opt,
                    "text": body[m.start():end_end].strip(),
                    "inner": body[inner_start:end_start],
                }
            )
            text_start = pos = end_end

        elif m.group("disp"):
            opener = m.group("disp")
            closer = "\\]" if opener == "\\[" else "$$"
            idx = body.find(closer, m.end())
            if idx == -1:
                pos = m.end()
                continue
            flush(m.start())
            blocks.append(
                {"kind": "display", "text": body[m.start(): idx + len(closer)].strip()}
            )
            text_start = pos = idx + len(closer)

        elif m.group("app"):
            flush(m.start())
            blocks.append({"kind": "appendix"})
            text_start = pos = m.end()

    return blocks


# --------------------------------------------------------------- builder
class _ChunkBuilder:
    def __init__(self, arxiv_id, version, thm_defs, env_types):
        self.arxiv_id = arxiv_id
        self.version = version
        self.thm_defs = thm_defs
        self.env_types = env_types
        self.chunks: List[Dict[str, Any]] = []
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.block_index = 0
        self.section: Optional[str] = None
        self.subsection: Optional[str] = None
        self.section_title: Optional[str] = None
        self.sec_counter = 0
        self.subsec_counter = 0
        self.appendix = False
        self.counters: Dict[str, int] = {}
        self.label_to_chunk: Dict[str, str] = {}
        self.result_by_name: Dict[str, str] = {}
        self.last_result: Optional[str] = None
        self.role_override: Optional[str] = None

    # -- emisión ----------------------------------------------------------
    def emit(self, ctype, subtype, text, label=None, title=None, numbered=None,
             labels=None, proves=None, split=True) -> Optional[str]:
        text = text.strip()
        if not text:
            return None
        parts = _split_long(text) if split else [text]
        if labels is None:
            labels = _split_keys(_LABEL_RE.findall(text))
        sec_str = f"sec{self.section}" if self.section else "sec0"
        sub_str = (
            f"_sub{self.subsection.replace('.', '_')}" if self.subsection else ""
        )
        first_id = None
        for i, part in enumerate(parts, 1):
            cid = f"{self.arxiv_id}_{self.version}_{sec_str}{sub_str}_b{self.block_index}"
            chunk = {
                "chunk_id": cid,
                "arxiv_id": self.arxiv_id,
                "version": self.version,
                "section": self.section,
                "subsection": self.subsection,
                "section_title": self.section_title,
                "section_role": self.role_override
                or _section_role(self.section_title, self.appendix),
                "type": ctype,
                "subtype": subtype,
                "label": label,
                "title": title,
                "numbered": numbered,
                "labels": labels,
                "refs": _split_keys(_REF_RE.findall(part)),
                "cites": _split_keys(_CITE_RE.findall(part)),
                "proves": proves,
                "text": part,
                "block_index": self.block_index,
                "part": f"{i}/{len(parts)}" if len(parts) > 1 else None,
            }
            self.chunks.append(chunk)
            self.by_id[cid] = chunk
            self.block_index += 1
            if first_id is None:
                first_id = cid
        for lb in labels:
            self.label_to_chunk[lb] = first_id
        return first_id

    # -- numeración -------------------------------------------------------
    def _next_number(self, info) -> str:
        key = info["counter"]
        self.counters[key] = self.counters.get(key, 0) + 1
        n = self.counters[key]
        if info["within"] == "section" and self.section:
            return f"{self.section}.{n}"
        if info["within"] == "subsection" and self.subsection:
            return f"{self.subsection}.{n}"
        return str(n)

    def _reset_counters(self, level: str) -> None:
        for info in self.thm_defs.values():
            if info["within"] == level or (level == "section" and info["within"] == "subsection"):
                self.counters[info["counter"]] = 0

    # -- manejadores ------------------------------------------------------
    def handle_heading(self, b) -> None:
        lvl, title, star = b["level"], b["title"], b["star"]
        label = title
        numbered = not star
        subtype = lvl
        if lvl in ("chapter", "section"):
            self.role_override = None
        elif _ACK_RE.search(_clean_title(title)):
            # \paragraph{Acknowledgements} etc.: es un bloque de agradecimientos
            subtype = "acknowledgements"
            self.role_override = "acknowledgements"
        if lvl == "section":
            self.last_result = None
            if star:
                self.section, self.subsection = None, None
            else:
                self.sec_counter += 1
                self.subsec_counter = 0
                self.section = (
                    chr(ord("A") + self.sec_counter - 1)
                    if self.appendix and self.sec_counter <= 26
                    else str(self.sec_counter)
                )
                self.subsection = None
                self._reset_counters("section")
                prefix = "Appendix" if self.appendix else "Section"
                label = f"{prefix} {self.section}: {title}"
            self.section_title = title
        elif lvl == "subsection":
            if not star:
                self.subsec_counter += 1
                self.subsection = (
                    f"{self.section}.{self.subsec_counter}"
                    if self.section else str(self.subsec_counter)
                )
                self._reset_counters("subsection")
                label = f"Subsection {self.subsection}: {title}"
        else:
            label = f"{lvl.capitalize()}: {title}"
        self.emit("heading", subtype, b["text"], label=label, title=title,
                  numbered=numbered, labels=b["labels"], split=False)

    def handle_text(self, b) -> None:
        text = b["text"]
        if _NOISE_RE.match(text):
            return
        if not re.search(r"[A-Za-z]{2}", re.sub(r"\\[A-Za-z]+", "", text)):
            return
        if _FRONT_RE.match(text):
            self._emit_frontmatter(text)
        elif _BIB_CMD_RE.match(text):
            self.emit("bibliography", "command", text)
        else:
            # Rótulo explícito escrito a mano: \textbf{Remark.} ... (lista cerrada)
            m = _RUNIN_RE.match(text)
            sub = title = None
            if m:
                word = m.group(1).strip().lower()
                if (m.group(2) or m.group(3)) and word in _RUNIN_WORDS:
                    sub, title = _RUNIN_WORDS[word], m.group(1).strip()
            if sub is None:
                sub = _paragraph_subtype(text)
            self.emit("paragraph", sub, text, title=title)

    def _emit_frontmatter(self, text: str) -> None:
        """Divide \\title/\\author/\\affiliation... en un chunk cada uno."""
        kinds = {
            "title": "title", "author": "authors", "affiliation": "affiliation",
            "affil": "affiliation", "address": "affiliation",
            "institute": "affiliation", "email": "email", "keywords": "keywords",
            "date": "date", "thanks": "thanks",
        }
        rx = re.compile(
            r"\\(title|author|affiliation|affil|address|institute|email|keywords|"
            r"date|thanks)\*?(?:\[[^\]]*\])?\s*\{"
        )
        found, pos = [], 0
        while True:
            m = rx.search(text, pos)
            if not m:
                break
            content, end = _read_group(text, m.end() - 1)
            if content is None:
                pos = m.end()
                continue
            found.append((kinds[m.group(1)], text[m.start():end]))
            pos = end
        if not found:
            self.emit("frontmatter", None, text)
            return
        for sub, piece in found:
            self.emit("frontmatter", sub, piece, split=False)

    def handle_display(self, b) -> None:
        self.emit("equation", "display", b["text"], numbered=False, split=False)

    def _resolve_proof_target(self, opt: Optional[str]) -> Optional[str]:
        if opt:
            for key in _split_keys(_REF_RE.findall(opt)):
                if key in self.label_to_chunk:
                    return self.label_to_chunk[key]
            m = re.search(r"([A-Za-z]+)[~\s]+(\d+(?:\.\d+)*|[A-Z]\.\d+)", opt)
            if m:
                hit = self.result_by_name.get(f"{m.group(1)} {m.group(2)}".lower())
                if hit:
                    return hit
        return self.last_result

    def handle_env(self, b) -> None:
        base, star, opt = b["base"], b["star"], b["opt"]
        ctype, sub = self.env_types[base]
        text = b["text"]
        inner = b["inner"].strip()
        out_text = inner if ctype in _INNER_TEXT_TYPES else text
        env_labels = None
        if ctype in ("math_result", "proof"):
            # la etiqueta va al campo `labels`, no se deja suelta en el texto
            env_labels = _split_keys(_LABEL_RE.findall(inner))
            out_text = re.sub(r"\\label\{[^}]+\}\s*", "", out_text).strip()

        if ctype == "math_result":
            info = self.thm_defs[base]
            numbered = (not star) and info["numbered"]
            name = info["title"]
            number = self._next_number(info) if numbered else None
            label = name + (f" {number}" if number else "")
            if opt:
                label += f" ({opt})"
            cid = self.emit(ctype, sub, out_text, label=label, title=opt,
                            numbered=numbered, labels=env_labels)
            if cid:
                if number:
                    self.result_by_name[f"{name} {number}".lower()] = cid
                    self.result_by_name[f"{sub} {number}".lower()] = cid
                self.last_result = cid

        elif ctype == "proof":
            target = self._resolve_proof_target(opt)
            label = "Proof" + (f" ({opt})" if opt else "")
            self.emit(ctype, sub, out_text, label=label, title=opt, proves=target,
                      labels=env_labels)

        elif ctype == "equation":
            self.emit(ctype, sub, out_text, numbered=not star, split=False)
            self.chunks[-1]["n_rows"] = _count_rows(out_text)

        elif ctype in ("figure", "table"):
            caption = None
            idx = text.find("\\caption")
            if idx != -1:
                j = idx + len("\\caption")
                if j < len(text) and text[j] == "*":
                    j += 1
                j = _skip_ws(text, j)
                if j < len(text) and text[j] == "[":
                    _, j = _read_group(text, j, "[", "]")
                j = _skip_ws(text, j)
                caption, _ = _read_group(text, j)
                caption = caption.strip() if caption else None
            body_text = (caption or out_text) if ctype == "figure" else out_text
            self.emit(ctype, sub, body_text, title=caption, numbered=not star,
                      labels=_split_keys(_LABEL_RE.findall(text)))

        elif ctype == "abstract":
            self.emit(ctype, sub, out_text, label="Abstract")

        elif ctype == "bibliography":
            inner = re.sub(r"^\s*\{[^{}]*\}", "", inner)  # argumento {99} del entorno
            for entry in re.split(r"(?=\\bibitem)", inner):
                entry = entry.strip()
                if not entry:
                    continue
                km = re.match(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", entry)
                self.emit("bibliography", "bibitem", entry,
                          label=km.group(1) if km else None, labels=[])

        else:  # list, code, algorithm
            self.emit(ctype, sub, out_text, title=opt)

    def finish(self) -> List[Dict[str, Any]]:
        for ch in self.chunks:
            if ch["proves"] and ch["proves"] in self.by_id:
                tgt = self.by_id[ch["proves"]]
                tgt.setdefault("proved_by", [])
                if ch["chunk_id"] not in tgt["proved_by"]:
                    tgt["proved_by"].append(ch["chunk_id"])
        for ch in self.chunks:
            if ch["type"] == "math_result":
                ch.setdefault("proved_by", [])
        return self._merge_fragments()

    def _merge_fragments(self) -> List[Dict[str, Any]]:
        """Fusiona fragmentos de enlace con la ecuación a la que pertenecen.

        - `lead_in` (p. ej. "Then,") se antepone a la ecuación siguiente.
        - `continuation` (empieza en minúscula: "where ...") se añade al chunk
          anterior si es una ecuación o un párrafo de la misma sección.
        El chunk absorbente conserva su type/subtype y recibe `merged_ids`
        (los chunk_id absorbidos) y `merged_text_roles`.
        """
        out: List[Dict[str, Any]] = []
        carry: Optional[Dict[str, Any]] = None  # lead_in pendiente

        def absorb(host, frag, before: bool) -> None:
            host["text"] = (
                frag["text"] + "\n" + host["text"] if before
                else host["text"] + "\n" + frag["text"]
            )
            host.setdefault("merged_ids", []).append(frag["chunk_id"])
            host.setdefault("merged_roles", []).append(frag["subtype"])
            host["refs"] = _split_keys(host["refs"] + frag["refs"])
            host["cites"] = _split_keys(host["cites"] + frag["cites"])

        for ch in self.chunks:
            is_frag = ch["type"] == "paragraph" and ch["part"] is None
            if carry is not None:
                same = carry["section"] == ch["section"] and carry["subsection"] == ch["subsection"]
                if ch["type"] == "equation" and same:
                    absorb(ch, carry, before=True)
                else:
                    out.append(carry)
                carry = None
            if is_frag and ch["subtype"] == "lead_in":
                carry = ch
                continue
            if is_frag and ch["subtype"] == "continuation" and out:
                prev = out[-1]
                if (
                    prev["type"] in ("equation", "paragraph")
                    and prev["part"] is None
                    and prev["section"] == ch["section"]
                    and prev["subsection"] == ch["subsection"]
                ):
                    absorb(prev, ch, before=False)
                    continue
            out.append(ch)
        if carry is not None:
            out.append(carry)
        for ch in out:
            self.by_id[ch["chunk_id"]] = ch
        return out


def chunk_latex_document(
    latex_content: str, arxiv_id: str, version: str = "v1"
) -> List[Dict[str, Any]]:
    """Segmenta el contenido de un documento LaTeX en fragmentos semánticos (chunks)."""
    text = _strip_comments(latex_content)
    thm_defs = _parse_theorem_defs(text)
    env_types = dict(_STATIC_ENV_TYPES)
    for alias, info in thm_defs.items():
        if alias not in _STATIC_ENV_TYPES:
            env_types[alias] = ("math_result", info["kind"])

    builder = _ChunkBuilder(arxiv_id, version, thm_defs, env_types)
    for block in _segment_blocks(_extract_body(text), env_types):
        kind = block["kind"]
        if kind == "heading":
            builder.handle_heading(block)
        elif kind == "env":
            builder.handle_env(block)
        elif kind == "display":
            builder.handle_display(block)
        elif kind == "appendix":
            builder.appendix = True
            builder.sec_counter = 0
            builder.section = builder.subsection = None
        else:
            builder.handle_text(block)
    return builder.finish()


# ------------------------------------------------- lectura del código fuente
def _find_tex_file(files: Dict[str, str], name: str) -> Optional[str]:
    n = name.strip().replace("\\", "/")
    if n.startswith("./"):
        n = n[2:]
    for cand in (n, n + ".tex"):
        for key in files:
            if key == cand or key.endswith("/" + cand):
                return key
    return None


def _expand_inputs(
    files: Dict[str, str], key: str, seen: Optional[set] = None, depth: int = 0
) -> str:
    seen = seen or set()
    if key in seen or depth > 10:
        return ""
    seen = seen | {key}

    def repl(m: re.Match) -> str:
        target = _find_tex_file(files, m.group(1))
        return "\n\n" + _expand_inputs(files, target, seen, depth + 1) + "\n\n" if target else ""

    return _INPUT_RE.sub(repl, files[key])


def _inject_bbl(latex: str, bbl_files: Dict[str, str]) -> str:
    """Si la bibliografía vive en un .bbl (BibTeX), la incrusta en su sitio."""
    if not bbl_files or "\\begin{thebibliography}" in latex:
        return latex
    bbl = next(
        (v for v in bbl_files.values() if "\\begin{thebibliography}" in v), None
    )
    if not bbl:
        return latex
    new, n = re.subn(r"\\bibliography\s*\{[^}]*\}", lambda _m: "\n\n" + bbl + "\n\n", latex, count=1)
    if n:
        return new
    end = latex.rfind("\\end{document}")
    return latex[:end] + "\n\n" + bbl + "\n\n" + latex[end:] if end != -1 else latex + "\n\n" + bbl


def _assemble_latex(files: Dict[str, str]) -> str:
    """Escoge el fichero principal y expande \\input/\\include en orden."""
    files = {k: _strip_comments(v) for k, v in files.items()}
    bbl_files = {k: v for k, v in files.items() if k.lower().endswith(".bbl")}
    files = {k: v for k, v in files.items() if not k.lower().endswith(".bbl")}
    mains = [k for k, v in files.items() if "\\begin{document}" in v]
    if mains:
        # El que más contenido tiene ya expandidos sus \input: así una plantilla de la
        # revista incluida en el código no gana al fichero principal, que suele ser corto.
        expanded = {k: _expand_inputs(files, k) for k in mains}
        return _inject_bbl(max(expanded.values(), key=len), bbl_files)
    return _inject_bbl("\n\n".join(files[k] for k in sorted(files)), bbl_files)


def process_latex_source_file(
    source_path: str, arxiv_id: str, version: str
) -> List[Dict[str, Any]]:
    """Extrae el contenido .tex del paquete tar.gz descargado y genera los chunks."""
    if not source_path or not os.path.exists(source_path):
        return []

    files: Dict[str, str] = {}
    try:
        if tarfile.is_tarfile(source_path):
            with tarfile.open(source_path, "r:*") as tar:
                for member in tar.getmembers():
                    if member.isfile() and member.name.lower().endswith((".tex", ".bbl")):
                        f = tar.extractfile(member)
                        if f:
                            name = member.name.replace("\\", "/").lstrip("./")
                            files[name] = f.read().decode("utf-8", errors="ignore")
        else:
            try:  # arXiv a veces sirve un único .tex comprimido con gzip
                with gzip.open(source_path, "rb") as g:
                    raw = g.read()
            except OSError:
                with open(source_path, "rb") as f:
                    raw = f.read()
            if raw[:4] == b"%PDF":  # arXiv sin fuentes LaTeX: devuelve el PDF
                logger.warning(f"  └─ [{arxiv_id}] El 'source' es un PDF, sin LaTeX.")
                return []
            files["main.tex"] = raw.decode("utf-8", errors="ignore")
    except Exception as e:
        logger.error(f"  └─ [{arxiv_id}] Error al leer el código LaTeX: {e}")
        return []

    full_latex = _assemble_latex(files)
    if not full_latex.strip():
        return []

    return chunk_latex_document(full_latex, arxiv_id=arxiv_id, version=version)


def rechunk_existing(root_dir: str) -> None:
    """Regenera chunks_v3.json de todos los source.tar.gz ya descargados (sin LLM)."""
    from collections import Counter

    # Recorre subcarpetas: <raíz>/<id>/ (antiguo) y <raíz>/<fuente>/<id>/
    folders = sorted(d for d, _, files in os.walk(root_dir) if "source.tar.gz" in files)
    for folder in folders:
        name = os.path.basename(folder)
        src = os.path.join(folder, "source.tar.gz")
        m = re.match(r"^(.+?)(v\d+)?$", name)
        arxiv_id, version = m.group(1), (m.group(2) or "v1")
        chunks = process_latex_source_file(src, arxiv_id, version)
        if not chunks:
            logger.warning(f"[{name}] sin chunks")
            continue
        with open(os.path.join(folder, "chunks_v3.json"), "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        stats = Counter(
            f"{c['type']}/{c['subtype']}" if c["subtype"] else c["type"] for c in chunks
        )
        logger.info(f"[{name}] {len(chunks)} chunks: {dict(stats.most_common())}")


# ==============================================================================
# FUNCIONES AUXILIARES DE DESCARGA Y ARCHIVOS (I/O BLOQUEANTE A HILOS SEPARADOS)
# ==============================================================================
def _download_pdf_sync(paper, target_dir):
    if not getattr(paper, "pdf_url", None):
        return None
    paper_id = paper.get_short_id().replace("/", "_")
    paper_folder = os.path.join(target_dir, paper_id)
    os.makedirs(paper_folder, exist_ok=True)

    pdf_path = os.path.join(paper_folder, "document.pdf")
    if not pdfs.is_pdf(pdf_path):
        part = pdf_path + ".part"
        try:
            urllib.request.urlretrieve(paper.pdf_url, part)
        except Exception as e:
            logger.error(f"  └─ [{paper_id}] Error downloading PDF: {e}")
            if os.path.exists(part):
                os.remove(part)
            return None
        # Algunas webs responden con una página (p. ej. anti-bots) en vez del PDF.
        if not pdfs.is_pdf(part):
            os.remove(part)
            logger.warning(f"  └─ [{paper_id}] La respuesta no es un PDF; no se guarda")
            return None
        os.replace(part, pdf_path)
        logger.debug(f"[{paper_id}] PDF descargado")
    return pdf_path


async def download_pdf(paper, target_dir):
    return await asyncio.to_thread(_download_pdf_sync, paper, target_dir)


def _download_tar_sync(paper, target_dir):
    # Solo arXiv publica fuentes LaTeX descargables
    if getattr(paper, "source", "arxiv") != "arxiv":
        return None
    paper_id = paper.get_short_id().replace("/", "_")
    source_url = paper.entry_id.replace("/abs/", "/src/")
    paper_folder = os.path.join(target_dir, paper_id)
    source_path = os.path.join(paper_folder, "source.tar.gz")
    os.makedirs(paper_folder, exist_ok=True)

    if not os.path.exists(source_path):
        try:
            urllib.request.urlretrieve(source_url, source_path)
            logger.debug(f"[{paper_id}] fuentes LaTeX descargadas")
        except Exception as e:
            logger.warning(
                f"  └─ [{paper_id}] Error downloading source tar.gz: {e}"
            )
            return None
    return source_path


async def download_tar(paper, target_dir):
    return await asyncio.to_thread(_download_tar_sync, paper, target_dir)


def generate_json_metadata(
    paper,
    pdf_path: str | None = None,
    source_path: str | None = None,
    evaluation: PaperEvaluation | None = None,
    paper_folder: str | None = None,
):
    if paper_folder is None:
        paper_folder = (
            os.path.dirname(pdf_path)
            if pdf_path
            else (os.path.dirname(source_path) if source_path else ".")
        )
    os.makedirs(paper_folder, exist_ok=True)
    raw_id = paper.get_short_id()

    match = re.match(r"^(.+?)(v\d+)?$", raw_id)
    if match:
        arxiv_id = match.group(1)
        version = match.group(2) if match.group(2) else "v1"
    else:
        arxiv_id = raw_id
        version = "v1"

    metadata = {
        "arxiv_id": arxiv_id,
        "version": version,
        "title": paper.title.replace("\n", " ").strip(),
        "authors": [author.name for author in paper.authors],
        "abstract": paper.summary.replace("\n", " ").strip(),
        "categories": paper.categories,
        "published": (
            paper.published.strftime("%Y-%m-%d") if paper.published else None
        ),
        "updated": (
            paper.updated.strftime("%Y-%m-%d") if paper.updated else None
        ),
        "abs_url": paper.entry_id,
        "pdf_url": paper.pdf_url,
        "doi": paper.doi if paper.doi else None,
        "local_pdf": (
            os.path.relpath(pdf_path, BASE_DIR)
            if pdf_path and os.path.exists(pdf_path)
            else None
        ),
        "local_source": (
            os.path.relpath(source_path, BASE_DIR)
            if source_path and os.path.exists(source_path)
            else None
        ),
        "source": getattr(paper, "source", "arxiv"),
        "found_in": getattr(paper, "found_in", None) or [getattr(paper, "source", "arxiv")],
        "language": "en",
        "ingested_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "llm_evaluation": (
            {
                "is_relevant": evaluation.is_relevant,
                "reasoning": evaluation.reasoning,
            }
            if evaluation
            else None
        ),
    }

    json_path = os.path.join(paper_folder, "metadata.json")
    with open(json_path, mode="w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.debug(f"[{arxiv_id}] metadata.json en {json_path}")
    return json_path, arxiv_id, version


# ==============================================================================
# FUENTES DE BÚSQUEDA
# ==============================================================================
# Cada fuente devuelve objetos con la misma interfaz que arxiv.Result
# (get_short_id, title, summary, authors, categories, published, updated,
# entry_id, pdf_url, doi), así el resto del pipeline no cambia.
# Solo arXiv publica fuentes LaTeX; las demás fuentes aportan metadatos y
# abstract (y PDF solo si la fuente da una URL abierta).
#
# Claves de API (variables de entorno o fichero .env en el directorio actual):
#   ELSEVIER_API_KEY    Science Direct  https://dev.elsevier.com
#   ELSEVIER_INSTTOKEN  (opcional) token institucional de Elsevier
#   IEEE_API_KEY        IEEE Xplore     https://developer.ieee.org
#   SPRINGER_API_KEY    Springer Nature https://dev.springernature.com
# ==============================================================================
SOURCES = ("arxiv", "sciencedirect", "ieee", "springer")
SOURCE_KEYS = {
    "sciencedirect": "ELSEVIER_API_KEY",
    "ieee": "IEEE_API_KEY",
    "springer": "SPRINGER_API_KEY",
}
DEFAULT_KEYWORDS = ["fine-tuning", "large language models", "mixture of experts"]
HTTP_TIMEOUT = 30
HTTP_HEADERS = {"User-Agent": "protoV3/1.0 (script de busqueda academica)"}
PAGE_PAUSE = 0.5  # segundos entre peticiones, para respetar los límites de las APIs
NO_LIMIT = sys.maxsize  # sin --max-results se recogen todos los resultados
NETWORK_WAITS = (5, 15, 30, 60)  # esperas ante cortes de red o errores 5xx


class PaperRecord:
    """Artículo de cualquier fuente con la misma interfaz que arxiv.Result."""

    def __init__(self, source, paper_id, title, summary="", authors=None,
                 categories=None, published=None, updated=None, entry_id="",
                 pdf_url=None, doi=None):
        self.source = source
        self._id = paper_id
        self.title = (title or "").strip()
        self.summary = (summary or "").strip()
        self.authors = [SimpleNamespace(name=a) for a in (authors or []) if a]
        self.categories = categories or []
        self.published = published
        self.updated = updated
        self.entry_id = entry_id or ""
        self.pdf_url = pdf_url or None
        self.doi = doi or None

    def get_short_id(self):
        return self._id


class PartialResults(RuntimeError):
    """Una fuente falló a mitad de la paginación; conserva lo ya obtenido."""

    def __init__(self, papers, error):
        super().__init__(f"{error} (se conservan {len(papers)} resultados)")
        self.papers = papers


def mentions_any(text, terms):
    """True si el texto contiene alguno de los términos (espacio y guion equivalen)."""
    for term in terms:
        words = [re.escape(w) for w in re.split(r"[\s-]+", term.strip()) if w]
        if words and re.search(
            r"(?<!\w)" + r"[\s-]+".join(words) + r"s?(?!\w)", text, re.IGNORECASE
        ):
            return True
    return False


def _make_id(source, raw):
    """Id seguro para usar como nombre de carpeta: <fuente>_<doi o id>."""
    return f"{source}_" + re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw))


def _parse_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d")
    except ValueError:
        m = re.match(r"(\d{4})", str(value))
        return datetime(int(m.group(1)), 1, 1) if m else None


def arxiv_query(keywords):
    conditions = []
    for kw in (k.strip() for k in keywords if k and k.strip()):
        if " " in kw and not (kw.startswith('"') and kw.endswith('"')):
            conditions.append(f'abs:"{kw}"')
        else:
            conditions.append(f"abs:{kw}")
    return "(" + " AND ".join(conditions) + ")" if conditions else "all:*"


def describe_query(source, keywords):
    """La consulta exacta que se envía a cada fuente, como parámetro=valor."""
    if source == "arxiv":
        return f"search_query={arxiv_query(keywords)}"
    parameter = {"ieee": "querytext", "springer": "q", "sciencedirect": "qs"}.get(source)
    return f"{parameter}={_bool_query(keywords)}" if parameter else ""


def search_arxiv(keywords, max_results):
    query = arxiv_query(keywords)
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=None if max_results >= NO_LIMIT else max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers = []
    for paper in client.results(search):
        papers.append(paper)
        ui.status(f"        recogidos {len(papers)}...")
    return papers


def load_env_file(path=".env"):
    """Carga líneas CLAVE=valor de un .env sin pisar variables ya definidas."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_env():
    """Busca .env en la carpeta actual, la del proyecto y la de los scripts."""
    for folder in (os.getcwd(), BASE_DIR, SCRIPT_DIR):
        load_env_file(os.path.join(folder, ".env"))


def load_config(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            config = json.load(f)
    except OSError as e:
        raise SystemExit(f"No se puede leer la configuración {path}: {e}")
    except ValueError as e:
        raise SystemExit(f"{path} no es un JSON válido: {e}")
    unknown = sorted(set(config) - CONFIG_KEYS)
    if unknown:
        raise SystemExit(
            f"Claves desconocidas en {path}: {', '.join(unknown)}. "
            f"Válidas: {', '.join(sorted(CONFIG_KEYS))}"
        )
    return config


def apply_config(args):
    """Completa con el fichero de configuración lo que no se dio por consola."""
    path = args.config or CONFIG_FILE
    if not args.config and not os.path.isfile(path):
        config = {}
    else:
        config = load_config(path)
    args.name = args.name or config.get("nombre")
    args.keywords = args.keywords or config.get("palabras_clave")
    if not args.context and not args.context_file and config.get("contexto"):
        args.context_file = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(path)), config["contexto"]
        ))
        if not os.path.isfile(args.context_file):
            raise SystemExit(f"No existe el fichero de contexto {args.context_file}")
    if args.no_require:
        args.require = None
    else:
        args.require = args.require or config.get("filtro_previo") or None
    if args.max_results is None:
        args.max_results = config.get("max_resultados")
    args.zotero = not args.no_zotero and (args.zotero or bool(config.get("zotero")))
    return args


def _http_json(url, headers=None, body=None, method=None, retries=2):
    """Pide JSON. No registra la URL completa porque puede llevar la clave."""
    hdrs = {**HTTP_HEADERS, **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    parts = urllib.parse.urlsplit(url)
    label = f"{parts.netloc}{parts.path}"
    rate_tries = network_tries = 0
    while True:
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (OSError, http.client.HTTPException) as e:
            if not isinstance(e, urllib.error.HTTPError):
                # Corte de red, DNS o tiempo agotado: esperar y reintentar.
                if network_tries < len(NETWORK_WAITS):
                    wait = NETWORK_WAITS[network_tries]
                    network_tries += 1
                    logger.warning(f"Fallo de red con {parts.netloc}; reintento en {wait} s")
                    ui.status(f"        sin conexión con {parts.netloc}; reintento en {wait} s...")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Sin conexión con {label}: {e}") from None
            if e.code == 429 and rate_tries < retries:
                rate_tries += 1
                time.sleep(5 * rate_tries)
                continue
            if e.code >= 500 and network_tries < len(NETWORK_WAITS):
                time.sleep(NETWORK_WAITS[network_tries])
                network_tries += 1
                continue
            hint = {
                401: "clave no válida",
                403: "sin permiso (revisa la clave o el plan)",
                429: "límite de peticiones alcanzado",
            }.get(e.code, "")
            raise RuntimeError(f"HTTP {e.code} en {label} {hint}".strip()) from None


def _require_key(env_name, source):
    key = os.environ.get(env_name)
    if not key:
        logger.warning(f"[{source}] Falta la variable {env_name}; se omite esta fuente.")
    return key


def _bool_query(keywords):
    """k1 AND "frase de k2" AND ... (sintaxis común a IEEE, Springer y Elsevier)."""
    parts = []
    for kw in (k.strip() for k in keywords if k and k.strip()):
        parts.append(f'"{kw}"' if " " in kw and not kw.startswith('"') else kw)
    return " AND ".join(parts)


def _to_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def search_ieee(keywords, max_results):
    """IEEE Xplore Metadata API. Hasta 200 registros por petición."""
    api_key = _require_key("IEEE_API_KEY", "ieee")
    if not api_key:
        return []
    papers = []
    start = 1
    while len(papers) < max_results:
        params = urllib.parse.urlencode({
            "querytext": _bool_query(keywords),
            "max_records": min(200, max_results - len(papers)),
            "start_record": start,
            "sort_field": "publication_year",
            "sort_order": "desc",
            "apikey": api_key,
        })
        try:
            data = _http_json(
                f"https://ieeexploreapi.ieee.org/api/v1/search/articles?{params}"
            )
        except Exception as e:
            if not papers:
                raise
            raise PartialResults(papers, e)
        articles = data.get("articles") or []
        if not articles:
            break
        for a in articles:
            doi = a.get("doi") or None
            raw = doi or a.get("article_number")
            if not raw:
                continue
            year = a.get("publication_year")
            open_access = str(a.get("access_type", "")).upper() == "OPEN_ACCESS"
            papers.append(PaperRecord(
                source="ieee",
                paper_id=_make_id("ieee", raw),
                title=a.get("title"),
                summary=a.get("abstract") or "",
                authors=[x.get("full_name") for x in
                         (a.get("authors") or {}).get("authors", [])],
                categories=[a["publication_title"]] if a.get("publication_title") else [],
                published=_parse_date(f"{year}-01-01" if year else None),
                entry_id=a.get("html_url") or "",
                pdf_url=a.get("pdf_url") if open_access else None,
                doi=doi,
            ))
        start += len(articles)
        ui.status(f"        recogidos {len(papers)}...")
        if start > _to_int(data.get("total_records")):
            break
        time.sleep(PAGE_PAUSE)
    return papers[:max_results]


def search_springer(keywords, max_results):
    """Springer Nature Meta API v2. El plan Basic admite 25 registros por petición."""
    api_key = _require_key("SPRINGER_API_KEY", "springer")
    if not api_key:
        return []
    papers = []
    start = 1
    while len(papers) < max_results:
        params = urllib.parse.urlencode({
            "q": _bool_query(keywords),
            "p": min(25, max_results - len(papers)),
            "s": start,
            "api_key": api_key,
        })
        try:
            data = _http_json(f"https://api.springernature.com/meta/v2/json?{params}")
        except Exception as e:
            if not papers:
                raise
            raise PartialResults(papers, e)
        records = data.get("records") or []
        if not records:
            break
        for r in records:
            doi = r.get("doi") or None
            raw = doi or r.get("identifier")
            if not raw:
                continue
            urls = r.get("url") or []
            pdf = None
            if str(r.get("openaccess", "")).lower() == "true":
                pdf = next((u.get("value") for u in urls if u.get("format") == "pdf"), None)
            html = next((u.get("value") for u in urls if u.get("format") == "html"), None)
            papers.append(PaperRecord(
                source="springer",
                paper_id=_make_id("springer", raw),
                title=r.get("title"),
                summary=r.get("abstract") or "",
                authors=[c.get("creator") for c in r.get("creators") or []],
                categories=[r["publicationName"]] if r.get("publicationName") else [],
                published=_parse_date(r.get("publicationDate")),
                entry_id=html or (urls[0].get("value") if urls else ""),
                pdf_url=pdf,
                doi=doi,
            ))
        start += len(records)
        total = _to_int(((data.get("result") or [{}])[0]).get("total"))
        ui.status(f"        recogidos {len(papers)} de {total}...")
        if start > total:
            break
        time.sleep(PAGE_PAUSE)
    return papers[:max_results]


def _sciencedirect_abstract(doi, headers):
    """La búsqueda de Science Direct no devuelve abstract; se pide por DOI."""
    if not doi:
        return ""
    url = (
        "https://api.elsevier.com/content/article/doi/"
        f"{urllib.parse.quote(doi, safe='/')}?view=META_ABS"
    )
    try:
        data = _http_json(url, headers=headers)
    except Exception as e:
        logger.warning(f"[sciencedirect] Sin abstract para {doi}: {e}")
        return ""
    core = (data.get("full-text-retrieval-response") or {}).get("coredata") or {}
    return re.sub(r"\s+", " ", core.get("dc:description") or "").strip()


ABSTRACT_CACHE = None  # registro.Registry mientras dura una ejecución


def _remember_abstract(paper):
    if ABSTRACT_CACHE and paper.summary:
        ABSTRACT_CACHE.add(doi=paper.doi, title=paper.title, source=paper.source,
                           source_id=paper.get_short_id(), abstract=paper.summary)


def search_sciencedirect(keywords, max_results):
    """Elsevier ScienceDirect Search API v2 (PUT) + abstract por DOI."""
    api_key = _require_key("ELSEVIER_API_KEY", "sciencedirect")
    if not api_key:
        return []
    headers = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
    insttoken = os.environ.get("ELSEVIER_INSTTOKEN")
    if insttoken:
        headers["X-ELS-Insttoken"] = insttoken

    papers = []
    offset = 0
    error = None
    while len(papers) < max_results:
        body = {
            "qs": _bool_query(keywords),
            "display": {
                "offset": offset,
                "show": min(100, max_results - len(papers)),
                "sortBy": "date",
            },
        }
        try:
            data = _http_json(
                "https://api.elsevier.com/content/search/sciencedirect",
                headers=headers, body=body, method="PUT",
            )
        except Exception as e:
            if not papers:
                raise
            error = e
            break
        results = data.get("results") or []
        if not results:
            break
        for r in results:
            doi = r.get("doi") or None
            raw = doi or r.get("pii")
            if not raw:
                continue
            papers.append(PaperRecord(
                source="sciencedirect",
                paper_id=_make_id("sciencedirect", raw),
                title=r.get("title"),
                authors=[a.get("name") for a in r.get("authors") or []],
                categories=[r["sourceTitle"]] if r.get("sourceTitle") else [],
                published=_parse_date(r.get("publicationDate") or r.get("loadDate")),
                entry_id=r.get("uri") or "",
                doi=doi,
            ))
        offset += len(results)
        ui.status(f"        recogidos {len(papers)} de {_to_int(data.get('resultsFound'))}...")
        if offset >= _to_int(data.get("resultsFound")):
            break
        time.sleep(PAGE_PAUSE)

    papers = papers[:max_results]
    cached = 0
    for n, p in enumerate(papers, start=1):
        p.summary = ABSTRACT_CACHE.abstract(p.doi) if ABSTRACT_CACHE else ""
        if p.summary:
            cached += 1
            continue
        ui.status(f"        descargando abstracts {n}/{len(papers)}...")
        p.summary = _sciencedirect_abstract(p.doi, headers)
        _remember_abstract(p)  # se guarda al momento, por si se interrumpe
        if n % 100 == 0:
            logger.info(f"[sciencedirect] abstracts {n}/{len(papers)}")
        time.sleep(PAGE_PAUSE)
    if cached:
        ui.line(f"        {cached} abstracts ya guardados de otras sesiones")
    # Segunda pasada para los abstracts que fallaron por problemas puntuales.
    missing = [p for p in papers if p.doi and not p.summary]
    if missing and len(missing) < len(papers):
        logger.info(f"[sciencedirect] Reintentando {len(missing)} abstracts")
        for p in missing:
            p.summary = _sciencedirect_abstract(p.doi, headers)
            _remember_abstract(p)
            time.sleep(PAGE_PAUSE)
    if error:
        raise PartialResults(papers, error)
    return papers


SEARCHERS = {
    "arxiv": search_arxiv,
    "sciencedirect": search_sciencedirect,
    "ieee": search_ieee,
    "springer": search_springer,
}


def parse_source_choice(text):
    """Convierte "1", "1,4", "arxiv springer" o "t" en fuentes; None si no es válido."""
    tokens = [t for t in re.split(r"[,;\s]+", text.strip().lower()) if t]
    if not tokens:
        return None
    if len(tokens) == 1 and tokens[0] in ("t", "todas", "all"):
        return list(SOURCES)
    chosen = []
    for token in tokens:
        if token.isdigit() and 1 <= int(token) <= len(SOURCES):
            source = SOURCES[int(token) - 1]
        elif token in SOURCES:
            source = token
        else:
            return None
        if source not in chosen:
            chosen.append(source)
    return chosen


def choose_sources(ask=input, show=print):
    """Menú inicial para elegir una, varias o todas las fuentes."""
    show("\n=== protoV3: ¿dónde quieres buscar? ===\n")
    for number, source in enumerate(SOURCES, start=1):
        key = SOURCE_KEYS.get(source)
        if not key:
            note = "no necesita clave"
        elif os.environ.get(key):
            note = "clave configurada"
        else:
            note = f"FALTA {key}"
        show(f"  {number}) {resultados.source_label(source):<16} {note}")
    show("  t) Todas")
    show("  s) Salir\n")
    while True:
        try:
            answer = ask("Elige (por ejemplo 1, o 1,4, o t): ")
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nCancelado.")
        if answer.strip().lower() in ("s", "salir"):
            raise SystemExit("Cancelado.")
        chosen = parse_source_choice(answer)
        if chosen:
            show("Fuentes elegidas: "
                 + ", ".join(resultados.source_label(s) for s in chosen) + "\n")
            return chosen
        show("Opción no válida. Escribe números separados por comas, t o s.")


def resolve_sources(value):
    if not value or value.strip().lower() == "all":
        return list(SOURCES)
    chosen = [s.strip().lower() for s in value.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in SEARCHERS]
    if unknown:
        raise SystemExit(
            f"Fuentes desconocidas: {unknown}. Opciones: {', '.join(SOURCES)} o all"
        )
    return chosen


def _dedupe_keys(paper):
    """Claves por las que dos resultados se consideran el mismo artículo."""
    keys = []
    if paper.doi:
        keys.append("doi:" + paper.doi.lower())
    title = re.sub(r"[^a-z0-9]+", "", paper.title.lower())
    if title:
        keys.append("title:" + title)
    return keys


def collect_papers(sources, keywords, max_results, status=None):
    """Busca en cada fuente elegida y une los repetidos (por DOI o título).

    Cada artículo devuelto lleva `found_in`: las fuentes donde apareció; la primera
    es la que se usa para guardarlo. Si se pasa `status`, se anota por fuente si
    la búsqueda fue bien, falló o se omitió por falta de clave.
    """
    seen = {}
    collected = []
    for number, src in enumerate(sources, start=1):
        note = ""
        label = "       "
        started = time.time()
        ui.line()
        ui.line(f"  ({number}/{len(sources)}) {resultados.source_label(src)}")
        ui.line(f"        consulta: {describe_query(src, keywords)}")
        ui.status("        buscando...")
        try:
            results = SEARCHERS[src](keywords, max_results)
        except PartialResults as e:
            logger.error(f"[{src}] Búsqueda incompleta: {e}")
            if status is not None:
                status[src] = f"parcial: {e}"
            results = e.papers
            note = f"  (incompleta: {short_error(e)})"
        except Exception as e:
            logger.error(f"[{src}] Error en la búsqueda: {e}")
            if status is not None:
                status[src] = f"error: {e}"
            ui.line(f"{label} ERROR: {short_error(e)}")
            continue
        key_name = SOURCE_KEYS.get(src)
        if not results and key_name and not os.environ.get(key_name):
            if status is not None:
                status[src] = f"omitida: falta {key_name}"
            ui.line(f"{label} omitida: falta {key_name}")
        else:
            empty = sum(1 for p in results if not (p.summary or "").strip())
            if empty:
                note += f"  ({empty} sin abstract)"
            ui.line(f"{label} {len(results)} resultados en "
                    f"{duration(time.time() - started)}{note}")
        for paper in results:
            keys = _dedupe_keys(paper)
            original = next((seen[k] for k in keys if k in seen), None)
            if original is not None:
                if src not in original.found_in:
                    original.found_in.append(src)
            else:
                paper.found_in = [src]
                collected.append(paper)
            for k in keys:
                seen.setdefault(k, original if original is not None else paper)
    return collected


def parse_args():
    parser = argparse.ArgumentParser(
        description="Busca, filtra con LLM y descarga artículos (protoV3)."
    )
    parser.add_argument(
        "--sources",
        help="Fuentes separadas por coma, o 'all'. Disponibles: " + ", ".join(SOURCES)
             + ". Sin este argumento aparece un menú (si no hay terminal, arxiv).",
    )
    parser.add_argument(
        "--keywords", nargs="+",
        help="Palabras clave o frases (todas deben aparecer, AND)",
    )
    parser.add_argument("--max-results", type=int,
                        help="Máximo de resultados por fuente (por defecto, sin límite)")
    parser.add_argument("--context",
                        help="Criterio de relevancia para el LLM (por defecto RESEARCH_CONTEXT)")
    parser.add_argument("--context-file",
                        help="Fichero de texto con el criterio de relevancia para el LLM")
    parser.add_argument("--name",
                        help="Nombre de la búsqueda (carpeta de resultados y colección de Zotero)")
    parser.add_argument("--zotero", action="store_true",
                        help="Al terminar, enviar los resultados a Zotero (debe estar abierto)")
    parser.add_argument("--require", nargs="+",
                        help="Filtro previo sin LLM: descarta artículos cuyo título y abstract "
                             "no contengan ninguno de estos términos")
    parser.add_argument("--config",
                        help="Fichero JSON con los parámetros (por defecto busqueda.json)")
    parser.add_argument("--no-zotero", action="store_true",
                        help="No enviar a Zotero aunque la configuración lo pida")
    parser.add_argument("--no-require", action="store_true",
                        help="Sin filtro previo aunque la configuración lo defina")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar también en pantalla el detalle del log")
    parser.add_argument("--no-rag", action="store_true",
                        help="En protoRag: no generar chunks desde PDF ni rehacer el índice "
                             "al terminar")
    parser.add_argument("--reevaluar", action="store_true",
                        help="Volver a evaluar con el LLM los artículos ya revisados")
    return parser.parse_args()


# ==============================================================================
# EVALUACIÓN ASÍNCRONA Y PROCESAMIENTO
# ==============================================================================
async def download_relevant(paper_obj, record, evaluation, target_dir):
    """Descarga un artículo relevante en <target_dir>/<fuente>/<id>/ y genera sus chunks."""
    paper_id = record["id"]
    source_dir = os.path.join(target_dir, record["source"])
    pdf_path = await download_pdf(paper_obj, source_dir)
    source_path = await download_tar(paper_obj, source_dir)
    folder = os.path.join(source_dir, paper_id.replace("/", "_"))
    record["folder"] = os.path.abspath(folder)
    record["pdf_path"] = os.path.abspath(pdf_path) if pdf_path else None

    _, arxiv_id, version = generate_json_metadata(
        paper_obj,
        pdf_path=pdf_path,
        source_path=source_path,
        evaluation=evaluation,
        paper_folder=folder,
    )

    # Generar y guardar chunks semánticos RAG si existe el código LaTeX
    if source_path:
        chunks = await asyncio.to_thread(
            process_latex_source_file, source_path, arxiv_id, version
        )
        if chunks:
            chunks_path = os.path.join(os.path.dirname(source_path), "chunks_v3.json")
            with open(chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
            logger.debug(f"[{paper_id}] {len(chunks)} chunks en {chunks_path}")


async def evaluate_and_download_paper(
    paper_obj, record, context, semaphore, target_dir, on_verdict=None
):
    """Evalúa un artículo, lo descarga si es relevante y rellena su registro.

    on_verdict(record) se llama en cuanto el LLM decide, antes de descargar.
    """
    async with semaphore:
        paper_id = record["id"]
        title = record["title"]
        abstract = record["abstract"]

        evaluation_prompt = f"""
        [RESEARCH CONTEXT]
        {context}

        [ARTICLE TO EVALUATE]
        ID: {paper_id}
        Title: {title}
        Abstract: {abstract}
        """

        try:
            result = await agent.run(evaluation_prompt)
            evaluation = getattr(
                result, "data", getattr(result, "output", None)
            )

            if isinstance(evaluation, PaperEvaluation):
                record["relevant"] = evaluation.is_relevant
                record["reason"] = evaluation.reasoning
                if on_verdict:
                    on_verdict(record)
                if evaluation.is_relevant and paper_obj:
                    await download_relevant(paper_obj, record, evaluation, target_dir)
            else:
                record["reason"] = "El LLM no devolvió una evaluación válida"

        except Exception as e:
            logger.error(f"[{paper_id}] Error during evaluation: {e}")
            if record["relevant"] is None:
                record["reason"] = f"Error: {e}"

    return record


def after_search(args):
    """En protoRag, tras la búsqueda: PDF puestos a mano, chunks desde PDF e índice.

    Lo hace automatico.py, que solo existe en protoRag; en protoV3 suelto no hace nada.
    """
    if args.no_rag or importlib.util.find_spec("automatico") is None:
        return
    import automatico
    automatico.run(zotero=args.zotero, show=ui.line)


# ==============================================================================
# FLUJO PRINCIPAL ASÍNCRONO
# ==============================================================================
async def main(args=None):
    global ABSTRACT_CACHE
    load_env()
    args = args or parse_args()
    registry = registro.Registry(os.path.join(output_dir, "registro.sqlite"))
    ABSTRACT_CACHE = registry
    try:
        await run_search(args, registry)
    finally:
        ABSTRACT_CACHE = None
        registry.close()


async def run_search(args, registry):
    global RESEARCH_CONTEXT
    if args.context_file:
        with open(args.context_file, encoding="utf-8") as f:
            RESEARCH_CONTEXT = f.read()
    elif args.context:
        RESEARCH_CONTEXT = args.context
    keywords = args.keywords or DEFAULT_KEYWORDS
    sources = resolve_sources(args.sources or "arxiv")

    status = {}
    run_start = time.time()
    imported = registry.import_runs(
        os.path.join(output_dir, "busquedas"), BASE_DIR, MODEL_NAME
    )
    if imported:
        ui.line(f"Registro: {imported} veredictos recuperados de búsquedas anteriores")
    ui.step(1, "BÚSQUEDA (el LLM aún no trabaja)")
    papers = collect_papers(sources, keywords, args.max_results or NO_LIMIT, status=status)

    name = args.name or " ".join(keywords)
    run_dir = resultados.make_run_dir(output_dir, name)
    info = {
        "name": name,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "keywords": keywords,
        "sources": sources,
        "queries": {source: describe_query(source, keywords) for source in sources},
        "max_results": args.max_results or "sin límite",
        "status": status,
        "context_file": (os.path.relpath(args.context_file, BASE_DIR)
                         if args.context_file else None),
        "require": args.require,
    }
    records = [resultados.new_record(p) for p in papers]
    if args.require:
        terms = ", ".join(args.require)
        for record in records:
            # Sin abstract no se puede saber: lo decide el LLM con el título.
            if record["abstract"] and not mentions_any(
                f"{record['title']} {record['abstract']}", args.require
            ):
                record.update(
                    relevant=False, filtered=True,
                    reason=f"Descartado sin LLM: ni título ni abstract mencionan {terms}",
                )
    candidates = [(p, r) for p, r in zip(papers, records) if not r["filtered"]]

    # Registro: lo ya revisado con el mismo criterio y modelo no se vuelve a evaluar.
    context_id = registro.context_hash(RESEARCH_CONTEXT)
    info.update(context_hash=context_id, model=MODEL_NAME)
    pending, missing_files = [], []
    for paper, record in candidates:
        record["uid"] = registry.add(
            doi=record["doi"], title=record["title"], source=record["source"],
            source_id=record["id"], abstract=record["abstract"])
        previous = (None if args.reevaluar
                    else registry.verdict(record["uid"], context_id, MODEL_NAME))
        if previous is None:
            pending.append((paper, record))
            continue
        record["relevant"], record["reason"], record["reviewed"] = previous
        if record["relevant"]:
            folder, pdf_path = registry.files(record["uid"])
            if folder and os.path.isfile(os.path.join(folder, "metadata.json")):
                record["folder"], record["pdf_path"] = folder, pdf_path
            else:
                missing_files.append((paper, record))
    reviewed = len(candidates) - len(pending)

    resultados.save_run(run_dir, info, records)
    ui.step(2, "FILTRO PREVIO Y REGISTRO (sin LLM)")
    ui.line(f"        {len(records)} artículos sin repetidos")
    if args.require:
        ui.line(f"        términos del filtro: {', '.join(args.require)}")
        ui.line(f"        {len(records) - len(candidates)} descartados por el filtro")
    if reviewed:
        old_yes = sum(1 for _, r in candidates if r["reviewed"] and r["relevant"])
        ui.line(f"        {reviewed} ya revisados en sesiones anteriores "
                f"({old_yes} relevantes): no se vuelven a evaluar")
    ui.line(f"        {len(pending)} nuevos para el LLM")

    if missing_files:
        ui.line(f"        descargando {len(missing_files)} relevantes ya revisados "
                "que no tienen ficheros")
        for number, (paper, record) in enumerate(missing_files, start=1):
            ui.status(f"        descarga {number}/{len(missing_files)}...")
            try:
                await download_relevant(
                    paper, record,
                    PaperEvaluation(is_relevant=True, reasoning=record["reason"]),
                    output_dir)
                registry.save_files(record["uid"], record["folder"], record["pdf_path"])
            except Exception as e:
                logger.error(f"[{record['id']}] Error al descargar: {e}")

    def remember(record):
        registry.save_verdict(record["uid"], context_id, MODEL_NAME,
                              record["relevant"], record["reason"])

    semaphore = asyncio.Semaphore(4)
    start_time = time.time()

    tasks = [
        evaluate_and_download_paper(
            paper_obj=paper,
            record=record,
            context=RESEARCH_CONTEXT,
            semaphore=semaphore,
            target_dir=output_dir,
            on_verdict=remember,
        )
        for paper, record in pending
    ]

    total = len(pending)
    ui.step(3, f"EVALUACIÓN CON EL LLM ({total} artículos nuevos; "
               "solo se listan los relevantes)")
    if total:
        ui.status(f"        0/{total}  esperando las primeras respuestas...")
    else:
        ui.line("        nada nuevo que evaluar")

    # Se guarda según van llegando, para no perder evaluaciones si se interrumpe.
    yes = no = failed = 0
    for done, task in enumerate(asyncio.as_completed(tasks), start=1):
        record = await task
        if record["folder"]:
            registry.save_files(record["uid"], record["folder"], record["pdf_path"])
        verdict = {True: "RELEVANTE", False: "rechazado", None: "SIN EVALUAR"}[
            record["relevant"]]
        # El log guarda una línea por artículo, con el motivo.
        logger.info(f"[{done}/{total}] {verdict} | {record['id']} | {record['title']} "
                    f"| {' '.join(record['reason'].split())}")
        if record["relevant"] is True:
            yes += 1
            ui.line(f"  + [{done}/{total}] {record['title'][:75]}  "
                    f"[{resultados.source_label(record['source'])}]", log=False)
        elif record["relevant"] is False:
            no += 1
        else:
            failed += 1
            if failed == 1:
                ui.line("  AVISO: un artículo no se pudo evaluar. ¿Está LM Studio en "
                        f"marcha con el modelo cargado? {short_error(record['reason'])}")
        left = (time.time() - start_time) / done * (total - done) / 60
        ui.status(f"        {done}/{total} ({done * 100 // total} %) · relevantes {yes} "
                  f"· rechazados {no}"
                  + (f" · sin evaluar {failed}" if failed else "")
                  + f" · quedan ~{left:.0f} min")
        if done % 10 == 0:
            resultados.save_run(run_dir, info, records)

    resultados.save_run(run_dir, info, records)
    if total:
        ui.line(f"        {total} evaluados en {duration(time.time() - start_time)}: "
                f"{yes} relevantes, {no} rechazados, {failed} sin evaluar")

    without_pdf = sum(1 for r in records
                      if r["relevant"] is True and not pdfs.is_pdf(r["pdf_path"]))
    if without_pdf:
        ui.line(f"        buscando el PDF de {without_pdf} relevantes por otras vías...")
        counts = pdfs.complete(records, run_dir, output_dir, status=ui.status)
        for record in records:
            if record["relevant"] is True and record["uid"]:
                registry.save_files(record["uid"], record["folder"], record["pdf_path"])
        resultados.save_run(run_dir, info, records)
        ui.line(f"        {counts['obtenidos']} PDF más; {counts['sin_pdf']} sin PDF"
                + (f" (ver {pdfs.PENDING_FILE})" if counts["sin_pdf"] else ""))

    ui.step(4, "RESULTADOS")
    ui.line(f"        {'':<16}encontrados  relevantes  rechazados  sin evaluar")
    for source, s in resultados.source_stats(records, sources).items():
        ui.line(f"        {resultados.source_label(source):<16}{s['encontrados']:>11}"
                f"{s['relevantes']:>12}{s['rechazados']:>12}{s['sin_evaluar']:>13}")
    relevant = [r for r in records if r["relevant"] is True]
    ui.line(f"        Relevantes sin repetidos: {len(relevant)} "
            f"({yes} nuevos en esta sesión)")
    ui.line(f"        {os.path.join(run_dir, 'resultados.csv')}")
    ui.line(f"        {os.path.join(run_dir, 'resumen.md')}")

    if args.zotero:
        ui.line()
        ui.line(f"[{datetime.now():%H:%M:%S}] Enviando a Zotero (debe estar abierto)...")
        try:
            zotero_local.export_run(run_dir)
        except zotero_local.ZoteroError as e:
            logger.error(f"[zotero] {e}")
            ui.line(f"        No se pudo enviar a Zotero: {short_error(e)}")
            ui.line(f"        Para reintentarlo: python zotero_local.py \"{run_dir}\"")

    ui.line()
    ui.line(f"[{datetime.now():%H:%M:%S}] TERMINADO. Tiempo total: "
            f"{duration(time.time() - run_start)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--rechunk":
        # python protoV3.py --rechunk [directorio]  -> re-chunkea sin LLM ni descargas
        setup_logging(os.path.join(BASE_DIR, LOG_NAME), verbose=True)
        rechunk_existing(sys.argv[2] if len(sys.argv) > 2 else output_dir)
    else:
        cli_args = apply_config(parse_args())
        log_path = os.path.join(BASE_DIR, LOG_NAME)
        setup_logging(log_path, verbose=cli_args.verbose)
        logger.info("=" * 30 + " NUEVA EJECUCIÓN " + "=" * 30)
        ui.line(f"Búsqueda: {cli_args.name or 'sin nombre'}")
        ui.line(f"  Palabras clave: {', '.join(cli_args.keywords or DEFAULT_KEYWORDS)}")
        ui.line(f"  Contexto: {cli_args.context_file or cli_args.context or 'el del código'}")
        ui.line(f"  Filtro previo: {', '.join(cli_args.require or []) or 'ninguno'}")
        ui.line(f"  Máximo por fuente: {cli_args.max_results or 'sin límite'}")
        ui.line(f"  Zotero: {'sí' if cli_args.zotero else 'no'}")
        ui.line(f"  Resultados en: {output_dir}")
        ui.line(f"  Detalle (log): {log_path}   Parar: Ctrl+C")
        if not cli_args.sources and sys.stdin.isatty():
            # El menú va antes de asyncio.run para que Ctrl+C lo cancele.
            load_env()
            cli_args.sources = ",".join(choose_sources())
        # Un solo Ctrl+C detiene también la fase de búsqueda (que no es asíncrona).
        def stop(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, stop)
        try:
            asyncio.run(main(cli_args))
            after_search(cli_args)
        except KeyboardInterrupt:
            ui.line("\nInterrumpido. Lo revisado queda en el registro: al volver a "
                    "ejecutar, sigue por donde iba.")
            raise SystemExit(130)