import asyncio
import csv
from datetime import datetime
import json
import logging
import os
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

import arxiv
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# Configuración del bucle de eventos para evitar fallos de cierre en Windows
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ==============================================================================
# CONFIGURACIÓN DEL SISTEMA DE LOGS
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("process_rag_v3.log", encoding="utf-8"),
        logging.StreamHandler(),  # Muestra los logs por consola
    ],
)
logger = logging.getLogger(__name__)

# Configuración de directorio de salida
output_dir = "./arxiv_output1"
os.makedirs(output_dir, exist_ok=True)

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

# CONTEXTO DE INVESTIGACIÓN
RESEARCH_CONTEXT = """
Topic of the review: decoding algorithms for CONVOLUTIONAL CODES over (a) finite fields and (b) rings Z/n (for example Z4 or Z_m), on the ERASURE channel (symbols are lost, their positions are known) and on the ERROR channel (symbols are modified).

Relevant (is_relevant = True) if the article studies decoding (decoders, Viterbi, trellis decoding, erasure recovery, error-correcting capability tied to decoding) of convolutional codes over finite fields or over rings Z/n, or the adaptation of such decoders from fields to rings. When in doubt, answer True.

Not relevant (is_relevant = False) if it only constructs codes without any decoding, deals only with block codes, mentions convolutional codes only in passing, or is unrelated (for example convolutional neural networks).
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
model = OpenAIChatModel("nvidia/nemotron-3-nano-4b", provider=provider)
agent = Agent(model=model, output_type=PaperEvaluation)


@agent.system_prompt
def set_evaluator_prompt() -> str:
    return (
        "You are an expert scientific evaluator. Your task is to strictly and objectively analyze the title and abstract of an article "
        "and determine whether it fits the provided research context, providing the reason for your decision."
    )


# ==============================================================================
# FUNCIONES AUXILIARES DE DESCARGA Y ARCHIVOS (I/O BLOQUEANTE A HILOS SEPARADOS)
# ==============================================================================
def _download_pdf_sync(paper, target_dir):
    paper_id = paper.get_short_id().replace("/", "_")
    paper_folder = os.path.join(target_dir, paper_id)
    os.makedirs(paper_folder, exist_ok=True)

    pdf_path = os.path.join(paper_folder, "document.pdf")
    if not os.path.exists(pdf_path):
        try:
            urllib.request.urlretrieve(paper.pdf_url, pdf_path)
            logger.info(f"  ✓ [{paper_id}] PDF downloaded successfully.")
        except Exception as e:
            logger.error(f"  └─ [{paper_id}] Error downloading PDF: {e}")
            return None
    return pdf_path


async def download_pdf(paper, target_dir):
    return await asyncio.to_thread(_download_pdf_sync, paper, target_dir)


def _download_tar_sync(paper, target_dir):
    paper_id = paper.get_short_id().replace("/", "_")
    source_url = paper.entry_id.replace("/abs/", "/src/")
    paper_folder = os.path.join(target_dir, paper_id)
    source_path = os.path.join(paper_folder, "source.tar.gz")

    if not os.path.exists(source_path):
        try:
            urllib.request.urlretrieve(source_url, source_path)
            logger.info(
                f"  ✓ [{paper_id}] LaTeX source downloaded successfully."
            )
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
):
    paper_folder = (
        os.path.dirname(pdf_path)
        if pdf_path
        else (os.path.dirname(source_path) if source_path else ".")
    )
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
            os.path.relpath(pdf_path)
            if pdf_path and os.path.exists(pdf_path)
            else None
        ),
        "local_source": (
            os.path.relpath(source_path)
            if source_path and os.path.exists(source_path)
            else None
        ),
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

    logger.info(f"  ✓ [{arxiv_id}] Metadata JSON generated at: {json_path}")
    return json_path, arxiv_id, version


def save_metadata_csv(papers, target_dir):
    csv_filename = "output1.csv"
    csv_path = os.path.join(target_dir, csv_filename)

    with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "title", "abstract"])

        for paper in papers:
            paper_id = paper.get_short_id()
            title = paper.title.replace("\n", " ").strip()
            abstract = paper.summary.replace("\n", " ").strip()
            writer.writerow([paper_id, title, abstract])

    logger.info(
        f"  ✓ CSV generated successfully: '{csv_path}' ({len(papers)} records)"
    )
    return csv_path


# ==============================================================================
# EVALUACIÓN ASÍNCRONA Y PROCESAMIENTO
# ==============================================================================
async def evaluate_and_download_paper(
    row, paper_obj, context, semaphore, target_dir
):
    async with semaphore:
        paper_id = row["id"]
        title = row["title"]
        abstract = row["abstract"]

        evaluation_prompt = f"""
        [RESEARCH CONTEXT]
        {context}

        [ARTICLE TO EVALUATE]
        ID: {paper_id}
        Title: {title}
        Abstract: {abstract}
        """

        logger.info(f"[{paper_id}] Evaluating with LLM...")

        try:
            result = await agent.run(evaluation_prompt)
            evaluation = getattr(
                result, "data", getattr(result, "output", None)
            )

            if isinstance(evaluation, PaperEvaluation):
                logger.info(
                    f"[{paper_id}] LLM Decision -> Relevant: {evaluation.is_relevant}"
                )
                logger.info(f"[{paper_id}] LLM Reason: {evaluation.reasoning}")

                if evaluation.is_relevant:
                    logger.info(f"[{paper_id}] RELEVANT: {title[:50]}...")
                    if paper_obj:
                        pdf_path = await download_pdf(paper_obj, target_dir)
                        source_path = await download_tar(paper_obj, target_dir)

                        _, arxiv_id, version = generate_json_metadata(
                            paper_obj,
                            pdf_path=pdf_path,
                            source_path=source_path,
                            evaluation=evaluation,
                        )

                else:
                    logger.info(
                        f"[{paper_id}] Not relevant. Skipping download."
                    )

        except Exception as e:
            logger.error(f"[{paper_id}] Error during evaluation: {e}")


# ==============================================================================
# FLUJO PRINCIPAL ASÍNCRONO
# ==============================================================================
async def main():

    #PARÁMETROS DE BÚSQUEDA EN ARXIV
    selected_category = "ALL"
    keywords = ["convolutional codes", "erasure"]
    search_field = "abs"
    max_results = 100

    query_parts = []
    category_code = CATEGORIES.get(selected_category, "")
    if category_code:
        query_parts.append(f"cat:{category_code}*")

    search_field_param = (
        search_field if (search_field and search_field != "all") else "all"
    )
    clean_keywords = [kw.strip() for kw in keywords if kw and kw.strip()]
    if clean_keywords:
        kw_conditions = []
        for kw in clean_keywords:
            if " " in kw and not (kw.startswith('"') and kw.endswith('"')):
                kw_conditions.append(f'{search_field_param}:"{kw}"')
            else:
                kw_conditions.append(f"{search_field_param}:{kw}")
        query_parts.append("(" + " AND ".join(kw_conditions) + ")")

    query_string = " AND ".join(query_parts) if query_parts else "all:*"
    logger.info(f"--> Query sent to arXiv: {query_string}\n")

    client = arxiv.Client()
    search = arxiv.Search(
        query=query_string,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    logger.info("--> Querying arXiv and retrieving metadata...")
    papers = []
    for i, paper in enumerate(client.results(search), start=1):
        papers.append(paper)
        logger.info(f"  [+] ({i}) Retrieved: {paper.title[:50]}...")

    logger.info(
        f"\n✓ Search completed. Total publications found: {len(papers)}\n"
    )

    save_metadata_csv(papers, output_dir)

    csv_file = os.path.join(output_dir, "output1.csv")
    papers_dict = {p.get_short_id(): p for p in papers}

    with open(csv_file, mode="r", encoding="utf-8") as file:
        reader = list(csv.DictReader(file))

    semaphore = asyncio.Semaphore(4)
    start_time = time.time()

    tasks = [
        evaluate_and_download_paper(
            row=row,
            paper_obj=papers_dict.get(row["id"]),
            context=RESEARCH_CONTEXT,
            semaphore=semaphore,
            target_dir=output_dir,
        )
        for row in reader
    ]

    await asyncio.gather(*tasks)

    total_time = time.time() - start_time
    minutes, seconds = divmod(total_time, 60)
    logger.info("\nTotal evaluation and processing time:")
    logger.info(f"{int(minutes)} min {seconds:.2f} s")


if __name__ == "__main__":
    asyncio.run(main())
