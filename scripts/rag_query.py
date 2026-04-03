from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from glob import glob
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = ROOT / "artifacts" / "rag_pipeline.db"
OLLAMA_MANIFEST_ROOT = Path.home() / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library"


BRANDS = [
    "acer",
    "apple",
    "asus",
    "dell",
    "hp",
    "infinix",
    "lenovo",
]


def ensure_index_exists() -> None:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Missing index at {DATABASE_PATH}. Run `python3 scripts/etl.py` first."
        )


def parse_filters(question: str) -> dict[str, Any]:
    normalized = question.lower()
    filters: dict[str, Any] = {}

    brand_match = next((brand for brand in BRANDS if brand in normalized), None)
    if brand_match:
        filters["brand"] = brand_match.capitalize()

    under_match = re.search(r"(?:under|below|less than)\s+(\d[\d,]*)", normalized)
    if under_match:
        filters["max_price"] = float(under_match.group(1).replace(",", ""))

    over_match = re.search(r"(?:over|above|more than)\s+(\d[\d,]*)", normalized)
    if over_match:
        filters["min_price"] = float(over_match.group(1).replace(",", ""))

    ram_match = re.search(r"(\d+)\s*gb\s*(?:ram)?", normalized)
    if ram_match:
        filters["min_ram_gb"] = int(ram_match.group(1))

    storage_match = re.search(r"(\d+)\s*(tb|gb)\s*(?:ssd|storage)?", normalized)
    if storage_match:
        amount = int(storage_match.group(1))
        if storage_match.group(2) == "tb":
            amount *= 1024
        filters["min_storage_gb"] = amount

    rating_match = re.search(r"rating\s*(?:above|over|at least)?\s*(\d(?:\.\d)?)", normalized)
    if rating_match:
        filters["min_rating"] = float(rating_match.group(1))

    return filters


def build_match_query(question: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
    useful_tokens = [token for token in tokens if len(token) > 1]
    if not useful_tokens:
        return "*"
    return " OR ".join(dict.fromkeys(useful_tokens))


def retrieve(question: str, limit: int = 5) -> list[dict[str, Any]]:
    filters = parse_filters(question)
    match_query = build_match_query(question)

    sql = """
        SELECT
            laptops.id,
            laptops.brand,
            laptops.name,
            laptops.model,
            laptops.processor,
            laptops.ram_gb,
            laptops.storage_gb,
            laptops.discounted_price,
            laptops.actual_price,
            laptops.discount_pct,
            laptops.rating,
            laptops.reviews,
            laptops.document,
            bm25(laptop_fts) AS rank
        FROM laptop_fts
        JOIN laptops ON laptops.id = laptop_fts.rowid
        WHERE laptop_fts MATCH ?
    """

    params: list[Any] = [match_query]
    if "brand" in filters:
        sql += " AND LOWER(laptops.brand) = LOWER(?)"
        params.append(filters["brand"])
    if "max_price" in filters:
        sql += " AND laptops.discounted_price <= ?"
        params.append(filters["max_price"])
    if "min_price" in filters:
        sql += " AND laptops.discounted_price >= ?"
        params.append(filters["min_price"])
    if "min_ram_gb" in filters:
        sql += " AND laptops.ram_gb >= ?"
        params.append(filters["min_ram_gb"])
    if "min_storage_gb" in filters:
        sql += " AND laptops.storage_gb >= ?"
        params.append(filters["min_storage_gb"])
    if "min_rating" in filters:
        sql += " AND COALESCE(laptops.rating, 0) >= ?"
        params.append(filters["min_rating"])

    sql += """
        ORDER BY
            CASE WHEN laptops.rating IS NULL THEN 1 ELSE 0 END,
            rank ASC,
            laptops.discounted_price ASC
        LIMIT ?
    """
    params.append(limit)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(sql, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def render_context(results: list[dict[str, Any]]) -> str:
    lines = []
    for idx, item in enumerate(results, start=1):
        price = f"PKR {item['discounted_price']:.0f}" if item["discounted_price"] else "n/a"
        rating = item["rating"] if item["rating"] is not None else "n/a"
        lines.append(
            f"{idx}. {item['name']} | brand={item['brand']} | processor={item['processor'] or 'n/a'} | "
            f"ram={item['ram_gb'] or 'n/a'}GB | storage={item['storage_gb'] or 'n/a'}GB | "
            f"price={price} | rating={rating} | reviews={item['reviews']}"
        )
    return "\n".join(lines)


def local_answer(question: str, results: list[dict[str, Any]]) -> str:
    if not results:
        return "No matching laptops were found in the indexed catalog."

    lead = results[0]
    lines = [
        f"Best match: {lead['name']} at PKR {lead['discounted_price']:.0f}.",
        "Top retrieved options:",
    ]
    for item in results:
        summary = (
            f"- {item['name']} | {item['brand']} | "
            f"{item['ram_gb'] or 'n/a'}GB RAM | {item['storage_gb'] or 'n/a'}GB storage | "
            f"PKR {item['discounted_price']:.0f}"
        )
        if item["rating"] is not None:
            summary += f" | rating {item['rating']:.1f}"
        lines.append(summary)
    lines.append("Answer generated from local indexed records.")
    return "\n".join(lines)


def list_installed_ollama_models() -> list[str]:
    if not OLLAMA_MANIFEST_ROOT.exists():
        return []

    models: list[str] = []
    for path in glob(str(OLLAMA_MANIFEST_ROOT / "*" / "*")):
        manifest_path = Path(path)
        if manifest_path.is_file():
            models.append(f"{manifest_path.parent.name}:{manifest_path.name}")
    return sorted(models)


def choose_ollama_model() -> str | None:
    configured = os.getenv("OLLAMA_MODEL")
    if configured:
        return configured

    installed = list_installed_ollama_models()
    preferred = [
        "qwen3.5:latest",
        "llama3.1:8b",
        "qwen2.5-coder:1.5b-base",
    ]
    for model in preferred:
        if model in installed:
            return model
    return installed[0] if installed else None


def ollama_answer(question: str, results: list[dict[str, Any]]) -> str | None:
    if not results:
        return None

    model = choose_ollama_model()
    if not model:
        return None

    payload = {
        "model": model,
        "stream": False,
        "prompt": (
            "You are answering catalog questions for a laptop RAG system.\n"
            "Use only the retrieved catalog context below.\n"
            "If the context is insufficient, say that clearly.\n\n"
            f"Question: {question}\n\n"
            f"Catalog context:\n{render_context(results)}"
        ),
    }
    request = urllib.request.Request(
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None

    text = body.get("response")
    return text.strip() if isinstance(text, str) and text.strip() else None


def openai_answer(question: str, results: list[dict[str, Any]]) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not results:
        return None

    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Answer only from the provided catalog context. "
                            "If the context is insufficient, say so plainly."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Question: {question}\n\nCatalog context:\n{render_context(results)}",
                    }
                ],
            },
        ],
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None

    output = body.get("output", [])
    texts: list[str] = []
    for item in output:
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                texts.append(text)
    return "\n".join(texts).strip() or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local laptop RAG index.")
    parser.add_argument("question", help="Natural language question to ask over the catalog.")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of records to retrieve.")
    args = parser.parse_args()

    ensure_index_exists()
    results = retrieve(args.question, limit=args.limit)
    answer = (
        ollama_answer(args.question, results)
        or openai_answer(args.question, results)
        or local_answer(args.question, results)
    )
    print(answer)
    print("\nRetrieved context:")
    print(render_context(results) if results else "No rows retrieved.")


if __name__ == "__main__":
    main()
