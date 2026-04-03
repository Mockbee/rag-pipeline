from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "priceoye_laptops_version_2.csv"
OUTPUT_DIR = ROOT / "artifacts"
DATABASE_PATH = OUTPUT_DIR / "rag_pipeline.db"
DOCS_PATH = OUTPUT_DIR / "documents.jsonl"


def parse_float(value: str) -> float | None:
    if value is None:
        return None
    cleaned = value.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_discount(value: str) -> float | None:
    if not value:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", value)
    return float(match.group(1)) if match else None


def extract_ram_gb(*values: str) -> int | None:
    for value in values:
        if not value:
            continue
        pair_match = re.search(
            r"(\d+)\s*GB\s*[-/]\s*(\d+(?:\.\d+)?)\s*(TB|GB)",
            value,
            flags=re.IGNORECASE,
        )
        if pair_match:
            return int(pair_match.group(1))
        compact_pair_match = re.search(r"\b(\d{1,2})\s*[-/]\s*(\d{2,4})\b", value)
        if compact_pair_match:
            return int(compact_pair_match.group(1))
        match = re.search(r"(\d+)\s*GB", value, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def extract_storage_gb(*values: str) -> int | None:
    for value in values:
        if not value:
            continue
        pair_match = re.search(
            r"(\d+)\s*GB\s*[-/]\s*(\d+(?:\.\d+)?)\s*(TB|GB)",
            value,
            flags=re.IGNORECASE,
        )
        if pair_match:
            amount = float(pair_match.group(2))
            unit = pair_match.group(3).upper()
            return int(amount * 1024) if unit == "TB" else int(amount)
        compact_pair_match = re.search(r"\b(\d{1,2})\s*[-/]\s*(\d{2,4})\b", value)
        if compact_pair_match:
            return int(compact_pair_match.group(2))
        ssd_specific_tb = re.search(r"(\d+(?:\.\d+)?)\s*TB\s*SSD", value, flags=re.IGNORECASE)
        if ssd_specific_tb:
            return int(float(ssd_specific_tb.group(1)) * 1024)
        ssd_specific_gb = re.search(r"(\d+)\s*GB\s*SSD", value, flags=re.IGNORECASE)
        if ssd_specific_gb:
            return int(ssd_specific_gb.group(1))
        ssd_match = re.search(r"(\d+(?:\.\d+)?)\s*TB", value, flags=re.IGNORECASE)
        if ssd_match:
            return int(float(ssd_match.group(1)) * 1024)
        gb_matches = re.findall(r"(\d+)\s*GB", value, flags=re.IGNORECASE)
        if len(gb_matches) >= 2:
            return int(gb_matches[-1])
        gb_match = re.search(r"(\d+)\s*GB", value, flags=re.IGNORECASE)
        if gb_match:
            return int(gb_match.group(1))
    return None


def normalize_brand(value: str) -> str:
    return " ".join(part.capitalize() for part in value.strip().split()) if value else "Unknown"


def build_document(row: dict[str, str]) -> dict[str, Any]:
    name = (row.get("Name") or "").strip()
    brand = normalize_brand(row.get("Brand") or "")
    model = (row.get("Model") or "").strip() or name
    cpu = (row.get("Core") or "").strip()
    ssd = (row.get("SSD") or "").strip()
    discounted_price = parse_float(row.get("Discounted Price") or "")
    actual_price = parse_float(row.get("Actual Price") or "")
    rating = parse_float(row.get("Rating") or "")
    reviews = int(parse_float(row.get("Reviews") or "") or 0)
    discount_pct = parse_discount(row.get("Saving") or "")
    ram_gb = extract_ram_gb(name, ssd, model)
    storage_gb = extract_storage_gb(ssd, name, model)

    text_parts = [
        f"Brand: {brand}",
        f"Name: {name}",
        f"Model: {model}",
    ]
    if cpu:
        text_parts.append(f"Processor: {cpu}")
    if ram_gb is not None:
        text_parts.append(f"RAM: {ram_gb}GB")
    if storage_gb is not None:
        text_parts.append(f"Storage: {storage_gb}GB SSD")
    if discounted_price is not None:
        text_parts.append(f"Discounted price PKR: {discounted_price:.0f}")
    if actual_price is not None:
        text_parts.append(f"Actual price PKR: {actual_price:.0f}")
    if discount_pct is not None:
        text_parts.append(f"Discount percent: {discount_pct:.0f}")
    if rating is not None:
        text_parts.append(f"Rating: {rating:.1f}")
    if reviews:
        text_parts.append(f"Reviews: {reviews}")

    return {
        "id": int(row.get("") or 0),
        "brand": brand,
        "name": name,
        "model": model,
        "processor": cpu or None,
        "ram_gb": ram_gb,
        "storage_gb": storage_gb,
        "discounted_price": discounted_price,
        "actual_price": actual_price,
        "discount_pct": discount_pct,
        "rating": rating,
        "reviews": reviews,
        "document": ". ".join(text_parts),
    }


def load_documents() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [build_document(row) for row in reader]


def write_documents(documents: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with DOCS_PATH.open("w", encoding="utf-8") as handle:
        for doc in documents:
            handle.write(json.dumps(doc, ensure_ascii=True) + "\n")


def create_database(documents: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.executescript(
            """
            DROP TABLE IF EXISTS laptops;
            DROP TABLE IF EXISTS laptop_fts;

            CREATE TABLE laptops (
                id INTEGER PRIMARY KEY,
                brand TEXT NOT NULL,
                name TEXT NOT NULL,
                model TEXT NOT NULL,
                processor TEXT,
                ram_gb INTEGER,
                storage_gb INTEGER,
                discounted_price REAL,
                actual_price REAL,
                discount_pct REAL,
                rating REAL,
                reviews INTEGER NOT NULL,
                document TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE laptop_fts USING fts5(
                name,
                model,
                brand,
                processor,
                document,
                content='laptops',
                content_rowid='id'
            );
            """
        )

        connection.executemany(
            """
            INSERT INTO laptops (
                id, brand, name, model, processor, ram_gb, storage_gb,
                discounted_price, actual_price, discount_pct, rating, reviews, document
            ) VALUES (
                :id, :brand, :name, :model, :processor, :ram_gb, :storage_gb,
                :discounted_price, :actual_price, :discount_pct, :rating, :reviews, :document
            )
            """,
            documents,
        )
        connection.execute(
            """
            INSERT INTO laptop_fts(rowid, name, model, brand, processor, document)
            SELECT id, name, model, brand, COALESCE(processor, ''), document
            FROM laptops
            """
        )
        connection.commit()
    finally:
        connection.close()


def summarize(documents: list[dict[str, Any]]) -> None:
    priced = [doc["discounted_price"] for doc in documents if doc["discounted_price"] is not None]
    print(f"Loaded {len(documents)} laptops")
    if priced:
        print(f"Price range: PKR {min(priced):.0f} - PKR {max(priced):.0f}")
    print(f"Artifacts written to: {OUTPUT_DIR}")


def main() -> None:
    documents = load_documents()
    write_documents(documents)
    create_database(documents)
    summarize(documents)


if __name__ == "__main__":
    main()
