# RAG Pipeline

This repo now includes a local retrieval pipeline over the laptop catalog in `data/priceoye_laptops_version_2.csv`.

## What it does

- Cleans and normalizes the CSV with a dependency-light ETL step.
- Writes retrieval-ready documents to `artifacts/documents.jsonl`.
- Builds a local SQLite + FTS5 search index at `artifacts/rag_pipeline.db`.
- Answers natural-language catalog questions with grounded retrieval.
- Prefers a local Ollama model for final answer generation when Ollama is running.
- Optionally uses OpenAI when `OPENAI_API_KEY` is set.

## Run it

Build the artifacts:

```bash
python3 scripts/etl.py
```

Ask a question locally:

```bash
python3 scripts/rag_query.py "best lenovo laptop under 300000 with 16GB RAM"
```

## Local Ollama mode

The query script now checks your local Ollama setup first. In this machine, these models are already present in the Ollama model store:

- `qwen3.5:latest`
- `llama3.1:8b`
- `qwen2.5-coder:1.5b-base`
- `nomic-embed-text:latest`

Default local generation model:

```bash
export OLLAMA_MODEL=qwen3.5:latest
python3 scripts/rag_query.py "apple laptop under 300000"
```

You can switch models if you want:

```bash
export OLLAMA_MODEL=llama3.1:8b
python3 scripts/rag_query.py "best hp laptop with 16GB RAM"
```

If you want OpenAI instead, set:

```bash
export OPENAI_API_KEY=your_key
export OPENAI_MODEL=gpt-4.1-mini
```

If neither Ollama nor OpenAI is available, the script still returns a grounded local answer from retrieved records.
