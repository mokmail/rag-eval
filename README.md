# RAG Evaluation Lab

Compare retrieval methods, inspect citations and track token usage and latency across runs. Includes a synthetic churn pilot and separate lexical, dense and hybrid baselines for imported extractive QA.

[Read the architecture guide (PDF, 6 pages)](docs/RAG-Architecture.pdf) for diagrams of the four churn retrieval methods, a worked example and measured benchmark results.

## Start the dashboard

Install uv and start Ollama, then run from the project root:

```sh
uv venv --python 3.12
uv pip sync requirements.txt
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
.venv/bin/python -I studio.py
```

Open http://127.0.0.1:8794/ and click **Run evaluation**. Under **Datasets**, import small QA samples from Hugging Face, Kaggle, GitHub or local files. AI settings default to local Ollama. Remote inference sends prompts and retrieved content to the selected provider and can incur charges. Imported data, traces, settings and logs are excluded from Git.

## Churn retrieval pilot
Run `cd ~/hermes/rag-eval && env -u PYTHONPATH .venv/bin/python run.py` with local Ollama running. Rebuild with `uv venv --python 3.12` then `uv pip sync requirements.txt`. Pull qwen3:1.7b and nomic-embed-text:latest. MODEL can select another installed local tag; N limits questions. Edit cases.json (company, year-quarter, metric, percentage points) and independent expected answers and source IDs. Only customer/logo, gross revenue, net revenue and explicit company names supported. Use synthetic data; traces store full prompts.

Each completed runs/<id>/ has summary.csv, trace.jsonl, model digests, code and fixtures. Use 1798211042114197000 as the initial normalized pilot. Earlier development runs used strict JSON array scoring and are not comparable.

All arms share a short answer prompt and source records. Agentic is a bounded vector search and validation loop, not an LLM planner. Microsoft GraphRAG uses its local relationship context builder with named company seeds, not global community reports. LightRAG uses custom KG ingestion, hybrid retrieval with supplied keywords, and reciprocal rank fusion of chunks and edges. Ontology uses explicit metric aliases, period and company keys, a completeness gate and value validation. Its rules are tailored to the fixture. No arm sees expected answers. Up to four records then eight on retry; ontology retries validation on the same records. Rotating order, warmed models, no cache isolation. Index times exclude manual graph/schema design and text extraction. No currency cost implied.

Verified = ordered numeric values (scalar and percent formatting normalized) plus exact source ID set from retrieved records, or correct clarify/missing with empty citations. Chat tokens per verified = all reported prompt and completion tokens including failures and retries divided by verified cases. Embeddings and index costs separate. Use numeric subset to exclude zero-call gate decisions. No claim about general reasoning, explanations, or minimum token budget. Before publication use unseen, independently labeled documents, larger samples, repeated runs and a context-budget sweep.