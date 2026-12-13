# DocuMind AI

Document Q&A over PDFs: hybrid retrieval, two-stage reranking, a corrective-RAG loop (LangGraph), regex guardrails, and answers with file and page citations.

## What it does
Ask a question about the indexed PDFs. The system retrieves the relevant passages, answers using only those passages, and cites file and page. If the answer is not in the documents, it says "Not found in the documents."

## Documents indexed (1133 chunks)
CCS (Leave) Rules 1972, RBI KYC Master Direction, HDFC term policy, Infosys MD&A FY26, Infosys consolidated financial statements FY26.

## Architecture
```
PDF -> PyMuPDF -> recursive chunks (1000 chars, 150 overlap) -> bge-small embeddings -> Qdrant (local)

Question -> input guardrail (regex prompt-injection check)
  -> dense search + BM25 -> RRF fusion (30 candidates)
  -> MiniLM cross-encoder (30 -> 10) -> bge-reranker-base (10 -> 3)
  -> LangGraph grader: relevant? no -> rewrite query -> retrieve again
  -> LLM answer with citations (Groq) -> PII masking -> SQLite log
```

## Results
Retrieval: correct file and page in the top 3, on 27 hand-written questions.

| Setup | Hit rate |
|---|---|
| Dense only | 0.67 (18/27) |
| Hybrid (dense + BM25) | 0.67 (18/27) |
| Hybrid + bge-reranker (10 candidates) | 0.85 (23/27) |
| Hybrid + cascade reranker (30 candidates) | 0.93 (25/27) |

- Out-of-scope questions: 7/7 answered with "Not found" (4 unrelated, 3 close to the documents' topics).
- Faithfulness (RAGAS, LLM judge via Groq): 0.95 average over 10 questions. A deliberately wrong answer scored 0.33.

## What did not work
- Adding a page-title header to every chunk: no improvement, removed.
- Hybrid search alone did not beat dense on this test set. Its value was giving the reranker better candidates (for example the RBI "Officially Valid Document" definition).
- A small reranker alone was fast (about 1.5 s per question) but missed an exact-phrase question that the larger one found.

## Limitations
- The 0.93 number is optimistic: I chose the candidate count after seeing which questions missed, on the same 27 questions.
- The test set is small, and many questions are close to the exact wording in the PDFs.
- The faithfulness judge and the answering model are the same model. One question scored 0.5 in one run and 1.0 in another.
- Tables (Infosys financials) are extracted as plain text and are the weakest area.
- Guardrails are regex-based and will miss reworded attacks.
- A question takes roughly 10 to 40 seconds on a laptop CPU.
- Not implemented: user PDF upload, token-cost tracking, table-aware extraction, public deployment (a Docker image was built and run locally; free hosting was not available).

## Run locally
```
pip install -r requirements.txt
```
Put the PDFs in `data/`, and add `GROQ_API_KEY=...` to a `.env` file.
```
python -m src.ingest            # build the index (one time)
streamlit run app.py            # chat UI
uvicorn api:app --port 8000     # REST API: POST /ask, GET /health
python -m evaluation.eval_retrieval
```
Run only one of Streamlit / the API at a time (local Qdrant allows a single process).
Queries are logged to `logs.db` (SQLite): latency, rewrites, blocked or not.