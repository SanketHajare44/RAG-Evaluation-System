<h1 align="center">RAG Evaluation System</h1>

<p align="center">
  Evaluating how top-k retrieval depth affects the quality of a RAG pipeline,<br>
  using LangChain, Google Gemini and DeepEval.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Framework-LangChain-1C3C3C?logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=googlegemini&logoColor=white" alt="Google Gemini" />
  <img src="https://img.shields.io/badge/Evaluation-DeepEval-147D64" alt="DeepEval" />
  <img src="https://img.shields.io/badge/Package%20Manager-uv-DE5FE9" alt="uv" />
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#design-decisions">Design Decisions</a> ·
  <a href="#limitations">Limitations</a>
</p>

<hr>

## TL;DR

I compared top-k retrieval (k = 1, 2, 3) for a RAG pipeline over a single ACL paper, using a **20-question** evaluation set and four DeepEval metrics, with Gemini as both the answer generator and the DeepEval judge.

**All three configurations scored within 0.03 of each other on every metric.** With 20 questions, one question moves an average by up to 0.05, so these differences are smaller than the resolution of the dataset. I treat the configurations as indistinguishable here, and the main value of this repo is the evaluation harness, not a ranking.

## Quickstart

```bash
git clone https://github.com/SanketHajare44/rag-evaluation-system.git
cd rag-evaluation-system
uv sync
echo "GOOGLE_API_KEY=your_key" > .env
uv run python version/v3/eval_runner3.py
uv run python version/v3/eval_all_metrics3.py
```

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), a Google Gemini API key.

## Table of Contents

- [Dataset](#dataset)
- [Pipeline and Architecture](#pipeline-and-architecture)
- [Design Decisions](#design-decisions)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Error Analysis](#error-analysis)
- [Limitations](#limitations)
- [Next Steps](#next-steps)
- [Project Structure](#project-structure)
- [Installation and Configuration](#installation-and-configuration)
- [Running Experiments](#running-experiments)
- [Development](#development)
- [Cost and Runtime](#cost-and-runtime)
- [License](#license)

## Dataset

- **Source document:** `data/pdfs/Penguins_ACL.pdf` (one ACL paper).
- **Evaluation set:** `eval_dataset.jsonl`, **20** question / expected-answer pairs.

The set is small by design, so every question can be inspected manually. The trade-off is limited statistical power (see [Limitations](#limitations)).

## Pipeline and Architecture

```mermaid
flowchart TD
    A["Research Paper PDF"] --> B["PDF Text Extraction (PyMuPDF)"]
    B --> C["Chunking"]
    C --> D["Embeddings"]
    D --> E["InMemoryVectorStore"]

    F["Question"] --> G["RAG Agent"]
    E --> H["Top-k Retrieval"]
    G --> H
    H --> I["Retrieved Context"]
    I --> J["Gemini"]
    J --> K["Generated Answer"]

    L["Eval Dataset"] --> M["Evaluation Runner"]
    K --> M
    I --> M
    M --> O["DeepEval Metrics"]
    O --> Q["Experiment Results"]
    Q --> R["Experiment Comparison"]
```

| Stage                 | Implementation                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------- |
| Extraction            | PyMuPDF (`rag1/file_reader.py`)                                                                          |
| Chunking and indexing | PDF text blocks are extracted as paragraph-sized text chunks (`rag1/file_reader.py`, `rag1/indexing.py`) |
| Embeddings            | Google `gemini-embedding-001`                                                                            |
| Vector store          | LangChain `InMemoryVectorStore`                                                                          |
| Retrieval             | LangChain similarity search; current source uses `k=2` (`rag1/tools.py`)                                 |
| Generation            | Google `gemini-3.5-flash-lite`; temperature not explicitly configured (`rag1/agent.py`)                  |
| Evaluation            | DeepEval with Google `gemini-3.5-flash-lite` as judge                                                    |

## Design Decisions

| Decision           | Choice                    | Reasoning                                                                                                                      |
| ------------------ | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Vector store       | `InMemoryVectorStore`     | Single document, small index, no persistence needed. Avoids running a database for an experiment.                              |
| LLM provider       | Google Gemini             | Uses the Gemini API through LangChain for answer generation and DeepEval for evaluation.                                       |
| Chunking           | PDF text blocks           | Keeps extracted PDF text blocks as paragraph-sized chunks; no token-based chunk size or overlap is configured.                 |
| Correctness metric | `GEval`                   | There is no built-in correctness metric that compares against an expected answer; GEval lets me state the criteria explicitly. |
| k values           | Experiment labels 1, 2, 3 | The saved summaries have inconsistent metadata, and the current retriever source uses `k=2`; see the note in Results.          |
| Dataset size       | 20                        | Small enough to read every answer by hand; too small for fine-grained ranking.                                                 |
| Package manager    | `uv`                      | Fast, reproducible installs from `uv.lock`.                                                                                    |

**GEval correctness criteria:**

> Evaluate the factual correctness of the actual output by comparing it with the expected output. Award a high score when the answer contains all important facts and does not introduce incorrect information. Reduce the score when the answer contains missing key details, factual errors, contradictions, or unsupported claims. A partially correct answer must receive a partial score. An incorrect or irrelevant answer must receive a low score. Do not award a perfect score merely because the answer contains similar words to the expected output.

## Evaluation Metrics

| Metric            | DeepEval class              | What it measures                                     |
| ----------------- | --------------------------- | ---------------------------------------------------- |
| Answer Relevancy  | `AnswerRelevancyMetric`     | Does the answer address the question?                |
| Faithfulness      | `FaithfulnessMetric`        | Is the answer supported by the retrieved context?    |
| Context Relevancy | `ContextualRelevancyMetric` | Is the retrieved context relevant to the question?   |
| Correctness       | `GEval`                     | Does the answer match the expected answer factually? |

All four are LLM-judged, so scores vary between runs.

## Results

Scores are recorded averages over 20 questions from the saved experiment summaries. **One question can move an average by up to 0.05, so small differences should not be read as a reliable ranking.**

| Metric            | k = 3 | k = 2 | k = 1 |
| ----------------- | ----: | ----: | ----: |
| Answer Relevancy  |  1.00 |  1.00 |  0.99 |
| Faithfulness      |  1.00 |  1.00 |  0.99 |
| Context Relevancy |  0.95 |  0.95 |  0.93 |
| Correctness       |  0.97 |  0.97 |  0.98 |

### Sample Output

Output of `uv run python compare_experiment.py`:

<p align="center">
  <img src="screenshots/result.png" alt="Terminal output screenshot from the RAG evaluation project" width="800" />
</p>

**Experiment note:** The summary files do not consistently identify the retrieval depth: v1 records `retriever_k: 3`, v2 records `retriever_k: 1`, and v3 records `retriever_k: 1` despite its experiment name containing `k2`. The current retrieval implementation in `rag1/tools.py` also hard-codes `k=2`. Therefore, the table above represents the saved snapshots as labelled in the original comparison, not a verified controlled comparison of k=1, k=2 and k=3.

### What I take from this

- The saved metric values are close, but the repository does not currently provide enough consistent configuration metadata to conclude that k = 1, 2 and 3 are indistinguishable.
- The saved summaries show context-relevancy values of 0.95, 0.95 and 0.93125. Because retrieval-depth metadata is inconsistent, these values should not be interpreted as evidence of a top-k effect.
- Faithfulness and answer relevancy are near ceiling. This suggests most questions are answerable from a single passage, which means this dataset cannot separate the configurations well.
- I would not select a best retrieval depth from these saved runs. The current implementation uses k = 2, but a controlled rerun is needed before making a comparative claim.

## Error Analysis

The repository contains per-question generated answers, retrieved context, and metric scores in `version/v1/`, `version/v2/`, and `version/v3/` under the corresponding `results*.jsonl` and `evaluated_results*.jsonl` files. A detailed failure analysis is not included because the saved records do not document verified root causes for individual errors.

## Limitations

- **Small dataset (n = 20).** One question moves a score by up to 0.05.
- **Single document.** Results may not generalize to other papers or domains.
- **Same-model-family judge.** Gemini is used for answer generation and DeepEval evaluation, which can introduce evaluator bias.
- **Ceiling effect.** Near-perfect faithfulness and relevancy limit how much the dataset can distinguish configurations.
- **Judge variance.** LLM-based metrics are not deterministic.
- **Limited retrieval experiment.** The source currently fixes retrieval at k=2; the saved experiment metadata is inconsistent. Chunk size and overlap are not configurable, and the experiment does not isolate retrieval depth reliably.

## Next Steps

- Expand to 50+ questions, including multi-hop questions that need several chunks (where k should matter most).
- Use a non-Gemini judge as a cross-check.
- Add retrieval-specific metrics: `ContextualPrecisionMetric` and `ContextualRecallMetric`.
- Sweep chunk size and overlap.
- Try reranking and hybrid (BM25 + embeddings) search.
- Consolidate `version/v1..v3` into one runner with a configurable `--k` argument.
- Convert `tests/metrics/` into real pytest tests.

## Project Structure

```text
rag-evaluation-system/
├── screenshots/
│   └── Screenshot from 2026-12-09 22-01-29.png
├── compare_experiment.py        # compares results across experiments
├── eval_dataset.jsonl           # 20 questions + expected answers
├── experiment_v1.jsonl          # saved experiment summaries
├── experiment_v2.jsonl
├── experiment_v3.jsonl
├── data/pdfs/Penguins_ACL.pdf   # knowledge source
├── pyproject.toml
├── uv.lock
├── src/rag_evaluation_system/
│   ├── __init__.py              # package entry point (currently prints a placeholder greeting)
│   ├── __main__.py              # module entry point
│   ├── config/path.py           # path configuration
│   └── rag1/
│       ├── agent.py             # Gemini-backed LangChain agent and structured answer generation
│       ├── file_reader.py       # PDF text-block extraction and paragraph normalization
│       ├── indexing.py          # Gemini embeddings and in-memory vector indexing
│       ├── objects.py           # Pydantic answer schema
│       ├── prompts.py           # RAG system prompt
│       └── tools.py             # retrieval tool
├── tests/metrics/               # individual DeepEval metric scripts
└── version/
    ├── v1/                      # first saved experiment scripts and outputs
    ├── v2/                      # second saved experiment scripts and outputs
    └── v3/                      # third saved experiment scripts and outputs
```

Each `version/vN/` folder contains an answer-generation runner, a DeepEval metrics script, a summary script, `save_experiment.py`, and generated/evaluated result files. The exact file names vary slightly between versions.

## Installation and Configuration

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv sync
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Make sure `.env` is in `.gitignore` and never committed:

```gitignore
.env
.venv/
__pycache__/
*.pyc
```

**Main dependencies:** `langchain`, `langchain-google-genai`, `deepeval`, `pymupdf`, `pydantic`, `python-dotenv`. Exact versions are pinned in `pyproject.toml` and `uv.lock`.

## Running Experiments

**Run the RAG app:**

```bash
uv run python version/v3/eval_runner3.py
```

**Run the v3 answer-generation and evaluation workflow:**

```bash
uv run python version/v3/eval_runner3.py        # generate answers
uv run python version/v3/eval_all_metrics3.py   # score with DeepEval
uv run python version/v3/evaluation_summary3.py # aggregate
uv run python version/v3/save_experiment.py    # save aggregate metrics
```

The v1 and v2 scripts follow a similar multi-step workflow, but their input/output filenames should be checked before rerunning. The version labels and saved retrieval metadata are not fully consistent with the current `k=2` retrieval implementation.

**Compare experiments:**

```bash
uv run python compare_experiment.py
```

**Run a single metric on its own:**

```bash
uv run python tests/metrics/test_single_eval_answer_relevancy.py
uv run python tests/metrics/test_single_eval_faithfulness.py
uv run python tests/metrics/test_single_eval_context_relevancy.py
uv run python tests/metrics/test_single_eval_answer_correctness.py
```

## Cost and Runtime

- Runtime and API cost have not been formally benchmarked in the repository.
- The v3 answer-generation runner includes retry handling for Gemini rate-limit errors, with exponential backoff.
- The v3 metric-evaluation script includes retry handling for Gemini 503 and 429 errors and pauses between test cases.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.
