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

I compared top-k retrieval (k = 1, 2, 3) for a RAG pipeline over a single ACL paper, using a **20-question** evaluation set and four DeepEval metrics, with Gemini as the answer generator and [Gemini / other] as the judge.

**All three configurations scored within 0.03 of each other on every metric.** With 20 questions, one question moves an average by up to 0.05, so these differences are smaller than the resolution of the dataset. I treat the configurations as indistinguishable here, and the main value of this repo is the evaluation harness, not a ranking.

## Quickstart

```bash
git clone https://github.com/SanketHajare44/rag-evaluation-system.git
cd rag-evaluation-system
uv sync
echo "GEMINI_API_KEY=your_key" > .env
uv run rag-evaluation-system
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
- **Origin:** [written by hand / generated with Gemini and manually reviewed].
- **Question types:** [N] single-fact lookups, [N] require combining information from multiple sections.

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

| Stage                 | Implementation                                                         |
| --------------------- | ---------------------------------------------------------------------- |
| Extraction            | PyMuPDF (`rag1/file_reader.py`)                                        |
| Chunking and indexing | [chunk size] tokens/characters, [overlap] overlap (`rag1/indexing.py`) |
| Embeddings            | [embedding model name]                                                 |
| Vector store          | LangChain `InMemoryVectorStore`                                        |
| Retrieval             | Similarity search, top-k, k in {1, 2, 3} (`rag1/tools.py`)             |
| Generation            | [Gemini model name], temperature [value] (`rag1/agent.py`)             |
| Evaluation            | DeepEval with [judge model name] as judge                              |

## Design Decisions

| Decision           | Choice                | Reasoning                                                                                                                      |
| ------------------ | --------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Vector store       | `InMemoryVectorStore` | Single document, small index, no persistence needed. Avoids running a database for an experiment.                              |
| LLM provider       | Google Gemini         | [e.g. free tier / cost / API access].                                                                                          |
| Chunking           | [size / overlap]      | [e.g. keeps a paragraph-sized idea in one chunk].                                                                              |
| Correctness metric | `GEval`               | There is no built-in correctness metric that compares against an expected answer; GEval lets me state the criteria explicitly. |
| k values           | 1, 2, 3               | Small values keep the experiment cheap and make the effect of each extra chunk visible.                                        |
| Dataset size       | 20                    | Small enough to read every answer by hand; too small for fine-grained ranking.                                                 |
| Package manager    | `uv`                  | Fast, reproducible installs from `uv.lock`.                                                                                    |

**GEval correctness criteria:**

> [paste the exact criteria text you pass to GEval]

## Evaluation Metrics

| Metric            | DeepEval class              | What it measures                                     |
| ----------------- | --------------------------- | ---------------------------------------------------- |
| Answer Relevancy  | `AnswerRelevancyMetric`     | Does the answer address the question?                |
| Faithfulness      | `FaithfulnessMetric`        | Is the answer supported by the retrieved context?    |
| Context Relevancy | `ContextualRelevancyMetric` | Is the retrieved context relevant to the question?   |
| Correctness       | `GEval`                     | Does the answer match the expected answer factually? |

All four are LLM-judged, so scores vary between runs.

## Results

Scores are averages over 20 questions[, mean of N runs]. **One question can move an average by up to 0.05, so differences of 0.01 to 0.03 should not be read as a ranking.**

| Metric            | k = 3 | k = 2 | k = 1 |
| ----------------- | ----: | ----: | ----: |
| Answer Relevancy  |  1.00 |  1.00 |  0.99 |
| Faithfulness      |  1.00 |  1.00 |  0.99 |
| Context Relevancy |  0.95 |  0.95 |  0.93 |
| Correctness       |  0.97 |  0.97 |  0.98 |

### Sample Output

Output of `uv run python compare_experiment.py`:

<p align="center">
  <img src="assets/compare_experiment_output.png" alt="Terminal output of compare_experiment.py showing scores for k = 1, 2 and 3" width="800" />
</p>

[Optional but recommended: replace the table and screenshot with mean ± std over 3 to 5 runs per configuration.]

### What I take from this

- **k = 1, 2 and 3 are indistinguishable on this dataset.** Every gap is below the effect of a single question.
- Context relevancy is slightly higher for k ≥ 2. That is plausible (more chunks, more chances to include the right one), but I did not test it with repeated runs, so I don't claim it.
- Faithfulness and answer relevancy are near ceiling. This suggests most questions are answerable from a single passage, which means this dataset cannot separate the configurations well.
- I would not pick a "best" k from this experiment. If forced, k = 2 is a reasonable default: it matches k = 3 on every metric while sending less context to the model.

## Error Analysis

[Add 2 to 3 real examples. Template:]

**Q[id]: "[question]"**

- Expected: [expected answer]
- Got: [generated answer]
- Retrieved: [which chunks, and whether the right one was included]
- Cause: [retrieval miss / chunk split the answer / hallucination / judge disagreement]
- Fix I would try: [e.g. larger chunks, overlap, reranking]

## Limitations

- **Small dataset (n = 20).** One question moves a score by up to 0.05.
- **Single document.** Results may not generalize to other papers or domains.
- **Same-family judge.** [Keep if Gemini judges its own answers: this can bias scores upward. Replace with the real judge model, or delete this bullet, if a different model is used.]
- **Ceiling effect.** Near-perfect faithfulness and relevancy limit how much the dataset can distinguish configurations.
- **Judge variance.** LLM-based metrics are not deterministic.
- **Retrieval depth only.** Chunk size, overlap, embedding model and prompts were held fixed and not studied.

## Next Steps

- Expand to 50+ questions, including multi-hop questions that need several chunks (where k should matter most).
- Use a non-Gemini judge as a cross-check.
- Add retrieval-specific metrics: `ContextualPrecisionMetric` and `ContextualRecallMetric`.
- Sweep chunk size and overlap.
- Try reranking and hybrid (BM25 + embeddings) search.
- Collapse `version/v1..v3` into a single runner: `--k 2`.
- Convert `tests/metrics/` into real pytest tests.

## Project Structure

```text
rag-evaluation-system/
├── assets/
│   └── compare_experiment_output.png  # screenshot used in this README
├── compare_experiment.py        # compares results across experiments
├── eval_dataset.jsonl           # 20 questions + expected answers
├── experiment_v1.jsonl          # saved experiment summaries
├── experiment_v2.jsonl
├── experiment_v3.jsonl
├── data/pdfs/Penguins_ACL.pdf   # knowledge source
├── pyproject.toml
├── uv.lock
├── src/rag_evaluation_system/
│   ├── __main__.py              # package entry point
│   ├── config/path.py           # path configuration
│   └── rag1/
│       ├── agent.py             # RAG agent / answer generation
│       ├── file_reader.py       # PDF text extraction
│       ├── indexing.py          # chunking, embeddings, vector store
│       ├── objects.py           # data objects and schemas
│       ├── prompts.py           # prompts
│       └── tools.py             # retrieval tool
├── tests/metrics/               # single-metric evaluation scripts
└── version/
    ├── v1/                      # k = 1
    ├── v2/                      # k = 2
    └── v3/                      # k = 3
```

Each `version/vN/` folder contains an eval runner, a metrics script, a summary script, `save_experiment.py`, and the generated results files.

## Installation and Configuration

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv sync
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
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
uv run rag-evaluation-system
# or
uv run python -m rag_evaluation_system
```

**Run one experiment (example: v2, k = 2):**

```bash
uv run python version/v2/eval_runner2.py        # generate answers
uv run python version/v2/eval_all_metrics2.py   # score with DeepEval
uv run python version/v2/evaluation_summary2.py # aggregate
```

Use `v1` and `v3` the same way for k = 1 and k = 3.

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

- Full run (generation + 4 metrics, 20 questions): about [X] minutes.
- API calls per configuration: about [N] (generation plus judge calls).
- Rate limits: [note any Gemini free-tier throttling or retries you hit].

## License

[MIT / Apache-2.0 / other]. See `LICENSE`.
