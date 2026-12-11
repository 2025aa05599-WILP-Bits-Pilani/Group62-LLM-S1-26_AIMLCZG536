# Group 62 — Assignment 1B: Domain LLM Adaptation & Production Optimization

**Course:** Large Language Models for Generative AI (S1-26_AIMLCZG536), BITS Pilani WILP
**Variant:** V3, Regulatory Compliance Q&A Assistant (banking regulation: Basel III / BCBS corpus)
**Site:** https://2025aa05599-wilp-bits-pilani.github.io/Group62-LLM-S1-26_AIMLCZG536/

Domain PDFs → cleaned corpus → instruction dataset → QLoRA fine-tuning → decoding strategies → speculative decoding → 4-bit quantization → cost per 1M tokens.

## Deliverables

| # | Deliverable | File |
|---|---|---|
| 1 | Python notebook with outputs (Parts A–C) | `LLM_Assignment_1B_Group62.ipynb` |
| 2 | HTML export of the executed notebook | `LLM_Assignment_1B_Group62.html` (also at `docs/notebook.html`) |
| 3 | Fine-tuning dataset | `instruction_dataset.jsonl` |
| 4 | Cleaned domain text files | `domain_corpus/*.txt` |

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (bf16 baseline, 4-bit NF4 for QLoRA and Part C) |
| Draft model | `Qwen/Qwen2.5-0.5B-Instruct` (same tokenizer) |
| Adapter | Adapter B (Balanced): r=16, α=32, `q_proj`, `v_proj` |
| Hardware | Google Colab T4, ₹3.50/hr |

## Corpus (8 BCBS publications, more than 300 pages)
See `data/sources.json`: Basel III capital framework (bcbs189), LCR (bcbs238), NSFR (d295), leverage ratio (bcbs270), finalising post-crisis reforms (d424), BCBS 239 (bcbs239), Core Principles (bcbs230), AML/CFT guidelines (d505). The notebook downloads them and cleans them in four steps: boilerplate stripping, length filter, MD5 + Jaccard deduplication, and a `langdetect` English filter.

## Instruction dataset
51 pairs: 25 factual, 15 procedural, 11 comparative, covering all 8 documents. Each pair has `instruction`, `response`, `source` and `type`. Every response is at least 30 words and paraphrased, and no instruction opening is used in more than 20% of pairs. The notebook re-checks every pair against the extracted corpus using TF-IDF similarity, number matching and a verbatim-run check.

## How to reproduce
1. Open `LLM_Assignment_1B_Group62.ipynb` in Google Colab with a T4 GPU and choose **Run all** (about 30–45 minutes).
2. The last cell downloads `group62_assignment1B_outputs.zip`, which contains `domain_corpus/`, the train/eval splits, CSVs, charts and the adapter.

`scripts/` holds the generators for the dataset (`build_dataset.py`), the notebook (`make_notebook.py`) and the Pages site (`make_site.py`).
