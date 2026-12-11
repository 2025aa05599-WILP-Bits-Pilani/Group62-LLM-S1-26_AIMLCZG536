"""Generates LLM_Assignment_1B_Group62.ipynb (run on Google Colab, T4 GPU)."""
import nbformat as nbf, pathlib

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

REPO_RAW = "https://raw.githubusercontent.com/2025aa05599-WILP-Bits-Pilani/Group62-LLM-S1-26_AIMLCZG536/main"

# =====================================================================
md(r"""
# Assignment 1B — Domain LLM Adaptation & Production Optimization
**Course:** Large Language Models for Generative AI (S1-26_AIMLCZG536) · **Group 62** · BITS Pilani WILP

**Enterprise variant:** **V3 — Regulatory Compliance Q&A Assistant** (Banking / FinTech — regulatory intelligence).
A bank's compliance analysts need fast, accurate answers about prudential rules (capital, liquidity, leverage, risk data, AML/CFT).
The corpus is built from Basel Committee on Banking Supervision (BCBS) publications on bis.org — the international standards that RBI and other regulators implement.

**Pipeline:** Domain PDFs → cleaned `domain_corpus/*.txt` → instruction dataset (JSONL) → QLoRA fine-tuning → decoding strategies → speculative decoding → 4-bit NF4 quantization → cost per 1M tokens.

| Item | Choice | Why |
|---|---|---|
| Base (target) model | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5 B params fits a free T4 (16 GB) in bf16 (~3.1 GB) with room for QLoRA and a draft model; strong instruction-following for its size |
| Draft model (speculative) | `Qwen/Qwen2.5-0.5B-Instruct` | Same family **and same tokenizer/vocabulary** — a requirement for assisted generation |
| Tokenizer | Qwen2.5 tokenizer, used in every step | Assignment rule: never mix tokenizers |
| Adapter | **Adapter B (Balanced)**: r = 16, α = 32, `q_proj`, `v_proj` | Good quality / cost trade-off for a ~40-example training set on a T4 |
| GPU / rate | Colab T4 → ₹3.50 / hr (A100 → ₹12.00 / hr, auto-detected) | As given in the assignment |

> **Run:** Runtime → Change runtime type → **T4 GPU** → Run all (≈ 30–45 min). The last cell zips every artefact for download.
""")

code(r"""
%%capture
!pip install -q -U "transformers>=4.45" "peft>=0.13" "bitsandbytes>=0.44" accelerate pymupdf langdetect rouge_score scikit-learn
""")

code(r"""
import os, re, json, time, math, random, hashlib, gc, glob, textwrap, unicodedata
from collections import Counter
import numpy as np, pandas as pd, torch, requests
import pymupdf as fitz  # PyMuPDF
from IPython.display import display, Markdown
pd.set_option("display.max_colwidth", 200)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"   # target / base model
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"   # draft model for speculative decoding
REPO_RAW = "%s"

assert torch.cuda.is_available(), "Select a GPU runtime (T4)"
GPU_NAME = torch.cuda.get_device_name(0)
major, _ = torch.cuda.get_device_capability(0)
NATIVE_BF16 = major >= 8                       # T4 = sm_75 (no native bf16), A100 = sm_80
HOURLY_RATE_INR = 12.00 if "A100" in GPU_NAME else 3.50
print(f"GPU: {GPU_NAME} | compute capability {major}.x | native bf16: {NATIVE_BF16} | rate ₹{HOURLY_RATE_INR}/hr")
os.makedirs("outputs", exist_ok=True)
""" % REPO_RAW)

# =====================================================================
md(r"""
---
# PART A — Domain Data Collection & Instruction Dataset
## Step 1 — Domain data collection & cleaning

**Sources (8 BCBS PDFs, all English, publicly downloadable from bis.org):** Basel III capital framework, LCR, NSFR, leverage ratio,
the 2017 finalisation package, BCBS 239 (risk data aggregation), the Core Principles for Effective Banking Supervision, and the AML/CFT guidelines.
Together they exceed the **300-page minimum** (checked by an assertion below).

Extraction is **page by page** with PyMuPDF; each document becomes one `.txt` file in `domain_corpus/` with `=== Page N ===` markers so the page provenance survives.
""")

code(r"""
SOURCES = [
 {"id":"bcbs189","title":"Basel III: A global regulatory framework for more resilient banks and banking systems (rev. June 2011)","url":"https://www.bis.org/publ/bcbs189.pdf"},
 {"id":"bcbs238","title":"Basel III: The Liquidity Coverage Ratio and liquidity risk monitoring tools (Jan 2013)","url":"https://www.bis.org/publ/bcbs238.pdf"},
 {"id":"d295","title":"Basel III: The Net Stable Funding Ratio (Oct 2014)","url":"https://www.bis.org/bcbs/publ/d295.pdf"},
 {"id":"bcbs270","title":"Basel III leverage ratio framework and disclosure requirements (Jan 2014)","url":"https://www.bis.org/publ/bcbs270.pdf"},
 {"id":"d424","title":"Basel III: Finalising post-crisis reforms (Dec 2017)","url":"https://www.bis.org/bcbs/publ/d424.pdf"},
 {"id":"bcbs239","title":"Principles for effective risk data aggregation and risk reporting (Jan 2013)","url":"https://www.bis.org/publ/bcbs239.pdf"},
 {"id":"bcbs230","title":"Core Principles for Effective Banking Supervision (Sep 2012)","url":"https://www.bis.org/publ/bcbs230.pdf"},
 {"id":"d505","title":"Sound management of risks related to money laundering and financing of terrorism (rev. July 2020)","url":"https://www.bis.org/bcbs/publ/d505.pdf"},
]
os.makedirs("pdfs", exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
for s in SOURCES:
    path = f"pdfs/{s['id']}.pdf"
    if not os.path.exists(path):
        try:
            r = requests.get(s["url"], headers=UA, timeout=120); r.raise_for_status()
            assert r.content[:4] == b"%PDF", "not a PDF"
            open(path, "wb").write(r.content)
        except Exception as e:
            print(f"!! could not download {s['id']}: {e} -> upload it manually into pdfs/{s['id']}.pdf")
    if os.path.exists(path):
        s["pages"] = fitz.open(path).page_count
        print(f"{s['id']:8s} {s['pages']:4d} pages  {s['title']}")
TOTAL_PAGES = sum(s.get("pages", 0) for s in SOURCES)
print("Total PDF pages:", TOTAL_PAGES)
assert TOTAL_PAGES >= 300, "Assignment requires a minimum of 300 PDF pages"
""")

code(r"""
# ---- Page-by-page extraction (raw) ----
def norm_ws(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"-\n(?=[a-z])", "", t)            # re-join hyphenated line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

raw = []   # one record per page
for s in SOURCES:
    path = f"pdfs/{s['id']}.pdf"
    if not os.path.exists(path): continue
    for i, page in enumerate(fitz.open(path)):
        raw.append({"doc": s["id"], "page": i + 1, "text": norm_ws(page.get_text("text"))})
pages = pd.DataFrame(raw)

def stats(df, label):
    return {"stage": label, "#PDFs/docs": df["doc"].nunique(), "#pages": len(df),
            "#chars": int(df["text"].str.len().sum()), "#words": int(df["text"].str.split().str.len().sum())}
STATS = [stats(pages, "0. raw extraction")]
pd.DataFrame(STATS)
""")

md(r"""
### Cleaning steps
1. **Boilerplate removal (normalisation, not a filter):** lines that repeat on ≥ 30 % of a document's pages (running headers/footers such as the document title + page number) and bare page numbers are stripped, so they do not inflate duplicate detection or the corpus.
2. **Length filter — minimum 300 characters per page *after* boilerplate removal, and ≥ 2,000 characters per document.**
   *Justification:* BCBS PDFs contain cover pages, ISBN/copyright pages, blank separator pages and section title pages that hold < 300 characters (about 40–50 words, roughly 3 sentences). Such pages carry no rule content an instruction pair could be grounded in. A real regulatory paragraph is typically 400–1,500 characters, so 300 removes noise without discarding short-but-real pages such as a single annex table. The document-level 2,000-character floor guards against a failed/empty extraction.
3. **De-duplication — two-stage:** (a) exact duplicates via MD5 hash of the lower-cased, whitespace-collapsed page; (b) near-duplicates via Jaccard similarity of word 5-gram shingles, threshold **≥ 0.85** (catches repeated disclosure templates, re-printed tables and pages repeated across documents, e.g. shared Basel III definitions).
4. **Language filter — `langdetect`** (port of Google's language-detection library, seeded for determinism) on every page and on each whole document; only pages/docs detected as `en` are retained.
""")

code(r"""
# ---- 1. boilerplate removal ----
def strip_boilerplate(df, frac=0.30):
    out = []
    for doc, g in df.groupby("doc", sort=False):
        line_counts = Counter()
        for t in g["text"]:
            line_counts.update(set(l.strip() for l in t.splitlines() if l.strip()))
        n = len(g)
        common = {l for l, c in line_counts.items() if n >= 5 and c / n >= frac}
        for _, r in g.iterrows():
            keep = [l for l in r["text"].splitlines()
                    if l.strip() not in common and not re.fullmatch(r"\s*(page\s*)?[ivxlcdm\d]+\s*", l.strip(), flags=re.I)]
            out.append({**r, "text": "\n".join(keep).strip()})
    return pd.DataFrame(out)

p1 = strip_boilerplate(pages)
STATS.append(stats(p1, "1. boilerplate stripped"))

# ---- 2. length filter ----
MIN_PAGE_CHARS, MIN_DOC_CHARS = 300, 2000
p2 = p1[p1["text"].str.len() >= MIN_PAGE_CHARS]
doc_len = p2.groupby("doc")["text"].apply(lambda s: s.str.len().sum())
p2 = p2[p2["doc"].isin(doc_len[doc_len >= MIN_DOC_CHARS].index)]
removed_short = p1[p1["text"].str.len() < MIN_PAGE_CHARS]
STATS.append(stats(p2, f"2. length filter (page ≥ {MIN_PAGE_CHARS} chars)"))
print("Examples of pages removed as too short:")
for t in removed_short["text"].head(3): print("  >>", repr(t[:120]))
""")

code(r"""
# ---- 3. de-duplication (exact hash + near-duplicate Jaccard) ----
def canon(t): return re.sub(r"\s+", " ", t.lower()).strip()
def shingles(t, k=5):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i+k]) for i in range(max(1, len(w) - k + 1))}

p2 = p2.reset_index(drop=True)
p2["md5"] = p2["text"].map(lambda t: hashlib.md5(canon(t).encode()).hexdigest())
p3a = p2.drop_duplicates("md5")
exact_removed = len(p2) - len(p3a)

JACCARD_T = 0.85
sh = [shingles(t) for t in p3a["text"]]
keep, dup_pairs = [], []
for i in range(len(sh)):
    dup = False
    for j in keep:
        a, b = sh[i], sh[j]
        if min(len(a), len(b)) / max(len(a), len(b)) < JACCARD_T:   # size bound -> cannot reach threshold
            continue
        if len(a & b) / len(a | b) >= JACCARD_T:
            dup = True; dup_pairs.append((p3a.iloc[i]["doc"], p3a.iloc[i]["page"], p3a.iloc[j]["doc"], p3a.iloc[j]["page"])); break
    if not dup: keep.append(i)
p3 = p3a.iloc[keep].drop(columns="md5")
print(f"exact duplicates removed: {exact_removed} | near-duplicates removed: {len(dup_pairs)}")
print("sample near-duplicate pairs (doc, page) ~ (doc, page):", dup_pairs[:5])
STATS.append(stats(p3, f"3. dedup (MD5 + Jaccard ≥ {JACCARD_T})"))
""")

code(r"""
# ---- 4. language filter ----
from langdetect import detect, DetectorFactory
DetectorFactory.seed = SEED
def lang(t):
    try: return detect(t[:2000])
    except Exception: return "unk"
p3 = p3.copy(); p3["lang"] = p3["text"].map(lang)
print("page language distribution:", dict(Counter(p3["lang"])))
doc_lang = p3.groupby("doc")["text"].apply(lambda s: lang(" ".join(s)[:5000]))
print("document language:", dict(doc_lang))
p4 = p3[(p3["lang"] == "en") & p3["doc"].isin(doc_lang[doc_lang == "en"].index)]
STATS.append(stats(p4, "4. language filter (langdetect = en)"))

S = pd.DataFrame(STATS)
S["pages removed"] = (-S["#pages"].diff()).fillna(0).astype(int)
display(S)
worst = S.iloc[1:].sort_values("pages removed", ascending=False).iloc[0]
print(f"Step that reduced the corpus most (pages): {worst['stage']} (−{worst['pages removed']} pages)")
""")

code(r"""
# ---- save cleaned corpus: one .txt per document, page-by-page ----
os.makedirs("domain_corpus", exist_ok=True)
for f in glob.glob("domain_corpus/*.txt"): os.remove(f)
titles = {s["id"]: s["title"] for s in SOURCES}
for doc, g in p4.groupby("doc", sort=False):
    with open(f"domain_corpus/{doc}.txt", "w", encoding="utf-8") as f:
        f.write(f"# {titles[doc]}\n\n")
        for _, r in g.sort_values("page").iterrows():
            f.write(f"=== Page {r['page']} ===\n{r['text']}\n\n")
per_doc = p4.groupby("doc").agg(pages=("page", "count"), words=("text", lambda s: s.str.split().str.len().sum()))
per_doc["raw_pages"] = pages.groupby("doc").size()
display(per_doc)
print(len(glob.glob("domain_corpus/*.txt")), ".txt files written to domain_corpus/")
CORPUS = p4.reset_index(drop=True)
""")

md(r"""
### Inference — Part A Step 1
<!-- FILL-AFTER-RUN: corpus statistics discussion -->
*To be completed from the printed statistics:* which step removed the most pages and why (expected: the length filter, because every BCBS PDF carries cover, copyright, contents-separator and blank pages, and boilerplate stripping turns header-only pages into near-empty ones); how many near-duplicates were found (repeated disclosure templates / shared definitions); and why the language filter removed (almost) nothing — all sources are English-language BIS publications, so it acts as a safety check rather than a reducer.
""")

# =====================================================================
md(r"""
## Step 2 — Baseline model output (bf16, no system prompt)

Qwen2.5's chat template silently inserts a default system message ("You are Qwen…") when none is given.
To honour **"no system prompt"**, the prompt is built manually from the model's own chat tokens (`<|im_start|>user … <|im_end|><|im_start|>assistant`) without a system turn.
The **same** formatter is used for training (Part B) and for every benchmark (Part C), so formats never drift.
""")

code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token

def build_prompt(q):
    # Qwen2.5 chat format, *no system turn*
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"

def load_bf16(mid=MODEL_ID):
    return AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="cuda").eval()

base = load_bf16()
cfg = base.config
arch = {
    "model": MODEL_ID,
    "total parameters": f"{sum(p.numel() for p in base.parameters()):,}",
    "decoder layers (num_hidden_layers)": cfg.num_hidden_layers,
    "hidden size": cfg.hidden_size,
    "attention heads / KV heads": f"{cfg.num_attention_heads} / {cfg.num_key_value_heads}",
    "intermediate (MLP) size": cfg.intermediate_size,
    "vocabulary size (config)": cfg.vocab_size,
    "tokenizer vocabulary (len)": len(tok),
    "max position embeddings": cfg.max_position_embeddings,
    "dtype": str(next(base.parameters()).dtype),
}
display(pd.DataFrame(arch.items(), columns=["property", "value"]))
""")

code(r"""
# The 3 fixed domain prompts (reused in B3 and Part C Step 1)
DOMAIN_PROMPTS = [
    "A bank holds high-quality liquid assets of 120 million and expects total net cash outflows of 100 million over the next 30 days under stress. Does it meet the Basel III Liquidity Coverage Ratio requirement? Explain the ratio.",
    "After the December 2017 Basel III reforms, which exposures can no longer use the advanced IRB approach, and what is the output floor?",
    "As a compliance analyst, how should our bank structure its three lines of defence for money laundering and terrorist financing risk according to Basel Committee guidance?",
]
# Reference answers (grounded in the corpus) used for automatic scoring in B3 / Part C
REFERENCES = [
    "Yes. The LCR is the stock of unencumbered high-quality liquid assets divided by total net cash outflows over the next 30 calendar days under stress, and must be at least 100%. Here 120 / 100 = 120%, so the bank meets the requirement.",
    "Advanced IRB is removed for exposures to banks and other financial institutions and to large corporates with consolidated revenues above 500 million euros, which must use foundation IRB; equity exposures move to the standardised approach. The output floor requires risk-weighted assets to be at least 72.5% of standardised RWAs, phased in from 50% in 2022 to 72.5% in 2027.",
    "The first line is the business units that deal with customers and apply AML/CFT policies. The second line is the chief AML/CFT officer and compliance function that monitor and challenge. The third line is internal audit, which independently evaluates the AML/CFT framework.",
]

@torch.no_grad()
def generate(model, prompt, max_new_tokens=150, assistant_model=None, **gen):
    enc = tok(build_prompt(prompt), return_tensors="pt").to(model.device)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                         assistant_model=assistant_model, **gen)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    new = out[0, enc["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(), "new_tokens": int(new.shape[0]),
            "seconds": round(dt, 3), "tok_per_s": round(new.shape[0] / dt, 2)}

_ = generate(base, "Warm-up.", max_new_tokens=8)   # CUDA warm-up so timings are fair
baseline = []
for i, p in enumerate(DOMAIN_PROMPTS, 1):
    r = generate(base, p, max_new_tokens=200, do_sample=False)
    baseline.append({"prompt_id": i, "prompt": p, **r})
    display(Markdown(f"**Prompt {i}:** {p}\n\n**Baseline output:**\n\n{r['text']}\n\n*({r['new_tokens']} tokens, {r['tok_per_s']} tok/s)*"))
pd.DataFrame(baseline).to_csv("outputs/baseline_outputs.csv", index=False)
""")

md(r"""
### Inference — Part A Step 2
<!-- FILL-AFTER-RUN: architecture + baseline quality -->
*To be completed:* architecture interpretation (≈1.54 B parameters, 28 decoder layers, hidden 1536, GQA with 2 KV heads, ~151 K vocab — the large vocabulary means the embedding + LM head are a sizeable share of parameters), and a critical read of each baseline answer: correct numbers? correct Basel terminology (HQLA, F-IRB/A-IRB, output floor, AML/CFT officer)? hallucinated or generic content?
""")

# =====================================================================
md(r"""
---
# PART B — Instruction Fine-Tuning with QLoRA
## B1 — Instruction dataset creation

**Source:** only the cleaned `domain_corpus/*.txt` files above. **Format:** JSONL with `instruction` and `response` (plus `source` document id and question `type` metadata, ignored by training).

**Method:** semi-synthetic. Pairs were drafted with an AI assistant working from the BCBS texts using the template below, then reviewed and edited by the group (rephrased, numbers checked against the PDFs, weak pairs replaced). The exact prompt template:

```text
You are building a supervised fine-tuning dataset for a bank regulatory-compliance assistant.
Read the text below (from {DOCUMENT_TITLE}) and generate {N} instruction-response pairs in JSON format
based ONLY on this text. Each entry must have "instruction" and "response" keys.
- Mix question types: factual (what/which), procedural (how should a bank / steps), comparative (difference / compare).
- Vary the phrasing of instructions; do not reuse the same opening words.
- Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.
- Every response must be at least 30 words and must not add facts that are not in the text.

TEXT:
{CHUNK}
```

**Size justification:** the assignment requires 40–50 quality pairs; we use **51** (≈ 6 per document). With ~40 training examples of ~110 tokens each, an epoch is only ~5 optimizer steps, so several epochs fit in a couple of minutes on a T4. A larger synthetic set would mostly add near-paraphrases (the "repetitive template" problem the brief warns about); quality and coverage across all 8 documents matter more than raw count for a 1.5 B model adapter.
""")

code(r"""
if not os.path.exists("instruction_dataset.jsonl"):
    try:
        r = requests.get(f"{REPO_RAW}/instruction_dataset.jsonl", timeout=60); r.raise_for_status()
        open("instruction_dataset.jsonl", "wb").write(r.content)
    except Exception as e:
        print("Download failed:", e, "-> upload instruction_dataset.jsonl")
        from google.colab import files; files.upload()
ds = pd.read_json("instruction_dataset.jsonl", lines=True)
print(len(ds), "pairs")
display(pd.crosstab(ds["source"], ds["type"], margins=True))
""")

code(r"""
# ---- Quality checks required by the brief ----
ds["resp_words"] = ds["response"].str.split().str.len()
MIN_WORDS = 30
too_short = ds[ds["resp_words"] < MIN_WORDS]
print(f"Response length filter (≥ {MIN_WORDS} words): {len(too_short)} pairs fail -> removed")
ds = ds[ds["resp_words"] >= MIN_WORDS].reset_index(drop=True)
print(ds["resp_words"].describe().round(1).to_dict())

# Template-repetition check: instruction "template" = first two words (lower-cased)
tmpl = ds["instruction"].str.lower().str.split().str[:2].str.join(" ")
tshare = (tmpl.value_counts(normalize=True) * 100).round(1)
print("\nMost frequent instruction openings (%):"); print(tshare.head(8).to_string())
flagged = tshare[tshare > 20]
print("Templates above 20% ->", "NONE" if flagged.empty else flagged.to_dict())

# Exact-duplicate instruction check
print("Duplicate instructions:", ds["instruction"].duplicated().sum())
""")

code(r"""
# ---- Grounding check against the cleaned corpus ----
# For each response: (1) best TF-IDF cosine similarity to any page of its source document,
# (2) whether every number in the response (e.g. 4.5, 72.5, 100) appears somewhere in that document.
# (3) verbatim-copy check: longest run of words shared with the source (should be short -> own words).
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit(CORPUS["text"])
doc_text = CORPUS.groupby("doc")["text"].apply(" ".join).to_dict()

def numbers(t): return set(re.findall(r"\d+(?:\.\d+)?", t.replace(",", "")))
def longest_copy(resp, src, n_max=40):
    w = re.findall(r"\w+", resp.lower()); s = " " + " ".join(re.findall(r"\w+", src.lower())) + " "
    best = 0
    for i in range(len(w)):
        for n in range(best + 1, min(n_max, len(w) - i) + 1):
            if " " + " ".join(w[i:i+n]) + " " in s: best = n
            else: break
    return best

rows = []
for _, r in ds.iterrows():
    pg = CORPUS[CORPUS["doc"] == r["source"]]
    sim = cosine_similarity(vec.transform([r["response"]]), vec.transform(pg["text"])).ravel()
    src = doc_text.get(r["source"], "")
    missing = sorted(n for n in numbers(r["response"]) if n not in numbers(src))
    rows.append({"max_tfidf_sim": round(sim.max(), 3), "best_page": int(pg.iloc[sim.argmax()]["page"]),
                 "numbers_not_in_source": missing, "longest_verbatim_run": longest_copy(r["response"], src)})
G = pd.concat([ds[["source", "type", "instruction"]], pd.DataFrame(rows)], axis=1)
print("mean TF-IDF similarity to best source page:", G["max_tfidf_sim"].mean().round(3))
print("pairs with numbers not found in their source:", (G["numbers_not_in_source"].str.len() > 0).sum())
print("longest verbatim run (words): median", G["longest_verbatim_run"].median(), "| max", G["longest_verbatim_run"].max())
display(G.sort_values("max_tfidf_sim").head(8))
""")

code(r"""
# ---- Spot-check 12 random pairs (fixed seed) and show 5 samples ----
spot = ds.sample(12, random_state=SEED)
for _, r in spot.iterrows():
    print(f"[{r['source']}/{r['type']}] Q: {r['instruction']}\n   A: {r['response']}\n")
""")

code(r"""
# ---- Token statistics with the model's own tokenizer + 80/20 split ----
def fmt(q, a): return build_prompt(q) + a + "<|im_end|>"
ds["n_tokens"] = [len(tok(fmt(q, a))["input_ids"]) for q, a in zip(ds["instruction"], ds["response"])]
print("tokens per example: mean %.1f | max %d | total %d" % (ds["n_tokens"].mean(), ds["n_tokens"].max(), ds["n_tokens"].sum()))

shuf = ds.sample(frac=1, random_state=SEED).reset_index(drop=True)
n_train = int(round(0.8 * len(shuf)))
train_df, eval_df = shuf.iloc[:n_train], shuf.iloc[n_train:]
train_df.to_json("outputs/train.jsonl", orient="records", lines=True)
eval_df.to_json("outputs/eval.jsonl", orient="records", lines=True)
print(f"Split (seed={SEED}): train = {len(train_df)} | eval = {len(eval_df)}")
display(pd.crosstab(shuf["type"], ["train"] * n_train + ["eval"] * (len(shuf) - n_train)))
""")

md(r"""
### Inference — B1
<!-- FILL-AFTER-RUN: dataset quality -->
*To be completed from the checks:* length filter result, template distribution (no opening above 20 %), type balance (factual / procedural / comparative), grounding similarity and any pair whose numbers were not found in its source (fix or explain), verbatim-run length (short runs = paraphrased, not lifted), token budget → max_seq_len choice.
""")

# =====================================================================
md(r"""
## B2 — QLoRA fine-tuning (Adapter B — Balanced)

* 4-bit NF4 base (`bitsandbytes`, double quantisation), LoRA via `peft`, plain `transformers.Trainer` with a custom collator.
* **SFT format = the model's chat format** (`build_prompt` + answer + `<|im_end|>`); prompt tokens are masked with `-100` so loss is computed **only on the response**.
* Compute dtype: bf16 on Ampere+ GPUs; **fp16 on T4** (sm_75 has no native bf16 and the Trainer refuses `bf16=True` there).
""")

code(r"""
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments
del base; gc.collect(); torch.cuda.empty_cache()

TRAIN_DTYPE = torch.bfloat16 if NATIVE_BF16 else torch.float16
bnb_train = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=TRAIN_DTYPE)
qmodel = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_train, device_map="cuda")
qmodel = prepare_model_for_kbit_training(qmodel, use_gradient_checkpointing=True)

ADAPTER = {"name": "Adapter B (Balanced)", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}
lora_cfg = LoraConfig(r=ADAPTER["r"], lora_alpha=ADAPTER["lora_alpha"], target_modules=ADAPTER["target_modules"],
                      lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
qmodel = get_peft_model(qmodel, lora_cfg)
qmodel.print_trainable_parameters()

MAX_LEN = 384   # > max example length measured in B1, no truncation of answers
def encode(q, a):
    p_ids = tok(build_prompt(q), add_special_tokens=False)["input_ids"]
    a_ids = tok(a + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels}

class ListDS(torch.utils.data.Dataset):
    def __init__(self, df): self.items = [encode(q, a) for q, a in zip(df["instruction"], df["response"])]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), L), -100); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):          # right-pad for training
        n = len(b["input_ids"]); ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}

train_ds, eval_ds = ListDS(train_df), ListDS(eval_df)
""")

code(r"""
HP = dict(per_device_train_batch_size=4, gradient_accumulation_steps=2, learning_rate=2e-4, num_train_epochs=6,
          lr_scheduler_type="cosine", warmup_ratio=0.1, weight_decay=0.0, max_seq_length=MAX_LEN,
          optimizer="paged_adamw_8bit", precision="bf16" if NATIVE_BF16 else "fp16")
display(pd.DataFrame(HP.items(), columns=["hyperparameter", "value"]))

args = TrainingArguments(
    output_dir="outputs/qlora_adapterB", per_device_train_batch_size=HP["per_device_train_batch_size"],
    per_device_eval_batch_size=4, gradient_accumulation_steps=HP["gradient_accumulation_steps"],
    learning_rate=HP["learning_rate"], num_train_epochs=HP["num_train_epochs"], lr_scheduler_type="cosine",
    warmup_ratio=0.1, logging_steps=1, eval_strategy="epoch", save_strategy="no", report_to="none",
    optim="paged_adamw_8bit", bf16=NATIVE_BF16, fp16=not NATIVE_BF16, seed=SEED, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False})
trainer = Trainer(model=qmodel, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collate)

eval_before = trainer.evaluate()["eval_loss"]
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
train_out = trainer.train()
train_time = time.time() - t0
eval_after = trainer.evaluate()["eval_loss"]
peak_train_gb = torch.cuda.max_memory_allocated() / 1e9
print(f"train time {train_time:.0f}s | steps {train_out.global_step} | final train loss {train_out.training_loss:.3f}")
print(f"eval loss {eval_before:.3f} -> {eval_after:.3f} | eval perplexity {math.exp(eval_before):.2f} -> {math.exp(eval_after):.2f} | peak VRAM {peak_train_gb:.2f} GB")
qmodel.save_pretrained("outputs/qlora_adapterB")
""")

code(r"""
import matplotlib.pyplot as plt
log = pd.DataFrame(trainer.state.log_history)
fig, ax = plt.subplots(figsize=(7, 3.5))
tl = log.dropna(subset=["loss"]); el = log.dropna(subset=["eval_loss"])
ax.plot(tl["step"], tl["loss"], label="train loss"); ax.plot(el["step"], el["eval_loss"], "o-", label="eval loss")
ax.set_xlabel("optimizer step"); ax.set_ylabel("loss"); ax.set_title("QLoRA Adapter B — loss curve"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("outputs/loss_curve.png", dpi=120); plt.show()
""")

md(r"""
### Inference — B2
<!-- FILL-AFTER-RUN: training behaviour -->
*To be completed:* trainable-parameter share, loss curve shape (does eval loss keep falling or turn up → overfitting on a 40-example set?), eval perplexity before/after, peak VRAM vs. the 16 GB T4, training time — and why Adapter B (r=16, α=32 → scaling 2.0 on q/v) is a sensible capacity for this data size.
""")

# =====================================================================
md("## B3 — Evaluation: baseline vs. fine-tuned adapter (same 3 prompts)")

code(r"""
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
KEY_TERMS = [["high-quality liquid", "30", "100%", "120%", "net cash outflow"],
             ["foundation", "financial institution", "500", "equity", "72.5", "output floor"],
             ["first line", "second line", "third line", "internal audit", "compliance", "business unit"]]
def term_cov(text, terms): return round(sum(t.lower() in text.lower() for t in terms) / len(terms), 2)

qmodel.eval(); qmodel.config.use_cache = True
adapter_out = [generate(qmodel, p, max_new_tokens=200, do_sample=False) for p in DOMAIN_PROMPTS]
cmp = []
for i, (b, a) in enumerate(zip(baseline, adapter_out)):
    cmp.append({"prompt": f"P{i+1}", "baseline (bf16, no adapter)": b["text"], "fine-tuned (Adapter B)": a["text"],
                "ROUGE-L base": round(scorer.score(REFERENCES[i], b["text"])["rougeL"].fmeasure, 3),
                "ROUGE-L adapter": round(scorer.score(REFERENCES[i], a["text"])["rougeL"].fmeasure, 3),
                "term cov. base": term_cov(b["text"], KEY_TERMS[i]), "term cov. adapter": term_cov(a["text"], KEY_TERMS[i]),
                "len base (tok)": b["new_tokens"], "len adapter (tok)": a["new_tokens"]})
CMP = pd.DataFrame(cmp); CMP.to_csv("outputs/b3_comparison.csv", index=False)
for r in cmp:
    display(Markdown(f"### {r['prompt']}\n| Baseline | Fine-tuned |\n|---|---|\n| {r['baseline (bf16, no adapter)'].replace(chr(10),' ')} | {r['fine-tuned (Adapter B)'].replace(chr(10),' ')} |"))
display(CMP.drop(columns=["baseline (bf16, no adapter)", "fine-tuned (Adapter B)"]))
""")

md(r"""
### Inference — B3
<!-- FILL-AFTER-RUN: side-by-side analysis -->
*To be completed per prompt:* correctness (e.g. does the adapter compute 120 % ≥ 100 %? does it name the €500 m threshold and 72.5 % floor?), domain terminology, completeness, hallucinations, answer length/style shift (adapter answers should be shorter and in the dataset's 2–3 sentence style), plus the ROUGE-L / key-term numbers. Note limitations: 3 prompts, 40 training pairs.
""")

# =====================================================================
md(r"""
---
# PART C — Inference Optimization & Production Metrics
All of Part C uses the **same base model** as Part A (`Qwen2.5-1.5B-Instruct`, bf16 unless stated), the same `build_prompt` format and fixed prompts.
## Step 1 — Decoding strategies & sampling (max_new_tokens = 150)

| Config | Settings |
|---|---|
| Greedy | `do_sample=False` |
| Beam search | `num_beams=4, early_stopping=True` |
| Top-K | `do_sample=True, top_k=50, temperature=1.0` |
| Top-P (nucleus) | `do_sample=True, top_p=0.9, top_k=0, temperature=1.0` |
| Temp 1 / 2 / 3 | `do_sample=True, top_k=0, top_p=1.0, temperature = 0.3 / 0.7 / 1.3` |

Sampling runs use a fixed seed per run for reproducibility. Speed = new tokens / wall-clock seconds (CUDA-synchronised).
""")

code(r"""
del qmodel, trainer; gc.collect(); torch.cuda.empty_cache()
base = load_bf16()
_ = generate(base, "Warm-up.", max_new_tokens=8)
STRATS = {
    "Greedy":   dict(do_sample=False),
    "Beam(4)":  dict(do_sample=False, num_beams=4, early_stopping=True),
    "Top-K(50)": dict(do_sample=True, top_k=50, temperature=1.0),
    "Top-P(0.9)": dict(do_sample=True, top_p=0.9, top_k=0, temperature=1.0),
    "Temp 0.3": dict(do_sample=True, top_k=0, top_p=1.0, temperature=0.3),
    "Temp 0.7": dict(do_sample=True, top_k=0, top_p=1.0, temperature=0.7),
    "Temp 1.3": dict(do_sample=True, top_k=0, top_p=1.0, temperature=1.3),
}
def distinct2(t):
    w = t.split(); bg = list(zip(w, w[1:])); return round(len(set(bg)) / max(1, len(bg)), 3)

dec = []
for pi, p in enumerate(DOMAIN_PROMPTS):
    for name, kw in STRATS.items():
        torch.manual_seed(SEED)
        r = generate(base, p, max_new_tokens=150, **kw)
        dec.append({"prompt": f"P{pi+1}", "strategy": name, **r,
                    "rougeL_vs_ref": round(scorer.score(REFERENCES[pi], r["text"])["rougeL"].fmeasure, 3),
                    "key_terms": term_cov(r["text"], KEY_TERMS[pi]), "distinct2": distinct2(r["text"])})
DEC = pd.DataFrame(dec); DEC.to_csv("outputs/decoding_runs.csv", index=False)

# Comparison table (text, as the brief's template) — prompts x strategies
TABLE = DEC.pivot(index="prompt", columns="strategy", values="text")[list(STRATS)]
display(Markdown("#### Output table (first 220 chars of each generation; full text in outputs/decoding_runs.csv)"))
display(TABLE.apply(lambda c: c.str.slice(0, 220) + "…"))
SUMMARY = DEC.groupby("strategy", sort=False)[["tok_per_s", "seconds", "new_tokens", "rougeL_vs_ref", "key_terms", "distinct2"]].mean().round(3)
display(Markdown("#### Speed and quality per strategy (mean over 3 prompts)")); display(SUMMARY)
""")

code(r"""
for pi in range(3):
    display(Markdown(f"#### Full outputs — P{pi+1}: {DOMAIN_PROMPTS[pi]}"))
    for _, r in DEC[DEC["prompt"] == f"P{pi+1}"].iterrows():
        display(Markdown(f"**{r['strategy']}** ({r['tok_per_s']} tok/s): {r['text']}"))
""")

md(r"""
### Analysis (≈100 words) — which decoding strategy to deploy
<!-- FILL-AFTER-RUN: 100-word decoding analysis citing the table -->
*To be written from the table above, citing specific outputs (e.g. whether Temp 1.3 invented figures on P1, whether beam search repeated itself, which configs kept "120 %"/"72.5 %"/"internal audit").* Expected direction for a compliance assistant: **greedy or low temperature (0.3)** — consistency and exact figures matter more than lexical diversity.
""")

# =====================================================================
md(r"""
## Step 2 — Speculative decoding (assisted generation)
Target = `Qwen2.5-1.5B-Instruct` (bf16), draft = `Qwen2.5-0.5B-Instruct` (bf16). Both share the Qwen2.5 tokenizer and are resident in VRAM together.
The draft proposes several tokens; the target verifies them in one forward pass and keeps the longest accepted prefix. With greedy decoding the output must be **identical** to plain greedy — a built-in correctness check.
""")

code(r"""
draft = load_bf16(DRAFT_ID)
draft_tok = AutoTokenizer.from_pretrained(DRAFT_ID)
assert draft_tok.get_vocab() == tok.get_vocab(), "draft and target must share the tokenizer"
print("Tokenizer check passed: draft and target vocabularies are identical (%d tokens)" % len(tok))
print("VRAM with target + draft resident: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))
_ = generate(base, "Warm-up.", max_new_tokens=8, assistant_model=draft)

spec = []
for pi, p in enumerate(DOMAIN_PROMPTS):
    for mode in ["target only (greedy)", "speculative (greedy + 0.5B draft)"]:
        runs = [generate(base, p, max_new_tokens=150, do_sample=False,
                         assistant_model=draft if mode.startswith("spec") else None) for _ in range(3)]
        spec.append({"prompt": f"P{pi+1}", "mode": mode, "text": runs[0]["text"], "new_tokens": runs[0]["new_tokens"],
                     "seconds (median of 3)": float(np.median([r["seconds"] for r in runs])),
                     "tok_per_s (median of 3)": float(np.median([r["tok_per_s"] for r in runs]))})
SPEC = pd.DataFrame(spec); SPEC.to_csv("outputs/speculative_runs.csv", index=False)
display(SPEC.drop(columns="text"))
piv = SPEC.pivot(index="prompt", columns="mode", values="tok_per_s (median of 3)")
piv["speed-up ×"] = (piv.iloc[:, 1] / piv.iloc[:, 0]).round(2)
display(piv)
same = [SPEC[(SPEC.prompt == f"P{i}")]["text"].nunique() == 1 for i in (1, 2, 3)]
print("Speculative output identical to plain greedy per prompt:", same)
""")

md(r"""
### Observations — speculative decoding
<!-- FILL-AFTER-RUN: speculative decoding observations -->
*To be completed:* measured speed-up per prompt, whether outputs were identical (expected yes for greedy), why the gain is modest/large here (acceptance rate depends on how predictable the target's tokens are; a 0.5 B draft vs 1.5 B target is only a 3× size ratio, and at batch 1 on a T4 both are memory-bandwidth-bound), and the extra VRAM cost of keeping the draft resident.
""")

# =====================================================================
md(r"""
## Step 3 — 4-bit NF4 quantization & production cost
10 fixed domain prompts, the best decoding strategy from Step 1 (**greedy**), max_new_tokens = 150.
Peak VRAM = `torch.cuda.max_memory_allocated()` after a reset, covering weights + KV cache + activations during the benchmark.
**Cost / 1M tokens = (1,000,000 ÷ throughput) ÷ 3600 × hourly rate** (₹3.50/hr T4, ₹12.00/hr A100).
""")

code(r"""
BENCH_PROMPTS = DOMAIN_PROMPTS + [
    "What minimum CET1, Tier 1 and total capital ratios does Basel III require?",
    "How does the Net Stable Funding Ratio differ from the Liquidity Coverage Ratio?",
    "What is included in the exposure measure of the Basel III leverage ratio?",
    "Which assets qualify as Level 1 high-quality liquid assets?",
    "How many BCBS 239 principles are there and how are they grouped?",
    "What does Core Principle 29 require supervisors to ensure?",
    "How is operational risk capital calculated under the 2017 standardised approach?",
]
assert len(BENCH_PROMPTS) == 10
BEST = dict(do_sample=False)

def bench(model, label, assistant=None):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    _ = generate(model, "Warm-up.", max_new_tokens=8, assistant_model=assistant, **BEST)
    toks, secs, texts = 0, 0.0, []
    for p in BENCH_PROMPTS:
        r = generate(model, p, max_new_tokens=150, assistant_model=assistant, **BEST)
        toks += r["new_tokens"]; secs += r["seconds"]; texts.append(r["text"])
    thr = toks / secs
    return {"Configuration": label, "Peak VRAM (GB)": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "Throughput (tok/s)": round(thr, 2), "Cost / 1M tokens (₹)": round((1_000_000 / thr) / 3600 * HOURLY_RATE_INR, 2),
            "tokens": toks, "seconds": round(secs, 1), "_texts": texts}

RES = []
del draft; gc.collect(); torch.cuda.empty_cache()
RES.append(bench(base, "bfloat16 (Part A baseline)"))
del base; gc.collect(); torch.cuda.empty_cache()

bnb4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
q4 = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb4, device_map="cuda").eval()
print("4-bit weight footprint: %.2f GB" % (q4.get_memory_footprint() / 1e9))
RES.append(bench(q4, "4-bit NF4 quantized"))

draft = load_bf16(DRAFT_ID)
RES.append(bench(q4, "4-bit + Speculative Decoding (Step 2)", assistant=draft))

COST = pd.DataFrame(RES)
display(COST.drop(columns=["_texts", "tokens", "seconds"]))
COST.drop(columns="_texts").to_csv("outputs/cost_table.csv", index=False)
""")

code(r"""
# Quality drift check: how much do 4-bit (and 4-bit+spec) outputs differ from bf16 on the same 10 prompts?
ref_texts = RES[0]["_texts"]
for r in RES[1:]:
    rl = np.mean([scorer.score(a, b)["rougeL"].fmeasure for a, b in zip(ref_texts, r["_texts"])])
    ident = sum(a == b for a, b in zip(ref_texts, r["_texts"]))
    print(f"{r['Configuration']}: mean ROUGE-L vs bf16 = {rl:.3f} | identical outputs {ident}/10")
same_q = sum(a == b for a, b in zip(RES[1]["_texts"], RES[2]["_texts"]))
print(f"4-bit vs 4-bit+spec identical outputs: {same_q}/10 (greedy speculative decoding should be lossless)")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, col in zip(axes, ["Peak VRAM (GB)", "Throughput (tok/s)", "Cost / 1M tokens (₹)"]):
    ax.bar(["bf16", "4-bit", "4-bit+spec"], COST[col], color=["#4C72B0", "#DD8452", "#55A868"]); ax.set_title(col); ax.grid(axis="y", alpha=.3)
    for i, v in enumerate(COST[col]): ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.savefig("outputs/cost_chart.png", dpi=120); plt.show()
""")

md(r"""
### Recommendation (2–3 sentences)
<!-- FILL-AFTER-RUN: deployment recommendation citing measured cost -->
*To be completed from the cost table:* which configuration to deploy for the compliance assistant, citing ₹/1M tokens, VRAM and the measured quality drift. (On a T4, NF4 typically cuts weight memory ~3× but can *lower* single-stream throughput because of de-quantisation overhead — so the cheapest per token is not automatically the 4-bit model.)
""")

# =====================================================================
md(r"""
## Optional extension (no marks) — fine-tuned adapter + 4-bit + speculative decoding
The realistic production stack: Adapter B on the 4-bit NF4 base, with the 0.5 B draft model.
""")

code(r"""
try:
    from peft import PeftModel
    prod = PeftModel.from_pretrained(q4, "outputs/qlora_adapterB").eval()
    ext = [bench(prod, "Adapter B + 4-bit"), bench(prod, "Adapter B + 4-bit + speculative", assistant=draft)]
    EXT = pd.DataFrame(ext)
    display(pd.concat([COST, EXT]).drop(columns=["_texts", "tokens", "seconds"]).reset_index(drop=True))
    for p, t in list(zip(BENCH_PROMPTS, ext[0]["_texts"]))[:3]:
        display(Markdown(f"**{p}**\n\n{t}"))
except Exception as e:
    print("Optional extension skipped:", repr(e))
""")

# =====================================================================
md(r"""
---
## Summary of settings & final prompts
""")

code(r"""
summary = {
    "Variant": "V3 Regulatory Compliance Q&A (BCBS / Basel III corpus)",
    "Base model / draft": f"{MODEL_ID} / {DRAFT_ID}",
    "PDF pages collected": TOTAL_PAGES, "Pages after cleaning": len(CORPUS),
    "Instruction pairs (train/eval)": f"{len(ds)} ({len(train_df)}/{len(eval_df)}), seed {SEED}",
    "Adapter": f"{ADAPTER['name']} r={ADAPTER['r']} alpha={ADAPTER['lora_alpha']} {ADAPTER['target_modules']}",
    "Training HP": HP, "Eval loss before/after": f"{eval_before:.3f} / {eval_after:.3f}",
    "Decoding max_new_tokens": 150, "Benchmark prompts": len(BENCH_PROMPTS), "GPU / rate": f"{GPU_NAME} / ₹{HOURLY_RATE_INR}/hr",
}
for k, v in summary.items(): print(f"{k:32s}: {v}")
print("\nDomain prompts (baseline, B3, Part C Step 1):"); [print(f"  P{i+1}. {p}") for i, p in enumerate(DOMAIN_PROMPTS)]
json.dump({k: str(v) for k, v in summary.items()}, open("outputs/summary.json", "w"), indent=2)
""")

code(r"""
# Package all deliverables for download (domain_corpus/*.txt, JSONL, CSVs, charts, adapter)
!cp instruction_dataset.jsonl outputs/ 2>/dev/null; zip -qr group62_assignment1B_outputs.zip domain_corpus outputs
!ls -la group62_assignment1B_outputs.zip
try:
    from google.colab import files; files.download("group62_assignment1B_outputs.zip")
except Exception as e: print(e)
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}, "language_info": {"name": "python"}}
out = pathlib.Path(__file__).resolve().parents[1] / "LLM_Assignment_1B_Group62.ipynb"
nbf.write(nb, out); print("wrote", out, len(cells), "cells")
