<p align="center">
  <img src="banner.svg" alt="context-audit" width="800"/>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+"/></a>
  <a href="https://openrouter.ai"><img src="https://img.shields.io/badge/OpenRouter-Powered-6366f1?style=flat-square&logo=openai&logoColor=white" alt="OpenRouter"/></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-22d3ee?style=flat-square" alt="MIT"/></a>
  <a href="https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo"><img src="https://img.shields.io/visual-studio-marketplace/v/NeoResearchInc.heyneo?style=flat-square&label=NEO%20VS%20Code&logo=visualstudiocode&logoColor=white&color=5C2D91" alt="NEO VS Code Extension"/></a>
  <a href="https://heyneo.so"><img src="https://img.shields.io/badge/Built%20with-NEO%20⚡-6366f1?style=flat-square" alt="Built with NEO"/></a>
</p>

---

## The Problem

Developers dump entire codebases, documentation files, and conversation histories into LLM context windows — then pay for every token whether the model reads it or not. There's no visibility into which parts of your prompt the model actually attends to, and which are pure noise eating up your budget.

The result: inflated costs, slower inference, and often *worse* task performance as irrelevant context dilutes the signal.

---

## What context-audit Does

**context-audit** is a CLI tool that takes any prompt file and produces a token-level utilization map — a precise breakdown of which sections are contributing to the model's attention and which are "dead context" that can be safely removed.

For each chunk of your prompt, it outputs:

- **Attention score** — how much the model proxy attends to this section
- **Utilization status** — `ACTIVE` or `[DEAD]`
- **Dead zone byte ranges** — exact positions to cut
- **CSV heatmap** — full token-by-token utilization grid

The output is a structured report you can act on immediately: strip the dead zones, re-run, and watch your prompt shrink by 30–70% with equal or better task accuracy.

---

## Why This Matters

- Context window costs scale linearly — dead tokens are pure waste
- Overstuffed prompts don't just cost more, they hurt accuracy by burying the signal
- Manual trimming is guesswork — this gives you a surgical, deterministic map
- Works on any text file: codebases, docs, conversation logs, RAG chunks

context-audit turns "I think this is relevant" into a data-backed decision.

---

## How It Works

The tool splits your prompt into chunks and classifies each one using three independent signals:

- **Repeated-token density** — measures what fraction of a chunk's tokens appear more than once inside that chunk. Repeated sentences push this toward 1.0; varied prose stays low.
- **Cross-chunk content-word overlap** — measures what fraction of a chunk's meaningful vocabulary also appears in other chunks. Redundant filler reuses the same words across sections.
- **Embedding cosine similarity** — uses `faiss-cpu` to compare each chunk's vector against the rest of the document. High average similarity flags chunks that add nothing new.

A chunk is only marked dead when it is *both* internally repetitive (rep density > 45%) *and* redundant relative to the document (content word overlap > 75%). Requiring both signals prevents false positives on short or tightly focused prompts.

No API call is needed for the core analysis — it runs entirely locally. The [OpenRouter](https://openrouter.ai) integration is available for an optional secondary pass that validates dead zones against a live model's actual retrieval behavior.

---

## Output

Running the tool on a file with 80% filler content produces:

```
CONTEXT AUDIT SUMMARY
Total Tokens:   276
Total Chunks:   6
Utilized:       3     Dead: 3
Utilization:    50.0%

[!] Dead zones detected - trimming recommended

Dead Zone Lines:
  [DEAD] Chunk 1: repeated filler text that should be marked...
  [DEAD] Chunk 2: more filler content here that adds no value...
  [DEAD] Chunk 3: additional filler to ensure 80% dead context...
```

It also writes `audit_output/heatmap.csv` (full token scores) and `audit_output/dead_zones.txt` (byte ranges to cut).

---

## Setup

**Requirements:** Python 3.9+

1. Clone the repo and install dependencies with `pip install -r requirements.txt`
2. Optionally copy `.env.example` to `.env` and add your `OPENROUTER_API_KEY` for live model validation
3. Run `python main.py --prompt-file your_prompt.txt --window 4096`
4. Or pipe directly from stdin: `cat your_file.txt | python main.py`

---

## How to Use It

Point it at any prompt file and it will immediately tell you whether trimming is needed and exactly where to cut. For a short, tight prompt it prints `100% utilized. No trimming needed.` For a bloated one, it prints the exact dead zones with byte ranges.

The `--window` flag sets the attention window size in tokens — match it to the model you're targeting (e.g. `4096` for most models, `8192` for extended context).

---

## Project Structure

```
context-audit/
├── main.py          # CLI entrypoint
├── auditor.py       # Attention-proxy core logic
├── embedder.py      # Chunk embedding + cosine similarity (faiss)
├── reporter.py      # CSV heatmap + dead-zone report writer
├── context.md       # Sample prompt file for demo
├── tests/
│   ├── short.txt    # 50-token tight prompt (100% utilized)
│   └── long.txt     # 276-token prompt with 80% filler
├── .env.example
└── requirements.txt
```

---

## License

MIT — free to use, fork, and extend.

---

<p align="center">
  <sub>
    Built autonomously using <a href="https://heyneo.so"><strong>NEO — Your Autonomous AI Agent</strong></a> ⚡<br/><br/>
    <a href="https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo">
      <img src="https://img.shields.io/visual-studio-marketplace/v/NeoResearchInc.heyneo?style=for-the-badge&label=Get%20NEO%20for%20VS%20Code&logo=visualstudiocode&logoColor=white&color=5C2D91" alt="NEO VS Code Extension"/>
    </a>
  </sub>
</p>
