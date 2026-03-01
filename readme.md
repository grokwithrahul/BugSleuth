# Buggy Function Finder

I got tired of grepping through code trying to figure out where bugs actually live. This tool automates the first step of debugging: given a bug report in plain English, it tells you which functions to look at first.

---

## What it does

- Takes a Python codebase and an issue description (like "login crashes with empty email")
- Returns a ranked list of functions most likely related to the bug, with file paths and line numbers
- Works incrementally – caches everything so subsequent runs are fast

---

## How it works (simplified)

1. **Builds a map of your code**  
   Walks through all Python files, parses the AST, and builds a graph of:
   - Files
   - Classes (including nested)
   - Functions (including nested)
   - Who calls whom (best-effort static analysis)

2. **Caches everything**  
   Stores the graph as JSON. Only re-parses files that actually changed (using file hashes).

3. **Matches your bug report to functions**  
   - Uses **GraphCodeBERT** (a transformer trained on code) to turn both the issue and each function into vectors
   - Computes similarity (cosine)
   - If the model isn't available (first run, no GPU), falls back to keyword matching with some hand-picked word pairs
   - Boosts functions that are called a lot – they're more likely to be important

4. **Shows you the top candidates** with line numbers so you can jump straight in

---

## Why I built this

I was debugging a nasty bug in a Django app. The traceback pointed somewhere, but the real issue was three function calls away. I kept thinking: "If I could just describe the problem and have the computer point me at the right function..."

So I built it. It's not perfect, but it works on my projects and saves me time.

---

## What I learned

- **Static analysis is messy** – Python's dynamism makes it impossible to build a perfect call graph statically. I had to accept "good enough" and move on.
- **Caching is non-negotiable** – Nobody will wait 30 seconds for a tool they use repeatedly.
- **Hybrid approaches win** – The ML model is great, but when it fails (no GPU, cold start), keyword fallback keeps the tool useful.
- **Line numbers matter** – Showing just function names isn't enough. Developers need to know where to look.

---

## Tech stack

- Python 3.8+
- `ast` module for parsing
- `transformers` + `torch` for GraphCodeBERT
- Custom graph implementation (just dicts and lists – no heavy dependencies)
- JSON for caching
- `tqdm` for progress bars

---

## Trade-offs I made

| Trade-off | Why |
|-----------|-----|
| Call graph is incomplete | Perfect resolution is impossible without execution. Best-effort is still useful. |
| Only Python | Focus on depth first. Could extend later. |
| GraphCodeBERT is heavy | It's the best model for code understanding. I cache embeddings to mitigate. |
| Keyword fallback is simple | Works well enough when ML isn't available. Good enough for a first pass. |

---

## Quick start

```bash
# Install
pip install torch transformers scikit-learn tqdm

# Run
python find_buggy_functions.py /path/to/code bug_report.txt

# Or type the issue (Ctrl+D to finish)
python find_buggy_functions.py /path/to/code