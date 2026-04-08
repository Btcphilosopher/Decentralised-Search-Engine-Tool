# 🔍 Local Decentralised Search Engine

A fully local, extensible search engine built in Python.
Crawls websites → cleans text → builds a TF-IDF index → ranks results.
No cloud APIs. No accounts. Runs entirely on your machine.

---

## Project Structure

```
search_engine/
  crawler.py      — Web crawler (requests + BeautifulSoup)
  indexer.py      — TF-IDF indexer (scikit-learn)
  search.py       — Ranking engine (cosine similarity + bonuses)
  utils.py        — Text cleaning, snippets, persistence
  main.py         — CLI entry point
  app.py          — Streamlit UI (optional)
  requirements.txt
```

---

## Installation

```bash
cd search_engine
pip install -r requirements.txt
```

---

## Usage

### Option A — CLI (full workflow)

**1. Crawl and build the index (first run)**

```bash
python main.py --crawl
```

Uses default seed URLs (Wikipedia pages for Python, Bitcoin, Search Engine, TF-IDF, Open Source).

**Custom seeds:**

```bash
python main.py --crawl --seeds "https://example.com,https://other.com"
```

**Control crawl size:**

```bash
python main.py --crawl --max-pages 50 --max-depth 2
```

---

**2. Search (index must exist)**

```bash
python main.py --query "information about bitcoin"
python main.py --query "python web scraping" --top 10
```

**3. Interactive search REPL**

```bash
python main.py
# Then type queries at the prompt:
# Search > bitcoin lightning network
# Search > open source python libraries
# Search > quit
```

**4. Crawl then search in one command**

```bash
python main.py --crawl --query "TF-IDF search engine"
```

---

### Option B — Streamlit UI

```bash
streamlit run app.py
```

Opens at http://localhost:8501

- Use the sidebar to configure seeds and trigger a crawl
- Type queries in the search bar
- Results displayed as cards with relevance scores and clickable URLs

---

## How it works

### Crawling
- Fetches pages using `requests` with a polite User-Agent
- Parses HTML with `BeautifulSoup`
- Strips scripts, styles, nav, footer before extracting text
- Follows links up to configurable depth with a rate-limit delay
- Handles HTTP errors and timeouts gracefully

### Indexing
- Cleans text: lowercase, removes punctuation, collapses whitespace
- Optionally removes English stopwords (built-in list, no NLTK needed)
- Builds TF-IDF matrix with unigrams + bigrams (`sklearn`)
- Titles are repeated 3× in the corpus to naturally weight them higher
- Index persisted as `index/tfidf.pkl` + `index/metadata.json`

### Ranking
- Vectorises the query with the same TF-IDF vocabulary
- Computes cosine similarity against all document vectors
- Applies bonus signals:
  - **Title bonus** (+0.15 × fraction of query terms in title)
  - **Frequency bonus** (+0.05 × normalised keyword density)
- Returns top-k results with title, URL, score, and context snippet

---

## Example Output

```
════════════════════════════════════════════════════════════
  Search: "bitcoin lightning network"  —  5 results
════════════════════════════════════════════════════════════

[1] Bitcoin - Wikipedia
    https://en.wikipedia.org/wiki/Bitcoin
    Score: 0.4821  █████████
    …Bitcoin is a decentralised digital currency. The Lightning Network is a…

[2] Open-source software - Wikipedia
    https://en.wikipedia.org/wiki/Open-source_software
    Score: 0.0312  
    …developers use Bitcoin for open-source project donations…
```

---

## Configuration reference

| Flag | Default | Description |
|------|---------|-------------|
| `--crawl` | off | Trigger a fresh crawl |
| `--seeds` | 5 Wikipedia pages | Comma-separated seed URLs |
| `--max-pages` | 25 | Max pages to fetch |
| `--max-depth` | 1 | Link depth from seeds |
| `--query` / `-q` | — | Search query string |
| `--top` / `-n` | 5 | Number of results |

---

## Extending the engine

- **Add more seeds** via `--seeds` or edit `DEFAULT_SEEDS` in `main.py`
- **Tune ranking weights** in `search.py` (`TITLE_BONUS`, `FREQ_BONUS`)
- **Swap vectoriser** in `indexer.py` — try `BM25`, `Word2Vec`, or `sentence-transformers`
- **Persist to SQLite** — replace `save_json` in `utils.py` with an ORM model
