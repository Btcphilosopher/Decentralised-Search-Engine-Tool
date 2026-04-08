"""
app.py — Streamlit UI for the Local Search Engine

Run with:
  streamlit run app.py
"""

import sys
import pathlib
import logging

import streamlit as st

# Allow imports from the same directory
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from indexer import Indexer
from search import SearchEngine
from crawler import Crawler
from utils import save_json

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Page config                                                         #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="🔍 Local Search Engine",
    page_icon="🔍",
    layout="wide",
)

# ------------------------------------------------------------------ #
#  Custom CSS — Anglo-futurist dark theme                              #
# ------------------------------------------------------------------ #
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0a0f;
    color: #e0ddd8;
  }

  .main-title {
    font-size: 2.8rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #c9a84c;
    text-align: center;
    margin-bottom: 0.2rem;
  }

  .sub-title {
    text-align: center;
    font-size: 0.85rem;
    color: #6b7280;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 2rem;
  }

  .result-card {
    background: #111118;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #c9a84c;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
  }

  .result-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #7dd3fc;
    margin-bottom: 0.25rem;
  }

  .result-url {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #4ade80;
    margin-bottom: 0.5rem;
    word-break: break-all;
  }

  .result-snippet {
    font-size: 0.88rem;
    color: #9ca3af;
    line-height: 1.6;
  }

  .result-score {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #c9a84c;
    margin-top: 0.5rem;
  }

  .stat-box {
    background: #111118;
    border: 1px solid #1e1e2e;
    border-radius: 6px;
    padding: 0.8rem;
    text-align: center;
  }

  .stTextInput > div > div > input {
    background: #111118 !important;
    border: 1px solid #c9a84c !important;
    color: #e0ddd8 !important;
    border-radius: 4px;
    font-size: 1rem;
  }

  .stButton > button {
    background: #c9a84c !important;
    color: #0a0a0f !important;
    font-weight: 600;
    border: none;
    border-radius: 4px;
    padding: 0.5rem 2rem;
  }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Session state                                                       #
# ------------------------------------------------------------------ #
def get_engine() -> SearchEngine | None:
    """Load or return cached search engine from session state."""
    if "engine" not in st.session_state:
        indexer = Indexer()
        if indexer.load():
            st.session_state["engine"] = SearchEngine(indexer)
            st.session_state["doc_count"] = indexer.doc_count
        else:
            st.session_state["engine"] = None
            st.session_state["doc_count"] = 0
    return st.session_state["engine"]


# ------------------------------------------------------------------ #
#  Layout                                                              #
# ------------------------------------------------------------------ #
st.markdown('<div class="main-title">🔍 LOCAL SEARCH ENGINE</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Decentralised · TF-IDF Ranked · Runs Locally</div>', unsafe_allow_html=True)

engine = get_engine()

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Index Control")

    doc_count = st.session_state.get("doc_count", 0)
    if doc_count:
        st.success(f"✅ Index loaded: {doc_count} documents")
    else:
        st.warning("⚠️ No index found. Crawl to build one.")

    st.markdown("---")
    st.markdown("**Seed URLs** (one per line)")
    default_seeds = "\n".join([
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://en.wikipedia.org/wiki/Bitcoin",
        "https://en.wikipedia.org/wiki/Search_engine",
        "https://en.wikipedia.org/wiki/TF-IDF",
        "https://en.wikipedia.org/wiki/Open-source_software",
    ])
    seed_text = st.text_area("Seeds", value=default_seeds, height=160)
    max_pages = st.slider("Max pages to crawl", 5, 100, 20)
    max_depth = st.slider("Max crawl depth", 0, 3, 1)

    if st.button("🕷  Crawl & Build Index"):
        seeds = [s.strip() for s in seed_text.splitlines() if s.strip()]
        with st.spinner("Crawling… this may take a minute."):
            crawler = Crawler(
                seed_urls=seeds,
                max_pages=max_pages,
                max_depth=max_depth,
                delay=0.5,
                same_domain_only=False,
            )
            docs = crawler.crawl()

        if docs:
            with st.spinner("Building index…"):
                from indexer import Indexer as Idx
                idx = Idx()
                idx.build(docs, remove_stopwords=True)
                idx.save()
                st.session_state["engine"] = SearchEngine(idx)
                st.session_state["doc_count"] = idx.doc_count
            st.success(f"✅ Index built: {idx.doc_count} documents")
            st.rerun()
        else:
            st.error("Crawl returned no documents.")

    st.markdown("---")
    st.markdown("### 📖 How it works")
    st.markdown("""
1. **Crawl** seed URLs with BeautifulSoup
2. **Index** with TF-IDF + bigrams
3. **Rank** via cosine similarity + title & frequency bonuses
4. **Search** locally — no cloud APIs
    """)


# ── Search bar ───────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 6, 1])
with col2:
    query = st.text_input(
        "Query",
        placeholder='e.g. "bitcoin lightning network" or "python web scraping"',
        label_visibility="collapsed",
    )
    col_a, col_b, col_c = st.columns([2, 1, 2])
    with col_b:
        search_clicked = st.button("Search", use_container_width=True)

top_k = 8


# ── Results ──────────────────────────────────────────────────────────
if query and (search_clicked or True):
    if engine is None:
        st.error("No index available. Use the sidebar to crawl and build an index first.")
    else:
        results = engine.search(query, top_k=top_k)

        st.markdown(f"#### {len(results)} results for *\"{query}\"*")

        if not results:
            st.info("No results found. Try a different query or crawl more pages.")
        else:
            for r in results:
                score_pct = min(int(r.score * 100), 100)
                st.markdown(f"""
<div class="result-card">
  <div class="result-title">[{r.rank}] {r.title}</div>
  <div class="result-url"><a href="{r.url}" target="_blank" style="color:#4ade80;">{r.url}</a></div>
  <div class="result-snippet">{r.snippet}</div>
  <div class="result-score">relevance score: {r.score:.4f}</div>
</div>
""", unsafe_allow_html=True)
