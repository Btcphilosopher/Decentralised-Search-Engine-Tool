"""
main.py — Command-Line Interface for the Decentralised Search Engine

Usage:
  # 1. Crawl and build index (first run)
  python main.py --crawl

  # 2. Search
  python main.py --query "bitcoin lightning network"

  # 3. Crawl with custom seed URLs
  python main.py --crawl --seeds "https://example.com,https://other.com"

  # 4. Crawl then immediately search
  python main.py --crawl --query "open source software"
"""

import sys
import argparse
import logging
import pathlib

from crawler import Crawler
from indexer import Indexer
from search import SearchEngine
from utils import save_json, load_json, path_exists

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Default seed URLs — a range of well-known, text-rich sites         #
# ------------------------------------------------------------------ #
DEFAULT_SEEDS = [
    "https://en.wikipedia.org/wiki/Python_(programming_language)",
    "https://en.wikipedia.org/wiki/Bitcoin",
    "https://en.wikipedia.org/wiki/Search_engine",
    "https://en.wikipedia.org/wiki/TF-IDF",
    "https://en.wikipedia.org/wiki/Open-source_software",
]

DOCS_CACHE = pathlib.Path("index/documents.json")


# ------------------------------------------------------------------ #
#  Actions                                                             #
# ------------------------------------------------------------------ #

def action_crawl(seeds: list[str], max_pages: int, max_depth: int) -> list[dict]:
    """Crawl seed URLs and persist raw documents."""
    crawler = Crawler(
        seed_urls=seeds,
        max_pages=max_pages,
        max_depth=max_depth,
        delay=1.0,
        same_domain_only=False,   # Follow links across domains from seeds
    )
    docs = crawler.crawl()
    DOCS_CACHE.parent.mkdir(exist_ok=True)
    save_json(docs, str(DOCS_CACHE))
    logger.info(f"Saved {len(docs)} documents to {DOCS_CACHE}")
    return docs


def action_build_index(docs: list[dict]) -> Indexer:
    """Build and save TF-IDF index from documents."""
    indexer = Indexer()
    indexer.build(docs, remove_stopwords=True)
    indexer.save()
    return indexer


def action_search(engine: SearchEngine, query: str, top_k: int) -> None:
    """Run a query and print results."""
    results = engine.search(query, top_k=top_k)

    if not results:
        print("\n  No results found for that query.\n")
        return

    print(f"\n{'═'*60}")
    print(f"  Search: \"{query}\"  —  {len(results)} results")
    print(f"{'═'*60}")

    for r in results:
        print(r.display())

    print(f"{'═'*60}\n")


# ------------------------------------------------------------------ #
#  Interactive REPL                                                    #
# ------------------------------------------------------------------ #

def interactive_repl(engine: SearchEngine, top_k: int) -> None:
    """Drop into an interactive search loop."""
    print("\n🔍  Local Search Engine — Interactive Mode")
    print("    Type a query and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Search > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        if not query:
            continue

        action_search(engine, query, top_k)


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="🔍 Local Decentralised Search Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--crawl", action="store_true",
        help="Crawl seed URLs and rebuild the index",
    )
    parser.add_argument(
        "--seeds", type=str, default="",
        help="Comma-separated list of seed URLs (overrides defaults)",
    )
    parser.add_argument(
        "--query", "-q", type=str, default="",
        help="Search query. If omitted, enters interactive mode.",
    )
    parser.add_argument(
        "--top", "-n", type=int, default=5,
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--max-pages", type=int, default=25,
        help="Max pages to crawl (default: 25)",
    )
    parser.add_argument(
        "--max-depth", type=int, default=1,
        help="Max crawl depth from seeds (default: 1)",
    )

    args = parser.parse_args()

    # ── Step 1: Determine seeds ──────────────────────────────────────
    seeds = (
        [s.strip() for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else DEFAULT_SEEDS
    )

    # ── Step 2: Crawl (if requested or no index exists) ──────────────
    indexer = Indexer()

    if args.crawl or not indexer.load():
        if not args.crawl:
            logger.info("No existing index found. Starting crawl…")

        docs = action_crawl(seeds, args.max_pages, args.max_depth)
        if not docs:
            logger.error("Crawl returned no documents. Exiting.")
            sys.exit(1)

        indexer = action_build_index(docs)
    else:
        logger.info(f"Loaded existing index ({indexer.doc_count} documents).")

    # ── Step 3: Search ───────────────────────────────────────────────
    engine = SearchEngine(indexer)

    if args.query:
        action_search(engine, args.query, args.top)
    else:
        interactive_repl(engine, args.top)


if __name__ == "__main__":
    main()
