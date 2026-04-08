"""
crawler.py — Web Crawler Module
Fetches pages from seed URLs, extracts text and links.
"""

import time
import logging
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; LocalSearchBot/1.0; +https://example.com/bot)"
    )
}


class Crawler:
    """
    Crawls a set of seed URLs up to a configurable depth.
    Produces a list of document dicts: {url, title, text, links}.
    """

    def __init__(
        self,
        seed_urls: list[str],
        max_pages: int = 30,
        max_depth: int = 2,
        delay: float = 1.0,
        same_domain_only: bool = True,
        timeout: int = 10,
    ):
        self.seed_urls = seed_urls
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.delay = delay
        self.same_domain_only = same_domain_only
        self.timeout = timeout

        self.visited: set[str] = set()
        self.documents: list[dict] = []

        # Allowed domains derived from seeds
        self._allowed_domains = {urlparse(u).netloc for u in seed_urls}

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def crawl(self) -> list[dict]:
        """Start crawling from seed URLs. Returns list of document dicts."""
        queue: list[tuple[str, int]] = [(url, 0) for url in self.seed_urls]

        while queue and len(self.documents) < self.max_pages:
            url, depth = queue.pop(0)

            if url in self.visited:
                continue
            if depth > self.max_depth:
                continue

            logger.info(f"Crawling [{depth}] {url}")
            doc = self._fetch(url)
            self.visited.add(url)

            if doc is None:
                continue

            self.documents.append(doc)
            time.sleep(self.delay)

            # Enqueue child links
            if depth < self.max_depth:
                for link in doc.get("links", []):
                    if link not in self.visited:
                        queue.append((link, depth + 1))

        logger.info(f"Crawl complete. {len(self.documents)} pages collected.")
        return self.documents

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _fetch(self, url: str) -> dict | None:
        """Fetch a single URL and return a document dict, or None on error."""
        try:
            resp = requests.get(url, headers=HEADERS, timeout=self.timeout)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                logger.debug(f"Skipping non-HTML: {url}")
                return None

            soup = BeautifulSoup(resp.text, "html.parser")
            title = self._extract_title(soup)
            text = self._extract_text(soup)
            links = self._extract_links(soup, url)

            return {
                "url": url,
                "title": title,
                "text": text,
                "links": links,
            }

        except requests.exceptions.RequestException as exc:
            logger.warning(f"Failed to fetch {url}: {exc}")
            return None
        except Exception as exc:
            logger.warning(f"Unexpected error for {url}: {exc}")
            return None

    def _extract_title(self, soup: BeautifulSoup) -> str:
        tag = soup.find("title")
        return tag.get_text(strip=True) if tag else "Untitled"

    def _extract_text(self, soup: BeautifulSoup) -> str:
        """Remove script/style tags, then extract visible text."""
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> list[str]:
        """Extract absolute links from the page, optionally filtered by domain."""
        links = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"].strip()
            absolute = urljoin(base_url, href)
            parsed = urlparse(absolute)

            # Only http/https
            if parsed.scheme not in ("http", "https"):
                continue

            # Strip fragments
            clean = parsed._replace(fragment="").geturl()

            if self.same_domain_only and parsed.netloc not in self._allowed_domains:
                continue

            links.append(clean)

        return list(set(links))
