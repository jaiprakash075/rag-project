# # Responsibility: Website crawling
# # Your current file already implements:
# # - Visiting the IT department website.
# # - Discovering links and navigating to other pages.
# # - Restricting the crawl to the specified website section.
# # - Checking robots.txt.
# # - Avoiding repeated URLs.
# # - Saving extracted pages into JSON.

# import json
# import time
# from collections import deque
# from pathlib import Path
# from urllib.parse import urldefrag, urljoin, urlparse
# from urllib.robotparser import RobotFileParser

# import requests

# from backend.app.config import (
#     ALLOWED_HOST,
#     BASE_URL,
#     CRAWLER_REQUEST_DELAY,
#     CRAWLER_USER_AGENT,
#     PAGES_FILE,
# )
# from backend.app.ingestion.content_extraction import extract_page_content

# HEADERS = {
#     "User-Agent": CRAWLER_USER_AGENT,
# }


# def normalize_url(url: str) -> str | None:
#     """Keep URLs within the IT Department website section."""
#     url = urldefrag(url)[0]
#     parsed_url = urlparse(url)

#     if parsed_url.scheme not in ("http", "https"):
#         return None

#     if parsed_url.hostname != ALLOWED_HOST:
#         return None

#     page_path = parsed_url.path.rstrip("/")

#     if page_path != "/it" and not page_path.startswith("/it/"):
#         return None

#     return parsed_url._replace(
#         scheme="https",
#         query="",
#         fragment="",
#     ).geturl().rstrip("/")


# def load_robots_rules(session: requests.Session) -> RobotFileParser:
#     """Read the website's robots.txt before crawling."""
#     robots_url = f"https://{ALLOWED_HOST}/robots.txt"
#     response = session.get(robots_url, timeout=15)

#     if response.status_code == 404:
#         print("robots.txt not found; check the site's crawling policy.")
#         rules = RobotFileParser()
#         rules.set_url(robots_url)
#         rules.parse([])
#         return rules

#     response.raise_for_status()

#     rules = RobotFileParser()
#     rules.set_url(robots_url)
#     rules.parse(response.text.splitlines())
#     return rules


# def crawl_website(max_pages: int = 30) -> list[dict]:
#     """Crawl permitted pages within the IT Department website."""
#     session = requests.Session()
#     session.headers.update(HEADERS)

#     robots_rules = load_robots_rules(session)

#     pages = []
#     visited_urls = set()
#     pending_urls = deque([BASE_URL])

#     while pending_urls and len(visited_urls) < max_pages:
#         current_url = normalize_url(pending_urls.popleft())

#         if not current_url or current_url in visited_urls:
#             continue

#         if not robots_rules.can_fetch(HEADERS["User-Agent"], current_url):
#             print(f"Blocked by robots.txt: {current_url}")
#             visited_urls.add(current_url)
#             continue

#         visited_urls.add(current_url)
#         print(f"[{len(visited_urls)}/{max_pages}] {current_url}")

#         try:
#             response = session.get(current_url, timeout=20)
#             response.raise_for_status()

#             content_type = response.headers.get("Content-Type", "")
#             if "text/html" not in content_type.lower():
#                 continue

#             final_url = normalize_url(response.url)
#             if not final_url:
#                 print("Skipping redirect outside the IT portal.")
#                 continue

#             page = extract_page_content(
#                 response.text,
#                 final_url,
#             )

#             if not page["content"]:
#                 print(f"No text extracted: {final_url}")
#                 continue

#             pages.append(page)

#             for link in page["links"]:
#                 next_url = normalize_url(
#                     urljoin(final_url, link["href"])
#                 )

#                 if next_url and next_url not in visited_urls:
#                     pending_urls.append(next_url)

#         except requests.RequestException as error:
#             print(f"Request failed for {current_url}: {error}")

#         time.sleep(CRAWLER_REQUEST_DELAY)

#     session.close()
#     return pages


# def save_pages(pages: list[dict], output_file: Path = PAGES_FILE) -> None:
#     """Save extracted website pages as UTF-8 JSON."""
#     output_file.parent.mkdir(parents=True, exist_ok=True)

#     with output_file.open("w", encoding="utf-8") as file:
#         json.dump(
#             pages,
#             file,
#             ensure_ascii=False,
#             indent=2,
#         )

#     print(f"\nPages extracted: {len(pages)}")
#     print(f"Saved to: {output_file}")


# if __name__ == "__main__":
#     extracted_pages = crawl_website(max_pages=30)
#     save_pages(extracted_pages)



import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from firecrawl import FirecrawlApp
except ImportError:
    from firecrawl import Firecrawl as FirecrawlApp

from backend.app.config import (
    FIRECRAWL_API_KEY,
    FIRECRAWL_DELAY_SECONDS,
    MANIFEST_FILE,
    MIN_CONTENT_CHARS,
    PAGES_FILE,
    RAW_DATA_DIR,
    TARGET_URLS,
)

logger = logging.getLogger(__name__)


def get_firecrawl_app(api_key: str | None = None) -> FirecrawlApp:
    """Instantiate and return the Firecrawl client."""
    key = api_key or FIRECRAWL_API_KEY
    if not key:
        raise ValueError(
            "FIRECRAWL_API_KEY is missing. Add FIRECRAWL_API_KEY=your_key to backend/.env."
        )
    return FirecrawlApp(api_key=key)


def url_to_slug(url: str) -> str:
    """Turn a URL into a filesystem-safe filename slug."""
    parsed = urlparse(url)
    path = parsed.path.strip("/").replace("/", "_")
    return path if path else "index"


def extract_scrape_data(response: Any, url: str) -> tuple[str, str, dict]:
    """Safely extract title, markdown text, and metadata from Firecrawl response."""
    if response is None:
        return "", "", {}

    if isinstance(response, dict):
        text = response.get("markdown") or response.get("content") or ""
        metadata = response.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = getattr(metadata, "__dict__", {})
        title = metadata.get("title") or metadata.get("ogTitle") or ""
    else:
        text = (
            getattr(response, "markdown", None)
            or getattr(response, "content", None)
            or ""
        )
        metadata_obj = getattr(response, "metadata", None)
        if hasattr(metadata_obj, "model_dump"):
            metadata = metadata_obj.model_dump()
        elif isinstance(metadata_obj, dict):
            metadata = metadata_obj
        elif hasattr(metadata_obj, "__dict__"):
            metadata = metadata_obj.__dict__
        else:
            metadata = {}

        title = (
            metadata.get("title")
            or metadata.get("og_title")
            or getattr(metadata_obj, "title", "")
            or ""
        )

    text = text.strip() if text else ""
    title = title.strip() if title else ""

    if not title:
        slug = url_to_slug(url)
        title = slug.replace("_", " ").title()

    return title, text, metadata


def scrape_page(app: FirecrawlApp, url: str) -> tuple[str, str, dict]:
    """Scrape a single URL using Firecrawl with Markdown extraction."""
    if hasattr(app, "scrape"):
        response = app.scrape(url=url, formats=["markdown"], only_main_content=True)
    elif hasattr(app, "scrape_url"):
        response = app.scrape_url(
            url,
            params={"formats": ["markdown"], "onlyMainContent": True},
        )
    else:
        raise RuntimeError(
            "Firecrawl client does not support scrape or scrape_url."
        )

    title, text, metadata = extract_scrape_data(response, url)

    if not text:
        raise ValueError(f"Empty content returned by Firecrawl for {url}")

    if len(text) < MIN_CONTENT_CHARS:
        logger.warning(
            "Extracted content is unusually short (%d chars) for %s",
            len(text),
            url,
        )

    return title, text, metadata


def save_single_page(
    url: str,
    title: str,
    content: str,
    metadata: dict | None = None,
    output_dir: Path = RAW_DATA_DIR,
) -> Path:
    """Save an individual page JSON file in data/raw/<slug>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = url_to_slug(url)
    filepath = output_dir / f"{slug}.json"

    record = {
        "url": url,
        "title": title,
        "content": content,
        "char_count": len(content),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }

    if metadata:
        record["firecrawl_metadata"] = {
            k: v
            for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool, list, dict)) and v is not None
        }

    with filepath.open("w", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2)

    return filepath


def crawl_website(
    urls: list[str] = TARGET_URLS,
    max_pages: int | None = None,
) -> list[dict]:
    """Scrape the target IT Department URLs via Firecrawl."""
    app = get_firecrawl_app()
    target_list = urls[:max_pages] if max_pages else urls

    print(f"Starting Firecrawl ingestion for {len(target_list)} URLs...")
    pages = []
    manifest = []

    for index, url in enumerate(target_list, start=1):
        print(f"[{index}/{len(target_list)}] Scraping: {url}")
        try:
            title, content, metadata = scrape_page(app, url)
            filepath = save_single_page(url, title, content, metadata)

            pages.append({
                "url": url,
                "title": title,
                "content": content,
                "char_count": len(content),
            })

            manifest.append({
                "url": url,
                "title": title,
                "char_count": len(content),
                "filepath": str(filepath),
            })

            print(f"  Saved -> {filepath.name} ({len(content)} chars, title={title!r})")

        except Exception as error:
            print(f"  Failed for {url}: {error}")
            logger.error("Ingestion failed for %s: %s", url, error)

        if index < len(target_list):
            time.sleep(FIRECRAWL_DELAY_SECONDS)

    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_FILE.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    print(f"\nManifest saved to: {MANIFEST_FILE}")
    return pages


def save_pages(pages: list[dict], output_file: Path = PAGES_FILE) -> None:
    """Save aggregated pages to data/raw/website_pages.json for chunker.py."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(pages, file, ensure_ascii=False, indent=2)

    print(f"Pages extracted: {len(pages)}")
    print(f"Aggregated output saved to: {output_file}")


if __name__ == "__main__":
    extracted_pages = crawl_website()
    save_pages(extracted_pages)