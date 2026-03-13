import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser

# python wikipedia_crawler.py "https://en.wikipedia.org/wiki/Alan_Turing" --links-per-page 5 --depth 2 --output training_wiki.txt

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = "GPTDIYWikipediaCrawler/1.0 (personal educational use)"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(BASE_DIR, "data", "corpora")
BLOCK_TAGS = {
    "p",
    "div",
    "section",
    "ul",
    "ol",
    "li",
    "dl",
    "dt",
    "dd",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}
SKIP_PREFIXES = (
    "Help:",
    "File:",
    "Portal:",
    "Special:",
    "Template:",
    "Template_talk:",
    "Talk:",
    "User:",
    "User_talk:",
    "Wikipedia:",
    "Category:",
    "Draft:",
    "Module:",
    "Book:",
)


class WikipediaHTMLParser(HTMLParser):
    def __init__(self, max_links):
        super().__init__(convert_charrefs=True)
        self.max_links = max_links
        self.links = []
        self.text_parts = []
        self._ignored_tag_stack = []
        self._current_link = None

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        classes = set(attr_map.get("class", "").split())

        if tag in {"table", "style", "script", "sup", "math"} or classes.intersection(
            {"reference", "navbox", "infobox", "reflist"}
        ):
            self._ignored_tag_stack.append(tag)
            return

        if self._ignored_tag_stack:
            return

        if tag in BLOCK_TAGS:
            self.text_parts.append("\n")

        if tag == "a":
            href = attr_map.get("href", "")
            self._current_link = href

    def handle_endtag(self, tag):
        if self._ignored_tag_stack:
            if tag == self._ignored_tag_stack[-1]:
                self._ignored_tag_stack.pop()
            return

        if tag == "a":
            self._current_link = None

        if tag in BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "br" and not self._ignored_tag_stack:
            self.text_parts.append("\n")

    def handle_comment(self, data):
        return

    def handle_data(self, data):
        if self._ignored_tag_stack:
            return

        cleaned = re.sub(r"\s+", " ", data)
        if cleaned.strip():
            self.text_parts.append(cleaned)
            if self._current_link and len(self.links) < self.max_links:
                title = href_to_title(self._current_link)
                if title and title not in self.links:
                    self.links.append(title)

    def get_text(self):
        text = "".join(self.text_parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def href_to_title(href):
    if not href.startswith("/wiki/"):
        return None
    if href.startswith("/wiki/Main_Page"):
        return None

    path = href.split("#", 1)[0]
    raw_title = path.removeprefix("/wiki/")
    title = urllib.parse.unquote(raw_title).replace("_", " ").strip()
    if not title or ":" in title:
        return None
    if title.startswith(SKIP_PREFIXES):
        return None
    return title


def fetch_json(url, user_agent):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def article_title_from_url(url):
    parsed = urllib.parse.urlparse(url)
    if "/wiki/" not in parsed.path:
        raise ValueError("The start URL must be a Wikipedia article URL like https://en.wikipedia.org/wiki/Alan_Turing")
    return urllib.parse.unquote(parsed.path.split("/wiki/", 1)[1]).replace("_", " ")


def build_parse_url(title):
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "formatversion": "2",
        "format": "json",
        "redirects": "1",
    }
    return f"{WIKIPEDIA_API}?{urllib.parse.urlencode(params)}"


def fetch_article_html(title, user_agent):
    payload = fetch_json(build_parse_url(title), user_agent)
    if "error" in payload:
        info = payload["error"].get("info", "Unknown API error")
        raise ValueError(f"Failed to fetch '{title}': {info}")
    return payload["parse"]["title"], payload["parse"]["text"]


def extract_text_and_links(html, max_links):
    parser = WikipediaHTMLParser(max_links=max_links)
    parser.feed(html)
    return parser.get_text(), parser.links[:max_links]


def append_article(output_path, title, url, depth, text):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as handle:
        handle.write(f"\n\n### ARTICLE: {title}\n")
        handle.write(f"### URL: {url}\n")
        handle.write(f"### DEPTH: {depth}\n\n")
        handle.write(text.strip())
        handle.write("\n")


def crawl_article(title, depth, max_depth, links_per_page, output_path, visited, user_agent, delay_seconds):
    normalized = title.strip()
    if normalized in visited:
        return

    visited.add(normalized)
    canonical_title, html = fetch_article_html(normalized, user_agent)
    text, links = extract_text_and_links(html, links_per_page)
    article_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(canonical_title.replace(' ', '_'))}"
    append_article(output_path, canonical_title, article_url, depth, text)
    print(f"[depth {depth}] saved: {canonical_title} ({len(links)} links queued)")

    if depth >= max_depth:
        return

    for child_title in links:
        time.sleep(delay_seconds)
        try:
            crawl_article(
                title=child_title,
                depth=depth + 1,
                max_depth=max_depth,
                links_per_page=links_per_page,
                output_path=output_path,
                visited=visited,
                user_agent=user_agent,
                delay_seconds=delay_seconds,
            )
        except Exception as exc:
            print(f"skipped '{child_title}': {exc}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a Wikipedia article and recursively append the first N article links to a text file."
    )
    parser.add_argument("start_url", help="Wikipedia article URL to start from.")
    parser.add_argument(
        "--output",
        default=os.path.join(CORPUS_DIR, "training_wiki.txt"),
        help="Output txt file. Existing content is preserved and new articles are appended.",
    )
    parser.add_argument(
        "--links-per-page",
        type=int,
        default=5,
        help="How many article links to follow from each page, in reading order.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=1,
        help="Recursion depth. 0 means only the starting article.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between recursive requests to avoid hammering Wikipedia.",
    )
    parser.add_argument(
        "--user-agent",
        default=DEFAULT_USER_AGENT,
        help="Custom User-Agent header for Wikipedia requests.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.links_per_page < 0:
        raise ValueError("--links-per-page must be >= 0")
    if args.depth < 0:
        raise ValueError("--depth must be >= 0")
    if args.delay < 0:
        raise ValueError("--delay must be >= 0")

    start_title = article_title_from_url(args.start_url)
    visited = set()

    crawl_article(
        title=start_title,
        depth=0,
        max_depth=args.depth,
        links_per_page=args.links_per_page,
        output_path=args.output,
        visited=visited,
        user_agent=args.user_agent,
        delay_seconds=args.delay,
    )
    print(f"done: wrote {len(visited)} unique articles to {args.output}")


if __name__ == "__main__":
    main()
