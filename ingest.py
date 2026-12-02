"""
Crawl the client's website, chunk the text, embed with Gemini, and store in Pinecone.

Usage:
    python ingest.py                 # uses SITE_URL from .env
    python ingest.py https://site.com --max-pages 50
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import deque
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
SKIP_EXT = re.compile(
    r"\.(jpg|jpeg|png|gif|svg|webp|ico|pdf|zip|rar|mp4|mp3|avi|mov|css|js|xml|json|woff2?|ttf|eot)$",
    re.I,
)
SKIP_PATH = re.compile(r"/(wp-admin|wp-json|cart|checkout|my-account|login|signin|feed)(/|$)", re.I)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------------------------------------------------------- crawling
def norm_host(netloc):
    return netloc.lower().removeprefix("www.")


def normalize(url):
    url, _ = urldefrag(url)
    p = urlparse(url)
    path = p.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    query = f"?{p.query}" if p.query else ""
    return f"{p.scheme}://{p.netloc.lower()}{path}{query}"


def sitemap_urls(base, session):
    urls = []
    for sm in (urljoin(base, "/sitemap.xml"), urljoin(base, "/sitemap_index.xml")):
        try:
            r = session.get(sm, timeout=15)
            if r.status_code != 200 or "<loc>" not in r.text:
                continue
            locs = re.findall(r"<loc>\s*(.*?)\s*</loc>", r.text)
            for loc in locs:
                if loc.endswith(".xml"):  # nested sitemap
                    try:
                        sub = session.get(loc, timeout=15).text
                        urls += re.findall(r"<loc>\s*(.*?)\s*</loc>", sub)
                    except requests.RequestException:
                        pass
                else:
                    urls.append(loc)
            if urls:
                break
        except requests.RequestException:
            pass
    return urls


def decode_cf_email(hexstr):
    """Decode Cloudflare's obfuscated emails (data-cfemail / #hex links)."""
    try:
        key = int(hexstr[:2], 16)
        return "".join(chr(int(hexstr[i : i + 2], 16) ^ key) for i in range(2, len(hexstr), 2))
    except ValueError:
        return ""


def extract(html, url):
    soup = BeautifulSoup(html, "lxml")
    for el in soup.select("[data-cfemail]"):
        el.replace_with(decode_cf_email(el["data-cfemail"]))
    for a in soup.select('a[href*="/cdn-cgi/l/email-protection#"]'):
        email = decode_cf_email(a["href"].split("#", 1)[1])
        if email and email not in a.get_text():
            a.replace_with(f"{a.get_text(' ', strip=True)} ({email})".strip())
    title = (soup.title.string or "").strip() if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"})
    description = meta.get("content", "").strip() if meta else ""

    links = [a["href"] for a in soup.find_all("a", href=True)]

    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form", "button", "nav"]):
        tag.decompose()

    root = soup.find("main") or soup.body or soup
    lines = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "address", "blockquote", "span", "div"]):
        # only take "leaf-ish" text blocks to avoid duplicates
        if el.name in ("div", "span") and el.find(["p", "li", "h1", "h2", "h3", "h4", "div"]):
            continue
        text = " ".join(el.get_text(" ", strip=True).split())
        if len(text) < 3:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            text = f"\n## {text}"
        elif el.name == "li":
            text = f"- {text}"
        lines.append(text)

    # footer usually holds contact info / address / hours
    footer = soup.find("footer")
    if footer and root is not soup.body:
        lines.append("\n## Footer\n" + " ".join(footer.get_text(" ", strip=True).split()))

    # de-duplicate consecutive repeats
    deduped, seen = [], set()
    for line in lines:
        if line not in seen:
            deduped.append(line)
            seen.add(line)
    text = "\n".join(deduped).strip()
    if description:
        text = f"{description}\n{text}"
    return title, text, links


def crawl(start_url, max_pages):
    session = requests.Session()
    session.headers.update(HEADERS)
    host = norm_host(urlparse(start_url).netloc)

    queue = deque([normalize(start_url)])
    for u in sitemap_urls(start_url, session):
        if norm_host(urlparse(u).netloc) == host:
            queue.append(normalize(u))

    seen, pages = set(), []
    while queue and len(pages) < max_pages:
        url = queue.popleft()
        if url in seen:
            continue
        seen.add(url)
        if SKIP_EXT.search(urlparse(url).path) or SKIP_PATH.search(urlparse(url).path):
            continue
        try:
            r = session.get(url, timeout=20)
        except requests.RequestException as e:
            print(f"  ! {url} ({e.__class__.__name__})")
            continue
        if r.status_code != 200 or "text/html" not in r.headers.get("Content-Type", ""):
            continue

        title, text, links = extract(r.text, r.url)
        if len(text) > 80:
            pages.append({"url": r.url, "title": title, "text": text})
            print(f"  [{len(pages):>3}] {title[:60] or url}  ({len(text)} chars)")

        for href in links:
            nxt = normalize(urljoin(r.url, href))
            p = urlparse(nxt)
            if p.scheme in ("http", "https") and norm_host(p.netloc) == host and nxt not in seen:
                queue.append(nxt)
        time.sleep(0.2)  # be polite
    return pages


# ---------------------------------------------------------------- chunking
def chunk_text(text, size=1200, overlap=200):
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur}\n{p}" if cur else p
            continue
        if cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p if overlap else p
        else:
            cur = p
        while len(cur) > size:  # very long paragraph
            chunks.append(cur[:size])
            cur = cur[size - overlap :]
    if cur.strip():
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default=config.SITE_URL)
    ap.add_argument("--max-pages", type=int, default=config.MAX_PAGES)
    ap.add_argument("--keep", action="store_true", help="don't wipe existing vectors in the namespace")
    args = ap.parse_args()

    if not args.url or "example.com" in args.url:
        raise SystemExit("Set SITE_URL in .env (or pass the URL as an argument).")
    if not args.url.startswith(("http://", "https://")):
        args.url = "https://" + args.url

    from services import embed, get_index  # imported here so --help works without keys

    print(f"\n1) Crawling {args.url} (max {args.max_pages} pages)...")
    pages = crawl(args.url, args.max_pages)
    if not pages:
        raise SystemExit(
            "No content scraped. The site may be JavaScript-rendered or blocking bots."
        )
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "pages.json"), "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"\n2) Chunking {len(pages)} pages...")
    records, seen_hashes = [], set()
    for page in pages:
        for i, chunk in enumerate(chunk_text(page["text"])):
            h = hashlib.md5(chunk.encode()).hexdigest()
            if h in seen_hashes:  # skip boilerplate repeated across pages
                continue
            seen_hashes.add(h)
            records.append(
                {
                    "id": h,
                    "text": f"Page: {page['title']}\n{chunk}",
                    "url": page["url"],
                    "title": page["title"],
                }
            )
    print(f"   {len(records)} unique chunks")

    print(f"\n3) Embedding with {config.GEMINI_EMBED_MODEL}...")
    vectors = embed([r["text"] for r in records], task_type="RETRIEVAL_DOCUMENT")

    print(f"\n4) Uploading to Pinecone index '{config.PINECONE_INDEX}' / namespace '{config.PINECONE_NAMESPACE}'...")
    index = get_index(create_if_missing=True)
    if not args.keep:
        try:
            index.delete(delete_all=True, namespace=config.PINECONE_NAMESPACE)
        except Exception:
            pass  # namespace doesn't exist yet
    batch = []
    for rec, vec in zip(records, vectors):
        batch.append(
            {
                "id": rec["id"],
                "values": vec,
                "metadata": {"text": rec["text"], "url": rec["url"], "title": rec["title"]},
            }
        )
        if len(batch) == 100:
            index.upsert(vectors=batch, namespace=config.PINECONE_NAMESPACE)
            batch = []
    if batch:
        index.upsert(vectors=batch, namespace=config.PINECONE_NAMESPACE)

    print(f"\nDone. {len(records)} chunks from {len(pages)} pages are in Pinecone.")
    print("Start the assistant with:  python app.py")


if __name__ == "__main__":
    main()
