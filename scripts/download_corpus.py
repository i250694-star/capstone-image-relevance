"""Download the image corpus from Pexels (free API, no credit card).

Only needed if you want to run the *live* vision path (VISION_PROVIDER=gemini
or ollama) against real image bytes. The default fixture path needs no images.

Setup: get a free key at https://www.pexels.com/api/  (Google/email signup, no
card), then:  PEXELS_API_KEY=... python -m scripts.download_corpus
"""
from __future__ import annotations

import json
import os
import sys

import httpx

CORPUS_PATH = "data/corpus.json"
OUT_DIR = "data/images"
PEXELS_SEARCH = "https://api.pexels.com/v1/search"


def main() -> None:
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        sys.exit("Set PEXELS_API_KEY (free, no credit card: https://www.pexels.com/api/)")

    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)

    client = httpx.Client(headers={"Authorization": key}, timeout=60)
    done = skipped = failed = 0
    for entry in corpus:
        dest = os.path.join(OUT_DIR, entry["filename"])
        if os.path.exists(dest):
            skipped += 1
            continue
        try:
            resp = client.get(PEXELS_SEARCH, params={"query": entry["query"], "per_page": 1})
            resp.raise_for_status()
            photos = resp.json().get("photos", [])
            if not photos:
                print(f"  no result for '{entry['query']}' ({entry['filename']})")
                failed += 1
                continue
            img_url = photos[0]["src"]["large"]
            img = client.get(img_url)
            img.raise_for_status()
            with open(dest, "wb") as out:
                out.write(img.content)
            done += 1
            print(f"  fetched {entry['filename']}  <- {entry['query']}")
        except Exception as exc:  # keep going; the corpus is best-effort
            print(f"  failed {entry['filename']}: {exc}")
            failed += 1
    print(f"\ndownloaded {done}, skipped {skipped} (already present), failed {failed}")


if __name__ == "__main__":
    main()
