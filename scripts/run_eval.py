"""Run the labeled evaluation and print top-1 precision.
Usage: `python -m scripts.run_eval`."""
from __future__ import annotations

import json

from app.core.config import get_settings
from app.db.database import SessionLocal
from app.providers.embeddings import build_embedding_provider
from app.services.eval import run_eval


def main() -> None:
    session = SessionLocal()
    try:
        embedder = build_embedding_provider(get_settings())
        report = run_eval(session, embedder)
    finally:
        session.close()

    print(f"\nTop-1 precision: {report['top1_precision']} "
          f"({report['correct']}/{report['total']})\n")
    for r in report["results"]:
        if "correct" not in r:
            print(f"  ? {r['slug']}: {r.get('status')}")
            continue
        mark = "OK " if r["correct"] else "XX "
        pred = r["predicted"] or "(refused)"
        print(f"  {mark} {r['slug']}: expected={r['expected']} predicted={pred}")
    print()


if __name__ == "__main__":
    main()
