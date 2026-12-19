"""Usage: python ingest.py [--rebuild]"""

import argparse
import time

from rag.embedder import get_embedder
from rag.store import ingest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="re-embed everything")
    args = parser.parse_args()
    start = time.perf_counter()
    stats = ingest(get_embedder(), rebuild=args.rebuild)
    print(f"{stats} in {time.perf_counter() - start:.1f}s")
