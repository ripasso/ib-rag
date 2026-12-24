"""Index everything under <dir>/<subject>/ (default: data): python -m ingest [dir]"""
import sys

from config import CONFIG
from ingest.indexer import Indexer

if __name__ == "__main__":
    base_dir = sys.argv[1] if len(sys.argv) > 1 else "./data"
    counts = Indexer().index_all_subjects(CONFIG["subjects"], base_dir)
    print(counts)
    if not any(counts.values()):
        sys.exit(f"Nothing indexed: no .txt or .md files under {base_dir}/<subject>/<document type>/")
