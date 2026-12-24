"""Measure retrieval on questions with known answers: python -m eval [questions.jsonl]

Each line: {"question": "...", "source": "catalysts", "split": "test"}
"source" is the sample_data file name without .md, or null if the notes cannot answer it.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from config import CONFIG
from ingest.embedder import Embedder
from ingest.indexer import Indexer
from retrieve.query import QueryEngine


def evaluate(engine, rows, limit_subject):
    """Return (share with the right source in the top k, mean reciprocal rank, share correctly refused)."""
    ranks, refused = [], []
    for row in rows:
        subject = engine.detect_subject(row["question"]) if limit_subject else None
        results = engine.search(row["question"], subject=subject)
        if row["source"] is None:
            refused.append(not results)
            continue
        found = [Path(r["metadata"]["source_file"]).stem for r in results]
        ranks.append(found.index(row["source"]) + 1 if row["source"] in found else 0)
    recall = sum(r > 0 for r in ranks) / len(ranks) if ranks else 0.0
    mrr = sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0
    return recall, mrr, sum(refused) / len(refused) if refused else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="?", default="eval/questions.jsonl")
    parser.add_argument("--split", help='only use rows with this split, e.g. "dev" for tuning or "test" for reporting')
    parser.add_argument("--model", default=CONFIG["embedding"]["model"], help="embedding model to compare")
    parser.add_argument("--threshold", type=float, default=CONFIG["retrieval"]["similarity_threshold"])
    parser.add_argument("--min-recall", type=float, default=0.0, help="fail below this (used by CI)")
    parser.add_argument("--min-refusal", type=float, default=0.0, help="fail below this (used by CI)")
    args = parser.parse_args()

    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    rows = [r for r in rows if not args.split or r.get("split") == args.split]
    known = {p.stem for p in Path("sample_data").glob("*/*/*.md")}
    unknown = {r["source"] for r in rows if r["source"] is not None} - known
    if not rows or unknown:
        sys.exit(f"No questions to run, or unknown sources: {sorted(unknown)}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        embedder = Embedder(args.model)
        Indexer(path, embedder).index_all_subjects(CONFIG["subjects"], "sample_data")
        engine = QueryEngine(path, threshold=args.threshold, embedder=embedder)
        print(f"\n{len(rows)} questions, {args.model}, threshold {args.threshold}")
        print(f"\n| Search | Recall@{engine.top_k} | MRR | Correct refusals |\n|---|---|---|---|")
        for name, limit_subject in [("All subjects", False), ("Detected subject", True)]:
            recall, mrr, refusal = evaluate(engine, rows, limit_subject)
            print(f"| {name} | {recall:.0%} | {mrr:.2f} | {refusal:.0%} |")

    # The last row is how the app searches
    if recall < args.min_recall or refusal < args.min_refusal:
        sys.exit("Below the required baseline")


if __name__ == "__main__":
    main()
