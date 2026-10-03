"""Retrieval eval. Manual: not collected by pytest (it lives outside tests/).

Ingests the documents in scripts/eval_questions.json into a SCRATCH data dir and
Chroma dir (never the real ones), using the app's own chunker, local embedder and
hybrid query(), then checks for each question whether its expected phrase is in the
top-k retrieved chunks. No LLM calls, and no document text leaves the machine: the
cloud embedding fallbacks are disabled and the local model is required.

Two modes:
  isolated  each document in its own owner, so only chunking is measured
            (hit@3 is automatic for a document with <= 3 chunks: see hit@1 and rank)
  combined  all documents in one owner, as for a user with several contracts; a hit
            only counts if the chunk comes from the question's document

Usage:
  .venv/Scripts/python scripts/eval_retrieval.py [--top-k 3] [--json-out FILE] [--compare BASELINE.json]
The JSON holds ids, ranks, sizes and counts only (no document text).
"""
from __future__ import annotations

import os

# Before anything imports the ingest code. The app no longer has cloud embedding
# fallbacks; blanking these keys anyway keeps the eval safe if one ever came back.
for _name in ("HF_TOKEN", "HF_API_KEY", "OPENAI_API_KEY"):
    os.environ[_name] = ""
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from chromadb.api.client import SharedSystemClient  # noqa: E402

from ingest.embed_store import ChromaIngestor  # noqa: E402
from ingest.parse_documents import read_text_from_path  # noqa: E402

QUESTIONS_FILE = REPO / "scripts" / "eval_questions.json"
COMBINED_OWNER = "eval-all"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def words(text: str) -> int:
    return len(text.split())


def size_stats(sizes: list[int]) -> dict:
    return {
        "chunks": len(sizes),
        "min_words": min(sizes) if sizes else 0,
        "median_words": statistics.median(sizes) if sizes else 0,
        "max_words": max(sizes) if sizes else 0,
        "over_600_words": sum(1 for s in sizes if s > 600),
    }


def evaluate(ingestor: ChromaIngestor, questions: list[dict], owner_for, source_for, top_k: int) -> list[dict]:
    results = []
    for q in questions:
        retrieved = ingestor.query(q["question"], owner=owner_for(q), top_k=top_k)
        expected = normalize(q["expected"])
        rank = next(
            (i for i, r in enumerate(retrieved)
             if expected in normalize(r["text"]) and r["metadata"].get("source") == source_for(q)),
            None,
        )
        results.append({
            "id": q["id"],
            "document": q["document"],
            "hit": rank is not None,
            "hit_at_1": rank == 0,
            "rank": None if rank is None else rank + 1,
            "retrieved": len(retrieved),
            "context_words": sum(words(r["text"]) for r in retrieved),
            "answer_chunk_words": None if rank is None else words(retrieved[rank]["text"]),
        })
    return results


def summarize(results: list[dict], docs: list[str]) -> dict:
    out = {}
    for doc in docs + ["overall"]:
        rows = [r for r in results if doc == "overall" or r["document"] == doc]
        if not rows:
            continue
        out[doc] = {
            "questions": len(rows),
            "hit_at_k": sum(r["hit"] for r in rows) / len(rows),
            "hit_at_1": sum(r["hit_at_1"] for r in rows) / len(rows),
            "median_context_words": statistics.median(r["context_words"] for r in rows),
        }
    return out


def remove_scratch(scratch: Path, ingestor: ChromaIngestor | None) -> None:
    """The scratch dir holds copies of the documents, so it must really go. On Windows
    Chroma keeps its files open until the client is closed and its cache cleared."""
    if ingestor is not None:
        ingestor.client.close()
        SharedSystemClient.clear_system_cache()
    gc.collect()
    shutil.rmtree(scratch, ignore_errors=True)
    if scratch.exists():
        print(f"WARNING: could not delete the scratch dir (it holds document copies): {scratch}", file=sys.stderr)


def pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json-out", type=Path, help="write the results (no document text) here")
    parser.add_argument("--compare", type=Path, help="a previous --json-out file to show before/after")
    parser.add_argument("--keep", action="store_true", help="keep the scratch dirs (their path is printed)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    spec = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    documents = {key: REPO / rel for key, rel in spec["documents"].items()}
    missing = sorted(key for key, path in documents.items() if not path.is_file())
    present = [key for key in documents if key not in missing]
    questions = [q for q in spec["questions"] if q["document"] in present]

    scratch = Path(tempfile.mkdtemp(prefix="legalllms_eval_"))
    try:
        ingestor = ChromaIngestor(persist_dir=scratch / "chroma")
        if ingestor.embedder is None:
            raise SystemExit("the local embedding model didn't load; refusing to run on the hash fallback")

        stats, extracted = {}, {}
        data_dir = scratch / "data"
        data_dir.mkdir()
        for key in present:
            copy = data_dir / documents[key].name
            shutil.copyfile(documents[key], copy)  # like an upload: the app reads its own copy
            text = read_text_from_path(copy)
            extracted[key] = words(text)
            # A phrase that isn't in the extracted text is a broken question, not a retrieval miss.
            broken = [q["id"] for q in questions if q["document"] == key and normalize(q["expected"]) not in normalize(text)]
            if broken:
                raise SystemExit(f"expected phrase not in the extracted text of {key}: {', '.join(broken)}")
            for owner in (f"eval-{key}", COMBINED_OWNER):
                ingestor.ingest_file(copy, owner=owner, force=True)
            got = ingestor.collection.get(where={"owner": f"eval-{key}"}, include=["documents"])
            stats[key] = {"extracted_words": extracted[key], **size_stats([words(t) for t in got["documents"]])}

        source = {key: documents[key].name for key in present}
        isolated = evaluate(ingestor, questions, lambda q: f"eval-{q['document']}", lambda q: source[q["document"]], args.top_k)
        combined = evaluate(ingestor, questions, lambda q: COMBINED_OWNER, lambda q: source[q["document"]], args.top_k)
    finally:
        if args.keep:
            print(f"(scratch kept at {scratch})")
        else:
            remove_scratch(scratch, locals().get("ingestor"))

    report = {
        "top_k": args.top_k,
        "embedder": ingestor.embedding_model,
        "missing_documents": missing,
        "chunk_stats": stats,
        "isolated": {"summary": summarize(isolated, present), "questions": isolated},
        "combined": {"summary": summarize(combined, present), "questions": combined},
    }

    k = args.top_k
    print(f"Retrieval eval: {len(questions)} questions, top-{k}, embedder {ingestor.embedding_model} (local), no LLM calls")
    if missing:
        print(f"  skipped (file not found): {', '.join(missing)}")
    print("\nChunks per document (words):")
    print(f"  {'document':<20} {'extracted':>9} {'chunks':>6} {'min':>5} {'median':>7} {'max':>5} {'>600':>5}")
    for key, s in stats.items():
        print(f"  {key:<20} {s['extracted_words']:>9} {s['chunks']:>6} {s['min_words']:>5} {s['median_words']:>7} {s['max_words']:>5} {s['over_600_words']:>5}")
    for mode, rows in (("isolated", isolated), ("combined", combined)):
        print(f"\n{mode}: hit@{k} / hit@1 / median words in the top {k}")
        for doc, s in report[mode]["summary"].items():
            print(f"  {doc:<20} {pct(s['hit_at_k'])} / {pct(s['hit_at_1'])} / {s['median_context_words']:>6}")
        misses = [r["id"] for r in rows if not r["hit"]]
        ranks = ", ".join(f"{r['id']}:{r['rank'] or '-'}" for r in rows)
        print(f"  ranks: {ranks}")
        print(f"  misses: {', '.join(misses) or 'none'}")

    if args.compare:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        print(f"\nBefore -> after (vs {args.compare.name}):")
        for key in stats:
            b = before["chunk_stats"].get(key)
            if b:
                print(f"  {key:<20} chunks {b['chunks']} -> {stats[key]['chunks']}, max words {b['max_words']} -> {stats[key]['max_words']}")
        for mode in ("isolated", "combined"):
            for doc, s in report[mode]["summary"].items():
                b = before[mode]["summary"].get(doc)
                if b:
                    print(f"  {mode:<8} {doc:<20} hit@{k} {pct(b['hit_at_k'])} -> {pct(s['hit_at_k'])}, "
                          f"hit@1 {pct(b['hit_at_1'])} -> {pct(s['hit_at_1'])}, "
                          f"words in top {k} {b['median_context_words']} -> {s['median_context_words']}")

    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
