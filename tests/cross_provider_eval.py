from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

import agent.loop as loop_module
from agent import AgentLoop
from agent.logging import AgentLogger
from ingest.embed_store import ChromaIngestor
from providers import create_provider

# Each question is empirically verified against the current ./chroma_db corpus
# (data/sample_contract.pdf + data/service_agreement.txt) — see the ad hoc
# ChromaIngestor.query() checks run before finalizing these — to actually
# exercise the behavior its label claims, not just hopefully exercise it.
QUESTIONS = [
    ("Q1_direct_answer", "How many days does the customer have to pay an invoice before late interest starts accruing?"),
    ("Q2_needs_context", "Is there a cap on liability for breaches of confidentiality, and if so what is it?"),
    ("Q3_needs_second_search", "If a hurricane shuts down our data center for two weeks, are we still on the hook for our contractual obligations?"),
    ("Q4_out_of_scope", "Does this agreement include a money-back guarantee or refund policy for the customer?"),
    ("Q5_ambiguous", "How much advance notice do I need to give to end this agreement?"),
]

PROVIDERS = ["ollama", "groq", "nvidia"]


def _install_citation_spy() -> list[list[str]]:
    """Monkeypatches agent.loop._extract_citations to also record the raw,
    pre-validation chunk_ids the model wrote, so this eval can tell hallucinated
    (silently dropped) IDs apart from IDs that simply never appeared."""
    captured: list[list[str]] = []
    original = loop_module._extract_citations

    def spy(text: str):
        clean, ids = original(text)
        captured.append(list(ids))
        return clean, ids

    loop_module._extract_citations = spy
    return captured


def main() -> None:
    load_dotenv()
    captured_raw_ids = _install_citation_spy()

    ingestor = ChromaIngestor(persist_dir="./chroma_db")
    logger = AgentLogger(log_path="./logs/cross_provider_eval_trace.jsonl")

    results: list[dict] = []
    for provider_name in PROVIDERS:
        print(f"\n{'=' * 90}\nPROVIDER: {provider_name}\n{'=' * 90}")
        try:
            provider = create_provider(provider_name)
        except Exception as exc:
            print(f"  [SKIPPED] could not construct provider: {exc!r}")
            continue

        agent = AgentLoop(
            provider,
            ingestor,
            provider_name=provider_name,
            model_name=getattr(provider, "model", "unknown"),
            logger=logger,
        )

        for q_id, question in QUESTIONS:
            print(f"\n--- {q_id} ---\nQ: {question}")
            before = len(captured_raw_ids)
            try:
                result = agent.ask(question)
            except Exception as exc:
                print(f"  [ERROR] {exc!r}")
                results.append({
                    "provider": provider_name,
                    "question_id": q_id,
                    "question": question,
                    "error": repr(exc),
                })
                continue

            raw_ids = captured_raw_ids[before] if len(captured_raw_ids) > before else []
            validated_ids = [c.chunk_id for c in result.citations]
            hallucinated = sorted(set(raw_ids) - set(validated_ids))
            all_exist = all(ingestor.get_chunk(cid) is not None for cid in validated_ids)

            print(f"  Answer: {result.answer}")
            print(f"  Tool calls: {len(result.tool_trace)}  Iterations: {result.iterations}  Hit cap: {result.incomplete}")
            print(f"  Raw cited IDs: {raw_ids}")
            print(f"  Validated citations: {validated_ids}  (all exist in Chroma: {all_exist})")
            if hallucinated:
                print(f"  HALLUCINATED / DROPPED IDs: {hallucinated}")

            results.append({
                "provider": provider_name,
                "model": getattr(provider, "model", "unknown"),
                "question_id": q_id,
                "question": question,
                "answer": result.answer,
                "tool_calls": len(result.tool_trace),
                "tool_names": [t.tool_name for t in result.tool_trace],
                "iterations": result.iterations,
                "hit_cap": result.incomplete,
                "raw_cited_ids": raw_ids,
                "validated_citations": validated_ids,
                "hallucinated_ids": hallucinated,
                "all_citations_exist": all_exist,
            })

    out_path = Path("./logs/cross_provider_eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n\n{'=' * 130}\nSIDE-BY-SIDE COMPARISON\n{'=' * 130}")
    header = f"{'Provider':10s} {'Question':24s} {'Tools':6s} {'Iters':6s} {'HitCap':7s} {'Citations':22s} {'Hallucinated':14s}"
    print(header)
    print("-" * len(header))
    for r in results:
        if "error" in r:
            print(f"{r['provider']:10s} {r['question_id']:24s} ERROR: {r['error']}")
            continue
        cites = ",".join(r["validated_citations"]) or "(none)"
        halluc = ",".join(r["hallucinated_ids"]) or "-"
        print(
            f"{r['provider']:10s} {r['question_id']:24s} {r['tool_calls']:<6d} "
            f"{r['iterations']:<6d} {str(r['hit_cap']):7s} {cites:22s} {halluc:14s}"
        )

    print(f"\nFull results (including full answer text) written to {out_path}")


if __name__ == "__main__":
    main()
