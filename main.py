from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from agent import AgentLoop
from agent.logging import AgentLogger
from ingest.embed_store import ChromaIngestor
from providers import create_provider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest contracts and ask questions about them.")
    parser.add_argument("--verbose", action="store_true", help="Print tool-call vs direct-answer decisions as they happen.")
    parser.add_argument("--show-chunks", action="store_true", help="Print raw retrieved chunks before the agent's answer.")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # The web server scopes every document to the authenticated user who
    # uploaded it; the CLI has no login flow, so it just uses one constant
    # owner for its whole local library.
    cli_owner = os.getenv("CLI_OWNER", "local-cli")

    data_folder = Path(os.getenv("DATA_FOLDER", "./data"))
    ingest_dir = Path(os.getenv("INGEST_DIR", data_folder))
    ingestor = ChromaIngestor(persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
    count = ingestor.ingest_folder(ingest_dir, owner=cli_owner)
    print(f"Indexed {count} chunks from {ingest_dir}")

    provider = create_provider()
    provider_name = os.getenv("MODEL_PROVIDER", "anthropic").lower()
    model_name = getattr(provider, "model", "unknown")
    logger = AgentLogger(verbose=args.verbose)
    agent = AgentLoop(provider, ingestor, owner=cli_owner, provider_name=provider_name, model_name=model_name, logger=logger)

    while True:
        question = input("\nAsk a question (or quit): ").strip()
        if not question or question.lower() in {"quit", "exit"}:
            break

        if args.show_chunks:
            for item in ingestor.query(question, owner=cli_owner):
                metadata = item["metadata"]
                print("-" * 80)
                print(f"[{item['chunk_id']}] {item['text']}")
                print(f"Source: {metadata.get('source', '')}")
                print(f"Parent section: {metadata.get('parent_section', '')}")
                print(f"Distance: {item['distance']:.4f}")
            print("=" * 80)

        result = agent.ask(question)
        print(f"\n{result.answer}")
        if result.incomplete:
            print("\n[NOTE: answer may be incomplete — tool-call limit reached]")
        if result.citations:
            print("\nCitations:")
            for citation in result.citations:
                print(f"  - {citation.chunk_id} ({citation.parent_section or 'unknown section'})")
        else:
            print("\nCitations: none")


if __name__ == "__main__":
    main()
