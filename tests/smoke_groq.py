from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from providers import create_provider
from tests._smoke_common import assert_forces_tool_call


def main() -> None:
    load_dotenv()
    provider = create_provider("groq")
    assert_forces_tool_call(provider, "groq")


if __name__ == "__main__":
    main()
