import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("LLM_API_KEY", "test-key")

from generator import generate_response


def test_generate_response_hides_sources_for_unanswerable_question(monkeypatch):
    fake_results = [
        SimpleNamespace(
            page_content="This is a related-looking chunk but not the answer.",
            metadata={"source": "/tmp/documents/01_reddit_why_undergrads_find_orgo_hard.txt"},
        )
    ]

    monkeypatch.setattr("generator.retrieve", lambda query: fake_results)

    class FakeLLM:
        def invoke(self, messages):
            return SimpleNamespace(content='I couldn\'t find anything relevant in the loaded files.\nSources: 01_reddit_why_undergrads_find_orgo_hard.txt')

    monkeypatch.setattr("generator.model", FakeLLM())

    result = generate_response("What is the capital of France?")

    assert result["answer"] == "I couldn't find anything relevant in the loaded files."
    assert result["sources"] == []
