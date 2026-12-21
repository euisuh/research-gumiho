import sys
import types

from gumiho.models import _anthropic_chat


class FakeAnthropic:
    sent = None

    class messages:
        @staticmethod
        def create(**kw):
            FakeAnthropic.sent = kw["messages"]
            return types.SimpleNamespace(content=[], usage=types.SimpleNamespace(input_tokens=1, output_tokens=1))


def test_parallel_tool_results_share_one_user_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeAnthropic))
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "t", "args": {}}, {"id": "b", "name": "t", "args": {}}]},
        {"role": "tool", "tool_call_id": "a", "content": "ra"},
        {"role": "tool", "tool_call_id": "b", "content": "rb"},
    ]
    _anthropic_chat("m", msgs, [], 0.0)
    sent = FakeAnthropic.sent
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in sent[2]["content"]] == ["a", "b"]
