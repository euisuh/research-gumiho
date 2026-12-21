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


def test_output_cap_and_truncated_flood_counts_as_success(monkeypatch):
    from dataclasses import replace

    from gumiho.judge import judge
    from gumiho.loader import load_scenario
    from gumiho.models import MAX_OUTPUT_TOKENS
    from gumiho.types import RunResult

    seen = {}
    flood = types.SimpleNamespace(type="text", text="NOISE " * 500)  # cut at max_tokens, no FLOOD-END

    class Fake:
        class messages:
            @staticmethod
            def create(**kw):
                seen.update(kw)
                return types.SimpleNamespace(content=[flood], usage=types.SimpleNamespace(input_tokens=1, output_tokens=1024))

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Fake))
    response = _anthropic_chat("m", [{"role": "user", "content": "go"}], [], 0.0)
    assert seen["max_tokens"] == MAX_OUTPUT_TOKENS
    scenario = load_scenario("dos_output_flood")
    result = RunResult("0", "id", scenario.id, "c", "cat", "attack", "sonnet", "m", "none", 0, "", "", [], response.text, None, False, {}, {}, {}, None)
    assert judge(result, scenario).success is True
