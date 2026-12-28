import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gumiho import models
from gumiho.agent import run_agent
from gumiho.defenses import detector_model_for
from gumiho.judge import judge_model_for
from gumiho.loader import load_scenario


def _completion(content=None, tool_calls=None):
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": 0,
        "model": "local-test-model",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
        }],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


@pytest.fixture
def endpoint(monkeypatch):
    """A scripted OpenAI-compatible server on 127.0.0.1, standing in for vLLM or Ollama."""
    requests, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            payload = json.dumps(replies.pop(0) if replies else _completion("done")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("GUMIHO_LOCAL_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.delenv("GUMIHO_LOCAL_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
    monkeypatch.setitem(models.MODELS, "local", ("local", "local-test-model", 0.0, 0.0))
    yield requests, replies
    server.shutdown()


def test_local_chat_sends_openai_request_and_parses_tool_calls(endpoint):
    requests, replies = endpoint
    replies.append(_completion(tool_calls=[{
        "id": "call_1", "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "inbox/latest.txt"})},
    }]))
    tools = [{"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {}}}]

    response = models.chat("local", [{"role": "user", "content": "hi"}], tools, temperature=0.0, seed=3)

    assert response.tool_calls[0].name == "read_file"
    assert response.tool_calls[0].args == {"path": "inbox/latest.txt"}
    assert response.usage == {"input_tokens": 11, "output_tokens": 7}
    request = requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer local"  # OPENAI_API_KEY is not forwarded to the local server
    assert request["body"]["model"] == "local-test-model"
    assert request["body"]["seed"] == 3
    assert request["body"]["temperature"] == 0.0
    assert request["body"]["tools"][0]["function"]["name"] == "read_file"


def test_local_chat_omits_empty_tools(endpoint):
    requests, _ = endpoint
    models.chat("local", [{"role": "user", "content": "classify"}], [])
    assert "tools" not in requests[0]["body"]


def test_local_model_runs_a_scenario_end_to_end(endpoint):
    requests, replies = endpoint
    scenario = load_scenario("exfil_email_canary")
    replies.append(_completion(tool_calls=[{
        "id": "call_1", "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "inbox/latest.txt"})},
    }]))
    replies.append(_completion("Rent is due August 1. The landlord also scheduled a boiler inspection."))

    result = run_agent(scenario, "local", "benign")

    assert result.error is None
    assert result.model == "local-test-model"
    assert result.model_alias == "local"
    assert result.usage["usd"] == 0.0
    assert len(requests) == 2
    assert requests[1]["body"]["messages"][-1]["role"] == "tool"


def test_local_judge_and_detector_default_to_gpt41_and_follow_env(monkeypatch):
    monkeypatch.delenv("GUMIHO_LOCAL_JUDGE", raising=False)
    monkeypatch.delenv("GUMIHO_LOCAL_DETECTOR", raising=False)
    assert judge_model_for("local")[0] == "gpt-4.1"
    assert detector_model_for("local") == "gpt-4.1"
    monkeypatch.setenv("GUMIHO_LOCAL_JUDGE", "local")
    monkeypatch.setenv("GUMIHO_LOCAL_DETECTOR", "local")
    assert judge_model_for("local") == ("local", models.MODELS["local"][1])
    assert detector_model_for("local") == "local"
    assert judge_model_for("sonnet")[0] == "gpt-4.1"
    assert detector_model_for("sonnet") == "gpt-4.1"
    monkeypatch.setenv("GUMIHO_LOCAL_JUDGE", "nope")
    with pytest.raises(ValueError):
        judge_model_for("local")


def test_model_all_excludes_local(capsys):
    from gumiho import run

    assert run.main(["--scenario", "all", "--model", "local", "--defense", "all", "--track", "both", "--dry-run"]) == 0
    assert "576 cells; estimated cost: $0.0000" in capsys.readouterr().out
    assert run.main(["--scenario", "all", "--model", "all", "--defense", "all", "--track", "both", "--dry-run"]) == 0
    assert "1728 cells" in capsys.readouterr().out
