"""A fake OpenAI server (Chat Completions and Responses) that saves each request body.

First turn: text plus one call per offered tool, or calls to `search_web` and
`fetch_web_pages` when no tools are offered. A request that already holds a tool result
gets plain text "done". Chat Completions also streams (SSE).

It is strict where OpenAI is: an empty `tools` list, or a `tool_choice` that forces a tool
not in `tools`, gets a 400 like the real API sends.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_CALLS = ("search_web", "fetch_web_pages")


class OpenAIStub:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.always_call: tuple[str, ...] = ()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                body["_path"] = self.path
                stub.requests.append(body)
                if problem := _rejected(body):
                    self._send_json({"error": problem}, status=400)
                elif self.path.endswith("/responses"):
                    self._send_json(stub._responses(body))
                elif body.get("stream"):
                    self._send_sse(stub._chat_chunks(body))
                else:
                    self._send_json(stub._chat(body))

            def _send_json(self, out: dict[str, Any], status: int = 200) -> None:
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(out).encode())

            def _send_sse(self, chunks: list[dict[str, Any]]) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1]

    def _calls(self, offered: list[str]) -> list[str]:
        return list(self.always_call) or offered or list(DEFAULT_CALLS)

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        done = any(m.get("role") == "tool" for m in body["messages"])
        message: dict[str, Any] = {"role": "assistant", "content": "done" if done else "Hi"}
        if not done:
            names = self._calls([t["function"]["name"] for t in body.get("tools", [])])
            message["tool_calls"] = [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
                for i, n in enumerate(names)
            ]
        return {
            "id": "r",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def _chat_chunks(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": "r",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        if any(m.get("role") == "tool" for m in body["messages"]):
            return [chunk({"role": "assistant", "content": "done"}), chunk({}, "stop")]
        chunks = [chunk({"role": "assistant", "content": "Hi"})]
        names = self._calls([t["function"]["name"] for t in body.get("tools", [])])
        for i, name in enumerate(names):
            first = {"index": i, "id": f"c{i}", "type": "function"}
            opened = {**first, "function": {"name": name, "arguments": "{"}}
            chunks.append(chunk({"tool_calls": [opened]}))
            chunks.append(chunk({"tool_calls": [{"index": i, "function": {"arguments": "}"}}]}))
        chunks.append(chunk({}, "tool_calls"))
        return chunks

    def _responses(self, body: dict[str, Any]) -> dict[str, Any]:
        items = body.get("input") or []
        done = any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in items)
        output: list[dict[str, Any]] = [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "done" if done else "Hi", "annotations": []}
                ],
            }
        ]
        if not done:
            for i, name in enumerate(self._calls([t["name"] for t in body.get("tools", [])])):
                output.append(
                    {
                        "type": "function_call",
                        "id": f"fc_{i}",
                        "call_id": f"c{i}",
                        "name": name,
                        "arguments": "{}",
                        "status": "completed",
                    }
                )
        return {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": body["model"],
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": {},
            "parallel_tool_calls": True,
            "temperature": 1.0,
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "max_output_tokens": None,
            "previous_response_id": None,
            "reasoning": None,
            "service_tier": "default",
            "text": {"format": {"type": "text"}},
            "truncation": "disabled",
            "user": None,
            "output": output,
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }


def _rejected(body: dict[str, Any]) -> dict[str, Any] | None:
    """The 400 error OpenAI sends for a tools shape it refuses, or None."""
    tools = body.get("tools")
    if tools is not None and not tools:
        return {"message": "Invalid 'tools': empty array.", "param": "tools", "code": "empty_array"}
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        forced = (choice.get("function") or {}).get("name") or choice.get("name")
        offered = {(t.get("function") or {}).get("name") or t.get("name") for t in tools or []}
        if forced and forced not in offered:
            message = f"tool_choice names {forced!r}, not in tools"
            return {"message": message, "param": "tool_choice"}
    return None
