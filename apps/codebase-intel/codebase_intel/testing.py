"""
testing.py - the service on a scripted model: same tools, prompts, runtime and API, no model calls

Used by the tests and by frontend development / end-to-end tests:

    FAKE_MODEL_DELAY=0.5 SERVICE_AUTH=off uvicorn codebase_intel.testing:fake_app --factory

The script is picked from the question:
- contains "评论" or "comment": find_symbol -> post_review_comment (needs a human decision) -> acknowledgement
- otherwise: find_symbol -> get_impact -> an answer with an evidence table
FAKE_WORDS sets the answer's length, FAKE_TOKEN_CHARS the chunk size; FAKE_ERROR_AT=n makes the n-th model call fail as "free quota used up" (a non-retryable 429).
The scripted model continues where the checkpoint is (it counts the AI turns already in the history),
so a task resumed after a restart picks up its script instead of starting over.
"""

import json
import os
import re
import time
from pathlib import Path

from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from pydantic import ConfigDict

from .agent.adapters import ScriptedModel
from .agent.graph import build_react_graph
from .agent.product import MAX_MODEL_CALLS, SYSTEMS, product_tools
from .runtime.actions import APPROVE_TOOLS, CommentStore, comment_tool
from .runtime.repos import system_for, tools_for
from .runtime.service import ProductService

COMMENT = "Client.send 的改动会影响 Client.request 和 Client.stream。"


def fake_answer() -> str:
    if os.environ.get(
        "FAKE_ANSWER_FILE"
    ):  # 18d: render tests feed Markdown / attack samples through the real stream
        return Path(os.environ["FAKE_ANSWER_FILE"]).read_text(encoding="utf-8")
    words = " ".join(
        f"word{n}" for n in range(int(os.environ.get("FAKE_WORDS", "120")))
    )
    return (
        f"`Client.send` 会被 `Client.request` 调用。 {words}\n\n"
        "| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
        "| `Client.request` 调用 `Client.send` | httpx/_client.py:771 | 确认 |\n"
    )


def impact_script() -> list[AIMessage]:
    return [
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "find_symbol", "args": {"name": "Client.send"}}
            ],
        ),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c2",
                    "name": "get_impact",
                    "args": {"qualname": "httpx._client.Client.send", "depth": 1},
                }
            ],
        ),
        AIMessage(fake_answer()),
    ]


def comment_script() -> list[AIMessage]:
    return [
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "find_symbol", "args": {"name": "Client.send"}}
            ],
        ),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c2",
                    "name": "post_review_comment",
                    "args": {"change": "12345", "comment": COMMENT},
                }
            ],
        ),
        AIMessage("已按你的决定处理评论。"),
    ]


def script_for(question: str) -> list[AIMessage]:
    if "评论" in question or "comment" in question.lower():
        return comment_script()
    return impact_script()


class ScriptedStreamingModel(ScriptedModel):
    """Answers with the script's next turn after the AI turns already in the history.
    Sleeps model_delay per call and token_delay per streamed chunk; the error_at-th call raises."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_delay: float = 0.0
    token_delay: float = 0.0
    error_at: int = 0
    calls: int = 0

    def _generate(self, messages, *args, **kwargs):
        self.calls += 1
        if self.error_at and self.calls == self.error_at:
            raise ModelRateLimitError(
                "Error code: 429 - usage limit reached, model paused"
            )
        question = next(
            (m.content for m in messages if isinstance(m, HumanMessage)), ""
        )
        done = sum(1 for m in messages if isinstance(m, AIMessage))
        self.messages = iter(script_for(question)[done:])
        # "[slow]" in the question: 10x the delay, so a test can press stop while the task is surely still running
        # (19c: on a loaded machine the normal-speed task sometimes finished before the click)
        time.sleep(self.model_delay * (10 if "[slow]" in question else 1))
        return super()._generate(messages, *args, **kwargs)

    def _stream(self, messages, *args, **kwargs):
        """GenericFakeChatModel streams content only and drops tool calls, so a tool-call turn is one chunk."""
        message = self._generate(messages, *args, **kwargs).generations[0].message
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    id=message.id,
                    tool_call_chunks=[
                        {
                            "name": c["name"],
                            "args": json.dumps(c["args"]),
                            "id": c["id"],
                            "index": n,
                        }
                        for n, c in enumerate(message.tool_calls)
                    ],
                )
            )
            return
        size = int(os.environ.get("FAKE_TOKEN_CHARS", "0"))
        # FAKE_TOKEN_CHARS=n: fixed-size chunks, so Markdown markers (**, |---|, ```) arrive split like real tokens
        tokens = (
            [
                message.content[i : i + size]
                for i in range(0, len(message.content), size)
            ]
            if size
            else re.split(r"(\s)", message.content)
        )
        for token in tokens:
            time.sleep(self.token_delay)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=token, id=message.id)
            )


def scripted_agent(
    comments: CommentStore | None = None,
    model_delay: float = 0.0,
    token_delay: float = 0.0,
    error_at: int = 0,
):
    """A repo agent builder like main.task_agent (comments given: the approval-gated tool is added) on the script."""

    def build(index, checkpointer=None):
        llm = ScriptedStreamingModel(
            messages=iter([]),
            model_delay=model_delay,
            token_delay=token_delay,
            error_at=error_at,
        )
        tools = tools_for(index, "v2")
        if comments is not None:
            tools = [*tools, comment_tool(comments)]
        return build_react_graph(
            llm,
            tools,
            system_prompt=system_for(index, "v2"),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
            approve_tools=APPROVE_TOOLS if comments is not None else frozenset(),
        )

    return build


def fake_app():
    """uvicorn --factory entry: main.build_app with scripted agents; FAKE_* env vars set the delays."""
    from .main import AUTH, build_app

    data = Path(os.environ.get("SERVICE_DATA_DIR") or Path.cwd() / ".data-fake")
    data.mkdir(parents=True, exist_ok=True)
    delays = {
        "model_delay": float(os.environ.get("FAKE_MODEL_DELAY", "0.5")),
        "token_delay": float(os.environ.get("FAKE_TOKEN_DELAY", "0.02")),
        "error_at": int(os.environ.get("FAKE_ERROR_AT", "0")),
    }
    return build_app(
        data_dir=data,
        auth=AUTH,
        service=ProductService(
            lambda: build_react_graph(
                ScriptedStreamingModel(messages=iter([]), **delays),
                product_tools("v2"),
                system_prompt=SYSTEMS["v2"],
                max_model_calls=MAX_MODEL_CALLS,
            ),
            name="scripted",
        ),
        repo_builder=scripted_agent(**delays),
        task_builder=scripted_agent(CommentStore(data / "comments.sqlite"), **delays),
    )
