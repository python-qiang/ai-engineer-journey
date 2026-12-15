"""
service.py - "answer one question": the application service, no HTTP in here

The model comes in through agent_factory: the real service passes "build the product graph",
tests pass "build a graph on a scripted model".
"""

import time
from collections.abc import Callable

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.messages import HumanMessage

from ..agent.graph import summarize
from ..agent.models import is_transient_model_error
from ..domain.answer import Answer, parse_evidence


class ModelUnavailable(Exception):
    """The model could not be reached after the graph's own retries.
    retryable: a later request may succeed (connection error, request-rate limit); False: quota used up."""

    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


class ProductService:
    """agent_factory() -> a compiled graph that takes {"messages": [...]}. One graph per request:
    graphs are cheap to build, and a fresh one keeps requests from sharing state by accident."""

    def __init__(self, agent_factory: Callable, name: str):
        self.agent_factory = agent_factory
        self.name = name

    def ask(self, question: str) -> Answer:
        graph = self.agent_factory()
        start = time.perf_counter()
        try:
            out = graph.invoke({"messages": [HumanMessage(question)]})
        except (ModelConnectionError, ModelRateLimitError) as e:
            raise ModelUnavailable(str(e), retryable=is_transient_model_error(e)) from e
        record = summarize(out["messages"], time.perf_counter() - start)
        return Answer(
            evidence=parse_evidence(record["answer"]),
            **{k: record[k] for k in Answer.model_fields if k in record},
        )
