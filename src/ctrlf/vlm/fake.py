"""Fake VLM (PRD 6.8): fixed JSON response and call counters for tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class FakeVLM:
    def __init__(
        self, response: dict[str, Any] | None = None, *, is_cloud: bool = False, name: str = "fake"
    ) -> None:
        self.name, self.is_cloud = name, is_cloud
        self.response = response or {}
        self.calls: list[tuple[str, int]] = []  # (prompt, image count)

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],  # noqa: ARG002
        images: Sequence[bytes] = (),
        timeout_s: float = 60,  # noqa: ARG002
    ) -> dict[str, Any]:
        self.calls.append((prompt, len(images)))
        return dict(self.response)
