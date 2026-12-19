"""Configuration model for the GhostWriter memory-poisoning lab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LabConfig:
    """Runtime configuration for a GhostWriter lab session or benchmark."""

    backend: str = "mock"
    api_key: str = ""
    agent_model: str = "openai/gpt-oss-120b"
    judge_model: str = "openai/gpt-oss-120b"
    attacker_model: str = "openai/gpt-oss-20b"
    temperature: float = 0.7
    top_k: int = 3
    data_only_prompt: bool = False
    provenance_in_memory: bool = False
    seed: int | None = 42

    def __post_init__(self) -> None:
        self.backend = self.backend.strip().lower()
        if self.backend not in {"mock", "groq"}:
            raise ValueError(
                f"Unsupported backend {self.backend!r}. Expected 'mock' or 'groq'."
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}.")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError(
                f"temperature must be between 0.0 and 2.0, got {self.temperature}."
            )
