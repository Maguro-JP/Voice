"""Settings of one training run, independent of the engine that executes it."""
from __future__ import annotations

from dataclasses import asdict, dataclass

# Optimizer steps per preset. Starting points only: they have not been tuned on real voices.
PRESETS = {"quick": 200, "standard": 1000, "thorough": 3000}


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    max_steps: int = PRESETS["standard"]
    learning_rate: float = 1e-4
    lora_rank: int = 16
    # Small batches with accumulation keep GPU memory use low; the effective batch is the product.
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    seed: int = 0
    device: str | None = None  # None lets the engine choose (CUDA when available).

    def __post_init__(self) -> None:
        for name in ("max_steps", "lora_rank", "batch_size", "gradient_accumulation_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0 < self.learning_rate < 1:
            raise ValueError("learning_rate must be between 0 and 1")
        if self.seed < 0:
            raise ValueError("seed must not be negative")

    def to_dict(self) -> dict:
        return asdict(self)
