"""Task loading from JSON, JSONL, and HuggingFace datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import Task


def load_tasks(source: str | list[dict[str, Any]]) -> list[Task]:
    """Load tasks from a file path, HuggingFace dataset name, or list of dicts."""
    if isinstance(source, list):
        return [Task(**t) if isinstance(t, dict) else t for t in source]

    path = Path(source)
    if path.exists():
        if path.suffix == ".jsonl":
            tasks = []
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        tasks.append(Task(**json.loads(line)))
            return tasks
        else:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, list):
                return [Task(**d) for d in data]
            return [Task(**data)]

    # Try HuggingFace dataset
    try:
        from datasets import load_dataset

        ds = load_dataset(source)
        split = ds["train"] if "train" in ds else list(ds.values())[0]
        return [Task(**row) for row in split]
    except ImportError:
        raise FileNotFoundError(
            f"Cannot load tasks from '{source}': file not found and 'datasets' package not installed"
        ) from None
    except Exception as e:
        raise FileNotFoundError(f"Cannot load tasks from '{source}': {e}") from e
