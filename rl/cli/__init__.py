"""RL training command for CLI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console as RichConsole

from ..console import Console as RLConsole

rich_console = RichConsole()
rl_console = RLConsole()

if TYPE_CHECKING:
    pass


def find_tasks_file(hint: str | None = None) -> str | None:
    """Scan current directory for common task file names."""
    candidates = ["tasks.json", "tasks.jsonl", "browser_2048_tasks.jsonl"]
    if hint and Path(hint).exists():
        return hint
    for name in candidates:
        if Path(name).exists():
            return name
    # Try any .jsonl file
    jsonl_files = list(Path(".").glob("*.jsonl"))
    if len(jsonl_files) == 1:
        return str(jsonl_files[0])
    return None


def rl_command(
    tasks_file: str | None = typer.Argument(
        None,
        help="Path to tasks file (JSON/JSONL) or HuggingFace dataset name",
    ),
    model: str | None = typer.Argument(
        None,
        help="Model to train (default: interactive selection)",
    ),
    config_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--config",
        "-c",
        help="Path to existing configuration file",
    ),
    output_dir: str = typer.Option(
        "/checkpoints",
        "--output-dir",
        "-o",
        help="Output directory for checkpoints",
    ),
    restart: bool = typer.Option(
        False,
        "--restart",
        help="Restart the vLLM server before training",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose output",
    ),
    # DDP options
    no_ddp: bool = typer.Option(
        False,
        "--no-ddp",
        help="Disable DDP even with multiple GPUs",
    ),
    ddp_gpus: str | None = typer.Option(
        None,
        "--ddp-gpus",
        help="Specific GPUs for DDP (e.g., '0,1,2,3')",
    ),
    vllm_gpu: int | None = typer.Option(
        None,
        "--vllm-gpu",
        help="Specific GPU for vLLM server",
    ),
    # Internal flag
    skip_vllm_startup: bool = typer.Option(
        False,
        hidden=True,
        help="Skip local vLLM server startup (for internal use)",
    ),
) -> None:
    """Run GRPO reinforcement learning training on tasks."""
    # Configure logging based on verbose flag BEFORE any output
    if not verbose:
        logging.basicConfig(level=logging.WARNING, force=True)
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.WARNING)

        for logger_name in ["httpx", "asyncio", "transformers"]:
            logging.getLogger(logger_name).setLevel(logging.WARNING)
    else:
        logging.basicConfig(level=logging.INFO)

    rl_console.header("RL Training")

    if not tasks_file:
        tasks_file = find_tasks_file(tasks_file)
        if not tasks_file:
            rl_console.warning("No tasks file found in current directory")
            rl_console.hint("Create a tasks.json or tasks.jsonl file, or pass a path explicitly.")
            raise typer.Exit(1)

    # Local execution flow delegated to local_runner (imports heavy deps lazily)
    from .local_runner import run_local_training

    run_local_training(
        tasks_file=tasks_file,
        model=model,
        config_file=config_file,
        output_dir=output_dir,
        restart=restart,
        verbose=verbose,
        no_ddp=no_ddp,
        ddp_gpus=ddp_gpus,
        vllm_gpu=vllm_gpu,
        skip_vllm_startup=skip_vllm_startup,
    )


# Export the command function
__all__ = ["rl_command"]
