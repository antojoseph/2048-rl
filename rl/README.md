# GRPO RL Training for Vision-Language Models

Standalone [GRPO](https://arxiv.org/abs/2402.03300) (Group Relative Policy Optimization) reinforcement learning for fine-tuning Qwen 2.5 VL models to play 2048 — or any browser-based task exposed via [MCP](https://modelcontextprotocol.io/).

The model takes screenshots of a browser game, decides which actions to take via tool calls, and gets rewarded based on performance. LoRA adapters are hot-swapped into vLLM after each training step so the policy improves online.

---

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Task Format](#task-format)
- [vLLM Server Setup](#vllm-server-setup)
- [Running Training](#running-training)
- [Configuration Reference](#configuration-reference)
- [Architecture](#architecture)
- [Training Presets](#training-presets)
- [Checkpointing & LoRA Hot-Swap](#checkpointing--lora-hot-swap)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Requirements

### Hardware
- **Minimum**: 2 NVIDIA GPUs (1 for training, 1 for vLLM inference)
- **Recommended**: 4+ GPUs with 40GB+ VRAM each (e.g. A100 80GB)
- The 3B model fits on 24GB GPUs; larger models need more VRAM

### Software
- Python 3.11 or 3.12 (vLLM has issues with 3.13+)
- CUDA 12.x with compatible drivers
- Docker (for running MCP browser environments)

---

## Installation

```bash
# 1. Install CUDA toolkit (if not already installed)
sudo apt-get update -y && sudo apt-get install -y cuda-toolkit-12-6

# 2. Install the package with all optional dependencies
pip install -e ".[all]"

# 3. Install Flash Attention 2 (recommended for speed)
pip install ninja
pip install flash-attn --no-build-isolation
```

**Dependency groups** (install only what you need):
```bash
pip install -e "."              # Core only (torch, transformers, peft, openai, mcp, etc.)
pip install -e ".[liger]"       # + Liger kernel optimizations for Qwen2.5-VL
pip install -e ".[bnb]"         # + 8-bit AdamW optimizer (bitsandbytes)
pip install -e ".[hf]"          # + HuggingFace datasets loading
pip install -e ".[vllm]"        # + vLLM serving
pip install -e ".[cli]"         # + typer CLI with interactive config
pip install -e ".[all]"         # Everything
```

---

## Quick Start

The fastest way to verify everything works end-to-end:

### 1. Create a tasks file

Save as `tasks.jsonl` (one JSON object per line):

```json
{"id": "2048_128", "prompt": "Play 2048 and try to reach the 128 tile. Take a screenshot first, then make strategic moves using arrow keys.", "mcp_config": {"local": {"command": "sh", "args": ["-c", "docker run --rm --platform linux/amd64 -i hud-browser:latest 2>/dev/null"]}}, "setup_tool": {"name": "launch_app", "arguments": {"app_name": "2048"}}, "evaluate_tool": {"name": "evaluate", "arguments": {"name": "game_2048_max_number", "arguments": {"target": 128}}}, "system_prompt": "You are an expert 2048 game player. Use arrow keys to reach the target tile."}
```

### 2. Start the vLLM server (GPU 1)

```bash
CUDA_VISIBLE_DEVICES=1 \
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
TOKENIZERS_PARALLELISM=false \
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --api-key token-abc123 \
    --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --max-model-len 16384 \
    --enable-lora --max-lora-rank 64 --max-cpu-loras 4 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --disable-log-requests --dtype auto
```

Wait until you see `Uvicorn running on http://0.0.0.0:8000`.

### 3. Run training in test mode (GPU 0)

```bash
CUDA_VISIBLE_DEVICES=0 python -m rl.train \
    --tasks tasks.jsonl \
    --test \
    --verbose
```

The `--test` flag uses minimal settings (6 episodes, 4 steps/episode, 4 training steps) so you can verify the pipeline works before committing to a full run.

### 4. Run a real training run (multi-GPU)

```bash
torchrun --nproc-per-node 2 -m rl.train \
    --tasks tasks.jsonl \
    --verbose
```

---

## Task Format

Tasks are loaded from `.json` files (array of objects), `.jsonl` files (one object per line), or HuggingFace dataset names.

### Schema

```json
{
    "id": "string (optional)",
    "prompt": "string - the instruction given to the agent",
    "system_prompt": "string (optional) - overrides the default system prompt",
    "mcp_config": {
        "local": {
            "command": "string - command to start MCP server",
            "args": ["list", "of", "arguments"]
        }
    },
    "setup_tool": {
        "name": "string - tool to call before the episode starts",
        "arguments": { "key": "value" }
    },
    "evaluate_tool": {
        "name": "string - tool to call after the episode to get reward",
        "arguments": { "key": "value" }
    }
}
```

### Field Details

| Field | Required | Description |
|-------|----------|-------------|
| `id` | No | Identifier used for grouping traces in replay buffer |
| `prompt` | Yes | Main instruction given to the model as a user message |
| `system_prompt` | No | Task-specific system prompt (overrides `actor.system_prompt` config) |
| `mcp_config` | Yes | Defines how to start the MCP server for this task's environment |
| `setup_tool` | No | Tool call executed before the episode (e.g., launch an app) |
| `evaluate_tool` | No | Tool call executed after the episode to compute reward (0.0-1.0) |

### Example: 2048 Game Task

```json
{
    "id": "2048_target_256",
    "prompt": "Play the 2048 game and try to reach the 256 tile. Start by taking a screenshot to see the board, then use arrow key tools strategically.",
    "system_prompt": "You are an expert 2048 player. Think about which moves combine tiles most effectively.",
    "mcp_config": {
        "local": {
            "command": "sh",
            "args": ["-c", "docker run --rm --platform linux/amd64 -i hud-browser:latest 2>/dev/null"]
        }
    },
    "setup_tool": {
        "name": "launch_app",
        "arguments": { "app_name": "2048" }
    },
    "evaluate_tool": {
        "name": "evaluate",
        "arguments": {
            "name": "game_2048_max_number",
            "arguments": { "target": 256 }
        }
    }
}
```

The MCP server (here, `hud-browser`) exposes tools like `screenshot`, `key_press`, `launch_app`, and `evaluate` over stdio. The agent discovers available tools automatically at the start of each episode.

---

## vLLM Server Setup

The vLLM server hosts the base model and serves inference via an OpenAI-compatible API. During training, LoRA adapters are hot-loaded into the running server.

### Environment Variables

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True  # Required for LoRA hot-swap
export TOKENIZERS_PARALLELISM=false             # Avoid deadlocks
export VLLM_LOGGING_LEVEL=INFO                  # INFO or WARNING
export CUDA_VISIBLE_DEVICES=7                   # Dedicate last GPU to vLLM
```

### Server Command

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --api-key token-abc123 \
    --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --max-model-len 16384 \
    --enable-lora --max-lora-rank 64 --max-cpu-loras 4 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --disable-log-requests --dtype auto
```

Key flags:
- `--enable-lora`: Enables runtime LoRA adapter loading
- `--max-lora-rank 64`: Maximum rank for LoRA adapters
- `--enable-auto-tool-choice --tool-call-parser hermes`: Enables structured tool calling
- `--max-model-len 16384`: Context window (reduce if OOM on inference GPU)

### Health Check

```bash
curl http://localhost:8000/health
```

A convenience script is also available: `bash rl/utils/start_vllm_server.sh`

---

## Running Training

### CLI Arguments

```
python -m rl.train [OPTIONS]

Options:
  --tasks PATH          Path to tasks file (.json, .jsonl) or HuggingFace dataset name
  --tasks-json JSON     Tasks as inline JSON string
  --config PATH         Path to config JSON file (overrides all defaults)
  --test                Run in test mode (minimal settings for pipeline validation)
  --verbose             Enable verbose logging
  --debug               Enable debug mode
```

### Single GPU

```bash
CUDA_VISIBLE_DEVICES=0 python -m rl.train --tasks tasks.jsonl --verbose
```

### Multi-GPU with DDP

```bash
# Use 3 GPUs for training (GPU 0,1,2) with vLLM on GPU 3
torchrun --nproc-per-node 3 -m rl.train \
    --tasks tasks.jsonl \
    --config config.json \
    --verbose
```

Each GPU processes a subset of the batch in parallel. Gradients are synchronized via NCCL.

### With Custom Config

```bash
torchrun --nproc-per-node 2 -m rl.train \
    --tasks tasks.jsonl \
    --config my_config.json \
    --verbose
```

### Test Mode

```bash
python -m rl.train --tasks tasks.jsonl --test --verbose
```

Test mode overrides: `batch_size=6, group_size=6, mini_batch_size=3, training_steps=4, max_steps_per_episode=4, max_parallel_episodes=12`.

---

## Configuration Reference

Configuration is provided via a JSON file with the `--config` flag. All fields are optional — defaults are used for anything not specified.

### Example `config.json`

```json
{
    "model": {
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "lora_r": 8,
        "lora_alpha": 16
    },
    "training": {
        "training_steps": 50,
        "batch_size": 12,
        "group_size": 6,
        "mini_batch_size": 1,
        "lr": 3e-5,
        "epochs": 2
    },
    "actor": {
        "max_steps_per_episode": 5,
        "max_parallel_episodes": 12,
        "temperature": 0.7
    },
    "verbose": true,
    "out_dir": "./checkpoints"
}
```

### Model Config (`model`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_model` | `Qwen/Qwen2.5-VL-3B-Instruct` | HuggingFace model ID |
| `lora_r` | `8` | LoRA rank |
| `lora_alpha` | `16` | LoRA scaling factor |
| `lora_dropout` | `0.05` | LoRA dropout rate |
| `target_modules` | `[q,k,v,o,gate,up,down]_proj` | Modules to apply LoRA to |
| `min_pixels` | `200704` (256 * 28 * 28) | Min image resolution for VL processor |
| `max_pixels` | `401408` (512 * 28 * 28) | Max image resolution for VL processor |
| `attn_implementation` | `flash_attention_2` | Attention backend (falls back to `eager`) |
| `use_liger` | `true` | Use Liger kernel optimizations (if installed) |
| `gradient_checkpointing` | `true` | Trade compute for memory |

**Supported models**: `Qwen/Qwen2.5-VL-3B-Instruct`, `7B`, `14B`, `32B`, `72B`, and `Qwen/Qwen2.5-7B-Instruct`.

### Training Config (`training`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training_steps` | `100` | Number of training iterations |
| `epochs` | `2` | Gradient update epochs per step |
| `batch_size` | `24` | Total episodes per training step |
| `group_size` | `4` | Episodes per task group (for advantage computation) |
| `mini_batch_size` | `1` | Episodes per forward pass |
| `lr` | `3e-5` | Learning rate |
| `grad_clip` | `1.0` | Gradient clipping norm |
| `kl_beta` | `0.0` | KL divergence penalty weight |
| `entropy_beta` | `0.0` | Entropy bonus weight |
| `top_eps` | `0.2` | PPO upper clipping epsilon |
| `bottom_eps` | `0.1` | PPO lower clipping epsilon |
| `ppo_mode` | `per_token` | Loss aggregation: `per_token` or `per_trace` |
| `token_agg` | `mean` | Token aggregation: `mean` or `sum` |
| `select_strategy` | `variance` | Replay buffer sampling: `variance`, `recent`, or `random` |
| `buffer_steps` | `4` | Number of past steps kept in replay buffer |
| `batch_level` | `group` | Advantage normalization scope: `group` or `batch` |
| `leave_one_out` | `true` | RLOO-style advantage correction |
| `no_std` | `false` | Skip std normalization in advantage |
| `save_every_batches` | `1` | Checkpoint frequency |
| `shuffle_dataset` | `false` | Shuffle tasks before training |
| `use_8bit_optimizer` | `true` | Use bitsandbytes 8-bit AdamW |
| `update_after_group` | `true` | Update policy after each task group |

### Actor Config (`actor`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_steps_per_episode` | `5` | Max tool-calling steps per episode |
| `max_parallel_episodes` | `48` | Max concurrent episodes |
| `max_new_tokens` | `1024` | Max tokens per model response |
| `temperature` | `0.7` | Sampling temperature |
| `force_tool_choice` | `true` | Force model to use tools (`required` vs `auto`) |
| `allowed_tools` | `null` | Tool whitelist (null = all tools) |
| `system_prompt` | `"You are an expert agent..."` | Default system prompt |
| `vllm_base_url` | `http://localhost:8000/v1` | vLLM server URL |
| `vllm_api_key` | `token-abc123` | vLLM API key |
| `episode_timeout_sec` | `600` | Per-episode timeout in seconds |

### Top-Level Config

| Parameter | Default | Description |
|-----------|---------|-------------|
| `verbose` | `false` | Enable verbose logging |
| `out_dir` | `./checkpoints` | Checkpoint output directory |
| `adapter_prefix` | `cua-grpo-step` | Prefix for checkpoint names |
| `seed` | `1234` | Random seed |
| `stats_interval` | `1` | Print metrics every N steps |
| `job_name` | `RL Training` | Job name for logging |

---

## Architecture

```
                           Training Loop (train.py)
                          ┌──────────────────────────┐
                          │  for each training step:  │
                          │                           │
               ┌──────────┤  1. Collect episodes      │
               │          │  2. Compute advantages    │
               │          │  3. Update policy (GRPO)  │
               │          │  4. Save & hot-swap LoRA  │
               │          └──────────────────────────┘
               │
    ┌──────────▼──────────┐         ┌─────────────────────┐
    │    Actor (actor.py)  │         │  GRPOLearner        │
    │                      │         │  (learner.py)       │
    │  Runs N episodes in  │         │                     │
    │  parallel, each via  │         │  LoRA + DDP policy  │
    │  MCPAgent            │         │  PPO-clipped loss   │
    └──────────┬───────────┘         │  KL regularization  │
               │                     └─────────────────────┘
    ┌──────────▼──────────┐
    │  MCPAgent (agent.py) │         ┌─────────────────────┐
    │                      │         │  VLLMAdapter         │
    │  1. Start MCP server │         │  (vllm_adapter.py)  │
    │  2. Discover tools   │◄───────►│                     │
    │  3. Tool-call loop   │  vLLM   │  Hot-loads LoRA     │
    │  4. Evaluate reward  │  API    │  adapters at runtime │
    │  5. Return Trace     │         └─────────────────────┘
    └──────────┬───────────┘
               │ stdio
    ┌──────────▼──────────┐
    │  MCP Server          │
    │  (e.g. hud-browser)  │
    │                      │
    │  Tools: screenshot,  │
    │  key_press, evaluate │
    └──────────────────────┘
```

### Components

- **Actor** (`actor.py`): Manages parallel episode collection. Spawns `MCPAgent` instances per task, respects `max_parallel_episodes` concurrency limit, handles timeouts.

- **MCPAgent** (`agent.py`): Runs one episode. Starts an MCP server subprocess, discovers tools, executes a multi-step tool-calling loop against the vLLM model, then calls the evaluate tool to get a reward.

- **GRPOLearner** (`learner.py`): The GRPO training algorithm. Loads the base model with LoRA adapters, computes policy/reference log-probabilities, calculates the clipped PPO loss with optional KL/entropy regularization, and updates via gradient descent.

- **DatasetBuffer** (`buffer.py`): Manages task scheduling across training steps. Validates batch/group size constraints, cycles tasks to fill the requested number of training steps.

- **ReplayBuffer** (`buffer.py`): Stores recent traces. Supports three sampling strategies: `recent` (latest batch), `random`, and `variance` (selects traces that maximize reward variance within groups for better learning signal).

- **VLLMAdapter** (`vllm_adapter.py`): Handles LoRA adapter hot-loading into the vLLM server via its REST API. Uses exponential backoff retry (up to 10 attempts).

- **Distributed** (`distributed.py`): Torch distributed utilities for multi-GPU training. Handles process group setup, rank management, tensor synchronization, and object broadcasting.

---

## Training Presets

When using the CLI (`rl/cli`), interactive presets are offered based on GPU memory:

### A100 80GB (40GB+ VRAM)

| Preset | Steps/Episode | Mini-batch | Group Size | Batch Size | ~Tasks/hr |
|--------|:---:|:---:|:---:|:---:|:---:|
| More Steps | 12 | 1 | 4 | 8 | 847 |
| **Balanced** | **5** | **1** | **6** | **12** | **738** |
| Low Variance | 3 | 2 | 8 | 16 | 900 |

### RTX 4090 / A10 (24GB+ VRAM)

| Preset | Steps/Episode | Mini-batch | Group Size | Batch Size |
|--------|:---:|:---:|:---:|:---:|
| **Balanced** | **4** | **1** | **4** | **16** |
| Low Variance | 3 | 2 | 4 | 16 |

---

## Checkpointing & LoRA Hot-Swap

After every `save_every_batches` training steps (default: 1):

1. The LoRA adapter is saved to `{out_dir}/{adapter_prefix}-{timestamp}-{rank}/`
2. The adapter is hot-loaded into the running vLLM server via `POST /load_lora_adapter`
3. The Actor switches to the new adapter for subsequent episodes

This means the model improves continuously — each batch of episodes uses the latest trained adapter.

Checkpoints are standard PEFT/HuggingFace format and can be loaded independently:

```python
from peft import PeftModel
from transformers import Qwen2_5_VLForConditionalGeneration

base = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
model = PeftModel.from_pretrained(base, "./checkpoints/cua-grpo-step-20240101_120000-0")
```

---

## Project Structure

```
rl/
├── pyproject.toml          # Package dependencies
├── README.md               # This file
├── __init__.py
├── config.py               # ModelConfig, TrainingConfig, ActorConfig, Config
├── types.py                # Task, Trace, TrainingSample, Metric, TrainingMetrics
├── train.py                # Main training loop (entry point)
├── actor.py                # Parallel episode collection
├── agent.py                # MCPAgent - MCP tool-calling loop
├── learner.py              # GRPOLearner - GRPO algorithm with LoRA
├── buffer.py               # DatasetBuffer, ReplayBuffer
├── distributed.py          # Multi-GPU utilities (DDP, NCCL)
├── vllm_adapter.py         # LoRA hot-loading into vLLM
├── utils.py                # Training utilities (inputs, masking, advantages)
├── console.py              # Rich-based console output
├── task_loader.py          # JSON/JSONL/HuggingFace task loading
├── chat_template.jinja     # Qwen2.5-VL chat template for tokenization
├── cli/
│   ├── __init__.py         # CLI entry point (typer)
│   ├── local_runner.py     # Interactive local training flow
│   ├── config.py           # Config generation / interactive presets
│   ├── display.py          # Rich table displays
│   ├── gpu.py              # CUDA device detection
│   ├── gpu_utils.py        # GPU health checks, DDP allocation
│   ├── presets.py           # Training preset definitions
│   ├── vllm.py             # vLLM server management
│   └── viewer.py           # JSON preview viewer
├── tests/
│   ├── __init__.py
│   └── test_learner.py     # GRPO loss computation tests
└── utils/
    └── start_vllm_server.sh # vLLM startup script
```

---

## Troubleshooting

### CUDA Out of Memory during training

- Decrease `mini_batch_size` (reduces forward pass memory)
- Decrease `max_pixels` in model config (reduces image resolution)
- Decrease `max_new_tokens` (reduces sequence length)
- Ensure `gradient_checkpointing: true` (default)
- The system auto-skips OOM minibatches and continues training

### vLLM server won't start

- Verify CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Check `CUDA_VISIBLE_DEVICES` points to a free GPU
- Reduce `--max-model-len` if the inference GPU has limited VRAM
- Check logs: `tail -f /tmp/vllm_server.log`

### vLLM LoRA loading fails

- Ensure `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` is set
- The adapter loads with exponential backoff (up to 10 retries)
- Check that `--enable-lora` and `--max-lora-rank 64` are in the vLLM command

### MCP server connection issues

- Verify Docker is running: `docker ps`
- Test the MCP server manually: `docker run --rm --platform linux/amd64 -i hud-browser:latest`
- Check that `mcp_config.local.command` and `args` are correct in your tasks file
- Increase `episode_timeout_sec` if episodes are timing out

### Training produces zero gradients

- Check that `group_size > 1` — GRPO needs multiple traces per task to compute relative advantages
- If all rewards in a group are identical, advantages are zero. Increase `group_size` or add task diversity
- Verify the evaluate tool is returning meaningful reward values (0.0 to 1.0)

### Multi-GPU training hangs

- Ensure `batch_size` is divisible by `group_size`
- Ensure `groups_per_batch` (= `batch_size / group_size`) is divisible by the number of GPUs
- Try `--verbose` to see which rank is stuck
- Check NCCL connectivity: `NCCL_DEBUG=INFO torchrun ...`

### Flash Attention not available

- Falls back to eager attention automatically (slower but works)
- To install: `pip install flash-attn --no-build-isolation` (requires `ninja`)
- Requires CUDA compute capability >= 8.0 (A100, H100, RTX 3090+)

---

## Acknowledgments

This project was inspired by and originally derived from the RL training module in [hud-python](https://github.com/hud-evals/hud-python) by [HUD](https://hud.so). The original implementation provided the foundation for the GRPO training loop, episode collection, and vLLM integration patterns used here.
