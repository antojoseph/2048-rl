## GRPO RL Training for Vision-Language Models

Standalone GRPO (Group Relative Policy Optimization) reinforcement learning for training Qwen 2.5 VL models to play 2048 (and other browser-based tasks via MCP).

### Setup

Spin up an instance with at least 2 GPUs and run:
```bash
sudo apt-get update -y && sudo apt-get install -y cuda-toolkit-12-6
pip install -e ".[all]"
pip install ninja
pip install flash-attn --no-build-isolation
```

### Launch vLLM server

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=INFO
export CUDA_VISIBLE_DEVICES=7 # Set this to your last GPU

vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --api-key token-abc123 --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --trust-remote-code \
    --max-model-len 16384 --enable-lora --max-lora-rank 64 --max-cpu-loras 4 --enable-auto-tool-choice \
    --tool-call-parser hermes --disable-log-requests --dtype auto
```

### Run training

```bash
torchrun --nproc-per-node 2 -m rl.train --tasks tasks.jsonl --verbose
```

Add a `--config path/to/config.json` flag to run a specific configuration (or change the defaults in `config.py`).
