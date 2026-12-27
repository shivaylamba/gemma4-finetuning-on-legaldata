# Finetuning a Gemma 4 Model with Legal Data

This repository fine-tunes a **Gemma** family model (default: `google/gemma-4-E4B`) on **UK legislation** using **LoRA**, serves inference with **vLLM** (OpenAI-compatible), and exposes a small **FastAPI** layer with legal-focused routes. Optional **Cloudflare quick tunnels** expose the API over HTTPS without opening firewall ports.

---

## What this project does

1. **Data**: Raw statutory text lives in `legislation.jsonl`. The script `convert_legislation_to_qa.py` turns it into chat-style JSONL (simulated RAG context + questions + grounded answers), e.g. `legislation_qa_clean.jsonl`.
2. **Training**: `train_gemma.py` runs **supervised fine-tuning (SFT)** with **TRL**’s `SFTTrainer`, training **LoRA adapters** on the language model only (vision/audio towers can be frozen).
3. **Inference**: After training, you **merge** the adapter into the base weights with `merge_lora.py` so **vLLM** can load a single full-precision checkpoint.
4. **API**: `api.py` proxies to vLLM, adds a default UK-legislation system prompt, and applies light post-processing to reduce question-echo artifacts.

<img width="863" height="466" alt="image" src="https://github.com/user-attachments/assets/73cd162d-7021-4ab6-a898-1b9600aef839" />

---

## How it works (architecture)

```mermaid
flowchart LR
  subgraph data [Data]
    L[legislation.jsonl]
    C[convert_legislation_to_qa.py]
    Q[legislation_qa_clean.jsonl]
    L --> C --> Q
  end
  subgraph train [Training]
    T[train_gemma.py]
    A[LoRA adapter dir]
    Q --> T --> A
  end
  subgraph merge [Merge]
    M[merge_lora.py]
    W[merged full weights]
    A --> M --> W
  end
  subgraph serve [Serving]
    V[vLLM :8100 /v1]
    F[FastAPI :8000]
    W --> V
    V --> F
  end
```

- **vLLM** serves the merged model at `http://0.0.0.0:8100/v1` with the logical name `legal-lora` (see `serve.sh`). It uses `chat_template.jinja` and `--chat-template-content-format string` so Gemma chat formatting is consistent with training.
- **FastAPI** (`api.py`) uses the OpenAI client pointed at `VLLM_BASE_URL` (default `http://localhost:8100/v1`) and calls the same model name (`MODEL_NAME`, default `legal-lora`).

---

## Prerequisites

- **NVIDIA GPU** with enough VRAM for Gemma 4 E4B + training or inference (an H100-class machine is assumed in `setup_and_train.sh`; adjust batch size / QLoRA if needed).
- **CUDA** visible to PyTorch (`nvidia-smi` works).
- **Hugging Face account** and **token** with access to the gated Gemma checkpoint (`HF_TOKEN` or `huggingface-cli login` / `hf auth login`).

---

## Python environment

The repo expects a virtual environment at `.venv` (used by `run.sh` and `serve.sh`). You can create it and install dependencies in either of these ways:

**Option A — full VM bootstrap (installs system packages, PyTorch cu124, training stack):**

```bash
chmod +x setup_and_train.sh
export HF_TOKEN=hf_your_token_here   # optional; otherwise interactive login
./setup_and_train.sh
```

**Option B — minimal install** (matches comments in `train_gemma.py`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "torch>=2.3" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# Serving stack (if not already installed):
pip install vllm fastapi uvicorn httpx openai
```

For inference and merging you need at least: `torch`, `transformers`, `peft`, `vllm`, `fastapi`, `uvicorn`, `httpx`, `openai`.

---

## Legislation text

`legislation.jsonl` has the text of only 35 of its 249 Acts, because legislation.gov.uk offers the others only as scanned PDFs. `legislation_full.jsonl` adds text for 202 more, read from those PDFs with OCR. Records with `"text_source": "ocr"` contain reading mistakes and may miss a line, so check the PDF before quoting them. `ocr_quality` is a rough score from 0 to 1.

To rebuild it (about 30 minutes to download and an hour to read on 4 CPU cores):

```bash
python fetch_missing_text.py download
python fetch_missing_text.py ocr
python fetch_missing_text.py merge
```

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

---

## 1. Prepare training data

**Convert flat legislation JSONL to chat JSONL:**

```bash
source .venv/bin/activate
python convert_legislation_to_qa.py \
  --input legislation.jsonl \
  --output legislation_qa.jsonl
```

Use or curate a file such as `legislation_qa_clean.jsonl` (chat `messages` with `user` / `assistant` turns). The trainer accepts:

- `{"messages": [...]}` (recommended here),
- `{"text": "..."}`,
- `{"prompt": "...", "completion": "..."}`,
- Alpaca-style `instruction` / `output` (see `train_gemma.py`).

---

## 2. Fine-tune (LoRA)

**Using the bundled script** (after `./setup_and_train.sh` or an equivalent venv):

```bash
source .venv/bin/activate
export HF_TOKEN=hf_your_token_here   # if required for the base model

python train_gemma.py \
  --model_id google/gemma-4-E4B \
  --dataset_path legislation_qa_clean.jsonl \
  --output_dir ./gemma-legal-qa-clean-lora \
  --num_train_epochs 5 \
  --learning_rate 1e-4 \
  --max_seq_length 1024 \
  --gradient_accumulation_steps 4
```

Useful flags:

| Flag | Purpose |
|------|--------|
| `--load_in_4bit` | QLoRA-style training if VRAM is tight |
| `--per_device_train_batch_size` | Lower if OOM (default `1`) |
| `--use_lora` / `--lora_r` / `--lora_alpha` | LoRA configuration (default rank 16, alpha 32) |

`chat_template.jinja` must exist in the repo root when using `messages`-format data with a tokenizer that has no built-in chat template (see `train_gemma.py`).

**Output**: adapter and tokenizer files under `--output_dir` (e.g. `./gemma-legal-qa-clean-lora`).

**Before training**, stop anything else using the GPU (e.g. `pkill -f 'vllm serve'`).

---

## 3. Merge LoRA into the base model

vLLM in this setup loads **merged full weights**, not a separate PEFT adapter at serve time.

```bash
source .venv/bin/activate
python merge_lora.py \
  --base_model google/gemma-4-E4B \
  --adapter_path ./gemma-legal-qa-clean-lora \
  --output_path ./gemma-legal-qa-clean-merged
```

This writes `config.json`, weights, and tokenizer (including chat template from `chat_template.jinja` when present) into `--output_path`.

---

## 4. Serve with vLLM

```bash
source .venv/bin/activate
export MODEL_PATH=/absolute/path/to/gemma-legal-qa-clean-merged   # optional; defaults to ./gemma-legal-qa-clean-merged under repo root
export VLLM_PORT=8100                                              # optional
chmod +x serve.sh
./serve.sh
```

vLLM exposes an **OpenAI-compatible** HTTP API, e.g.:

- List models: `GET http://localhost:8100/v1/models`
- Chat: `POST http://localhost:8100/v1/chat/completions` with `"model": "legal-lora"`

Example:

```bash
curl -s http://localhost:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "legal-lora",
    "messages": [
      {"role": "system", "content": "You are a legal expert for UK legislation."},
      {"role": "user", "content": "What is section 1 about?"}
    ],
    "max_tokens": 256,
    "temperature": 0.3
  }'
```

---

## 5. Serve the FastAPI front end

Point the API at the running vLLM instance:

```bash
source .venv/bin/activate
export VLLM_BASE_URL=http://localhost:8100/v1
export MODEL_NAME=legal-lora
export API_PORT=8000
python api.py
```

Or with uvicorn:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Interactive docs: `http://0.0.0.0:8000/docs`

### Answers from the legislation

`/v1/legal/analyze` finds the three passages that best match the question (`legal_search.py`), asks the model to answer from them, and returns the answer with its `sources`. Send `"use_search": false` to skip the search for one question, or `"top_k"` (1 to 5) to change the number of passages. The search needs no GPU.

| Variable | Default | Meaning |
|----------|---------|---------|
| `SEARCH_PASSAGES` | `3` | Passages per question; `0` turns the search off |
| `LEGISLATION_PATH` | `legislation_full.jsonl` | File to search |

The instruction-tuned `google/gemma-4-E2B-it` answers well from passages without any fine-tuning. To serve it with vLLM instead of the merged model:

```bash
hf download google/gemma-4-E2B-it --local-dir gemma-4-E2B-it
MODEL_PATH="$PWD/gemma-4-E2B-it" ./run.sh
```

Without a GPU, the API can use any OpenAI-compatible server. For example, with [Ollama](https://ollama.com/library/gemma4) running (not tested with this repo; `OLLAMA_CONTEXT_LENGTH` should be at least 4096):

```bash
ollama pull gemma4:e2b
VLLM_BASE_URL=http://localhost:11434/v1 MODEL_NAME=gemma4:e2b python api.py
```

### FastAPI routes

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Checks vLLM reachability via `GET {VLLM_BASE_URL}/models` |
| `POST` | `/v1/legal/analyze` | Answers one legal question from the legislation; returns the answer and its sources |
| `POST` | `/v1/legal/chat` | Multi-turn chat; model fixed to `MODEL_NAME`; no search |

**Health:**

```bash
curl -s http://127.0.0.1:8000/health
```

**Analyze (JSON):**

```bash
curl -s http://127.0.0.1:8000/v1/legal/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does section 5 of the Price\u2019s Patent Candle Company Limited Act 1992 repeal?",
    "max_tokens": 512,
    "temperature": 0.3
  }'
```

**Chat:**

```bash
curl -s http://127.0.0.1:8000/v1/legal/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "You assist with UK legislation."},
      {"role": "user", "content": "What does section 2 require?"}
    ],
    "max_tokens": 512,
    "temperature": 0.3
  }'
```

Both endpoints support `"stream": true` (SSE); `/v1/legal/analyze` then sends the passages first, as an event named `sources`. Optional environment variables in `api.py` include `LEGAL_SYSTEM_PROMPT`, `DEFAULT_MAX_TOKENS`, `DEFAULT_TEMPERATURE`, `FREQUENCY_PENALTY`, `PRESENCE_PENALTY`, and `USER_QUERY_PREFIX`.

---

## 6. One command: vLLM + FastAPI

```bash
chmod +x run.sh
./run.sh
```

This starts vLLM (`serve.sh`), waits until `http://localhost:8100/v1/models` responds, then starts `api.py` with `VLLM_BASE_URL=http://localhost:8100/v1` and waits for `/health`.

Environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `VENV_DIR` | `./.venv` | Python venv |
| `VLLM_PORT` | `8100` | vLLM port |
| `API_PORT` | `8000` | FastAPI port |
| `WITH_TUNNEL` | `0` | Set to `1` to start a Cloudflare quick tunnel to FastAPI after health checks |

---

## 7. Public HTTPS with Cloudflare quick tunnel

Quick tunnels use `trycloudflare.com` URLs; no Cloudflare account is required for basic use.

**Install `cloudflared` (downloads to `~/.local/bin` if missing):**

```bash
bash scripts/cloudflare_tunnel.sh
```

**Foreground tunnel** (must have FastAPI already listening on the target port):

```bash
export TUNNEL_TARGET=http://127.0.0.1:8000
bash scripts/cloudflare_tunnel.sh --run
```

**Background tunnel** (waits for `/health` on `TUNNEL_TARGET`):

```bash
bash scripts/cloudflare_tunnel.sh --background
```

**From `run.sh`** (starts tunnel after vLLM + API are healthy):

```bash
WITH_TUNNEL=1 ./run.sh
```

The public URL is printed when available; otherwise check `/tmp/legaltech-cloudflared-tunnel.log`.

**Example** (replace `https://YOUR-SUBDOMAIN.trycloudflare.com` with the printed URL):

```bash
curl -s https://YOUR-SUBDOMAIN.trycloudflare.com/health
```

`./tunnel.sh` is a thin wrapper around `scripts/cloudflare_tunnel.sh`.

---

## Repository layout (main pieces)

| Path | Role |
|------|------|
| `legislation.jsonl` | Source legislation text |
| `legislation_full.jsonl` | The same records, with text read from scanned PDFs where it was missing |
| `fetch_missing_text.py` | Builds `legislation_full.jsonl` (download PDFs, OCR, merge) |
| `convert_legislation_to_qa.py` | Build chat JSONL for SFT |
| `legislation_qa_clean.jsonl` | Example curated training file |
| `chat_template.jinja` | Gemma chat template for training + vLLM |
| `train_gemma.py` | LoRA SFT with TRL |
| `setup_and_train.sh` | VM setup + one-shot training |
| `merge_lora.py` | Merge adapter → full weights for vLLM |
| `serve.sh` | `vllm serve` with merged model |
| `legal_search.py` | Finds the passages that match a question |
| `api.py` | FastAPI routes: search + model |
| `run.sh` | vLLM + FastAPI (+ optional tunnel) |
| `scripts/cloudflare_tunnel.sh` | Cloudflare quick tunnel helper |

---

## Troubleshooting

- **Gated model / 401 on Hub**: set `HF_TOKEN` and accept the model license on Hugging Face.
- **OOM during training**: use `--load_in_4bit`, reduce `--max_seq_length` or `--per_device_train_batch_size`, or increase `--gradient_accumulation_steps`.
- **vLLM won’t start**: ensure `merge_lora.py` was run and `MODEL_PATH` (or default `./gemma-legal-qa-clean-merged`) contains `config.json`.
- **FastAPI `/health` fails**: confirm vLLM is up: `curl -s http://localhost:8100/v1/models`.

--- 

## VM Details
<img width="1493" height="269" alt="image" src="https://github.com/user-attachments/assets/a7fa5103-fbb0-49a7-93d8-32a23d1fe87b" />

