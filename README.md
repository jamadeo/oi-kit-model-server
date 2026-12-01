# oi-kit-model-server

An OpenAI-shaped HTTP model server backed by
[`oi-kit-local-inference`](https://crates.io/crates/oi-kit-local-inference)
(Open Intelligence Kit, `0.1.0-alpha.16`). It loads GGUF weights with
llama.cpp and serves them under the same routes an OpenAI client expects, so
goose (or any OpenAI-compatible client) can use a local model as an ordinary
declarative provider.

## Endpoints

| Method | Path | Notes |
|--------|------|-------|
| GET | `/healthz` | `{"status":"ok"}` |
| GET | `/v1/models` | configured models, with `context_length` |
| POST | `/v1/chat/completions` | streaming SSE and non-streaming, tools, usage |

Supported request fields: `model`, `messages` (`system`/`developer`, `user`,
`assistant` with `tool_calls`, `tool` with `tool_call_id`), `tools`,
`tool_choice` (`none` or a specific function), `temperature`, `max_tokens`,
`max_completion_tokens`, `stream`, `stream_options.include_usage`,
`reasoning_effort`, `enable_thinking`, `chat_template_kwargs.enable_thinking`.

Thinking is **opt-in** (same default as goose's OpenAI provider). Turn it on
with `reasoning_effort` other than `none`/`minimal`, `enable_thinking: true`,
or `chat_template_kwargs: {"enable_thinking": true}`. Reasoning text streams in
the common non-standard `delta.reasoning_content` field.

## Build

```sh
cargo build --release
```

llama.cpp is compiled from source, so a C/C++ toolchain and `cmake` are
required. On macOS, metal is enabled by the `oi-kit-local-inference` crate.

### Backend note

The server uses the supported `llama.cpp` backend (GGUF weights). Two
alternatives were evaluated and rejected:

- **safemlx MLX** (the `mlx` feature in `oi-kit-local-inference 0.1.0-alpha.16`)
  does not compile against `safemlx-lm 0.4.1`, needs MLX `v0.32.4` or newer for
  the Xcode 27 Metal toolchain, does not support the dense Qwen3.5
  architecture, and failed inference probes on supported models.
- **Eredu** (draft PR aaif-goose/goose#12937) is built against
  `0.1.0-alpha.13` crates with a different package layout
  (`goose-local-inference`/`goose-provider-types`), so it cannot be mixed with
  the supported `0.1.0-alpha.16` crates; the branch is stale.

## Run

```sh
./target/release/oi-kit-model-server \
  --host 127.0.0.1 --port 8080 \
  --model qwen3.5-9b=/path/to/Qwen3.5-9B-Q4_K_M.gguf
```

`--model ID=PATH` is repeatable. A single model can also be given with
`--model-path` (or `OI_KIT_MODEL_PATH`) plus `--model-id` (default
`qwen3.5-9b`). Pass `--api-key` to require `Authorization: Bearer <key>`.

## Use from goose

`providers/oi-kit-local.json` is a declarative provider definition:

```sh
mkdir -p ~/.config/goose/custom_providers
cp providers/oi-kit-local.json ~/.config/goose/custom_providers/
```

It declares the `openai` engine, `dynamic_models: true` (goose calls
`/v1/models`), `requires_auth: false`, and `qwen3.5-9b` as a static fallback
model. Then:

```sh
export OI_KIT_LOCAL_API_KEY=dummy   # the goose canary CLI insists on a key
export GOOSE_PROVIDER=oi_kit_local GOOSE_MODEL=qwen3.5-9b
goose run -t "hello"
```

Notes learned against goose `1.16.0-canary` (the only build with declarative
providers):

- `api_key_env` must be non-empty even with `requires_auth: false`; the CLI
  errors with `Missing API key: .` otherwise. Any value works here because
  this server does not require auth unless started with `--api-key`.
- `${VAR}` expansion in `base_url` via `env_vars` did not happen in that
  build, so the URL is written out literally. Edit `base_url` if you move the
  server.

## Performance

Measured on an Apple M6 (16 GB unified memory), `Qwen3.5-9B-Q4_K_M.gguf`,
`--gpu-layers 999` (all 33 layers offloaded to Metal):

| prompt tokens | TTFT | prefill rate |
|---|---|---|
| 241 | 0.5 s | ~480 tok/s |
| 2 198 | 4.4 s | ~500 tok/s |
| 8 720 | 17.2 s | ~510 tok/s |
| 16 329 | 34.8 s | ~470 tok/s |

Decode is ~22 tok/s at f16 KV. Without GPU offload (`--gpu-layers 0`) the same
241-token request costs 11.3 s TTFT (22 tok/s prefill) and decodes at
18 tok/s, so the Metal path matters: `n_gpu_layers` must be set, otherwise
`oi-kit-local-inference` leaves it at `0` and runs on the CPU. The server sets
it through `config_resolver::set_model_settings_resolver` (flags
`--gpu-layers`, `--flash-attention`, `--n-batch`, `--n-threads`).

`scripts/bench.py` reproduces these numbers (`--prompt-tokens`, `--repeat`,
`--suffix`).

### KV / prompt caching: none

`oi-kit-local-inference 0.1.0-alpha.16` calls
`create_and_prefill_context()` for **every** request: it allocates a fresh
`llama.cpp` context (here an 840 MiB f16 KV cache) and re-prefills the entire
prompt. There is no cross-request reuse, no `llama_state_seq` save/load, and no
common-prefix cache.

Consequences for goose, which is append-only but re-sends the whole
conversation each turn (real session, 4 307 → 4 329 prompt tokens):

```
prompt=4307 completion=32 ttft=10.53s   # first tool call
prompt=4329 completion=13 ttft=8.16s    # +22 tokens, full prompt re-prefilled
```

So every turn pays the full prefill (~8 s at 4.3k tokens, ~35 s at 16k).
Fixing this needs one of:

1. A patched `oi-kit-local-inference` (vendored) that keeps the context alive
   or stores `copy_state_data()` after prefill and reloads it with
   `set_state_data()` when the next prompt is a byte-exact extension.
2. An upstream change in aaif-goose/goose (nothing merged as of 2026-12).
3. A different engine for this server (out of scope while staying on the
   supported crate).

Also note: the llama.cpp path in alpha.16 ignores `max_tokens` (only the MLX
path honours it), so generation runs until EOS or the context fills.

## Tests

```sh
cargo test
```

Unit tests cover OpenAI ↔ oi-kit message/tool conversion. End-to-end
verification runs a goose session against a live server with the
`qwen3.5-9b` GGUF model.
