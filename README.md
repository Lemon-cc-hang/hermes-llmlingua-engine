# Hermes LLMLingua Engine

Token-level prompt compression engine for [Hermes Agent](https://github.com/NousResearch/hermes-agent) using [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua).

---

## Features

- **Non-generative compression** — Uses token-level dropping instead of LLM summarisation, preserving original text structure and avoiding the "read_file loop" bug caused by summaries discarding file content previews.
- **Graceful fallback** — If `llmlingua` is not installed, the engine reports `is_available() == False` and Hermes automatically falls back to the built-in `ContextCompressor`.
- **Unified boundary logic** — Reuses the built-in compressor's `_prune_old_tool_results` and `_find_tail_cut_by_tokens` for consistent tail protection behaviour.
- **Apple Silicon support** — Auto-detects MPS; set `force_cpu: true` to disable.

---

## Installation

```bash
# With pip
pip install llmlingua

# With uv (recommended for Hermes)
uv pip install llmlingua
```

The ~500 MB model downloads automatically from HuggingFace on first use.
Set `HF_HOME` to control the cache location:

```bash
export HF_HOME=~/.cache/huggingface
```

---

## Configuration

Add to `~/.hermes/config.yaml`:

```yaml
context:
  engine: "llmlingua"
  llmlingua:
    model: "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"  # default
    rate: 0.5                    # compression ratio (0.1 — 1.0)
    force_cpu: false             # true to disable MPS on Apple Silicon
    threshold_percent: 0.75      # when to trigger compression
    protect_first_n: 3           # messages to keep at start
    protect_last_n: 6            # messages to keep at end
```

| Option | Default | Description |
|--------|---------|-------------|
| `model` | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` | LLMLingua model name |
| `rate` | `0.5` | Target compression ratio |
| `force_cpu` | `false` | Disable MPS / CUDA |
| `threshold_percent` | `0.75` | Compress when tokens exceed `context_length × threshold_percent` |
| `protect_first_n` | `3` | Always preserve first N messages |
| `protect_last_n` | `6` | Always preserve last N messages (or token budget) |

---

## How It Works

1. **Prune** old tool results (deduplicate stubs + truncate large outputs) — reused from built-in compressor.
2. **Find boundaries** using unified token-budget logic (`_find_tail_cut_by_tokens`) — ensures the most recent messages are protected.
3. **Serialize** the middle (compressible) region into tagged text.
4. **Compress** with LLMLingua's `compress_prompt()` (token dropping, not LLM generation).
5. **Assemble** final message list with a system summary containing the compressed text.

If LLMLingua fails at any point, the engine falls back to the built-in summariser for that turn.

---

## Architecture

```
├── llmlingua_engine.py   # Main plugin code
├── plugin.yaml            # Plugin manifest
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

### Plugin Registration

Hermes Agent discovers this plugin via the `register` function in `llmlingua_engine.py`:

```python
def register(ctx):
    ctx.register_context_engine(LLMLinguaCompressor())
```

### ContextEngine Interface

Implements the standard Hermes `ContextEngine` interface:

- `is_available()` — Check if `llmlingua` is installed.
- `update_model()` — Update context length and token thresholds.
- `should_compress()` — Check if compression should trigger.
- `compress()` — Main compression pipeline.
- `on_session_start()` — Lazy-load LLMLingua model.
- `on_session_reset()` — Clear compressor state.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

```bash
ruff check llmlingua_engine.py
ruff format llmlingua_engine.py
```

---

## License

MIT — Same as Hermes Agent.

---

## Related

- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)
- [LLMLingua Paper](https://arxiv.org/abs/2310.05736)
