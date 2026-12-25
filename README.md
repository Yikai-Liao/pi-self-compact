# pi-self-compact

Session compaction extension for Pi 1.10.0 (`@earendil-works/pi-coding-agent`) designed for long-horizon coding sessions:

1. **Deterministic 200K-Token Ceiling Auto-Compaction** (`PI_COMPACT_THRESHOLD_TOKENS`, default `200000`, clamped to `model.contextWindow - reserveTokens`) so large-window models compact cleanly before context rot sets in while keeping prefix KV caches intact below threshold.
2. **Same-Vendor Dual Backend**:
   - **OpenAI Responses (`openai-responses`, `openai-codex-responses`)**: Native Remote V2 encrypted compaction (`compaction_trigger` -> `type: "compaction"` encrypted state block) achieving `99%+ ` KV-cache reuse during compaction and preserving latent reasoning continuity across multi-cliff sessions, with automatic fallback if an upstream proxy lacks `compaction_trigger`.
   - **Universal Warm-Prefix Fallback (Gemini / Antigravity, DeepSeek, Anthropic, etc.)**: Same-model warm-prefix checkpoint summarization (`toolChoice: "none"`) with zero hard character truncations on tool outputs or summaries.
3. **Optional High-Water SelfCompact Closed-Unit Probing** (Li et al., *Self-Compacting Language Model Agents*, `arXiv:2606.23525`): Opt-in via `PI_SELF_COMPACT_PROBE=1`. Runs a tool-free warm-prefix self-check (`C1 & C2 & C3 & !N1`) inside the high-water soft-landing band (default `150K–200K` tokens) only when newly evictable history exceeds `PI_SELF_COMPACT_MIN_EVICTABLE_TOKENS` (default `60000`), avoiding mid-loop cuts without causing KV-cache thrashing.

## Install

```sh
pi install git:github.com/Yikai-Liao/pi-self-compact
```

Or add `"https://github.com/Yikai-Liao/pi-self-compact"` to `packages` in `~/.pi/agent/settings.json`.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `PI_COMPACT_THRESHOLD_TOKENS` | `200000` | Hard token ceiling before deterministic compaction fires |
| `PI_SELF_COMPACT_PROBE` | `0` | Set to `1` to enable `C1..N1` closed-unit probing in the soft-landing band |
| `PI_SELF_COMPACT_MIN_TOKENS` | `0.75 * threshold` (`150000`) | Minimum live context tokens before `SelfCompact` probing activates |
| `PI_SELF_COMPACT_MIN_EVICTABLE_TOKENS` | `0.30 * threshold` (`60000`) | Minimum newly evictable history tokens required before probing |

## License

MIT
