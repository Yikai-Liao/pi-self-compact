# pi-self-compact

Deterministic threshold session compaction extension for Pi 1.10.0 (`@earendil-works/pi-coding-agent`) designed for long-horizon coding sessions:

1. **Configurable Threshold & Kept-Suffix Budgets**:
   - Compacts deterministically once live context tokens reach `thresholdTokens` (default `200000`, clamped to `model.contextWindow - reserveTokens` when `model.contextWindow > reserveTokens`) while keeping `keepRecentTokens` (default `20000`, or `0` to disable kept suffix) of recent conversation verbatim.
   - Zero mid-turn cut-point heuristics and zero proactive background probing so prefix KV caches remain intact across the entire working window.
2. **Full-Window OpenAI Remote V2 + Tagged Verbatim Suffix**:
   - **OpenAI Responses (`openai-responses`, `openai-codex-responses`)**: Compresses the full active window `[0..T)` via `compaction_trigger` into an encrypted `type: "compaction"` state block (`99%+` warm KV-cache hit) and dynamically brackets the retained recent `keepRecentTokens` verbatim in `<suffix_in_previous_context> ... </suffix_in_previous_context>` at request projection time without writing tag entries into the session tree.
   - **Custom `/compact <instructions>` & Universal Warm-Prefix Fallback**: Manual `/compact <instructions>` (with custom focus instructions), non-OpenAI providers, and proxies without `compaction_trigger` run warm-prefix checkpoint summarization (`toolChoice: "none"`) on the evicted prefix `[0..cut)` with zero hard character truncations.
3. **Closed-Set 4-Label Skill State Ledger**:
   - Queries Pi's live skill registry (`pi.getCommands()`) as the single source of truth—respecting `/reload` and disabled skill filters without snapshotting `SKILL.md` bodies.
   - Mechanically scans touched skills (unified with any skills tracked from earlier compactions); if none were touched, adds `0` extra requests.
   - When one or more skills were touched, runs a single warm-cache `toolChoice: "none"` classification assigning each closed-set skill to `ACTIVE`, `ON_DEMAND` (recording the exact future phase when it should be read and re-evaluating it on every subsequent compaction so it is never dropped), `COMPLETED`, or `IRRELEVANT`.

## Install

```sh
pi install git:github.com/Yikai-Liao/pi-self-compact
```

Or add `"https://github.com/Yikai-Liao/pi-self-compact"` to `packages` in `~/.pi/agent/settings.json`.

## Configuration

Both `thresholdTokens` and `keepRecentTokens` can be configured via programmatic options, environment variables, or `~/.pi/agent/settings.json` / `.pi/settings.json` (reloaded live on `/reload`). Resolution precedence:

`options` > environment variables > `"pi-self-compact".modelOverrides["<provider>/<model>"]` > `"pi-self-compact"` > `"compaction".modelOverrides["<provider>/<model>"]` > `"compaction"` > defaults (`200000` / `20000`).

```json
{
  "compaction": {
    "enabled": true,
    "thresholdTokens": 200000,
    "keepRecentTokens": 20000
  },
  "pi-self-compact": {
    "thresholdTokens": 200000,
    "keepRecentTokens": 20000,
    "modelOverrides": {
      "openai/gpt-6.2-sol": {
        "thresholdTokens": 200000,
        "keepRecentTokens": 20000
      }
    }
  }
}
```

| Environment Variable | Default | Description |
| --- | --- | --- |
| `PI_COMPACT_THRESHOLD_TOKENS` | `200000` | Strict positive integer token ceiling before deterministic threshold compaction fires |
| `PI_COMPACT_KEEP_RECENT_TOKENS` | `20000` | Strict non-negative integer verbatim recent suffix token budget (`0` disables kept suffix) |

## License

MIT
