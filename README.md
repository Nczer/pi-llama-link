# llama-link

Local model-server integration: model load/unload, per-model thinking + sampling
tuning, live progress. Speaks the llama.cpp-compatible HTTP API (the same
`/props` and `/models` routes llama-server exposes). Models are served to Pi
through a **native provider** per server (the same mechanism Pi's built-in
`llama.cpp` extension uses) — this extension never writes
`~/.pi/agent/models.json`.

Requires Pi ≥ 0.81.0 (`registerNativeProvider`, first tag v0.81.0).

## Commands

| Command | Description |
|---------|-------------|
| `/llama-model` | Overlay popup showing server status, model metadata, slots, metrics, and available models |
| `/llama-unload` | Unload the current model if a local slot serves it |
| `/llama-load` | Open model picker to load a model (router mode); Pi's current model switches to it |
| `/llama-load <id>` | Load a specific model by ID (router mode); Pi's current model switches to it |
| `/llama-sampling` | Tune generation sampling per thinking level (stored in `llama-metadata.json`, applied to the session) |
| `/llama-vram` | Menu: the VRAM buffer the server pi runs on holds back for other GPU programs, and how much of its expert arena is mapped |
| `/llama-vram <mib>` | Set that many MiB as the buffer (`off` = no buffer, `default` = give back what the config asks) |
| `/llama-version` | Overlay: what each configured server reports about its own build, one row per server (llama.cpp `b11717-848bbda90`, Strata `Strata 0.1.49.2`) |

## Servers

Two endpoint **slots**, named for the endpoint rather than the stack behind it
(`local-1` always present; `local-2` opt-in) — a slot keeps its id and its
`llama-metadata.json` tuning when the backend changes (llama-server, Strata, …).

| Provider ID | Default | Configurable |
|-------------|---------|--------------|
| `local-1` | `http://127.0.0.1:9931` | Yes (see below) |
| `local-2` | None (opt-in) | Yes (`secondaryUrl`) |

### URL Resolution (`local-1`)

Priority order: `LLAMA_SERVER_URL` env → `serverUrl` setting → `127.0.0.1:9931`.

### URL Resolution (`local-2`)

`secondaryUrl` setting → omitted if not set. Set to `""` to explicitly disable.

## Settings

`llama-link` namespace of `~/.pi/agent/settings-ext.json` (managed by `ext-settings.ts`; defaults are materialized on first load, corrupt files are auto-backed up as `.bak`):

| Setting | Default | Description |
|---------|---------|-------------|
| `serverUrl` | `http://127.0.0.1:9931` | Local server URL (overridden by env var) |
| `secondaryUrl` | None | Second server URL (opt-in) — fills the `local-2` slot |

Loading is all-or-nothing: pi auto-scans `~/.pi/agent/extensions/`, so to silence the extension move its folder out (e.g. `llama-link.disabled`) and `/reload`, or run `pi --no-extensions`.

## Model Catalog (native provider)

Each configured server registers one pi **native provider** (`provider.ts`)
whose model objects are built in memory from live server state +
`llama-metadata.json`. Pi persists the built catalog to its own
`models-store.json` cache — this extension never touches that file.

**`refreshModels` cycle**: restore Pi's stored catalog → (if the server
answers) fetch `/models` once → build model records (alias ids, context
size, thinking support, sampling tuning baked in, cost 0,
`api: "openai-completions"`) → diff against the restored one → publish
(`persist` + `update`) only when something changed. Extension-side `/models`
fetches (session start, load picker, switches) are stashed in module state so
a provider refresh *consumes* the stash instead of re-fetching: **one
`/models` fetch per server per cycle, zero API calls while pi is idle.**

- **Server down / offline**: Pi's stored catalog is restored as-is, no
  network, no write — a down server keeps its last known models (the same
  behavior Pi's built-in provider has). With **no stored catalog** for that
  slot either (Pi's cache was cleared, the provider id changed, or every run so
  far found the server down), the catalog is rebuilt from `llama-metadata.json`
  — the models the extension has already served a Pi model for, with their
  context size, thinking support and tuning — and persisted, so the slot keeps
  its models registered instead of leaving Pi without the session's current
  model (Pi would then fall back to another provider and warn `Could not
  restore model …`). Only their input modalities are unknown — text is assumed,
  and the first live `/models` read replaces the rebuilt records.
- **Pi's offline mode (`PI_OFFLINE=1`)**: Pi registers providers without
  network, but the extension's own session-start probe still runs (it is
  extension code, not a provider refresh) and stashes the catalog; the
  provider's refresh consumes the stash and publishes — so with the server
  reachable, a fresh session rebuilds Pi's catalog cache even under
  `PI_OFFLINE=1`. A *truly* unreachable server with no stored catalog still
  lists its models through the `llama-metadata.json` rebuild above.
- **Registration is per extension instance, and reconciled again at
  `session_start`**: Pi replaces the session (`/nn`, `/resume`, fork, `/reload`)
  by building a fresh model runtime and re-running the extension factory from its
  cached module, so registration bookkeeping cannot be module-level — each
  instance registers its own servers against its own runtime. Within one
  instance, `session_start` re-reconciles: newly configured servers register,
  gone ones unregister — no `/reload` needed for URL changes.
- **Aliases as Pi ids**: a model's first alias is its id when present
  (e.g. `Qwen3.8-27B` instead of `Qwen3.8-27B-Q4_K_XL`); llama.cpp resolves
  aliases on every endpoint, and real ids stay reserved. `llama-metadata.json`
  is re-keyed from old real ids to alias ids on refresh, so thinking/sampling
  overrides survive a rename.
- **Context size is never invented**: from `/models` status args or
  `meta.n_ctx`/`n_ctx_train`; when the server reports none, the last size the
  stored catalog recorded is kept; with none anywhere the field is left out
  (Pi applies its own default) and `/llama-model` shows `Context: unknown`.
- **HF-cache entries** that the server auto-exposes (undefined models like
  `unsloth/Qwen3.6-27B-MTP-GGUF:Q4_K_XL`) are filtered out.
- **`auth`**: `resolve` falls back to a stored Pi credential, then the
  configured key, then `local`; `check` only verifies the URL is resolvable
  (no network). An `auth.json` credential for the provider id always wins.
- **A refused key is never called an outage**: `rpc` throws errors carrying
  `httpStatus`, `isAuthError` reads it, and `gatherServers` marks such a slot
  `needsKey`. The distinction is load-bearing because `/health` stays open on a
  key-enforcing server — every other endpoint answers 401, so nothing else separates
  "edit auth.json" from "start the server". `session_start` warns once per session
  per refused slot (naming whether the entry is missing or the stored key was
  rejected), `/llama-model` titles the slot `no API key` in the warning role with
  the `auth.json` entry beneath it, and `/llama-load` says `refuses its API key`
  where a dead slot would say `unreachable`.

**Coexistence with Pi's built-in `llama.cpp` provider**: Pi ships a built-in
extension that registers provider id `llama.cpp` (note the dot). The ids
differ, so both can be present at once; the built-in stays dormant unless you
`/login llama.cpp` or set `LLAMA_BASE_URL`. This extension does not read or
write its state.

## Inflight Progress

**Zero API calls while pi is idle.** There is no persistent server connection: a per-request watcher runs only between `before_provider_request` and `after_provider_response` (llama-server sends response headers when the stream starts, so the window covers loading and prefill start). Loads triggered by *other* clients of the same server are never shown.

One initial `/models` probe per request: the request triggered an auto-load (model not loaded / waking from sleep) → an ephemeral `/models/sse` stream provides instant percentage updates (`· Loading model 42%`, stages: `fit_params` → `text_model` → `mmproj_model`), and a slow `/models` heartbeat (2s) is the source of truth — it covers the queueing gap before the first SSE event, sleeping wake-ups, stream drops, and servers without SSE (no progress data → `· Loading ...`). The watcher stops when the model becomes loaded.

- **SSE is optional**: progress data only exists in the SSE stream (`/models` never carries it); a missing SSE endpoint degrades to dots-only display
- **Update dedup**: status bar only updates when the string changes; the heartbeat never overwrites a fresher SSE display
- **Lifecycle**: the watcher stops on response, on session shutdown, or after a 30-min safety cap; it clears the status slot only if it set it (never clobbers other status content)

The `/llama-load` command has its own progress *source* (SSE with polling fallback, `loadModelAndWait`) — independent of the watcher — and renders through the same formatter (`formatLoadingProgress`), so both lines read and look identical. `loadModelAndWait` reports raw `LoadProgressState`; the caller owns the wording and theme.

## Prefill Progress

A live line in the status bar — the same slot as model loading — while the prompt is being processed: `· Prefill 42% 4.1k/10.2k`. Shown only for streaming requests that carry `prompt_progress` chunks — the extension injects `return_progress` into its own providers' streaming requests (llama-server emits the chunks; the new router passes the flag and the child's stream through; servers without support ignore the field).

- **Significance**: the line appears only when the uncached prompt is above 1024 tokens (at once) or the prefill runs longer than 1 s — short prefills never flash
- **Cached tokens are not progress**: the percent tracks uncached tokens only
- **Clears** at generation start (first content delta), or on `agent_settled` for streams that never show one
- Requests without progress data show nothing; non-llama providers' request bodies are never modified
- Needs pi with `provider_stream_event` (1.0.x); on older pi the flag is still injected but nothing is shown

## Session Start

**One line, one `ctx.ui.notify`.** pi gives every extension one status line: `showStatus` rewrites the tail pair of the transcript while it is still the last thing there, so a second `info` notify — from this extension, from another one, or from pi's own statuses — erases the first. Whatever the startup has to say therefore goes in one string. The probe reuses a single `/models` fetch per server for that line:

- **The line**, whenever pi's model is one this extension serves: `llama-link: {model} {state} on {server}` — the state word the server gives (`loaded`, `sleeping`, `loading`), otherwise `not loaded`. It states the one fact pi's own header cannot know: whether pi's model is resident on the slot that serves it, and in which state. Addresses (server names here are the address-free `Local 1`/`Local 2`), other resident models, server kind and build stay in `/llama-model`
- **Silent** when pi's current model is not one this extension serves, and when a configured slot does not answer while another answers pi's model — a down slot is not news then. Unreachability is stated only when pi cannot be served at all: `llama-link: no local server reachable`
- **Rescue switch — the only session-start switch**: pi's own slot does not answer, so that model is unusable wherever it is registered; the first loaded model on a slot that does answer is selected and the outcome is folded into the same line: `llama-link: {server} not reachable — switched to {model} on {server}`. While every slot answers, pi's model choice is never touched, however little is resident. The pick is deterministic — probe order: server order as configured, then that server's own model-list order — and the same alias on another slot is the best case (pi keeps its model, changes server). No dialog: one obviously better answer, confirming a state the user has just watched being probed. Server state is re-probed before the switch: the candidate's loaded state has to be read, a load may have finished (minutes for big models), or pi's own slot may have come back — in which case it is reported like any other startup, not switched away from. Headless modes (`hasUI` false) do nothing — `ctx.ui.notify` is a no-op there, and changing the model of a run nobody is watching is worse than leaving it alone
- **Model switch plumbing** (used by both `/llama-load` and the rescue): `ctx.modelRegistry.refresh({ providers: [id] })` re-runs that provider's `refreshModels` (no `/reload` needed), then `pi.setModel()` switches. Alias ids are the registry ids, so a server model is found by its alias directly.

## Thinking Support

Autodetects thinking capability from each model's chat template via `/props` (`chat_template` + `chat_template_caps`), classified in `thinking-style.ts`:

- **effort style** (Qwen3.8, Muse Glimmer, DeepSeek V4, Kimi-K3, etc.) — template consumes an effort string variable: `reasoning_effort` and/or `reasoning_strength` (standard; detected via the `supports_reasoning_effort` cap, template-text fallback for older builds) or `thinking_effort` (Kimi-K3 family; text detection only). Only the variable name(s) the template actually references are emitted as `chatTemplateKwargs` keys (each bound to the same effort string); caps-only detection (no template text) falls back to emitting the two standard names.
  - **Only levels the template actually distinguishes are exposed** (never clamped). The tier set is parsed from the template's own effort-variable usage: `== 'v'` / `!= 'v'` / `in [...]` / `not in [...]` comparisons, plus `set <effort var> = 'v'` / `else 'v'` defaults. E.g. DeepSeek V4 (checks only `== 'max'`) exposes off/max, V4-Flash off/high/max, tencent Hy3 off→`no_think`/low/high, upstage Solar minimal/low/high, Cohere2MoE off only, Kimi-K3 low/high/max (off inexpressible — its off gate is a `thinking` boolean, not an effort token).
  - **Free-form templates** (gpt-oss, Muse Glimmer — effort string interpolated into the prompt, no comparables) get the generic set low/medium/high/xhigh.
  - Heuristic fallbacks for templates whose comparisons don't fit the scoped patterns (e.g. Qwen3.8 compares an alias variable `resolved_reasoning_effort`): unscoped `not in ('xhigh', 'medium', 'low')` / `not in ['low', 'high', 'max']` tuple, then the `raise_exception('... Supported types are ...')` message.
  - `off` is exposed when the template gates on `enable_thinking` (payload `none`) or names an off-token in its effort vocabulary (`none`/`off`/`no_think`), which becomes the payload value for off.
- **enable_thinking toggle** (Gemma4, DeepSeek V3.1, etc.) → boolean toggle via `chatTemplateKwargs`, `thinkingFormat: "chat-template"`. Levels off/low/high/max exposed; budget tokens differentiate low vs high.

DeepSeek templates gate on `thinking` in `{% if ... %}` form (never `{{ thinking }}`), so they land in the two styles above: V3.1 as toggle, V4+ as effort.

`thinking_budget_tokens` is injected for a subset of levels (`low` → 512, `high` → 8192); `medium` is intentionally unmapped and falls back to the server's default budget.

Discovered metadata (style + parsed tiers/aliases) is persisted to `llama-metadata.json` and applied on every catalog build.

## Sampling Tuning

`/llama-sampling` tunes generation sampling per thinking level. The tuning
lives in `~/.pi/agent/llama-metadata.json` and is **baked into the model
record at catalog build** — Pi's normal request path applies it, exactly as
with any model `samplingParams`:

```json
"local-1": {
  "Qwen3.8-27B": {
    "tuning": {
      "samplingParams": { "temperature": 0.7 },
      "samplingParamsByThinkingLevel": { "off": { "temperature": 0.2 }, "max": { "top_k": 20 } }
    },
    "sampling": { "temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05 }
  }
}
```

`sampling` is the server's own values as reported by `/props` — the display
baseline, never sent. `tuning` is the user's.

### Layers

Per key, lowest to highest:

1. **server startup values** — nothing configured → the server's own `--temperature` / `--top-k` / `--top-p` / `--min-p`. llama-link ships no defaults of its own.
2. **flat `tuning.samplingParams`** — applies to every thinking level.
3. **`tuning.samplingParamsByThinkingLevel[<level>]`** — wins over the flat layer for that level.
4. **hand-written `models.json` `modelOverrides[<id>]`** — Pi's escape hatch. Pi composes `modelOverrides` over dynamic providers *last* (after the model entry), so a hand-written override wins over the baked tuning. This is Pi's composition, not llama-link code; `/llama-sampling` shows the composed view and says when a tuning is shadowed (`(override, this level)` / `(override, all levels)` annotations, and a note when a clear/write won't take effect until the override key is removed).

pi clamps the thinking level *before* the lookup (`clampThinkingLevel`), so an entry for a level the model does not expose is dead config; `/llama-sampling` offers `all levels (global)` plus the exposed ones only (`getSupportedThinkingLevels`).

### Keys

| Key | Valid | Meaning |
|-----|-------|---------|
| `temperature` | ≥ 0 | `0` = greedy, `1` = neutral, higher = more random |
| `top_p` | > 0, ≤ 1 | `1` = no nucleus truncation |
| `top_k` | integer ≥ 0 | `0` = full vocabulary (llama-server) |
| `min_p` | 0..1 | `0` = off |

Any other key the server accepts (`repeat_penalty`, `typical_p`, `min_keep`, `dry_*`, `grammar`, …) reaches the server as-is — the whole map is assigned onto the request body — so those are a hand-edit to `tuning` away; the command curates the four above.

### Command flow

1. **model** — picker when several local models are in the registry, otherwise the current model
2. **target** — `all levels (global)` plus the levels pi exposes for that model, each showing what it contributes: `high — own: temp 0.20`, `low — same as global`, `all levels (global) — set: temp 0.70 · top_p 0.90`
3. **key** — the four keys, annotated with where the value comes from: `temperature = 0.20 (override, this level)`, `top_p = 0.90 (override, all levels)`, `top_k = 20 (same as global)`, `min_p = 0.05 (server)`, `top_p — unset`. Inside the `all levels (global)` list the same value reads `(global)`
4. **value** — the hint line explains the key; empty input clears that key for that target, and the prompt names what it then falls back to (`… empty removes it → server 40`, or `→ the models.json override (40)`)
5. **back to the key list** — after a write the same list is shown again with fresh annotations, so temperature, top_p, top_k can be tuned in a row. Escape walks back the way pi's own selectors do — value → keys → targets → out of the command — and pi already prints `↑↓ navigate · Enter select · Esc cancel` under every list, so the command adds no nav items of its own

A value that is already set in the layer being edited, or a clear where the
layer owns nothing, reports where the number actually comes from instead of
writing.

The edit loop works on an in-memory copy of the overlay; one debounced write
to `llama-metadata.json` lands at the end of the command (one write per run,
not one per key). A record left with nothing is dropped from the file.

**Applying**: pi composes the `Model` object before the write, so a change to
the current model is re-applied once per command run —
`modelRegistry.refresh({ providers: [id] })` re-runs `refreshModels` (the
tuning is re-baked into the catalog), `pi.setModel()` re-composes the model,
and the thinking level is captured and restored (pi re-derives it from
settings on any switch, `agent-session.ts`
`_getThinkingLevelForModelSwitch`; the switch adds one model-change entry to
the transcript, however many keys were tuned). A change to another model
reports that it applies when you switch to it. Restored catalogs (server
down / offline mode) are re-baked the same way at refresh time.

**Reading it back**: `/llama-model` prints the values in effect for the
active model — `Sampling [off]: temp 0.20 · top_k 40` — or, with nothing
tuned, the server's own values marked `(server defaults)`, taken from the
persisted `/props` metadata.

### Backend notes

- **llama-server**: unset keys keep the startup config; `temperature 0` is greedy (`tools/server/server-schema.cpp:118`). Per-model startup values are reported as `/props` `default_generation_settings.params` (`tools/server/server-context.cpp:4604`), fetched by the lazy discovery as `/props?model=<id>&autoload=false` and persisted in `llama-metadata.json`. A model that has never answered `/props` shows `server values unknown`.
- **Strata**: an absent `temperature` is greedy and `temperature=0` is not forwarded (`Strata/serve/server.py:300-301`); the sampled path takes `top_k` 1..64 (`serve/server.py:2755-2757`).

## Sharing VRAM with other programs (Strata and elastic-VRAM llama.cpp builds)

`/llama-vram` moves — while the engine runs — the VRAM buffer the engine holds back for other GPU programs (a 3D app, a
game, another model). The expert cache shrinks or grows in ~100 ms: nothing reloads, and a request that is running
finishes first. It acts on the server pi's current model runs on; a server without the knob refuses (see the caveats).
The knob is detected by capability, not identity: Strata and the llama.cpp fork with the elastic-VRAM patches answer
the same `/v1/status` / `/v1/vram` protocol, and a server that gives no figures simply has no knob.

The cache's figures come in a pair: what the engine has mapped now, and the arena it allocated at load
(`expert_slots`/`expert_slots_full`, `expert_cache_mib`/`expert_cache_full_mib` — the names both stacks speak). Equal figures are the
untouched state: the whole arena is in VRAM, so every expert answers from there. A buffer unmaps the tail of the arena,
and those experts are computed on the CPU instead — that gap is the speed price, not an error. The display follows the
pair: equal figures print once (`expert cache 8037 slots, 15.2 GiB`), a hand-back prints them twice
(`expert cache 3397/8042 slots, 6.5/15.2 GiB`).

Nothing unmaps the arena by itself: the cache does not evict, so unequal figures are never pressure. What moves it is a
buffer set at launch (`--vram-reserve-mib`) or at runtime (`/llama-vram`), and Strata's vision encoder, which keeps
`elastic_mib` (default 2048) free on top of the buffer while it runs — so an image can make the pair differ by itself,
and it grows back when the encoder stops. Strata stops shrinking at a floor (128 slots plus the smallest prompt-path
loan), so an ask larger than the card stops there with `vram_free_mib` short of the number; that answers as a plain
200, so the pair is how the miss is seen. Growing back is asked for, not waited for: `default` or a smaller number maps segments
back, and a server restart forgets the buffer and starts whole.

| Argument | Effect |
| --- | --- |
| *(none)* | Menu: no buffer, ¼ / ½ / ¾ of the card's MiB as the buffer (the total comes from the server, never invented), back to the buffer the engine started with, or a number typed in. The row matching the engine's current buffer is marked; after a move the menu reopens with fresh figures, Esc leaves |
| `<mib>` | Set that many MiB as the buffer |
| `off` | No buffer — the whole card goes back to inference |
| `default` | Return to the buffer the engine started with: the `--vram-reserve-mib` it was launched with (Strata's own page writes that flag as its `vram_reserve_mib` setting) |

The config side lives in the engine's startup: Strata takes `"vram_elastic": true` (its page writes the buffer as the
`vram_reserve_mib` setting); the llama.cpp fork takes `--vram-elastic`, and `--vram-reserve-mib <MiB>` (in either stack)
is the buffer the engine starts with — `0` means the whole card is inference's and the menu is how room gets handed over.
The price is inference speed: on this box (iq3_s pack, RTX 4090) a 6144 MiB buffer decoded at 72-78 tok/s against
99-131 tok/s with no buffer. `/llama-model` shows the same figures under the server, so the hand-back is visible.

## Architecture

**Modules**

- `index.ts` — pi glue: hooks, commands (incl. the `/llama-vram` target choice), TUI (status overlay), inflight-watch lifecycle, registration reconcile, model switching (`switchPiModel`/`switchToLoaded`, session-start `startupLine`/`startupRescue`), the `/llama-sampling` UI
- `provider.ts` — the native provider: pure model builder (alias ids, context fallback, capability overlay, tuning bake, HF-cache filtering), `modelsFromMetadata` (rebuild a catalog from `llama-metadata.json` when a server answers nothing and Pi has no stored entry), `refreshModels` (stored restore → stashed/fresh `/models` → diff → publish), `auth` (no-network check, credential → env → key → `local`), `stream`/`streamSimple` delegated to `@earendil-works/pi-ai/compat`, the catalog stash
- `server.ts` — server layer: server resolution + per-server auth, `rpc()` JSON client + SSE stream parsing, endpoint helpers (`fetchSlots`/`fetchMetrics`/`fetchV1Models`/`loadModel`/`readVram`/`setVramReserve`/`fetchBuild`), the `/llama-vram` row builder `vramChoices` and its target decision `pickVramTarget`, `detectMode`, `resolveContextSize`, load-wait state machine (`loadModelAndWait`, reports raw `LoadProgressState` — never display text), cached `ModelInspector`. No pi runtime dependency.
- `metadata.ts` — per-server:model metadata (thinking style, context window, sampling tuning) persisted to `llama-metadata.json`: debounced store, key migration + stale pruning, overlay application (baked into model records), lazy `/props` discovery
- `models-json.ts` — read-only, pi-tolerant reader for `~/.pi/agent/models.json` (comments/BOM/trailing commas, the way pi reads it); the only use is the hand-written `modelOverrides` layer the sampling UI shows and yields to
- `thinking-style.ts` — pure style classification + template-derived tier exposure over /props data (no pi dependency)
- `thinking.ts` — applies the discovered style to Pi model configs (level maps, compat kwargs) and decides `thinking_budget_tokens` injection
- `sampling.ts` — sampling tuning: key/level vocabulary, value validation, server defaults from `/props`, exposed-level and level-clamp mirroring of pi, the composed view (`composeOverride`, `keyProvenance`), `setSampling` on metadata entries + pruning, status-line formatting
- `watch.ts` — per-request progress watcher (auto-load): ephemeral `/models/sse` percentage updates + `/models` heartbeat as source of truth, status-bar display; owns the loading-line style (`formatLoadingProgress`) that the `/llama-load` path renders through too; all pi access via injected `WatchGlue`
- `status.ts` — the `/llama-model` overlay: `statusReport` gathers the report into blocks, `statusSpec` renders it through the shared shell; `STATUS_STATE` is the one state→mark table, read by the catalog rows, the overlay's key line and the `/llama-load` menu; `versionSpec`/`showVersions` + `formatBuild` are the `/llama-version` view (`BuildRow` = one server's stack and its own build)
- `ui-kit.ts` — vendored copy of `../ui-kit/kit.ts` (box chrome, scroll, sections, `OVERLAY_OPTIONS`); `npm run sync:kit` from `extensions/` rewrites it and `test/ui-kit.test.ts` fails if it drifts
- `ext-settings.ts` — loads/patches the `llama-link` namespace of `settings-ext.json` (defaults merge, corrupt-file auto-backup; hosts shared `atomicWrite`)

**Key functions**

- `ModelInspector.status(id)` — router: from `/models` data; single: from `/props`. Returns `loaded|loading|sleeping|unloaded|failed`
- `statusReport(theme, current, serverInfo?, samplingLine?)` — gathers all data into `{blocks, servers, serversDown, models, loaded, sleeping, piModel?}`: one block per server plus the available-models catalog, and the counts the headline needs
- `statusSpec(theme, report)` — the shell: headline, caveat, blocks, key line

## Status Display

`/llama-model` is a ui-kit box (`ui-kit.ts`): title, then a headline that answers the question the command is for — which model pi is running, how many are in memory, how many are listed, how many servers answer — then one section per server, then a key line for the state marks. Each server's header names the stack behind the endpoint (`Local 1 (127.0.0.1:9931) · llama.cpp`, `Local 2 (127.0.0.1:8080) · Strata`) so every model row under it is attributable; an endpoint that never answered `/health` gets no stack named — the kind of a server that did not answer is unknown, not llama.cpp. `←` marks pi's own model. A sleeping model gets a caveat rather than a probe: the live figures stay hidden because requesting them would load it. State is never carried by colour alone: every row reads `● qwen3-14b · loaded`.

Sections show:
- **Model info**: name, status, context size, input modalities
- **Metadata** (from `/v1/models`): params, vocab size, file size, training context
- **Active generation** (from `/slots`): active/total slots, tokens decoded, remaining
- **Metrics** (from `/metrics`, requires `--metrics` flag): gen/prefill tok/s, queue depth
- **Available models**: every registered model with its state mark — the ones the catalog filter hides are listed too, which is why the headline counts in memory and listed separately
- **Shared VRAM** (servers with the knob, from `/v1/status`): the buffer held back for other GPU programs, how much of the expert arena is mapped (slots and GiB, once while it is whole), what the card has free now
- **Sampling** (active model only): values in effect for the current thinking level — composed from the baked tuning and any hand-written `modelOverrides` — tuned or server-default, file reads only, no API call

## Gotchas

- **State glyphs stay BMP**: the kit lays box borders out assuming one column per glyph, so the marks in `STATUS_STATE` are pinned to single-column characters below U+2B00 by a test. An emoji in a report line pushes the right border out.
- **Scrolling is the kit's**: a report taller than the terminal is windowed (`↑↓`/`PgUp/PgDn`/`Home/End`, a `rows a–b of c` tag on the title) instead of having its tail clipped. `q`/`Escape` close, and `Escape` also yields to whatever pi has focused underneath.
- **Router mode**: `/props` returns router-level info only. Status and context size come from `/models` `status.args`. Slots/metrics need `?model=X` query param.
- **Metrics requires `--metrics`**: `/metrics` returns 501 if server started without `--metrics` flag. Gracefully degrades (shows nothing).
- **Slots may be disabled**: `/slots` can be disabled with `--no-slots`. Gracefully degrades.
- **Context size is never invented**: it comes from `/models` `status.args` (`--ctx-size`, `-c`, `-ctx`, `--fit-ctx`) or `meta.n_ctx`/`n_ctx_train`. When the server reports none, the last size the stored catalog recorded is kept; if there is none, the field is left out (Pi applies its own default). `/llama-model` shows `Context: unknown`.
- **Second slot is opt-in**: no default `secondaryUrl`. Must be set explicitly in `settings-ext.json` (`llama-link` namespace).
- **Provider IDs**: `PROVIDER_IDS` (`local-1`, `local-2`) is what unload checks and the provider-ownership guards compare against; ids are slot names, so the backend behind a slot is irrelevant to them.
- **Multi-server**: `rpc` takes a `ServerConfig`, not a global URL. All helpers are per-server.
- **V1 models ID matching**: `/v1/models` reports real ids only (and may return full paths); match by checking if ID ends with the model id from `/models`.
- **Aliases as Pi ids**: the catalog uses each model's first alias as the id when present; `/llama-load <alias>`, status display, and `/llama-unload` all resolve aliases against the server's `/models` data.
- **Metrics parsing**: Prometheus text format — skip `#` comments, split on last space for value.
- **Load UI**: `/llama-load` with no args shows `ctx.ui.select` picker. With an arg, loads directly.
- **Load server**: `/llama-load` prefers the server owning the current model, but only while it answers — otherwise it falls back to the reachable ones (one → use it with a warning, several → ask). An explicit id that lives on another reachable server is loaded there instead.
- **Switch candidates are cross-server**: the session-start offer keys on the current model being unusable (server down or model not loaded), not on which provider the loaded model belongs to.
- **Tuning lives in `llama-metadata.json`, not in `models.json`**: Pi owns `settings.json` and validates `models.json` with TypeBox (`model-config.ts`), and an unknown key there invalidates the whole file. llama-link therefore writes no `models.json` at all; `tuning` sits in the metadata file the extension already owns, and a hand-written `modelOverrides` (the sanctioned Pi escape hatch) still wins over it.
- **Hand-written `modelOverrides` win**: Pi composes `models.json` `modelOverrides` over dynamic providers last, so an override for a tuned key shadows the tuning. `/llama-sampling` reports this instead of fighting it — removing the override key is what re-activates the tuning.
- **Thinking level survives a live re-apply**: `pi.setModel` re-derives the level from settings (per-model default > global default > current session), so `reapplyModel` restores the session level explicitly afterwards.
- **`/llama-vram` is capability-gated, not identity-gated**: the server must answer `/v1/status` with VRAM figures — Strata with `"vram_elastic": true`, or the llama.cpp fork with `--vram-elastic`. Vanilla llama.cpp has no such route, and the command says so instead of targeting a slot that cannot share; without the startup flag the figures are missing, the menu offers no fractions, and the engine refuses the resize.
- **A runtime buffer dies with the engine process**: `/llama-vram off` (or any number) lasts until the engine stops — a restart goes back to the engine's `--vram-reserve-mib`. `/llama-vram default` is how you get back to that buffer without restarting.
- **An unloaded engine defers, it does not refuse**: `POST /v1/vram` answers `{"status": "not loaded", …}` and applies the reserve when the model loads again; the expert-cache figures come back with that load.
- **`/llama-vram` belongs to the server pi runs on**: the knob lives in one engine, so `pickVramTarget` asks the server that owns pi's current model (by capability — does its `/v1/status` give figures?) and refuses when that server has no knob — it never reaches past a server without the knob into another's engine. Only when pi runs on no configured server (a cloud model, or none) does a lone knobbed server stand in; several with pi on neither → it asks rather than guessing.
- **`/llama-version` reports the servers, never a binary on `$PATH`**: each row is what that server says about itself (`/props` `build_info`), so the figure belongs to the process answering, not to whatever `llama-server` the shell would launch. `/props?autoload=false` keeps the question from waking a router's model; a Strata engine that is unloaded 503s `/props`, so its `/v1/status` `engine` figure answers instead. A row that gets nothing says which case it is (`not answering` / `answers, reports no build`) — an old llama.cpp build has no `build_info` to give.

## Development

- Tests: `npx vitest run` — module-level tests (`thinking-style`, `thinking`, `server`, `metadata`, `models-json`, `sampling`, `provider`, `watch`, `status`, `ext-settings`), the vendored `ui-kit.ts` byte-hash against its source, incl. local-HTTP integration for discovery, `refreshModels` (publish/restore/stash/re-bake), and the inflight watcher (load phase) plus the index.ts switch glue (`session-switch.test.ts`: session-start line (state words, silence, rescue switch), `/llama-load` server choice); the remaining pi glue is verified in a live session
- Run `pi --extension .../index.ts` and test the hooks and commands in a live session
- Type-check: `tsc -p tsconfig.json` (`strict`, `noEmit`, root `*.ts` only — the same options as gallop's and memory's). `extensions/node_modules` has no `typescript`, so this runs off a global `tsc`.
