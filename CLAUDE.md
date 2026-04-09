# Aneko — AI Waifu Project

Local AI waifu with Python backend, HTML/JS frontend, local LLM (LM Studio), TTS (Kokoro→RVC→LavaSR), VSeeFace avatar (OSC).

## File Roles
- `server.py` — FastAPI + WebSocket server. Bridges frontend↔AI. TTS caching, model switching, image gen endpoints.
- `AI_Waifu_main.py` — Core AI: LLM calls (streaming + non-streaming), TTS pipeline, system prompt, conversation history, MCP config.
- `index.html` — Single-file frontend (HTML+CSS+JS). Czech UI. Chat, settings, avatar mode, TTS playback.
- `VSeeFace/vseeface_osc.py` — OSC client: body bone animation + emotion blendshapes. Does NOT touch head/neck (face tracking does that).
- `User_system.py` — Per-user profiles, pinned facts, prompt injection.
- `rvc_convert.py` / `rvc_server.py` — RVC voice conversion (separate venv via subprocess).
- `Stt_worker.py` — Speech-to-text (RealtimeSTT).

## Conventions
- Emotion tags in AI responses: `[happy]`, `[sad]`, `[angry]`, `[surprised]`, `[neutral]`
- Image generation: `[image: english keywords]` — triggers ComfyUI
- Calculator: `[calc: expression]` — safe math eval
- UI language: Czech. Code comments: Czech where they exist.
- Config constants: top of `AI_Waifu_main.py` (lines 55-200)
- Two LLM endpoints: `/v1/chat/completions` (standard) and `/api/v1/chat` (MCP tools)
- `TOOLS_MODELS` list determines which models use MCP path
- TTS + LLM share GPU — `clear_local_gpu_memory()` + model unload/reload when switching

## Pitfalls
- VSeeFace bones: only send body bones (Spine, Chest, arms, hands, shoulders). Head/neck/hips/legs conflict with OpenSeeFace face tracking.
- Streaming: `_watch_stop` must catch `TimeoutError` separately and `continue`, not return (kills drain task).
- Token limits: `TOKEN_LIMIT=28k` for normal models, `TOOLS_TOKEN_LIMIT=70k` for tools models. `maybe_compress_history()` checks both.
- RVC runs in separate `rvc_venv` via subprocess — not in-process.
