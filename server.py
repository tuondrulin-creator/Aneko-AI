"""
AI Waifu — WebSocket server
Spusť: python server.py
Pak otevři v prohlížeči: http://<IP_TVÉHO_PC>:8765
"""

import asyncio
import base64
import hashlib
import json
import os
import shutil
import requests
import socket
import sys
import time
import threading
import subprocess

# ---------------------------------------------------------------------------
# Importuj logiku z hlavního souboru
# ---------------------------------------------------------------------------
# Přidáme složku projektu do PATH aby importy fungovaly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Minecraft_bot"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "VSeeFace"))

# Importy ze sdílené logiky
import AI_Waifu_main as core
from User_system import UserSystem
user_sys = UserSystem()

# Telegram bot (volitelný)
try:
    import telegram_bot as tg
    TG_MODULE_AVAILABLE = True
except ImportError:
    TG_MODULE_AVAILABLE = False
from AI_Waifu_main import (
    ask_lm_studio,
    init_tts_client,
    tts_generate,
    tts_generate_streaming,
    clear_local_gpu_memory,
    unload_lm_model,
    unload_all_lm_models,
    load_lm_model,
    MODEL_ID,
    OUT_DIR,
)
import queue as _queue_mod

# FastAPI + WebSocket
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
import uvicorn

# ---------------------------------------------------------------------------
# CONFIG serveru
# ---------------------------------------------------------------------------
SERVER_HOST = "0.0.0.0"   # nasloucháme na všech rozhraních (WLAN i localhost)
SERVER_PORT = 8765

# ---------------------------------------------------------------------------
# Aplikace
# ---------------------------------------------------------------------------
app = FastAPI()

# Zámek aby dva klienti nezavolali LLM/TTS současně
_processing_lock = asyncio.Lock()

# Minecraft bot proxy (OpenAI-compatible endpoints + event handler)
try:
    from minecraft_proxy import minecraft_router
    app.include_router(minecraft_router)
    print("[Server] Minecraft proxy načten.")
except ImportError:
    print("[Server] Minecraft proxy nenalezen — přeskakuji.")


import queue as _queue
import tempfile

# ---------------------------------------------------------------------------
# STT — TCP klient pro stt_worker.py (RealtimeSTT v samostatném procesu)
# ---------------------------------------------------------------------------
STT_WORKER_HOST = "127.0.0.1"
STT_WORKER_PORT = 8766

def _stt_connect() -> socket.socket | None:
    """Pokusí se připojit k stt_worker.py. Vrátí socket nebo None."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect((STT_WORKER_HOST, STT_WORKER_PORT))
        s.settimeout(None)
        return s
    except Exception as e:
        print(f"[STT] Nelze se připojit k stt_worker: {e}")
        return None


_server_ready = False  # True jakmile LM model + TTS jsou načtené


def is_server_ready():
    return _server_ready


@app.get("/health")
async def health_check():
    """Jednoduchý health endpoint — odpovídá hned po startu."""
    from fastapi.responses import JSONResponse
    return JSONResponse({"ok": True, "ready": _server_ready})


@app.on_event("startup")
async def on_startup():
    """Spustí server okamžitě, těžké načítání modelů běží na pozadí."""
    import asyncio

    # Povolení Telegramu přes env var (nastavuje Start_Aneko.bat)
    if os.environ.get("ANEKO_TELEGRAM") == "1":
        core.TELEGRAM_ENABLED = True

    # Spusť Telegram bota pokud je zapnutý (nepotřebuje LM model)
    if TG_MODULE_AVAILABLE and core.TELEGRAM_ENABLED:
        if core.TELEGRAM_BOT_TOKEN:
            tg.start_telegram_bot(core.TELEGRAM_BOT_TOKEN)
            print("[Server] Telegram bot spuštěn.")
        else:
            print("[Server] TELEGRAM_ENABLED=True ale TELEGRAM_BOT_TOKEN není nastaven!")
    elif core.TELEGRAM_ENABLED and not TG_MODULE_AVAILABLE:
        print("[Server] TELEGRAM_ENABLED=True ale telegram_bot.py nenalezen!")

    # Těžké načítání na pozadí — server už přijímá requesty
    print("[Server] Server přijímá requesty. Načítání modelů na pozadí...")
    asyncio.create_task(_background_init())


async def _background_init():
    """Načte LM model a TTS na pozadí, neblokuje HTTP server."""
    global _server_ready
    import asyncio
    loop = asyncio.get_event_loop()

    print("[Server] Pozadí — unloading všech LM modelů...")
    await loop.run_in_executor(None, unload_all_lm_models)

    # Minecraft mód — přepni na jiný model (volitelné, pro Minecraft bot)
    mc_env = os.environ.get("ANEKO_MINECRAFT", "not set")
    print(f"[Server] ANEKO_MINECRAFT='{mc_env}' (repr={repr(mc_env)})")
    if mc_env.strip() == "1":
        mc_model = core.MODEL_ID  # ← UPRAV: můžeš nastavit jiný model pro Minecraft mód
        print(f"[Server] Minecraft mód — přepínám na model: {mc_model}")
        core.MODEL_ID = mc_model
        core.CHAT_ENDPOINT = core.LMSTUDIO_URL + "/v1/chat/completions"

    print(f"[Server] Pozadí — načítám model: {core.MODEL_ID}")
    await loop.run_in_executor(None, load_lm_model, core.MODEL_ID)

    print("[Server] Pozadí — inicializuji TTS (Kokoro)…")
    await loop.run_in_executor(None, core.init_tts_client)

    _server_ready = True
    print("[Server] Připraven — modely načteny.")


# ---------------------------------------------------------------------------
# Web klient — servírujeme index.html
# ---------------------------------------------------------------------------
@app.get("/")
async def get_index():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/logo")
async def get_logo():
    from fastapi.responses import FileResponse
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AI_Waifu_logo.png")
    if os.path.isfile(logo_path):
        return FileResponse(logo_path, media_type="image/png")
    from fastapi.responses import Response
    # fallback — prázdný 1x1 průhledný PNG
    import base64
    px = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    return Response(content=px, media_type="image/png")


@app.get("/models")
async def get_models():
    from fastapi.responses import JSONResponse
    active = core.MODEL_ID
    # ── UPRAV: Seznam modelů dostupných ve WebUI ──
    # Přidej sem modely které máš stažené v LM Studio
    # "id" musí odpovídat přesnému názvu modelu v LM Studio
    # "vision": True pokud model umí zpracovat obrázky
    # "tools": True pokud model podporuje tool calling (MCP)
    # "type": "Chat" nebo "Reasoning" (reasoning modely mají <think> blok)
    models = [
        # {"id": "nazev-modelu-v-lm-studio", "name": "Zobrazený Název", "vision": False, "size": "~4B", "type": "Chat", "warning": None},
        # {"id": "dalsi-model", "name": "Další Model", "vision": True, "size": "~9B", "type": "Reasoning", "warning": None, "tools": True},
    ]
    for m in models:
        m["active"] = (m["id"] == active)
    return JSONResponse(models)


@app.get("/chats")
async def get_chats():
    from fastapi.responses import JSONResponse
    return JSONResponse(core.chat_list())


@app.post("/chats/new")
async def new_chat(request: Request):
    from fastapi.responses import JSONResponse
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    if body.get("fresh"):
        # Smaž last session summary před vytvořením nového chatu
        core._save_last_summary("")
    core.chat_new()
    has_context = len(core.conversation_history) > 0
    return JSONResponse({"ok": True, "has_context": has_context})


@app.post("/chats/load/{chat_id}")
async def load_chat(chat_id: str):
    from fastapi.responses import JSONResponse
    ok = core.chat_load(chat_id)
    if not ok:
        return JSONResponse({"ok": False, "error": "Chat nenalezen"}, status_code=404)
    images_meta = [
        {"index": i, "prompt": img.get("prompt", ""), "msg_index": img.get("msg_index")}
        for i, img in enumerate(core.chat_images)
    ]
    return JSONResponse({
        "ok": True,
        "messages": core.conversation_history,
        "total_tokens": core.total_context_tokens,
        "images_meta": images_meta,
    })


@app.get("/chats/{chat_id}/image/{index}")
async def get_chat_image(chat_id: str, index: int):
    from fastapi.responses import JSONResponse
    import json as _json
    try:
        chat_path = os.path.join(core.CHATS_DIR, f"{chat_id}.json")
        with open(chat_path, "r", encoding="utf-8") as f:
            chat_data = _json.load(f)
        images = chat_data.get("images", [])
        if index < 0 or index >= len(images):
            return JSONResponse({"ok": False, "error": "Index mimo rozsah"}, status_code=404)
        img = images[index]
        return JSONResponse({"ok": True, "data": img.get("data", ""), "prompt": img.get("prompt", ""), "msg_index": img.get("msg_index")})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str):
    from fastapi.responses import JSONResponse
    ok = core.chat_delete(chat_id)
    return JSONResponse({"ok": ok})


@app.post("/clear_conversation")
async def clear_conversation():
    from fastapi.responses import JSONResponse
    core.chat_new()
    print("[Server] Konverzace vymazána.")
    return JSONResponse({"ok": True})


@app.post("/restart")
async def restart_server():
    from fastapi.responses import JSONResponse
    import threading
    def do_restart():
        import time
        time.sleep(0.5)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
        subprocess.Popen([sys.executable] + sys.argv, env=env)
        os._exit(0)
    threading.Thread(target=do_restart, daemon=True).start()
    print("[Server] Restartuji...")
    return JSONResponse({"ok": True})


@app.get("/is_vision")
async def is_vision():
    from fastapi.responses import JSONResponse
    return JSONResponse({"vision": core.is_vision_model(), "model": core.MODEL_ID, "tools": core.is_tools_model(), "reasoning": core.is_reasoning_model()})


@app.get("/rvc_voices")
async def get_rvc_voices():
    from fastapi.responses import JSONResponse
    voices = []
    for vid, v in core.RVC_VOICES.items():
        voices.append({
            "id": vid,
            "name": v["name"],
            "f0_up_key": v["f0_up_key"],
            "active": vid == core.RVC_ACTIVE_VOICE,
        })
    return JSONResponse(voices)


@app.post("/set_rvc_voice/{voice_id}")
async def set_rvc_voice(voice_id: str):
    from fastapi.responses import JSONResponse
    if voice_id not in core.RVC_VOICES:
        return JSONResponse({"ok": False, "error": "Hlas nenalezen"}, status_code=404)

    voice = core.RVC_VOICES[voice_id]
    core.set_rvc_voice(voice_id)

    # Přepni model na RVC serveru (pokud běží)
    try:
        r = requests.post(
            core.RVC_SERVER_URL + "/switch_model",
            json={
                "model": voice["model"],
                "index": voice["index"],
                "f0_up_key": voice["f0_up_key"],
            },
            timeout=60,
        )
        if r.status_code == 200 and r.json().get("ok"):
            print(f"[Server] RVC server přepnut na: {voice['name']}")
        else:
            print(f"[Server] RVC server switch chyba: {r.text}")
    except requests.exceptions.ConnectionError:
        print(f"[Server] RVC server neběží — model přepnut jen lokálně.")
    except Exception as e:
        print(f"[Server] RVC server switch chyba: {e}")

    return JSONResponse({"ok": True, "voice": voice_id, "name": voice["name"]})


@app.post("/rvc_preview/{voice_id}")
async def preview_rvc_voice(voice_id: str):
    """Generates a short TTS sample with the given RVC voice for preview."""
    from fastapi.responses import JSONResponse
    import base64

    if voice_id not in core.RVC_VOICES:
        return JSONResponse({"ok": False, "error": "Hlas nenalezen"}, status_code=404)

    loop = asyncio.get_event_loop()

    def generate_preview():
        # Save current RVC voice, switch temporarily
        original_voice = core.RVC_ACTIVE_VOICE
        original_rvc = core.rvc_enabled
        core.rvc_enabled = True
        core.set_rvc_voice(voice_id)

        # Switch RVC model on the server too
        voice = core.RVC_VOICES[voice_id]
        try:
            requests.post(
                core.RVC_SERVER_URL + "/switch_model",
                json={
                    "model": voice["model"],
                    "index": voice["index"],
                    "f0_up_key": voice["f0_up_key"],
                },
                timeout=30,
            )
        except Exception:
            pass

        # Generate a short sample
        preview_text = "Hello! This is how I sound. Pretty cute, right?"
        try:
            core.init_tts_client()
            audio_path = core.tts_generate(preview_text)
        except Exception as e:
            print(f"[RVC Preview] TTS chyba: {e}")
            # Restore original
            core.set_rvc_voice(original_voice)
            core.rvc_enabled = original_rvc
            return None

        # Restore original voice
        core.set_rvc_voice(original_voice)
        core.rvc_enabled = original_rvc
        # Restore original RVC model on server
        orig_voice = core.RVC_VOICES.get(original_voice)
        if orig_voice:
            try:
                requests.post(
                    core.RVC_SERVER_URL + "/switch_model",
                    json={
                        "model": orig_voice["model"],
                        "index": orig_voice["index"],
                        "f0_up_key": orig_voice["f0_up_key"],
                    },
                    timeout=30,
                )
            except Exception:
                pass

        return audio_path

    async with _processing_lock:
        audio_path = await loop.run_in_executor(None, generate_preview)

    if audio_path and os.path.isfile(audio_path):
        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")
        return JSONResponse({"ok": True, "audio": audio_b64})
    else:
        return JSONResponse({"ok": False, "error": "Preview generování selhalo"}, status_code=500)


@app.get("/system_prompt")
async def get_system_prompt():
    from fastapi.responses import JSONResponse
    return JSONResponse({"prompt": core.get_system_prompt()})


@app.post("/system_prompt")
async def set_system_prompt_endpoint(request: Request):
    from fastapi.responses import JSONResponse
    body = await request.json()
    new_prompt = body.get("prompt", "")
    core.set_system_prompt(new_prompt)
    return JSONResponse({"ok": True})


@app.get("/tts_speed")
async def get_tts_speed():
    from fastapi.responses import JSONResponse
    return JSONResponse({"speed": core.TTS_SPEED})


@app.post("/tts_speed")
async def set_tts_speed(request: Request):
    from fastapi.responses import JSONResponse
    body = await request.json()
    speed = body.get("speed", 1.0)
    # Clamp to reasonable range
    speed = max(0.5, min(2.0, float(speed)))
    core.TTS_SPEED = speed
    print(f"[Server] TTS speed změněna: {speed}")
    return JSONResponse({"ok": True, "speed": speed})


TTS_CACHE_DIR = os.path.join(os.path.dirname(__file__), "Generated_TTS")
os.makedirs(TTS_CACHE_DIR, exist_ok=True)
TTS_CACHE_MAX = 6

def _cleanup_tts_cache():
    """Keep only the newest TTS_CACHE_MAX files in the cache folder."""
    files = sorted(
        [os.path.join(TTS_CACHE_DIR, f) for f in os.listdir(TTS_CACHE_DIR) if f.endswith(".wav")],
        key=os.path.getmtime
    )
    while len(files) > TTS_CACHE_MAX:
        oldest = files.pop(0)
        try:
            os.remove(oldest)
            print(f"[TTS Cache] Odstraněn starý soubor: {os.path.basename(oldest)}")
        except Exception:
            pass

def _tts_cache_key(text: str, segment_index: int) -> str:
    """Deterministic cache filename from text content + segment index."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"tts_{h}_{segment_index}.wav"

def _tts_cache_lookup(text: str) -> list[str] | None:
    """Return list of cached segment paths if all exist, else None."""
    path0 = os.path.join(TTS_CACHE_DIR, _tts_cache_key(text, 0))
    if not os.path.isfile(path0):
        return None
    paths = [path0]
    idx = 1
    while True:
        p = os.path.join(TTS_CACHE_DIR, _tts_cache_key(text, idx))
        if not os.path.isfile(p):
            break
        paths.append(p)
        idx += 1
    return paths

@app.post("/tts_generate_single")
async def tts_generate_single(request: Request):
    """Generate TTS for a given text on demand. Returns base64 audio."""
    from fastapi.responses import JSONResponse
    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        return JSONResponse({"ok": False, "error": "No text"}, status_code=400)

    # Check content-hash cache first
    cached = _tts_cache_lookup(text)
    if cached:
        audio_data = []
        for seg_path in cached:
            with open(seg_path, "rb") as f:
                audio_data.append(base64.b64encode(f.read()).decode("utf-8"))
            os.utime(seg_path, None)  # touch for LRU
        print(f"[TTS] Cache hit: {len(cached)} segments")
        return JSONResponse({"ok": True, "segments": audio_data})

    loop = asyncio.get_event_loop()
    async with _processing_lock:
        try:
            rvc_was = core.rvc_enabled
            core.rvc_enabled = body.get("rvc_enabled", True)

            def do_tts():
                core.unload_lm_model(core.MODEL_ID)
                core.clear_local_gpu_memory()
                time.sleep(0.5)
                core.init_tts_client()
                # Generate all segments into a queue, collect them
                tts_queue = _queue_mod.Queue()
                core.tts_generate_streaming(text, tts_queue)
                core.clear_local_gpu_memory()
                time.sleep(0.5)
                segments = []
                while True:
                    seg = tts_queue.get()
                    if seg is None:
                        break
                    if os.path.isfile(seg):
                        segments.append(seg)
                return segments

            segments = await loop.run_in_executor(None, do_tts)
            core.rvc_enabled = rvc_was

            # Reload LM model
            await loop.run_in_executor(None, load_lm_model, core.MODEL_ID)

            if not segments:
                return JSONResponse({"ok": False, "error": "No audio generated"}, status_code=500)

            # Copy segments to cache folder and build response
            audio_data = []
            for i, seg_path in enumerate(segments):
                cache_name = _tts_cache_key(text, i)
                cache_path = os.path.join(TTS_CACHE_DIR, cache_name)
                shutil.copy2(seg_path, cache_path)
                with open(seg_path, "rb") as f:
                    audio_data.append(base64.b64encode(f.read()).decode("utf-8"))

            _cleanup_tts_cache()
            print(f"[TTS] On-demand: {len(segments)} segmentů vygenerováno")
            return JSONResponse({"ok": True, "segments": audio_data})

        except Exception as e:
            print(f"[TTS] On-demand chyba: {e}")
            # Try to reload LM model even on error
            try:
                await loop.run_in_executor(None, load_lm_model, core.MODEL_ID)
            except Exception:
                pass
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.post("/set_model/{model_id:path}")
async def set_model(model_id: str):
    from fastapi.responses import JSONResponse
    loop = asyncio.get_event_loop()
    old_id = core.MODEL_ID
    print(f"[Server] Přepínám model: {old_id} → {model_id}")
    # Počkej až doběhne případné TTS/image gen před přepnutím modelu
    async with _processing_lock:
        await loop.run_in_executor(None, unload_all_lm_models)
        core.MODEL_ID = model_id
        core.CHAT_ENDPOINT = core.LMSTUDIO_URL + "/v1/chat/completions"
        await loop.run_in_executor(None, load_lm_model, model_id)
    core.force_streaming = False  # reset při přepnutí modelu
    print(f"[Server] Model přepnut na: {model_id}")
    return JSONResponse({"ok": True, "model": model_id})


@app.get("/reasoning")
async def get_reasoning():
    from fastapi.responses import JSONResponse
    return JSONResponse({"enabled": core.enable_reasoning})

@app.post("/reasoning/{enabled}")
async def set_reasoning(enabled: bool):
    from fastapi.responses import JSONResponse
    core.enable_reasoning = enabled
    print(f"[Server] enable_reasoning → {enabled}")
    return JSONResponse({"ok": True, "enabled": enabled})


@app.get("/force_streaming")
async def get_force_streaming():
    from fastapi.responses import JSONResponse
    return JSONResponse({"enabled": core.force_streaming})

@app.post("/force_streaming/{enabled}")
async def set_force_streaming(enabled: bool):
    from fastapi.responses import JSONResponse
    core.force_streaming = enabled
    print(f"[Server] force_streaming → {enabled}")
    return JSONResponse({"ok": True, "enabled": enabled})


# ---------------------------------------------------------------------------
# Avatar idle animation
# ---------------------------------------------------------------------------

@app.get("/avatar/idle")
async def get_avatar_idle():
    from fastapi.responses import JSONResponse
    try:
        import vseeface_osc
        return JSONResponse({"running": vseeface_osc.is_idle_running()})
    except Exception:
        return JSONResponse({"running": False, "error": "vseeface_osc unavailable"})

@app.post("/avatar/idle/{enabled}")
async def set_avatar_idle(enabled: bool):
    from fastapi.responses import JSONResponse
    try:
        import vseeface_osc
        if enabled:
            vseeface_osc.start_idle()
        else:
            vseeface_osc.stop_idle()
        return JSONResponse({"ok": True, "running": vseeface_osc.is_idle_running()})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


# ---------------------------------------------------------------------------
# User System API
# ---------------------------------------------------------------------------

@app.get("/users")
async def get_users():
    """Vrátí seznam všech uživatelů."""
    from fastapi.responses import JSONResponse
    return JSONResponse(user_sys.list_users())


@app.post("/users/create")
async def create_user(request: Request):
    """Vytvoří nového uživatele."""
    from fastapi.responses import JSONResponse
    body = await request.json()
    username = body.get("username", "").strip().lower().replace(" ", "_")
    display_name = body.get("display_name", "").strip()
    role = body.get("role", "user")
    if not username:
        return JSONResponse({"ok": False, "error": "Username je povinné"}, status_code=400)
    if user_sys.user_exists(username):
        return JSONResponse({"ok": False, "error": f"Uživatel '{username}' už existuje"}, status_code=409)
    try:
        user = user_sys.create_user(username, display_name or username, role)
        return JSONResponse({"ok": True, "user": user})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


@app.get("/users/{username}")
async def get_user(username: str):
    """Vrátí data uživatele včetně pinned facts."""
    from fastapi.responses import JSONResponse
    user = user_sys.get_user(username)
    if user is None:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    return JSONResponse({"ok": True, "user": user})


@app.post("/users/{username}/update")
async def update_user(username: str, request: Request):
    """Aktualizuje display_name a/nebo roli uživatele."""
    from fastapi.responses import JSONResponse
    body = await request.json()
    user = user_sys.update_user(
        username,
        display_name=body.get("display_name"),
        role=body.get("role"),
    )
    if user is None:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    return JSONResponse({"ok": True, "user": user})


@app.delete("/users/{username}")
async def delete_user(username: str):
    """Smaže uživatele."""
    from fastapi.responses import JSONResponse
    ok = user_sys.delete_user(username)
    if not ok:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    # Pokud je smazaný uživatel aktivní, odhlásíme ho
    if core.get_active_user() == username:
        core.set_active_user(None)
    return JSONResponse({"ok": True})


@app.post("/users/{username}/login")
async def login_user(username: str):
    """Přihlásí uživatele — nastaví aktivního uživatele pro kontext."""
    from fastapi.responses import JSONResponse
    user = user_sys.get_user(username)
    if user is None:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    core.set_active_user(username)
    return JSONResponse({"ok": True, "user": user})


@app.post("/users/logout")
async def logout_user():
    """Odhlásí aktuálního uživatele."""
    from fastapi.responses import JSONResponse
    core.set_active_user(None)
    return JSONResponse({"ok": True})


@app.get("/users/{username}/facts")
async def get_user_facts(username: str):
    """Vrátí pinned facts uživatele."""
    from fastapi.responses import JSONResponse
    facts = user_sys.get_facts(username)
    return JSONResponse({"ok": True, "facts": facts})


@app.post("/users/{username}/facts")
async def set_user_facts(username: str, request: Request):
    """Nahradí celý seznam faktů (hromadná editace)."""
    from fastapi.responses import JSONResponse
    body = await request.json()
    facts = body.get("facts", [])
    if not isinstance(facts, list):
        return JSONResponse({"ok": False, "error": "facts musí být seznam"}, status_code=400)
    ok = user_sys.set_facts(username, facts)
    if not ok:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    return JSONResponse({"ok": True, "fact_count": len(user_sys.get_facts(username))})


@app.post("/users/{username}/facts/add")
async def add_user_fact(username: str, request: Request):
    """Přidá jeden fakt."""
    from fastapi.responses import JSONResponse
    body = await request.json()
    fact = body.get("fact", "").strip()
    if not fact:
        return JSONResponse({"ok": False, "error": "Fakt nesmí být prázdný"}, status_code=400)
    ok = user_sys.add_fact(username, fact)
    if not ok:
        return JSONResponse({"ok": False, "error": "Uživatel nenalezen"}, status_code=404)
    return JSONResponse({"ok": True, "facts": user_sys.get_facts(username)})


@app.delete("/users/{username}/facts/{index}")
async def delete_user_fact(username: str, index: int):
    """Smaže fakt podle indexu."""
    from fastapi.responses import JSONResponse
    ok = user_sys.remove_fact(username, index)
    if not ok:
        return JSONResponse({"ok": False, "error": "Fakt nenalezen"}, status_code=404)
    return JSONResponse({"ok": True, "facts": user_sys.get_facts(username)})


@app.get("/active_user")
async def get_active_user():
    """Vrátí aktuálně přihlášeného uživatele."""
    from fastapi.responses import JSONResponse
    username = core.get_active_user()
    if username:
        user = user_sys.get_user(username)
        return JSONResponse({"ok": True, "user": user})
    return JSONResponse({"ok": True, "user": None})


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------
@app.websocket("/ws/stt")
async def stt_endpoint(websocket: WebSocket):
    """
    STT endpoint — přeposílá PCM audio do stt_worker.py přes TCP,
    přijímá transkript a posílá ho zpět klientovi přes WebSocket.

    server → klient: {"type": "ready"}
    klient → server: binární PCM Int16 chunky (16kHz, mono) průběžně
    klient → server: {"type": "stop"}
    server → klient: {"type": "transcript", "text": "..."}
    """
    await websocket.accept()
    print(f"[STT] Klient připojen: {websocket.client}")

    loop = asyncio.get_event_loop()

    # Připoj se k stt_worker
    worker_sock = await loop.run_in_executor(None, _stt_connect)
    if worker_sock is None:
        await websocket.send_text(json.dumps({
            "type": "error",
            "text": "STT worker není spuštěn. Spusť stt_worker.py."
        }))
        await websocket.close()
        return

    # Přečti "ready\n" od workeru
    def read_ready():
        buf = b""
        while b"\n" not in buf:
            chunk = worker_sock.recv(256)
            if not chunk:
                return None
            buf += chunk
        line = buf.split(b"\n")[0].decode().strip()
        return line

    first = await loop.run_in_executor(None, read_ready)
    if first != "ready":
        await websocket.send_text(json.dumps({"type": "error", "text": f"Worker odpověděl: {first}"}))
        worker_sock.close()
        await websocket.close()
        return

    await websocket.send_text(json.dumps({"type": "ready"}))
    print("[STT] Worker připraven, streamuji audio…")

    transcript_q: _queue.SimpleQueue = _queue.SimpleQueue()

    def listen_worker():
        """Čte transkripty z workeru v samostatném threadu."""
        buf = b""
        try:
            while True:
                data = worker_sock.recv(4096)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.decode("utf-8", errors="replace").strip()
                    if line.startswith("transcript:"):
                        transcript_q.put(line[len("transcript:"):])
                    elif line.startswith("error:"):
                        transcript_q.put(f"\x00{line[6:]}")  # \x00 prefix = chyba
        except Exception as e:
            print(f"[STT] listen_worker chyba: {e}")
        finally:
            transcript_q.put(None)

    listener_thread = threading.Thread(target=listen_worker, daemon=True)
    listener_thread.start()

    async def forward_transcripts():
        while True:
            item = await loop.run_in_executor(None, transcript_q.get)
            if item is None:
                break
            if item.startswith("\x00"):
                await websocket.send_text(json.dumps({"type": "error", "text": item[1:]}))
            else:
                print(f"[STT] Transkript: {item}")
                await websocket.send_text(json.dumps({"type": "transcript", "text": item}))
                # Zavři WS aby browser věděl že je hotovo
                await websocket.close()

    fwd_task = asyncio.create_task(forward_transcripts())

    try:
        while True:
            msg = await websocket.receive()

            if "bytes" in msg and msg["bytes"]:
                # Přepošli PCM jako hex řádek workeru
                hex_data = msg["bytes"].hex()
                await loop.run_in_executor(None, lambda h=hex_data: worker_sock.sendall(f"audio:{h}\n".encode()))

            elif "text" in msg and msg["text"]:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    continue
                if data.get("type") == "stop":
                    print("[STT] Stop — posílám workeru.")
                    await loop.run_in_executor(None, lambda: worker_sock.sendall(b"stop\n"))
                    # Počkej na transkript (max 15s)
                    try:
                        await asyncio.wait_for(fwd_task, timeout=15)
                    except asyncio.TimeoutError:
                        print("[STT] Timeout čekání na transkript.")
                    break

    except asyncio.TimeoutError:
        print("[STT] Timeout.")
    except WebSocketDisconnect:
        print(f"[STT] Klient odpojen: {websocket.client}")
    except Exception as e:
        print(f"[STT] Chyba: {e}")
    finally:
        try: worker_sock.close()
        except: pass
        fwd_task.cancel()
        print("[STT] Session ukončena.")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(f"[Server] Klient připojen: {websocket.client}")

    try:
        while True:
            # Přijmeme zprávu od klienta
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "text")
            user_input = msg.get("text", "").strip()

            # Handle edit: truncate history, then process as new message
            if msg_type == "edit":
                edit_index = msg.get("index", None)
                if edit_index is not None:
                    core.edit_history(edit_index)
                    print(f"[Server] Edit: truncated history to index {edit_index}")
                if not user_input:
                    continue

            # Handle AI message edit: update text in history, no re-generation
            elif msg_type == "edit_ai":
                edit_index = msg.get("index", None)
                new_text = msg.get("text", "").strip()
                if edit_index is not None and new_text:
                    core.edit_assistant_message(edit_index, new_text)
                    print(f"[Server] AI message at index {edit_index} edited.")
                    await websocket.send_text(json.dumps({
                        "type": "edit_ai_done",
                        "index": edit_index,
                        "text": new_text,
                    }))
                continue

            # Handle regenerate: pop last assistant+user, re-use user prompt
            elif msg_type == "regenerate":
                user_input = core.pop_last_assistant()
                if not user_input:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "text": "Nelze regenerovat — žádná zpráva v historii."
                    }))
                    continue
                print(f"[Server] Regenerate: re-sending '{user_input[:60]}'")

            elif not user_input:
                continue

            async with _processing_lock:
                # 1. Pošleme status "přemýšlím"
                await websocket.send_text(json.dumps({
                    "type": "status",
                    "text": "thinking"
                }))

                loop = asyncio.get_event_loop()
                image_b64 = msg.get("image_b64", None)
                image_mime = msg.get("image_mime", "image/jpeg")
                tts_enabled = msg.get("tts_enabled", True)
                rvc_enabled = msg.get("rvc_enabled", True)
                image_gen_enabled = msg.get("image_gen_enabled", True)

                # 2. Streaming LLM odpověď
                delta_queue = _queue_mod.Queue()
                stop_event = asyncio.Event()
                core._stop_generation.clear()
                try:
                    stream_future = loop.run_in_executor(
                        None,
                        lambda: core.ask_lm_studio_stream(
                            user_input, image_b64, image_mime, delta_queue=delta_queue
                        )
                    )

                    # Drain deltas from queue and forward to WebSocket
                    async def _drain():
                        _delta_count = 0
                        while True:
                            try:
                                delta = await loop.run_in_executor(
                                    None, lambda: delta_queue.get(timeout=0.05)
                                )
                                if delta is None:
                                    print(f"[Server] Stream done — {_delta_count} deltas sent to client")
                                    return
                                _delta_count += 1
                                await websocket.send_text(json.dumps({
                                    "type": "text_delta", "delta": delta,
                                }))
                                await asyncio.sleep(0)
                            except _queue_mod.Empty:
                                if stop_event.is_set():
                                    return

                    # Listen for a stop message from the client concurrently
                    async def _watch_stop():
                        while not stop_event.is_set():
                            try:
                                raw = await asyncio.wait_for(
                                    websocket.receive_text(), timeout=0.2
                                )
                                data = json.loads(raw)
                                if data.get("type") == "stop":
                                    stop_event.set()
                                    core._stop_generation.set()
                                    return
                            except asyncio.TimeoutError:
                                continue  # no message yet — keep polling
                            except Exception:
                                return  # WebSocket closed or other error

                    drain_task = asyncio.create_task(_drain())
                    watch_task = asyncio.create_task(_watch_stop())
                    await asyncio.wait(
                        [drain_task, watch_task],
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in (drain_task, watch_task):
                        t.cancel()
                        try:
                            await t
                        except asyncio.CancelledError:
                            pass

                    answer, tokens = await stream_future
                    was_stopped = stop_event.is_set()

                except requests.exceptions.ReadTimeout:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "text": "⏱️ LM Studio timeout — tool calling trval příliš dlouho. Zkus jednodušší dotaz nebo restart modelu."
                    }))
                    await websocket.send_text(json.dumps({"type": "status", "text": "idle"}))
                    continue
                except requests.exceptions.ConnectionError:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "text": "🔌 Nelze se připojit k LM Studio. Je server spuštěný?"
                    }))
                    await websocket.send_text(json.dumps({"type": "status", "text": "idle"}))
                    continue
                except Exception as e:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "text": f"⚠️ Chyba LLM: {str(e)}"
                    }))
                    await websocket.send_text(json.dumps({"type": "status", "text": "idle"}))
                    continue

                # 3. Process [calc:] tags
                processed_answer = core.process_calc_tags(answer)
                if processed_answer != answer:
                    # Update conversation history with processed version
                    if core.conversation_history and core.conversation_history[-1]["role"] == "assistant":
                        core.conversation_history[-1]["content"] = processed_answer
                    answer = processed_answer

                # 4. Extrahuj [image:...] tag z odpovědi
                clean_answer, img_prompt = core.extract_image_prompt(answer)

                # 4b. Send expression to VSeeFace via OSC
                try:
                    import vseeface_osc
                    _emo = vseeface_osc.extract_emotion(clean_answer)
                    if _emo:
                        vseeface_osc.send_emotion(_emo)
                except Exception:
                    pass

                # 5. Pošleme finální textovou odpověď (klient nahradí streaming obsah)
                await websocket.send_text(json.dumps({
                    "type": "text",
                    "text": clean_answer,
                    "tokens": tokens,
                    "total_tokens": core.total_context_tokens,
                }))

                # 5b. Ulož chat ihned po odpovědi
                try:
                    core.chat_save()
                except Exception as e:
                    print(f"[Chat] Chyba ukládání chatu: {e}")

                # 5c. Zjisti jestli je potřeba generovat titulek (ale odlož až po TTS/image gen)
                ai_turn_count = sum(1 for m in core.conversation_history if m["role"] == "assistant")
                should_generate_title = ai_turn_count in (1, 3)

                # 6–9 wrapped in try/finally to GUARANTEE idle is sent
                class _Stopped(Exception): pass
                try:
                    if was_stopped:
                        print("[Server] Generování zastaveno uživatelem — přeskočeno TTS/image/title.")
                        raise _Stopped
                    # 6. Segmented TTS streaming
                    if not tts_enabled:
                        print("[TTS] Přeskočeno (klient vypnul TTS).")
                    else:
                        await websocket.send_text(json.dumps({
                            "type": "status",
                            "text": "generating_tts"
                        }))

                        def setup_tts():
                            core.rvc_enabled = rvc_enabled
                            core.unload_lm_model(core.MODEL_ID)
                            core.clear_local_gpu_memory()
                            time.sleep(1)
                            core.init_tts_client()

                        await loop.run_in_executor(None, setup_tts)

                        # Stream TTS segments
                        tts_queue = _queue_mod.Queue()

                        def run_tts_streaming():
                            core.tts_generate_streaming(clean_answer, tts_queue)
                            core.clear_local_gpu_memory()
                            time.sleep(0.5)

                        tts_future = loop.run_in_executor(None, run_tts_streaming)

                        segment_idx = 0
                        while True:
                            seg_path = await loop.run_in_executor(None, tts_queue.get)
                            if seg_path is None:
                                break
                            if os.path.isfile(seg_path):
                                with open(seg_path, "rb") as f:
                                    audio_b64 = base64.b64encode(f.read()).decode("utf-8")
                                # Cache to Generated_TTS
                                cache_name = _tts_cache_key(clean_answer, segment_idx)
                                shutil.copy2(seg_path, os.path.join(TTS_CACHE_DIR, cache_name))
                                _cleanup_tts_cache()
                                await websocket.send_text(json.dumps({
                                    "type": "audio",
                                    "data": audio_b64,
                                    "format": "wav",
                                    "segment": segment_idx,
                                }))
                                segment_idx += 1

                        await tts_future

                        if not img_prompt:
                            try:
                                await loop.run_in_executor(None, lambda: core.load_lm_model(core.MODEL_ID))
                            except Exception as e:
                                print(f"[Server] load_lm_model po TTS selhalo: {e}")

                    # 7. Generuj obrázek pokud AI požádal (a generování není vypnuto)
                    if img_prompt and not image_gen_enabled:
                        print("[ImageGen] Přeskočeno (klient vypnul generování obrázků).")
                        if tts_enabled:
                            try:
                                await loop.run_in_executor(None, lambda: core.load_lm_model(core.MODEL_ID))
                            except Exception as e:
                                print(f"[Server] load_lm_model po img skip selhalo: {e}")
                    elif img_prompt:
                        await websocket.send_text(json.dumps({
                            "type": "status",
                            "text": "generating_image"
                        }))

                        def generate_image():
                            if not tts_enabled:
                                core.unload_lm_model(core.MODEL_ID)
                                core.clear_local_gpu_memory()
                                time.sleep(0.5)
                            else:
                                core.clear_local_gpu_memory()
                            print(f"[ComfyUI] Generuji obrázek: {img_prompt}")
                            return core.comfy_generate(img_prompt)

                        img_path = await loop.run_in_executor(None, generate_image)

                        # Send image to client immediately, reload model after
                        if img_path and os.path.isfile(img_path):
                            with open(img_path, "rb") as f:
                                img_bytes = f.read()
                            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                            await websocket.send_text(json.dumps({
                                "type": "image",
                                "data": img_b64,
                                "prompt": img_prompt,
                            }))
                            try:
                                core.chat_images.append({
                                    "prompt": img_prompt,
                                    "data": img_b64,
                                    "msg_index": len(core.conversation_history) - 1,
                                })
                                core.chat_save()
                            except Exception as e:
                                print(f"[Chat] Chyba ukládání obrázku: {e}")
                        else:
                            await websocket.send_text(json.dumps({
                                "type": "error",
                                "text": "Generování obrázku selhalo."
                            }))

                        # Reload LM model after image was already sent
                        try:
                            await loop.run_in_executor(None, lambda: core.load_lm_model(core.MODEL_ID))
                        except Exception as e:
                            print(f"[Server] load_lm_model po image gen selhalo: {e}")

                    # 8. Generuj titulek (až po TTS/image gen, aby neloadoval model během TTS)
                    if should_generate_title:
                        try:
                            title = await loop.run_in_executor(None, core.generate_chat_title)
                            if title:
                                core.chat_save(force_title=title)
                                await websocket.send_text(json.dumps({
                                    "type": "chat_title",
                                    "title": title,
                                }))
                                print(f"[Chat] Titulek odeslán klientovi: {title}")
                        except Exception as e:
                            print(f"[Chat] Chyba generování titulku: {e}")

                except _Stopped:
                    pass  # skipped TTS/image/title — finally still sends idle

                finally:
                    # 9. Hotovo — VŽDY odešli idle, i pokud něco výše spadlo
                    try:
                        await websocket.send_text(json.dumps({
                            "type": "status",
                            "text": "idle"
                        }))
                    except Exception:
                        pass

    except WebSocketDisconnect:
        print(f"[Server] Klient odpojen: {websocket.client}")
    except Exception as e:
        print(f"[Server] Chyba: {e}")
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "text": str(e)
            }))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Spuštění
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Zjisti IP adresu na WLAN
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "localhost"

    import os as _os
    ssl_keyfile  = "key.pem"  if _os.path.isfile("key.pem")  else None
    ssl_certfile = "cert.pem" if _os.path.isfile("cert.pem") else None
    scheme = "https" if ssl_keyfile and ssl_certfile else "http"

    print("=" * 50)
    print("AI Waifu — WebSocket Server")
    print("=" * 50)
    print(f"Lokální přístup:  {scheme}://localhost:{SERVER_PORT}")
    print(f"WLAN přístup:     {scheme}://{local_ip}:{SERVER_PORT}")
    print(f"Na telefonu otevři: {scheme}://{local_ip}:{SERVER_PORT}")
    print("=" * 50)
    if ssl_keyfile:
        print("[Server] SSL certifikát nalezen — spouštím HTTPS")
    else:
        print("[Server] SSL certifikát nenalezen — spouštím HTTP")

    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="warning",
                ssl_keyfile=ssl_keyfile, ssl_certfile=ssl_certfile)