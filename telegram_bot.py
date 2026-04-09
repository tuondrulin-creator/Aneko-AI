"""
telegram_bot.py — Telegram integrace pro Aneko AI

Spouští se automaticky ze server.py pokud je TELEGRAM_ENABLED = True.
Aneko může psát zprávy a posílat obrázky přes Telegram.

Příkazy:
  /start  — uvítací zpráva
  /forget — vymaže Telegram konverzační historii
  /help   — seznam příkazů

Instalace: pip install python-telegram-bot
"""

import asyncio
import base64
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from telegram import Update
    from telegram.ext import (
        Application,
        CommandHandler,
        MessageHandler,
        ContextTypes,
        filters,
    )
    TELEGRAM_LIB_AVAILABLE = True
except ImportError:
    TELEGRAM_LIB_AVAILABLE = False

import AI_Waifu_main as core

# ---------------------------------------------------------------------------
# Telegram konverzační historie — oddělená od WebSocket klienta
# ---------------------------------------------------------------------------
telegram_history = []
_tg_lock = threading.Lock()

MAX_TELEGRAM_HISTORY = 40  # max zpráv v Telegram historii


def tg_ask(user_message: str) -> tuple[str, str | None]:
    """
    Pošle zprávu do LM a vrátí (clean_text, img_prompt | None).
    Používá vlastní telegram_history oddělenou od WebSocket klienta.
    Volá LM přímo přes requests aby neovlivňovalo globální conversation_history.
    """
    global telegram_history
    import requests as _requests

    with _tg_lock:
        # Přidej uživatelskou zprávu do Telegram historie
        telegram_history.append({"role": "user", "content": user_message})

        # Sestav system prompt
        image_instruction = (
            "\n\nWhen describing a scene, your appearance, or when the user asks to see something — "
            "you can generate an image by adding [image: detailed english keywords, style] in your response. "
            "Only ONE [image:] tag per message. Do NOT put [image:] inside <think> blocks. "
            "Example: [image: anime foxgirl, brown fox ears, red hoodie, anime style]"
        )
        system_content = (core.SYSTEM_PROMPT or "") + image_instruction

        # Sestav messages
        messages = [{"role": "system", "content": system_content}] + list(telegram_history)

        # Volej LM přímo přes REST
        payload = {
            "model": core.MODEL_ID,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": core.MAX_TOKENS,
        }
        try:
            r = _requests.post(core.CHAT_ENDPOINT, json=payload, headers=core.lm_headers(), timeout=120)
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[Telegram] LM chyba: {e}")
            answer = "Omlouvám se, nastala chyba při generování odpovědi."

        # Extrahuj image prompt (ignoruj think bloky)
        clean_answer, img_prompt = core.extract_image_prompt(answer)

        # Odstraň think blok z textu pro uživatele
        clean_answer = core.strip_thinking(clean_answer).strip()

        # Přidej odpověď do Telegram historie
        telegram_history.append({"role": "assistant", "content": answer})

        # Ořízni historii pokud je moc dlouhá
        if len(telegram_history) > MAX_TELEGRAM_HISTORY:
            telegram_history = telegram_history[-MAX_TELEGRAM_HISTORY:]

    return clean_answer, img_prompt


def tg_forget():
    """Vymaže Telegram konverzační historii."""
    global telegram_history
    with _tg_lock:
        telegram_history = []


# ---------------------------------------------------------------------------
# Telegram handlery
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Ahoj! Jsem Aneko 🦊\n"
        "Můžeš mi psát cokoliv.\n\n"
        "Příkazy:\n"
        "/status — stav systému + rychlé akce\n"
        "/forget — vymaž mou paměť\n"
        "/model — přepni AI model\n"
        "/help — nápověda"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Příkazy:\n"
        "/status — stav systému (model, TTS, image gen) + rychlé akce\n"
        "/forget — vymaže konverzační historii\n"
        "/model — zobraz a přepni AI model\n"
        "/start — uvítání\n"
        "/help — tato nápověda\n\n"
        "Piš mi normálně a odpovím. Pokud popis situace naznačuje obrázek, pošlu ti ho."
    )


def _get_available_models() -> list[str]:
    """Načte seznam dostupných modelů z LM Studio."""
    try:
        import requests
        r = requests.get(core.LMSTUDIO_URL + "/v1/models", headers=core.lm_headers(), timeout=5)
        r.raise_for_status()
        # LM Studio vrátí načtené modely — ale my chceme všechny dostupné
        # Zkusíme endpoint pro všechny modely
        data = r.json().get("data", [])
        return [m["id"] for m in data]
    except Exception as e:
        print(f"[Telegram] Chyba načítání modelů: {e}")
        return []


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Zobrazí aktuální model a tlačítka pro přepnutí."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    current = core.MODEL_ID
    models = _get_available_models()

    if not models:
        await update.message.reply_text(
            f"Aktuální model: `{current}`\n\n"
            "Nelze načíst seznam modelů z LM Studio.",
            parse_mode="Markdown"
        )
        return

    # Sestav inline klávesnici — každý model jako tlačítko
    keyboard = []
    for m in models:
        label = f"✅ {m}" if m == current else m
        # Zkrať label pokud je moc dlouhý (Telegram limit 64 znaků na callback data)
        callback = f"model:{m[:50]}" if len(m) > 50 else f"model:{m}"
        keyboard.append([InlineKeyboardButton(label, callback_data=callback)])

    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(
        f"Aktuální model: `{current}`\n\nVyber model:",
        reply_markup=reply_markup,
        parse_mode="Markdown"
    )


async def callback_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler pro výběr modelu přes inline tlačítko."""
    from telegram import InlineKeyboardMarkup
    query = update.callback_query
    await query.answer()

    if not query.data.startswith("model:"):
        return

    new_model = query.data[6:]  # odstraň "model:" prefix

    if new_model == core.MODEL_ID:
        await query.edit_message_text(f"Model `{new_model}` je již aktivní.", parse_mode="Markdown")
        return

    await query.edit_message_text(f"Přepínám na model `{new_model}`...", parse_mode="Markdown")

    # Přepni model v threadu
    loop = asyncio.get_event_loop()

    def switch():
        from AI_Waifu_main import unload_all_lm_models, load_lm_model
        import AI_Waifu_main as core_ref
        unload_all_lm_models()
        core_ref.MODEL_ID = new_model
        core_ref.CHAT_ENDPOINT = core_ref.LMSTUDIO_URL + "/v1/chat/completions"
        load_lm_model(new_model)

    await loop.run_in_executor(None, switch)
    await query.edit_message_text(f"✅ Model přepnut na `{new_model}`.", parse_mode="Markdown")


async def cmd_forget(update: Update, context: ContextTypes.DEFAULT_TYPE):
    tg_forget()
    await update.message.reply_text("Paměť vymazána. Začínáme znovu! 🦊")


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Zobrazí stav systému — model, historie, dostupné funkce."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    model = core.MODEL_ID
    msg_count = len(telegram_history)
    vision = "✅" if core.is_vision_model() else "❌"
    tts = "✅" if core.KOKORO_AVAILABLE else "❌" if hasattr(core, "KOKORO_AVAILABLE") else "?"

    # Check if ComfyUI is reachable
    comfy_status = "❌"
    try:
        import requests as _req
        r = _req.get(core.COMFYUI_URL + "/system_stats", timeout=3)
        if r.status_code == 200:
            comfy_status = "✅"
    except Exception:
        pass

    status_text = (
        f"📊 *Stav Aneko*\n\n"
        f"🤖 Model: `{model}`\n"
        f"💬 Zpráv v historii: {msg_count}/{MAX_TELEGRAM_HISTORY}\n"
        f"👁 Vision: {vision}\n"
        f"🔊 TTS: {tts}\n"
        f"🎨 Image Gen (ComfyUI): {comfy_status}\n"
    )

    # Quick action buttons
    keyboard = [
        [
            InlineKeyboardButton("🗑 Vymazat historii", callback_data="action:forget"),
            InlineKeyboardButton("🔄 Změnit model", callback_data="action:model"),
        ],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(status_text, parse_mode="Markdown", reply_markup=reply_markup)


async def callback_action(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler pro akční inline tlačítka ze /status."""
    query = update.callback_query
    await query.answer()

    if not query.data.startswith("action:"):
        return

    action = query.data[7:]  # strip "action:" prefix

    if action == "forget":
        tg_forget()
        await query.edit_message_text("🗑 Paměť vymazána. Začínáme znovu! 🦊")
    elif action == "model":
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        current = core.MODEL_ID
        models = _get_available_models()
        if not models:
            await query.edit_message_text(f"Model: `{current}`\nNelze načíst modely.", parse_mode="Markdown")
            return
        keyboard = []
        for m in models:
            label = f"✅ {m}" if m == current else m
            callback = f"model:{m[:50]}" if len(m) > 50 else f"model:{m}"
            keyboard.append([InlineKeyboardButton(label, callback_data=callback)])
        reply_markup = InlineKeyboardMarkup(keyboard)
        await query.edit_message_text(
            f"Aktuální model: `{current}`\n\nVyber model:",
            reply_markup=reply_markup,
            parse_mode="Markdown"
        )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler pro přijaté fotky — pošle obrázek do LM jako vision input."""
    import base64 as _base64
    import traceback
    print("[Telegram] handle_photo zavolán")

    try:
        # Stáhni fotku — buď jako photo nebo jako document
        if update.message.photo:
            photo = update.message.photo[-1]
            print(f"[Telegram] Fotka (photo): file_id={photo.file_id}, size={photo.file_size}")
            file = await context.bot.get_file(photo.file_id)
        elif update.message.document:
            doc = update.message.document
            print(f"[Telegram] Fotka (document): file_id={doc.file_id}, mime={doc.mime_type}")
            file = await context.bot.get_file(doc.file_id)
        else:
            print("[Telegram] handle_photo: žádná fotka nenalezena")
            return

        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action="typing"
        )

        # Stáhni jako bytes
        import io
        buf = io.BytesIO()
        await file.download_to_memory(buf)
        image_bytes = buf.getvalue()
        print(f"[Telegram] Fotka stažena: {len(image_bytes)} bytes")
        image_b64 = _base64.b64encode(image_bytes).decode("utf-8")

        # Caption jako text zprávy, nebo výchozí text
        caption = update.message.caption or "What do you see in this image?"
        print(f"[Telegram] Caption: {caption}")

        loop = asyncio.get_event_loop()
        print("[Telegram] Volám tg_ask_with_image...")
        clean_answer, img_prompt = await loop.run_in_executor(
            None, tg_ask_with_image, caption, image_b64, "image/jpeg"
        )
        print(f"[Telegram] Odpověď: {repr(clean_answer[:80])}")

        if clean_answer:
            if len(clean_answer) > 4096:
                clean_answer = clean_answer[:4093] + "..."
            await update.message.reply_text(clean_answer)
    except Exception as e:
        print(f"[Telegram] handle_photo chyba: {e}")
        traceback.print_exc()
        await update.message.reply_text("Nastala chyba při zpracování obrázku.")


def tg_ask_with_image(user_message: str, image_b64: str, image_mime: str = "image/jpeg") -> tuple[str, str | None]:
    """Jako tg_ask ale s obrázkem — vyžaduje vision model."""
    global telegram_history
    import requests as _requests

    with _tg_lock:
        # Sestav user zprávu s obrázkem
        user_content = [
            {"type": "text", "text": user_message},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}}
        ]
        telegram_history.append({"role": "user", "content": user_content})

        image_instruction = (
            "\n\nYou can generate an image by adding [image: detailed english keywords, style] in your response. "
            "Only ONE [image:] tag per message."
        )
        system_content = (core.SYSTEM_PROMPT or "") + image_instruction
        messages = [{"role": "system", "content": system_content}] + list(telegram_history)

        payload = {
            "model": core.MODEL_ID,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": core.MAX_TOKENS,
        }
        try:
            r = _requests.post(core.CHAT_ENDPOINT, json=payload, headers=core.lm_headers(), timeout=120)
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[Telegram] LM chyba (vision): {e}")
            answer = "Omlouvám se, nastala chyba při zpracování obrázku."

        clean_answer, img_prompt = core.extract_image_prompt(answer)
        clean_answer = core.strip_thinking(clean_answer).strip()

        # Do historie ulož jen text (ne base64 — šetří paměť)
        telegram_history[-1] = {"role": "user", "content": f"[obrázek] {user_message}"}
        telegram_history.append({"role": "assistant", "content": answer})

        if len(telegram_history) > MAX_TELEGRAM_HISTORY:
            telegram_history = telegram_history[-MAX_TELEGRAM_HISTORY:]

    return clean_answer, img_prompt


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    if not user_text:
        return

    # Ukaž "píše..." indikátor
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action="typing"
    )

    # Volej LM v threadu aby neblokovalo event loop
    loop = asyncio.get_event_loop()
    clean_answer, img_prompt = await loop.run_in_executor(None, tg_ask, user_text)

    # Pošli textovou odpověď
    if clean_answer:
        # Telegram má limit 4096 znaků na zprávu
        if len(clean_answer) > 4096:
            clean_answer = clean_answer[:4093] + "..."
        await update.message.reply_text(clean_answer)

    print(f"[Telegram] Odpověď: {repr(clean_answer[:80])} | img_prompt: {repr(img_prompt)}")

    # Generuj a pošli obrázek pokud AI požádala
    if img_prompt:
        print(f"[Telegram] Generuji obrázek: {img_prompt}")
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action="upload_photo"
        )
        try:
            # Přidej NSFW safe keywords pro Telegram
            TELEGRAM_SAFE_SUFFIX = ", safe for work, fully clothed, family friendly, no nudity, no explicit content"
            safe_prompt = img_prompt + TELEGRAM_SAFE_SUFFIX
            img_path = await loop.run_in_executor(None, core.comfy_generate, safe_prompt)
            print(f"[Telegram] Obrázek vygenerován: {img_path}")
            if img_path and os.path.isfile(img_path):
                with open(img_path, "rb") as f:
                    await update.message.reply_photo(photo=f, caption=f"_{img_prompt}_")
                print(f"[Telegram] Obrázek odeslán.")
            else:
                print(f"[Telegram] Obrázek neexistuje: {img_path}")
                await update.message.reply_text("Nepodařilo se vygenerovat obrázek.")
        except Exception as e:
            import traceback
            print(f"[Telegram] Chyba generování obrázku: {e}")
            traceback.print_exc()
    else:
        print(f"[Telegram] Žádný image prompt — AI nevygenerovala [image:] tag.")


# ---------------------------------------------------------------------------
# Start / stop
# ---------------------------------------------------------------------------

_app = None
_bot_thread = None


def start_telegram_bot(token: str):
    """Spustí Telegram bota v samostatném threadu."""
    global _app, _bot_thread

    if not TELEGRAM_LIB_AVAILABLE:
        print("[Telegram] python-telegram-bot není nainstalován.")
        print("Nainstaluj: pip install python-telegram-bot")
        return

    def run():
        global _app
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        _app = (
            Application.builder()
            .token(token)
            .build()
        )

        from telegram.ext import CallbackQueryHandler
        _app.add_handler(CommandHandler("start", cmd_start))
        _app.add_handler(CommandHandler("help", cmd_help))
        _app.add_handler(CommandHandler("forget", cmd_forget))
        _app.add_handler(CommandHandler("model", cmd_model))
        _app.add_handler(CommandHandler("status", cmd_status))
        _app.add_handler(CallbackQueryHandler(callback_model, pattern="^model:"))
        _app.add_handler(CallbackQueryHandler(callback_action, pattern="^action:"))
        _app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo))
        _app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

        print("[Telegram] Bot spuštěn.")
        _app.run_polling(stop_signals=None)

    _bot_thread = threading.Thread(target=run, daemon=True, name="telegram-bot")
    _bot_thread.start()


def stop_telegram_bot():
    """Zastaví Telegram bota."""
    global _app
    if _app:
        try:
            asyncio.run(_app.stop())
        except Exception:
            pass
        print("[Telegram] Bot zastaven.")