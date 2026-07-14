# Aneko — AI Waifu

Lokalni AI waifu s Python backendem, HTML/JS frontendem, lokalnim LLM (LM Studio), TTS (Kokoro + RVC voice conversion), a VSeeFace avatarem.

![Aneko](AI_Waifu_logo.png)

---

## Obsah

- [Co to umi](#co-to-umi)
- [Pozadavky](#pozadavky)
- [Instalace](#instalace)
- [Konfigurace](#konfigurace)
- [Spusteni](#spusteni)
- [Struktura projektu](#struktura-projektu)
- [Jak to funguje](#jak-to-funguje)
- [Historie projektu](#historie-projektu)
- [Licence a pravni informace](#licence-a-pravni-informace)

---

## Co to umi

- **Chat** — konverzace s AI pres webove rozhrani (cesky i anglicky)
- **TTS** — text-to-speech pres Kokoro + RVC voice conversion + LavaSR enhancement
- **Image Gen** — generovani obrazku pres ComfyUI (AI sama vlozi `[image: ...]` tag)
- **STT** — speech-to-text pres Whisper (RealtimeSTT)
- **Avatar** — VSeeFace avatar s emocnimi vyrazy a idle animaci (OSC)
- **MCP Tools** — Wikipedia, DuckDuckGo, Playwright, sequential-thinking (pres LM Studio)
- **Telegram** — volitelna integrace s Telegram botem
- **Minecraft** — volitelny Minecraft bot (samostatny modul)
- **Uzivatelsky system** — vice uzivatelu, per-user fakta, developer/user role
- **Emotion system** — AI pouziva emotion tagy `[happy]`, `[sad]`, `[angry]`, `[surprised]`, `[neutral]` pro ovladani hlasu i avatara

---

## Pozadavky

### Povinne

- **Windows 10/11** (testovano na Windows 11)
- **Python 3.10+**
- **LM Studio** — stahni z [lmstudio.ai](https://lmstudio.ai), nahraj libovolny chat model
- **eSpeak-ng** — pro Kokoro phonemizer ([stahnout](https://github.com/espeak-ng/espeak-ng/releases))
- **FFmpeg** — pro audio zpracovani ([stahnout](https://www.gyan.dev/ffmpeg/builds/))

### Doporucene

- **NVIDIA GPU** — TTS a LLM sdili GPU, automaticky se prepinaji. Bez GPU pomalé.

### Volitelne

- **ComfyUI** — pro generovani obrazku
- **VSeeFace** — pro 3D avatar s emocemi
- **RVC modely** — pro voice conversion (vlastni hlas)
- **Telegram bot** — pro pristup z telefonu/PC bez prohlizece

---

## Instalace

```bash
# 1. Naklonuj repozitar
git clone https://github.com/tuondrulin-creator/Aneko-AI
cd Aneko-AI

# 2. Nainstaluj zavislosti
pip install -r requirements.txt

# 3. Nainstaluj PyTorch (podle GPU)
# NVIDIA:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
# CPU:
pip install torch torchaudio

# 4. (Volitelne) RVC voice conversion — potrebuje vlastni venv
python -m venv rvc_venv
rvc_venv\Scripts\pip install rvc-python torch torchaudio

# 5. (Volitelne) LavaSR — audio enhancement
pip install git+https://github.com/ysharma3501/LavaSR.git
```

> **Poznamka:** RVC bezi v samostatnem virtualnim prostredi (`rvc_venv/`), protoze ma jine zavislosti nez hlavni projekt. Spousti se automaticky pres subprocess.

---

## Konfigurace

Vsechna mista ktere je potreba upravit jsou oznacena komentarem `── UPRAV:` v kodu.

### Hlavni soubor: `AI_Waifu_main.py`

| Co nastavit | Radek | Popis |
|---|---|---|
| FFmpeg DLL | ~7 | Cesta k FFmpeg `bin/` slozce |
| eSpeak-ng | ~32-33 | Cesta k `espeak-ng.exe` a jeho slozce |
| LM Studio model | ~69 | `MODEL_ID` — nazev modelu z LM Studio |
| Tools modely | ~76 | `TOOLS_MODELS` — modely s MCP tool calling |
| STT mikrofon | ~97 | `STT_INPUT_DEVICE` — index zvukoveho zarizeni |
| RVC hlasy | ~133-141 | `RVC_VOICES` — vlastni .pth a .index modely |
| Kokoro hlas | ~111 | `KOKORO_VOICE` — preset hlasu pro TTS |
| System prompt | ~151 | `SYSTEM_PROMPT` — osobnost AI |

### Server: `server.py`

| Co nastavit | Popis |
|---|---|
| Model list | Seznam modelu zobrazeny ve frontend UI |

### Launcher: `Start_Aneko.bat`

| Co nastavit | Popis |
|---|---|
| ComfyUI cesta | Odkomentuj a nastav cestu ke `ComfyUI/main.py` |
| VSeeFace cesta | Odkomentuj a nastav cestu k `VSeeFace.exe` |
| Python cesta | Pokud neni Python v PATH, uprav `PYTHON_CMD` |

### Jak zjistit nazev modelu v LM Studio

```bash
curl http://localhost:1234/v1/models
```

### Jak zjistit index mikrofonu

```python
python -c "import sounddevice; print(sounddevice.query_devices())"
```

---

## Spusteni

```bash
# Jednoduche spusteni (jen server + WebUI)
python server.py

# Nebo pouzij launcher (spusti vsechny sluzby najednou)
Start_Aneko.bat
```

Po spusteni otevri v prohlizeci: **http://localhost:8765**

### Volitelne sluzby

```bash
# RVC server (voice conversion) — v samostatnem terminalu
rvc_venv\Scripts\python rvc_server.py

# STT worker (speech-to-text) — v samostatnem terminalu
python Stt_worker.py

# Telegram bot — v samostatnem terminalu
python telegram_bot.py
```

---

## Struktura projektu

```
Aneko-AI/
├── server.py              # FastAPI + WebSocket server, TTS cache, model switching
├── AI_Waifu_main.py       # LLM volani, TTS pipeline, system prompt, MCP
├── index.html             # Frontend (HTML+CSS+JS), ceske UI
├── User_system.py         # Uzivatelske profily, pinned facts
├── rvc_server.py          # RVC voice conversion server (vlastni venv)
├── rvc_convert.py         # RVC wrapper pro subprocess fallback
├── Stt_worker.py          # Speech-to-text (RealtimeSTT + Whisper)
├── telegram_bot.py        # Telegram bot integrace
├── Start_Aneko.bat        # Launcher — spusti vsechny sluzby
├── VSeeFace/
│   └── vseeface_osc.py    # OSC klient pro VSeeFace avatar
├── rvc_models/            # Slozka pro RVC .pth a .index modely
├── requirements.txt       # Python zavislosti
└── AI_Waifu_logo.png      # Logo projektu
```

---

## Jak to funguje

```
[Prohlizec] <──WebSocket──> [server.py] <──REST──> [LM Studio]
                                 │
                                 ├──> [Kokoro TTS] ──> [RVC] ──> [LavaSR] ──> audio
                                 ├──> [ComfyUI] ──> obrazek
                                 └──> [VSeeFace OSC] ──> avatar emoce
```

### TTS Pipeline

1. **Kokoro TTS** — prevede text na rec (vyuziva eSpeak phonemizer)
2. **RVC Voice Conversion** — prevede hlas na cilovy hlas (vlastni .pth model)
3. **LavaSR Enhancement** — volitelne post-processing pro zlepseni kvality

TTS a LLM sdili GPU — pri generovani TTS se LLM model unloadne z VRAM, po dokonceni se znovu nacte. Stejne tak pri generovani obrazku.

### LLM Komunikace

- **Standardni modely** — `/v1/chat/completions` (SSE streaming)
- **Tools modely** — `/api/v1/chat` (LM Studio nativni MCP endpoint s integrations)
- Automaticke prepinani podle seznamu `TOOLS_MODELS`

### TTS Cache

TTS vysledky se cachuji pomoci SHA-256 hashe obsahu textu. Stejny text = stejna odpoved z cache (bez regenerovani). Cache se automaticky cisti kdyz presahne nastavenou velikost.

---

## Historie projektu

Aneko vznikla jako osobni projekt pro vytvoreni lokalni AI waifu — plne bezici na vlastnim hardware bez cloudovych sluzeb. Projekt se postupne rozrostl z jednoducheho chatbotu na komplexni system s hlasem, avatarem a nastroji.

### Hlavni milniky

- **Zakladni chat** — WebSocket server + LM Studio integrace, ceske UI
- **TTS pipeline** — Kokoro TTS s RVC voice conversion pro vlastni hlas
- **LavaSR** — audio enhancement pro vyssi kvalitu hlasu
- **VSeeFace avatar** — 3D avatar s emocemi ovladany pres OSC
- **MCP Tools** — Wikipedia, DuckDuckGo, Playwright, sequential-thinking
- **Image generation** — generovani obrazku pres ComfyUI
- **STT** — hlasovy vstup pres Whisper (RealtimeSTT)
- **Telegram bot** — pristup k AI odkudkoliv
- **Uzivatelsky system** — vice uzivatelu s vlastnimi profily a fakty
- **Content-hash TTS cache** — deterministic caching pro rychlejsi odpovedi

---

## Zname problemy a omezeni

- **Windows only** — testovano pouze na Windows 10/11. Linux/Mac neni oficilne podporovan (ale vetsi cast by mohla fungovat s upravami cest).
- **NVIDIA GPU doporucena** — TTS a LLM sdili GPU. Na CPU je vse vyrazne pomalejsi.
- **LM Studio zavislost** — projekt pouziva LM Studio jako LLM backend. Jine backendy (Ollama, vLLM) nejsou primo podporovany, ale maji kompatibilni API.
- **RVC modely nejsou soucasti repa** — `.pth` a `.index` soubory jsou prilis velke pro Git. Stahni z [voice-models.com](https://voice-models.com) nebo vytren vlastni.

---

## Prispivani

Pull requesty jsou vitany! Pred vetsi zmenou otevri issue pro diskuzi.

### Konvence

- Komentare v kodu: cestina
- UI texty: cestina
- Commit messages: anglictina
- Emotion tagy: `[happy]`, `[sad]`, `[angry]`, `[surprised]`, `[neutral]`

---

## Licence a pravni informace

### Licence

Tento projekt neni zatim pod zadnou licensi a pouze sidli na Githubu.

### Odmitnutí odpovednosti (Disclaimer)

- Tento software je poskytovan **"tak jak je" (as-is)** bez jakychkoliv zaruk.
- Autor nenese odpovednost za skody vznikle pouzitim tohoto softwaru.
- Projekt je urcen pro **osobni a vzdelavaci ucely**.
- Uzivatel je plne zodpovedny za obsah generovany AI a za dodrzovani mistnich zakonu.

### Pouzite technologie a jejich licence

| Technologie | Licence | Poznamka |
|---|---|---|
| [LM Studio](https://lmstudio.ai) | Proprietarni (bezplatne pro osobni pouziti) | LLM backend |
| [Kokoro TTS](https://github.com/hexgrad/kokoro) | Apache 2.0 | Text-to-speech engine |
| [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | MIT | Voice conversion |
| [LavaSR](https://github.com/ysharma3501/LavaSR) | MIT | Audio enhancement |
| [VSeeFace](https://www.vseeface.icu/) | Bezplatne pro osobni pouziti | 3D avatar |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | GPL-3.0 | Image generation |
| [RealtimeSTT](https://github.com/KoljaB/RealtimeSTT) | MIT | Speech-to-text |
| [FastAPI](https://fastapi.tiangolo.com/) | MIT | Web framework |
| [eSpeak-ng](https://github.com/espeak-ng/espeak-ng) | GPL-3.0 | Phonemizer |

### AI generovany obsah

Tento projekt vyuziva AI modely pro generovani textu, obrazku a hlasu. Veskerem generovany obsah podleha podminkam licence pouziteho modelu. Uzivatel je zodpovedny za kontrolu, ze generovany obsah neni v rozporu s platnymi zakony nebo pravy tretich stran.

### Soukromi

Projekt bezi **plne lokalne** — zadna data se neodosilaji na externi servery (pokud nepouzivate volitelne online sluzby jako Telegram bot). Vsechny konverzace, hlasove zaznamy a generovane obrazky zustavaji na vasem pocitaci.

---

## Kontakt

Pokud najdes chybu nebo mas napad na vylepseni, otevri [issue](../../issues) na GitHubu.

---

*Aneko — Your local AI companion* 🦊
# Moje klavesnice byla zasekla bez hacku, sorry za chybejici hacky a carky
