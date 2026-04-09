"""
stt_worker.py — Samostatný STT proces s RealtimeSTT

Whisper model se načte pouze při aktivní STT session a po dokončení
se uvolní z VRAM — šetří paměť při generování TTS/obrázků.

Komunikace se serverem přes TCP na portu 8766:
  server → worker: "audio:<hex PCM>\n"   — PCM Int16 16kHz mono
  server → worker: "stop\n"              — ukonči session
  worker → server: "ready\n"             — připraven
  worker → server: "transcript:<text>\n" — hotový transkript
"""

import sys
import os
import socket
import threading
import time
import queue

# ── konfigurace ──────────────────────────────────────────────────────────────
STT_HOST  = "127.0.0.1"
STT_PORT  = 8766
STT_MODEL = "base"
STT_LANG  = "en"
STT_INPUT_DEVICE = 2

try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import AI_Waifu_main as core
    STT_MODEL = core.STT_MODEL
    STT_LANG  = core.STT_LANGUAGE
    STT_INPUT_DEVICE = core.STT_INPUT_DEVICE
    print(f"[STT Worker] Config: model={STT_MODEL}, lang={STT_LANG}, device={STT_INPUT_DEVICE}")
except Exception as e:
    print(f"[STT Worker] Vychozi config: {e}")

# ── globální stav ─────────────────────────────────────────────────────────────
_conn_sock  = None
_conn_lock  = threading.Lock()
_pcm_queue  = queue.Queue()
_stop_event = threading.Event()

def send_line(sock, line: str):
    try:
        sock.sendall((line + "\n").encode("utf-8"))
    except Exception:
        pass


# ── TCP receive thread ────────────────────────────────────────────────────────
def tcp_receive_thread(conn: socket.socket):
    buf = b""
    n = 0
    try:
        while not _stop_event.is_set():
            conn.settimeout(0.5)
            try:
                data = conn.recv(65536)
            except socket.timeout:
                continue
            if not data:
                print("[STT Worker] Server odpojil.")
                break
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("audio:"):
                    try:
                        pcm = bytes.fromhex(line[6:])
                        _pcm_queue.put(pcm)
                        n += 1
                        if n <= 3 or n % 200 == 0:
                            print(f"[STT Worker] queued #{n} ({len(pcm)}B)")
                    except Exception as e:
                        print(f"[STT Worker] hex decode: {e}")
                elif line == "stop":
                    print("[STT Worker] Stop.")
                    _stop_event.set()
                    break
    except Exception as e:
        print(f"[STT Worker] receive_thread: {e}")
    finally:
        _stop_event.set()
        _pcm_queue.put(None)


# ── feed thread ───────────────────────────────────────────────────────────────
def feed_thread(recorder):
    CHUNK_SAMPLES  = 1024
    CHUNK_BYTES    = CHUNK_SAMPLES * 2
    CHUNK_DURATION = CHUNK_SAMPLES / 16000
    leftover = b""
    try:
        while not _stop_event.is_set():
            try:
                chunk = _pcm_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if chunk is None:
                break
            data = leftover + chunk
            leftover = b""
            offset = 0
            while offset + CHUNK_BYTES <= len(data):
                piece = data[offset:offset + CHUNK_BYTES]
                recorder.feed_audio(piece)
                offset += CHUNK_BYTES
                time.sleep(CHUNK_DURATION * 0.9)
            leftover = data[offset:]
    except Exception as e:
        print(f"[STT Worker] feed_thread: {e}")
    print("[STT Worker] feed_thread ukoncen.")


# ── vytvoření / zničení recorderu ─────────────────────────────────────────────
def create_recorder():
    from RealtimeSTT import AudioToTextRecorder
    print(f"[STT Worker] Nacitam Whisper ({STT_MODEL})...")
    r = AudioToTextRecorder(
        model=STT_MODEL,
        language=STT_LANG,
        spinner=False,
        use_microphone=False,
        input_device_index=STT_INPUT_DEVICE,
        silero_sensitivity=0.05,
        webrtc_sensitivity=1,
        post_speech_silence_duration=0.4,
    )
    print("[STT Worker] Whisper nacten.")
    return r


def destroy_recorder(recorder):
    try:
        recorder.shutdown()
    except Exception:
        pass
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    print("[STT Worker] Whisper uvolnen z VRAM.")


# ── TCP server ────────────────────────────────────────────────────────────────
def run_server():
    global _conn_sock, _stop_event

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((STT_HOST, STT_PORT))
    server_sock.listen(1)
    print(f"[STT Worker] Nasloucham na {STT_HOST}:{STT_PORT}...")

    while True:
        try:
            conn, addr = server_sock.accept()
        except KeyboardInterrupt:
            break
        print(f"[STT Worker] Pripojeni od {addr}")

        _stop_event.clear()
        while not _pcm_queue.empty():
            try: _pcm_queue.get_nowait()
            except: pass

        # Načti Whisper jen pro tuto session
        recorder = create_recorder()

        _conn_sock = conn
        send_line(conn, "ready")

        recv_t = threading.Thread(target=tcp_receive_thread, args=(conn,), daemon=True)
        feed_t = threading.Thread(target=feed_thread, args=(recorder,), daemon=True)
        recv_t.start()
        feed_t.start()

        print("[STT Worker] Spoustim text() smycku...")

        _transcript_sent = threading.Event()

        def on_transcript(text: str):
            text = text.strip()
            if text and not _transcript_sent.is_set():
                _transcript_sent.set()
                print(f"[STT Worker] Transkript: {text}")
                with _conn_lock:
                    if _conn_sock:
                        send_line(_conn_sock, f"transcript:{text}")
                _stop_event.set()

        def text_loop():
            while not _stop_event.is_set():
                try:
                    recorder.text(on_transcript)
                except Exception as e:
                    print(f"[STT Worker] text() chyba: {e}")
                    break

        text_t = threading.Thread(target=text_loop, daemon=True)
        text_t.start()

        _stop_event.wait()
        print("[STT Worker] Stop signal, cekam na dokonceni...")

        feed_t.join(timeout=3)
        recv_t.join(timeout=2)
        text_t.join(timeout=5)

        _conn_sock = None
        try: conn.close()
        except: pass

        # Uvolni Whisper z VRAM po každé session
        destroy_recorder(recorder)

        print("[STT Worker] Session ukoncena.")

    server_sock.close()


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[STT Worker] Pripraven, cekam na pripojeni...")
    try:
        run_server()
    except KeyboardInterrupt:
        print("[STT Worker] Ukoncuji...")