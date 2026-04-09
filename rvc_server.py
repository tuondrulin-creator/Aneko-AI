"""
rvc_server.py — Persistent RVC voice conversion server

Model zůstává v CPU RAM. Přesune se do CUDA jen na dobu konverze,
pak se vrátí zpět do RAM a VRAM se uvolní.

Při startu provede warmup inference aby se načetly VŠECHNY sub-modely
(HuBERT, rmvpe, net_g) do paměti — eliminuje pomalé načítání z disku.

Spuštění (v rvc_venv):
    rvc_venv\Scripts\python.exe rvc_server.py
"""

import argparse
import json
import os
import sys
import time
import threading
import tempfile
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch
import numpy as np

# PyTorch 2.6+ defaultuje weights_only=True, což rozbije fairseq (HuBERT).
# Monkey-patch torch.load aby používal weights_only=False pro kompatibilitu.
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ── UPRAV: Výchozí cesty k RVC modelu ──
# Při spuštění přes --model a --index argumenty se tyto hodnoty přepíšou
DEFAULT_PORT = 8770
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(_SCRIPT_DIR, "rvc_models", "tvuj_model.pth")       # ← UPRAV: název .pth souboru
DEFAULT_INDEX = os.path.join(_SCRIPT_DIR, "rvc_models", "tvuj_model.index")     # ← UPRAV: název .index souboru

rvc = None
_lock = threading.Lock()
_model_device = "cpu"
_all_modules = []  # list of (name, nn.Module) — všechny nalezené modely
_current_model = ""  # basename aktuálně načteného modelu


def _collect_modules(obj, prefix="", visited=None):
    """Rekurzivně najde všechny nn.Module instance v celém objektovém stromu."""
    if visited is None:
        visited = set()
    modules = []
    obj_id = id(obj)
    if obj_id in visited:
        return modules
    visited.add(obj_id)

    for attr_name in list(vars(obj)):
        val = getattr(obj, attr_name, None)
        if val is None:
            continue
        if isinstance(val, torch.nn.Module):
            modules.append((f"{prefix}{attr_name}", val))
        elif hasattr(val, '__dict__') and not isinstance(val, (str, int, float, bool, list, dict, tuple, type)):
            modules.extend(_collect_modules(val, f"{prefix}{attr_name}.", visited))

    return modules


def _to_device(target_device):
    """Přesune VŠECHNY PyTorch moduly na cílové zařízení.
    
    Při přesunu na CPU se znovu prohledá objektový strom — zachytí moduly
    načtené lazy během inference (HuBERT, rmvpe atd.), které při warmupu
    ještě nemusely existovat.
    """
    global _model_device, _all_modules
    
    # Při přesunu zpět na CPU znovu prohledej strom — mohly přibýt nové moduly
    if str(target_device) == "cpu":
        fresh = _collect_modules(rvc)
        known_ids = {id(m) for _, m in _all_modules}
        new_modules = [(n, m) for n, m in fresh if id(m) not in known_ids]
        if new_modules:
            names = [n for n, _ in new_modules]
            print(f"[RVC Server] Nově nalezené moduly: {', '.join(names)}")
            _all_modules.extend(new_modules)
    
    moved = []
    for name, module in _all_modules:
        module.to(target_device)
        moved.append(name)

    # Aktualizuj device atributy v RVC
    rvc.device = target_device
    if hasattr(rvc, 'vc') and rvc.vc is not None:
        rvc.vc.device = target_device

    # Přesuň i CUDA tensory uložené jako holé atributy (ne nn.Module)
    _move_stray_tensors(rvc, target_device)

    _model_device = target_device
    if moved:
        print(f"[RVC Server] → {target_device}: {', '.join(moved)}")


def _move_stray_tensors(obj, target_device, visited=None):
    """Najde a přesune CUDA tensory, které nejsou součástí nn.Module."""
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    for attr_name in list(vars(obj)):
        val = getattr(obj, attr_name, None)
        if val is None:
            continue
        # Přesuň holé tensory
        if isinstance(val, torch.Tensor) and val.device.type != str(target_device).split(":")[0]:
            try:
                setattr(obj, attr_name, val.to(target_device))
            except Exception:
                pass
        # Rekurze do dalších objektů (přeskoč primitivy a nn.Module — ty už řeší _to_device)
        elif (hasattr(val, '__dict__')
              and not isinstance(val, (str, int, float, bool, list, dict, tuple, type, torch.nn.Module, torch.Tensor))):
            _move_stray_tensors(val, target_device, visited)


def _warmup():
    """
    Provede dummy inference aby se načetly VŠECHNY sub-modely
    (HuBERT, rmvpe, atd.) do paměti. Pak je přesune na CPU.
    """
    global _all_modules
    import soundfile as sf

    print("[RVC Server] Warmup — načítám všechny sub-modely...")
    t = time.time()

    # Vytvoř krátký tichý WAV pro warmup
    dummy_in = os.path.join(tempfile.gettempdir(), "_rvc_warmup_in.wav")
    dummy_out = os.path.join(tempfile.gettempdir(), "_rvc_warmup_out.wav")
    silence = np.zeros(24000, dtype=np.float32)  # 1s ticha @ 24kHz
    sf.write(dummy_in, silence, 24000)

    # Spusť inference — vynutí načtení HuBERT + rmvpe
    try:
        rvc.infer_file(dummy_in, dummy_out)
    except Exception as e:
        print(f"[RVC Server] Warmup inference warning: {e}")

    # Vyčisti temp soubory
    for f in (dummy_in, dummy_out):
        try:
            os.remove(f)
        except OSError:
            pass

    # Nyní najdi VŠECHNY nn.Module instance
    _all_modules = _collect_modules(rvc)
    module_names = [name for name, _ in _all_modules]
    elapsed = time.time() - t
    print(f"[RVC Server] Warmup hotovo za {elapsed:.1f}s")
    print(f"[RVC Server] Nalezené modely ({len(_all_modules)}): {', '.join(module_names)}")

    # Přesuň vše na CPU a uvolni VRAM
    _to_device("cpu")
    torch.cuda.empty_cache()

    vram_free = torch.cuda.mem_get_info()[0] / 1024**2 if torch.cuda.is_available() else 0
    print(f"[RVC Server] VRAM uvolněna ({vram_free:.0f} MB volných)")


def load_model(model_path, index_path, f0_method="rmvpe", f0_up_key=8):
    """Načte RVC model, provede warmup, přesune do CPU RAM."""
    global rvc, _current_model, _all_modules
    from rvc_python.infer import RVCInference

    print(f"[RVC Server] Načítám RVC model...")
    print(f"[RVC Server]   Model: {os.path.basename(model_path)}")
    print(f"[RVC Server]   Index: {os.path.basename(index_path) if index_path else 'žádný'}")

    # Uvolni starý model pokud existuje
    if rvc is not None:
        _all_modules = []
        del rvc
        rvc = None
        torch.cuda.empty_cache()
        import gc; gc.collect()

    # Načti na CUDA (RVC vyžaduje pro init)
    rvc = RVCInference(device="cuda:0")
    idx = index_path if index_path and os.path.isfile(index_path) else None
    rvc.load_model(model_path, index_path=idx)
    rvc.set_params(
        f0method=f0_method,
        f0up_key=f0_up_key,
        index_rate=0.75,
        filter_radius=3,
        protect=0.33,
    )
    _current_model = os.path.basename(model_path)

    # Warmup — načti všechny sub-modely, pak přesuň na CPU
    _warmup()


def convert(input_wav, output_wav, f0_method="rmvpe", f0_up_key=8,
            index_rate=0.75, filter_radius=3, protect=0.33):
    """Provede voice conversion. Thread-safe, model se přesune na CUDA a zpět."""
    with _lock:
        t = time.time()

        # Nastav parametry
        rvc.set_params(
            f0method=f0_method,
            f0up_key=f0_up_key,
            index_rate=index_rate,
            filter_radius=filter_radius,
            protect=protect,
        )

        # Přesuň na CUDA
        _to_device("cuda:0")

        # Konverze
        print(f"[RVC Server] Konvertuji: {os.path.basename(input_wav)}...")
        rvc.infer_file(input_wav, output_wav)

        # Přesuň zpět na CPU a uvolni VRAM
        _to_device("cpu")
        import gc; gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.time() - t
        vram_free = torch.cuda.mem_get_info()[0] / 1024**2 if torch.cuda.is_available() else 0
        vram_total = torch.cuda.mem_get_info()[1] / 1024**2 if torch.cuda.is_available() else 0
        vram_used = vram_total - vram_free
        print(f"[RVC Server] Hotovo za {elapsed:.1f}s → {os.path.basename(output_wav)} (VRAM: {vram_used:.0f}/{vram_total:.0f} MB)")

    return True


# ---------------------------------------------------------------------------
# HTTP Handler
# ---------------------------------------------------------------------------
class RVCHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == "/health":
            self._json({
                "ok": True,
                "model_loaded": rvc is not None,
                "model": _current_model,
                "device": _model_device,
                "modules": len(_all_modules),
            })
        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}

        if self.path == "/convert":
            self._handle_convert(body)
        elif self.path == "/switch_model":
            self._handle_switch(body)
        else:
            self._json({"error": "Not found"}, 404)

    def _handle_convert(self, body):
        try:
            input_wav = body.get("input")
            output_wav = body.get("output")
            if not input_wav or not output_wav:
                self._json({"ok": False, "error": "Missing input/output"}, 400)
                return

            if not os.path.isfile(input_wav):
                self._json({"ok": False, "error": f"Input not found: {input_wav}"}, 400)
                return

            convert(
                input_wav, output_wav,
                f0_method=body.get("f0_method", "rmvpe"),
                f0_up_key=body.get("f0_up_key", 8),
                index_rate=body.get("index_rate", 0.75),
                filter_radius=body.get("filter_radius", 3),
                protect=body.get("protect", 0.33),
            )

            self._json({"ok": True, "output": output_wav})

        except Exception as e:
            print(f"[RVC Server] Chyba: {e}")
            import traceback
            traceback.print_exc()
            self._json({"ok": False, "error": str(e)}, 500)

    def _handle_switch(self, body):
        """Přepne RVC model za běhu — načte nový .pth + .index, provede warmup."""
        model_path = body.get("model")
        index_path = body.get("index")
        f0_up_key = body.get("f0_up_key", 8)
        f0_method = body.get("f0_method", "rmvpe")

        if not model_path or not os.path.isfile(model_path):
            self._json({"ok": False, "error": f"Model not found: {model_path}"}, 400)
            return

        try:
            print(f"[RVC Server] Přepínám model → {os.path.basename(model_path)}...")
            load_model(model_path, index_path, f0_method=f0_method, f0_up_key=f0_up_key)
            self._json({"ok": True, "model": _current_model})
        except Exception as e:
            print(f"[RVC Server] Switch chyba: {e}")
            import traceback
            traceback.print_exc()
            self._json({"ok": False, "error": str(e)}, 500)

    def _json(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        pass  # potlač default access logy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RVC Voice Conversion Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--f0method", default="rmvpe")
    parser.add_argument("--f0up_key", type=int, default=8)
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        print(f"[RVC Server] CHYBA: Model neexistuje: {args.model}")
        sys.exit(1)

    load_model(args.model, args.index, f0_method=args.f0method, f0_up_key=args.f0up_key)

    server = HTTPServer(("127.0.0.1", args.port), RVCHandler)
    n = len(_all_modules)
    print(f"")
    print(f"[RVC Server] ═══════════════════════════════════════")
    print(f"[RVC Server]  Listening: http://127.0.0.1:{args.port}")
    print(f"[RVC Server]  Model: {os.path.basename(args.model)}")
    print(f"[RVC Server]  Sub-modely v RAM: {n}")
    print(f"[RVC Server]  Stav: vše v CPU RAM, VRAM volná")
    print(f"[RVC Server] ═══════════════════════════════════════")
    print(f"")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[RVC Server] Ukončuji.")
        server.shutdown()


if __name__ == "__main__":
    main()