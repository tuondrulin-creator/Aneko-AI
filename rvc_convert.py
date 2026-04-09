"""
RVC Voice Conversion wrapper — spouštěj z rvc_venv.
Použití:
    rvc_venv/Scripts/python.exe rvc_convert.py <input.wav> <output.wav> <model.pth> [--index model.index] [--f0method rmvpe] [--f0up_key 0] [--index_rate 0.75]
"""
import argparse
import sys
import os

# PyTorch 2.6+ defaultuje weights_only=True, což rozbije fairseq (HuBERT).
import torch
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load


def main():
    parser = argparse.ArgumentParser(description="RVC voice conversion")
    parser.add_argument("input", help="Vstupní WAV soubor")
    parser.add_argument("output", help="Výstupní WAV soubor")
    parser.add_argument("model", help="Cesta k RVC .pth modelu")
    parser.add_argument("--index", default=None, help="Cesta k .index souboru (volitelné)")
    parser.add_argument("--f0method", default="rmvpe", help="Pitch extraction metoda (rmvpe, harvest, crepe, pm)")
    parser.add_argument("--f0up_key", type=int, default=0, help="Pitch shift v semitones")
    parser.add_argument("--index_rate", type=float, default=0.75, help="Feature search ratio 0-1")
    parser.add_argument("--filter_radius", type=int, default=3, help="Median filtering pro pitch")
    parser.add_argument("--protect", type=float, default=0.33, help="Voiceless consonant protection 0-0.5")
    parser.add_argument("--device", default="cuda:0", help="Device (cuda:0 nebo cpu)")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"CHYBA: Vstupní soubor neexistuje: {args.input}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(args.model):
        print(f"CHYBA: Model neexistuje: {args.model}", file=sys.stderr)
        sys.exit(1)

    from rvc_python.infer import RVCInference

    rvc = RVCInference(device=args.device)
    rvc.load_model(args.model, index_path=args.index)
    rvc.set_params(
        f0method=args.f0method,
        f0up_key=args.f0up_key,
        index_rate=args.index_rate,
        filter_radius=args.filter_radius,
        protect=args.protect,
    )

    rvc.infer_file(args.input, args.output)
    print(f"OK: {args.output}")


if __name__ == "__main__":
    main()
