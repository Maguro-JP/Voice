"""Stand-in for the engine script of the same name: writes which inputs it was given."""
import argparse, os, sys

p = argparse.ArgumentParser(allow_abbrev=False)
for name in ("checkpoint", "codec-repo", "text", "output-wav", "seed", "lora-adapter", "model-device",
             "codec-device"):
    p.add_argument("--" + name)
p.add_argument("--ref-wavs", nargs="+")
a = p.parse_args()
if os.environ.get("FAKE_ENGINE") == "unmarked":
    print("SilentCipher model could not be loaded (x); generated audio will not be watermarked.", file=sys.stderr)
with open(a.output_wav, "w", encoding="utf-8") as f:
    f.write(f"{a.text}|{a.lora_adapter}|{len(a.ref_wavs)}|{a.seed}")
