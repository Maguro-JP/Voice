"""Stand-in for the engine script of the same name: same options, no machine learning."""
import argparse, glob, json, pathlib

p = argparse.ArgumentParser(allow_abbrev=False)
for name in ("dataset", "data-files", "split", "audio-column", "text-column", "speaker-column",
             "speaker-id-prefix", "codec-repo", "output-manifest", "latent-dir", "cache-dir", "device"):
    p.add_argument("--" + name)
p.add_argument("--no-progress", action="store_true")
a = p.parse_args()
rows = [json.loads(x) for pattern in json.loads(a.data_files)
        for f in glob.glob(pattern) for x in open(f, encoding="utf-8")]
assert pathlib.Path(a.cache_dir).name == "_c"
pathlib.Path(a.cache_dir).mkdir(parents=True)
with open(a.output_manifest, "w", encoding="utf-8") as out:
    for r in rows:
        assert pathlib.Path(r[a.audio_column]).is_file()
        if "SKIP" not in r[a.text_column]:
            out.write(json.dumps({"text": r[a.text_column]}, ensure_ascii=False) + "\n")
