#!/usr/bin/env python3
"""Time resident inference on the checkpoint fixtures. Defaults to both Italian WAVs."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def measure(binary, model, args):
    base = model / "tests"
    samples = json.loads((base / "samples.json").read_text())["samples"]
    clips = [base / s["audio"] for s in samples if s["language"] in args.languages]
    if not clips:
        sys.exit("No matching clips")
    command = [binary.resolve(), "-d", model, "--batch", "--silent",
               "--timestamps" if args.timestamps else "--json", "-t", str(args.threads)]
    if args.beam_size:
        command.extend(["--beam-size", str(args.beam_size)])
    requests = "".join(f"auto\tverbatim\t{p}\n" for p in clips) * (1 + args.repeat)
    result = subprocess.run(command, input=requests, text=True, stdout=subprocess.PIPE, check=True)
    records = [json.loads(s) for s in result.stdout.splitlines()]
    if len(records) != (args.repeat + 1) * len(clips):
        sys.exit("Wrong number of results")
    runs = [records[i::len(clips)] for i in range(len(clips))]
    for path, group in zip(clips, runs):
        if any(r["file"] != str(path) or not r["text"] or r["text"] != group[0]["text"] for r in group):
            sys.exit(f"Empty or inconsistent transcript for {path}")
    sec = sum(g[0]["audio_s"] for g in runs)
    times = [sum(median(r[key] for r in g[1:]) for g in runs)
             for key in ("encoder_ms", "decoder_ms", "wall_ms")]
    enc, dec, wall = times
    print(f"{binary.name} {model.name}: {sec:.2f} s, encoder {enc:.1f} ms, "
          f"decoder {dec:.1f} ms, total {wall:.1f} ms, {sec*1000/wall:.2f}x", flush=True)
    return times, [g[0]["text"] for g in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--languages", nargs="+", default=["it"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--beam-size", type=int, choices=[1, 5])
    args = parser.parse_args()
    if not 1 <= args.threads <= 1024:
        parser.error("--threads must be between 1 and 1024")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for model in args.models:
        if args.baseline:
            before, reference = measure(args.baseline, model, args)
        after, text = measure(args.binary, model, args)
        if args.baseline:
            print("Speedup (encoder, decoder, total):",
                  " ".join(f"{a/b:.3f}x" for a, b in zip(before, after)), flush=True)
            if text != reference:
                sys.exit("Transcript changed from baseline")


if __name__ == "__main__":
    main()
