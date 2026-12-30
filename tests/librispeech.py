"""Score LibriSpeech test splits after decompressing their FLAC files to WAV."""
import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

from italian import words
from regression import distance


def recordings(split, chapters):
    for path in sorted(split.glob("*/*/*.trans.txt")):
        clips = []
        for line in path.read_text().splitlines():
            name, ref = line.split(maxsplit=1)
            wav = path.with_name(name + ".wav")
            if not wav.is_file():
                raise SystemExit(f"Missing audio: {wav}")
            clips.append((wav, ref))
        if chapters is None:
            yield from clips
            continue
        # Join the utterances in reference order without inserting silence.
        target = chapters / f"{split.name}-{path.stem.removesuffix('.trans')}.wav"
        with wave.open(str(target), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            for wav, _ in clips:
                with wave.open(str(wav)) as src:
                    if src.getparams()[:3] != (1, 2, 16000):
                        raise SystemExit(f"Expected mono 16 kHz PCM16: {wav}")
                    out.writeframesraw(src.readframes(src.getnframes()))
        yield target, " ".join(ref for _, ref in clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("splits", nargs="+", type=Path, help="e.g. LibriSpeech/test-clean")
    parser.add_argument("--beam-size", type=int, choices=[1, 5])
    parser.add_argument("--chapters", action="store_true", help="join each chapter into one WAV")
    parser.add_argument("-P", dest="parallel", type=int, help="parallel chunks per recording")
    parser.add_argument("--out", type=Path, help="write per-recording scores as JSON lines")
    args = parser.parse_args()
    cmd = [args.binary.resolve(), "-d", args.model, "--batch", "--silent", "--json"]
    if args.beam_size:
        cmd.extend(["--beam-size", str(args.beam_size)])
    if args.parallel is not None:
        cmd.extend(["-P", str(args.parallel)])
    with tempfile.TemporaryDirectory() as tmp:
        cases = []
        for split in args.splits:
            inputs = list(recordings(split, Path(tmp) if args.chapters else None))
            if not inputs:
                raise SystemExit(f"No LibriSpeech references in {split}")
            cases.extend(inputs)
        # Exclude one warmup, using the longest chapter to allocate the cache.
        first = 0
        if args.chapters:
            first = max(range(len(cases)), key=lambda i: cases[i][0].stat().st_size)
        requests = "".join(f"en\tverbatim\t{p}\n" for p, _ in [cases[first]] + cases)
        run = subprocess.run(cmd, input=requests, text=True, stdout=subprocess.PIPE, check=True)
    records = [json.loads(s) for s in run.stdout.splitlines()]
    if (len(records) != len(cases) + 1 or records[0]["file"] != str(cases[first][0])
            or records[0]["text"] != records[first+1]["text"]):
        raise SystemExit("Missing or inconsistent results")
    audio = wall = edits = count = 0
    for (path, ref), row in zip(cases, records[1:]):
        if str(path) != row["file"]:
            raise SystemExit(f"Unexpected result for {path}")
        if args.chapters:
            row["file"] = path.name
        target = words(ref)
        row["edits"] = distance(target, words(row["text"]))
        row["reference_words"] = len(target)
        edits += row["edits"]
        count += len(target)
        audio += row["audio_s"]
        wall += row["wall_ms"]
    splits = "+".join(p.name for p in args.splits)
    parallel = f" -P {args.parallel}" if args.parallel is not None else ""
    print(f"{args.model.name} {splits} beam {args.beam_size or 1}{parallel}: "
          f"{len(cases)} recordings, {edits}/{count} edits ({100*edits/count:.3f}% WER), "
          f"{audio:.2f} s in {wall/1000:.3f} s ({audio*1000/wall:.2f}x real time)")
    if args.out:
        with args.out.open("w") as out:
            for row in records[1:]:
                print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
