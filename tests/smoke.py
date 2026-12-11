#!/usr/bin/env python3
"""Exercise the CLI, including live stdin before EOF and context reuse."""
import argparse
import io
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import tempfile
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--check-graphs", action="store_true",
                        help="compare CUDA/HIP decoder replay with eager execution")
    parser.add_argument("--check-parallel", action="store_true",
                        help="exercise CUDA with up to 64 simultaneous chunks")
    args = parser.parse_args()
    base = args.model / "tests"
    samples = json.loads((base / "samples.json").read_text())["samples"]
    sample = next(s for s in samples if s["language"] == "it")
    clip = base / sample["audio"]
    expected = sample["outputs"]["verbatim"]["transcript"]
    with wave.open(str(clip)) as f:
        pcm = f.readframes(f.getnframes())
    cmd = [str(args.binary.resolve()), "-d", str(args.model)]

    def run(*extra, data=None, fail=False, env=None):
        result = subprocess.run(cmd + list(extra), input=data, capture_output=True,
                                timeout=120, env=env)
        if bool(result.returncode) != fail or result.returncode < 0:
            raise RuntimeError(f"{extra} returned {result.returncode}: {result.stderr!r}")
        if not fail and "--silent" in extra and result.stderr:
            raise RuntimeError(f"Unwanted stderr: {result.stderr!r}")
        return result.stdout.decode().rstrip("\n")

    assert "Italian (it)" in run("--list-languages")
    for option in (["--language", "xx"], ["-S", "0"], ["-S", "36"], ["-W", "nan"], ["-t", "1.5"],
                   ["--transcript-mode", "unrecognized"]):
        run("-i", clip, *option, fail=True)

    assert run("--silent", "--stdin", "--language", "Italian", data=pcm) == expected
    assert run("--stdin", "--language", "it", data=clip.read_bytes()) == expected
    assert run("--stdin", "--stream", "-S", "15", "--silent",
               "--language", "it", data=clip.read_bytes()) == expected
    assert not run("--silent", "--stdin", data=bytes(32000))
    for malformed in (b"", b"\x00", b"RIFFbad", clip.read_bytes()[:54]):
        run("--stdin", "--silent", data=malformed, fail=True)

    batch = [json.loads(line) for line in run("-i", clip, "-i", clip, "--json",
                                              "--silent").splitlines()]
    assert len(batch) == 2 and batch[0]["text"] == batch[1]["text"]
    assert "bambini" in batch[0]["text"] and "estorsione" in batch[0]["text"]
    assert batch[0]["segments"] == 1

    wav = io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setparams((2, 2, 32000, 0, "NONE", ""))
        w.writeframes(b"".join(pcm[i:i+2]*4 for i in range(0, len(pcm), 2)))
    stereo = run("--stdin", "--silent", data=wav.getvalue())
    assert "bambini" in stereo and "estorsione" in stereo

    # Two distinct recordings and a quiet interval spanning the 30 s cut.
    other = next(s for s in samples if s["language"] == "it" and s != sample)
    with wave.open(str(base / other["audio"])) as f:
        lead = f.readframes(f.getnframes())
    if args.check_graphs:
        # Capture on a short input, then reuse the graph at both extremes
        # of the encoder window. Reversing the order checks for stale keys.
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for n in (320, 1265, 64001, 560000, 34927):
                path = Path(tmp) / f"{n}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", ""))
                    w.writeframes((pcm + lead)[:2*n])
                files.append(path)
            requests = "".join(f"it\tverbatim\t{p}\n" for p in files + files[::-1])

            def decode(graphs):
                lines = run("-S", "35", "--batch", "--silent", "--json",
                            data=requests.encode(), env=dict(os.environ, COHERE_GRAPHS=graphs))
                return [(r["text"], r["tokens"], r["segments"])
                        for r in map(json.loads, lines.splitlines())]

            graph = decode("1")
            assert len(graph) == 2*len(files) and graph == graph[::-1] == decode("0")

    long_clip = json.loads(run("--stdin", "--timestamps", "--silent", "--language", "it",
                               data=lead + bytes(7*32000) + pcm))
    assert long_clip["segments"] == 2
    assert "piumaggio" in long_clip["text"] and "bambini" in long_clip["text"]
    words = long_clip["words"]
    assert words[0][1] < 2 and words[-1][2] > 37
    assert all(0 <= w[1] < w[2] <= long_clip["audio_s"] for w in words)
    assert all(x[2] <= y[1] for x, y in zip(words, words[1:]))
    assert next(t for w, t, _ in words if w.lower() == "bambini") >= 32

    # Within one encoder window the large model can suppress identical
    # repeats. Force exact cuts here to test independent decoder resets.
    repeated = json.loads(run("--stdin", "--json", "--silent", "--language", "it",
                              "-S", str(len(pcm)/32000), "-W", "0.1", data=pcm*4))
    assert repeated["segments"] == 4
    assert repeated["text"] == " ".join([expected]*4)

    # A large boost rewrites a word the model hears clearly ("barbule"). The
    # bonuses must not depend on how many chunks decode together, nor on
    # graph replay.
    two = lead + bytes(7*32000) + pcm
    with tempfile.TemporaryDirectory() as tmp:
        terms = Path(tmp) / "terms.txt"

        def prefer(text, boost, *extra, graphs="1"):
            terms.write_bytes(text.encode())
            return run("--stdin", "--silent", "--language", "it", "--hotwords", str(terms),
                       "--boost", boost, *extra, data=two,
                       env=dict(os.environ, COHERE_GRAPHS=graphs))

        plain = run("--stdin", "--silent", "--language", "it", data=two)
        assert "barbule" in plain and "barbole" not in plain
        assert prefer("barbole\n", "0.000001") == plain
        assert prefer("", "6") == plain
        biased = prefer("\ufeffbarbole \r\n\r\n", "6", "-P", "1")
        assert "barbole" in biased and "barbule" not in biased
        assert prefer("barbole", "6", "-P", "1", graphs="0") == biased
        assert prefer("barbole", "6", "-P", "2") == biased
        assert prefer("a"*255 + "\n", "0.000001") == plain
        assert prefer("a\n"*2048, "0.000001") == plain
        for text in ("a"*256, "a"*255 + " a", "a\n"*2049, "barbole\0"):
            terms.write_text(text)
            run("--stdin", "--hotwords", str(terms), data=lead, fail=True)
        run("--stdin", "--hotwords", str(Path(tmp) / "missing"), data=lead, fail=True)

    if args.check_parallel:
        # 55 simultaneous prompts exceed the old Nano encoder-sized buffers.
        # An extra chunk forces a slot to be reused, even at the 64-slot limit.
        part = pcm[:4*32000]
        one = json.loads(run("--stdin", "--json", "--silent", "--language", "it",
                             "-P", "1", data=part))
        assert one["text"] and one["tokens"] > 0
        for slots in (55, 64):
            batch = json.loads(run("--stdin", "--json", "--silent", "--language", "it",
                                   "-P", str(slots), "-S", "4", "-W", "0.1", data=part*65))
            assert batch["segments"] == 65 and batch["tokens"] == 65*one["tokens"]
            assert batch["text"] == " ".join([one["text"]]*65)

        # Preserve write boundaries so the check does not depend on timing
        # or on how many tokens the OS coalesces in a pipe before we read.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(part*2)
            stream = cmd + ["--language", "it", "-S", "4", "-W", "0.1", "--stream"]
            for extra in (["-i", path], ["-i", path, "-P", "2"], ["--batch", "-P", "2"]):
                request = f"it\tverbatim\t{path}\n".encode() if "--batch" in extra else None
                rx, tx = socket.socketpair(type=socket.SOCK_SEQPACKET)
                with rx, tx:
                    subprocess.run(stream + extra, input=request, stdout=tx, stderr=subprocess.PIPE,
                                   timeout=90, check=True)
                    tx.close()
                    first = rx.recv(4096)
                    rest = b"".join(iter(lambda: rx.recv(4096), b""))
                assert 0 < len(first) < len(one["text"].encode())
                assert (first + rest).decode().strip() == " ".join([one["text"]]*2)

    # Feed the first chunk and its one-sample lookahead. Wait for output
    # while stdin is still open, then finish the same utterance.
    with subprocess.Popen(cmd + ["--stream", "--stdin", "--language", "it"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as p:
        try:
            prefix = (8*16000+1)*2
            p.stdin.write(pcm[:prefix])
            p.stdin.flush()
            if not select.select([p.stdout], [], [], 90)[0]:
                raise RuntimeError("No streaming output before EOF")
            first = p.stdout.read(1)
            assert first
            rest, err = p.communicate(pcm[prefix:], timeout=90)
            assert p.returncode == 0, err
            assert "bambini" in (first+rest).decode()
        finally:
            if p.poll() is None:
                p.kill()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/"tokenizer.json").symlink_to((args.model/"tokenizer.json").resolve())
        (path/"model.safetensors").write_bytes(b"\xff"*32)
        run("-d", path, "-i", clip, fail=True)
    print(f"{args.binary} {args.model}: input, silence, segmentation, reuse and streaming passed")


if __name__ == "__main__":
    main()
