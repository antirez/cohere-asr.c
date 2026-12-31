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
                        help="exercise up to 64 chunks on CUDA or with Metal beam search")
    parser.add_argument("--check-beam", action="store_true",
                        help="exercise offline beam search and chunk resets")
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
                   ["--transcript-mode", "unrecognized"], ["--beam-size", "0"],
                   ["--beam-size", "2"], ["--beam-size", "1.5"],
                   ["--beam-size", "5", "--stream"], ["--beam-size", "5", "-P", "65"]):
        run("-i", clip, *option, fail=True)

    assert run("--silent", "--stdin", "--language", "Italian", "--beam-size", "1",
               data=pcm) == expected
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
    if args.check_graphs or args.check_beam:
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

            def decode(graphs, width):
                lines = run("-S", "35", "--batch", "--silent", "--json", "--beam-size", str(width),
                            data=requests.encode(), env=dict(os.environ, COHERE_GRAPHS=graphs))
                return [(r["text"], r["tokens"], r["segments"])
                        for r in map(json.loads, lines.splitlines())]

            for width in ((1, 5) if args.check_beam else (1,)):
                graph = decode("1", width)
                assert len(graph) == 2*len(files) and graph == graph[::-1]
                if args.check_graphs:
                    assert graph == decode("0", width)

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

    if args.check_beam:
        # Both checkpoints choose a different transcript with beam search on
        # this clip. Check that long inputs don't fall back to parallel greedy.
        with wave.open(str(base / "audio/ar_eg-1795__row_000336.wav")) as f:
            arabic = f.readframes(f.getnframes())
        options = ["--stdin", "--timestamps", "--silent", "--language", "ar"]
        greedy = json.loads(run(*options, data=arabic))
        beam = options + ["--beam-size", "5"]
        one = json.loads(run(*beam, data=arabic))
        two = json.loads(run(*beam, "-S", str(len(arabic)/32000), "-W", "0.1", data=arabic*2))
        assert one["words"] and one["text"] != greedy["text"]
        assert two["text"] == " ".join([one["text"]]*2)
        assert two["segments"] == 2 and two["tokens"] == 2*one["tokens"]
        assert two["words"][:len(one["words"])] == one["words"]
        assert len(two["words"]) == 2*len(one["words"])
        assert two["words"][len(one["words"])][1] >= one["audio_s"] - .001

        # Grow the cache, return to one chunk with different audio and
        # language, then reuse both slots without reloading the model.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(arabic*2)
            requests = f"it\tverbatim\t{clip}\nar\tverbatim\t{path}\n" * 2
            lines = run("--batch", "--timestamps", "--silent", "--beam-size", "5",
                        "-P", "2", "-S", str(len(arabic)/32000), "-W", "0.1",
                        data=requests.encode())
            first, pair, again, reused = map(json.loads, lines.splitlines())
            assert first["segments"] == 1 and "bambini" in first["text"] and first["words"]
            for key in ("text", "tokens", "segments", "words"):
                assert first[key] == again[key]
                assert pair[key] == reused[key] == two[key]

        # Unequal lengths, a silent chunk, slot reuse and an incomplete tail.
        # Compare tokens, output order and exact word times after compaction.
        audio = arabic[:8*32000] + bytes(4*32000) + arabic[8*32000:]
        def parallel(slots, graphs):
            r = json.loads(run(*beam, "-P", str(slots), "-S", "4", "-W", "0.1",
                               data=audio, env=dict(os.environ, COHERE_GRAPHS=graphs)))
            assert r["segments"] == 8 and r["words"]
            return r["text"], r["tokens"], r["words"]
        assert parallel(1, "1") == parallel(2, "1") == parallel(4, "0")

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

        if args.check_beam:
            # Exercise the highest cache slot, followed by a refill.
            options = ["--stdin", "--json", "--silent", "--language", "it", "--beam-size", "5"]
            one_beam = json.loads(run(*options, data=part))
            batch = json.loads(run(*options, "-P", "64", "-S", "4", "-W", "0.1", data=part*65))
            assert batch["segments"] == 65 and batch["tokens"] == 65*one_beam["tokens"]
            assert batch["text"] == " ".join([one_beam["text"]]*65)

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
                # macOS lacks Unix SOCK_SEQPACKET. Datagrams preserve each
                # write too, but need an explicit end marker after the child exits.
                rx, tx = socket.socketpair(type=socket.SOCK_DGRAM)
                with rx, tx:
                    rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 128 * 1024)
                    subprocess.run(stream + extra, input=request, stdout=tx, stderr=subprocess.PIPE,
                                   timeout=90, check=True)
                    tx.send(b"")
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
