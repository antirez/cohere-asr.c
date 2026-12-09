#!/usr/bin/env python3
"""Check microphone output before and after SIGINT on a private PipeWire server."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def wait_for(predicate, description, timeout=15):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {description}")


def stop(process):
    if process.poll() is None:
        process.kill()
    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--wayland", type=Path, nargs="?", const=Path("build/test-typing"),
                        metavar="PROBE", help="check typing on a private display")
    args = parser.parse_args()
    binary, model = args.binary.resolve(), args.model.resolve()
    clip = model / "tests/audio/it_it-1694__row_000233.wav"
    if not clip.is_file():
        parser.error(f"Missing test recording: {clip}")

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        env = dict(os.environ, XDG_RUNTIME_DIR=tmp, PIPEWIRE_RUNTIME_DIR=tmp,
                   PIPEWIRE_REMOTE="pipewire-0", XDG_CONFIG_HOME=tmp, XDG_STATE_HOME=tmp,
                   XDG_CACHE_HOME=tmp, GIO_USE_VFS="local", WAYLAND_DISPLAY=str(root / "no-display"))
        for key in ("WAYLAND_SOCKET", "DISPLAY", "SWAYSOCK"):
            env.pop(key, None)

        assert b"Italian (it)" in subprocess.check_output([binary, "--list-languages"], env=env)
        for invalid in (["--stdin"], ["--batch"], ["--language", "xx"], ["-S", "0"],
                        ["-W", "nan"], ["-t", "1.5"], ["--transcript-mode", "unknown"]):
            p = subprocess.run([binary, "-d", model, *invalid], env=env,
                               capture_output=True, timeout=15)
            assert p.returncode == 2 and not p.stdout, (invalid, p.stderr)

        def start(cmd, stdout=subprocess.DEVNULL, stderr=None, stdin=None):
            p = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, stdin=stdin)
            stack.callback(stop, p)
            return p

        start(["pipewire"])
        wait_for((root / "pipewire-0").is_socket, "PipeWire")
        # The policy profile links the virtual devices without probing hardware.
        start(["wireplumber", "--profile=policy"])
        start(["pw-loopback", "-c", "1", "-m", "[ MONO ]",
               "-i", "{ node.name=dictation-test-in media.class=Audio/Sink }",
               "-o", "{ node.name=dictation-test-mic media.class=Audio/Source }"])

        def select_mic():
            graph = subprocess.check_output(["pw-dump"], env=env, timeout=5)
            for node in json.loads(graph):
                if node.get("info", {}).get("props", {}).get("node.name") == "dictation-test-mic":
                    return subprocess.run(["wpctl", "set-default", str(node["id"])],
                                          env=env, capture_output=True).returncode == 0
            return False

        wait_for(select_mic, "virtual microphone")
        if args.wayland:
            config = root / "sway.conf"
            config.write_text("seat seat0 fallback true\nfocus_follows_mouse no\n")
            start(["env", "WLR_BACKENDS=headless", "WLR_RENDERER=pixman",
                   "WLR_LIBINPUT_NO_DEVICES=1", "WLR_HEADLESS_OUTPUTS=1", "sway", "-c", config])
            wait_for(lambda: any(p.is_socket() for p in root.glob("wayland-*")), "private display")
            env["WAYLAND_DISPLAY"] = str(next(p for p in root.glob("wayland-*") if p.is_socket()))
            wait_for(lambda: any(root.glob("sway-ipc*.sock")), "private compositor socket")
            sway = ["swaymsg", "-s", str(next(root.glob("sway-ipc*.sock")))]
            for name in ("source", "target"):
                # Capture only bytes received as keyboard input by each terminal.
                start(["foot", "-c", "/dev/null", "-a", name, "sh", "-c",
                       'stty -icanon -echo && exec cat > "$1"', "sh", root / name])
                wait_for((root / name).is_file, name + " terminal")
            for mode in ("stream", "final"):
                subprocess.run([*sway, '[app_id="source"] focus'], env=env, check=True,
                               stdout=subprocess.DEVNULL)
                target = root / "target"
                offset = target.stat().st_size
                log = root / (mode + ".log")
                stdout = root / (mode + ".stdout")
                cmd = [binary, "-d", model, "--language", "it", "--type", "--toggle"]
                if mode == "stream":
                    cmd.append("--stream")
                client = start(cmd, stack.enter_context(stdout.open("wb")),
                               stack.enter_context(log.open("wb")))
                wait_for(lambda: "Recording." in log.read_text(), "recorder startup", timeout=60)
                subprocess.run([*sway, '[app_id="target"] focus'], env=env, check=True,
                               stdout=subprocess.DEVNULL)
                player = start(["pw-play", "--target", "dictation-test-in", clip])
                if mode == "stream":
                    wait_for(lambda: target.stat().st_size > offset, "live typing", timeout=60)
                assert player.wait(timeout=30) == 0
                if mode == "final":
                    assert target.stat().st_size == offset
                subprocess.run(cmd, check=True, env=env, timeout=5)
                assert client.wait(timeout=60) == 0, log.read_text()
                wait_for(lambda: b"estorsion" in target.read_bytes()[offset:].lower(), "last words")
                text = target.read_bytes()[offset:].decode().lower()
                assert text.count("bambini") == 1 and len(text) > 49, text
                assert "\n" not in text and "\t" not in text
                assert not (root / "source").read_bytes() and not stdout.read_bytes()
            # Keep the writer alive across fragments and change focus between writes.
            # Include more unique characters than one keymap and a run longer than its event buffer.
            marker = root / "probe-ready"
            probe = start([args.wayland.resolve()], stdout=stack.enter_context(marker.open("wb")),
                          stdin=subprocess.PIPE)
            wait_for(lambda: marker.stat().st_size > 0, "typing probe")
            for name, fragment in (("source", "È già "), ("target", "caffè! "),
                                   ("target", "sì " * 120), ("source", "東京\nqui\t"),
                                   ("target", "".join(chr(i) for i in range(32, 127)))):
                subprocess.run([*sway, f'[app_id="{name}"] focus'], env=env, check=True,
                               stdout=subprocess.DEVNULL)
                field = root / name
                expected = field.read_bytes() + fragment.replace("\n", " ").replace("\t", " ").encode()
                probe.stdin.write(fragment.encode() + b"\0")
                probe.stdin.flush()
                wait_for(lambda: field.read_bytes() == expected, "exact fragment at cursor")
            probe.stdin.close()
            assert probe.wait(timeout=5) == 0
            print("Live and final text, focus changes and exact Unicode fragments passed")
            return

        clients = []
        for name, extra in (("final", ["-S", "3", "-W", "1"]), ("live", ["--stream", "--toggle"]),
                            ("pause", ["--stream", "-S", "35"])):
            output = root / name
            log = root / (name + ".log")
            out = stack.enter_context(output.open("wb"))
            err = stack.enter_context(log.open("wb"))
            client = start([binary, "-d", model, "--language", "it", *extra], out, err)

            def ready():
                if client.poll() is not None:
                    raise RuntimeError(log.read_text())
                return "Recording." in log.read_text()

            wait_for(ready, "recorder startup", timeout=60)
            clients.append(client)

        player = start(["pw-play", "--target", "dictation-test-in", clip])
        wait_for(lambda: (root / "live").stat().st_size > 0, "streaming text", timeout=60)
        player.wait(timeout=30)
        assert player.returncode == 0
        # A pause in this 10-second recording must produce text before the
        # 35-second maximum, while the microphone remains open.
        wait_for(lambda: (root / "pause").stat().st_size > 0, "speech pause", timeout=10)
        assert (root / "final").read_bytes() == b"", "Default mode emitted text before SIGINT"
        # Stopping through a shortcut needs neither a model reload nor a display connection.
        subprocess.run([binary, "-d", root / "missing-model", "--type", "--toggle"],
                       env=env, check=True, timeout=5)
        assert clients[1].wait(timeout=60) == 0, (root / "live.log").read_text()
        for independent in (clients[0], clients[2]):
            assert independent.poll() is None
            independent.send_signal(signal.SIGINT)
        for client, name in zip(clients, ("final", "live", "pause")):
            assert client.wait(timeout=60) == 0, (root / (name + ".log")).read_text()
            text = (root / name).read_text().lower()
            assert "bambini" in text and "estorsion" in text and text.endswith("\n"), text
    print("Microphone capture, streaming, final output, SIGINT and toggle passed")


if __name__ == "__main__":
    main()
