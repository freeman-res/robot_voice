#!/usr/bin/env python3
"""Project-local runtime wrapper; does not install packages or change the OS."""
import argparse
import json
import os
import platform
import signal
import sys
from pathlib import Path

from runtime_config import ROOT, configure

PID_FILE = ROOT / ".voice-runtime.pid"


def proc_identity(pid):
    """Linux process start time, immune to PID reuse."""
    try:
        content = Path("/proc/{}/stat".format(pid)).read_text()
        return content[content.rfind(")") + 2:].split()[19]
    except (OSError, IndexError):
        return None


def is_jetson():
    try:
        board = Path("/proc/device-tree/model").read_text().lower()
    except OSError:
        return False
    return platform.machine().lower() == "aarch64" and "orin nx" in board


def stop():
    try:
        record = json.loads(PID_FILE.read_text())
    except FileNotFoundError:
        print("Voice runtime is not running.")
        return 0
    except (ValueError, OSError):
        print("Invalid runtime PID file; refusing to signal any process.", file=sys.stderr)
        return 1
    pid = record.get("pid")
    if type(pid) is not int or pid <= 1 or not record.get("start"):
        return 1
    if proc_identity(pid) != record["start"]:
        print("Stale PID file; no signal sent.")
        return 1
    try:
        cmd = Path("/proc/{}/cmdline".format(pid)).read_bytes().split(b"\0")
        cwd = Path("/proc/{}/cwd".format(pid)).resolve()
        if cwd != ROOT or not any(Path(os.fsdecode(c)).name == "voice_runtime.py" for c in cmd) or b"run" not in cmd:
            raise ValueError("PID is not this project's runtime")
        os.kill(pid, signal.SIGINT)
    except (OSError, ValueError) as exc:
        print("Refusing/failed to stop: {}".format(exc), file=sys.stderr)
        return 1
    print("Requested graceful shutdown of PID {}.".format(pid))
    return 0


def run():
    configure()
    if os.environ["VOICE_ENGINE_AUDIO"] == "g1" and not is_jetson():
        print("G1 mode must run on PC2 Jetson Orin NX. Local test: VOICE_ENGINE_AUDIO=local.", file=sys.stderr)
        return 1
    if platform.system() != "Linux":
        print("Deployment wrapper requires Linux; use unit tests on Windows.", file=sys.stderr)
        return 1
    from validate_runtime import check
    if check():
        return 1
    import fcntl
    os.chdir(str(ROOT))
    lock = (ROOT / ".voice-runtime.lock").open("a+")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Voice runtime already running.", file=sys.stderr)
            return 1
        PID_FILE.write_text(json.dumps({"pid": os.getpid(), "start": proc_identity(os.getpid())}))
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            from main import main
            main()
            return 0
        except KeyboardInterrupt:
            return 0
        finally:
            PID_FILE.unlink(missing_ok=True)
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "stop", "check"))
    args = parser.parse_args()
    if args.command == "run":
        return run()
    if args.command == "stop":
        return stop()
    configure()
    from validate_runtime import check
    return check()


if __name__ == "__main__":
    sys.exit(main())
