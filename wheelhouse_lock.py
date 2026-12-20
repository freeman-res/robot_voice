#!/usr/bin/env python3
"""Create a hashed lock from an explicitly prepared target-specific wheelhouse.

Does not download or install anything. Dependency completeness is verified by pip
on the target; one selected wheel per distribution is required.
"""
import argparse
import hashlib
import re
import zipfile
from email import message_from_bytes
from pathlib import Path


def build_lock(wheelhouse):
    wheels = sorted(Path(wheelhouse).glob("*.whl"))
    if not wheels:
        raise ValueError("Empty wheelhouse")
    entries = {}
    for wheel in wheels:
        plat = wheel.stem.rsplit("-", 1)[-1]
        if not (plat == "any" or "aarch64" in plat):
            raise ValueError("Not a Linux ARM64/universal wheel: " + wheel.name)
        with zipfile.ZipFile(wheel) as archive:
            names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise ValueError("Invalid wheel metadata: " + wheel.name)
            metadata = message_from_bytes(archive.read(names[0]))
        name, version = metadata.get("Name"), metadata.get("Version")
        if not name or not version or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not re.fullmatch(r"[A-Za-z0-9_.+!-]+", version):
            raise ValueError("Invalid distribution metadata: " + wheel.name)
        key = re.sub(r"[-_.]+", "-", name.lower())
        if key in entries:
            raise ValueError("Multiple wheels for " + key)
        digest = hashlib.sha256()
        with wheel.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        entries[key] = "{}=={} --hash=sha256:{}".format(name, version, digest.hexdigest())
    return "\n".join(entries[k] for k in sorted(entries)) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("--out", type=Path, default=Path("requirements.lock"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Lock exists; refusing to overwrite. Use a new path.")
    args.out.write_text(build_lock(args.wheelhouse), encoding="utf-8")
    print("Lock written. Validate dependency completeness and compatibility on PC2.")
