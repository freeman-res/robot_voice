#!/usr/bin/env python3
"""Passive packet-count test. No recording RPC, playback, or file creation."""
import argparse
import os
import socket
import time
from runtime_config import configure


def probe(group, port, local_ip, seconds):
    counts = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", port))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                        socket.inet_aton(group) + socket.inet_aton(local_ip))
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sock.settimeout(min(0.5, max(0.01, end - time.monotonic())))
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            entry = counts.setdefault(addr[0], [0, 0, 0])
            entry[0] += 1
            entry[1] += len(data)
            entry[2] += len(data) % 2
    return counts


def main():
    configure()
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--group", default=os.environ["VOICE_ENGINE_MIC_MULTICAST_GROUP"])
    p.add_argument("--port", type=int, default=int(os.environ["VOICE_ENGINE_MIC_MULTICAST_PORT"]))
    p.add_argument("--local-ip", default=os.environ["VOICE_ENGINE_MIC_LOCAL_IP"])
    args = p.parse_args()
    if not 0 < args.seconds <= 60:
        p.error("seconds must be in (0, 60]")
    results = probe(args.group, args.port, args.local_ip, args.seconds)
    for ip, (packets, size, odd) in sorted(results.items()):
        print("{}: {} packets; {} bytes; {:.0f} B/s; {} odd-length packets".format(ip, packets, size, size / args.seconds, odd))
    if not results:
        print("No packets received. Do not stop factory services; verify interface and audio source.")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
