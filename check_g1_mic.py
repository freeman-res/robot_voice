"""Passive G1 PCM probe for PC2. Only Python 3.8 stdlib, no audio written."""
import argparse
import array
import math
import socket
import sys
import time


class Level:
    def __init__(self):
        self.packets = self.bad = self.samples = self.peak = self.energy = 0

    def add(self, data):
        self.packets += 1
        if not data or len(data) % 2:
            self.bad += 1
            return
        pcm = array.array('h', data)
        if sys.byteorder != "little":
            pcm.byteswap()
        self.samples += len(pcm)
        self.energy += sum(v*v for v in pcm)
        self.peak = max(self.peak, max(map(abs, pcm)))

    def report(self):
        rms = math.sqrt(self.energy / max(1, self.samples))
        return "packets={} odd/empty={} peak={} RMS={:.1f}".format(
            self.packets, self.bad, self.peak, rms)


def summarize(stats, expected):
    if not stats:
        return 1, "NO_PACKETS: проверьте IP eth0, подписку и режим Voice Assistant в приложении."
    if expected and expected not in stats:
        return 2, "OTHER_SOURCE: есть данные с другого IP. Проверьте адрес отправителя."
    selected = [stats[expected]] if expected else list(stats.values())
    if not any(item.samples for item in selected):
        return 3, "INVALID_PCM: нет блоков, подходящих для PCM16."
    if not any(item.peak for item in selected):
        return 4, "ZERO_SAMPLES: пакеты приходят, все отсчёты нулевые."
    return 0, "NONZERO: есть сигнал. Сравните RMS в тишине и при речи."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-ip", default="192.168.123.164")
    parser.add_argument("--source", default="192.168.123.161", help="пустая строка — все источники")
    parser.add_argument("--group", default="239.168.123.161")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--seconds", type=int, choices=range(1, 61), default=15, metavar="1..60")
    args = parser.parse_args()
    stats = {}
    if not 0 < args.port < 65536:
        parser.error("port outside 1..65535")
    try:
        addr = socket.inet_aton(args.group)
        if not 224 <= addr[0] <= 239:
            parser.error("not a multicast group")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", args.port))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                            addr + socket.inet_aton(args.local_ip))
            print("Первые 3 секунды — тишина, затем говорите рядом с роботом.", flush=True)
            start = time.monotonic()
            for sec in range(1, args.seconds+1):
                window = {}
                end = start+sec
                while time.monotonic() < end:
                    sock.settimeout(max(.001, end-time.monotonic()))
                    try:
                        data, (host, _) = sock.recvfrom(65535)
                    except socket.timeout:
                        break
                    for bucket in (stats, window):
                        bucket.setdefault(host, Level()).add(data)
                line = " | ".join(ip+" "+v.report() for ip, v in window.items())
                print("{:2d}s {}".format(sec, line or "packets=0"), flush=True)
    except OSError as err:
        print("SOCKET_ERROR:", err, "Проверьте ip -br -4 addr на PC2.")
        return 5
    for ip, v in stats.items():
        print(ip, v.report(), "samples/sec={:.0f}".format(v.samples/args.seconds))
    status, note = summarize(stats, args.source)
    print(note)
    return status


if __name__ == "__main__":
    sys.exit(main())
