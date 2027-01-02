#!/usr/bin/env python3
"""Benchmark opcional de PyTorch CPU (batch=1, 1 hilo) en proceso separado.

Se ejecuta de forma independiente a bench_inference para medir tanto la latencia
(p50/p95/p99/max) como el Peak RSS real del proceso Python + PyTorch sin
contaminar la huella de memoria del binario C++.
"""

from __future__ import annotations

import resource
import sys
import time

import torch
import torch.nn as nn


ARCHS = [
    ("MLP Control (Tiny)", (16, 64, 64, 4), 2000, 20000),
    ("MLP Sensores (Compact)", (32, 128, 128, 8), 1000, 10000),
    ("MLP Denso (Medium)", (128, 256, 256, 16), 500, 5000),
]


def read_rss_mb() -> tuple[float, float]:
    cur_kb = -1.0
    peak_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        peak_kb /= 1024.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    cur_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak_kb = float(line.split()[1])
    except OSError:
        pass
    return cur_kb / 1024.0, peak_kb / 1024.0


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)

    print(f"PyTorch {torch.__version__} — Benchmark CPU (batch=1, 1 hilo, inference_mode)")

    sink = 0.0
    for label, (d0, d1, d2, d3), warmup, iters in ARCHS:
        model = nn.Sequential(
            nn.Linear(d0, d1),
            nn.ReLU(),
            nn.Linear(d1, d2),
            nn.ReLU(),
            nn.Linear(d2, d3),
        ).eval()

        pool = [torch.randn(1, d0, dtype=torch.float32) for _ in range(64)]

        with torch.inference_mode():
            for i in range(warmup):
                out = model(pool[i % 64])
                sink += float(out[0, 0])

            samples_us: list[float] = []
            for i in range(iters):
                t0 = time.perf_counter_ns()
                out = model(pool[i % 64])
                t1 = time.perf_counter_ns()
                sink += float(out[0, 0])
                samples_us.append((t1 - t0) / 1000.0)

        samples_us.sort()
        n = len(samples_us) - 1
        p50 = samples_us[int(0.50 * n)]
        p95 = samples_us[int(0.95 * n)]
        p99 = samples_us[int(0.99 * n)]
        vmax = samples_us[-1]
        print(
            f"  {label:24s} ({d0}->{d1}->{d2}->{d3}) | "
            f"p50={p50:7.2f} us | p95={p95:7.2f} us | "
            f"p99={p99:7.2f} us | max={vmax:8.2f} us"
        )

    cur_mb, peak_mb = read_rss_mb()
    print(f"\nMemoria del proceso Python+PyTorch (RSS actual / pico VmHWM): {cur_mb:.2f} MB / {peak_mb:.2f} MB")
    print(f"Checksum anti-DCE: {sink:.3f}")


if __name__ == "__main__":
    main()
