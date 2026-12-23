"""Edge latency/throughput benchmark (Q4) and impaired-backhaul transfer harness (Q5)."""

import argparse
import hashlib
import io
import os
import socket
import threading
import time
from typing import Tuple

import numpy as np
import torch

from models.echo_net import TrafficDataset, TrafficUnifiedEngine


def measure_collection_latency(dataset: TrafficDataset, tmax: float = 5.0) -> Tuple[float, float, float]:
    """Compute P50/P95/P99 packet-arrival collection time from packet 1 to trigger (L=30 or T_max)."""
    # seq[:, :, 0] holds inter-arrival times (IAT) for the first L=30 packets
    flow_collection_sec = np.clip(dataset.seqs[:, :, 0].sum(dim=1).numpy(), 0.0, tmax)
    p50, p95, p99 = np.percentile(flow_collection_sec, [50, 95, 99])
    return float(p50), float(p95), float(p99)


def benchmark_inference_latency(
    model: TrafficUnifiedEngine,
    device: str,
    batch_size: int = 16,
    num_warmup: int = 20,
    num_iters: int = 200,
    target_rate: float = 2000.0,
) -> dict:
    """Measure batch inference latency (P50/P95/P99), amortized latency, and queue wait."""
    model.eval()
    dummy_seq = torch.randn(batch_size, 30, 3, device=device)
    dummy_stat = torch.randn(batch_size, 50, device=device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_seq, dummy_stat, return_cos=True)
        if "cuda" in device:
            torch.cuda.synchronize()

        lat_ms = []
        for _ in range(num_iters):
            t0 = time.perf_counter()
            _ = model(dummy_seq, dummy_stat, return_cos=True)
            if "cuda" in device:
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(lat_ms)
    # Micro-batch queueing delay at target_rate flows/s: Uniform[0, (B-1)/rate]
    max_queue_ms = ((batch_size - 1) / max(1.0, target_rate)) * 1000.0
    p50_inf, p95_inf, p99_inf = np.percentile(lat_arr, [50, 95, 99])
    throughput = (batch_size * 1000.0) / float(lat_arr.mean())

    return {
        "batch_lat_p50_ms": float(p50_inf),
        "batch_lat_p95_ms": float(p95_inf),
        "batch_lat_p99_ms": float(p99_inf),
        "per_flow_ms": float(lat_arr.mean() / batch_size),
        "throughput_flows_s": throughput,
        "batch_queue_p50_ms": 0.5 * max_queue_ms,
        "batch_queue_p99_ms": 0.99 * max_queue_ms,
    }


def benchmark_tcp_control_plane(
    uplink_bytes: int = 1_792_000,   # 3,200 flows * 140 FP32 values = 1.71 MB
    downlink_bytes: int = 215_600,   # 140*384*4 + 140*4 = 210.6 KB
    host: str = "127.0.0.1",
    port: int = 18999,
) -> dict:
    """Measure TCP upload/download transfer time & SHA-256 verified atomic swap overhead (Q5).

    Run Linux `tc qdisc add dev lo root netem rate ... delay ... loss ...` before executing
    this function to profile impaired backhaul behavior.
    """
    up_payload = os.urandom(uplink_bytes)
    down_payload = os.urandom(downlink_bytes)
    down_sha = hashlib.sha256(down_payload).digest()

    server_ready = threading.Event()
    server_stats = {}

    def _cloud_server():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(1)
            server_ready.set()
            conn, _ = srv.accept()
            with conn:
                recvd = 0
                while recvd < uplink_bytes:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    recvd += len(chunk)
                server_stats["uplink_received"] = recvd
                conn.sendall(down_sha + down_payload)

    th = threading.Thread(target=_cloud_server, daemon=True)
    th.start()
    server_ready.wait()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
        cli.connect((host, port))
        t_up0 = time.perf_counter()
        cli.sendall(up_payload)
        t_up = time.perf_counter() - t_up0

        t_dn0 = time.perf_counter()
        buf = bytearray()
        expected = 32 + downlink_bytes
        while len(buf) < expected:
            chunk = cli.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
        t_down = time.perf_counter() - t_dn0

    t_swap0 = time.perf_counter()
    verified = hashlib.sha256(buf[32:]).digest() == bytes(buf[:32])
    _ = io.BytesIO(buf[32:])  # Simulate shadow-buffer staging + pointer swap
    t_swap_ms = (time.perf_counter() - t_swap0) * 1000.0
    th.join(timeout=2.0)

    return {
        "uplink_bytes": uplink_bytes,
        "downlink_bytes": downlink_bytes,
        "t_up_s": t_up,
        "t_down_s": t_down,
        "t_swap_ms": t_swap_ms,
        "sha256_verified": verified,
    }


def main():
    parser = argparse.ArgumentParser(description="ECHO Edge Latency & Backhaul Benchmark")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional model checkpoint")
    parser.add_argument("--test_dir", type=str, default="", help="Optional feature dir for collection latency")
    parser.add_argument("--num_classes", type=int, default=180)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--target_rate", type=float, default=2000.0)
    parser.add_argument("--tmax", type=float, default=5.0)
    parser.add_argument("--run_backhaul", action="store_true", help="Run local TCP control-plane transfer test")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = TrafficUnifiedEngine(num_classes=args.num_classes).float().to(args.device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=args.device, weights_only=False), strict=False)

    inf = benchmark_inference_latency(model, args.device, args.batch_size, target_rate=args.target_rate)
    print("=== Edge Inference & Queueing Latency (Q4) ===")
    for k, v in inf.items():
        print(f"  {k}: {v:.3f}")

    if args.test_dir and os.path.exists(args.test_dir):
        ds = TrafficDataset(args.test_dir)
        p50, p95, p99 = measure_collection_latency(ds, tmax=args.tmax)
        print(f"  collection_time_s (P50 / P95 / P99): {p50:.3f}s / {p95:.3f}s / {p99:.3f}s")

    if args.run_backhaul:
        bh = benchmark_tcp_control_plane()
        print("\n=== Control-Plane TCP Transfer & Verified Swap (Q5) ===")
        for k, v in bh.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
