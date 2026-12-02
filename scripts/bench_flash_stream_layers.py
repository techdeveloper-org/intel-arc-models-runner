"""Measure Flash-Stream layer acquisition against a real GGUF or Ollama blob.

The ring streamer is exercised one layer at a time so the report shows per-layer latency and the
process RSS delta. Values are measured here and nowhere else: no constant is printed, and a
container that cannot be opened is an error rather than a zero.

Examples:
    python scripts/bench_flash_stream_layers.py --container models/qwen-gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf --layers 16
    python scripts/bench_flash_stream_layers.py --container ~/.ollama/models/blobs/sha256-... --slots 3 --json
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _rss_mb() -> float:
    """Return the current process resident set size in megabytes.

    Returns:
        float: RSS in MB, or 0.0 when the platform has no readable RSS.
    """
    try:
        import psutil
    except ImportError:
        return 0.0
    return psutil.Process().memory_info().rss / (1024 * 1024)


def measure(container: Path, layers: int, slots: int) -> dict:
    """Stream each layer through the resident ring buffer and time it.

    Args:
        container: GGUF file or Ollama blob to stream.
        layers: Number of layer acquisitions to time.
        slots: Resident ring-buffer slot count.

    Returns:
        dict: Measured record: per-layer latencies, RSS before and after, and the container size.

    Raises:
        FileNotFoundError: If the container does not exist.
        RuntimeError: If the streamer cannot acquire a layer.
    """
    from arc_runner.engine.flash_stream.weight_streamer import FlashStreamWeightManager

    if not container.is_file():
        raise FileNotFoundError(f"container not found: {container}")

    rss_before = _rss_mb()
    manager = FlashStreamWeightManager(str(container), ring_buffer_slots=slots)
    latencies_ms = []
    try:
        for layer_index in range(layers):
            start = time.perf_counter()
            manager.acquire_layer_weights(layer_index)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
            manager.release_layer_slot(layer_index)
    finally:
        manager.close()
    rss_after = _rss_mb()

    return {
        "schema": "flash_stream_layer_bench.v1",
        "container": str(container),
        "container_bytes": container.stat().st_size,
        "ring_slots": slots,
        "layers_measured": len(latencies_ms),
        "layer_latency_ms": {
            "mean": round(statistics.fmean(latencies_ms), 3),
            "median": round(statistics.median(latencies_ms), 3),
            "min": round(min(latencies_ms), 3),
            "max": round(max(latencies_ms), 3),
        },
        "source": "measured",
        "rss_mb_before": round(rss_before, 2),
        "rss_mb_after": round(rss_after, 2),
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "rss_source": "measured" if rss_before else "unavailable",
    }


def main(argv: list | None = None) -> int:
    """Run the layer benchmark and print or write the measured record.

    Args:
        argv: Optional argument list.

    Returns:
        int: Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--container", required=True, help="GGUF file or Ollama blob to stream")
    parser.add_argument("--layers", type=int, default=16, help="Layers to time (default: 16)")
    parser.add_argument("--slots", type=int, default=3, help="Ring-buffer slots (default: 3)")
    parser.add_argument("--out", help="Write the JSON record to this path as well")
    parser.add_argument("--json", action="store_true", help="Print the JSON record instead of a table")
    args = parser.parse_args(argv)

    record = measure(Path(args.container).expanduser(), args.layers, args.slots)
    text = json.dumps(record, indent=2)
    if args.json:
        print(text)
    else:
        print(f"container      : {record['container']} ({record['container_bytes'] / 1024 / 1024:.1f} MB)")
        print(f"ring slots     : {record['ring_slots']}")
        print(f"layers measured: {record['layers_measured']}")
        for key in ("mean", "median", "min", "max"):
            print(f"layer {key:7s}: {record['layer_latency_ms'][key]:.3f} ms")
        print(f"RSS before/after: {record['rss_mb_before']:.2f} / {record['rss_mb_after']:.2f} MB (delta {record['rss_delta_mb']:+.2f})")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
