"""Reproduce every result: machine ceilings, model, timed calls, results file and figure."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from decode_attention_benchmark.benchmark import Settings, run_benchmark  # noqa: E402
from decode_attention_benchmark.plotting import plot_results  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, help="default: results, or results/quick")
parser.add_argument("--quick", action="store_true", help="three cache lengths, fewer samples")
parser.add_argument("--threads", type=int, nargs="+", help="thread counts to measure")

if __name__ == "__main__":
    arguments = parser.parse_args()
    settings = Settings(thread_counts=tuple(sorted(set(arguments.threads or []))))
    if arguments.quick:
        settings.cache_lengths = (128, 1024, 8192)
        settings.min_repeats, settings.target_seconds, settings.ceiling_samples = 3, 0.1, 3
    results = Path(__file__).resolve().parent / "results"
    arguments.output = arguments.output or (results / "quick" if arguments.quick else results)
    document = run_benchmark(settings)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "results.json").write_text(json.dumps(document, indent=2) + "\n")
    plot_results(document, arguments.output / "roofline.png")
    failures = sum(not record["within_tolerance"] for record in document["configurations"])
    print(f"wrote results.json and roofline.png to {arguments.output}")
    print(f"failed plausibility checks: {len(document['checks']['violations'])}")
    print(f"configurations outside the stated tolerance: {failures}")
    sys.exit(1 if failures else 0)
