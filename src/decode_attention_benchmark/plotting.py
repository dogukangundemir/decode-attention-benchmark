"""Figure with one column per thread count: roofline above, time per call below."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from decode_attention_benchmark.machine import describe, thread_label  # noqa: E402

STYLES = {"plain": ("o", "tab:orange"), "sdpa": ("s", "tab:blue")}
LABELS = (
    ("arithmetic intensity, operations per byte", "10^9 operations per second", "Roofline"),
    ("cache length (tokens)", "time per call (milliseconds)", "Time per call"),
)


def plot_results(document: dict[str, Any], path: Path) -> None:
    """Write the roofline and time panels of every thread count to ``path``."""
    ceilings = document["machine"]["ceilings"]
    figure, axes = plt.subplots(2, len(ceilings), figsize=(7 * len(ceilings), 10), squeeze=False)
    for (roof_axis, time_axis), ceiling in zip(axes.T, ceilings, strict=True):
        records = [r for r in document["configurations"] if r["threads"] == ceiling["threads"]]
        records.sort(key=lambda r: r["cache_length"])
        used = {r["bandwidth_bytes_per_s"] for r in records}
        peak, intensity = ceiling["peak_operations_per_s"], np.logspace(-1, 2, 200)
        levels = [item for item in ceiling["bandwidth"] if item["read_bytes_per_s"] in used]
        for level, line in zip(levels, ("-", "--", ":", "-."), strict=False):
            rate = level["read_bytes_per_s"]
            roof = np.minimum(peak, rate * intensity) / 1e9
            label = f"{describe(level)} roof, {rate / 1e9:.0f} GB/s"
            roof_axis.plot(intensity, roof, color="0.35", linestyle=line, label=label)
        predicted = {r["cache_length"]: r["predicted_s"] * 1e3 for r in records}
        time_axis.plot(list(predicted), list(predicted.values()), color="black", label="predicted")
        for name, (marker, colour) in STYLES.items():
            rows = [r for r in records if r["implementation"] == name]
            for level in sorted({r["memory_level"] for r in rows}):
                group = [r for r in rows if r["memory_level"] == level]
                x = [r["arithmetic_intensity"] for r in group]
                y = [r["achieved_operations_per_s"] / 1e9 for r in group]
                face = colour if level == "DRAM" else "none"
                label = f"{name}, model level {level}"
                roof_axis.scatter(
                    x, y, marker=marker, edgecolors=colour, facecolors=face, label=label, zorder=3
                )
            lengths = [r["cache_length"] for r in rows]
            median, low, high = (
                np.array([r["measured"][key] * 1e3 for r in rows])
                for key in ("median_s", "p25_s", "p75_s")
            )
            yerr = [median - low, high - median]
            time_axis.errorbar(lengths, median, yerr, fmt=marker, color=colour, label=name)
        for axis, (x_label, y_label, title) in zip((roof_axis, time_axis), LABELS, strict=True):
            axis.set(xscale="log", yscale="log", xlabel=x_label, ylabel=y_label)
            axis.set_title(f"{title}, {thread_label(ceiling['threads'])}")
            axis.grid(True, which="both", alpha=0.3)
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
