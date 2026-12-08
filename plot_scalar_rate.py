#!/usr/bin/env python3
"""Read a JSON file of scaler samples and plot the average count per channel.

Usage: python plot_scaler_avg.py input.json -o plot.png
"""
import argparse
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def load_counts(path):
    """Return {channel(int): [counts across samples]}."""
    with open(path) as f:
        data = json.load(f)

    counts = defaultdict(list)
    for sample in data["samples"]:
        for ch, val in sample["scaler_counts"].items():
            counts[int(ch)].append(val)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="path to input JSON file")
    parser.add_argument("-o", "--output", default="scaler_avg.png",
                        help="output plot file name (default: scaler_avg.png)")
    args = parser.parse_args()

    counts = load_counts(args.input)

    channels = sorted(counts)  # numeric order: 0, 1, 10, 11, 12 ...
    means = [np.mean(counts[ch]) for ch in channels]
    stds = [np.std(counts[ch]) for ch in channels]

    for ch, m, s in zip(channels, means, stds):
        print(f"Channel {ch:>3}: mean = {m:8.2f}  std = {s:7.2f}  (n={len(counts[ch])})")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(channels, means, yerr=stds, fmt="o", color="steelblue",
                ecolor="gray", capsize=4, markersize=6)
    ax.set_xticks(channels)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Average scaler count")
    ax.set_title("Average scaler count per channel (error bars = 1 std dev)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()