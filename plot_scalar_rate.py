#!/usr/bin/env python3
"""Read a JSON file of scaler samples and plot the average count per channel.

Usage: python plot_scaler_avg.py data.json
"""
import json
import sys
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
    path = sys.argv[1] if len(sys.argv) > 1 else "data.json"
    counts = load_counts(path)

    channels = sorted(counts)  # numeric order: 0, 1, 10, 11, 12 ...
    means = [np.mean(counts[ch]) for ch in channels]
    stds = [np.std(counts[ch]) for ch in channels]

    for ch, m, s in zip(channels, means, stds):
        print(f"Channel {ch:>3}: mean = {m:8.2f}  std = {s:7.2f}  (n={len(counts[ch])})")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(channels))
    ax.bar(x, means, yerr=stds, capsize=4, color="steelblue", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(channels)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Average scaler count")
    ax.set_title("Average scaler count per channel (error bars = 1 std dev)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()