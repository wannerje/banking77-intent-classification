"""Draw the two graphs of the README from the saved runs.

In: the run files in runs/ (3 seeds per model, mean pooling, MLP head) and the latency
pass in runs/latency-adapters/latency.csv (scripts/benchmark_latency.py --adapters).
Out: figures/frozen-vs-finetuned.svg and figures/accuracy-vs-speed.svg.
Also prints the numbers behind them. Uses only the standard library: run with
`uv run scripts/plot_readme.py`.
"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

OUT = Path("figures")
SEEDS = {1234, 1, 2}
GPU = "RTX PRO 5000"  # only runs done on it are used, so that all of them are comparable

MODELS = {
    "google-bert/bert-large-cased": "BERT-large",
    "microsoft/deberta-v3-large": "DeBERTa-v3-large",
    "Qwen/Qwen3-0.6B-Base": "Qwen3-0.6B",
    "Qwen/Qwen3-1.7B-Base": "Qwen3-1.7B",
    "Qwen/Qwen3-4B-Base": "Qwen3-4B",
    "Qwen/Qwen3-8B-Base": "Qwen3-8B",
}
LATENCY = Path("runs/latency-adapters/latency.csv")
# precision each model is fine-tuned in with LoRA, as written in latency.csv
DTYPE = {"BERT-large": "float32", "DeBERTa-v3-large": "float32"}  # Qwen3: bfloat16

WIDTH = 800
INK, MUTED, GRID, BG = "#1f2933", "#66727f", "#e3e7eb", "#ffffff"
BLACK, BLUE = "#111111", "#257de0"  # gain graph: frozen, LoRA


def load(approach, gpu):
    """Return {model name: {seed: run}} for the final runs of one approach on one GPU.

    approach: "mlp" (frozen encoder) or "finetune" (LoRA only). If a seed was run twice,
    the latest run is kept.
    """
    found = {}
    for path in sorted(Path("runs").glob("*.json")):
        run = json.loads(path.read_text())
        config, metrics = run.get("config", {}), run.get("metrics", {})
        run_gpu = ((run.get("efficiency") or {}).get("environment") or {}).get("gpu") or ""
        if (config.get("approach") == approach and config.get("pooling") == "mean"
                and config.get("checkpoint") in MODELS and config.get("seed") in SEEDS
                and config.get("num_train") is None and metrics.get("test_acc") is not None
                and gpu in run_gpu
                # BERT and DeBERTa are compared fully fine-tuned, Qwen3 with LoRA
                and (approach == "mlp" or bool(config.get("lora_rank")))):
            found.setdefault(MODELS[config["checkpoint"]], {})[config["seed"]] = run
    return {name: runs for name, runs in found.items() if set(runs) == SEEDS}


def accuracy(runs):
    """{seed: run} -> (mean, sample standard deviation) of the test accuracy, in %."""
    values = [100 * run["metrics"]["test_acc"] for run in runs.values()]
    return mean(values), stdev(values)


def merged_latency():
    """latency.csv -> {model name: median ms per message, batch size 1, without adapters}.

    Merging the LoRA adapters into the weights gives the same layers as the model without
    adapters, so this is the time a merged LoRA model would take.
    """
    found = {}
    with LATENCY.open() as f:
        for row in csv.DictReader(f):
            name, dtype, adapters = row["configuration"].split(" · ")
            if adapters == "no adapters" and dtype == DTYPE.get(name, "bfloat16"):
                found[name] = float(row["p50_ms"])
    return found


def text(x, y, s, size=14, anchor="start", weight=400, fill=INK):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}">{s}</text>')


def line(x1, y1, x2, y2, color, width=1.0):
    return f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{color}" stroke-width="{width}"/>'


def dot(x, y, fill, stroke=BG):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'


def save(name, height, title, parts):
    """Write the SVG; title=None leaves the title out (the README text introduces the graph)."""
    OUT.mkdir(exist_ok=True)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
           f'height="{height}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{WIDTH}" height="{height}" fill="{BG}" rx="10"/>',
           *([text(24, 34, title, 18, weight=700)] if title else []), *parts, "</svg>"]
    (OUT / name).write_text("\n".join(svg) + "\n")
    print(f"Wrote {OUT / name}")


def plot_gain(frozen, finetuned):
    """One row per model: a line from its frozen accuracy to its LoRA accuracy."""
    names = [name for name in MODELS.values() if name in frozen and name in finetuned]
    top, row, left, right = 72, 44, 180, 720  # no title: legend at the top
    bottom = top + row * len(names) - 12

    def x(acc):
        return left + (acc - 80) / (96 - 80) * (right - left)

    parts = [dot(31, 26, BLACK), text(45, 31, "Frozen", fill=MUTED),
             dot(115, 26, BLUE), text(129, 31, "LoRA", fill=MUTED)]
    for tick in range(80, 97, 4):
        parts += [line(x(tick), top - 22, x(tick), bottom, GRID),
                  text(x(tick), bottom + 20, f"{tick}%", 13, "middle", fill=MUTED)]
    for i, name in enumerate(names):
        y = top + row * i
        (before, before_sd), (after, after_sd) = accuracy(frozen[name]), accuracy(finetuned[name])
        parts += [text(24, y + 5, name, 15), line(x(before), y, x(after), y, BLACK, 2),
                  dot(x(before), y, BLACK), dot(x(after), y, BLUE),
                  text(x(before) - 14, y + 5, f"{before:.1f}", 13, "end", fill=MUTED),
                  text(x(after) + 14, y + 5, f"{after:.1f}", 14, weight=700)]
        print(f"{name:18} frozen {before:.2f} ± {before_sd:.2f}   LoRA {after:.2f} ± {after_sd:.2f}"
              f"   gain {after - before:+.2f}")
    save("frozen-vs-finetuned.svg", bottom + 40, None, parts)


def plot_speed(finetuned):
    """LoRA test accuracy (± one standard deviation) against time per message once merged."""
    top, bottom, left, right = 58, 318, 76, 770  # no title: legend at the top
    times = merged_latency()

    def x(ms):
        return left + ms / 45 * (right - left)

    def y(acc):
        return bottom - (acc - 92.5) / (94.5 - 92.5) * (bottom - top)

    parts = [dot(31, 26, BLUE), text(45, 31, "LoRA", fill=MUTED),
             text(right, 31, "Bars: ± standard deviation over 3 seeds", 13, "end", fill=MUTED)]
    for tick in (92.5, 93.0, 93.5, 94.0, 94.5):
        parts += [line(left, y(tick), right, y(tick), GRID),
                  text(left - 10, y(tick) + 5, f"{tick:.1f}%", 13, "end", fill=MUTED)]
    for tick in range(0, 46, 5):
        parts.append(text(x(tick), bottom + 22, str(tick), 13, "middle", fill=MUTED))
    parts.append(text((left + right) / 2, bottom + 46, "Time per message (ms), one at a time, adapters merged into the weights",
                      14, "middle", fill=MUTED))
    for name, runs in finetuned.items():
        (acc, sd), ms = accuracy(runs), times[name]
        color = BLUE
        # labels on the left where the DeBERTa bar or Qwen3-8B would cross them
        side = -1 if name in {"Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"} else 1
        parts += [line(x(ms), y(acc - sd), x(ms), y(acc + sd), color, 2), dot(x(ms), y(acc), color, color),
                  text(x(ms) + 14 * side, y(acc) + 5, name, 14, "start" if side == 1 else "end", 700)]
        print(f"{name:18} {acc:.2f} ± {sd:.2f}   {ms:.1f} ms")
    save("accuracy-vs-speed.svg", bottom + 64, None, parts)


def main():
    frozen, finetuned = load("mlp", GPU), load("finetune", GPU)
    plot_gain(frozen, finetuned)
    plot_speed(finetuned)


if __name__ == "__main__":
    main()
