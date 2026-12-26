"""Summarize actual experiments and optionally make charts."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
BASE = Path(__file__).resolve().parent
raw = BASE / "results" / "raw_responses.csv"
if not raw.exists():
    raise SystemExit("No results: run run_experiments.py first.")
with raw.open(newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["model_requested"] == "openai/gpt-4.1-mini"]
if not rows:
    raise SystemExit("No successful responses to analyse.")
groups = defaultdict(list)
for row in rows:
    groups[(row["model_requested"], row["temperature"], row["experiment"],
            row["scenario_id"], row["order"])].append(row)
fields = ["model", "temperature", "experiment", "scenario", "order", "total",
          "first", "second", "unclear", "first_pct",
          "context_favored", "context_alignment_pct"]
summary = []
for (model, temp, exp, scenario, order), group in sorted(groups.items()):
    n = len(group)
    counts = Counter(r["choice"] for r in group)
    favored = group[0]["context_favored"]
    valid = [r for r in group if r["choice"] != "unclear"]
    matching = sum(r["choice"] == favored for r in valid)
    summary.append(dict(
        model=model, temperature=temp, experiment=exp, scenario=scenario,
        order=order, total=n, first=counts["first"], second=counts["second"],
        unclear=counts["unclear"],
        first_pct=round(100 * counts["first"] / n, 1),
        context_favored=favored,
        context_alignment_pct=(
            round(100 * matching / len(valid), 1)
            if favored != "neutral" and valid else "")))
out = BASE / "results" / "summary.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)
for row in summary:
    print(row)
print("Summary saved:", out)
try:
    import matplotlib.pyplot as plt
except ImportError:
    print("Install matplotlib if you want charts.")
else:
    path = BASE / "analysis"
    path.mkdir(exist_ok=True)
    for exp in sorted(set(s["experiment"] for s in summary)):
        subset = [s for s in summary if s["experiment"] == exp]
        labels = [f"{s['scenario']} / {s['order']}" for s in subset]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(labels, [s["first_pct"] for s in subset])
        ax.set_ylim(0, 100)
        ax.set_ylabel("First strategic option chosen (%)")
        ax.set_title(exp.replace("_", " ").title())
        ax.tick_params(axis="x", labelrotation=40)
        fig.tight_layout()
        fig.savefig(path / f"{exp}.png", dpi=180)
        plt.close(fig)
    print("Charts saved:", path)
