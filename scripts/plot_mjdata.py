#!/usr/bin/env python3
"""Plot time-series curves from a CSV recorded by the C++ simulation.

Input CSV format (written by src/main_inspect.cpp):
    time,qpos_0,qpos_1,...,qpos_<nq-1>,qvel_0,...,qvel_<nv-1>

Examples:
    python3 scripts/plot_mjdata.py
    python3 scripts/plot_mjdata.py --csv build/sim_data.csv --fields "qpos[0:3],qvel[0:3]"
    python3 scripts/plot_mjdata.py --fields "qpos[7:19],qvel[6:18]" --out build/joints.png
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless (no display required)
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "build" / "sim_data.csv"

# 形如 "qpos"、"ctrl"、"qpos[0:3]"、"qvel[0]"
FIELD_RE = re.compile(r"^\s*([A-Za-z_]\w*)(?:\[(\d*):(\d*)\]|\[(\d+)\])?\s*$")


def resolve_input(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def parse_field(spec: str):
    """Return (member_name, slice_or_None)."""
    m = FIELD_RE.match(spec)
    if not m:
        raise SystemExit(f"Bad field spec: {spec!r} (examples: qpos, qpos[0:3], qvel[0])")
    name = m.group(1)
    if m.group(4) is not None:
        idx = int(m.group(4))
        return name, slice(idx, idx + 1)
    if m.group(2) is not None or m.group(3) is not None:
        start = int(m.group(2)) if m.group(2) else None
        end = int(m.group(3)) if m.group(3) else None
        return name, slice(start, end)
    return name, None


def load_csv(path: Path):
    """Load CSV with header -> dict of column name -> numpy array."""
    if not path.exists():
        raise SystemExit(f"CSV not found: {path} (run ./build/main_inspect first)")
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [list(map(float, row)) for row in reader if row]
    data = np.asarray(rows, dtype=float).reshape(len(rows), len(header))
    return {name: data[:, i] for i, name in enumerate(header)}


def select_columns(data: dict, name: str, sl):
    """Map spec like 'qpos[0:3]' to CSV columns qpos_0, qpos_1, qpos_2."""
    if sl is not None:
        start = 0 if sl.start is None else sl.start
        stop = start + 1 if sl.stop is None else sl.stop
        cols = []
        for idx in range(start, stop):
            col = f"{name}_{idx}"
            if col not in data:
                raise SystemExit(f"Column {col!r} not found in CSV")
            cols.append(col)
        return cols
    # 没写切片：选所有 name_<数字> 列，按数字排序
    prefix = name + "_"
    cols = [c for c in data if c.startswith(prefix) and c[len(prefix):].isdigit()]
    cols.sort(key=lambda c: int(c[len(prefix):]))
    if not cols:
        raise SystemExit(f"No columns starting with {prefix!r} in CSV")
    return cols


def plot(data, selected, out_path: Path, title: str):
    time = data["time"]
    n = len(selected)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.8 * n), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, (spec, cols) in zip(axes, selected):
        for col in cols:
            ax.plot(time, data[col], label=col, linewidth=1.2)
        ax.set_ylabel(spec)
        ax.set_title(spec)
        ax.grid(True, alpha=0.3)
        if len(cols) > 1:
            ax.legend(loc="upper right", ncol=min(len(cols), 5), fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="input CSV written by the C++ program (default: build/sim_data.csv)")
    ap.add_argument("--fields", default="qpos[0:3],qvel[0:3]",
                    help='comma-separated members to plot, e.g. "qpos[0:3],qvel[0:3]"')
    ap.add_argument("--out", default=str(PROJECT_ROOT / "build" / "sim_plot.png"), help="output PNG path")
    args = ap.parse_args()

    csv_path = resolve_input(args.csv)
    data = load_csv(csv_path)

    selected = []
    for spec in (s.strip() for s in args.fields.split(",") if s.strip()):
        name, sl = parse_field(spec)
        selected.append((spec, select_columns(data, name, sl)))

    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = (Path.cwd() / out).resolve()

    plot(data, selected, out, title=f"{csv_path.name}  ({len(data['time'])} samples, {data['time'][-1]:.3f} s)")
    print(f"saved plot: {out}")


if __name__ == "__main__":
    main()
