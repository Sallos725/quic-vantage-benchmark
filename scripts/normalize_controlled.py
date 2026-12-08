#!/usr/bin/env python3
"""Post-hoc network-agnostic normalizations (turn_shift and per_direction) on controlled captures.

Not in the plan and not pre-registered; written after every main, 4.5 and 4.6 result had been
read. No verdicts. Everything below was fixed before the first run on the main capture.

Each variant maps PPI to PPI in the same units (IPT ms >= 0, direction +-1, size bytes), so all
three classifiers, including the frozen backbone, read it. It uses only the flow's own first
30 packets and constants taken from BASE-train of the same capture point; nothing from the
condition being scored. 4.5 found that delay and jitter change two things at the capture point,
the gaps and the order in which the two directions interleave. One variant targets each:

``turn_shift``   timing kept, the delay estimate removed. For each kind of turnaround (a client
                 packet after a server packet, and a server packet after a client packet) the
                 flow's smallest gap of that kind is subtracted from all its gaps of that kind,
                 and the BASE-train median of that per-flow minimum is added back so the values
                 stay in the range the models were trained on. A delay added to every gap of
                 one kind, as ``add_turnaround_delay`` does at either capture point, cancels
                 exactly. Same-direction gaps, sizes and directions are unchanged.
``per_direction`` interleaving removed. The flow's client packets come first in their order,
                 then its server packets in theirs; each IPT is the time since the previous
                 packet of the same direction (0 for the first of each direction). Which packets
                 are among the first 30 is not changed: under delay that mix itself shifts.

Training, settings search and classifiers are those of ``evaluate_controlled.py main``; each
variant is refitted on its own BASE-train flows (settings chosen anew). Scored on the same flows
as the main analysis, at N and C. The statistic is Macro-F1(variant) - Macro-F1(unprocessed)
on the same flows of each group, with the paired round bootstrap (2,000, seed 0); on BASE-test
it is the cost of the preprocessing. The unprocessed arm must reproduce the committed confusion
matrices, or the script stops.

    uv run python scripts/normalize_controlled.py data/controlled/main --side n

Writes ``<phase>/normalize_result_<side>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_controlled as ec  # noqa: E402
from analyze_controlled_features import Scorer, fit  # noqa: E402

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_MAX_LEN, PPI_SIZE_POS  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

GROUPS = ("BASE-test",) + ec.CONDITIONS
VARIANTS = ("turn_shift", "per_direction")


def _turns(direction: np.ndarray) -> dict[str, np.ndarray]:
    """(N, L) masks of the gaps at position i that are turnarounds of each kind."""
    prev, cur = np.zeros_like(direction), direction
    prev[:, 1:] = direction[:, :-1]
    return {"to_client": (cur > 0) & (prev < 0), "to_server": (cur < 0) & (prev > 0)}


def flow_min_turn_gaps(ppi: np.ndarray) -> dict[str, np.ndarray]:
    """Per flow, the smallest gap of each turnaround kind (NaN if the flow has none)."""
    ipt = ppi[:, PPI_IPT_POS].astype(np.float64)
    return {k: np.where(m.any(1), np.where(m, ipt, np.inf).min(1), np.nan) for k, m in _turns(ppi[:, PPI_DIR_POS]).items()}


def turn_shift(ppi: np.ndarray, offset: dict[str, float]) -> np.ndarray:
    out = ppi.copy()
    ipt = out[:, PPI_IPT_POS].astype(np.float64)
    minima = flow_min_turn_gaps(ppi)
    for kind, mask in _turns(ppi[:, PPI_DIR_POS]).items():
        shift = np.where(np.isnan(minima[kind]), 0.0, minima[kind])[:, None]
        ipt = np.where(mask, ipt - shift + offset[kind], ipt)
    out[:, PPI_IPT_POS] = ipt.astype(ppi.dtype)
    return out


def per_direction(ppi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(ppi)
    direction = ppi[:, PPI_DIR_POS]
    valid = direction != 0
    times = np.cumsum(np.where(valid, ppi[:, PPI_IPT_POS], 0.0).astype(np.float64), axis=1)
    for i in range(len(ppi)):
        k = 0
        for sign in (1.0, -1.0):
            idx = np.flatnonzero(direction[i] == sign)
            if not len(idx):
                continue
            t = times[i, idx]
            n = len(idx)
            out[i, PPI_IPT_POS, k : k + n] = np.diff(t, prepend=t[0])
            out[i, PPI_DIR_POS, k : k + n] = sign
            out[i, PPI_SIZE_POS, k : k + n] = ppi[i, PPI_SIZE_POS, idx]
            k += n
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path)
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    z = np.load(args.phase_dir / f"flows_{args.side}.npz", allow_pickle=False)
    apps = [str(a) for a in z["apps"]]
    n = len(apps)
    main_path = args.phase_dir / f"main_result_{args.side}.json"
    reference = json.loads(main_path.read_text(encoding="utf-8"))
    keep = (z["packets"] >= PPI_MAX_LEN) & ~np.isin(z["dir"], reference["logged_out_sessions"])
    ppi, y, rounds = z["ppi"][keep], z["app"][keep], z["round"][keep]
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])[keep]
    train = group == "BASE-train"
    scorer = Scorer(n)

    minima = flow_min_turn_gaps(ppi[train])
    offset = {k: float(np.nanmedian(v)) for k, v in minima.items()}
    inputs = {"full": ppi, "turn_shift": turn_shift(ppi, offset), "per_direction": per_direction(ppi)}
    report: dict = {"side": args.side, "apps": apps, "turn_offset_ms": offset, "classifiers": {}}
    print(f"{args.phase_dir} (capture {args.side}); turn_shift offsets (BASE-train median of per-flow minimum, ms): {offset}")

    per_round: dict = {}
    chosen: dict = {}
    for variant, x in inputs.items():
        for name, (predict, settings) in fit(x, y, rounds, train, n, args.model_dir).items():
            pred = predict(x)
            per_round[(variant, name)] = {g: scorer.confusions(y[group == g], pred[group == g], rounds[group == g]) for g in GROUPS}
            chosen[(variant, name)] = settings
            if variant == "full":
                for g in GROUPS:
                    if per_round[(variant, name)][g].sum(0).tolist() != reference["classifiers"][name]["groups"][g]["confusion"]:
                        raise SystemExit(f"{name} {g}: does not reproduce {main_path.name}")

    for name in reference["classifiers"]:
        if ("full", name) not in per_round:
            continue
        full = per_round[("full", name)]
        out: dict = {"chosen": {v: chosen[(v, name)] for v in inputs}, "groups": {}}
        print(f"\n{name}\n  {'group':9s} {'full':>6s} | " + " | ".join(f"{v:>13s} vs full [95%]" for v in VARIANTS))
        for g in GROUPS:
            row = {"full": scorer.row(full[g], full["BASE-test"])}
            for v in VARIANTS:
                row[v] = scorer.row(per_round[(v, name)][g], full[g])
                row[v]["drop_vs_own_base"] = scorer.row(per_round[(v, name)][g], per_round[(v, name)]["BASE-test"])["diff"]
            out["groups"][g] = row
            print(f"  {g:9s} {row['full']['macro_f1']:6.1%} | " + " | ".join(
                f"{row[v]['macro_f1']:6.1%} {row[v]['diff'] * 100:+5.1f} [{row[v]['ci95'][0] * 100:+5.1f},{row[v]['ci95'][1] * 100:+5.1f}]"
                for v in VARIANTS))
        report["classifiers"][name] = out

    report["provenance"] = collect_provenance({"flows": args.phase_dir / f"flows_{args.side}.npz", "main_result": main_path, "model_dir": args.model_dir})
    (args.phase_dir / f"normalize_result_{args.side}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
