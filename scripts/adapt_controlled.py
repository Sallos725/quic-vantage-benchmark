#!/usr/bin/env python3
"""Exploratory: does a little target-condition data recover the drop?

No verdicts (docs/CONTROLLED_PREREG.md 4). The plan fixed k = 1, 3, 5, retraining the head only
and a control that adds BASE sessions. The rest was fixed after the main results and the 4.5
analysis had been read, and before this script first ran on the main capture:

- Unit. Every round holds one session per (condition, app), so "k sessions per app" of condition
  c is the c sessions of k rounds. A round's flows are never split between training and scoring.
- Adaptation rounds. For each scored round r, one permutation (seed 0) of the other 39 rounds;
  its first 1, 3 and 5 are used (nested). The same rounds serve every condition, arm, classifier
  and capture point. A session that has no flow of 30 packets or more adds nothing; nothing is
  redrawn.
- Arms, all scored on round r's flows of c:
  ``original``  BASE-train (the classifier of the main analysis);
  ``target``    BASE-train + the c sessions of r's adaptation rounds;
  ``control``   BASE-train + the BASE-test sessions of the same rounds.
- Classifiers: the main one and both controls, at N and C. C and class weight stay as chosen in
  the main analysis (``main_result_<side>.json``); no new search and no sample weights. The
  pipeline's scaler is refitted with the classifier. The backbone stays frozen.
- Statistic. Each flow is predicted once per arm; the 40 rounds' confusion matrices are summed.
  Macro-F1 per arm and target - original, control - original, target - control, with the paired
  round bootstrap of the main analysis (2,000, seed 0). The interval resamples scored rounds
  only: it does not cover the draw of adaptation rounds or the shared training data.
- Baseline check: the same models also score round r's BASE-test flows, which no model trained
  on, to see whether adapting changes the baseline.

The ``original`` confusion matrices must equal those of the main analysis, or the script stops.

    uv run python scripts/adapt_controlled.py data/controlled/main --side n

Writes ``<phase>/adapt_result_<side>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_controlled as ec  # noqa: E402
from analyze_controlled_features import HGB, MAIN, RAW, Scorer  # noqa: E402

from quic_p2s.data.preprocess import PPI_MAX_LEN  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

KS = (1, 3, 5)


def adaptation_rounds() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(ec.SEED)
    every = np.arange(1, ec.ROUNDS + 1)
    return {int(r): rng.permutation(every[every != r]) for r in every}


def one_round(r: int, drawn: np.ndarray, x, y, rounds, group, name: str, chosen: dict | None) -> list:
    """All adapted models of scored round ``r``: (arm, condition, k, row indices, predictions, added per app)."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    train = group == "BASE-train"
    out = []

    def fit_predict(arm: str, source: str, cond: str | None, k: int, score_groups: tuple) -> None:
        added = np.isin(rounds, drawn[:k]) & (group == source)
        fit = train | added
        if chosen is None:
            model = HistGradientBoostingClassifier(random_state=0)
        else:
            model = ec.lr(chosen["C"], chosen["class_weight"])
        model.fit(x[fit], y[fit])
        rows = np.flatnonzero((rounds == r) & np.isin(group, score_groups))
        if len(rows):
            out.append((arm, cond, k, rows, model.predict(x[rows]), np.bincount(y[added], minlength=y.max() + 1)))

    for k in KS:
        fit_predict("control", "BASE-test", None, k, ("BASE-test",) + ec.CONDITIONS)
        for cond in ec.CONDITIONS:
            fit_predict("target", cond, cond, k, (cond, "BASE-test"))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path)
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--workers", type=int, default=8)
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

    raw = ec.raw_features(ppi)
    features = {MAIN: ec.embed(ppi, args.model_dir), RAW: raw, HGB: raw}
    drawn = adaptation_rounds()
    scorer = Scorer(n)
    report: dict = {"side": args.side, "apps": apps, "ks": list(KS),
                    "adaptation_rounds": {r: [int(v) for v in d[: max(KS)]] for r, d in drawn.items()},
                    "classifiers": {}}
    print(f"{args.phase_dir} (capture {args.side})")

    for name, x in features.items():
        chosen = reference["classifiers"][name]["chosen"]
        if chosen is None:
            model = HistGradientBoostingClassifier(random_state=0)
        else:
            model = ec.lr(chosen["C"], chosen["class_weight"])
        original = model.fit(x[train], y[train]).predict(x)

        def confusions(pred: np.ndarray, g: str) -> np.ndarray:
            m = group == g
            if (pred[m] < 0).any():
                raise SystemExit(f"{name} {g}: flows without a prediction")
            return scorer.confusions(y[m], pred[m], rounds[m])

        for g in ("BASE-test",) + ec.CONDITIONS:
            if confusions(original, g).sum(0).tolist() != reference["classifiers"][name]["groups"][g]["confusion"]:
                raise SystemExit(f"{name} {g}: does not reproduce {main_path.name}")

        results = Parallel(n_jobs=args.workers)(
            delayed(one_round)(r, d, x, y, rounds, group, name, chosen) for r, d in drawn.items())
        control = {k: np.full(len(y), -1) for k in KS}
        target = {(c, k): np.full(len(y), -1) for c in ec.CONDITIONS for k in KS}
        added: dict = {}
        for per_round in results:
            for arm, cond, k, rows, pred, counts in per_round:
                (control[k] if arm == "control" else target[(cond, k)])[rows] = pred
                added.setdefault((arm, cond, k), []).append(counts)

        out: dict = {"chosen": chosen, "conditions": {}, "baseline": {}}
        base0 = confusions(original, "BASE-test")
        print(f"\n{name}: original BASE-test {ec.f1_from_confusion(base0.sum(0)):.1%}")
        print(f"  {'cond':7s} k | {'original':>8s} {'target':>7s} {'control':>7s} | target-control pp [95%]  | BASE-test after target, control (pp)")
        for k in KS:
            row = scorer.row(confusions(control[k], "BASE-test"), base0)
            mean_added = np.mean(added[("control", None, k)], axis=0)
            out["baseline"][f"control k={k}"] = {**row, "added_per_app": mean_added.tolist()}
        for cond in ec.CONDITIONS:
            first = confusions(original, cond)
            out["conditions"][cond] = {"original": scorer.row(first, first), "k": {}}
            for k in KS:
                t, c = confusions(target[(cond, k)], cond), confusions(control[k], cond)
                base = scorer.row(confusions(target[(cond, k)], "BASE-test"), base0)
                entry = {"target": scorer.row(t, first), "control": scorer.row(c, first),
                         "target_minus_control": scorer.row(t, c), "baseline_after_target": base,
                         "added_target": np.mean(added[("target", cond, k)], axis=0).tolist(),
                         "added_control": np.mean(added[("control", None, k)], axis=0).tolist()}
                out["conditions"][cond]["k"][str(k)] = entry
                d = entry["target_minus_control"]
                print(f"  {cond:7s} {k} | {out['conditions'][cond]['original']['macro_f1']:8.1%} "
                      f"{entry['target']['macro_f1']:7.1%} {entry['control']['macro_f1']:7.1%} | "
                      f"{d['diff'] * 100:+6.1f} [{d['ci95'][0] * 100:+6.1f}, {d['ci95'][1] * 100:+6.1f}] | "
                      f"{base['diff'] * 100:+5.1f}, {out['baseline'][f'control k={k}']['diff'] * 100:+5.1f}")
        report["classifiers"][name] = out

    report["provenance"] = collect_provenance({"flows": args.phase_dir / f"flows_{args.side}.npz", "main_result": main_path, "model_dir": args.model_dir})
    (args.phase_dir / f"adapt_result_{args.side}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
