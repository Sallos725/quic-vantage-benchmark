#!/usr/bin/env python3
"""Exploratory: which input features carry the per-condition drops?

No verdicts (docs/CONTROLLED_PREREG.md 4). The main results had been read when this was written;
everything below was fixed before the first run. Training split, scored groups, classifiers, the
setting search and the paired round bootstrap are those of ``evaluate_controlled.py main``.

1. Input distributions (model-free, after docs/EXPERIMENTS_QUICEXT25.md 3.8), per app:
     len    min(packets, 30), over all labelled flows of any length;
     dirs8  direction pattern of packets 1-8;
     size   signed size (direction x bytes, exact) at position k, TV averaged over k = 1..10;
     ipt    bucket of the whole milliseconds of the inter-packet time at position k
            (< 1 ms -> 0, else 1 + floor(log2 ms), capped at 17), TV averaged over k = 2..10;
   dirs8, size and ipt use the flows the classifiers read (30 packets or more). For an app,
   n = the smallest flow count over BASE-train, BASE-test and the 11 conditions (3.8 asked for
   n >= 500; no app has that many here). 200 times (seed 0), n flows are drawn without
   replacement from every group; the noise floor is the mean TV(BASE-train, BASE-test), the signal
   the mean TV(condition, BASE-test), the table value signal / floor. Ratios compare conditions
   within one app, not apps with each other.
2. Ablated classifiers: the inter-packet time (``no_ipt``) or the packet size (``no_size``) of
   every packet is replaced, in training and scoring alike, by one constant: the median of that
   feature over the packets of the BASE-train flows of the same capture point (for the time,
   without each flow's first packet, which is always 0 and stays 0). Each variant is trained and
   its settings chosen anew. A condition is compared with the same variant's BASE-test.
3. Simulator cross-check: the classifiers trained on the unablated BASE-train score the BASE-test
   flows after docs/PERTURBATION.md's changes (``quic_p2s.data.perturb``), next to the captured
   condition. RTT d -> ``add_turnaround_delay(d)`` on the side where the captured delay appears
   (CONTROLLED_PREREG.md 1.2): ``client`` at capture N, ``server`` at capture C. LOSS p ->
   ``drop_packets(p / 100)`` once (seed 0); it drops both directions and cannot bring in the 31st
   packet or a retransmission. Capture times are fractions of a millisecond and ``drop_packets``
   floors to its time unit, so it is called with times in microseconds.

    uv run python scripts/analyze_controlled_features.py data/controlled/main --side n

Writes ``<phase>/features_result_<side>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_controlled as ec  # noqa: E402

from quic_p2s.data.perturb import add_turnaround_delay, drop_packets  # noqa: E402
from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_MAX_LEN, PPI_SIZE_POS  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

GROUPS = ("BASE-test",) + ec.CONDITIONS
FEATURES = ("len", "dirs8", "size", "ipt")
DRAWS = 200
SIZE_OFFSET = 4096
MAIN, RAW, HGB = ("main: frozen embedding + LR", "control a: raw PPI + LR",
                  "control b: raw PPI + HistGradientBoosting")


def histograms(ppi: np.ndarray) -> dict:
    """dirs8, size and ipt distributions of flows with 30 packets."""
    direction, size = ppi[:, PPI_DIR_POS], ppi[:, PPI_SIZE_POS]
    dirs8 = ((direction[:, :8] > 0) << np.arange(8)).sum(1)
    signed = (direction[:, :10] * size[:, :10]).astype(np.int64) + SIZE_OFFSET
    ms = np.floor(ppi[:, PPI_IPT_POS, :10]).astype(np.int64)
    bucket = np.where(ms < 1, 0, 1 + np.floor(np.log2(np.maximum(ms, 1)))).clip(0, 17).astype(np.int64)
    return {"dirs8": [np.bincount(dirs8, minlength=256)],
            "size": [np.bincount(signed[:, k], minlength=2 * SIZE_OFFSET) for k in range(10)],
            "ipt": [np.bincount(bucket[:, k], minlength=18) for k in range(1, 10)]}


def tv(a: list, b: list) -> float:
    return float(np.mean([0.5 * np.abs(p / p.sum() - q / q.sum()).sum() for p, q in zip(a, b)]))


def input_shift(z, group: np.ndarray, apps: list[str]) -> dict:
    rng = np.random.default_rng(ec.SEED)
    out: dict = {}
    long = z["packets"] >= PPI_MAX_LEN
    length = np.minimum(z["packets"], PPI_MAX_LEN)
    for a, app in enumerate(apps):
        every = {g: np.flatnonzero((z["app"] == a) & (group == g)) for g in ("BASE-train",) + GROUPS}
        used = {g: idx[long[idx]] for g, idx in every.items()}
        n, n_len = min(map(len, used.values())), min(map(len, every.values()))
        total = {g: dict.fromkeys(FEATURES, 0.0) for g in ("floor",) + ec.CONDITIONS}
        for _ in range(DRAWS):
            h = {}
            for g in every:
                h[g] = histograms(z["ppi"][rng.choice(used[g], n, replace=False)])
                h[g]["len"] = [np.bincount(length[rng.choice(every[g], n_len, replace=False)], minlength=31)]
            for g in total:
                other = "BASE-train" if g == "floor" else g
                for f in FEATURES:
                    total[g][f] += tv(h[other][f], h["BASE-test"][f]) / DRAWS
        out[app] = {"n": n, "n_len": n_len, "floor_tv": total["floor"],
                    "tv": {c: total[c] for c in ec.CONDITIONS},
                    "ratio": {c: {f: total[c][f] / total["floor"][f] if total["floor"][f] > 0 else None
                                  for f in FEATURES} for c in ec.CONDITIONS}}
    return out


def constants(ppi: np.ndarray, train: np.ndarray) -> dict[str, float]:
    return {"no_ipt": float(np.median(ppi[train, PPI_IPT_POS, 1:])),
            "no_size": float(np.median(ppi[train, PPI_SIZE_POS]))}


def ablate(ppi: np.ndarray, variant: str, value: float) -> np.ndarray:
    out = ppi.copy()
    if variant == "no_ipt":
        out[:, PPI_IPT_POS, 1:] = value
    else:
        out[:, PPI_SIZE_POS] = value
    return out


def fit(ppi: np.ndarray, y: np.ndarray, rounds: np.ndarray, train: np.ndarray, n: int, model_dir: str) -> dict:
    """The three classifiers of the main analysis, as functions from raw PPI to predictions."""
    out = {}
    features = {MAIN: lambda p: ec.embed(p, model_dir), RAW: ec.raw_features}
    for name, make in features.items():
        x = make(ppi[train])
        c, weight = ec.choose_lr(x, y[train], rounds[train], n)
        model = ec.lr(c, weight).fit(x, y[train])
        out[name] = (lambda p, m=model, f=make: m.predict(f(p)), {"C": c, "class_weight": weight})
    hgb = HistGradientBoostingClassifier(random_state=0).fit(ec.raw_features(ppi[train]), y[train])
    out[HGB] = (lambda p: hgb.predict(ec.raw_features(p)), None)
    return out


class Scorer:
    """Macro-F1 of a group and its paired-bootstrap difference from a reference group."""

    def __init__(self, n: int):
        self.n = n
        self.draws = np.random.default_rng(ec.SEED).integers(1, ec.ROUNDS + 1, size=(ec.BOOTSTRAP, ec.ROUNDS))

    def confusions(self, y, pred, rounds):
        return ec.round_confusions(y, pred, rounds, self.n)

    def boot(self, per_round):
        return np.array([ec.f1_from_confusion(per_round[d].sum(0)) for d in self.draws])

    def row(self, per_round, base) -> dict:
        score = ec.f1_from_confusion(per_round.sum(0))
        diff = self.boot(per_round) - self.boot(base)
        cm = per_round.sum(0)
        return {"flows": int(cm.sum()), "macro_f1": score, "diff": score - ec.f1_from_confusion(base.sum(0)),
                "ci95": [float(v) for v in np.percentile(diff, [2.5, 97.5])],
                "recall": [float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(self.n)], "confusion": cm.tolist()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path)
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    z = dict(np.load(args.phase_dir / f"flows_{args.side}.npz", allow_pickle=False))
    apps = [str(a) for a in z["apps"]]
    n = len(apps)
    main_path = args.phase_dir / f"main_result_{args.side}.json"
    reference = json.loads(main_path.read_text(encoding="utf-8"))
    used = ~np.isin(z["dir"], reference["logged_out_sessions"])
    z = {k: (v if k == "apps" else v[used]) for k, v in z.items()}
    group_all = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])

    report: dict = {"side": args.side, "apps": apps, "input_shift": input_shift(z, group_all, apps)}
    print(f"{args.phase_dir} (capture {args.side})\n\ninput shift: TV against BASE-test / TV(BASE-train, BASE-test)")
    for app, r in report["input_shift"].items():
        print(f"  {app} (n={r['n']}, n_len={r['n_len']}; floor TV " +
              ", ".join(f"{f} {r['floor_tv'][f]:.3f}" for f in FEATURES) + ")")
        for c in ec.CONDITIONS:
            print(f"    {c:7s} " + " ".join(f"{f} {r['ratio'][c][f]:6.2f}" if r["ratio"][c][f] is not None
                                             else f"{f}    n/a" for f in FEATURES))

    keep = z["packets"] >= PPI_MAX_LEN
    ppi, y, rounds, group = z["ppi"][keep], z["app"][keep], z["round"][keep], group_all[keep]
    train, base = group == "BASE-train", group == "BASE-test"
    scorer = Scorer(n)
    values = constants(ppi, train)
    report["constants"] = values
    report["ablation"] = {}
    full_models = None
    for variant in ("full", "no_ipt", "no_size"):
        x = ppi if variant == "full" else ablate(ppi, variant, values[variant])
        models = fit(x, y, rounds, train, n, args.model_dir)
        if variant == "full":
            full_models = models
        report["ablation"][variant] = {}
        print(f"\n{variant}" + (f" (constant {values[variant]:g})" if variant != "full" else ""))
        for name, (predict, chosen) in models.items():
            pred = predict(x)
            per_round = {g: scorer.confusions(y[group == g], pred[group == g], rounds[group == g]) for g in GROUPS}
            rows = {g: scorer.row(per_round[g], per_round["BASE-test"]) for g in GROUPS}
            if variant == "full":  # must be the numbers already reported
                for g in GROUPS:
                    want = reference["classifiers"][name]["groups"][g]["confusion"]
                    if rows[g]["confusion"] != want:
                        raise SystemExit(f"{name} {g}: does not reproduce {main_path.name}")
            report["ablation"][variant][name] = {"chosen": chosen, "groups": rows}
            print(f"  {name}")
            for g in GROUPS:
                r = rows[g]
                print(f"    {g:9s} {r['macro_f1']:6.1%} {r['diff'] * 100:+6.1f}pp "
                      f"[{r['ci95'][0] * 100:+6.1f}, {r['ci95'][1] * 100:+6.1f}]")

    side = "client" if args.side == "n" else "server"
    report["simulator"] = {"delay_side": side, "conditions": {}}
    print(f"\nsimulator on BASE-test (delay side: {side}); real capture in brackets")
    clean = ppi[base]
    for cond in ("RTT20", "RTT50", "RTT100", "RTT200", "LOSS1", "LOSS5"):
        if cond.startswith("RTT"):
            changed, info = add_turnaround_delay(clean, float(cond[3:]), side), {}
        else:
            micro = clean.astype(np.float64)
            micro[:, PPI_IPT_POS] *= 1000.0
            changed, removed = drop_packets(micro, float(cond[4:]) / 100.0, np.random.default_rng(ec.SEED))
            changed[:, PPI_IPT_POS] /= 1000.0
            changed = changed.astype(clean.dtype)
            info = {"mean_removed": float(removed.mean())}
        entry = {**info, "classifiers": {}}
        for name, (predict, _) in full_models.items():
            base_rounds = scorer.confusions(y[base], predict(clean), rounds[base])
            sim = scorer.row(scorer.confusions(y[base], predict(changed), rounds[base]), base_rounds)
            real = report["ablation"]["full"][name]["groups"][cond]
            entry["classifiers"][name] = {"simulated": sim, "captured": {k: real[k] for k in ("macro_f1", "diff", "ci95", "recall")}}
            print(f"  {cond:7s} {name:42s} sim {sim['diff'] * 100:+6.1f}pp [real {real['diff'] * 100:+6.1f}pp]")
        report["simulator"]["conditions"][cond] = entry

    report["provenance"] = collect_provenance({"flows": args.phase_dir / f"flows_{args.side}.npz", "main_result": main_path, "model_dir": args.model_dir})
    (args.phase_dir / f"features_result_{args.side}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
