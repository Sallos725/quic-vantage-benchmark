#!/usr/bin/env python3
"""Classifier evaluation for the controlled-capture experiment.

``gate``: the floor-effect gate of 4.2, computed exactly as frozen there before any classifier
was run (commit 0348b14):

- data: the labelled flows with 30 or more packets in ``<phase>/flows_n.npz``;
- split: leave-one-round-out; the held-out predictions of all folds are pooled;
- main: frozen ``30pktTCNET_256`` (``CESNET_QUIC22_Week46_Domains``) embedding through the
  weights' own ``ppi_transform`` -> ``StandardScaler`` -> multinomial logistic regression
  (lbfgs); C in {0.01, 0.1, 1, 10, 100} x class weight in {none, balanced} chosen by the
  Macro-F1 of a leave-one-round-out split inside the training rounds; ties go to the smaller
  C, then to no weighting;
- controls: (a) raw PPI, 90 values (log1p IPT, direction, size), same procedure;
  (b) ``HistGradientBoostingClassifier`` on the same 90 values, defaults, ``random_state=0``;
- statistic: Macro-F1 of the pooled held-out predictions, labels fixed to the five apps
  (an app never predicted gets F1 0); a 95% round-bootstrap interval (2,000 resamples, seed 0)
  is reported but not used for the decision;
- decision: main >= 50% passes; otherwise the better control becomes the main analysis if it
  is >= 50%; otherwise the main capture does not start.

    uv run python scripts/evaluate_controlled.py gate data/controlled/gate

``main``: the per-condition decisions of docs/CONTROLLED_PREREG.md 2-3, written before the
classifiers first saw the main capture:

- data: the labelled flows with 30 or more packets in ``<phase>/flows_<side>.npz``; flows of
  sessions whose ``session.json`` says ``logged_in: false`` are left out and counted (1.1);
- training: every ``BASE``/``train`` flow of the 40 rounds, fitted once. C and class weight
  are chosen by ``choose_lr`` (leave-one-round-out inside ``BASE-train``, same tie-break as the
  gate); nothing is refitted before scoring;
- scored groups: ``BASE-test`` and the 11 conditions;
- difference: Macro-F1(c) - Macro-F1(``BASE-test``), point estimate on all rounds; 95% interval
  from 2,000 paired round resamples (seed 0): the same 40 drawn round ids are used for c and for
  ``BASE-test``, a round drawn twice counts twice, a round with no flows of a group adds nothing
  to that group;
- decision: lower if the interval lies below 0 and the point estimate is <= -2 pp; higher if
  it lies above 0 and the point estimate is >= +2 pp; otherwise not confirmed. Main classifier
  and both controls get decisions; the ``L`` checkpoint representation gets numbers only;
- manipulation check (1.2): from ``<phase>/manipulation.json`` when present, a condition whose
  session medians fall outside the pre-registered range is marked next to its decision.

    uv run python scripts/evaluate_controlled.py main data/controlled/main
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_MAX_LEN, PPI_SIZE_POS
from quic_p2s.provenance import collect as collect_provenance

C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)  # in tie-break order: smaller C first
WEIGHT_GRID = (None, "balanced")  # no weighting first
THRESHOLD = 0.50
BOOTSTRAP, SEED = 2000, 0


def embed(ppi: np.ndarray, model_dir: str) -> np.ndarray:
    import torch
    from cesnet_models.models import Model_30pktTCNET_256_Weights, model_30pktTCNET_256

    weights = Model_30pktTCNET_256_Weights.CESNET_QUIC22_Week46_Domains
    backbone = model_30pktTCNET_256(weights=weights, model_dir=model_dir).eval()
    transformed = weights.transforms["ppi_transform"](ppi.astype(np.float32).copy())
    with torch.no_grad():
        return backbone(torch.from_numpy(np.asarray(transformed)).float()).numpy()


def raw_features(ppi: np.ndarray) -> np.ndarray:
    return np.concatenate([np.log1p(np.maximum(ppi[:, PPI_IPT_POS], 0)), ppi[:, PPI_DIR_POS], ppi[:, PPI_SIZE_POS]], axis=1)


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def lr(c: float, weight: str | None):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=weight, solver="lbfgs", max_iter=10_000))


def loro_predict(make, x: np.ndarray, y: np.ndarray, rounds: np.ndarray) -> np.ndarray:
    pred = np.empty_like(y)
    for r in np.unique(rounds):
        test = rounds == r
        pred[test] = make().fit(x[~test], y[~test]).predict(x[test])
    return pred


def choose_lr(x: np.ndarray, y: np.ndarray, rounds: np.ndarray, n_classes: int) -> tuple[float, str | None]:
    best, best_score = None, -1.0
    for c in C_GRID:
        for weight in WEIGHT_GRID:
            score = macro_f1(y, loro_predict(lambda: lr(c, weight), x, y, rounds), n_classes)
            if score > best_score:  # strict: earlier (smaller C, no weighting) wins ties
                best, best_score = (c, weight), score
    return best


def tuned_lr_loro(x: np.ndarray, y: np.ndarray, rounds: np.ndarray, n_classes: int) -> tuple[np.ndarray, dict]:
    pred, chosen = np.empty_like(y), {}
    for r in np.unique(rounds):
        test = rounds == r
        c, weight = choose_lr(x[~test], y[~test], rounds[~test], n_classes)
        chosen[int(r)] = {"C": c, "class_weight": weight}
        pred[test] = lr(c, weight).fit(x[~test], y[~test]).predict(x[test])
    return pred, chosen


def round_bootstrap(y: np.ndarray, pred: np.ndarray, rounds: np.ndarray, n_classes: int) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    ids = np.unique(rounds)
    index = {r: np.flatnonzero(rounds == r) for r in ids}
    scores = []
    for _ in range(BOOTSTRAP):
        rows = np.concatenate([index[r] for r in rng.choice(ids, size=len(ids), replace=True)])
        scores.append(macro_f1(y[rows], pred[rows], n_classes))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def gate(args: argparse.Namespace) -> None:
    z = np.load(args.phase_dir / "flows_n.npz", allow_pickle=False)
    keep = z["packets"] >= PPI_MAX_LEN
    ppi, y, rounds = z["ppi"][keep], z["app"][keep], z["round"][keep]
    apps = [str(a) for a in z["apps"]]
    n = len(apps)
    print(f"{args.phase_dir}: {len(y)} flows (>= {PPI_MAX_LEN} packets), {len(np.unique(rounds))} rounds; "
          + ", ".join(f"{a} {int((y == i).sum())}" for i, a in enumerate(apps)))

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    raw = raw_features(ppi)
    results = {}
    main_pred, main_chosen = tuned_lr_loro(embed(ppi, args.model_dir), y, rounds, n)
    results["main: frozen embedding + LR"] = (main_pred, main_chosen)
    results["control a: raw PPI + LR"] = tuned_lr_loro(raw, y, rounds, n)
    hgb = loro_predict(lambda: HistGradientBoostingClassifier(random_state=0), raw, y, rounds)
    results["control b: raw PPI + HistGradientBoosting"] = (hgb, None)

    report = {"flows": int(len(y)), "apps": apps, "threshold": THRESHOLD, "classifiers": {}}
    for name, (pred, chosen) in results.items():
        score = macro_f1(y, pred, n)
        lo, hi = round_bootstrap(y, pred, rounds, n)
        recall = confusion_matrix(y, pred, labels=list(range(n)))
        per_app = {a: float(recall[i, i] / max(recall[i].sum(), 1)) for i, a in enumerate(apps)}
        report["classifiers"][name] = {"macro_f1": score, "ci95": [lo, hi], "recall": per_app,
                                       "confusion": recall.tolist(), "chosen": chosen}
        print(f"\n{name}: Macro-F1 {score:.1%} (round bootstrap 95% {lo:.1%} .. {hi:.1%})")
        print("  recall: " + ", ".join(f"{a} {v:.0%}" for a, v in per_app.items()))
        print("  confusion (rows true, columns predicted; " + ", ".join(apps) + "):")
        for i, a in enumerate(apps):
            print(f"    {a:13s} " + " ".join(f"{v:4d}" for v in recall[i]))
        if chosen:
            print("  chosen per held-out round: " + ", ".join(f"r{r}: C={c['C']:g}{' bal' if c['class_weight'] else ''}" for r, c in chosen.items()))

    main = report["classifiers"]["main: frozen embedding + LR"]["macro_f1"]
    controls = {k: v["macro_f1"] for k, v in report["classifiers"].items() if k.startswith("control")}
    best_control = max(controls, key=controls.get)
    if main >= THRESHOLD:
        decision = "pass: the main analysis goes ahead as planned"
    elif controls[best_control] >= THRESHOLD:
        decision = f"main below threshold; '{best_control}' becomes the main analysis"
    else:
        decision = "fail: no classifier reaches the threshold; the main capture does not start"
    report["decision"] = decision
    print(f"\ndecision (threshold {THRESHOLD:.0%} on the point estimate): {decision}")
    report["provenance"] = collect_provenance({"flows": args.phase_dir / "flows_n.npz", "model_dir": args.model_dir})
    (args.phase_dir / "gate_result.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


CONDITIONS = ("RTT20", "RTT50", "RTT100", "RTT200", "BW20", "BW5", "BW1", "LOSS1", "LOSS5", "JIT5", "JIT20")
DELTA = 0.02
ROUNDS = 40
# docs/CONTROLLED_PREREG.md 6: the Spotify playlist changed from round 31, slot 62.
SWITCH = (31, 62)


def l_features(ppi: np.ndarray, checkpoint: str) -> np.ndarray:
    """The repository checkpoint's representation right before its last linear layer."""
    import torch

    from quic_p2s.engine import load_checkpoint

    model, _ = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    grabbed: list = []
    hook = model.classifier[-1].register_forward_hook(lambda _m, inp, _out: grabbed.append(inp[0].detach()))
    with torch.inference_mode():
        for i in range(0, len(ppi), 1024):
            model(torch.from_numpy(ppi[i : i + 1024]).float())
    hook.remove()
    return torch.cat(grabbed).numpy()


def f1_from_confusion(cm: np.ndarray) -> float:
    """Macro-F1 over all classes of a confusion matrix; a class with no true and no predicted flows gets 0."""
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def round_confusions(y: np.ndarray, pred: np.ndarray, rounds: np.ndarray, n: int) -> np.ndarray:
    """(ROUNDS + 1, n, n): the confusion matrix of each round id 1..ROUNDS (index = round id)."""
    out = np.zeros((ROUNDS + 1, n, n), np.int64)
    np.add.at(out, (rounds, y, pred), 1)
    return out


def manipulation_flags(phase_dir: Path) -> dict[str, str]:
    """docs/CONTROLLED_PREREG.md 1.2: per condition, '' if its session medians are in range, else why not."""
    path = phase_dir / "manipulation.json"
    if not path.exists():
        return {}
    by_cond: dict[str, list] = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        by_cond.setdefault(r["condition"], []).append(r)

    def med(rs: list, direction: str, key: str) -> float:
        return float(np.median([r[direction][key] for r in rs if r[direction][key] is not None]))

    flags = {}
    for cond in CONDITIONS:
        rs, value, problems = by_cond.get(cond, []), float(cond.lstrip("RTBWLOSJI")), []
        if not rs:
            flags[cond] = "no sessions in manipulation.json"
            continue
        for direction in ("up", "down"):
            if cond.startswith("RTT"):
                d = med(rs, direction, "delay_ms_p50")
                if not 0.9 * value / 2 <= d <= 1.1 * value / 2:
                    problems.append(f"{direction} delay {d:.1f} ms, expected {value / 2:g} ms +- 10%")
            elif cond.startswith("LOSS"):
                loss = med(rs, direction, "loss")
                if not 0.5 * value / 100 <= loss <= 1.5 * value / 100:
                    problems.append(f"{direction} loss {loss:.2%}, expected {value / 2:g}%..{value * 1.5:g}%")
            elif cond.startswith("JIT"):
                reord = med(rs, direction, "quic_flow_reordered")
                if reord > 0.001:
                    problems.append(f"{direction} in-flow reordering {reord:.2%} > 0.1%")
        if cond.startswith("BW"):
            rate = med(rs, "down", "max_1s_mbit")
            if rate > 1.05 * value:
                problems.append(f"down max 1 s rate {rate:.2f} Mbit/s > 105% of {value:g}")
        flags[cond] = "; ".join(problems)
    return flags


def spotify_playback(phase_dir: Path, sessions: list[dict]) -> dict:
    """Spotify sessions that clicked the play button, per condition, before and after the switch (6)."""
    summary_path = phase_dir / "session_summary.json"
    if not any((phase_dir / s["dir"] / "session.json").is_file() for s in sessions if s["app"] == "spotify"):
        if summary_path.is_file():
            return json.loads(summary_path.read_text(encoding="utf-8")).get("spotify_playback", {})
        return {}
    out: dict = {}
    for s in sessions:
        if s["app"] != "spotify":
            continue
        log = json.loads((phase_dir / s["dir"] / "session.json").read_text(encoding="utf-8"))
        period = "before" if (s["round"], s["slot"]) < SWITCH else "after"
        group = f"BASE-{s['role']}" if s["condition"] == "BASE" else s["condition"]
        cell = out.setdefault(group, {}).setdefault(period, {"sessions": 0, "played": 0, "failed": 0})
        cell["sessions"] += 1
        if log.get("failed"):
            cell["failed"] += 1
        elif str((log.get("pages") or [{}])[-1].get("playback", "")).startswith("clicked"):
            cell["played"] += 1
    return out


def main_analysis(args: argparse.Namespace) -> None:
    phase = args.phase_dir
    schedule = json.loads((phase / "schedule.json").read_text(encoding="utf-8"))["sessions"]
    z = np.load(phase / f"flows_{args.side}.npz", allow_pickle=False)
    apps = [str(a) for a in z["apps"]]
    n = len(apps)
    group_all = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])

    failed, logged_out = [], set()
    has_session_logs = any((phase / s["dir"] / "session.json").is_file() for s in schedule)
    if has_session_logs:
        for s in schedule:
            log = json.loads((phase / s["dir"] / "session.json").read_text(encoding="utf-8"))
            if log.get("failed"):
                failed.append(s["dir"])
            elif log.get("logged_in") is False or any(p.get("logged_in") is False for p in log.get("pages", [])):
                logged_out.add(s["dir"])
    elif (phase / "session_summary.json").is_file():
        summary = json.loads((phase / "session_summary.json").read_text(encoding="utf-8"))
        failed = list(summary.get("failed_sessions", []))
        logged_out = set(summary.get("logged_out_sessions", []))
    used = ~np.isin(z["dir"], sorted(logged_out)) if logged_out else np.ones(len(z["app"]), bool)
    keep = used & (z["packets"] >= PPI_MAX_LEN)

    groups = ("BASE-test",) + CONDITIONS
    counts = {}
    for g in ("BASE-train",) + groups:
        m = used & (group_all == g)
        counts[g] = {"flows": int((m & keep).sum()), "dropped_under_30": int((m & ~keep).sum()),
                     "dropped_share": float((m & ~keep).sum() / max(m.sum(), 1)),
                     "per_app": {a: int((m & keep & (z["app"] == i)).sum()) for i, a in enumerate(apps)}}

    ppi, y, rounds, group = z["ppi"][keep], z["app"][keep], z["round"][keep], group_all[keep]
    slots = z["slot"][keep]
    train = group == "BASE-train"
    print(f"{phase} (capture {args.side}): {int(keep.sum())} flows (>= {PPI_MAX_LEN} packets); "
          f"failed sessions {len(failed)} {failed}; logged-out sessions {len(logged_out)}")
    print("BASE-train: " + ", ".join(f"{a} {v}" for a, v in counts["BASE-train"]["per_app"].items()))

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    raw = raw_features(ppi)
    features = {"main: frozen embedding + LR": embed(ppi, args.model_dir), "control a: raw PPI + LR": raw}
    if args.l_checkpoint:
        if Path(args.l_checkpoint).is_file():
            features["auxiliary: L checkpoint + LR"] = l_features(ppi, args.l_checkpoint)
        else:
            print(f"note: optional P2S-L checkpoint not found at {args.l_checkpoint}; skipping auxiliary L+LR")

    preds: dict[str, tuple[np.ndarray, dict | None]] = {}
    for name, x in features.items():
        c, weight = choose_lr(x[train], y[train], rounds[train], n)
        preds[name] = (lr(c, weight).fit(x[train], y[train]).predict(x), {"C": c, "class_weight": weight})
    hgb = HistGradientBoostingClassifier(random_state=0).fit(raw[train], y[train])
    preds["control b: raw PPI + HistGradientBoosting"] = (hgb.predict(raw), None)
    order = ["main: frozen embedding + LR", "control a: raw PPI + LR", "control b: raw PPI + HistGradientBoosting"]
    order += [k for k in preds if k.startswith("auxiliary")]

    flags = manipulation_flags(phase)
    draws = np.random.default_rng(SEED).integers(1, ROUNDS + 1, size=(BOOTSTRAP, ROUNDS))
    pre = np.array([(r, s) < SWITCH for r, s in zip(rounds, slots)])
    spotify = apps.index("spotify")
    report: dict = {"side": args.side, "apps": apps, "delta": DELTA, "failed_sessions": failed,
                    "logged_out_sessions": sorted(logged_out), "counts": counts, "manipulation": flags,
                    "spotify_playback": spotify_playback(phase, schedule), "classifiers": {}}

    for name in order:
        pred, chosen = preds[name]
        decides = not name.startswith("auxiliary")
        per_round = {g: round_confusions(y[group == g], pred[group == g], rounds[group == g], n) for g in groups}
        base_boot = np.array([f1_from_confusion(per_round["BASE-test"][d].sum(0)) for d in draws])
        out: dict = {"chosen": chosen, "groups": {}}
        print(f"\n{name}" + (f" (C={chosen['C']:g}{', balanced' if chosen['class_weight'] else ''})" if chosen else ""))
        print(f"  {'group':9s} {'flows':>5s} {'Macro-F1':>8s} {'acc':>6s} {'diff':>7s} {'95% interval':>17s}  decision")
        for g in groups:
            m = group == g
            cm = per_round[g].sum(0)
            score, acc = f1_from_confusion(cm), float(np.trace(cm) / max(cm.sum(), 1))
            recall = {a: float(cm[i, i] / max(cm[i].sum(), 1)) for i, a in enumerate(apps)}
            sp = {p: float(((pred == y) & m & sel & (y == spotify)).sum() / max((m & sel & (y == spotify)).sum(), 1))
                  for p, sel in (("before", pre), ("after", ~pre))}
            row = {"flows": int(m.sum()), "macro_f1": score, "accuracy": acc, "recall": recall,
                   "confusion": cm.tolist(), "spotify_recall_split": sp}
            line = f"  {g:9s} {int(m.sum()):5d} {score:8.1%} {acc:6.1%}"
            if g != "BASE-test":
                diff = score - out["groups"]["BASE-test"]["macro_f1"]
                boot = np.array([f1_from_confusion(per_round[g][d].sum(0)) for d in draws]) - base_boot
                lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
                row.update({"diff": diff, "ci95": [lo, hi]})
                line += f" {diff * 100:+6.1f}pp [{lo * 100:+6.1f}, {hi * 100:+6.1f}]"
                if decides:
                    decision = ("lower" if hi < 0 and diff <= -DELTA else
                                "higher" if lo > 0 and diff >= DELTA else "not confirmed")
                    if flags.get(g):
                        decision += " (manipulation check failed)"
                    row["decision"] = decision
                    line += f"  {decision}"
            out["groups"][g] = row
            print(line)
        print("  recall per app (rows: groups): " + ", ".join(apps))
        for g in groups:
            print(f"    {g:9s} " + " ".join(f"{out['groups'][g]['recall'][a]:6.0%}" for a in apps)
                  + f"   spotify before/after {out['groups'][g]['spotify_recall_split']['before']:.0%}/"
                  f"{out['groups'][g]['spotify_recall_split']['after']:.0%}")
        report["classifiers"][name] = out

    print("\nmanipulation check: " + ("; ".join(f"{c}: {f}" for c, f in flags.items() if f) or "all conditions in range")
          if flags else "\nmanipulation check: no manipulation.json")
    print("dropped (< 30 packets): " + ", ".join(f"{g} {c['dropped_under_30']} ({c['dropped_share']:.0%})" for g, c in counts.items()))
    report["provenance"] = collect_provenance({"flows": phase / f"flows_{args.side}.npz", "manipulation": phase / "manipulation.json", "schedule": phase / "schedule.json", "l_checkpoint": args.l_checkpoint or None, "model_dir": args.model_dir})
    (phase / f"main_result_{args.side}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate", help="floor-effect gate evaluation")
    g.add_argument("phase_dir", type=Path)
    g.add_argument("--model-dir", default="checkpoints/pretrained")
    m = sub.add_parser("main", help="per-condition controlled evaluation")
    m.add_argument("phase_dir", type=Path)
    m.add_argument("--side", choices=("n", "c"), default="n")
    m.add_argument("--model-dir", default="checkpoints/pretrained")
    m.add_argument("--l-checkpoint", default="checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt",
                   help="the auxiliary representation (numbers only); empty string to skip")
    args = p.parse_args(argv)
    if args.command == "gate":
        gate(args)
    else:
        main_analysis(args)


if __name__ == "__main__":
    main()
