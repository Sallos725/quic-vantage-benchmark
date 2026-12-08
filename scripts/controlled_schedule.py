#!/usr/bin/env python3
"""Write the session schedule for the controlled-capture experiment.

A round runs every (condition, app) session once, in an order shuffled per round, so that slow
changes on the service side during a long capture spread evenly over the conditions. Each round
of the pilot and main phases holds ``BASE`` twice: ``BASE-train`` (classifier training only)
and ``BASE-test`` (the reference every condition is compared with within its round). The gate
phase holds only ``BASE`` sessions (section 4.2).

    uv run python scripts/controlled_schedule.py --phase gate --rounds 10 --out data/controlled/gate/schedule.json
    uv run python scripts/controlled_schedule.py --phase pilot --rounds 2 --out data/controlled/pilot/schedule.json

The schedule is written once and then only read: ``run_controlled_rounds.sh`` skips sessions
that already finished, so a stopped run resumes in the same order.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

APPS = ("youtube", "google-drive", "google-docs", "spotify", "discord")  # Gmail dropped: docs/CONTROLLED_CAPTURE.md 3.2
CONDITIONS = ("RTT20", "RTT50", "RTT100", "RTT200", "BW20", "BW5", "BW1", "LOSS1", "LOSS5", "JIT5", "JIT20")
COMPOUND_CONDITIONS = ("COMP_4G", "COMP_CONG", "COMP_POOR")
ALL_CONDITIONS = CONDITIONS + COMPOUND_CONDITIONS
PHASE_SEEDS = {"gate": 1001, "pilot": 2002, "main": 3003, "compound": 4004, "multisite": 5005}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--phase", required=True, choices=sorted(PHASE_SEEDS))
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--conditions", nargs="*", default=None, choices=ALL_CONDITIONS)
    p.add_argument("--apps", nargs="+", default=list(APPS), choices=APPS)
    p.add_argument("--seed", type=int, default=None, help="default: fixed per phase")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def build(phase: str, rounds: int, conditions: list[str], apps: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    if phase in ("gate", "multisite"):
        roles = [("BASE", phase)]
    else:
        roles = [("BASE", "train"), ("BASE", "test")] + [(c, "test") for c in conditions]
    sessions = []
    for r in range(1, rounds + 1):
        slots = [(cond, role, app) for cond, role in roles for app in apps]
        rng.shuffle(slots)
        for i, (cond, role, app) in enumerate(slots, start=1):
            label = f"{cond}-{role}" if cond == "BASE" else cond
            sessions.append(
                {"phase": phase, "round": r, "slot": i, "condition": cond, "role": role, "app": app,
                 "dir": f"r{r:02d}/{i:03d}_{label}_{app}"}
            )
    return sessions


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.conditions is None:
        if args.phase == "compound":
            args.conditions = list(COMPOUND_CONDITIONS)
        elif args.phase in ("gate", "multisite"):
            args.conditions = []
        else:
            args.conditions = list(CONDITIONS)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a schedule is written once (delete it to start the phase over)")
    seed = args.seed if args.seed is not None else PHASE_SEEDS[args.phase]
    sessions = build(args.phase, args.rounds, args.conditions, args.apps, seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"phase": args.phase, "rounds": args.rounds, "seed": seed, "conditions": args.conditions,
               "apps": args.apps, "sessions": sessions}
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    per_round = len(sessions) // max(args.rounds, 1)
    print(f"wrote {args.out}: {len(sessions)} sessions ({per_round} per round, about {per_round * 55 / 60:.0f} min per round)")


if __name__ == "__main__":
    main()
