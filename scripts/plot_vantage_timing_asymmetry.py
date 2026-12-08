#!/usr/bin/env python3
"""Generate Figure: N vs. C Vantage-Point Timing Asymmetry Diagram + Empirical IPT Shift.

Panel (a): Space-time packet exchange diagram showing why an identical +200 ms added
           RTT (+100 ms uplink, +100 ms downlink in Link netns) inflates opposite
           inter-packet turnaround gaps at Capture C (client-side) vs. Capture N
           (ISP/host-side).
Panel (b): Empirical turnaround IPT (p90, ms) measured directly from
           data/controlled/main/flows_{n,c}.npz across BASE-test and RTT20/50/100/200.

Outputs (under ``--out-dir``, default ``figures/``):
    fig_vantage_timing_asymmetry.pdf
    fig_vantage_timing_asymmetry.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_turnaround_stats(phase_dir: Path) -> dict:
    stats = {}
    for side in ("n", "c"):
        z = np.load(phase_dir / f"flows_{side}.npz", allow_pickle=False)
        ppi = z["ppi"]
        cond = z["condition"]
        role = z["role"]
        pkts = z["packets"]
        grp = np.where(cond == "BASE", np.char.add("BASE-", role), cond)
        stats[side] = {}
        for g in ("BASE-test", "RTT20", "RTT50", "RTT100", "RTT200"):
            m = (grp == g) & (pkts >= 30)
            sub = ppi[m]
            ipt = sub[:, 0, :]
            dr = sub[:, 1, :]
            srv_resp = ipt[:, 1:][(dr[:, :-1] == 1) & (dr[:, 1:] == -1)]
            cli_react = ipt[:, 1:][(dr[:, :-1] == -1) & (dr[:, 1:] == 1)]
            stats[side][g] = {
                "srv_med": float(np.median(srv_resp)),
                "srv_p90": float(np.percentile(srv_resp, 90)),
                "cli_med": float(np.median(cli_react)),
                "cli_p90": float(np.percentile(cli_react, 90)),
            }
    return stats


def draw_bracket(ax, x, y1, y2, side="left", color="#D55E00", lw=1.4, tick=0.14):
    s = -1 if side == "left" else 1
    ax.plot([x, x + s * tick, x + s * tick, x], [y1, y1, y2, y2], color=color, lw=lw, clip_on=False)


def draw_panel_a(ax):
    ax.set_xlim(-2.45, 7.05)
    ax.set_ylim(5.85, -0.85)  # time flows downward
    ax.axis("off")

    xs = {"C": 0.45, "L_l": 1.40, "L_r": 2.25, "N": 3.15, "S": 4.65}
    col_c = "#D55E00"   # vermilion (Client-side C)
    col_n = "#0072B2"   # blue (Host/ISP-side N)
    col_srv = "#555555"

    # Shaded tc netem impairment zone
    rect = FancyBboxPatch(
        (xs["L_l"], 0.05), xs["L_r"] - xs["L_l"], 5.50,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFF4CC", edgecolor="#C9A227", lw=1.0, ls="--", zorder=1
    )
    ax.add_patch(rect)
    ax.text(
        (xs["L_l"] + xs["L_r"]) / 2, 0.22, "tc netem\n+100 ms\neach way",
        ha="center", va="top", fontsize=6.6, fontweight="bold", color="#7A5C00", zorder=4
    )

    # Lifelines
    ax.plot([xs["C"], xs["C"]], [0.05, 5.55], color=col_c, lw=1.8, zorder=2)
    ax.plot([xs["N"], xs["N"]], [0.05, 5.55], color=col_n, lw=1.8, zorder=2)
    ax.plot([xs["S"], xs["S"]], [0.05, 5.55], color=col_srv, lw=1.2, ls=":", zorder=2)

    # Headers
    ax.text(xs["C"], -0.35, "Tap C\n(Client)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=col_c)
    ax.text(xs["N"], -0.35, "Tap N\n(ISP-side)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=col_n)
    ax.text(xs["S"], -0.35, "Internet\nServer", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=col_srv)

    # Packet trajectories (shifted downward so top of tc netem box is completely clear)
    t_c1, t_n1, t_s1 = 1.25, 2.25, 2.45
    t_s2, t_n2, t_c2 = 2.65, 2.85, 3.85
    t_c3, t_n3, t_s3 = 4.20, 5.20, 5.40

    arrow_kw_up = dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", lw=1.4, color="#222222", zorder=5)
    arrow_kw_dn = dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", lw=1.4, color="#009E73", zorder=5)

    ax.annotate("", xy=(xs["S"], t_s1), xytext=(xs["C"], t_c1), arrowprops=arrow_kw_up)
    ax.annotate("", xy=(xs["C"], t_c2), xytext=(xs["S"], t_s2), arrowprops=arrow_kw_dn)
    ax.annotate("", xy=(xs["S"], t_s3), xytext=(xs["C"], t_c3), arrowprops=arrow_kw_up)

    for tc, tn, col in [(t_c1, t_n1, "#222222"), (t_c2, t_n2, "#009E73"), (t_c3, t_n3, "#222222")]:
        ax.scatter([xs["C"], xs["N"]], [tc, tn], s=20, color=col, zorder=6)

    # Packet labels placed cleanly between C and N
    ax.text(1.82, 1.50, "1: Client Initial (+1)", fontsize=6.3, ha="center", color="#222222",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=7)
    ax.text(1.82, 3.12, "2: Server HS (-1)", fontsize=6.3, ha="center", color="#006E51",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=7)
    ax.text(1.82, 4.46, "3: Client ACK (+1)", fontsize=6.3, ha="center", color="#222222",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=7)

    # Left brackets for Tap C
    draw_bracket(ax, xs["C"] - 0.14, t_c1, t_c2, side="left", color=col_c, lw=1.6)
    ax.text(xs["C"] - 0.36, (t_c1 + t_c2) / 2,
            "Server-resp.\n(+1→-1):\nRTT_net+200ms\n(INFLATED)",
            ha="right", va="center", fontsize=6.6, fontweight="bold", color=col_c)

    draw_bracket(ax, xs["C"] - 0.14, t_c2 + 0.04, t_c3, side="left", color="#666666", lw=1.2)
    ax.text(xs["C"] - 0.36, (t_c2 + t_c3) / 2 + 0.25,
            "Client-react.\n(-1→+1): t_cli\n(unchanged)",
            ha="right", va="center", fontsize=6.5, color="#444444")

    # Right brackets for Tap N (placed cleanly to the right of Server lifeline via thin leader lines)
    bx = xs["S"] + 0.22
    # thin horizontal dotted guides from Tap N to bracket
    for ty in (t_n1, t_n2, t_n3):
        ax.plot([xs["N"] + 0.08, bx - 0.04], [ty, ty], color="#BBBBBB", lw=0.7, ls=":", zorder=2)

    draw_bracket(ax, bx, t_n1, t_n2 - 0.03, side="right", color="#666666", lw=1.2)
    ax.text(bx + 0.22, (t_n1 + t_n2) / 2 - 0.10,
            "Server-resp.\n(+1→-1): RTT_net\n(unchanged)",
            ha="left", va="center", fontsize=6.5, color="#444444")

    draw_bracket(ax, bx, t_n2 + 0.04, t_n3, side="right", color=col_n, lw=1.6)
    ax.text(bx + 0.22, (t_n2 + t_n3) / 2,
            "Client-react.\n(-1→+1):\nt_cli + 200 ms\n(INFLATED)",
            ha="left", va="center", fontsize=6.8, fontweight="bold", color=col_n)

    # Time arrow on far left
    ax.annotate("", xy=(-2.22, 5.25), xytext=(-2.22, 0.75),
                arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.0))
    ax.text(-2.30, 3.00, "Time", rotation=90, ha="right", va="center", fontsize=7.0, color="#666666")

    ax.set_title("(a) Timing Asymmetry Under +200 ms RTT", pad=4, fontweight="bold")


def draw_panel_b(ax, stats: dict):
    conds = ["BASE-test", "RTT20", "RTT50", "RTT100", "RTT200"]
    labels = ["BASE", "+20", "+50", "+100", "+200"]
    x = np.arange(len(conds))

    n_srv = [stats["n"][c]["srv_p90"] for c in conds]
    n_cli = [stats["n"][c]["cli_p90"] for c in conds]
    c_srv = [stats["c"][c]["srv_p90"] for c in conds]
    c_cli = [stats["c"][c]["cli_p90"] for c in conds]

    ax.plot(x, c_srv, marker="o", ms=5, lw=1.9, color="#D55E00", label="Tap C: Server-resp. (+1→-1)")
    ax.plot(x, n_cli, marker="s", ms=5, lw=1.9, color="#0072B2", label="Tap N: Client-react. (-1→+1)")
    ax.plot(x, n_srv, marker="^", ms=5, lw=1.4, ls="--", color="#56B4E9", label="Tap N: Server-resp. (+1→-1)")
    ax.plot(x, c_cli, marker="v", ms=5, lw=1.4, ls="--", color="#E69F00", label="Tap C: Client-react. (-1→+1)")

    # Clean endpoint labels without touching legend
    ax.annotate(f"{c_srv[-1]:.0f} ms", xy=(4, c_srv[-1]), xytext=(4.05, c_srv[-1] + 13),
                ha="center", fontsize=7.0, fontweight="bold", color="#D55E00")
    ax.annotate(f"{n_cli[-1]:.0f} ms", xy=(4, n_cli[-1]), xytext=(4.02, n_cli[-1] - 20),
                ha="center", fontsize=7.0, fontweight="bold", color="#0072B2")
    ax.annotate(f"{n_srv[-1]:.0f} ms", xy=(4, n_srv[-1]), xytext=(3.92, n_srv[-1] + 11),
                ha="center", fontsize=6.8, color="#0072B2")
    ax.annotate(f"{c_cli[-1]:.0f} ms", xy=(4, c_cli[-1]), xytext=(3.92, c_cli[-1] + 11),
                ha="center", fontsize=6.8, color="#B87300")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.25, 4.55)
    ax.set_xlabel("Added Round-Trip Delay (ms)")
    ax.set_ylabel("90th-Percentile Turnaround IPT (ms)")
    ax.set_ylim(-5, 295)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", handlelength=1.8)
    ax.set_title("(b) Empirical Turnaround IPT (p90, ≥30-pkt)", pad=4, fontweight="bold")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot N vs. C vantage-point turnaround timing asymmetry.")
    parser.add_argument("--phase-dir", type=Path, default=Path("data/controlled/main"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)

    stats = load_turnaround_stats(args.phase_dir)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 3.05),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.28}
    )
    draw_panel_a(ax1)
    draw_panel_b(ax2, stats)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = args.out_dir / "fig_vantage_timing_asymmetry.pdf"
    out_png = args.out_dir / "fig_vantage_timing_asymmetry.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
