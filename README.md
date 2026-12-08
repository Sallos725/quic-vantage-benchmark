# Where You Tap Matters for Encrypted QUIC Traffic Classification

Official testbed scripts, labeled dual-vantage QUIC flow features, and reproducibility code for:

> **Where You Tap Matters for Encrypted QUIC Traffic Classification**  
> Weonjoon Kim and Jihoon Ryoo  
> *Department of Computer Science, SUNY Korea & Stony Brook University*

---

## Overview

Pretrained packet-metadata classifiers (such as `30pktTCNET_256` and our padding-masked `Packet2SourceTransformer`, `P2S-L`) exceed 90% accuracy on ISP backbone benchmarks, yet real-world monitors operate from different vantage points and over impaired access paths.

This repository releases:
1. **Dual-vantage Linux `netns`/`veth`/`tc` testbed** (`scripts/netns_lab.sh`, `scripts/run_controlled_rounds.sh`, `scripts/controlled_session.py`) that applies 11 single-variable impairments (`RTT20/50/100/200`, `BW20/5/1`, `LOSS1/5`, `JIT5/20`) and simultaneously captures live QUIC traffic on both sides of the impaired link.
2. **Labeled dual-vantage dataset (`data/controlled/main/flows_{n,c}.npz`)** covering **2,600 live sessions** (40 randomized rounds × 13 conditions × 5 QUIC services: YouTube, Google Drive, Google Docs, Spotify, Discord), totaling **10,456 labeled flows at Tap N** and **10,444 labeled flows at Tap C**, plus packet-hash manipulation checks (`manipulation.json`).
3. **Full evaluation, adaptation, and representation-geometry code** reproducing **Tables I–V** and **Figures 1–6** of the paper, along with precomputed JSON summaries for immediate verification.

### Key Findings

| Finding | Summary |
| :--- | :--- |
| **F1 (Ceiling Effects)** | A 5-app benchmark saturates at 100.0% baseline and hides **−22.7 to −53.5 pp** drops under `BW1` (1 Mbit/s) and earlier delay degradation (`RTT50`/`RTT100`) exposed on non-saturated 14/18-class sub-service tasks. |
| **F2 (Vantage-Point Asymmetry)** | The same +200 ms added RTT costs **−3.8 pp at Tap N** (ISP side) vs. **−41.7 pp at Tap C** (client side) on 5-app `30pktTCNET_256+LR`, because added delay inflates server-response turnarounds (`+1 → -1`) at Tap C but client-reaction turnarounds (`-1 → +1`) at Tap N. |
| **F3 (Lightweight Calibration)** | Refitting only the scaler + linear head with $k \le 5$ target sessions/app restores `RTT200` to baseline; two extreme anchors (`RTT200+BW1`, $k=3$) recover 73–74% of all-11 adaptation gains on 14-class (and match `ALL_11` on 5-app) at 1/5 labeling cost; and `N → C` transfer recovers client-side delay collapse without client labels. |
| **F4 (Random-Loss Boundary)** | Under 5% random packet loss (`LOSS5`), linear, 2-layer MLP, LoRA ($r=8$), and last-block partial fine-tuning heads gain at most **+1.8 pp** from $k=5$ sessions because random drops scatter packet indices within classes (14-class Fisher ratio −41–47%). |

---

## Dual-Vantage Testbed Architecture

```mermaid
flowchart LR
    subgraph ClientNS["Client netns (qp2s-client)"]
        Browser["Chrome for Testing + Xvfb\n(NetLog ground truth)"]
        QC0["qc0 — Tap C\n(Client-side tap)"]
        Browser --- QC0
    end

    subgraph LinkNS["Link netns (qp2s-link)"]
        QM0["qm0 (egress: downlink tc)"]
        QM1["qm1 (egress: uplink tc)"]
        QM0 <-->|"tc netem / tbf\n(RTT, BW, LOSS, JIT)"| QM1
    end

    subgraph Host["Host Router"]
        QH0["qh0 — Tap N\n(ISP-side tap, pre-NAT)"]
        NAT["IPv4 NAT\n(GSO/GRO/TSO off)"]
        QH0 --- NAT
    end

    Internet(("Live Internet\n5 QUIC Services"))

    QC0 <==>|"veth pair"| QM0
    QM1 <==>|"veth pair"| QH0
    NAT <==> Internet
```

- **Tap `N` (`qh0`, pre-NAT):** Impairments sit on the client side of the tap, matching ISP backbone probes (e.g., CESNET).
- **Tap `C` (`qc0`):** Impairments sit on the server side of the tap, matching firewalls, home gateways, and end-host agents.
- Payload-hash matching between `c.pcap` and `n.pcap` verifies exact one-way delay, loss, peak throughput, and 0.000% within-flow reordering (`scripts/controlled_manipulation.py`).

---

## Repository Structure

```text
├── configs/
│   ├── cesnet_xs.yaml                   # CESNET-QUIC22 training config (P2S-L / XS)
│   ├── default.yaml                     # Default model/training hyperparameters
│   └── controlled_targets.example.json  # Template target URLs for live testbed runs
├── data/controlled/main/
│   ├── flows_n.npz                      # 10,456 labeled Tap N flows (PPI tensors + labels)
│   ├── flows_c.npz                      # 10,444 labeled Tap C flows (PPI tensors + labels)
│   ├── schedule.json                    # 40-round randomized capture schedule (2,600 sessions)
│   ├── manipulation.json                # Per-session packet-hash verification metrics (Table I)
│   ├── session_summary.json             # Compact failed/timeout/playback summary
│   └── *_result_{n,c}.json, p0_*.json   # Precomputed evaluation, adaptation & geometry outputs
├── results/
│   ├── p1_cross_condition_transfer.json # Zero-shot, multi-anchor & cross-vantage transfer (Table IV)
│   ├── p2_subservice14_supplement.json  # 14-class geometry, multi-anchor & N↔C transfer (Tables IV–V)
│   └── perturb_*.json                   # Synthetic backbone perturbation summaries (Section III, Fig. 1)
├── scripts/                             # Testbed, preprocessing, evaluation, adaptation & plotting scripts
├── src/quic_p2s/                        # Packet2SourceTransformer, preprocessing, perturbations, provenance
└── tests/                               # Unit tests for preprocessing, models, perturbations, labeling
```

---

## Dataset Schema (`flows_n.npz`, `flows_c.npz`)

Each compressed NumPy archive contains per-flow arrays aligned along axis 0 (`10,456` flows for Tap `N`, `10,444` flows for Tap `C`):

| Key | Shape / Dtype | Description |
| :--- | :--- | :--- |
| `ppi` | `(N, 3, 30)` `float32` | First 30 packets per flow: channel `0` = inter-packet time (ms), channel `1` = direction (`+1` client→server, `-1` server→client), channel `2` = UDP payload size (bytes); zero-padded for flows `< 30` packets. |
| `packets` | `(N,)` `int64` | Total packets observed in the QUIC flow (`>= 30` used for `30pktTCNET_256`). |
| `app` | `(N,)` `int64` | Application index into `apps` (`youtube`, `google-drive`, `google-docs`, `spotify`, `discord`). |
| `round` | `(N,)` `int64` | Capture round index (`1..40`), used for round-clustered bootstrapping and 40-round LORO. |
| `slot` | `(N,)` `int64` | Randomized session slot index within the round (`1..65`). |
| `condition` | `(N,)` `str` | Network condition (`BASE`, `RTT20/50/100/200`, `BW20/5/1`, `LOSS1/5`, `JIT5/20`). |
| `role` | `(N,)` `str` | `train` or `test` (splits `BASE` into `BASE-train` and `BASE-test`). |
| `dir` | `(N,)` `str` | Session identifier (`rXX/YYY_COND_app`). |
| `host` | `(N,)` `str` | Canonical NetLog sub-service hostname (18 functional sub-services; dynamic YouTube CDN edge nodes normalized to `*.googlevideo.com` and `*.c.youtube.com`). |
| `apps` | `(5,)` `str` | Ordered application class names. |

---

## Quickstart & Reproducibility

### 1. Environment Setup

Requires Python 3.11 or 3.12 and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
uv sync
uv run pytest
```

Pretrained `30pktTCNET_256` weights (`CESNET_QUIC22_Week46_Domains`) are downloaded automatically on first run by `cesnet-models` into `checkpoints/pretrained/`.

### 2. Reproducing Paper Tables & Figures

All controlled-experiment results below run directly on the released `data/controlled/main/flows_{n,c}.npz` without raw PCAPs.

| Paper Element | Command |
| :--- | :--- |
| **Table I** (Manipulation checks & flow counts) + **Table II** (Pre-specified 5-app results at `N` and `C`) | `uv run python scripts/evaluate_controlled.py main data/controlled/main --side n`<br>`uv run python scripts/evaluate_controlled.py main data/controlled/main --side c` |
| **Table III** (14/18-class sub-service benchmarks & variable-length slices) | `uv run python scripts/evaluate_controlled_p0.py data/controlled/main --side n`<br>`uv run python scripts/evaluate_controlled_p0.py data/controlled/main --side c` |
| **Fig. 4** (Vantage-point turnaround timing asymmetry) | `uv run python scripts/plot_vantage_timing_asymmetry.py --phase-dir data/controlled/main --out-dir figures` |
| **Section VI-C** (Feature ablations, simulation mismatch, `turn_shift` & `per_direction` normalizations) | `uv run python scripts/analyze_controlled_features.py data/controlled/main --side n`<br>`uv run python scripts/analyze_controlled_features.py data/controlled/main --side c`<br>`uv run python scripts/normalize_controlled.py data/controlled/main --side n`<br>`uv run python scripts/normalize_controlled.py data/controlled/main --side c` |
| **Table IV & Fig. 5** (Few-shot, two-anchor multi-condition, zero-shot & cross-vantage adaptation) | `uv run python scripts/adapt_controlled.py data/controlled/main --side n`<br>`uv run python scripts/adapt_controlled.py data/controlled/main --side c`<br>`uv run python scripts/p1_cross_condition_transfer.py data/controlled/main --out results/p1_cross_condition_transfer.json`<br>`uv run python scripts/p2_subservice14_supplement.py data/controlled/main --out results/p2_subservice14_supplement.json` |
| **Table V & Fig. 6** (Representation geometry, `WithinLev`, & 2×3 MLP / LoRA / Partial FT / `SynL5` hierarchy) | `uv run python scripts/analyze_loss_geometry.py data/controlled/main --side n`<br>`uv run python scripts/analyze_loss_geometry.py data/controlled/main --side c`<br>`uv run python scripts/adapt_controlled_deep.py data/controlled/main --side n`<br>`uv run python scripts/adapt_controlled_deep.py data/controlled/main --side c` |
| **Section III & Fig. 1** (Backbone `P2S-L` training & synthetic perturbations on `CESNET-QUIC22`) | `uv run python scripts/download_dataset.py --dataset quic22 --size L`<br>`uv run python scripts/train.py --config configs/cesnet_xs.yaml --size L --max-packets 30 --no-flow-stats --ppi-embedding discrete`<br>`uv run python scripts/perturb_eval.py --checkpoints <CKPTS> --test-period W-2022-45 --out results/perturb_quic22_l.json` |

> **Note:** Precomputed outputs for all tables above are already included in `data/controlled/main/` and `results/` so reviewers can verify every reported number immediately. Commands using `30pktTCNET_256` alone require no custom checkpoints; commands that also evaluate `P2S-L` accept `--p2s-checkpoint` (or read trained `P2S` checkpoints from `checkpoints/`) obtained via `scripts/train.py` on `CESNET-QUIC22` (CC BY 4.0).

### 3. Running the Live Dual-Vantage Testbed (Optional, Linux + Root)

To collect new dual-vantage captures on a Linux host with `iproute2`, `iptables`, `tcpdump`, `ethtool`, `xvfb`, and `playwright`:

1. Copy `configs/controlled_targets.example.json` to `~/.config/quic-p2s/controlled_targets.json` and fill in your dedicated test-account target URLs.
2. Create an isolated logged-in Chrome profile outside the repository:
   ```bash
   bash scripts/login_profile.sh
   ```
3. Generate a randomized capture schedule and run the dual-vantage capture loop:
   ```bash
   uv run python scripts/controlled_schedule.py --phase main --rounds 40 --out data/controlled/custom/schedule.json
   sudo bash scripts/run_controlled_rounds.sh data/controlled/custom
   ```
4. Extract NetLog-labeled flow tensors (`flows_n.npz`, `flows_c.npz`) and packet-hash manipulation checks:
   ```bash
   uv run python scripts/controlled_labels.py data/controlled/custom --side n
   uv run python scripts/controlled_labels.py data/controlled/custom --side c
   uv run python scripts/controlled_manipulation.py data/controlled/custom
   ```

---

## Ethical Considerations & Privacy

- All live captures used dedicated test accounts and scripted, read-only actions on our own host; no third-party user traffic was recorded.
- Raw PCAP files, Chrome NetLogs, session URLs, and browser profiles are **excluded** from this repository. Only derived per-packet metadata arrays (`ppi`: inter-packet times, directions, payload sizes) and canonical service/sub-service labels are released.
- Dynamic CDN edge hostnames in `flows_{n,c}.npz` are normalized to `*.googlevideo.com` and `*.c.youtube.com` so no geographic or ISP edge identifiers are exposed.

---

## License

This project is released under the [MIT License](LICENSE).
