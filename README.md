# DST-GNN + PPO Scheduling Framework for Power Grid Safety Equipment

A dual-channel spatiotemporal graph neural network for demand forecasting, coupled with a constraint-aware Proximal Policy Optimisation (PPO) scheduler for the multi-node, multi-category allocation of power grid safety equipment.

## Contents

This repository is organised in three self-contained packages:

- **[`Data/`](Data/)** — the operational dataset (18 CSVs plus a single-workbook XLSX) covering 14 municipal nodes, 6 equipment categories and 54 consecutive months (January 2020 – June 2024), plus 12 pre-window months of 2019
- **[`Materials/`](Materials/)** — supporting materials: methodology write-up (algorithms, equations, hyperparameter configuration), result tables (Markdown), figures (PNG)
- **[`Code/`](Code/)** — full Python implementation of the framework and all baselines, together with 9 experiment scripts and a one-command runner

Each package contains its own README with details.

## Highlights

- **DST-GNN** — dual-channel architecture combining multi-head graph attention (spatial channel) with dilated causal convolutions (temporal channel), fused through a node-time gate, on a dynamic-weight adjacency `A_ij = η·f + (1-η)·d⁻¹`
- **9 baselines** included: ARIMA, LSTM, CNN-LSTM, T-GCN, STGCN, ASTGCN, Graph WaveNet, iTransformer, DEST-GNN
- **Constraint-aware PPO** with an explicit feasibility projection (Algorithm 2), reward shaping over fulfilment, cost, safety and infeasibility, and reward-guided prediction calibration (Stage III)
- **5 scheduling comparators**: Rule-based, LP oracle (PuLP-CBC), LSTM+PPO, F-MPC (LSTM), F-MPC (DST-GNN)

## Reported performance

At the fixed test split (months 49-54, 2024-01 to 2024-06), the framework achieves:

| Aspect | Metric | Value |
| --- | --- | --- |
| Forecasting | MAE at τ=1 | 3.21 (18.1% lower than T-GCN, 4.7% lower than DEST-GNN) |
| Forecasting | MAE at τ=6 | 6.18 (smallest absolute growth from τ=1 among all models) |
| Scheduling | Service level | 95.6%, 6.3 pts higher than Rule-based |
| Scheduling | Total cost | 121.3 × 10⁴ RMB, 22.6% lower than Rule-based |
| Scheduling | Emergency dispatches | 6 over 6 months (Rule-based: 23) |
| Scheduling | LP-oracle gap | 1.2 pts service, 2.4% cost |

Complete results (Tables 3–13) live in [`Materials/Results/`](Materials/Results/).

## Software stack

| Component | Version |
| --- | --- |
| Language | Python 3.10+ |
| Deep learning | PyTorch ≥ 2.1 |
| Graph learning | PyTorch Geometric ≥ 2.4 |
| Reinforcement learning | Stable-Baselines3 ≥ 2.2 |
| Environment | Gymnasium ≥ 0.29 |
| MILP solver | PuLP with CBC |

## Quick start

```bash
# 1. Clone the repository
git clone <this-repo>
cd <this-repo>

# 2. Install Python dependencies
pip install -r Code/requirements.txt

# 3. Run the full pipeline (data is already inside Code/data/raw/)
cd Code
python -m experiments.run_all --fast    # smoke test, ~30 seconds
python -m experiments.run_all           # regular training budget

# 4. Inspect the results
ls figures/                              # 9 generated PNGs
ls results/                              # 11 Markdown tables
```

Or open the pre-generated tables and figures directly under [`Materials/`](Materials/) without running anything.

## Individual experiments

```bash
cd Code
python -m experiments.exp1_forecasting        # Tables 3, 4, 5 + Figures 9, 10
python -m experiments.exp2_ablation           # Tables 6, 7
python -m experiments.exp3_scheduling         # Table 9 + Figures 8, 11, 12, 13
python -m experiments.exp4_sensitivity        # Table 8
python -m experiments.exp5_stress             # Table 10 + Figure 14
python -m experiments.exp6_human_review       # Table 11
python -m experiments.exp7_inference_time     # Table 12
python -m experiments.exp8_generalization     # Table 13
python -m experiments.exp9_per_category       # Figure 15
```

## Methodology summary

- **Graph modelling.** Attributed undirected graph over 14 nodes and 38 edges; adjacency `A_ij = η·f_ij + (1-η)·d_ij⁻¹` with `η = 0.5`.
- **DST-GNN.** L = 3 graph-attention layers with H = 4 heads; M = 4 dilated causal convolution layers with dilations {1, 2, 4, 8}; gated multi-scale fusion; 78K parameters total.
- **Scheduling MDP.** State = (inventory, forecast, certification, month encoding). Action = quantised allocation over 38 × 6 = 228 policy heads with 8 levels each. Reward = fulfilment − cost − safety violation − infeasibility.
- **Three-stage training.** Stage I: 200-epoch DST-GNN pre-training with Adam + cosine annealing and early stopping. Stage II: 3,000-episode PPO with (256, 256, 128) actor/critic MLPs. Stage III: reward-guided prediction calibration every 100 episodes with `L_joint = L_pred + 0.1 · L_aux`.

Full methodology, including all equations and algorithm pseudocode, lives in [`Materials/Methodology/Methodology.md`](Materials/Methodology/Methodology.md).

## Directory tree

```
.
├── README.md                     ← you are here
├── Data/
│   ├── README.md
│   ├── PowerGrid_Safety_Equipment_Dataset.xlsx
│   └── csv/                      18 CSVs (T1 to T18)
├── Materials/
│   ├── README.md
│   ├── Methodology/
│   │   ├── Methodology.md        Full methodology write-up
│   │   └── Hyperparameters.md    Hyperparameter table and splits
│   ├── Results/                  13 Markdown tables (Tables 3-13 + rolling CV + per-category)
│   └── Figures/                  9 PNG figures
└── Code/
    ├── README.md
    ├── config.yaml
    ├── requirements.txt
    ├── data/raw/                 Same 18 CSVs, bundled for self-contained runs
    ├── src/                      Full source code (data, models, training, scheduling, evaluation, visualization)
    └── experiments/              9 experiment scripts + master runner
```

## License

Released for academic and non-commercial research use.
