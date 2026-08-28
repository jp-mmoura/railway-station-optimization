# Railway Station Location Optimization

**Operations Research + spatial analysis + machine learning** to decide where to place an
urban railway station, balancing **efficiency**, **equity**, **cost** and **robustness** under
demand uncertainty.

The project starts from a **convex continuous-location baseline** and grows, in 18 stages, into
a spatial, multi-objective and robust decision pipeline:

```
Convex model → Spatial data → Transport network → Multi-objective
→ Uncertainty → Robust optimization → Machine learning → Decision
```

The output is **not** a single "optimal point" but a set of **Pareto-optimal alternatives**
with the efficiency × equity × cost × robustness trade-off made explicit for a decision maker.

> Synthetic, deterministic data (`SEED = 42`). The setting evokes Montes Claros (MG, Brazil);
> figures are illustrative, not an official transport study. Notebooks are written in Portuguese.

---

## Highlights

- **Convex baseline** reproduced and validated with an automated acceptance test (global
  optimum guaranteed; 65 multi-starts converge to one solution).
- **~180 synthetic census sectors** with demographics, mobility and a social-vulnerability
  index; demand generated from a latent feature function.
- **Synthetic road network** (NetworkX) with a multi-modal access-**time** model
  (walk + feeder bus + wait) replacing straight-line distance.
- **Efficiency** (`min Σ wᵢ·tᵢⱼ`) and **equity** (`min maxᵢ tᵢⱼ`, minimax) models, plus a
  **scalarized multi-objective** model and an explicit **Pareto frontier**.
- **Uncertainty**: 6 scenarios, **robust optimization** (best worst-case & min–max regret),
  and a **2,000-replication Monte Carlo** reporting each candidate's selection frequency.
- **Machine learning** (Linear / Random Forest / Gradient Boosting, R² ≈ 0.89) to forecast
  demand, fed back into the optimization.
- **Multiple stations** via p-median (greedy + local search) with marginal-gain analysis, and
  a **location + allocation + feeder-network** design (headways, fleet, system cost).
- **Sensitivity analysis** (tornado), **stability tests**, a **non-convex extension**
  (multiple local minima), and a **four-level validation** (mathematical, numerical, data,
  operational — 17/17 checks passing).
- A consolidated **dashboard** and a **managerial recommendation** with alternatives A/B/C.

---

## Repository layout

| Path | Content |
|---|---|
| `notebooks/railway-station-optimization.ipynb` | **Main deliverable** — 18 stages, executed end to end (~1 min) |
| `notebooks/convex-baseline-reference.ipynb` | Convex continuous-location baseline (weighted Weber model, SLSQP) |
| `docs/methodology.md` | Full methodology: 18 stages, architecture, success criteria |
| `scripts/build_notebook.py` | Regenerates the main notebook programmatically |
| `requirements.txt` | Dependencies |

---

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m ipykernel install --user --name estacao

jupyter notebook notebooks/railway-station-optimization.ipynb
```

Headless execution:

```bash
python3 -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=estacao \
  notebooks/railway-station-optimization.ipynb
```

Regenerate the notebook from source:

```bash
python3 scripts/build_notebook.py
```

**Stack:** Python · NumPy · pandas · SciPy · NetworkX · scikit-learn · Matplotlib.

---

## Stage map

| Stage | Section | Summary |
|---|---|---|
| 1 | §1 | Convex baseline + automated acceptance test |
| 2 | §2 | Spatial sectors (demographics, mobility, vulnerability) |
| 3 | §3 | Road network + multi-modal access-time model |
| 4 | §4 | Finite candidate set filtered by corridor / protected zones / spacing |
| 5 | §5 | Efficiency model (weighted total access time) |
| 6 | §6 | Equity model (minimax / 1-center) |
| 7 | §7 | Scalarized multi-objective (efficiency + equity + cost + social) |
| 8 | §8 | Pareto frontier (non-dominated candidates) |
| 9 | §9 | Uncertainty scenarios (demand & travel-time factors) |
| 10 | §10 | Robust optimization (worst-case & min–max regret) |
| 11 | §11 | Monte Carlo (2,000 replications) |
| 12 | §12 | ML demand forecasting → optimization |
| 13 | §13 | Multiple stations (p-median, p = 1..5) |
| 14 | §14 | Location + allocation + feeder network |
| 15 | §15 | Sensitivity analysis (tornado) |
| 16 | §16 | Convex stability test |
| 17 | §17 | Non-convex extension (local minima) |
| 18 | §18 | Four-level validation |
| — | §19 | Dashboard + managerial recommendation |

---

## Resumo (PT-BR)

Projeto de **Pesquisa Operacional + análise espacial + machine learning** para decidir a
localização de uma estação ferroviária urbana, equilibrando **eficiência**, **equidade**,
**custo** e **robustez** sob incerteza de demanda. Parte de um **baseline convexo** de
localização contínua e evolui, em 18 fases, para um pipeline espacial, multiobjetivo e robusto
(`modelo convexo → dados espaciais → rede → multiobjetivo → incerteza → robustez → ML →
decisão`). O resultado é um conjunto de **alternativas Pareto-ótimas** com o trade-off
explicitado — não um único ponto ótimo. O ML entra apenas para **estimar a demanda**; o núcleo
da decisão permanece em otimização. Dados sintéticos e determinísticos (`SEED = 42`). A
metodologia completa está em [`docs/methodology.md`](docs/methodology.md).
