# Twilight Berry Values (`say-yes-to-the-jess`)

Interactive analysis of marginal berry value (berries 1 → 11), hole difficulty, quality vs. quantity tradeoffs, and local empty-hole neighborhoods on **Twilight** in Killer Queen.

**Live page:** https://rrenaud.github.io/say-yes-to-the-jess/

## What's in this repo
- `index.html` / `twilight_berry_values.html` — self-contained interactive visualization (zero external dependencies)
- `build_page.py` — generates `index.html` and `twilight_berry_values.html` from `data/twilight_berries.json`
- `compute_twilight_berries.py`, `compute_combos_and_graph.py`, `compute_cohorts.py` — data pipeline over 34,892 quality-filtered Twilight games using KQuity's preferred model (CatBoost-60, 5-fold held-out CV) and TrueSkill pregame ratings
- `data/twilight_berries.json` — precomputed cohorts (`all_qf`, `tournament`, `late_tourn`), marginal ΔWP, counterfactual situation tables, 1-step transitions, and per-mask empirical counts
