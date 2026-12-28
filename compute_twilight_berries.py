#!/usr/bin/env python3
"""Compute Twilight berry-value analysis and interactive explorer data.

Reads all quality-filtered Twilight games from KQuity's packed dataset and scores
every berry deposit/kick-in using the 5 held-out CatBoost-60 CV models
(models/catboost_nl90_cv/fold{0..4}/model.kq.json) with pure NumPy evaluation.

Outputs:
  data/twilight_berries.json
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

KQUITY = Path('/home/rrenaud/KQuity-piece-values-shared-ui')
DATA_PATH = Path('/home/rrenaud/KQ_hivemind_data/quality_filtered/encoded/all_games.bin')
OUT_DIR = Path(__file__).resolve().parent / 'data'
OUT_JSON = OUT_DIR / 'twilight_berries.json'

sys.path.insert(0, str(KQUITY))
os.chdir(KQUITY)

import numpy as np
import game_version
from constants import Team
from event_codec import (
    materialize_entries,
    walk_game_events,
    OP_BERRY_DEPOSIT,
    OP_BERRY_KICK_IN,
)
from packed_games import read_packed_games

SLOT_LABELS = [
    'c1r3', 'c1r2', 'c1r1',
    'c2r4', 'c2r3', 'c2r2', 'c2r1',
    'c3r5', 'c3r4', 'c3r3', 'c3r2', 'c3r1',
]
SLOT_COLS = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]
SLOT_ROWS = [3, 2, 1, 4, 3, 2, 1, 5, 4, 3, 2, 1]
MAP_NAMES = ('map_day', 'map_night', 'map_dusk', 'map_twilight')


class FastCatBoost:
    """Fast vectorized pure-NumPy evaluator for kq-catboost-1 JSON models."""

    def __init__(self, path: Path):
        m = json.loads(path.read_text())
        self.scale = float(m['scale'])
        self.bias = float(m['bias'])
        self.num_features = int(m['num_features'])
        self.berry_weights_dict = m.get('berry_weights')
        # Group trees by depth for fast vectorized evaluation
        by_depth: dict[int, list] = {}
        for t in m['trees']:
            d = len(t['f'])
            by_depth.setdefault(d, []).append(t)
        self.groups = []
        for d, trees in by_depth.items():
            f = np.asarray([t['f'] for t in trees], dtype=np.int32)       # (T, d)
            b = np.asarray([t['b'] for t in trees], dtype=np.float32)     # (T, d)
            v = np.asarray([t['v'] for t in trees], dtype=np.float64)     # (T, 2^d)
            shifts = (1 << np.arange(d, dtype=np.int64))[None, None, :]   # (1, 1, d)
            self.groups.append((d, f, b, v, shifts))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        total = np.zeros(n, dtype=np.float64)
        # Process in chunks to keep peak memory small
        chunk = 4096
        for i0 in range(0, n, chunk):
            Xc = X[i0:i0 + chunk]
            acc = np.zeros(len(Xc), dtype=np.float64)
            for d, f, b, v, shifts in self.groups:
                # Xc[:, f] -> (N_c, T, d)
                cond = (Xc[:, f] > b[None, :, :]).astype(np.int64)
                idx = (cond * shifts).sum(axis=2)  # (N_c, T)
                t_idx = np.arange(len(v))[None, :]
                acc += v[t_idx, idx].sum(axis=1)
            total[i0:i0 + chunk] = acc
        raw = self.scale * total + self.bias
        return 1.0 / (1.0 + np.exp(-raw))


_cv_models: list[FastCatBoost] | None = None
_berry_weights: list[list[float]] | None = None


def _init_worker():
    global _cv_models, _berry_weights
    cv_dir = KQUITY / 'models' / 'catboost_nl90_cv'
    _cv_models = [FastCatBoost(cv_dir / f'fold{k}' / 'model.kq.json') for k in range(5)]
    bw_dict = _cv_models[0].berry_weights_dict
    _berry_weights = [bw_dict[n] for n in MAP_NAMES]


def _process_chunk(chunk: list[tuple[int, bytes]]) -> dict:
    """Process a chunk of Twilight games:
    - Per-fill-event marginal KQuity delta (berries 1..12)
    - Per-mask (0..4095) empirical unique-game, time-weighted, and KQuity stats
    - Sampled real Twilight states (for counterfactual PD situations)
    """
    # Per-fill accumulators
    # k = 1..12 (index 0..11)
    # groups: overall (0), col 1..3 (1..3), deposit (4), kick_in (5), behind (6), tied (7), ahead (8)
    n_groups = 9
    fill_n = np.zeros((12, n_groups), dtype=np.int64)
    fill_sum = np.zeros((12, n_groups), dtype=np.float64)
    fill_sq = np.zeros((12, n_groups), dtype=np.float64)
    fill_wp_bef = np.zeros(12, dtype=np.float64)
    fill_wp_aft = np.zeros(12, dtype=np.float64)

    # Per-slot x stage (0: all, 1: early 1-4, 2: mid 5-8, 3: late 9-11)
    slot_n = np.zeros((12, 4), dtype=np.int64)
    slot_sum = np.zeros((12, 4), dtype=np.float64)
    slot_sq = np.zeros((12, 4), dtype=np.float64)

    # Per-mask accumulators (0..4095)
    mask_games = np.zeros(4096, dtype=np.int64)
    mask_wins = np.zeros(4096, dtype=np.int64)
    mask_time = np.zeros(4096, dtype=np.float64)
    mask_time_win = np.zeros(4096, dtype=np.float64)
    mask_kq_n = np.zeros(4096, dtype=np.int64)
    mask_kq_sum = np.zeros(4096, dtype=np.float64)

    # Per-count unique-reach (0..11)
    cnt_games = np.zeros(12, dtype=np.int64)
    cnt_wins = np.zeros(12, dtype=np.int64)

    # Reservoir of real states for counterfactual PD (keep ~1 state per 20 games per chunk)
    sampled_rows = []
    n_games_ok = 0

    for gi, (gid, enc) in enumerate(chunk):
        X, _y, _g, ts_arr = materialize_entries(
            [(gid, enc)],
            berry_difficulty=True,
            berry_weights=_berry_weights,
            history=True,
        )
        if len(X) == 0:
            continue

        # Walk events to track masks, berry fills, and exact alignment with X
        j = -1
        fills = []  # (row_j, team, slot, new_k, is_kick, opp_k_before)
        masks_by_row = []  # (blue_mask, gold_mask) for each row j
        seen_masks = [{0}, {0}]
        seen_cnts = [{0}, {0}]
        hit_12 = False
        gs = None
        last_ts = 0.0
        last_masks = (0, 0)
        game_mask_time = [{}, {}]  # team -> {mask: seconds}
        prev_fd = None

        for rel_ts, op, payload, gs in walk_game_events(enc):
            # Current masks BEFORE op
            b_fd = gs.teams[0].food_deposited
            g_fd = gs.teams[1].food_deposited
            bm = 0
            gm = 0
            bc = 0
            gc = 0
            for s in range(12):
                if b_fd[s]:
                    bm |= (1 << s)
                    bc += 1
                if g_fd[s]:
                    gm |= (1 << s)
                    gc += 1

            # Accumulate time spent in previous mask before either team hits 12
            if not hit_12 and rel_ts > last_ts:
                dt = rel_ts - last_ts
                game_mask_time[0][last_masks[0]] = game_mask_time[0].get(last_masks[0], 0.0) + dt
                game_mask_time[1][last_masks[1]] = game_mask_time[1].get(last_masks[1], 0.0) + dt
            last_ts = rel_ts
            last_masks = (bm, gm)

            if bc >= 12 or gc >= 12:
                hit_12 = True

            if not hit_12:
                seen_masks[0].add(bm)
                seen_masks[1].add(gm)
                seen_cnts[0].add(bc)
                seen_cnts[1].add(gc)

            if rel_ts > 5.0:
                j += 1
                masks_by_row.append((bm, gm, hit_12))
                if not hit_12 and op in (OP_BERRY_DEPOSIT, OP_BERRY_KICK_IN):
                    # We'll identify which team & slot changed by comparing with the next event's gs
                    # Store placeholder; resolve on next iteration or end
                    fills.append([j, op == OP_BERRY_KICK_IN, bm, gm, bc, gc])

        if gs is None or gs.winning_team is None or j + 1 != len(X):
            continue

        n_games_ok += 1
        blue_won = 1 if gs.winning_team == Team.BLUE else 0
        wins_t = (blue_won, 1 - blue_won)

        # Unique-reach mask & count stats
        for t in (0, 1):
            w = wins_t[t]
            for m in seen_masks[t]:
                mask_games[m] += 1
                mask_wins[m] += w
            for c in seen_cnts[t]:
                if c < 12:
                    cnt_games[c] += 1
                    cnt_wins[c] += w
            for m, dt in game_mask_time[t].items():
                mask_time[m] += dt
                if w:
                    mask_time_win[m] += dt

        # Score needed rows with the held-out CV model for this game
        fold = int(gid) % 5
        model = _cv_models[fold]

        # Collect row indices needed: all fill before/after rows + up to 8 sampled rows for mask KQuity
        needed = set()
        for f in fills:
            rj = f[0]
            needed.add(rj)
            if rj + 1 < len(X):
                needed.add(rj + 1)
        # Also sample every 5th row for mask KQuity averages
        for rj in range(0, len(X), 5):
            if not masks_by_row[rj][2]:
                needed.add(rj)

        if not needed:
            continue
        needed_sorted = sorted(needed)
        pos = {rj: idx for idx, rj in enumerate(needed_sorted)}
        p_blue = model.predict(X[needed_sorted])

        # Accumulate KQuity WP per mask on sampled rows
        for rj in range(0, len(X), 5):
            bm, gm, h12 = masks_by_row[rj]
            if not h12:
                pb = p_blue[pos[rj]]
                mask_kq_n[bm] += 1
                mask_kq_sum[bm] += pb
                mask_kq_n[gm] += 1
                mask_kq_sum[gm] += (1.0 - pb)

        # Resolve each fill event's team, slot, and delta
        # Final masks after last event
        f_bm = sum((1 << s) for s in range(12) if gs.teams[0].food_deposited[s])
        f_gm = sum((1 << s) for s in range(12) if gs.teams[1].food_deposited[s])

        for rj, is_kick, bm0, gm0, bc0, gc0 in fills:
            if rj + 1 < len(masks_by_row):
                bm1, gm1, _ = masks_by_row[rj + 1]
            else:
                bm1, gm1 = f_bm, f_gm

            db = bm1 ^ bm0
            dg = gm1 ^ gm0
            if db and not dg and (db & (db - 1)) == 0:
                team = 0
                slot = db.bit_length() - 1
                new_k = bc0 + 1
                opp_k = gc0
            elif dg and not db and (dg & (dg - 1)) == 0:
                team = 1
                slot = dg.bit_length() - 1
                new_k = gc0 + 1
                opp_k = bc0
            else:
                continue

            if not (1 <= new_k <= 12):
                continue

            pb_bef = p_blue[pos[rj]]
            wp_bef = pb_bef if team == 0 else (1.0 - pb_bef)
            if new_k == 12:
                wp_aft = 1.0
            elif rj + 1 < len(X):
                pb_aft = p_blue[pos[rj + 1]]
                wp_aft = pb_aft if team == 0 else (1.0 - pb_aft)
            else:
                continue

            delta_pp = (wp_aft - wp_bef) * 100.0
            ki = new_k - 1
            col = SLOT_COLS[slot]  # 1, 2, 3
            diff_before = (new_k - 1) - opp_k
            race_g = 6 if diff_before <= -2 else (8 if diff_before >= 2 else 7)
            type_g = 5 if is_kick else 4

            for g_idx in (0, col, type_g, race_g):
                fill_n[ki, g_idx] += 1
                fill_sum[ki, g_idx] += delta_pp
                fill_sq[ki, g_idx] += delta_pp * delta_pp
            fill_wp_bef[ki] += wp_bef * 100.0
            fill_wp_aft[ki] += wp_aft * 100.0

            if new_k <= 11:
                stage = 1 if new_k <= 4 else (2 if new_k <= 8 else 3)
                for st in (0, stage):
                    slot_n[slot, st] += 1
                    slot_sum[slot, st] += delta_pp
                    slot_sq[slot, st] += delta_pp * delta_pp

        # Collect a few real states for counterfactual PD (every 4th game, pick 2 random-ish non-12 rows)
        if gi % 4 == 0:
            valid_r = [r for r in range(len(X)) if not masks_by_row[r][2]]
            if len(valid_r) >= 4:
                step = max(1, len(valid_r) // 3)
                for r in valid_r[::step][:3]:
                    sampled_rows.append(X[r].copy())

    return {
        'n_games': n_games_ok,
        'fill_n': fill_n,
        'fill_sum': fill_sum,
        'fill_sq': fill_sq,
        'fill_wp_bef': fill_wp_bef,
        'fill_wp_aft': fill_wp_aft,
        'slot_n': slot_n,
        'slot_sum': slot_sum,
        'slot_sq': slot_sq,
        'mask_games': mask_games,
        'mask_wins': mask_wins,
        'mask_time': mask_time,
        'mask_time_win': mask_time_win,
        'mask_kq_n': mask_kq_n,
        'mask_kq_sum': mask_kq_sum,
        'cnt_games': cnt_games,
        'cnt_wins': cnt_wins,
        'sampled_rows': np.asarray(sampled_rows, dtype=np.float32) if sampled_rows else np.empty((0, 60), dtype=np.float32),
    }


def compute_counterfactual_tables(sampled_X: np.ndarray, prod_model: FastCatBoost, weights: list[float]) -> dict:
    """Compute CatBoost-60 counterfactual Win% curves over (raw_k, adj_grid)
    for Average Twilight game and a 5x3 grid of (opp_berries x military_balance).
    """
    from symmetry import swap_teams

    # Symmetry-augment sampled_X so Blue perspective is perfectly symmetric
    y_dummy = np.zeros(len(sampled_X), dtype=np.int8)
    Xs, _ = swap_teams(sampled_X[:, :52], y_dummy)
    # Swap berry difficulty [52, 53] and history [54..59]
    Xs_full = np.empty_like(sampled_X)
    Xs_full[:, :52] = Xs
    Xs_full[:, 52] = sampled_X[:, 53]
    Xs_full[:, 53] = sampled_X[:, 52]
    Xs_full[:, 54:60] = sampled_X[:, [55, 54, 57, 56, 59, 58]]
    X_all = np.vstack([sampled_X, Xs_full])

    # Precompute min/max adj_berry_count for each raw berry count k = 0..11
    w_sorted = sorted(weights)
    adj_bounds = []
    adj_grids = []
    N_GRID = 9
    for k in range(12):
        n_empty = 12 - k
        # Smallest adj = hardest n_empty holes remain empty
        min_adj = 12.0 - sum(w_sorted[12 - n_empty:])
        # Largest adj = easiest n_empty holes remain empty
        max_adj = 12.0 - sum(w_sorted[:n_empty])
        adj_bounds.append([round(min_adj, 4), round(max_adj, 4)])
        if abs(max_adj - min_adj) < 1e-6:
            adj_grids.append([round(min_adj, 4)])
        else:
            adj_grids.append([round(float(v), 4) for v in np.linspace(min_adj, max_adj, N_GRID)])

    rng = np.random.default_rng(42)

    def eval_curve(X_base: np.ndarray, max_n: int = 600) -> list[list[float]]:
        if len(X_base) > max_n:
            idx = rng.choice(len(X_base), size=max_n, replace=False)
            X_base = X_base[idx]
        curves = []
        for k in range(12):
            grid = adj_grids[k]
            vals = []
            X_mod = X_base.copy()
            X_mod[:, 1] = float(k)
            for adj in grid:
                X_mod[:, 52] = float(adj)
                p = prod_model.predict(X_mod)
                vals.append(round(float(p.mean() * 100.0), 3))
            curves.append(vals)
        return curves

    # Team 0 (Blue) is "us", Team 1 (Gold) is "opponent"
    opp_berries = X_all[:, 21]
    our_w = X_all[:, 2] + X_all[:, 3]
    opp_w = X_all[:, 22] + X_all[:, 23]
    mil_diff = our_w - opp_w

    situations = {}
    situations['avg'] = {
        'label': 'Average Twilight game',
        'desc': 'Counterfactual average across all real Twilight game states',
        'n_base': int(min(len(X_all), 1200)),
        'curves': eval_curve(X_all, max_n=1200),
    }

    opp_buckets = [
        ('0', 0, 1, 'Opp 0–1 berries'),
        ('3', 2, 4, 'Opp 2–4 berries'),
        ('6', 5, 7, 'Opp 5–7 berries'),
        ('9', 8, 10, 'Opp 8–10 berries'),
        ('11', 11, 11, 'Opp 11 berries'),
    ]
    mil_buckets = [
        ('behind', lambda d: d <= -1, 'Behind on military'),
        ('even', lambda d: d == 0, 'Even military'),
        ('ahead', lambda d: d >= 1, 'Ahead on military'),
    ]

    for ob_key, lo, hi, ob_lbl in opp_buckets:
        ob_mask = (opp_berries >= lo) & (opp_berries <= hi)
        for mb_key, mb_fn, mb_lbl in mil_buckets:
            mask = ob_mask & mb_fn(mil_diff)
            sub = X_all[mask]
            key = f'opp{ob_key}_{mb_key}'
            situations[key] = {
                'label': f'{ob_lbl}, {mb_lbl.lower()}',
                'opp': ob_key,
                'mil': mb_key,
                'n_base': int(min(len(sub), 500)),
                'curves': eval_curve(sub, max_n=500),
            }

    return {
        'adj_bounds': adj_bounds,
        'adj_grids': adj_grids,
        'situations': situations,
    }


def main():
    t0 = time.time()
    print('Loading Twilight games from', DATA_PATH, flush=True)
    twilight_games = []
    for gid, enc in read_packed_games(str(DATA_PATH)):
        map_idx, _gol, _vid = game_version.unpack_header(enc[0])
        if map_idx == 3:
            twilight_games.append((gid, enc))
    print(f'Found {len(twilight_games):,} Twilight games in {time.time() - t0:.1f}s', flush=True)

    chunk_size = 500
    chunks = [twilight_games[i:i + chunk_size] for i in range(0, len(twilight_games), chunk_size)]
    workers = min(16, os.cpu_count() or 4)
    print(f'Processing {len(chunks)} chunks across {workers} workers...', flush=True)

    n_games_total = 0
    fill_n = np.zeros((12, 9), dtype=np.int64)
    fill_sum = np.zeros((12, 9), dtype=np.float64)
    fill_sq = np.zeros((12, 9), dtype=np.float64)
    fill_wp_bef = np.zeros(12, dtype=np.float64)
    fill_wp_aft = np.zeros(12, dtype=np.float64)
    slot_n = np.zeros((12, 4), dtype=np.int64)
    slot_sum = np.zeros((12, 4), dtype=np.float64)
    slot_sq = np.zeros((12, 4), dtype=np.float64)
    mask_games = np.zeros(4096, dtype=np.int64)
    mask_wins = np.zeros(4096, dtype=np.int64)
    mask_time = np.zeros(4096, dtype=np.float64)
    mask_time_win = np.zeros(4096, dtype=np.float64)
    mask_kq_n = np.zeros(4096, dtype=np.int64)
    mask_kq_sum = np.zeros(4096, dtype=np.float64)
    cnt_games = np.zeros(12, dtype=np.int64)
    cnt_wins = np.zeros(12, dtype=np.int64)
    sampled_parts = []

    with mp.get_context('fork').Pool(workers, initializer=_init_worker) as pool:
        for idx, res in enumerate(pool.imap_unordered(_process_chunk, chunks)):
            n_games_total += res['n_games']
            fill_n += res['fill_n']
            fill_sum += res['fill_sum']
            fill_sq += res['fill_sq']
            fill_wp_bef += res['fill_wp_bef']
            fill_wp_aft += res['fill_wp_aft']
            slot_n += res['slot_n']
            slot_sum += res['slot_sum']
            slot_sq += res['slot_sq']
            mask_games += res['mask_games']
            mask_wins += res['mask_wins']
            mask_time += res['mask_time']
            mask_time_win += res['mask_time_win']
            mask_kq_n += res['mask_kq_n']
            mask_kq_sum += res['mask_kq_sum']
            cnt_games += res['cnt_games']
            cnt_wins += res['cnt_wins']
            if len(res['sampled_rows']):
                sampled_parts.append(res['sampled_rows'])
            if (idx + 1) % 10 == 0 or idx + 1 == len(chunks):
                print(f'  {idx + 1}/{len(chunks)} chunks ({time.time() - t0:.1f}s)', flush=True)

    sampled_X = np.vstack(sampled_parts)
    print(f'Processed {n_games_total:,} games, {int(fill_n[:, 0].sum()):,} berry fills, {len(sampled_X):,} sampled states', flush=True)

    # Load prod CatBoost-60 model and Twilight metadata
    prod_model = FastCatBoost(KQUITY / 'models' / 'catboost_nl90' / 'model.kq.json')
    twi_weights = prod_model.berry_weights_dict['map_twilight']

    print('Computing counterfactual situation tables...', flush=True)
    cf_tables = compute_counterfactual_tables(sampled_X, prod_model, twi_weights)
    print(f'Counterfactual tables done ({time.time() - t0:.1f}s)', flush=True)

    # Load Twilight slot geometry + empirical CSV metadata
    map_info = json.loads((KQUITY / 'map_structure_info.json').read_text())['map_twilight']
    csv_meta = {}
    with open(KQUITY / 'berry_slot_analysis' / 'qf_results' / 'slots_map_twilight.csv') as f:
        for row in csv.DictReader(f):
            csv_meta[int(row['slot'])] = row

    def mean_se(n, s, sq):
        if n <= 0:
            return 0.0, 0.0
        mu = s / n
        var = max(0.0, sq / n - mu * mu)
        se = float(np.sqrt(var / n))
        return round(float(mu), 4), round(se, 4)

    slots = []
    for s in range(12):
        cm = csv_meta[s]
        x, y = map_info['left_berries'][s]
        d_all, d_all_se = mean_se(slot_n[s, 0], slot_sum[s, 0], slot_sq[s, 0])
        d_e, _ = mean_se(slot_n[s, 1], slot_sum[s, 1], slot_sq[s, 1])
        d_m, _ = mean_se(slot_n[s, 2], slot_sum[s, 2], slot_sq[s, 2])
        d_l, _ = mean_se(slot_n[s, 3], slot_sum[s, 3], slot_sq[s, 3])
        slots.append({
            'slot': s,
            'label': SLOT_LABELS[s],
            'col': SLOT_COLS[s],
            'row': SLOT_ROWS[s],
            'x': x,
            'y': y,
            'weight': round(float(twi_weights[s]), 4),
            'last_loss_pct': round(float(cm['last_loss_rate']) * 100.0, 2),
            'last_km_median_s': round(float(cm['last_km_median_s']), 2),
            'last_share_pct': round(float(cm['last_share']) * 100.0, 2),
            'pref_all': round(float(cm['pref_all']), 3),
            'kick_per_1k': round(float(cm['kick_own_per_1k']) + float(cm['kick_opp_per_1k']), 1),
            'mean_delta_pp': d_all,
            'se_delta_pp': d_all_se,
            'delta_early_pp': d_e,
            'delta_mid_pp': d_m,
            'delta_late_pp': d_l,
        })

    # Marginal berry curve (berries 1..12)
    group_names = ['all', 'c1', 'c2', 'c3', 'deposit', 'kick', 'behind', 'tied', 'ahead']
    marginal = []
    for ki in range(12):
        k = ki + 1
        entry = {'k': k}
        for gi, gname in enumerate(group_names):
            mu, se = mean_se(fill_n[ki, gi], fill_sum[ki, gi], fill_sq[ki, gi])
            entry[gname] = {'n': int(fill_n[ki, gi]), 'mean': mu, 'se': se}
        n_all = fill_n[ki, 0]
        entry['wp_before'] = round(float(fill_wp_bef[ki] / n_all), 2) if n_all else 0.0
        entry['wp_after'] = round(float(fill_wp_aft[ki] / n_all), 2) if n_all else 0.0
        marginal.append(entry)

    # Empirical win% by count (0..11)
    empirical_by_count = []
    for c in range(12):
        n = int(cnt_games[c])
        w = int(cnt_wins[c])
        p = w / n if n else 0.0
        se = float(np.sqrt(p * (1.0 - p) / n)) if n else 0.0
        empirical_by_count.append({
            'k': c,
            'n': n,
            'wins': w,
            'win_pct': round(p * 100.0, 2),
            'se_pct': round(se * 100.0, 2),
        })

    # Compact per-mask dictionary: only store masks with n >= 1
    # [n_games, n_wins, time_s_1dec, time_win_1dec, kq_n, kq_wp_pct_1dec]
    masks_compact = {}
    for m in range(4096):
        n = int(mask_games[m])
        if n == 0:
            continue
        kq_n = int(mask_kq_n[m])
        kq_wp = round(float(mask_kq_sum[m] / kq_n * 100.0), 2) if kq_n else None
        masks_compact[str(m)] = [
            n,
            int(mask_wins[m]),
            round(float(mask_time[m]), 1),
            round(float(mask_time_win[m]), 1),
            kq_n,
            kq_wp,
        ]

    # Top common empty-hole clusters per berry count k = 11, 10, 9, 8, 7
    clusters_by_k = {}
    for k in (11, 10, 9, 8, 7):
        ms = [m for m in range(4096) if bin(m).count('1') == k and mask_games[m] > 0]
        ms.sort(key=lambda m: -mask_games[m])
        total_visits = int(sum(mask_games[m] for m in ms))
        top_list = []
        for m in ms[:15]:
            empties = [s for s in range(12) if not (m & (1 << s))]
            adj = round(12.0 - sum(twi_weights[s] for s in empties), 2)
            n = int(mask_games[m])
            w = int(mask_wins[m])
            top_list.append({
                'mask': m,
                'empties': empties,
                'empty_labels': [SLOT_LABELS[s] for s in empties],
                'k': k,
                'adj': adj,
                'n': n,
                'freq_pct': round(n / total_visits * 100.0, 2) if total_visits else 0.0,
                'win_pct': round(w / n * 100.0, 2),
                'time_win_pct': round(float(mask_time_win[m] / mask_time[m] * 100.0), 2) if mask_time[m] > 0 else None,
                'kq_wp_pct': round(float(mask_kq_sum[m] / mask_kq_n[m] * 100.0), 2) if mask_kq_n[m] > 0 else None,
            })
        clusters_by_k[str(k)] = {
            'total_visits': total_visits,
            'clusters': top_list,
        }

    out = {
        'meta': {
            'map': 'map_twilight',
            'n_games': n_games_total,
            'n_fills': int(fill_n[:, 0].sum()),
            'n_observed_masks': len(masks_compact),
            'model': 'catboost_nl90_cv (5-fold held-out) / catboost_nl90 (counterfactual)',
        },
        'slots': slots,
        'marginal': marginal,
        'empirical_by_count': empirical_by_count,
        'clusters_by_k': clusters_by_k,
        'counterfactual': cf_tables,
        'masks': masks_compact,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, separators=(',', ':')))
    size_kb = OUT_JSON.stat().st_size / 1024
    print(f'\nWrote {OUT_JSON} ({size_kb:.1f} KB) in {time.time() - t0:.1f}s')

    # Print summary table for verification
    print('\n=== Marginal Win Probability Gained per Berry (Twilight, Held-Out CatBoost-60) ===')
    print(f'{"Berry":>5} | {"n":>6} | {"ΔWP all":>8} | {"c1 (hard)":>9} | {"c2 (mid)":>9} | {"c3 (easy)":>9} | {"WP bef→aft":>14} | {"Emp Win%":>8}')
    for row in marginal:
        k = row['k']
        emp = f"{empirical_by_count[k]['win_pct']:5.1f}%" if k < 12 else "100.0%"
        print(
            f'{k:5d} | {row["all"]["n"]:6d} | {row["all"]["mean"]:+7.2f}pp | '
            f'{row["c1"]["mean"]:+8.2f}pp | {row["c2"]["mean"]:+8.2f}pp | {row["c3"]["mean"]:+8.2f}pp | '
            f'{row["wp_before"]:5.1f}%→{row["wp_after"]:5.1f}% | {emp:>8}'
        )


if __name__ == '__main__':
    main()
