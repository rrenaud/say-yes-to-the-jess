#!/usr/bin/env python3
"""Compute multi-cohort Twilight berry stats:
  - all_qf      : All quality-filtered Twilight games (34,892)
  - high_skill  : Top ~25% rated Twilight games by pessimistic TrueSkill mean(mu - 3*sigma) >= -0.42
  - tournament  : Official tournament Twilight games (source == 'tournament', 1,761)
  - late_tourn  : Late-round caliber tournament games (tournament & pess3 >= -0.35, ~480)

Preserves existing `counterfactual` and `slots` from data/twilight_berries.json,
recomputes marginal ΔWP (held-out CatBoost-60 CV), empirical masks, 1-step edges,
hole impacts, and pair/triple combo synergies for all 4 cohorts in ~22s.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

KQUITY = Path('/home/rrenaud/KQuity-piece-values-shared-ui')
DATA_PATH = Path('/home/rrenaud/KQ_hivemind_data/quality_filtered/encoded/all_games.bin')
RATINGS_PATH = Path('/home/rrenaud/KQuity/player_ratings/pregame_ratings_prod_all.parquet')
JSON_PATH = Path(__file__).resolve().parent / 'data' / 'twilight_berries.json'

sys.path.insert(0, str(KQUITY))
os.chdir(KQUITY)

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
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
MAP_NAMES = ('map_day', 'map_night', 'map_dusk', 'map_twilight')
COHORTS = ['all_qf', 'tournament', 'late_tourn']
COHORT_META = {
    'all_qf': {
        'label': 'All Quality-Filtered',
        'short': 'All QF',
        'desc': 'All competitive quality-filtered Twilight games',
        'edge_min': 5,
        'pair_min': 30,
        'triple_min': 80,
    },
    'tournament': {
        'label': 'Tournament Games',
        'short': 'Tournament',
        'desc': 'Official HiveMind tournament Twilight games (source = tournament)',
        'edge_min': 2,
        'pair_min': 10,
        'triple_min': 15,
    },
    'late_tourn': {
        'label': 'Late-Round Tournament (pess μ−3σ ≥ −0.35)',
        'short': 'Late Tourn',
        'desc': 'Tournament Twilight games above the pessimistic TrueSkill threshold (μ − 3σ ≥ −0.35, top ~27% of tournament games)',
        'edge_min': 2,
        'pair_min': 5,
        'triple_min': 8,
    },
}


class FastCatBoost:
    def __init__(self, path: Path):
        m = json.loads(path.read_text())
        self.scale = float(m['scale'])
        self.bias = float(m['bias'])
        self.berry_weights_dict = m.get('berry_weights')
        by_depth: dict[int, list] = {}
        for t in m['trees']:
            by_depth.setdefault(len(t['f']), []).append(t)
        self.groups = []
        for d, trees in by_depth.items():
            f = np.asarray([t['f'] for t in trees], dtype=np.int32)
            b = np.asarray([t['b'] for t in trees], dtype=np.float32)
            v = np.asarray([t['v'] for t in trees], dtype=np.float64)
            shifts = (1 << np.arange(d, dtype=np.int64))[None, None, :]
            self.groups.append((d, f, b, v, shifts))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        total = np.zeros(n, dtype=np.float64)
        chunk = 4096
        for i0 in range(0, n, chunk):
            Xc = X[i0:i0 + chunk]
            acc = np.zeros(len(Xc), dtype=np.float64)
            for d, f, b, v, shifts in self.groups:
                cond = (Xc[:, f] > b[None, :, :]).astype(np.int64)
                idx = (cond * shifts).sum(axis=2)
                acc += v[np.arange(len(v))[None, :], idx].sum(axis=1)
            total[i0:i0 + chunk] = acc
        return 1.0 / (1.0 + np.exp(-(self.scale * total + self.bias)))


_cv_models: list[FastCatBoost] | None = None
_berry_weights: list[list[float]] | None = None
_cohort_bitmask_by_gid: dict[int, int] | None = None


def _init_worker(cohort_map: dict[int, int]):
    global _cv_models, _berry_weights, _cohort_bitmask_by_gid
    cv_dir = KQUITY / 'models' / 'catboost_nl90_cv'
    _cv_models = [FastCatBoost(cv_dir / f'fold{k}' / 'model.kq.json') for k in range(5)]
    bw_dict = _cv_models[0].berry_weights_dict
    _berry_weights = [bw_dict[n] for n in MAP_NAMES]
    _cohort_bitmask_by_gid = cohort_map


def _empty_cohort_accum():
    return {
        'n_games': 0,
        'fill_n': np.zeros((12, 6), dtype=np.int64),     # 0:all, 1:c1, 2:c2, 3:c3, 4:dep, 5:kick
        'fill_sum': np.zeros((12, 6), dtype=np.float64),
        'fill_sq': np.zeros((12, 6), dtype=np.float64),
        'fill_wp_bef': np.zeros(12, dtype=np.float64),
        'fill_wp_aft': np.zeros(12, dtype=np.float64),
        'mask_games': np.zeros(4096, dtype=np.int64),
        'mask_wins': np.zeros(4096, dtype=np.int64),
        'cnt_games': np.zeros(12, dtype=np.int64),
        'cnt_wins': np.zeros(12, dtype=np.int64),
        'single_empty': np.zeros(12, dtype=np.int64),
        'n_late_obs': 0,
        'edges': defaultdict(int),
    }


def _process_chunk(chunk: list[tuple[int, bytes]]) -> dict:
    acc = [_empty_cohort_accum() for _ in range(3)]

    for gid, enc in chunk:
        cmask = _cohort_bitmask_by_gid.get(gid, 1)  # bit 0 = all_qf always set
        X, _y, _g, _ts = materialize_entries(
            [(gid, enc)],
            berry_difficulty=True,
            berry_weights=_berry_weights,
            history=True,
        )
        if len(X) == 0:
            continue

        j = -1
        fills = []
        masks_by_row = []
        seen_masks = [{0}, {0}]
        seen_cnts = [{0}, {0}]
        seen_late = [set(), set()]
        game_edges = []
        prev_m = [0, 0]
        hit_12 = False
        gs = None

        for rel_ts, op, payload, gs in walk_game_events(enc):
            b_fd = gs.teams[0].food_deposited
            g_fd = gs.teams[1].food_deposited
            bm = gm = bc = gc = 0
            for s in range(12):
                if b_fd[s]:
                    bm |= (1 << s); bc += 1
                if g_fd[s]:
                    gm |= (1 << s); gc += 1

            if not hit_12:
                for t, cur_m, kc in ((0, bm, bc), (1, gm, gc)):
                    if cur_m != prev_m[t]:
                        diff = cur_m ^ prev_m[t]
                        if diff and (diff & (diff - 1)) == 0 and (cur_m & diff):
                            game_edges.append((prev_m[t], cur_m))
                        prev_m[t] = cur_m
                    if kc < 12:
                        seen_masks[t].add(cur_m)
                        seen_cnts[t].add(kc)
                    if 7 <= kc <= 10:
                        seen_late[t].add(cur_m)
                if bc >= 12 or gc >= 12:
                    hit_12 = True

            if rel_ts > 5.0:
                j += 1
                masks_by_row.append((bm, gm, hit_12))
                if not hit_12 and op in (OP_BERRY_DEPOSIT, OP_BERRY_KICK_IN):
                    fills.append((j, op == OP_BERRY_KICK_IN, bm, gm, bc, gc))

        if gs is None or gs.winning_team is None or j + 1 != len(X):
            continue

        # Capture final transition to 12 if needed
        if not hit_12:
            for t in (0, 1):
                fd = gs.teams[t].food_deposited
                cur_m = sum((1 << s) for s in range(12) if fd[s])
                if cur_m != prev_m[t]:
                    diff = cur_m ^ prev_m[t]
                    if diff and (diff & (diff - 1)) == 0 and (cur_m & diff):
                        game_edges.append((prev_m[t], cur_m))

        blue_won = 1 if gs.winning_team == Team.BLUE else 0
        wins_t = (blue_won, 1 - blue_won)

        # Predict only fill before/after rows with held-out CV fold
        needed = set()
        for f in fills:
            rj = f[0]
            needed.add(rj)
            if rj + 1 < len(X):
                needed.add(rj + 1)
        p_blue = None
        pos = None
        if needed:
            needed_sorted = sorted(needed)
            pos = {rj: idx for idx, rj in enumerate(needed_sorted)}
            p_blue = _cv_models[int(gid) % 5].predict(X[needed_sorted])

        f_bm = sum((1 << s) for s in range(12) if gs.teams[0].food_deposited[s])
        f_gm = sum((1 << s) for s in range(12) if gs.teams[1].food_deposited[s])

        resolved_fills = []
        for rj, is_kick, bm0, gm0, bc0, gc0 in fills:
            bm1, gm1 = (masks_by_row[rj + 1][0], masks_by_row[rj + 1][1]) if rj + 1 < len(masks_by_row) else (f_bm, f_gm)
            db, dg = bm1 ^ bm0, gm1 ^ gm0
            if db and not dg and (db & (db - 1)) == 0:
                team, slot, new_k = 0, db.bit_length() - 1, bc0 + 1
            elif dg and not db and (dg & (dg - 1)) == 0:
                team, slot, new_k = 1, dg.bit_length() - 1, gc0 + 1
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
            resolved_fills.append((new_k - 1, SLOT_COLS[slot], 5 if is_kick else 4, (wp_aft - wp_bef) * 100.0, wp_bef * 100.0, wp_aft * 100.0))

        # Apply to every cohort this game belongs to
        for ci in range(3):
            if not (cmask & (1 << ci)):
                continue
            a = acc[ci]
            a['n_games'] += 1
            for t in (0, 1):
                w = wins_t[t]
                for m in seen_masks[t]:
                    a['mask_games'][m] += 1
                    a['mask_wins'][m] += w
                for c in seen_cnts[t]:
                    a['cnt_games'][c] += 1
                    a['cnt_wins'][c] += w
                for m in seen_late[t]:
                    a['n_late_obs'] += 1
                    for s in range(12):
                        if not (m & (1 << s)):
                            a['single_empty'][s] += 1
            for e in game_edges:
                a['edges'][e] += 1
            for ki, col, tg, dpp, wb, wa in resolved_fills:
                for gi in (0, col, tg):
                    a['fill_n'][ki, gi] += 1
                    a['fill_sum'][ki, gi] += dpp
                    a['fill_sq'][ki, gi] += dpp * dpp
                a['fill_wp_bef'][ki] += wb
                a['fill_wp_aft'][ki] += wa

    # Convert edges defaultdict to plain dict for pickling
    for a in acc:
        a['edges'] = dict(a['edges'])
    return acc


def wilson_ci(w: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def logit(p: float) -> float:
    p = min(max(p, 1e-5), 1.0 - 1e-5)
    return float(np.log(p / (1.0 - p)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def finalize_cohort(cname: str, a: dict, slots_meta: dict) -> dict:
    meta = COHORT_META[cname]

    def mean_se(n, s, sq):
        if n <= 0:
            return 0.0, 0.0
        mu = s / n
        var = max(0.0, sq / n - mu * mu)
        return round(float(mu), 3), round(float(np.sqrt(var / n)), 3)

    gnames = ['all', 'c1', 'c2', 'c3', 'deposit', 'kick']
    marginal = []
    for ki in range(12):
        entry = {'k': ki + 1}
        for gi, gn in enumerate(gnames):
            mu, se = mean_se(a['fill_n'][ki, gi], a['fill_sum'][ki, gi], a['fill_sq'][ki, gi])
            entry[gn] = {'n': int(a['fill_n'][ki, gi]), 'mean': mu, 'se': se}
        na = a['fill_n'][ki, 0]
        entry['wp_before'] = round(float(a['fill_wp_bef'][ki] / na), 1) if na else 0.0
        entry['wp_after'] = round(float(a['fill_wp_aft'][ki] / na), 1) if na else 0.0
        marginal.append(entry)

    emp_by_cnt = []
    for c in range(12):
        n = int(a['cnt_games'][c])
        w = int(a['cnt_wins'][c])
        p = w / n if n else 0.0
        se = float(np.sqrt(p * (1.0 - p) / n)) if n else 0.0
        emp_by_cnt.append({'k': c, 'n': n, 'wins': w, 'win_pct': round(p * 100.0, 2), 'se_pct': round(se * 100.0, 2)})

    # Compact masks: [n, w]
    masks_compact = {}
    by_k: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for m in range(4096):
        n = int(a['mask_games'][m])
        if n == 0:
            continue
        w = int(a['mask_wins'][m])
        masks_compact[str(m)] = [n, w]
        by_k[m.bit_count()].append((m, n, w))

    # Hole impacts across k=8..11
    k_base = {}
    for k in (8, 9, 10, 11):
        tn = sum(n for _, n, _ in by_k[k])
        tw = sum(w for _, _, w in by_k[k])
        k_base[k] = (tw, tn, tw / tn if tn else 0.5)

    hole_impacts = []
    for s in range(12):
        diffs, vars_ = [], []
        for k in (8, 9, 10, 11):
            en = ew = fn = fw = 0
            for m, n, w in by_k[k]:
                if not (m & (1 << s)):
                    en += n; ew += w
                else:
                    fn += n; fw += w
            if en >= 5 and fn >= 5:
                pe, pf = ew / en, fw / fn
                diff = (pe - pf) * 100.0
                se_e = np.sqrt(pe * (1 - pe) / en) * 100.0
                se_f = np.sqrt(pf * (1 - pf) / fn) * 100.0
                diffs.append(diff)
                vars_.append(se_e ** 2 + se_f ** 2)
        mu = float(np.mean(diffs)) if diffs else 0.0
        se = float(np.sqrt(sum(vars_)) / len(vars_)) if vars_ else 0.0
        hole_impacts.append({
            'slot': s,
            'label': SLOT_LABELS[s],
            'col': slots_meta[s]['col'],
            'weight': slots_meta[s]['weight'],
            'late_open_pct': round(a['single_empty'][s] / max(1, a['n_late_obs']) * 100.0, 1),
            'mean_empty_effect_pp': round(mu, 2),
            'se_effect_pp': round(se, 2),
            'ci_lo': round(mu - 1.96 * se, 2),
            'ci_hi': round(mu + 1.96 * se, 2),
        })
    hole_impacts.sort(key=lambda h: h['mean_empty_effect_pp'])

    # Pair combos at k=10 & Triple combos at k=9
    def build_combos(target_k: int, r: int, min_n: int):
        base_p = k_base[target_k][2]
        base_lo = logit(base_p)
        single_d = {}
        for s in range(12):
            en = ew = 0
            for m, n, w in by_k[target_k]:
                if not (m & (1 << s)):
                    en += n; ew += w
            single_d[s] = logit((ew + 5 * base_p) / (en + 5)) - base_lo
        out = []
        for tup in combinations(range(12), r):
            m = 4095
            for s in tup:
                m ^= (1 << s)
            v = masks_compact.get(str(m))
            if not v or v[0] < min_n:
                continue
            n, w = v
            wp, lo, hi = wilson_ci(w, n)
            exp_p = sigmoid(base_lo + sum(single_d[s] for s in tup)) * 100.0
            out.append({
                'slots': list(tup),
                'mask': m,
                'n': n,
                'win_pct': wp,
                'ci_lo': lo,
                'ci_hi': hi,
                'expected_pct': round(exp_p, 1),
                'synergy_pp': round(wp - exp_p, 1),
            })
        return out

    pairs_10 = build_combos(10, 2, meta['pair_min'])
    triples_9 = build_combos(9, 3, meta['triple_min'])

    # Compact edges
    edges_compact: dict[str, list[list[int]]] = defaultdict(list)
    emin = meta['edge_min']
    for (src, dst), cnt in a['edges'].items():
        if cnt >= emin:
            slot = (dst ^ src).bit_length() - 1
            edges_compact[str(src)].append([slot, cnt])
    for src in edges_compact:
        edges_compact[src].sort(key=lambda x: -x[1])

    return {
        'label': meta['label'],
        'short': meta['short'],
        'desc': meta['desc'],
        'n_games': int(a['n_games']),
        'n_fills': int(a['fill_n'][:, 0].sum()),
        'marginal': marginal,
        'empirical_by_count': emp_by_cnt,
        'hole_impacts': hole_impacts,
        'pairs_10': pairs_10,
        'triples_9': triples_9,
        'masks': masks_compact,
        'edges': dict(edges_compact),
    }


def main():
    t0 = time.time()
    # 1. Load TrueSkill pregame ratings & build cohort bitmask per game_id
    df = pd.read_parquet(RATINGS_PATH)
    roles = ['blue_queen', 'blue_drone1', 'blue_drone2', 'blue_drone3', 'blue_drone4',
             'gold_queen', 'gold_drone1', 'gold_drone2', 'gold_drone3', 'gold_drone4']
    pess3 = np.zeros(len(df), dtype=np.float64)
    for r in roles:
        pess3 += (df[f'{r}_mu'].to_numpy() - 3.0 * df[f'{r}_sigma'].to_numpy())
    pess3 /= 10.0

    cohort_map: dict[int, int] = {}
    gids_arr = df['game_id'].to_numpy()
    srcs_arr = df['source'].to_numpy()
    for gid, src, p3 in zip(gids_arr, srcs_arr, pess3):
        bits = 1  # bit 0: all_qf
        if src == 'tournament':
            bits |= 2  # bit 1: tournament
            if p3 >= -0.35:
                bits |= 4  # bit 2: late_tourn
        cohort_map[int(gid)] = bits

    twilight_games = []
    for gid, enc in read_packed_games(str(DATA_PATH)):
        if game_version.unpack_header(enc[0])[0] == 3:
            twilight_games.append((gid, enc))
    print(f'Loaded {len(twilight_games):,} Twilight games in {time.time() - t0:.1f}s', flush=True)

    chunks = [twilight_games[i:i + 500] for i in range(0, len(twilight_games), 500)]
    workers = min(16, os.cpu_count() or 4)
    tot = [_empty_cohort_accum() for _ in range(3)]

    with mp.get_context('fork').Pool(workers, initializer=_init_worker, initargs=(cohort_map,)) as pool:
        for idx, part in enumerate(pool.imap_unordered(_process_chunk, chunks)):
            for ci in range(3):
                dst, src = tot[ci], part[ci]
                dst['n_games'] += src['n_games']
                dst['fill_n'] += src['fill_n']
                dst['fill_sum'] += src['fill_sum']
                dst['fill_sq'] += src['fill_sq']
                dst['fill_wp_bef'] += src['fill_wp_bef']
                dst['fill_wp_aft'] += src['fill_wp_aft']
                dst['mask_games'] += src['mask_games']
                dst['mask_wins'] += src['mask_wins']
                dst['cnt_games'] += src['cnt_games']
                dst['cnt_wins'] += src['cnt_wins']
                dst['single_empty'] += src['single_empty']
                dst['n_late_obs'] += src['n_late_obs']
                for k_e, cnt in src['edges'].items():
                    dst['edges'][k_e] += cnt
            if (idx + 1) % 20 == 0 or idx + 1 == len(chunks):
                print(f'  {idx + 1}/{len(chunks)} chunks ({time.time() - t0:.1f}s)', flush=True)

    # Merge into existing twilight_berries.json (keeping slots, counterfactual, hole_clusters)
    existing = json.loads(JSON_PATH.read_text())
    slots_meta = {s['slot']: s for s in existing['slots']}
    cohorts_out = {}
    for ci, cname in enumerate(COHORTS):
        cohorts_out[cname] = finalize_cohort(cname, tot[ci], slots_meta)
        c = cohorts_out[cname]
        b11 = c['marginal'][10]
        print(f"Cohort {cname:11s}: games={c['n_games']:5d}, fills={c['n_fills']:6d}, "
              f"b11 ΔWP={b11['all']['mean']:+5.2f}±{1.96*b11['all']['se']:.2f}pp "
              f"(c1={b11['c1']['mean']:+5.2f}, c3={b11['c3']['mean']:+5.2f})")

    out = {
        'meta': existing['meta'],
        'slots': existing['slots'],
        'hole_clusters': existing['hole_analysis']['clusters'],
        'counterfactual': existing['counterfactual'],
        'cohort_order': COHORTS,
        'cohorts': cohorts_out,
    }
    JSON_PATH.write_text(json.dumps(out, separators=(',', ':')))
    print(f'\nWrote multi-cohort {JSON_PATH} ({JSON_PATH.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
