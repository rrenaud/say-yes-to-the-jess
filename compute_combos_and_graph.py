#!/usr/bin/env python3
"""Compute Twilight berry-hole clustering, good/bad hole impacts,
bad hole combo synergies (pairs & triples), and exact 1-step transition counts.

Merges results into data/twilight_berries.json in ~6 seconds.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

KQUITY = Path('/home/rrenaud/KQuity-piece-values-shared-ui')
DATA_PATH = Path('/home/rrenaud/KQ_hivemind_data/quality_filtered/encoded/all_games.bin')
JSON_PATH = Path(__file__).resolve().parent / 'data' / 'twilight_berries.json'

sys.path.insert(0, str(KQUITY))
os.chdir(KQUITY)

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import game_version
from constants import Team
from event_codec import walk_game_events, OP_BERRY_DEPOSIT, OP_BERRY_KICK_IN
from packed_games import read_packed_games

SLOT_LABELS = [
    'c1r3', 'c1r2', 'c1r1',
    'c2r4', 'c2r3', 'c2r2', 'c2r1',
    'c3r5', 'c3r4', 'c3r3', 'c3r2', 'c3r1',
]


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


def main():
    t0 = time.time()
    data = json.loads(JSON_PATH.read_text())

    # 1. Scan Twilight games for exact 1-step transition counts (mask -> next_mask)
    #    and late-game (k in 7..10) co-emptiness matrix
    trans_counts: dict[tuple[int, int], int] = defaultdict(int)
    co_empty = np.zeros((12, 12), dtype=np.int64)
    single_empty = np.zeros(12, dtype=np.int64)
    n_late_obs = 0

    for gid, enc in read_packed_games(str(DATA_PATH)):
        map_idx, _gol, _vid = game_version.unpack_header(enc[0])
        if map_idx != 3:
            continue
        prev_m = [0, 0]
        hit_12 = False
        seen_late = [set(), set()]
        gs = None
        for rel_ts, op, payload, gs in walk_game_events(enc):
            if hit_12:
                break
            b_fd = gs.teams[0].food_deposited
            g_fd = gs.teams[1].food_deposited
            bm = 0
            gm = 0
            for s in range(12):
                if b_fd[s]:
                    bm |= (1 << s)
                if g_fd[s]:
                    gm |= (1 << s)
            for t, cur_m in ((0, bm), (1, gm)):
                if cur_m != prev_m[t]:
                    diff = cur_m ^ prev_m[t]
                    if diff and (diff & (diff - 1)) == 0 and (cur_m & diff):
                        trans_counts[(prev_m[t], cur_m)] += 1
                    prev_m[t] = cur_m
                kc = cur_m.bit_count()
                if 7 <= kc <= 10:
                    seen_late[t].add(cur_m)
            if bm == 4095 or gm == 4095:
                hit_12 = True
        # Capture final transition to 12 if gs hit 12 on the last event
        if gs is not None and not hit_12:
            for t in (0, 1):
                fd = gs.teams[t].food_deposited
                cur_m = sum((1 << s) for s in range(12) if fd[s])
                if cur_m != prev_m[t]:
                    diff = cur_m ^ prev_m[t]
                    if diff and (diff & (diff - 1)) == 0 and (cur_m & diff):
                        trans_counts[(prev_m[t], cur_m)] += 1

        for t in (0, 1):
            for m in seen_late[t]:
                n_late_obs += 1
                empties = [s for s in range(12) if not (m & (1 << s))]
                for s in empties:
                    single_empty[s] += 1
                for i in range(len(empties)):
                    for j in range(len(empties)):
                        co_empty[empties[i], empties[j]] += 1

    print(f'Scanned transitions & co-emptiness in {time.time() - t0:.1f}s ({len(trans_counts):,} edges)')

    # 2. Hierarchical clustering of the 12 Twilight holes by late-game co-emptiness (Jaccard)
    jaccard = np.zeros((12, 12), dtype=np.float64)
    lift = np.zeros((12, 12), dtype=np.float64)
    for i in range(12):
        for j in range(12):
            union = single_empty[i] + single_empty[j] - co_empty[i, j]
            jaccard[i, j] = co_empty[i, j] / union if union > 0 else 0.0
            p_i = single_empty[i] / max(1, n_late_obs)
            p_j = single_empty[j] / max(1, n_late_obs)
            p_ij = co_empty[i, j] / max(1, n_late_obs)
            lift[i, j] = p_ij / (p_i * p_j) if (p_i * p_j) > 0 else 1.0

    slots_meta = {s['slot']: s for s in data['slots']}

    # Cluster the 12 holes by their combined difficulty + late-game behavior profile (Ward linkage)
    # Features: [weight, last_loss_pct, log(pref_all), late_open_pct, kick_per_1k]
    feat_mat = np.array([
        [
            slots_meta[s]['weight'],
            slots_meta[s]['last_loss_pct'],
            np.log(max(0.05, slots_meta[s]['pref_all'])),
            single_empty[s] / max(1, n_late_obs) * 100.0,
            slots_meta[s]['kick_per_1k'],
        ]
        for s in range(12)
    ], dtype=np.float64)
    feat_std = (feat_mat - feat_mat.mean(axis=0)) / np.maximum(feat_mat.std(axis=0), 1e-6)
    Z = linkage(feat_std, method='ward')
    cluster_ids = fcluster(Z, t=4, criterion='maxclust')  # 4 natural difficulty/behavior clusters

    # Summarize each discovered hole cluster
    cluster_groups = defaultdict(list)
    for s, cid in enumerate(cluster_ids):
        cluster_groups[int(cid)].append(s)

    hole_clusters = []
    for cid, members in cluster_groups.items():
        avg_w = float(np.mean([slots_meta[s]['weight'] for s in members]))
        avg_loss = float(np.mean([slots_meta[s]['last_loss_pct'] for s in members]))
        avg_open_rate = float(np.mean([single_empty[s] / max(1, n_late_obs) * 100.0 for s in members]))
        avg_pref = float(np.mean([slots_meta[s]['pref_all'] for s in members]))
        pairs = list(combinations(members, 2))
        mean_jac = float(np.mean([jaccard[a, b] for a, b in pairs])) if pairs else 1.0
        hole_clusters.append({
            'id': cid,
            'slots': members,
            'labels': [SLOT_LABELS[s] for s in members],
            'avg_weight': round(avg_w, 3),
            'avg_last_loss_pct': round(avg_loss, 1),
            'late_open_pct': round(avg_open_rate, 1),
            'avg_pref': round(avg_pref, 2),
            'cohesion_jaccard': round(mean_jac, 3),
        })
    # Sort clusters from hardest (highest weight) to easiest and assign descriptive names
    hole_clusters.sort(key=lambda c: -c['avg_weight'])
    for idx, c in enumerate(hole_clusters):
        c['rank'] = idx + 1
        lbls = set(c['labels'])
        if 'c1r1' in lbls and 'c1r3' not in lbls:
            c['name'] = 'Hard outer / upper traps'
        elif 'c2r1' in lbls and 'c3r1' in lbls:
            c['name'] = 'Top-row rush holes'
        elif 'c1r3' in lbls and 'c2r4' in lbls:
            c['name'] = 'Bottom-left stall cluster'
        elif 'c3r5' in lbls or 'c3r4' in lbls:
            c['name'] = 'Inner-bottom gimmes'
        else:
            c['name'] = f'Mid-hive cluster {idx + 1}'

    # 3. Quantify Good/Bad Holes (when left empty at k = 8, 9, 10, 11)
    #    Using exact mask counts from data['masks']
    masks_raw = {int(m): v for m, v in data['masks'].items()}
    # Build per-k arrays of (mask, n, w)
    by_k: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for m, v in masks_raw.items():
        k = m.bit_count()
        by_k[k].append((m, v[0], v[1]))

    # Baseline win% at each k
    k_base = {}
    for k in (8, 9, 10, 11):
        tot_n = sum(n for _, n, _ in by_k[k])
        tot_w = sum(w for _, _, w in by_k[k])
        k_base[k] = (tot_w, tot_n, tot_w / tot_n if tot_n else 0.5)

    hole_impacts = []
    for s in range(12):
        # Compute win% when s is EMPTY vs FILLED at each k in 8..11, and average weighted by late-game frequency
        per_k = {}
        diffs = []
        vars_ = []
        tot_empty_n = 0
        tot_empty_w = 0
        for k in (8, 9, 10, 11):
            en = ew = fn = fw = 0
            for m, n, w in by_k[k]:
                if not (m & (1 << s)):
                    en += n
                    ew += w
                else:
                    fn += n
                    fw += w
            tot_empty_n += en
            tot_empty_w += ew
            ep, elo, ehi = wilson_ci(ew, en)
            fp, flo, fhi = wilson_ci(fw, fn)
            diff = ep - fp if (en > 0 and fn > 0) else 0.0
            se_e = np.sqrt((ew / en) * (1 - ew / en) / en) * 100.0 if en > 0 else 0.0
            se_f = np.sqrt((fw / fn) * (1 - fw / fn) / fn) * 100.0 if fn > 0 else 0.0
            se_diff = float(np.sqrt(se_e ** 2 + se_f ** 2))
            per_k[str(k)] = {
                'empty_n': en, 'empty_wp': ep, 'empty_lo': elo, 'empty_hi': ehi,
                'filled_n': fn, 'filled_wp': fp,
                'diff_pp': round(diff, 2), 'diff_se': round(se_diff, 2),
            }
            if en >= 20 and fn >= 20:
                diffs.append(diff)
                vars_.append(se_diff ** 2)

        # Inverse-variance or equal-k average across k=8..11 (use equal-k mean across 8..11 for clean interpretation)
        mean_diff = float(np.mean(diffs)) if diffs else 0.0
        se_mean = float(np.sqrt(sum(vars_)) / len(vars_)) if vars_ else 0.0
        hole_impacts.append({
            'slot': s,
            'label': SLOT_LABELS[s],
            'col': slots_meta[s]['col'],
            'weight': slots_meta[s]['weight'],
            'late_open_pct': round(single_empty[s] / max(1, n_late_obs) * 100.0, 1),
            'mean_empty_effect_pp': round(mean_diff, 2),
            'se_effect_pp': round(se_mean, 2),
            'ci_lo': round(mean_diff - 1.96 * se_mean, 2),
            'ci_hi': round(mean_diff + 1.96 * se_mean, 2),
            'per_k': per_k,
        })
    hole_impacts.sort(key=lambda h: h['mean_empty_effect_pp'])  # worst (most negative when empty) first

    # 4. Quantify Bad (and Good) Hole Combos: Pairs at k=10 (exact 2 empty) & k=9 (2 of 3 empty),
    #    plus Triples at k=9 (exact 3 empty)
    #    Compute exact Wilson 95% CI + additive expected win% (in log-odds from single-hole effects!)
    #    to measure combo SYNERGY (actual - expected): negative synergy = WORSE than sum of parts!
    def compute_pair_combos(target_k: int, exact_empty: bool):
        # Single-hole log-odds effects at target_k (relative to k_base[target_k])
        base_p = k_base[target_k][2]
        base_lo = logit(base_p)
        single_lo_delta = {}
        for s in range(12):
            en = ew = 0
            for m, n, w in by_k[target_k]:
                if not (m & (1 << s)):
                    en += n
                    ew += w
            p_s = (ew + 5 * base_p) / (en + 5)
            single_lo_delta[s] = logit(p_s) - base_lo

        combos = []
        for a, b in combinations(range(12), 2):
            if exact_empty:
                m = 4095 ^ ((1 << a) | (1 << b))
                v = masks_raw.get(m)
                if not v or v[0] < 30:
                    continue
                n, w = v[0], v[1]
            else:
                n = w = 0
                for m, mn, mw in by_k[target_k]:
                    if not (m & (1 << a)) and not (m & (1 << b)):
                        n += mn
                        w += mw
                if n < 50:
                    continue
            wp, lo, hi = wilson_ci(w, n)
            se = float(np.sqrt((w / n) * (1.0 - w / n) / n) * 100.0)
            exp_p = sigmoid(base_lo + single_lo_delta[a] + single_lo_delta[b]) * 100.0
            synergy = wp - exp_p
            adj = round(12.0 - slots_meta[a]['weight'] - slots_meta[b]['weight'], 2) if exact_empty else None
            combos.append({
                'slots': [a, b],
                'labels': [SLOT_LABELS[a], SLOT_LABELS[b]],
                'mask': (4095 ^ ((1 << a) | (1 << b))) if exact_empty else None,
                'n': n,
                'wins': w,
                'win_pct': wp,
                'ci_lo': lo,
                'ci_hi': hi,
                'se': round(se, 2),
                'expected_pct': round(exp_p, 2),
                'synergy_pp': round(synergy, 2),
                'vs_base_pp': round(wp - base_p * 100.0, 2),
                'adj': adj,
                'co_jaccard': round(float(jaccard[a, b]), 3),
                'co_lift': round(float(lift[a, b]), 2),
            })
        return combos

    def compute_triple_combos():
        target_k = 9
        base_p = k_base[target_k][2]
        base_lo = logit(base_p)
        single_lo_delta = {}
        for s in range(12):
            en = ew = 0
            for m, n, w in by_k[target_k]:
                if not (m & (1 << s)):
                    en += n
                    ew += w
            p_s = (ew + 5 * base_p) / (en + 5)
            single_lo_delta[s] = logit(p_s) - base_lo

        combos = []
        for a, b, c in combinations(range(12), 3):
            m = 4095 ^ ((1 << a) | (1 << b) | (1 << c))
            v = masks_raw.get(m)
            if not v or v[0] < 80:
                continue
            n, w = v[0], v[1]
            wp, lo, hi = wilson_ci(w, n)
            se = float(np.sqrt((w / n) * (1.0 - w / n) / n) * 100.0)
            exp_p = sigmoid(base_lo + single_lo_delta[a] + single_lo_delta[b] + single_lo_delta[c]) * 100.0
            synergy = wp - exp_p
            adj = round(12.0 - slots_meta[a]['weight'] - slots_meta[b]['weight'] - slots_meta[c]['weight'], 2)
            combos.append({
                'slots': [a, b, c],
                'labels': [SLOT_LABELS[a], SLOT_LABELS[b], SLOT_LABELS[c]],
                'mask': m,
                'n': n,
                'wins': w,
                'win_pct': wp,
                'ci_lo': lo,
                'ci_hi': hi,
                'se': round(se, 2),
                'expected_pct': round(exp_p, 2),
                'synergy_pp': round(synergy, 2),
                'vs_base_pp': round(wp - base_p * 100.0, 2),
                'adj': adj,
            })
        return combos

    pairs_10 = compute_pair_combos(10, exact_empty=True)
    triples_9 = compute_triple_combos()

    # Keep compact transition edges for masks with count >= 5 (keeps JSON small & snappy!)
    # Format: {str(src_mask): [[slot, count], ...]}
    edges_compact: dict[str, list[list[int]]] = defaultdict(list)
    for (src, dst), cnt in trans_counts.items():
        if cnt >= 5:
            slot = (dst ^ src).bit_length() - 1
            edges_compact[str(src)].append([slot, cnt])
    for src in edges_compact:
        edges_compact[src].sort(key=lambda x: -x[1])

    # Add Wilson CIs to clusters_by_k too
    for k_str, bucket in data['clusters_by_k'].items():
        for cl in bucket['clusters']:
            m = cl['mask']
            v = masks_raw[m]
            wp, lo, hi = wilson_ci(v[1], v[0])
            cl['ci_lo'] = lo
            cl['ci_hi'] = hi

    data['hole_analysis'] = {
        'co_jaccard': [[round(float(jaccard[i, j]), 3) for j in range(12)] for i in range(12)],
        'co_lift': [[round(float(lift[i, j]), 2) for j in range(12)] for i in range(12)],
        'clusters': hole_clusters,
        'hole_impacts': hole_impacts,
        'pairs_10': pairs_10,
        'triples_9': triples_9,
        'base_win_pct': {str(k): round(k_base[k][2] * 100.0, 2) for k in (8, 9, 10, 11)},
    }
    data['edges'] = dict(edges_compact)

    JSON_PATH.write_text(json.dumps(data, separators=(',', ':')))
    print(f'Updated {JSON_PATH} ({JSON_PATH.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s')

    print('\n=== Discovered Twilight Hole Clusters (Late-Game Co-Emptiness) ===')
    for c in hole_clusters:
        print(f"  [{c['rank']}] {c['name']:24s} slots={','.join(c['labels']):22s} avg_w={c['avg_weight']:.2f} last_loss={c['avg_last_loss_pct']:.1f}% cohesion={c['cohesion_jaccard']:.2f}")

    print('\n=== Good vs Bad Holes (Mean Win% Effect when LEFT EMPTY, k=8..11) ===')
    for h in hole_impacts:
        print(f"  {h['label']:4s} (c{h['col']}, w={h['weight']:.2f}): {h['mean_empty_effect_pp']:+6.2f} pp [{h['ci_lo']:+6.2f}, {h['ci_hi']:+6.2f}]  late_open={h['late_open_pct']:4.1f}%")

    print('\n=== Worst 8 Pair Combos at 10 berries (2 empty, n>=100) ===')
    p10_common = [p for p in pairs_10 if p['n'] >= 100]
    for p in sorted(p10_common, key=lambda x: x['win_pct'])[:8]:
        print(f"  {'+'.join(p['labels']):10s}  n={p['n']:4d}  win={p['win_pct']:5.1f}% [{p['ci_lo']:4.1f},{p['ci_hi']:4.1f}]  exp={p['expected_pct']:5.1f}%  synergy={p['synergy_pp']:+5.2f}pp  lift={p['co_lift']:.2f}x")

    print('\n=== Best 5 Pair Combos at 10 berries (2 empty, n>=100) ===')
    for p in sorted(p10_common, key=lambda x: -x['win_pct'])[:5]:
        print(f"  {'+'.join(p['labels']):10s}  n={p['n']:4d}  win={p['win_pct']:5.1f}% [{p['ci_lo']:4.1f},{p['ci_hi']:4.1f}]  exp={p['expected_pct']:5.1f}%  synergy={p['synergy_pp']:+5.2f}pp")

    print('\n=== Worst 6 Triple Combos at 9 berries (3 empty, n>=150) ===')
    t9_common = [t for t in triples_9 if t['n'] >= 150]
    for t in sorted(t9_common, key=lambda x: x['win_pct'])[:6]:
        print(f"  {'+'.join(t['labels']):15s}  n={t['n']:4d}  win={t['win_pct']:5.1f}% [{t['ci_lo']:4.1f},{t['ci_hi']:4.1f}]  exp={t['expected_pct']:5.1f}%  synergy={t['synergy_pp']:+5.2f}pp")


if __name__ == '__main__':
    main()
