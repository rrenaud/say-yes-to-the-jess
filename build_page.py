#!/usr/bin/env python3
"""Build self-contained interactive HTML page: twilight_berry_values.html.

Features:
  - Marginal berry values (1..11 + optional 12) with 95% CI error bars
  - Quality vs Quantity tradeoff controls (min-n reliability slider, EB shrinkage, scatter view)
  - Focus+Context Interactive Local Neighborhood Graph (Hamming distance 1 foreground,
    distance 2 same-count swaps & 2-step lookahead in softer background, click-to-focus)
  - Interactive 12-hole Twilight Hive + KQuity situation-aware CatBoost-60 adjustments
  - Discovered Twilight hole clusters (Ward), Good/Bad hole forest plot with 95% CIs,
    and Bad/Good Hole Combos (pairs & triples) with additive synergy scores + Wilson CIs
  - Enumerated common empty-hole clusters table with Wilson CI whiskers
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_JSON = HERE / 'data' / 'twilight_berries.json'
OUT_HTML = HERE / 'twilight_berry_values.html'


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Twilight Berry Values & Neighborhood Explorer — KQuity</title>
<style>
:root {
  color-scheme: light dark;
  --plane: #f7f7f5;
  --surface: #ffffff;
  --surface2: #f1f1ee;
  --ink: #121212;
  --ink2: #52514e;
  --mut: #86847e;
  --line: #e2e1da;
  --c-all: #2370cd;
  --c-hard: #e05a2b;
  --c-mid: #1d9a6c;
  --c-easy: #7b61c9;
  --c-cl1: #d94336;
  --c-cl2: #d9822b;
  --c-cl3: #2370cd;
  --c-cl4: #1f9e63;
  --good: #1f9e63;
  --bad: #d94336;
  --berry: #8438c7;
  --berry-stroke: #4f1c80;
  --open-fill: #fff7e0;
  --open-stroke: #f59e0b;
  --open-glow: rgba(245, 158, 11, 0.45);
  --empty-fill: #ebeae4;
  --empty-stroke: #a8a69e;
  --hi: #ff9800;
}
@media (prefers-color-scheme: dark) {
  :root {
    --plane: #101011;
    --surface: #1a1a1d;
    --surface2: #232327;
    --ink: #f0f0f2;
    --ink2: #b4b4bc;
    --mut: #7f7f88;
    --line: #2e2e34;
    --c-all: #4d9bf5;
    --c-hard: #f27447;
    --c-mid: #38c08d;
    --c-easy: #a88ef0;
    --c-cl1: #ef6459;
    --c-cl2: #f0a14b;
    --c-cl3: #4d9bf5;
    --c-cl4: #38c08d;
    --good: #38c08d;
    --bad: #ef6459;
    --berry: #9b4ee0;
    --berry-stroke: #c794f7;
    --open-fill: #332712;
    --open-stroke: #fbbf24;
    --open-glow: rgba(251, 191, 36, 0.5);
    --empty-fill: #27272c;
    --empty-stroke: #666670;
    --hi: #ffb74d;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--plane);
  color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.48;
  font-size: 14.5px;
}
.wrap {
  max-width: 1140px;
  margin: 0 auto;
  padding: 26px 18px 72px;
}
h1 { font-size: 28px; margin: 0 0 6px; letter-spacing: -0.015em; }
h2 { font-size: 19px; margin: 30px 0 6px; letter-spacing: -0.01em; scroll-margin-top: 64px; }
h3 { font-size: 14.5px; margin: 0 0 6px; scroll-margin-top: 64px; }
.anchor-link {
  color: var(--mut);
  text-decoration: none;
  margin-left: 6px;
  font-weight: 500;
  opacity: 0.35;
  transition: opacity 0.12s, color 0.12s;
}
h2:hover .anchor-link, h3:hover .anchor-link, .anchor-link:hover, .anchor-link:focus {
  opacity: 1;
  color: var(--c-all);
}
.lede { color: var(--ink2); font-size: 15.5px; margin: 0 0 18px; max-width: 82ch; }
.sub { color: var(--ink2); font-size: 13px; margin: 0 0 10px; max-width: 82ch; }
.box {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 16px 18px;
}

/* Global Quality/Quantity Control Bar */
.toolbar {
  position: sticky;
  top: 6px;
  z-index: 30;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 10px 14px;
  margin: 14px 0 18px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px 20px;
}
.tb-group {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.tb-label {
  font-size: 12px;
  font-weight: 700;
  color: var(--ink2);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.tb-val {
  font-size: 12.5px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: var(--c-all);
  min-width: 58px;
}
input[type="range"] { accent-color: var(--c-all); cursor: pointer; }

.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}
.tile { border-left: 3px solid var(--line); padding-left: 11px; }
.tile.t-all { border-left-color: var(--c-all); }
.tile.t-hard { border-left-color: var(--c-hard); }
.tile.t-mid { border-left-color: var(--c-mid); }
.tile.t-easy { border-left-color: var(--c-easy); }
.tile .k { display: block; color: var(--ink2); font-size: 12.5px; }
.tile .v { display: block; font-size: 27px; font-weight: 700; line-height: 1.15; font-variant-numeric: tabular-nums; }
.tile .s { display: block; color: var(--mut); font-size: 12px; margin-top: 2px; }

.charts-stack {
  display: flex;
  flex-direction: column;
  gap: 16px;
  margin-top: 10px;
}
.charts-grid {
  display: grid;
  grid-template-columns: 1.25fr 1fr;
  gap: 16px;
  margin-top: 10px;
}
@media (max-width: 820px) { .charts-grid { grid-template-columns: 1fr; } }

.chart-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.toggle-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--ink2);
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 3px 9px;
  cursor: pointer;
  user-select: none;
}
.toggle-pill input { margin: 0; }
.legend {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 11.5px;
  color: var(--ink2);
  margin: 2px 0 8px;
}
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

.svg-wrap { position: relative; }
.svg-wrap svg { width: 100%; height: auto; display: block; }
svg .axis { stroke: var(--line); }
svg .gridline { stroke: var(--line); stroke-dasharray: 3 3; opacity: 0.7; }
svg .tick { fill: var(--ink2); font-size: 11px; font-variant-numeric: tabular-nums; }
svg .val { fill: var(--ink); font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
svg .axis-title { fill: var(--mut); font-size: 11px; }

.tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 60;
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--line);
  box-shadow: 0 8px 26px rgba(0, 0, 0, 0.24);
  border-radius: 8px;
  padding: 8px 11px;
  font-size: 12px;
  line-height: 1.45;
  display: none;
  max-width: 350px;
}
.tooltip .tt-title { font-weight: 700; margin-bottom: 3px; }
.tooltip .tt-row { display: flex; justify-content: space-between; gap: 12px; font-variant-numeric: tabular-nums; }
.tooltip .tt-k { color: var(--ink2); }

.btn-row { display: flex; flex-wrap: wrap; gap: 5px; }
.btn {
  appearance: none;
  border: 1px solid var(--line);
  background: var(--surface2);
  color: var(--ink);
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 12px;
  cursor: pointer;
  transition: background 0.12s, border-color 0.12s;
}
.btn:hover { border-color: var(--c-all); }
.btn.active {
  background: var(--c-all);
  border-color: var(--c-all);
  color: #fff;
  font-weight: 600;
}
.btn-sm { padding: 3px 8px; font-size: 11.5px; }

/* Focus+Context Graph */
.graph-box {
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px;
  position: relative;
}
.graph-node { cursor: pointer; transition: opacity 0.15s; }
.graph-node:hover .node-card { stroke: var(--hi); stroke-width: 2.5; }
.graph-node.neighbor-hl .node-card { stroke: var(--hi); stroke-width: 3; }
.graph-edge { fill: none; pointer-events: none; transition: opacity 0.12s, stroke-width 0.12s; }
.focus-hole { cursor: pointer; }
.focus-hole:hover .fh-ring { stroke: var(--hi); stroke-width: 2.8; }

/* Explorer Grid */
.explorer-grid {
  display: grid;
  grid-template-columns: 320px 1fr;
  gap: 18px;
  margin-top: 12px;
  align-items: start;
}
@media (max-width: 820px) { .explorer-grid { grid-template-columns: 1fr; } }

.hive-svg-box {
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px;
}
.hive-hole { cursor: pointer; }
.hive-hole:hover .hole-ring { stroke: var(--hi); stroke-width: 3; }
.hole-label { font-size: 10.5px; font-weight: 700; text-anchor: middle; pointer-events: none; }
.hole-wt { font-size: 9px; text-anchor: middle; pointer-events: none; font-variant-numeric: tabular-nums; }
.hole-delta { font-size: 9.5px; font-weight: 700; text-anchor: middle; pointer-events: none; font-variant-numeric: tabular-nums; }

.readout-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 9px;
  margin-bottom: 12px;
}
.metric-card {
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 9px 11px;
}
.metric-card .mk { font-size: 11.5px; color: var(--ink2); }
.metric-card .mv { font-size: 22px; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; }
.metric-card .ms { font-size: 11px; color: var(--mut); margin-top: 2px; font-variant-numeric: tabular-nums; }

.sit-controls {
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px 12px;
  margin-bottom: 12px;
}
.sit-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
.sit-row:first-child { margin-top: 0; }
.sit-label { font-size: 12px; color: var(--ink2); min-width: 110px; font-weight: 600; }

/* Clusters & Combos */
.cluster-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin-top: 10px;
}
.cl-card {
  background: var(--surface2);
  border: 1px solid var(--line);
  border-left: 4px solid var(--c-all);
  border-radius: 9px;
  padding: 10px 12px;
  cursor: pointer;
  transition: border-color 0.12s, transform 0.1s;
}
.cl-card:hover { transform: translateY(-1px); border-color: var(--hi); }
.cl-card .cl-title { font-weight: 700; font-size: 13.5px; margin-bottom: 3px; }
.cl-card .cl-meta { font-size: 11.5px; color: var(--ink2); font-variant-numeric: tabular-nums; }

.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.data-table th, .data-table td {
  padding: 6px 8px;
  border-bottom: 1px solid var(--line);
  text-align: right;
  vertical-align: middle;
}
.data-table th:first-child, .data-table td:first-child,
.data-table th.left, .data-table td.left { text-align: left; }
.data-table th { color: var(--ink2); font-size: 11.5px; font-weight: 600; }
.data-table tbody tr { cursor: pointer; }
.data-table tbody tr:hover { filter: brightness(0.96); }
.data-table tbody tr.selected-row { outline: 2px solid var(--c-all); outline-offset: -2px; }

/* Nested hardest-hole tree */
.tree-row-l1 { font-weight: 600; }
.tree-row-l2 td:first-child { padding-left: 26px; }
.tree-row-l3 td:first-child { padding-left: 52px; font-size: 12.5px; }
.tree-chev {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: 5px;
  background: var(--surface2);
  border: 1px solid var(--line);
  font-size: 11px;
  color: var(--ink2);
  margin-right: 6px;
  user-select: none;
  flex-shrink: 0;
}
.tree-chev:hover { border-color: var(--c-all); color: var(--c-all); }
.tree-cell-flex { display: flex; align-items: center; gap: 6px; }
.tree-branch-tag {
  font-size: 11px;
  color: var(--mut);
  background: var(--surface2);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 1px 7px;
  white-space: nowrap;
}
/* Small-sample confidence doubt styling */
.low-n-row { opacity: 0.72; }
.low-n-val { font-style: italic; color: var(--ink2) !important; }
.conf-badge {
  display: inline-block;
  font-size: 10.5px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 999px;
  margin-left: 4px;
  vertical-align: middle;
}
.conf-low {
  background: rgba(245, 158, 11, 0.22);
  color: #b45309;
  border: 1px dashed rgba(245, 158, 11, 0.75);
}
@media (prefers-color-scheme: dark) {
  .conf-low { color: #fbbf24; }
}
.conf-med {
  background: rgba(134, 132, 126, 0.16);
  color: var(--ink2);
}
.conf-banner {
  margin-top: 5px;
  padding: 4px 7px;
  border-radius: 6px;
  font-size: 11px;
  line-height: 1.35;
  background: rgba(245, 158, 11, 0.16);
  border: 1px dashed rgba(245, 158, 11, 0.7);
  color: var(--ink);
}

.pos { color: var(--good); font-weight: 600; }
.neg { color: var(--bad); font-weight: 600; }
.pill-col {
  display: inline-block;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  margin-right: 3px;
}
.col1 { background: rgba(224, 90, 43, 0.16); color: var(--c-hard); }
.col2 { background: rgba(29, 154, 108, 0.16); color: var(--c-mid); }
.col3 { background: rgba(123, 97, 201, 0.16); color: var(--c-easy); }

.tabs-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.foot { color: var(--mut); font-size: 12px; margin-top: 26px; max-width: 84ch; }
.foot code { font-size: 11.5px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Twilight berry values &amp; hole-neighborhood explorer</h1>
  <p class="lede">
    On Twilight, marginal berry value <b>increases sharply</b> from berries 1 → 11, and <b>which holes</b>
    remain open creates a <b>20–33 pp swing</b> at the exact same berry count. Use the cohort and typicality filters,
    hole-combo tree, and focus-in-context neighborhood graph below to explore how individual holes reshape win probability.
  </p>

  <!-- Global Cohort + Estimator Toolbar -->
  <div class="toolbar">
    <div class="tb-group">
      <span class="tb-label">Cohort</span>
      <div class="btn-row" id="cohort-btns">
        <button class="btn btn-sm active" data-cohort="all_qf">All QF (34.9k)</button>
        <button class="btn btn-sm" data-cohort="tournament">Tournament (1.8k)</button>
        <button class="btn btn-sm" data-cohort="late_tourn">Late Tournament Games (459)</button>
      </div>
    </div>
    <div class="tb-group">
      <span class="tb-label">Win% estimate</span>
      <div class="btn-row" id="est-mode-btns">
        <button class="btn btn-sm active" data-est="raw" title="Actual wins / games for each exact hole state (noisy when n is small)">Raw data</button>
        <button class="btn btn-sm" data-est="eb" title="Smooths noisy small-sample states toward KQuity's model estimate (like adding 40 virtual games): (wins + 40·model) / (n + 40)">Model-smoothed</button>
      </div>
    </div>
    <div class="tb-group" style="margin-left:auto;">
      <label class="toggle-pill"><input type="checkbox" id="toggle-ci" checked> 95% CIs</label>
    </div>
  </div>

  <h2 id="marginal-and-tradeoff">1. Marginal value per berry (1 → 11) &amp; Quality vs Quantity tradeoff<a class="anchor-link" href="#marginal-and-tradeoff">#</a></h2>
  <p class="sub">
    Top: held-out <a id="model-star" href="#model-footnote" style="color:inherit;text-decoration:none;border-bottom:1px dotted var(--mut);cursor:help;">KQuity's preferred model*</a> <code>ΔWP</code> with 95% CI whiskers across <b id="meta-games">34,892</b> Twilight games.
    Below: <b>Win% by berry count (0 → 11)</b> followed by the <b>Quality vs Quantity scatter (7 → 11)</b> showing how fewer berries in hard holes beats more berries in easy holes.
  </p>

  <div class="charts-stack">
    <div class="box">
      <div class="chart-head">
        <h3 id="marginal-berry-value">Marginal win% gained on berry #k — by filling strategy (95% CI)<a class="anchor-link" href="#marginal-berry-value">#</a></h3>
        <label class="toggle-pill"><input type="checkbox" id="toggle-berry12"> Include #12</label>
      </div>
      <div class="legend" id="marginal-legend" style="font-size:14.5px;font-weight:600;gap:18px;margin:6px 0 12px;color:var(--ink);"></div>
      <div class="svg-wrap" id="marginal-chart"></div>
    </div>

    <div class="box">
      <div class="chart-head">
        <h3 id="win-pct-by-count">Win% by berry count (0 → 11)<a class="anchor-link" href="#win-pct-by-count">#</a></h3>
      </div>
      <div class="legend" id="cum-legend"></div>
      <div class="svg-wrap" id="cum-svg"></div>
      <p class="sub" id="cum-note" style="margin:6px 0 0;font-size:11.5px;"></p>
    </div>

    <div class="box">
      <div class="chart-head">
        <h3 id="quality-vs-quantity"><span id="qq-title">Quality vs Quantity scatter</span><a class="anchor-link" href="#quality-vs-quantity">#</a></h3>
        <div class="btn-row" style="align-items:center;gap:10px;">
          <span class="tb-group" style="gap:6px;" title="Hide rare/weird hole configurations below this share of games at the same berry count">
            <span class="tb-label">Min typicality</span>
            <input type="range" class="typ-slider" min="0" max="6" step="1" value="3">
            <span class="tb-val typ-label" style="min-width:44px;">≥ 1%</span>
          </span>
          <label class="toggle-pill"><input type="checkbox" id="toggle-qq-fuzz" checked> Fuzzed averages</label>
        </div>
      </div>
      <div class="legend" id="qq-legend"></div>
      <div class="svg-wrap" id="qq-svg"></div>
      <p class="sub" id="qq-note" style="margin:6px 0 0;font-size:11.5px;"></p>
    </div>
  </div>

  <h2 id="holes-and-combos">2. Good vs bad holes &amp; nested hole combos<a class="anchor-link" href="#holes-and-combos">#</a></h2>
  <p class="sub">
    Each hole's win% impact when left empty (with 95% CI), followed by the nested hardest-hole tree (1 → 2 → 3 open holes) and flat 2-hole / 3-hole rankings.
  </p>

  <div class="box">
    <h3 id="good-vs-bad-holes">Good vs bad holes when left empty (k = 8..11, 95% CI)<a class="anchor-link" href="#good-vs-bad-holes">#</a></h3>
    <p class="sub" style="font-size:11.5px;margin:0 0 6px;">Mean win% difference when a hole is empty vs filled at the same raw berry count.</p>
    <div class="svg-wrap" id="hole-forest-svg"></div>
  </div>

  <div class="box" id="nested-hole-combos" style="margin-top:16px;scroll-margin-top:64px;">
    <div class="tabs-bar">
      <div class="btn-row" id="combo-view-btns">
        <button class="btn btn-sm active" data-cview="tree">Nested by hardest hole (1 → 2 → 3 open)</button>
        <button class="btn btn-sm" data-cview="pairs">Flat 2-hole pairs (10 berries)</button>
        <button class="btn btn-sm" data-cview="triples">Flat 3-hole triples (9 berries)</button>
      </div>
      <div class="btn-row" id="combo-sort-btns" style="display:none;">
        <button class="btn btn-sm active" data-csort="worst">Worst Win%</button>
        <button class="btn btn-sm" data-csort="best">Best Win%</button>
        <button class="btn btn-sm" data-csort="freq">Most common</button>
      </div>
      <div class="btn-row" id="tree-ctrl-btns">
        <button class="btn btn-sm" id="btn-tree-expand-top">Expand top 3</button>
        <button class="btn btn-sm" id="btn-tree-collapse-all">Collapse all</button>
      </div>
    </div>
    <p class="sub" id="combo-sub" style="font-size:12px;margin:0 0 8px;">
      Ranked from <b>hardest single open hole</b> to easiest (11 berries). Expand any hole <code>▸</code> to branch into <b>2-hole</b> (10 berries) and <b>3-hole</b> (9 berries) combos whose hardest open hole is that parent. Click a hive to focus it in the graph!
    </p>
    <div style="overflow-x:auto;">
      <table class="data-table" id="combo-table">
        <thead>
          <tr>
            <th class="left">Open holes (nested)</th>
            <th class="left" style="width:180px;">Win% &amp; 95% Wilson CI</th>
            <th>Win%</th>
            <th>Δ vs parent</th>
            <th>Adj</th>
            <th>n</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <h2 id="interactive-hive-explorer">3. Interactive Twilight hive &amp; KQuity situation adjustments<a class="anchor-link" href="#interactive-hive-explorer">#</a></h2>
  <p class="sub">
    Toggle any of the 12 holes directly or adjust the game situation (opponent berries &amp; military balance) to see the model's counterfactual win probabilities and next-hole ΔWP. Synced with the neighborhood graph below.
  </p>

  <div class="box explorer-grid" id="explorer">
    <div>
      <div class="hive-svg-box">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;color:var(--ink2);">
          <span><b>Twilight hive</b> (click hole to toggle)</span>
          <span id="hive-badge" style="font-variant-numeric:tabular-nums;font-weight:700;"></span>
        </div>
        <div id="interactive-hive"></div>
      </div>
      <div class="btn-row" style="margin-top:8px;">
        <button class="btn btn-sm" id="btn-fill-all">Fill all</button>
        <button class="btn btn-sm" id="btn-clear-all">Empty all</button>
        <button class="btn btn-sm" id="btn-hardest">Hardest at k</button>
        <button class="btn btn-sm" id="btn-easiest">Easiest at k</button>
      </div>
    </div>

    <div>
      <div class="readout-grid" id="readout-cards"></div>

      <div class="sit-controls">
        <div class="sit-row">
          <span class="sit-label">KQuity situation</span>
          <div class="btn-row" id="sit-mode-btns">
            <button class="btn btn-sm active" data-mode="avg">Average Twilight game</button>
            <button class="btn btn-sm" data-mode="custom">Custom board state</button>
          </div>
        </div>
        <div id="custom-sit-rows" style="display:none;margin-top:6px;">
          <div class="sit-row">
            <span class="sit-label">Opponent berries</span>
            <div class="btn-row" id="opp-btns">
              <button class="btn btn-sm" data-opp="0">0–1</button>
              <button class="btn btn-sm" data-opp="3">2–4</button>
              <button class="btn btn-sm active" data-opp="6">5–7</button>
              <button class="btn btn-sm" data-opp="9">8–10</button>
              <button class="btn btn-sm" data-opp="11">11</button>
            </div>
          </div>
          <div class="sit-row">
            <span class="sit-label">Military balance</span>
            <div class="btn-row" id="mil-btns">
              <button class="btn btn-sm" data-mil="behind">Behind</button>
              <button class="btn btn-sm active" data-mil="even">Even</button>
              <button class="btn btn-sm" data-mil="ahead">Ahead</button>
            </div>
          </div>
        </div>
        <div id="sit-desc" style="font-size:11.5px;color:var(--mut);margin-top:5px;"></div>
      </div>

      <h3 style="margin-bottom:4px;">Next open holes (ranked by KQuity ΔWP in this situation)</h3>
      <div style="overflow-x:auto;">
        <table class="data-table" id="next-hole-table">
          <thead>
            <tr>
              <th>Open hole</th>
              <th>Weight</th>
              <th>KQuity ΔWP</th>
              <th>New KQuity</th>
              <th>New Emp Win% (95% CI)</th>
              <th>n</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <h2 id="common-empty-holes">4. Common empty-hole configurations by berry count<a class="anchor-link" href="#common-empty-holes">#</a></h2>
  <p class="sub">
    Enumerated from real Twilight games (filtered by the <code>Min typicality</code> slider above). Click any row to focus it in the graph &amp; hive explorer.
  </p>

  <div class="box">
    <div class="tabs-bar">
      <div class="btn-row" id="cluster-k-tabs">
        <button class="btn btn-sm" data-k="11">11 berries (1 empty)</button>
        <button class="btn btn-sm active" data-k="10">10 berries (2 empty)</button>
        <button class="btn btn-sm" data-k="9">9 berries (3 empty)</button>
        <button class="btn btn-sm" data-k="8">8 berries (4 empty)</button>
        <button class="btn btn-sm" data-k="7">7 berries (5 empty)</button>
      </div>
      <div class="btn-row" id="cluster-sort-btns">
        <button class="btn btn-sm active" data-sort="win">Sort by Win%</button>
        <button class="btn btn-sm" data-sort="freq">Sort by Freq%</button>
      </div>
    </div>
    <div style="overflow-x:auto;">
      <table class="data-table" id="cluster-table">
        <thead>
          <tr>
            <th>Open holes</th>
            <th>Adj</th>
            <th class="left" style="width:185px;">Win% &amp; 95% Wilson CI</th>
            <th>Win%</th>
            <th>KQuity (sit.)</th>
            <th>Freq%</th>
            <th>n</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <h2 id="neighborhood-graph-section">5. Focus+Context local neighborhood graph<a class="anchor-link" href="#neighborhood-graph-section">#</a></h2>

  <div class="box">
    <div class="tabs-bar">
      <div class="btn-row" id="graph-nav-btns">
        <button class="btn btn-sm" id="btn-back" disabled>← Back</button>
        <button class="btn btn-sm" id="btn-focus-empty">Empty hive (0/12)</button>
        <button class="btn btn-sm" id="btn-focus-10common">#1 common 10-berry</button>
        <button class="btn btn-sm" id="btn-focus-9stall">#1 common 9-berry</button>
        <button class="btn btn-sm" id="btn-focus-10bad">Worst typical 10-berry</button>
        <button class="btn btn-sm" id="btn-focus-10good">Best 10-berry pair</button>
      </div>
      <div class="btn-row" style="align-items:center;gap:10px;">
        <span class="tb-group" style="gap:6px;" title="Hide rare/weird hole configurations below this share of games at the same berry count">
          <span class="tb-label">Min typicality</span>
          <input type="range" class="typ-slider" min="0" max="6" step="1" value="3">
          <span class="tb-val typ-label" style="min-width:44px;">≥ 1%</span>
        </span>
      </div>
    </div>
    <div class="graph-box">
      <div style="font-size:11.5px;color:var(--ink2);margin:0 0 6px;display:flex;flex-wrap:wrap;gap:6px 14px;">
        <span><b>Big %</b> = actual empirical win% for this hive</span>
        <span><b>Model %</b> = KQuity win% in selected situation</span>
        <span><b>n</b> = games reaching hive</span>
        <span><b>Line color</b> = <span style="color:var(--good);font-weight:700;">above</span> / <span style="color:var(--bad);font-weight:700;">below</span> avg for that berry count</span>
      </div>
      <div class="svg-wrap" id="neighborhood-graph"></div>
    </div>
    <p class="sub" style="margin:10px 0 0;font-size:12.5px;">
      Keep your mouse on the <b>center focused hive</b>: <b>click any of its 12 holes</b> to toggle berries in place while the surrounding local neighborhood (predecessors above, same-count swaps left/right, next fills below) updates around your cursor. Hover a center hole to highlight its neighbor, or click any surrounding card to jump to it.
    </p>
  </div>

  <p class="foot" id="model-footnote">
    *Model: KQuity's preferred model — <b>CatBoost-60</b> (5-fold held-out <code>models/catboost_nl90_cv</code> for marginal ΔWP; full <code>models/catboost_nl90</code> for situation counterfactuals).
    Data: 34,892 quality-filtered Twilight games (523,672 fills, 17,619 observed 1-step mask transitions).
    Empirical intervals are 95% Wilson score intervals; Model-smoothed blends empirical wins with the model's average-game prior (Empirical Bayes, m = 40 pseudo-games).
  </p>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;
const MIN_TYP_STEPS = [0, 0.25, 0.5, 1, 2, 5, 10]; // % of visits at the same berry count k
const CL_COLORS = ['var(--c-cl1)', 'var(--c-cl2)', 'var(--c-cl3)', 'var(--c-cl4)'];

const state = {
  cohort: 'all_qf',
  mask: 4095 ^ ((1 << 0) | (1 << 3)),
  history: [],
  minTyp: 1,          // % minimum typicality at same berry count k
  estMode: 'raw',     // 'raw' | 'eb'
  showCI: true,
  include12: false,
  qqFuzz: true,
  showDist2: true,
  sitMode: 'avg',
  opp: '6',
  mil: 'even',
  comboView: 'tree',  // 'tree' | 'pairs' | 'triples'
  comboSort: 'worst', // 'worst' | 'best' | 'synergy'
  expandedL1: new Set([2, 1]),
  expandedL2: new Set(),
  clusterK: '10',
  clusterSort: 'win',
};

const SLOTS = DATA.slots;
const WEIGHTS = SLOTS.map(s => s.weight);
const tooltip = document.getElementById('tooltip');

function curCohort() { return DATA.cohorts[state.cohort]; }

// Precompute total mask visits at each berry count k (0..11) per cohort for typicality %
const TOTAL_AT_K = {};
for (const cname of DATA.cohort_order) {
  const arr = new Array(13).fill(0);
  for (const [mStr, raw] of Object.entries(DATA.cohorts[cname].masks)) {
    const m = Number(mStr);
    let c = 0;
    for (let i = 0; i < 12; i++) if (m & (1 << i)) c++;
    arr[c] += raw[0];
  }
  TOTAL_AT_K[cname] = arr;
}
function typicalityPct(m) {
  const k = popcount(m);
  if (k === 12) return 100;
  const raw = curCohort().masks[String(m)];
  const tot = TOTAL_AT_K[state.cohort][k] || 1;
  return raw ? (raw[0] / tot) * 100 : 0;
}
function passesTypicality(m) {
  const raw = curCohort().masks[String(m)];
  if (!raw || raw[0] <= 0) return false;
  if (state.minTyp <= 0) return true;
  return typicalityPct(m) >= state.minTyp;
}

// Build reverse transition lookup per cohort
const REV_EDGES_BY_COHORT = {};
for (const cname of DATA.cohort_order) {
  const rev = {};
  const edges = DATA.cohorts[cname].edges || {};
  for (const [srcStr, arr] of Object.entries(edges)) {
    const src = Number(srcStr);
    for (const [slot, cnt] of arr) {
      const dst = src | (1 << slot);
      if (!rev[dst]) rev[dst] = [];
      rev[dst].push([src, slot, cnt]);
    }
  }
  for (const dst in rev) rev[dst].sort((a, b) => b[2] - a[2]);
  REV_EDGES_BY_COHORT[cname] = rev;
}

function showTip(ev, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  const pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  const r = tooltip.getBoundingClientRect();
  if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - pad;
  tooltip.style.left = x + 'px';
  tooltip.style.top = y + 'px';
}
function hideTip() { tooltip.style.display = 'none'; }

function popcount(m) {
  let c = 0;
  for (let i = 0; i < 12; i++) if (m & (1 << i)) c++;
  return c;
}
function adjCount(m) {
  let ew = 0;
  for (let i = 0; i < 12; i++) if (!(m & (1 << i))) ew += WEIGHTS[i];
  return 12.0 - ew;
}
function getSitKey() {
  return state.sitMode === 'avg' ? 'avg' : `opp${state.opp}_${state.mil}`;
}
function kquityWP(m, sitKey = getSitKey()) {
  const k = popcount(m);
  if (k === 12) return 100.0;
  const cf = DATA.counterfactual;
  const grid = cf.adj_grids[k];
  const vals = cf.situations[sitKey].curves[k];
  if (grid.length === 1) return vals[0];
  const adj = adjCount(m);
  if (adj <= grid[0]) return vals[0];
  if (adj >= grid[grid.length - 1]) return vals[vals.length - 1];
  for (let i = 0; i < grid.length - 1; i++) {
    if (adj >= grid[i] && adj <= grid[i + 1]) {
      const t = (adj - grid[i]) / (grid[i + 1] - grid[i]);
      return vals[i] + t * (vals[i + 1] - vals[i]);
    }
  }
  return vals[vals.length - 1];
}
function wilsonCI(w, n) {
  if (n <= 0) return { p: 0, lo: 0, hi: 0 };
  const z = 1.96, p = w / n;
  const d = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / d;
  return { p: p * 100, lo: Math.max(0, c - h) * 100, hi: Math.min(1, c + h) * 100 };
}
function empStats(m) {
  const coh = curCohort();
  const k = popcount(m);
  if (k === 12) {
    const n12 = coh.marginal[11].all.n;
    return { n: n12, wins: n12, wp: 100, lo: 100, hi: 100, rawWp: 100 };
  }
  const raw = coh.masks[String(m)];
  if (!raw) return null;
  const [n, w] = raw;
  const ci = wilsonCI(w, n);
  let wp = ci.p, lo = ci.lo, hi = ci.hi;
  if (state.estMode === 'eb') {
    const priorP = kquityWP(m, 'avg') / 100.0;
    const M = 40;
    const eb = wilsonCI(w + M * priorP, n + M);
    wp = eb.p; lo = eb.lo; hi = eb.hi;
  }
  return { n, wins: w, wp, lo, hi, rawWp: ci.p, rawLo: ci.lo, rawHi: ci.hi };
}
function fmtSigned(v, dec = 1) {
  return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(dec);
}
function sampleTrust(n) {
  if (!n || n < 30) return 'low';
  if (n < 100) return 'med';
  return 'high';
}
function confBadgeHTML(n) {
  const tr = sampleTrust(n);
  if (tr === 'low') return `<span class="conf-badge conf-low" title="Very small sample (n=${n}): wide 95% CI, treat with caution">⚠ low n</span>`;
  if (tr === 'med') return `<span class="conf-badge conf-med" title="Modest sample (n=${n}): directional estimate">~</span>`;
  return '';
}
function winColor(wp, minW = 42, maxW = 90) {
  const t = Math.max(0, Math.min(1, (wp - minW) / (maxW - minW)));
  const r = Math.round(220 * (1 - t) + 34 * t);
  const g = Math.round(68 * (1 - t) + 168 * t);
  const b = Math.round(58 * (1 - t) + 108 * t);
  return { fg: `rgb(${r},${g},${b})`, bg: `rgba(${r},${g},${b},0.09)` };
}
function focusMask(newMask, pushHistory = true) {
  if (newMask === state.mask) return;
  if (pushHistory) {
    state.history.push(state.mask);
    if (state.history.length > 30) state.history.shift();
  }
  state.mask = newMask;
  document.getElementById('btn-back').disabled = state.history.length === 0;
  updateAll();
}

function miniHiveSVG(mask, w = 52, h = 54, r = 3.2, dimSlots = null, deltaSlot = -1, deltaDir = 0) {
  // deltaDir: +1 = better (green ▲), -1 = worse (red ▼), 0 = neutral amber glow
  const sx = x => 10 + (x - 90) / (226 - 90) * (w - 20);
  const sy = y => 9 + (452 - y) / (452 - 188) * (h - 18);
  let filledSvg = '', dimOpenSvg = '', openSvg = '', hiSvg = '';
  for (const s of SLOTS) {
    const filled = Boolean(mask & (1 << s.slot));
    const cx = sx(s.x), cy = sy(s.y);
    const isDelta = s.slot === deltaSlot;
    if (isDelta && deltaDir !== 0) {
      const col = deltaDir > 0 ? 'var(--good)' : 'var(--bad)';
      const ro = r * 1.55;
      hiSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(ro + 3.0).toFixed(1)}" fill="${col}" opacity="0.32"/>`;
      hiSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${ro.toFixed(1)}" fill="${filled ? col : 'var(--surface)'}" stroke="${col}" stroke-width="1.8"/>`;
      const arrow = deltaDir > 0 ? '▲' : '▼';
      hiSvg += `<text x="${cx.toFixed(1)}" y="${(cy + 2.6).toFixed(1)}" text-anchor="middle" font-size="${(ro * 1.45).toFixed(1)}" font-weight="900" fill="${filled ? '#fff' : col}">${arrow}</text>`;
    } else if (filled) {
      filledSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r * 0.85).toFixed(1)}" fill="var(--berry)" stroke="var(--berry-stroke)" stroke-width="0.7" opacity="0.72"/>`;
    } else if (dimSlots && dimSlots.has(s.slot)) {
      dimOpenSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r * 1.02).toFixed(1)}" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="1.0" opacity="0.35"/>`;
    } else {
      const ro = r * 1.32;
      openSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(ro + 2.4).toFixed(1)}" fill="var(--open-glow)"/>`;
      openSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${ro.toFixed(1)}" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="1.4"/>`;
    }
  }
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:block;">${filledSvg}${dimOpenSvg}${openSvg}${hiSvg}</svg>`;
}
// Tiny single-hole locator icon (highlights one open hole with glow on a purple Twilight hive)
function singleHoleIcon(slotIdx, w = 32, h = 34) {
  const sx = x => 6 + (x - 90) / (226 - 90) * (w - 12);
  const sy = y => 6 + (452 - y) / (452 - 188) * (h - 12);
  let bg = '', fg = '';
  for (const s of SLOTS) {
    const cx = sx(s.x).toFixed(1), cy = sy(s.y).toFixed(1);
    if (s.slot === slotIdx) {
      fg += `<circle cx="${cx}" cy="${cy}" r="5.6" fill="var(--open-glow)"/>`;
      fg += `<circle cx="${cx}" cy="${cy}" r="3.6" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="1.4"/>`;
    } else {
      bg += `<circle cx="${cx}" cy="${cy}" r="2.0" fill="var(--berry)" opacity="0.45"/>`;
    }
  }
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:inline-block;vertical-align:middle;">${bg}${fg}</svg>`;
}

// Tiny column-locator hive icon (highlights one column of the 12-hole Twilight hive in color)
function colHiveIcon(colIdx, color, w = 22, h = 24) {
  const sx = x => 4 + (x - 90) / (226 - 90) * (w - 8);
  const sy = y => 4 + (452 - y) / (452 - 188) * (h - 8);
  let c = '';
  for (const s of SLOTS) {
    const on = s.col === colIdx;
    c += `<circle cx="${sx(s.x).toFixed(1)}" cy="${sy(s.y).toFixed(1)}" r="${on ? 2.2 : 1.3}" fill="${on ? color : 'var(--berry)'}" opacity="${on ? 1 : 0.32}"/>`;
  }
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:inline-block;vertical-align:middle;">${c}</svg>`;
}

// Render a single hive showing the current state with every OPEN hole color-coded
// by relative quality as the next hole to fill (green ▲ = preferred, amber = mid, red ▼ = dispreferred)
function nextHoleQualityHiveSVG(mask, sitKey, w = 72, h = 76) {
  const sx = x => 13 + (x - 90) / (226 - 90) * (w - 26);
  const sy = y => 12 + (452 - y) / (452 - 188) * (h - 24);
  const curKq = kquityWP(mask, sitKey);
  const openDeltas = [];
  for (let s = 0; s < 12; s++) {
    if (!(mask & (1 << s))) {
      openDeltas.push({ s, d: kquityWP(mask | (1 << s), sitKey) - curKq });
    }
  }
  const dMin = openDeltas.length ? Math.min(...openDeltas.map(o => o.d)) : 0;
  const dMax = openDeltas.length ? Math.max(...openDeltas.map(o => o.d)) : 0;
  const dMap = {};
  openDeltas.forEach(o => { dMap[o.s] = o.d; });

  let fSvg = '', oSvg = '';
  for (const sl of SLOTS) {
    const cx = sx(sl.x), cy = sy(sl.y);
    if (mask & (1 << sl.slot)) {
      fSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.4" fill="var(--berry)" stroke="var(--berry-stroke)" stroke-width="0.8" opacity="0.65"/>`;
    } else {
      const d = dMap[sl.slot];
      const t = dMax > dMin ? (d - dMin) / (dMax - dMin) : 0.5; // 0 = dispreferred, 1 = preferred
      let col = 'var(--open-stroke)', arrow = '';
      if (openDeltas.length >= 2 && t >= 0.67) { col = 'var(--good)'; arrow = '▲'; }
      else if (openDeltas.length >= 2 && t <= 0.33) { col = 'var(--bad)'; arrow = '▼'; }
      else if (openDeltas.length === 1) { col = 'var(--good)'; arrow = '▲'; }
      oSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="8.2" fill="${col}" opacity="0.28"/>`;
      oSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.8" fill="var(--surface)" stroke="${col}" stroke-width="1.9"/>`;
      if (arrow) {
        oSvg += `<text x="${cx.toFixed(1)}" y="${(cy + 2.8).toFixed(1)}" text-anchor="middle" font-size="7.5" font-weight="900" fill="${col}">${arrow}</text>`;
      }
    }
  }
  return {
    svg: `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:block;">${fSvg}${oSvg}</svg>`,
    bestD: dMax,
    worstD: dMin,
    nOpen: openDeltas.length,
  };
}

// Inline SVG win% bar with 95% CI whisker (shows wide amber uncertainty band when n is small)
function ciBarSVG(wp, lo, hi, minW = 35, maxW = 95, color = 'var(--c-all)', n = 999) {
  const W = 160, H = 18;
  const x = v => Math.max(2, Math.min(W - 2, ((v - minW) / (maxW - minW)) * (W - 4) + 2));
  const xWp = x(wp), xLo = x(lo), xHi = x(hi);
  const tr = sampleTrust(n);
  const barOp = tr === 'low' ? 0.35 : (tr === 'med' ? 0.6 : 0.78);
  let ciEl = '';
  if (state.showCI && hi > lo) {
    if (tr === 'low') {
      ciEl = `<rect x="${xLo.toFixed(1)}" y="3" width="${Math.max(2, xHi - xLo).toFixed(1)}" height="${H-6}" rx="3" fill="var(--open-glow)" stroke="var(--open-stroke)" stroke-width="1.2" stroke-dasharray="3 2"/>`;
    } else {
      ciEl = `<line x1="${xLo.toFixed(1)}" x2="${xHi.toFixed(1)}" y1="${H/2}" y2="${H/2}" stroke="var(--ink)" stroke-width="1.8" opacity="0.85"/>
              <line x1="${xLo.toFixed(1)}" x2="${xLo.toFixed(1)}" y1="4" y2="${H-4}" stroke="var(--ink)" stroke-width="1.4" opacity="0.85"/>
              <line x1="${xHi.toFixed(1)}" x2="${xHi.toFixed(1)}" y1="4" y2="${H-4}" stroke="var(--ink)" stroke-width="1.4" opacity="0.85"/>`;
    }
  }
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block;">
    <rect x="2" y="4" width="${W-4}" height="${H-8}" rx="3" fill="var(--surface2)"/>
    <rect x="2" y="4" width="${Math.max(2, xWp - 2).toFixed(1)}" height="${H-8}" rx="3" fill="${color}" opacity="${barOp}"/>
    ${ciEl}
    <circle cx="${xWp.toFixed(1)}" cy="${H/2}" r="2.8" fill="${tr === 'low' ? 'var(--surface)' : 'var(--ink)'}" stroke="var(--ink)" stroke-width="${tr === 'low' ? 1.5 : 0}"/>
  </svg>`;
}

// --- Cohort meta count ---
function renderSummaryTiles() {
  document.getElementById('meta-games').textContent = curCohort().n_games.toLocaleString();
}

// --- Chart 1: Marginal ΔWP with 95% CI Error Bars ---
function renderMarginalChart() {
  document.getElementById('marginal-legend').innerHTML = `
    <span class="legend-item" style="gap:7px;"><span class="swatch" style="width:13px;height:13px;background:var(--c-all)"></span>Typical fill</span>
    <span class="legend-item" style="gap:6px;">${colHiveIcon(1, 'var(--c-hard)', 30, 32)} Outer column</span>
    <span class="legend-item" style="gap:6px;">${colHiveIcon(2, 'var(--c-mid)', 30, 32)} Middle column</span>
    <span class="legend-item" style="gap:6px;">${colHiveIcon(3, 'var(--c-easy)', 30, 32)} Inner column</span>`;
  const coh = curCohort();
  const rows = state.include12 ? coh.marginal : coh.marginal.slice(0, 11);
  const W = 920, H = 295;
  const ml = 46, mr = 24, mt = 20, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const ymax = state.include12 ? 26 : 15.5;
  const xPos = i => ml + (pw / (rows.length - 1 || 1)) * i;
  const yPos = v => mt + ph * (1 - v / ymax);

  const series = [
    { key: 'c1', color: 'var(--c-hard)', w: 2 },
    { key: 'c2', color: 'var(--c-mid)', w: 2 },
    { key: 'c3', color: 'var(--c-easy)', w: 2 },
    { key: 'all', color: 'var(--c-all)', w: 3 },
  ];

  let out = [`<svg viewBox="0 0 ${W} ${H}">`];
  const yTicks = state.include12 ? [0, 5, 10, 15, 20, 25] : [0, 3, 6, 9, 12, 15];
  for (const yt of yTicks) {
    const y = yPos(yt);
    out.push(`<line x1="${ml}" x2="${W - mr}" y1="${y}" y2="${y}" class="${yt === 0 ? 'axis' : 'gridline'}"/>`);
    out.push(`<text x="${ml - 7}" y="${y + 4}" text-anchor="end" class="tick">+${yt}</text>`);
  }
  out.push(`<text x="${ml - 30}" y="${mt + ph / 2}" text-anchor="middle" transform="rotate(-90 ${ml - 30} ${mt + ph / 2})" class="axis-title">Δ Win% (pp)</text>`);
  out.push(`<text x="${ml + pw / 2}" y="${H - 4}" text-anchor="middle" class="axis-title">Berry number deposited</text>`);
  rows.forEach((r, i) => out.push(`<text x="${xPos(i)}" y="${H - mb + 17}" text-anchor="middle" class="tick">#${r.k}</text>`));

  // Spread band c1..c3
  const topP = rows.map((r, i) => `${xPos(i).toFixed(1)},${yPos(r.c1.mean).toFixed(1)}`).join(' ');
  const botP = rows.slice().reverse().map((r, ri) => `${xPos(rows.length - 1 - ri).toFixed(1)},${yPos(r.c3.mean).toFixed(1)}`).join(' ');
  out.push(`<polygon points="${topP} ${botP}" fill="var(--c-all)" opacity="0.08"/>`);

  for (const s of series) {
    const pts = rows.map((r, i) => `${xPos(i).toFixed(1)},${yPos(r[s.key].mean).toFixed(1)}`).join(' ');
    out.push(`<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${s.w}" stroke-linejoin="round"/>`);
    rows.forEach((r, i) => {
      const obj = r[s.key];
      const cx = xPos(i), cy = yPos(obj.mean);
      if (state.showCI && obj.se > 0) {
        const y1 = yPos(obj.mean + 1.96 * obj.se);
        const y2 = yPos(Math.max(0, obj.mean - 1.96 * obj.se));
        out.push(`<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${y1.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${s.color}" stroke-width="1.6" opacity="0.85"/>`);
        out.push(`<line x1="${(cx-3).toFixed(1)}" x2="${(cx+3).toFixed(1)}" y1="${y1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="${s.color}" stroke-width="1.3"/>`);
        out.push(`<line x1="${(cx-3).toFixed(1)}" x2="${(cx+3).toFixed(1)}" y1="${y2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${s.color}" stroke-width="1.3"/>`);
      }
      out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${s.key === 'all' ? 4 : 2.8}" fill="${s.color}" stroke="var(--surface)" stroke-width="1.4"/>`);
    });
  }

  const colW = pw / Math.max(1, rows.length - 1);
  rows.forEach((r, i) => {
    const x0 = Math.max(ml, xPos(i) - colW / 2);
    const w = Math.min(W - mr, xPos(i) + colW / 2) - x0;
    out.push(`<rect x="${x0.toFixed(1)}" y="${mt}" width="${w.toFixed(1)}" height="${ph}" fill="transparent" class="m-hover" data-ki="${r.k - 1}"/>`);
  });

  out.push('</svg>');
  const el = document.getElementById('marginal-chart');
  el.innerHTML = out.join('');
  el.querySelectorAll('.m-hover').forEach(rect => {
    rect.addEventListener('mousemove', ev => {
      const r = curCohort().marginal[Number(rect.dataset.ki)];
      showTip(ev, `
        <div class="tt-title">Berry #${r.k} going in (${r.all.n.toLocaleString()} fills)</div>
        <div style="font-size:11px;color:var(--mut);margin-bottom:4px;">Win% gained by which column berry #${r.k} fills:</div>
        <div class="tt-row"><span class="tt-k">Typical fill</span><b>+${r.all.mean.toFixed(2)} ± ${(1.96*r.all.se).toFixed(2)} pp</b></div>
        <div class="tt-row"><span class="tt-k">${colHiveIcon(1, 'var(--c-hard)', 18, 20)} Outer column</span><b>+${r.c1.mean.toFixed(2)} ± ${(1.96*r.c1.se).toFixed(2)} pp</b></div>
        <div class="tt-row"><span class="tt-k">${colHiveIcon(2, 'var(--c-mid)', 18, 20)} Middle column</span><b>+${r.c2.mean.toFixed(2)} ± ${(1.96*r.c2.se).toFixed(2)} pp</b></div>
        <div class="tt-row"><span class="tt-k">${colHiveIcon(3, 'var(--c-easy)', 18, 20)} Inner column</span><b>+${r.c3.mean.toFixed(2)} ± ${(1.96*r.c3.se).toFixed(2)} pp</b></div>
        <div class="tt-row" style="margin-top:4px;padding-top:4px;border-top:1px solid var(--line);"><span class="tt-k">Avg win% before → after</span><span>${r.wp_before.toFixed(1)}% → ${r.wp_after.toFixed(1)}%</span></div>
      `);
    });
    rect.addEventListener('mouseleave', hideTip);
  });
}

// --- Chart 2: Quality vs Quantity Scatter (k = 7..11) ---
function renderQQChart() {
  const titleEl = document.getElementById('qq-title');
  const legEl = document.getElementById('qq-legend');
  const noteEl = document.getElementById('qq-note');
  const el = document.getElementById('qq-svg');

  const typLbl = state.minTyp > 0 ? `typicality ≥ ${state.minTyp}%` : 'all observed';
  titleEl.textContent = `Quality vs Quantity scatter (${typLbl})`;
  legEl.innerHTML = `
    <span class="legend-item"><span class="swatch" style="background:var(--good)"></span>Easy open (high quality)</span>
    <span class="legend-item"><span class="swatch" style="background:var(--bad)"></span>Hard open (low quality)</span>
    <span class="legend-item"><span class="swatch" style="background:var(--hi)"></span>Focused / hover substitutes</span>`;
  noteEl.textContent = 'Hover any dot to see hole-filled (→ k+1) and hole-dropped (→ k−1) arrows colored by advantage relative to the average state at that same berry count (green = above avg for that k, red = below avg for that k). Click any dot to focus it.';

    const W = 920, H = 305;
    const ml = 46, mr = 24, mt = 18, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xPos = k => ml + ((k - 6.55) / 4.9) * pw;
    const yPos = v => mt + ph * (1 - (v - 25) / 75);

    const pts = [];
    for (const [mStr, raw] of Object.entries(curCohort().masks)) {
      const m = Number(mStr);
      const k = popcount(m);
      if (k < 7 || k > 11) continue;
      if (!passesTypicality(m)) continue;
      const n = raw[0];
      const e = empStats(m);
      const adj = adjCount(m);
      const qDiff = adj - k;
      const jitter = Math.max(-0.34, Math.min(0.34, qDiff * 0.27));
      pts.push({
        m, k, n, wp: e.wp, lo: e.lo, hi: e.hi, adj, qDiff,
        cx: xPos(k + jitter),
        cy: yPos(Math.max(26, Math.min(99, e.wp))),
      });
    }

    // Compute fuzzed (n-weighted) Hard-quartile / Mean / Easy-quartile curves across k = 7..11
    const fuzzStats = [];
    for (let k = 7; k <= 11; k++) {
      const sub = pts.filter(p => p.k === k).sort((a, b) => a.qDiff - b.qDiff);
      if (!sub.length) continue;
      const totN = sub.reduce((s, p) => s + p.n, 0);
      const meanWp = sub.reduce((s, p) => s + p.wp * p.n, 0) / totN;
      let cum = 0, hardW = 0, hardN = 0, easyW = 0, easyN = 0;
      for (const p of sub) {
        if (cum < totN * 0.25) { hardW += p.wp * p.n; hardN += p.n; }
        if (cum + p.n > totN * 0.75) { easyW += p.wp * p.n; easyN += p.n; }
        cum += p.n;
      }
      fuzzStats.push({
        k,
        mean: meanWp,
        hard: hardN ? hardW / hardN : meanWp,
        easy: easyN ? easyW / easyN : meanWp,
      });
    }

    let out = [`<svg viewBox="0 0 ${W} ${H}" id="qq-svg-root">
      <defs>
        <marker id="arr-best" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--good)"/>
        </marker>
        <marker id="arr-mid" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--c-all)"/>
        </marker>
        <marker id="arr-drop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--bad)"/>
        </marker>
      </defs>`];
    for (const yt of [30, 50, 70, 90]) {
      const y = yPos(yt);
      out.push(`<line x1="${ml}" x2="${W - mr}" y1="${y}" y2="${y}" class="${yt === 50 ? 'axis' : 'gridline'}"/>`);
      out.push(`<text x="${ml - 6}" y="${y + 4}" text-anchor="end" class="tick">${yt}%</text>`);
    }
    for (let k = 7; k <= 11; k++) {
      out.push(`<text x="${xPos(k).toFixed(1)}" y="${H - mb + 18}" text-anchor="middle" class="tick">${k} berries</text>`);
    }
    out.push(`<text x="${ml + pw / 2}" y="${H - 4}" text-anchor="middle" class="axis-title">Raw berry quantity (spread horizontally by hole quality: harder open ← → easier open)</text>`);

    // Fuzzed quality-vs-quantity envelope (top-quartile easy vs bottom-quartile hard)
    if (state.qqFuzz && fuzzStats.length >= 2) {
      const hiPts = fuzzStats.map(f => `${xPos(f.k).toFixed(1)},${yPos(f.easy).toFixed(1)}`).join(' ');
      const loPts = fuzzStats.slice().reverse().map(f => `${xPos(f.k).toFixed(1)},${yPos(f.hard).toFixed(1)}`).join(' ');
      const midPts = fuzzStats.map(f => `${xPos(f.k).toFixed(1)},${yPos(f.mean).toFixed(1)}`).join(' ');
      out.push(`<polygon points="${hiPts} ${loPts}" fill="var(--c-all)" opacity="0.10"/>`);
      out.push(`<polyline points="${hiPts}" fill="none" stroke="var(--good)" stroke-width="2" stroke-dasharray="5 4" opacity="0.75"/>`);
      out.push(`<polyline points="${midPts}" fill="none" stroke="var(--c-all)" stroke-width="2.2" opacity="0.6"/>`);
      out.push(`<polyline points="${fuzzStats.map(f => `${xPos(f.k).toFixed(1)},${yPos(f.hard).toFixed(1)}`).join(' ')}" fill="none" stroke="var(--bad)" stroke-width="2" stroke-dasharray="5 4" opacity="0.75"/>`);
      const lastF = fuzzStats[fuzzStats.length - 1];
      out.push(`<text x="${(xPos(lastF.k) + 12).toFixed(1)}" y="${(yPos(lastF.easy) + 4).toFixed(1)}" font-size="10" font-weight="700" fill="var(--good)">Easy Q4</text>`);
      out.push(`<text x="${(xPos(lastF.k) + 12).toFixed(1)}" y="${(yPos(lastF.mean) + 4).toFixed(1)}" font-size="10" font-weight="700" fill="var(--c-all)">Avg</text>`);
      out.push(`<text x="${(xPos(lastF.k) + 12).toFixed(1)}" y="${(yPos(lastF.hard) + 4).toFixed(1)}" font-size="10" font-weight="700" fill="var(--bad)">Hard Q1</text>`);
    }

    // Dynamic hover overlay layer (iso-win% line + substitute rings)
    out.push(`<g id="qq-hover-layer" pointer-events="none"></g>`);

    const curE = empStats(state.mask);
    if (curE && curE.wp >= 25 && curE.wp <= 100) {
      const yCur = yPos(curE.wp);
      out.push(`<line x1="${ml}" x2="${W - mr}" y1="${yCur.toFixed(1)}" y2="${yCur.toFixed(1)}" stroke="var(--hi)" stroke-dasharray="4 3" opacity="0.45"/>`);
    }

    const ptByMask = new Map();
    pts.forEach(p => {
      ptByMask.set(p.m, p);
      const rad = Math.max(2.8, Math.min(8.0, Math.sqrt(p.n) * 0.085 + 2.4));
      const t = Math.max(0, Math.min(1, (p.qDiff + 1.0) / 2.0));
      const r = Math.round(220 * (1 - t) + 31 * t);
      const g = Math.round(68 * (1 - t) + 158 * t);
      const b = Math.round(54 * (1 - t) + 99 * t);
      const fill = p.m === state.mask ? 'var(--hi)' : `rgb(${r},${g},${b})`;

      const tr = sampleTrust(p.n);
      if (state.showCI && (p.n >= 400 || p.m === state.mask)) {
        const y1 = yPos(Math.min(100, p.hi));
        const y2 = yPos(Math.max(25, p.lo));
        out.push(`<line x1="${p.cx.toFixed(1)}" x2="${p.cx.toFixed(1)}" y1="${y1.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${fill}" stroke-width="${p.m === state.mask ? 2 : 1}" opacity="${p.m === state.mask ? 1 : 0.42}"/>`);
      }
      if (tr === 'low' && p.m !== state.mask) {
        // Low-n points rendered as hollow dashed rings so noisy flukes visually stand apart from solid data!
        out.push(`<circle class="qq-pt" data-m="${p.m}" cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${(rad + 0.6).toFixed(1)}" fill="var(--surface)" opacity="0.72" stroke="${fill}" stroke-width="1.6" stroke-dasharray="2.5 2" style="cursor:pointer;"/>`);
      } else {
        out.push(`<circle class="qq-pt" data-m="${p.m}" cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${p.m === state.mask ? rad + 2 : rad}" fill="${fill}" opacity="${p.m === state.mask ? 1 : (tr === 'med' ? 0.62 : 0.82)}" stroke="${p.m === state.mask ? 'var(--ink)' : 'var(--surface)'}" stroke-width="${p.m === state.mask ? 2 : 0.8}" style="cursor:pointer;"/>`);
      }
    });

    out.push('</svg>');
    el.innerHTML = out.join('');
    const hoverLayer = document.getElementById('qq-hover-layer');

    function findSubstitutes(p) {
      // 1. Local kernel-fuzzed average around p (same k, weighted by n * exp(-(dAdj^2)/0.12))
      let fuzW = 0, fuzN = 0, fuzCnt = 0;
      for (const q of pts) {
        if (q.k !== p.k) continue;
        const da = q.adj - p.adj;
        const w = q.n * Math.exp(-(da * da) / 0.12);
        fuzW += q.wp * w;
        fuzN += w;
        if (Math.abs(da) <= 0.4) fuzCnt++;
      }
      const fuzWp = fuzN > 0 ? fuzW / fuzN : p.wp;

      // 2. Direct 1-step neighbors in scatter: hole filled (k+1) & hole dropped (k-1)
      const nextFilled = [];
      const prevDropped = [];
      for (let s = 0; s < 12; s++) {
        const nm = p.m ^ (1 << s);
        const q = ptByMask.get(nm);
        if (!q) continue;
        if (!(p.m & (1 << s))) {
          nextFilled.push({ q, slot: s, delta: q.wp - p.wp });
        } else {
          prevDropped.push({ q, slot: s, delta: q.wp - p.wp });
        }
      }
      nextFilled.sort((a, b) => b.delta - a.delta);
      prevDropped.sort((a, b) => a.delta - b.delta);

      // 3. Same-count hole substitutes: Hamming distance 2 (1 hole swapped) with closest win%
      const sameSubs = pts
        .filter(q => q.m !== p.m && q.k === p.k && popcount(q.m ^ p.m) === 2)
        .sort((a, b) => Math.abs(a.wp - p.wp) - Math.abs(b.wp - p.wp))
        .slice(0, 2);

      // 4. Cross-count Quality<->Quantity substitutes (k-1 or k+1 with closest win%, within 4.5pp)
      const crossSubs = pts
        .filter(q => Math.abs(q.k - p.k) === 1 && Math.abs(q.wp - p.wp) <= 4.5)
        .sort((a, b) => Math.abs(a.wp - p.wp) - Math.abs(b.wp - p.wp))
        .slice(0, 2);

      return { fuzWp, fuzCnt, nextFilled, prevDropped, sameSubs, crossSubs };
    }

    const meanByK = {};
    fuzzStats.forEach(f => { meanByK[f.k] = f.mean; });

    function relAdvColor(relPp) {
      // Relative to average at the same berry count k: -12pp (red) .. 0 (slate) .. +12pp (green)
      const t = Math.max(-1, Math.min(1, relPp / 10.0));
      if (t >= 0) {
        const r = Math.round(120 * (1 - t) + 26 * t);
        const g = Math.round(135 * (1 - t) + 174 * t);
        const b = Math.round(150 * (1 - t) + 102 * t);
        return { color: `rgb(${r},${g},${b})`, marker: t >= 0.25 ? 'url(#arr-best)' : 'url(#arr-mid)', mag: t };
      }
      const u = -t;
      const r = Math.round(120 * (1 - u) + 220 * u);
      const g = Math.round(135 * (1 - u) + 64 * u);
      const b = Math.round(150 * (1 - u) + 56 * u);
      return { color: `rgb(${r},${g},${b})`, marker: u >= 0.25 ? 'url(#arr-drop)' : 'url(#arr-mid)', mag: u };
    }

    el.querySelectorAll('.qq-pt').forEach(c => {
      const m = Number(c.dataset.m);
      const p = ptByMask.get(m);
      c.addEventListener('click', () => focusMask(m));
      c.addEventListener('mousemove', ev => {
        const { fuzWp, fuzCnt, nextFilled, prevDropped, sameSubs, crossSubs } = findSubstitutes(p);
        let hl = `<line x1="${ml}" x2="${W - mr}" y1="${p.cy.toFixed(1)}" y2="${p.cy.toFixed(1)}" stroke="var(--hi)" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.55"/>`;

        // Draw HOLE-FILLED arrows (p -> k+1) colored by target's advantage RELATIVE TO AVG AT k+1!
        for (const nf of nextFilled) {
          const rel = nf.q.wp - (meanByK[nf.q.k] ?? nf.q.wp);
          const st = relAdvColor(rel);
          const sw = (1.6 + 2.8 * st.mag).toFixed(1);
          const dx = nf.q.cx - p.cx, dy = nf.q.cy - p.cy;
          const dist = Math.hypot(dx, dy) || 1;
          const x2 = nf.q.cx - (dx / dist) * 8, y2 = nf.q.cy - (dy / dist) * 8;
          hl += `<line x1="${p.cx.toFixed(1)}" y1="${p.cy.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${st.color}" stroke-width="${sw}" opacity="${(0.5 + 0.45 * st.mag).toFixed(2)}" marker-end="${st.marker}"/>`;
          hl += `<circle cx="${nf.q.cx.toFixed(1)}" cy="${nf.q.cy.toFixed(1)}" r="7.5" fill="none" stroke="${st.color}" stroke-width="1.8"/>`;
        }

        // Draw HOLE-DROPPED arrows (p -> k-1) colored by target's advantage RELATIVE TO AVG AT k-1!
        for (const pd of prevDropped.slice(0, 5)) {
          const rel = pd.q.wp - (meanByK[pd.q.k] ?? pd.q.wp);
          const st = relAdvColor(rel);
          const sw = (1.4 + 2.4 * st.mag).toFixed(1);
          const dx = pd.q.cx - p.cx, dy = pd.q.cy - p.cy;
          const dist = Math.hypot(dx, dy) || 1;
          const x2 = pd.q.cx - (dx / dist) * 8, y2 = pd.q.cy - (dy / dist) * 8;
          hl += `<line x1="${p.cx.toFixed(1)}" y1="${p.cy.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${st.color}" stroke-width="${sw}" stroke-dasharray="4 2.5" opacity="${(0.42 + 0.45 * st.mag).toFixed(2)}" marker-end="${st.marker}"/>`;
        }

        // Subtle rings on same-count & cross-count substitutes
        for (const s of sameSubs) {
          hl += `<circle cx="${s.cx.toFixed(1)}" cy="${s.cy.toFixed(1)}" r="10" fill="none" stroke="var(--c-easy)" stroke-width="1.8" stroke-dasharray="3 2"/>`;
        }
        for (const s of crossSubs) {
          hl += `<circle cx="${s.cx.toFixed(1)}" cy="${s.cy.toFixed(1)}" r="10" fill="none" stroke="var(--hi)" stroke-width="2"/>`;
        }
        hoverLayer.innerHTML = hl;

        const nh = nextHoleQualityHiveSVG(m, getSitKey(), 74, 78);
        const typ = typicalityPct(m);
        const prefBlock = nh.nOpen >= 2
          ? `<div style="margin-top:6px;padding-top:5px;border-top:1px solid var(--line);font-size:11px;">
               <div class="tt-row"><span style="color:var(--good);font-weight:700;">▲ Preferred next fill</span><b style="color:var(--good);">${fmtSigned(nh.bestD, 1)} pp</b></div>
               <div class="tt-row"><span style="color:var(--bad);font-weight:700;">▼ Dispreferred next fill</span><b style="color:var(--bad);">${fmtSigned(nh.worstD, 1)} pp</b></div>
             </div>`
          : `<div style="margin-top:6px;padding-top:5px;border-top:1px solid var(--line);font-size:11px;color:var(--good);font-weight:700;">▲ Last open hole → Win (${fmtSigned(nh.bestD, 1)} pp)</div>`;

        showTip(ev, `
          <div style="display:flex;align-items:center;gap:12px;">
            <div>${nh.svg}</div>
            <div>
              <div class="tt-title">${p.k}/12 (${12 - p.k} open)</div>
              <div class="tt-row"><span class="tt-k">Win%</span><b>${p.wp.toFixed(1)}% [${p.lo.toFixed(0)}–${p.hi.toFixed(0)}]</b></div>
              <div class="tt-row"><span class="tt-k">Fuzzed avg</span><b>${fuzWp.toFixed(1)}%</b></div>
              <div class="tt-row"><span class="tt-k">Typicality</span><span>${typ.toFixed(1)}% · n=${p.n.toLocaleString()}</span></div>
            </div>
          </div>
          ${prefBlock}
        `);
      });
      c.addEventListener('mouseleave', () => {
        hoverLayer.innerHTML = '';
        hideTip();
      });
    });
}

// --- Chart 3: Cumulative Win% by berry count (0..11) ---
function renderCumChart() {
  const legEl = document.getElementById('cum-legend');
  const noteEl = document.getElementById('cum-note');
  const el = document.getElementById('cum-svg');

  legEl.innerHTML = `
    <span class="legend-item"><span class="swatch" style="background:var(--c-all)"></span>Empirical win% once a team reaches k berries (±95% CI)</span>
    <span class="legend-item"><span class="swatch" style="background:var(--c-hard)"></span>Model band (hardest → easiest open holes)</span>`;
  noteEl.textContent = 'Blue line: actual win% of teams that reach k berries in a game. Shaded band: at the moment teams reach k berries (keeping the real board state & opponent berries fixed), how much the model\'s win% swings between leaving the hardest holes open (bottom) vs easiest holes open (top). Switch to a Custom board state in Section 3 to hold the opponent fixed at a specific berry count.';

  const emp = curCohort().empirical_by_count;
  const curves = DATA.counterfactual.situations[getSitKey()].curves;
  const allVals = emp.flatMap(e => [e.win_pct - 1.96 * e.se_pct, e.win_pct + 1.96 * e.se_pct]);
  for (let k = 0; k <= 11; k++) {
    allVals.push(curves[k][0], curves[k][curves[k].length - 1]);
  }
  const yMin = Math.max(0, Math.floor((Math.min(...allVals) - 3) / 10) * 10);
  const yMax = Math.min(100, Math.ceil((Math.max(...allVals) + 3) / 10) * 10);
  const ySpan = Math.max(10, yMax - yMin);

  const W = 920, H = 290;
  const ml = 46, mr = 24, mt = 18, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const xPos = k => ml + (pw / 11) * k;
  const yPos = v => mt + ph * (1 - (v - yMin) / ySpan);

  let out = [`<svg viewBox="0 0 ${W} ${H}">`];
  const step = ySpan <= 50 ? 10 : 20;
  for (let yt = yMin; yt <= yMax; yt += step) {
    const y = yPos(yt);
    out.push(`<line x1="${ml}" x2="${W - mr}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" class="${yt === 50 ? 'axis' : 'gridline'}"/>`);
    out.push(`<text x="${ml - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" class="tick">${yt}%</text>`);
  }
  for (let k = 0; k <= 11; k++) out.push(`<text x="${xPos(k)}" y="${H - mb + 17}" text-anchor="middle" class="tick">${k}</text>`);

  const hiPts = [], loPts = [];
  for (let k = 0; k <= 11; k++) {
    const c = curves[k];
    loPts.push(`${xPos(k).toFixed(1)},${yPos(c[0]).toFixed(1)}`);
    hiPts.push(`${xPos(k).toFixed(1)},${yPos(c[c.length - 1]).toFixed(1)}`);
  }
  out.push(`<polygon points="${hiPts.join(' ')} ${loPts.slice().reverse().join(' ')}" fill="var(--c-hard)" opacity="0.22"/>`);
  const empPts = emp.map(e => `${xPos(e.k).toFixed(1)},${yPos(e.win_pct).toFixed(1)}`).join(' ');
  out.push(`<polyline points="${empPts}" fill="none" stroke="var(--c-all)" stroke-width="2.6"/>`);
  emp.forEach(e => {
    const cx = xPos(e.k), cy = yPos(e.win_pct);
    if (state.showCI) {
      out.push(`<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${yPos(e.win_pct + 1.96*e.se_pct).toFixed(1)}" y2="${yPos(e.win_pct - 1.96*e.se_pct).toFixed(1)}" stroke="var(--c-all)" stroke-width="1.6"/>`);
    }
    out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.4" fill="var(--c-all)" stroke="var(--surface)" stroke-width="1.4"/>`);
  });
  const curK = popcount(state.mask);
  if (curK <= 11) {
    out.push(`<circle cx="${xPos(curK).toFixed(1)}" cy="${yPos(kquityWP(state.mask)).toFixed(1)}" r="6" fill="var(--hi)" stroke="var(--ink)" stroke-width="2"/>`);
  }
  out.push('</svg>');
  el.innerHTML = out.join('');
}

// --- Section 2: Rotated Vertical Focus+Context Local Neighborhood Graph ---
// Vertical = progression (k-1 top -> FOCUS middle -> k+1 bottom)
// Horizontal = quality direction (Worse / smaller gain LEFT -> Better / largest gain RIGHT)
// Gives every node generous room for a MUCH larger mini-hive with ▲/▼ directional cues right inside the icon!
function renderNeighborhoodGraph() {
  const m = state.mask;
  const k = popcount(m);
  const sitKey = getSitKey();
  const curKq = kquityWP(m, sitKey);
  const curEmp = empStats(m);

  const coh = curCohort();
  const revEdges = REV_EDGES_BY_COHORT[state.cohort] || {};

  // 1. Forward 1-step neighbors (k + 1): fill any open hole, sorted LEFT (smallest gain) -> RIGHT (Next Best!)
  const fwdCounts = {};
  for (const [slot, cnt] of (coh.edges[String(m)] || [])) fwdCounts[slot] = cnt;
  const fwd = [];
  for (let s = 0; s < 12; s++) {
    if (!(m & (1 << s))) {
      const nm = m | (1 << s);
      const nKq = kquityWP(nm, sitKey);
      const nEmp = empStats(nm);
      fwd.push({ m: nm, slot: s, cnt: fwdCounts[s] || 0, kq: nKq, dkq: nKq - curKq, emp: nEmp });
    }
  }
  fwd.sort((a, b) => a.kq - b.kq);
  let fwdShow = fwd;
  if (fwd.length > 5) {
    fwdShow = [fwd[0], fwd[1], fwd[Math.floor(fwd.length / 2)], fwd[fwd.length - 2], fwd[fwd.length - 1]];
  }
  const bestFwdSlot = fwd.length ? fwd[fwd.length - 1].slot : -1;

  // 2. Backward 1-step neighbors (k - 1): predecessors passing typicality
  const revRaw = (revEdges[m] || []).filter(([src]) => passesTypicality(src));
  const bwdShow = revRaw.slice(0, 4).map(([src, slot, cnt]) => {
    const nKq = kquityWP(src, sitKey);
    return { m: src, slot, cnt, kq: nKq, dkq: curKq - nKq, emp: empStats(src) };
  }).sort((a, b) => a.kq - b.kq);

  // 3. Same-count swaps (k berries, distance 2): worse swap on LEFT, better swap on RIGHT
  const swaps = [];
  if (state.showDist2 && k >= 1 && k <= 11) {
    const openS = [], fillS = [];
    for (let s = 0; s < 12; s++) (m & (1 << s) ? fillS : openS).push(s);
    for (const os of openS) {
      for (const fs of fillS) {
        const sm = (m | (1 << os)) ^ (1 << fs);
        if (passesTypicality(sm)) {
          const e = empStats(sm);
          swaps.push({ m: sm, filled: os, emptied: fs, emp: e, kq: kquityWP(sm, sitKey) });
        }
      }
    }
    swaps.sort((a, b) => a.emp.wp - b.emp.wp);
  }
  const worseSwap = (swaps.length && swaps[0].emp.wp < (curEmp ? curEmp.wp : curKq)) ? swaps[0] : null;
  const betterSwap = (swaps.length && swaps[swaps.length - 1].emp.wp > (curEmp ? curEmp.wp : curKq)) ? swaps[swaps.length - 1] : null;

  const W = 980, H = 610;
  const cx = W / 2, cy = 276;
  let out = [`<svg viewBox="0 0 ${W} ${H}">`];

  out.push(`<ellipse cx="${cx}" cy="${cy}" rx="235" ry="112" fill="var(--c-all)" opacity="0.04" stroke="var(--line)" stroke-dasharray="4 4"/>`);

  // Band headers
  out.push(`<text x="${cx}" y="18" text-anchor="middle" class="axis-title">▲ 1 STEP BACK (${Math.max(0, k - 1)} berries — predecessors)</text>`);
  if (state.showDist2) {
    out.push(`<text x="135" y="${cy - 68}" text-anchor="middle" class="axis-title" style="fill:var(--bad);font-weight:700;">◀ WORSE SAME-COUNT SWAP</text>`);
    out.push(`<text x="${W - 135}" y="${cy - 68}" text-anchor="middle" class="axis-title" style="fill:var(--good);font-weight:700;">BETTER SAME-COUNT SWAP ▶</text>`);
  }
  out.push(`<text x="110" y="428" text-anchor="start" class="axis-title" style="fill:var(--ink2);">◀ Smaller gain</text>`);
  out.push(`<text x="${cx}" y="428" text-anchor="middle" class="axis-title" style="font-weight:700;fill:var(--c-all);">▼ 1 STEP FORWARD (${Math.min(12, k + 1)} berries — click center holes or any card)</text>`);
  out.push(`<text x="${W - 110}" y="428" text-anchor="end" class="axis-title" style="fill:var(--good);font-weight:700;">Next Best fill ▶</text>`);

  function spreadX(n, xMin, xMax) {
    if (n <= 0) return [];
    if (n === 1) return [(xMin + xMax) / 2];
    const arr = [];
    for (let i = 0; i < n; i++) arr.push(xMin + (xMax - xMin) * (i / (n - 1)));
    return arr;
  }

  const bwdXs = spreadX(bwdShow.length, 160, W - 160);
  const fwdXs = spreadX(fwdShow.length, 115, W - 115);
  const maxFwdCnt = Math.max(1, ...fwdShow.map(d => d.cnt));
  const maxBwdCnt = Math.max(1, ...bwdShow.map(d => d.cnt));

  function drawCard(x, y, nodeM, nw, nh, opacity, topTag, subLine, isFocus = false, hiSlot = -1, hiDir = 0, hiSlot2 = -1, hiDir2 = 0) {
    const x0 = x - nw / 2, y0 = y - nh / 2;
    const e = empStats(nodeM);
    const kq = kquityWP(nodeM, sitKey);
    const wp = e ? e.wp : kq;
    const col = winColor(wp, 40, 92);
    const tr = sampleTrust(e ? e.n : 0);
    const isLow = tr === 'low';
    const stroke = isFocus ? 'var(--c-all)' : (isLow ? 'var(--open-stroke)' : (hiDir > 0 ? 'var(--good)' : (hiDir < 0 ? 'var(--bad)' : col.fg)));
    const sw = isFocus ? 3 : 1.8;
    const effOpacity = isLow ? Math.min(opacity, 0.72) : opacity;

    let s = `<g class="graph-node" data-nm="${nodeM}" opacity="${effOpacity}">`;
    if (isFocus) {
      s += `<rect x="${(x0-5).toFixed(1)}" y="${(y0-5).toFixed(1)}" width="${nw+10}" height="${nh+10}" rx="14" fill="var(--c-all)" opacity="0.14"/>`;
    }
    s += `<rect class="node-card" x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${nw}" height="${nh}" rx="10" fill="var(--surface)" stroke="${stroke}" stroke-width="${sw}" ${isLow ? 'stroke-dasharray="5 3"' : ''}/>`;

    const hw = Math.round(nh * 0.84), hh = Math.round(nh * 0.88);
    const hx0 = x0 + 8, hy0 = y0 + (nh - hh) / 2;
    const rBase = Math.max(2.6, nh * 0.042);
    let fPart = '', oPart = '', hiPart = '';
    for (const sl of SLOTS) {
      const filled = Boolean(nodeM & (1 << sl.slot));
      const sx = hx0 + 7 + (sl.x - 90) / (226 - 90) * (hw - 14);
      const sy = hy0 + 7 + (452 - sl.y) / (452 - 188) * (hh - 14);
      const d1 = (sl.slot === hiSlot && hiDir !== 0) ? hiDir : 0;
      const d2 = (sl.slot === hiSlot2 && hiDir2 !== 0) ? hiDir2 : 0;
      const dir = d1 || d2;
      if (dir !== 0) {
        const dc = dir > 0 ? 'var(--good)' : 'var(--bad)';
        const ro = rBase * 1.65;
        hiPart += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${(ro + 3.2).toFixed(1)}" fill="${dc}" opacity="0.34"/>`;
        hiPart += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${ro.toFixed(1)}" fill="${filled ? dc : 'var(--surface)'}" stroke="${dc}" stroke-width="1.8"/>`;
        hiPart += `<text x="${sx.toFixed(1)}" y="${(sy + ro * 0.55).toFixed(1)}" text-anchor="middle" font-size="${(ro * 1.55).toFixed(1)}" font-weight="900" fill="${filled ? '#fff' : dc}">${dir > 0 ? '▲' : '▼'}</text>`;
      } else if (filled) {
        fPart += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${(rBase * 0.82).toFixed(1)}" fill="var(--berry)" stroke="var(--berry-stroke)" stroke-width="0.7" opacity="0.72"/>`;
      } else {
        const ro = rBase * 1.32;
        oPart += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${(ro + 2.4).toFixed(1)}" fill="var(--open-glow)"/>`;
        oPart += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${ro.toFixed(1)}" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="1.4"/>`;
      }
    }
    s += fPart + oPart + hiPart;

    const tx = hx0 + hw + 8;
    const fs1 = isFocus ? 12.5 : 11;
    const fs2 = isFocus ? 16 : 13;
    const fs3 = isFocus ? 11 : 10;
    s += `<text x="${tx.toFixed(1)}" y="${(y0 + nh * 0.28).toFixed(1)}" font-size="${fs1}" font-weight="700" fill="var(--ink2)">${topTag}</text>`;
    const empStr = e ? `${e.wp.toFixed(1)}%` : '—';
    const empLbl = state.estMode === 'eb' ? 'Smoothed ' : 'Emp ';
    const ciStr = (e && state.showCI && isFocus) ? ` ±${((e.hi - e.lo) / 2).toFixed(1)}` : '';
    const lowTag = isLow ? ' ⚠' : '';
    s += `<text x="${tx.toFixed(1)}" y="${(y0 + nh * 0.58).toFixed(1)}" font-size="${fs2}" font-weight="800" font-style="${isLow ? 'italic' : 'normal'}" fill="${isLow ? 'var(--ink2)' : col.fg}">${empLbl}${empStr}${ciStr}${lowTag}</text>`;
    s += `<text x="${tx.toFixed(1)}" y="${(y0 + nh * 0.82).toFixed(1)}" font-size="${fs3}" fill="var(--ink2)">${subLine}</text>`;
    s += `</g>`;
    return s;
  }

  // Helper: color & width by advantage RELATIVE TO AVERAGE AT THE SAME BERRY COUNT k
  // Positive (above avg for that k) = green; negative (below avg for that k) = red; 0 = neutral slate
  function relSameKStyle(relPp) {
    const t = Math.max(-1, Math.min(1, relPp / 8.0));
    const mag = Math.abs(t);
    if (t >= 0) {
      const r = Math.round(115 * (1 - t) + 24 * t);
      const g = Math.round(130 * (1 - t) + 178 * t);
      const b = Math.round(145 * (1 - t) + 104 * t);
      return { color: `rgb(${r},${g},${b})`, width: 1.8 + 4.6 * mag, opacity: 0.42 + 0.48 * mag };
    }
    const r = Math.round(115 * (1 - mag) + 220 * mag);
    const g = Math.round(130 * (1 - mag) + 64 * mag);
    const b = Math.round(145 * (1 - mag) + 56 * mag);
    return { color: `rgb(${r},${g},${b})`, width: 1.8 + 4.6 * mag, opacity: 0.42 + 0.48 * mag };
  }
  function avgKqAtK(kk) {
    if (kk >= 12) return 100.0;
    const c = DATA.counterfactual.situations[sitKey].curves[kk];
    return c[Math.floor(c.length / 2)];
  }

  // Edges: Top (k-1) -> Focus (colored relative to average at k-1)
  const avgPrev = avgKqAtK(Math.max(0, k - 1));
  bwdShow.forEach((b, i) => {
    const bx = bwdXs[i], by = 78;
    const st = relSameKStyle(b.kq - avgPrev);
    out.push(`<path class="graph-edge" data-edge-m="${b.m}" d="M ${bx} ${by + 39} C ${bx} ${by + 98}, ${cx} ${cy - 110}, ${cx} ${cy - 78}" stroke="${st.color}" stroke-width="${(st.width * 0.78).toFixed(1)}" opacity="${(st.opacity * 0.65).toFixed(2)}"/>`);
  });

  // Edges: Same-count swaps (colored relative to focus at same k)
  const dwSwap = worseSwap ? (worseSwap.emp.wp - (curEmp ? curEmp.wp : curKq)) : 0;
  const dbSwap = betterSwap ? (betterSwap.emp.wp - (curEmp ? curEmp.wp : curKq)) : 0;
  if (state.showDist2 && worseSwap) {
    const st = relSameKStyle(dwSwap);
    out.push(`<path class="graph-edge" data-edge-m="${worseSwap.m}" d="M ${cx - 145} ${cy} L 234 ${cy}" stroke="${st.color}" stroke-width="${st.width.toFixed(1)}" stroke-dasharray="6 4" opacity="${st.opacity.toFixed(2)}"/>`);
  }
  if (state.showDist2 && betterSwap) {
    const st = relSameKStyle(dbSwap);
    out.push(`<path class="graph-edge" data-edge-m="${betterSwap.m}" d="M ${cx + 145} ${cy} L ${W - 234} ${cy}" stroke="${st.color}" stroke-width="${st.width.toFixed(1)}" stroke-dasharray="6 4" opacity="${st.opacity.toFixed(2)}"/>`);
  }

  // Edges: Focus -> Bottom (k+1) — colored by advantage RELATIVE TO AVG AT k+1!
  const avgNext = avgKqAtK(Math.min(12, k + 1));
  fwdShow.forEach((f, i) => {
    const fx = fwdXs[i], fy = 516;
    const st = relSameKStyle(f.kq - avgNext);
    out.push(`<path class="graph-edge" data-edge-m="${f.m}" d="M ${cx} ${cy + 78} C ${cx} ${cy + 125}, ${fx} ${fy - 110}, ${fx} ${fy - 48}" stroke="${st.color}" stroke-width="${st.width.toFixed(1)}" opacity="${st.opacity.toFixed(2)}"/>`);
  });

  // Top (k-1) predecessor cards (newly-emptied hole = red ▼)
  bwdShow.forEach((b, i) => {
    out.push(drawCard(bwdXs[i], 78, b.m, 192, 78, 0.80, `${b.cnt.toLocaleString()} transitions →`, `Model ${b.kq.toFixed(1)}% · n=${b.emp ? b.emp.n.toLocaleString() : 0}`, false, b.slot, -1));
  });

  // Left/Right Same-Count Swap cards (exact empirical ΔWP cleanly inside card header)
  if (state.showDist2 && worseSwap) {
    out.push(drawCard(136, cy, worseSwap.m, 200, 86, 0.84, `▼ ${fmtSigned(dwSwap, 1)}pp vs focus`, `Model ${worseSwap.kq.toFixed(1)}% · n=${worseSwap.emp.n.toLocaleString()}`, false, worseSwap.emptied, -1, worseSwap.filled, 1));
  }
  if (state.showDist2 && betterSwap) {
    out.push(drawCard(W - 136, cy, betterSwap.m, 200, 86, 0.88, `▲ ${fmtSigned(dbSwap, 1)}pp vs focus`, `Model ${betterSwap.kq.toFixed(1)}% · n=${betterSwap.emp.n.toLocaleString()}`, false, betterSwap.filled, 1, betterSwap.emptied, -1));
  }

  // Bottom (k+1) forward cards — BIG icons, model ΔWP cleanly labeled in header
  fwdShow.forEach((f, i) => {
    const isBest = i === fwdShow.length - 1;
    const tag = `${isBest ? '▲ ' : ''}Model ${fmtSigned(f.dkq, 1)}pp`;
    out.push(drawCard(fwdXs[i], 516, f.m, 186, 96, 1.0, tag, `Model ${f.kq.toFixed(1)}% · n=${f.emp ? f.emp.n.toLocaleString() : 0}`, false, f.slot, 1));
  });

  // LARGE INTERACTIVE CENTER FOCUSED CARD — click any of the 12 holes directly to toggle!
  {
    const nw = 290, nh = 156;
    const x0 = cx - nw / 2, y0 = cy - nh / 2;
    const empStr = curEmp ? `${curEmp.wp.toFixed(1)}%` : '—';
    const ciStr = (curEmp && state.showCI) ? ` ±${((curEmp.hi - curEmp.lo) / 2).toFixed(1)}` : '';
    const col = winColor(curEmp ? curEmp.wp : curKq, 40, 92);

    out.push(`<g class="focus-center">`);
    out.push(`<rect x="${(x0-6).toFixed(1)}" y="${(y0-6).toFixed(1)}" width="${nw+12}" height="${nh+12}" rx="16" fill="var(--c-all)" opacity="0.13"/>`);
    out.push(`<rect x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${nw}" height="${nh}" rx="12" fill="var(--surface)" stroke="var(--c-all)" stroke-width="3"/>`);

    // Large clickable 12-hole Twilight hive on the left half of center card
    // Color-code open holes by relative next-fill quality: green ▲ preferred, amber neutral, red ▼ dispreferred!
    const hw = 128, hh = 138;
    const hx0 = x0 + 12, hy0 = y0 + (nh - hh) / 2;
    const fwdMinD = fwd.length ? fwd[0].dkq : 0;
    const fwdMaxD = fwd.length ? fwd[fwd.length - 1].dkq : 0;
    const fwdMap = {};
    fwd.forEach(f => { fwdMap[f.slot] = f.dkq; });
    let fPart = '', oPart = '';
    for (const sl of SLOTS) {
      const filled = Boolean(m & (1 << sl.slot));
      const sx = hx0 + 18 + (sl.x - 90) / (226 - 90) * (hw - 36);
      const sy = hy0 + 18 + (452 - sl.y) / (452 - 188) * (hh - 36);
      if (filled) {
        fPart += `<g class="focus-hole" data-fslot="${sl.slot}">
          <circle class="fh-ring" cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="8.2" fill="var(--berry)" stroke="var(--berry-stroke)" stroke-width="1.3" opacity="0.82"/>
        </g>`;
      } else {
        const d = fwdMap[sl.slot] ?? 0;
        const t = fwdMaxD > fwdMinD ? (d - fwdMinD) / (fwdMaxD - fwdMinD) : 0.5;
        let sc = 'var(--open-stroke)', gl = 'var(--open-glow)', glOp = 0.85, arrow = '';
        if (fwd.length === 1 || t >= 0.67) { sc = 'var(--good)'; gl = 'var(--good)'; glOp = 0.28; arrow = '▲'; }
        else if (fwd.length >= 2 && t <= 0.33) { sc = 'var(--bad)'; gl = 'var(--bad)'; glOp = 0.28; arrow = '▼'; }
        oPart += `<g class="focus-hole" data-fslot="${sl.slot}">
          <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="13.5" fill="${gl}" opacity="${glOp}"/>
          <circle class="fh-ring" cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="10.2" fill="var(--open-fill)" stroke="${sc}" stroke-width="2.2"/>
          ${arrow ? `<text x="${sx.toFixed(1)}" y="${(sy + 3.6).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="900" fill="${sc}" pointer-events="none">${arrow}</text>` : ''}
        </g>`;
      }
    }
    out.push(fPart, oPart);

    // Stats column on right half of center card
    const tx = hx0 + hw + 10;
    out.push(`<text x="${tx}" y="${y0 + 30}" font-size="11.5" font-weight="700" fill="var(--c-all)">CLICK HOLES TO TOGGLE</text>`);
    out.push(`<text x="${tx}" y="${y0 + 50}" font-size="13" font-weight="700" fill="var(--ink)">${k}/12 (${12 - k} open)</text>`);
    out.push(`<text x="${tx}" y="${y0 + 80}" font-size="20" font-weight="800" fill="${col.fg}">${state.estMode === 'eb' ? 'Smoothed ' : 'Emp '}${empStr}<tspan font-size="11.5" font-weight="600">${ciStr}</tspan></text>`);
    out.push(`<text x="${tx}" y="${y0 + 102}" font-size="12" font-weight="700" fill="var(--c-hard)">Model ${curKq.toFixed(1)}%</text>`);
    out.push(`<text x="${tx}" y="${y0 + 122}" font-size="11" fill="var(--ink2)">Adj ${adjCount(m).toFixed(2)} · n=${curEmp ? curEmp.n.toLocaleString() : 0}</text>`);
    out.push(`<text x="${tx}" y="${y0 + 141}" font-size="10" fill="var(--mut)">${DATA.counterfactual.situations[sitKey].label}</text>`);
    out.push(`</g>`);
  }

  out.push('</svg>');
  const el = document.getElementById('neighborhood-graph');
  el.innerHTML = out.join('');

  // Interactive holes right inside the center focused hive!
  el.querySelectorAll('.focus-hole').forEach(fh => {
    const sIdx = Number(fh.dataset.fslot);
    const nextM = m ^ (1 << sIdx);
    const filled = Boolean(m & (1 << sIdx));
    fh.addEventListener('click', ev => {
      ev.stopPropagation();
      focusMask(nextM);
    });
    fh.addEventListener('mousemove', ev => {
      // Highlight matching neighbor card & edge if visible in local context!
      el.querySelectorAll('.graph-node').forEach(n => n.classList.toggle('neighbor-hl', Number(n.dataset.nm) === nextM));
      const dKq = kquityWP(nextM, sitKey) - curKq;
      const ne = empStats(nextM);
      showTip(ev, `
        <div style="display:flex;align-items:center;gap:10px;">
          <div>${miniHiveSVG(nextM, 42, 44, 2.6, null, sIdx, filled ? -1 : 1)}</div>
          <div>
            <div class="tt-title">${filled ? 'Click to empty hole' : 'Click to fill hole'}</div>
            <div class="tt-row"><span class="tt-k">KQuity ΔWP</span><b>${fmtSigned(dKq, 2)} pp</b></div>
            <div class="tt-row"><span class="tt-k">New Emp Win%</span><b>${ne ? `${ne.wp.toFixed(1)}% (n=${ne.n.toLocaleString()})` : '—'}</b></div>
            <div class="tt-row"><span class="tt-k">Hole weight</span><span>${WEIGHTS[sIdx].toFixed(2)}×</span></div>
          </div>
        </div>
      `);
    });
    fh.addEventListener('mouseleave', () => {
      el.querySelectorAll('.graph-node.neighbor-hl').forEach(n => n.classList.remove('neighbor-hl'));
      hideTip();
    });
  });

  el.querySelectorAll('.graph-node').forEach(g => {
    const nm = Number(g.dataset.nm);
    g.addEventListener('click', () => focusMask(nm));
    g.addEventListener('mousemove', ev => {
      const e = empStats(nm);
      const nk = popcount(nm);
      const nKq = kquityWP(nm, sitKey);
      showTip(ev, `
        <div style="display:flex;align-items:center;gap:10px;">
          <div>${miniHiveSVG(nm, 44, 46, 2.7)}</div>
          <div>
            <div class="tt-title">${nk}/12 (${12 - nk} open)</div>
            <div class="tt-row"><span class="tt-k">Emp Win%</span><b>${e ? `${e.wp.toFixed(1)}% [${e.lo.toFixed(1)}, ${e.hi.toFixed(1)}]` : '—'}</b></div>
            <div class="tt-row"><span class="tt-k">KQuity</span><b>${nKq.toFixed(1)}% (${fmtSigned(nKq - curKq, 1)}pp)</b></div>
            <div class="tt-row"><span class="tt-k">n</span><span>${e ? e.n.toLocaleString() : '0'}</span></div>
          </div>
        </div>
      `);
    });
    g.addEventListener('mouseleave', hideTip);
  });
}

// --- Section 3: Interactive 12-Hole Hive & Details ---
function renderInteractiveHive() {
  const W = 290, H = 290;
  const sx = x => 52 + (x - 90) / (226 - 90) * 186;
  const sy = y => 38 + (452 - y) / (452 - 188) * 215;
  const curKq = kquityWP(state.mask);
  const k = popcount(state.mask);
  document.getElementById('hive-badge').textContent = `${k}/12 filled`;

  let out = [`<svg viewBox="0 0 ${W} ${H}">
    <defs>
      <filter id="open-glow-f" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="4.5" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>`];

  // Draw filled purple berries first, then enlarged glowing open holes on top!
  const filledSvg = [], openSvg = [];
  SLOTS.forEach(s => {
    const cx = sx(s.x), cy = sy(s.y);
    const filled = Boolean(state.mask & (1 << s.slot));
    const toggled = state.mask ^ (1 << s.slot);
    const delta = kquityWP(toggled) - curKq;

    if (filled) {
      const r = 19.5;
      filledSvg.push(`<g class="hive-hole" data-slot="${s.slot}">`);
      filledSvg.push(`<circle class="hole-ring" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="var(--berry)" stroke="var(--berry-stroke)" stroke-width="1.8" opacity="0.82"/>`);
      filledSvg.push(`<text x="${cx.toFixed(1)}" y="${(cy - 1).toFixed(1)}" class="hole-delta" style="font-size:10px;" fill="rgba(255,255,255,0.92)">${fmtSigned(delta, 1)}pp</text>`);
      filledSvg.push(`<text x="${cx.toFixed(1)}" y="${(cy + 10).toFixed(1)}" class="hole-wt" fill="rgba(255,255,255,0.72)">${s.weight.toFixed(2)}×</text>`);
      filledSvg.push(`</g>`);
    } else {
      const r = 24.5;
      openSvg.push(`<g class="hive-hole" data-slot="${s.slot}">`);
      openSvg.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r + 5).toFixed(1)}" fill="var(--open-glow)" filter="url(#open-glow-f)"/>`);
      openSvg.push(`<circle class="hole-ring" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="2.6"/>`);
      openSvg.push(`<text x="${cx.toFixed(1)}" y="${(cy - 1).toFixed(1)}" class="hole-delta" style="font-size:11.5px;" fill="var(--good)">${fmtSigned(delta, 1)}pp</text>`);
      openSvg.push(`<text x="${cx.toFixed(1)}" y="${(cy + 11).toFixed(1)}" class="hole-wt" fill="var(--ink2)">${s.weight.toFixed(2)}×</text>`);
      openSvg.push(`</g>`);
    }
  });
  out.push(filledSvg.join(''), openSvg.join(''));
  out.push('</svg>');

  const el = document.getElementById('interactive-hive');
  el.innerHTML = out.join('');
  el.querySelectorAll('.hive-hole').forEach(g => {
    const sIdx = Number(g.dataset.slot);
    g.addEventListener('click', () => focusMask(state.mask ^ (1 << sIdx)));
  });
}

function renderExplorerDetails() {
  const k = popcount(state.mask);
  const adj = adjCount(state.mask);
  const emp = empStats(state.mask);
  const sitKey = getSitKey();
  const sitObj = DATA.counterfactual.situations[sitKey];
  const kq = kquityWP(state.mask, sitKey);

  let empMain = '—', empSub = 'Never observed in this cohort', confWarn = '';
  if (emp) {
    const tr = sampleTrust(emp.n);
    const halfCi = ((emp.hi - emp.lo) / 2).toFixed(1);
    empMain = `${emp.wp.toFixed(1)}%`;
    empSub = `95% CI [${emp.lo.toFixed(1)}, ${emp.hi.toFixed(1)}] · n=${emp.n.toLocaleString()}`;
    if (tr === 'low') {
      confWarn = `<div class="conf-banner">⚠ <b>Very small sample (n=${emp.n}, ±${halfCi}%)</b> — high uncertainty; switch to <b>Model-smoothed</b> or lean on KQuity.</div>`;
    } else if (tr === 'med') {
      confWarn = `<div class="conf-banner" style="opacity:0.85;">~ Modest sample (n=${emp.n}, ±${halfCi}% CI) — directional estimate.</div>`;
    }
  } else {
    confWarn = `<div class="conf-banner">⚠ <b>Unobserved state (n=0)</b> — rely on KQuity estimate.</div>`;
  }

  document.getElementById('readout-cards').innerHTML = `
    <div class="metric-card">
      <div class="mk">${state.estMode === 'eb' ? 'Model-smoothed Win%' : 'Empirical Win%'}${emp ? confBadgeHTML(emp.n) : ''}</div>
      <div class="mv${emp && sampleTrust(emp.n) === 'low' ? ' low-n-val' : ''}" style="color:var(--c-all)">${empMain}</div>
      <div class="ms">${empSub}</div>
      ${confWarn}
    </div>
    <div class="metric-card">
      <div class="mk">KQuity Win% (situation)</div>
      <div class="mv" style="color:var(--c-hard)">${kq.toFixed(1)}%</div>
      <div class="ms">${sitObj.label}</div>
    </div>
    <div class="metric-card">
      <div class="mk">Difficulty-adjusted berries</div>
      <div class="mv">${adj.toFixed(2)}</div>
      <div class="ms">Raw ${k}/12 (${fmtSigned(adj - k, 2)} vs avg)</div>
    </div>
  `;
  document.getElementById('sit-desc').textContent =
    `Model counterfactual average over ${sitObj.n_base.toLocaleString()} symmetry-paired Twilight states (${sitObj.label}).`;

  const tbody = document.querySelector('#next-hole-table tbody');
  const openSlots = SLOTS.filter(s => !(state.mask & (1 << s.slot)));
  if (!openSlots.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--mut);padding:12px;">All 12 holes filled — Economic Victory!</td></tr>';
    return;
  }
  const rows = openSlots.map(s => {
    const nm = state.mask | (1 << s.slot);
    const nKq = kquityWP(nm, sitKey);
    return { s, nm, nKq, dkq: nKq - kq, ne: empStats(nm) };
  }).sort((a, b) => b.dkq - a.dkq);

  tbody.innerHTML = rows.map(r => `
    <tr data-next="${r.nm}">
      <td>${singleHoleIcon(r.s.slot, 34, 36)}</td>
      <td>${r.s.weight.toFixed(2)}×</td>
      <td class="${r.dkq >= 0 ? 'pos' : 'neg'}">${fmtSigned(r.dkq, 2)} pp</td>
      <td>${r.nKq.toFixed(1)}%</td>
      <td>${r.ne ? `${r.ne.wp.toFixed(1)}% [${r.ne.lo.toFixed(0)}–${r.ne.hi.toFixed(0)}]` : '—'}</td>
      <td>${r.ne ? r.ne.n.toLocaleString() : '0'}</td>
    </tr>
  `).join('');
  tbody.querySelectorAll('tr').forEach(tr => tr.addEventListener('click', () => focusMask(Number(tr.dataset.next))));
}

// --- Section 4: Good/Bad Forest Plot & Nested Combos ---
function renderHoleForestPlot() {
  const impacts = curCohort().hole_impacts;
  const W = 760, H = 330;
  const ml = 38, mr = 46, mt = 14, mb = 28;
  const pw = W - ml - mr, ph = H - mt - mb;
  const xPos = v => ml + ((Math.max(-22, Math.min(22, v)) + 22) / 44) * pw;
  const yPos = i => mt + (i + 0.5) * (ph / impacts.length);

  let out = [`<svg viewBox="0 0 ${W} ${H}">`];
  for (const xt of [-20, -10, 0, 10, 20]) {
    const x = xPos(xt);
    out.push(`<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${mt}" y2="${H - mb}" class="${xt === 0 ? 'axis' : 'gridline'}"/>`);
    out.push(`<text x="${x.toFixed(1)}" y="${H - mb + 15}" text-anchor="middle" class="tick">${xt > 0 ? '+' + xt : xt}</text>`);
  }
  out.push(`<text x="${ml + pw / 2}" y="${H - 2}" text-anchor="middle" class="axis-title">Win% effect when hole is LEFT EMPTY (pp, 95% CI)</text>`);

  impacts.forEach((h, i) => {
    const y = yPos(i);
    const col = h.mean_empty_effect_pp < 0 ? 'var(--bad)' : 'var(--good)';
    const xm = xPos(h.mean_empty_effect_pp);
    const x1 = xPos(h.ci_lo), x2 = xPos(h.ci_hi);
    // Visual Twilight hive locator on the left — glowing open target hole on purple hive, no text label!
    const hx0 = 5, hy0 = y - 11;
    let bg = '', fg = '';
    for (const sl of SLOTS) {
      const sx = hx0 + 3 + (sl.x - 90) / (226 - 90) * 18;
      const sy = hy0 + 2 + (452 - sl.y) / (452 - 188) * 18;
      if (sl.slot === h.slot) {
        fg += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="4.5" fill="var(--open-glow)"/>`;
        fg += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="2.9" fill="var(--open-fill)" stroke="var(--open-stroke)" stroke-width="1.2"/>`;
      } else {
        bg += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="1.4" fill="var(--berry)" opacity="0.5"/>`;
      }
    }
    out.push(bg, fg);
    out.push(`<line x1="${xPos(0).toFixed(1)}" x2="${xm.toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${col}" stroke-width="4" opacity="0.28"/>`);
    if (state.showCI) {
      out.push(`<line x1="${x1.toFixed(1)}" x2="${x2.toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${col}" stroke-width="2"/>`);
      out.push(`<line x1="${x1.toFixed(1)}" x2="${x1.toFixed(1)}" y1="${(y-3.5).toFixed(1)}" y2="${(y+3.5).toFixed(1)}" stroke="${col}" stroke-width="1.5"/>`);
      out.push(`<line x1="${x2.toFixed(1)}" x2="${x2.toFixed(1)}" y1="${(y-3.5).toFixed(1)}" y2="${(y+3.5).toFixed(1)}" stroke="${col}" stroke-width="1.5"/>`);
    }
    out.push(`<circle cx="${xm.toFixed(1)}" cy="${y.toFixed(1)}" r="3.6" fill="${col}"/>`);
    out.push(`<text x="${W - mr + 4}" y="${(y + 3.5).toFixed(1)}" class="tick" fill="${col}" style="font-weight:700">${fmtSigned(h.mean_empty_effect_pp, 1)}</text>`);
  });

  out.push('</svg>');
  document.getElementById('hole-forest-svg').innerHTML = out.join('');
}

function renderComboTable() {
  const coh = curCohort();
  const table = document.getElementById('combo-table');
  const thead = table.querySelector('thead');
  const tbody = table.querySelector('tbody');
  const subEl = document.getElementById('combo-sub');
  const sortBtns = document.getElementById('combo-sort-btns');
  const treeBtns = document.getElementById('tree-ctrl-btns');

  if (state.comboView === 'tree') {
    sortBtns.style.display = 'none';
    treeBtns.style.display = 'flex';
    subEl.innerHTML = 'Ranked from <b>hardest single open hole</b> to easiest (11 berries). Click <code>▸</code> to branch into <b>2-hole</b> (10 berries) and <b>3-hole</b> (9 berries) combos grouped under their hardest open hole. Click any row to focus it in the graph.';
    thead.innerHTML = `<tr>
      <th class="left">Open holes (hardest → nested)</th>
      <th class="left" style="width:180px;">Win% &amp; 95% Wilson CI</th>
      <th>Win%</th>
      <th>Δ vs parent</th>
      <th>Adj</th>
      <th>n</th>
    </tr>`;

    // Order all 12 holes from hardest (highest difficulty weight) to easiest
    const holeRankOrder = SLOTS.slice().sort((a, b) => b.weight - a.weight).map(s => s.slot);
    const rankOf = {};
    holeRankOrder.forEach((s, i) => { rankOf[s] = i; });

    const htmlRows = [];
    for (const s1 of holeRankOrder) {
      const m1 = 4095 ^ (1 << s1);
      const e1 = empStats(m1);
      if (!e1 || !passesTypicality(m1)) continue;

      // Find all 2-hole children (s1, s2) where s1 is the HARDEST open hole (rankOf[s2] > rankOf[s1])
      const children2 = [];
      for (const s2 of holeRankOrder) {
        if (rankOf[s2] <= rankOf[s1]) continue;
        const m2 = m1 ^ (1 << s2);
        if (passesTypicality(m2)) {
          children2.push({ s2, m2, e2: empStats(m2), adj: adjCount(m2) });
        }
      }
      children2.sort((a, b) => a.e2.wp - b.e2.wp);

      const isExp1 = state.expandedL1.has(s1);
      const col1 = winColor(e1.wp, 42, 92);
      const sel1 = m1 === state.mask ? ' selected-row' : '';
      const chev1 = children2.length
        ? `<span class="tree-chev" data-toggle-l1="${s1}">${isExp1 ? '▾' : '▸'}</span>`
        : `<span class="tree-chev" style="opacity:0.25;">·</span>`;

      const low1 = sampleTrust(e1.n) === 'low';
      htmlRows.push(`
        <tr class="tree-row-l1${sel1}${low1 ? ' low-n-row' : ''}" data-mask="${m1}" style="background:${col1.bg};">
          <td class="left"><div class="tree-cell-flex">
            ${chev1}
            ${miniHiveSVG(m1, 54, 56, 3.2, null, s1, WEIGHTS[s1] >= 1.05 ? -1 : (WEIGHTS[s1] <= 0.75 ? 1 : 0))}
            <span class="tree-branch-tag">1 open · ${WEIGHTS[s1].toFixed(2)}×${children2.length ? ` · ${children2.length} pairs` : ''}</span>
          </div></td>
          <td class="left">${ciBarSVG(e1.wp, e1.lo, e1.hi, 38, 95, col1.fg, e1.n)}</td>
          <td class="${low1 ? 'low-n-val' : ''}"><b>${e1.wp.toFixed(1)}%</b></td>
          <td style="color:var(--mut);">—</td>
          <td>${adjCount(m1).toFixed(2)}</td>
          <td>${e1.n.toLocaleString()}${confBadgeHTML(e1.n)}</td>
        </tr>`);

      if (isExp1) {
        const med2 = children2.length ? children2[Math.floor(children2.length / 2)].e2.wp : e1.wp;
        for (const ch2 of children2.slice(0, 8)) {
          const { s2, m2, e2 } = ch2;
          // Find 3-hole children (s1, s2, s3) where rankOf[s3] > rankOf[s2]
          const children3 = [];
          for (const s3 of holeRankOrder) {
            if (rankOf[s3] <= rankOf[s2]) continue;
            const m3 = m2 ^ (1 << s3);
            if (passesTypicality(m3)) {
              children3.push({ s3, m3, e3: empStats(m3), adj: adjCount(m3) });
            }
          }
          children3.sort((a, b) => a.e3.wp - b.e3.wp);

          const key2 = `${s1},${s2}`;
          const isExp2 = state.expandedL2.has(key2);
          const col2 = winColor(e2.wp, 42, 92);
          const sel2 = m2 === state.mask ? ' selected-row' : '';
          const d2 = e2.wp - e1.wp;
          const dir2 = e2.wp <= med2 - 2 ? -1 : (e2.wp >= med2 + 2 ? 1 : 0);
          const chev2 = children3.length
            ? `<span class="tree-chev" data-toggle-l2="${key2}">${isExp2 ? '▾' : '▸'}</span>`
            : `<span class="tree-chev" style="opacity:0.25;">·</span>`;

          const low2 = sampleTrust(e2.n) === 'low';
          htmlRows.push(`
            <tr class="tree-row-l2${sel2}${low2 ? ' low-n-row' : ''}" data-mask="${m2}" style="background:${col2.bg};">
              <td class="left"><div class="tree-cell-flex">
                ${chev2}
                ${miniHiveSVG(m2, 50, 52, 3.0, new Set([s1]), s2, dir2)}
                <span class="tree-branch-tag">2 open${children3.length ? ` · ${children3.length} triples` : ''}</span>
              </div></td>
              <td class="left">${ciBarSVG(e2.wp, e2.lo, e2.hi, 38, 95, col2.fg, e2.n)}</td>
              <td class="${low2 ? 'low-n-val' : ''}"><b>${e2.wp.toFixed(1)}%</b></td>
              <td class="${d2 < 0 ? 'neg' : 'pos'}">${fmtSigned(d2, 1)} pp</td>
              <td>${ch2.adj.toFixed(2)}</td>
              <td>${e2.n.toLocaleString()}${confBadgeHTML(e2.n)}</td>
            </tr>`);

          if (isExp2) {
            const med3 = children3.length ? children3[Math.floor(children3.length / 2)].e3.wp : e2.wp;
            for (const ch3 of children3.slice(0, 6)) {
              const { s3, m3, e3 } = ch3;
              const col3 = winColor(e3.wp, 42, 92);
              const sel3 = m3 === state.mask ? ' selected-row' : '';
              const d3 = e3.wp - e2.wp;
              const dir3 = e3.wp <= med3 - 2 ? -1 : (e3.wp >= med3 + 2 ? 1 : 0);
              const low3 = sampleTrust(e3.n) === 'low';
              htmlRows.push(`
                <tr class="tree-row-l3${sel3}${low3 ? ' low-n-row' : ''}" data-mask="${m3}" style="background:${col3.bg};">
                  <td class="left"><div class="tree-cell-flex">
                    <span class="tree-chev" style="opacity:0.2;">·</span>
                    ${miniHiveSVG(m3, 46, 48, 2.8, new Set([s1, s2]), s3, dir3)}
                    <span class="tree-branch-tag">3 open</span>
                  </div></td>
                  <td class="left">${ciBarSVG(e3.wp, e3.lo, e3.hi, 38, 95, col3.fg, e3.n)}</td>
                  <td class="${low3 ? 'low-n-val' : ''}"><b>${e3.wp.toFixed(1)}%</b></td>
                  <td class="${d3 < 0 ? 'neg' : 'pos'}">${fmtSigned(d3, 1)} pp</td>
                  <td>${ch3.adj.toFixed(2)}</td>
                  <td>${e3.n.toLocaleString()}${confBadgeHTML(e3.n)}</td>
                </tr>`);
            }
          }
        }
      }
    }

    tbody.innerHTML = htmlRows.length
      ? htmlRows.join('')
      : `<tr><td colspan="6" style="text-align:center;color:var(--mut);padding:14px;">Lower the Min typicality slider above to see rarer branches.</td></tr>`;

    tbody.querySelectorAll('[data-toggle-l1]').forEach(el => {
      el.addEventListener('click', ev => {
        ev.stopPropagation();
        const s1 = Number(el.dataset.toggleL1);
        if (state.expandedL1.has(s1)) state.expandedL1.delete(s1);
        else state.expandedL1.add(s1);
        renderComboTable();
      });
    });
    tbody.querySelectorAll('[data-toggle-l2]').forEach(el => {
      el.addEventListener('click', ev => {
        ev.stopPropagation();
        const key = el.dataset.toggleL2;
        if (state.expandedL2.has(key)) state.expandedL2.delete(key);
        else state.expandedL2.add(key);
        renderComboTable();
      });
    });
    tbody.querySelectorAll('tr[data-mask]').forEach(tr => {
      tr.addEventListener('click', () => {
        focusMask(Number(tr.dataset.mask));
        document.getElementById('neighborhood-graph').scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
    });
    return;
  }

  // Flat pairs / triples ranking (no synergy noise; uses empStats so Raw/Model-smoothed applies!)
  sortBtns.style.display = 'flex';
  treeBtns.style.display = 'none';
  subEl.innerHTML = 'Ranked open-hole combinations filtered by the <code>Min typicality</code> slider. Hole effects are additive (split-half win% r ≈ 0.84; pairwise synergy is noise). Click any row to focus it in the hive &amp; graph.';
  thead.innerHTML = `<tr>
    <th>Open holes</th>
    <th class="left" style="width:180px;">Win% &amp; 95% Wilson CI</th>
    <th>Win%</th>
    <th>Model (sit.)</th>
    <th>Adj</th>
    <th>n</th>
  </tr>`;

  const sitKey = getSitKey();
  const src = state.comboView === 'pairs' ? coh.pairs_10 : coh.triples_9;
  const filtered = src
    .filter(c => passesTypicality(c.mask))
    .map(c => ({ mask: c.mask, e: empStats(c.mask), kq: kquityWP(c.mask, sitKey), adj: adjCount(c.mask) }))
    .filter(r => r.e);
  if (state.comboSort === 'worst') filtered.sort((a, b) => a.e.wp - b.e.wp);
  else if (state.comboSort === 'best') filtered.sort((a, b) => b.e.wp - a.e.wp);
  else filtered.sort((a, b) => b.e.n - a.e.n);

  const shown = filtered.slice(0, 15);
  if (!shown.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--mut);padding:14px;">No combos meet typicality ≥ ${state.minTyp}%. Lower the Min typicality slider above.</td></tr>`;
    return;
  }

  tbody.innerHTML = shown.map(r => {
    const col = winColor(r.e.wp, 42, 88);
    const low = sampleTrust(r.e.n) === 'low';
    const cls = `${r.mask === state.mask ? 'selected-row ' : ''}${low ? 'low-n-row' : ''}`.trim();
    return `
      <tr data-mask="${r.mask}" style="background:${col.bg};"${cls ? ` class="${cls}"` : ''}>
        <td>${miniHiveSVG(r.mask, 44, 46, 2.7)}</td>
        <td class="left">${ciBarSVG(r.e.wp, r.e.lo, r.e.hi, 38, 92, col.fg, r.e.n)}</td>
        <td class="${low ? 'low-n-val' : ''}"><b>${r.e.wp.toFixed(1)}%</b></td>
        <td>${r.kq.toFixed(1)}%</td>
        <td>${r.adj.toFixed(2)}</td>
        <td>${r.e.n.toLocaleString()}${confBadgeHTML(r.e.n)}</td>
      </tr>`;
  }).join('');

  tbody.querySelectorAll('tr').forEach(tr => {
    tr.addEventListener('click', () => {
      focusMask(Number(tr.dataset.mask));
      document.getElementById('neighborhood-graph').scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  });
}

// --- Section 5: Common Empty-Hole Clusters Table ---
function renderClusterTable() {
  const k = Number(state.clusterK);
  const sitKey = getSitKey();
  // Pull from ALL observed masks at this k matching state.minN!
  let rows = [];
  let totalAtK = 0;
  for (const [mStr, raw] of Object.entries(curCohort().masks)) {
    const m = Number(mStr);
    if (popcount(m) !== k) continue;
    totalAtK += raw[0];
    if (!passesTypicality(m)) continue;
    const e = empStats(m);
    const empties = [];
    for (let s = 0; s < 12; s++) if (!(m & (1 << s))) empties.push(s);
    rows.push({
      mask: m, empties, adj: adjCount(m),
      n: raw[0], wp: e.wp, lo: e.lo, hi: e.hi,
      kq: kquityWP(m, sitKey),
    });
  }
  if (state.clusterSort === 'win') rows.sort((a, b) => b.wp - a.wp);
  else rows.sort((a, b) => b.n - a.n);

  const shown = rows.slice(0, 18);
  const tbody = document.querySelector('#cluster-table tbody');
  if (!shown.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--mut);padding:14px;">No ${k}-berry states have typicality ≥ ${state.minTyp}%. Lower the Min typicality slider above.</td></tr>`;
    return;
  }

  tbody.innerHTML = shown.map(r => {
    const col = winColor(r.wp, 40, 92);
    const freq = totalAtK > 0 ? (r.n / totalAtK * 100) : 0;
    const low = sampleTrust(r.n) === 'low';
    const cls = `${r.mask === state.mask ? 'selected-row ' : ''}${low ? 'low-n-row' : ''}`.trim();
    return `
      <tr data-mask="${r.mask}" style="background:${col.bg};"${cls ? ` class="${cls}"` : ''}>
        <td>${miniHiveSVG(r.mask, 44, 46, 2.7)}</td>
        <td>${r.adj.toFixed(2)}</td>
        <td class="left">${ciBarSVG(r.wp, r.lo, r.hi, 35, 95, col.fg, r.n)}</td>
        <td class="${low ? 'low-n-val' : ''}"><b>${r.wp.toFixed(1)}%</b></td>
        <td>${r.kq.toFixed(1)}%</td>
        <td>${freq.toFixed(1)}%</td>
        <td>${r.n.toLocaleString()}${confBadgeHTML(r.n)}</td>
      </tr>`;
  }).join('');

  tbody.querySelectorAll('tr').forEach(tr => {
    tr.addEventListener('click', () => {
      focusMask(Number(tr.dataset.mask));
      document.getElementById('neighborhood-graph').scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  });
}

function wireControls() {
  const modelStar = document.getElementById('model-star');
  if (modelStar) {
    modelStar.addEventListener('mousemove', ev => {
      showTip(ev, `<div class="tt-title">KQuity's preferred model: CatBoost-60</div><div>60-feature CatBoost (5-fold held-out <code>catboost_nl90_cv</code> for marginal ΔWP; full <code>catboost_nl90</code> for situation counterfactuals). Click to jump to footnote.</div>`);
    });
    modelStar.addEventListener('mouseleave', hideTip);
  }

  document.querySelectorAll('#cohort-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.cohort = b.dataset.cohort;
      document.querySelectorAll('#cohort-btns button').forEach(x => x.classList.toggle('active', x === b));
      renderSummaryTiles();
      renderMarginalChart();
      renderHoleForestPlot();
      updateAll();
    });
  });

  const typSliders = document.querySelectorAll('.typ-slider');
  const typLabels = document.querySelectorAll('.typ-label');
  typSliders.forEach(sl => {
    sl.addEventListener('input', () => {
      state.minTyp = MIN_TYP_STEPS[Number(sl.value)];
      const txt = state.minTyp > 0 ? `≥ ${state.minTyp}%` : 'All';
      typSliders.forEach(other => { other.value = sl.value; });
      typLabels.forEach(l => { l.textContent = txt; });
      updateAll();
    });
  });

  document.querySelectorAll('#est-mode-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.estMode = b.dataset.est;
      document.querySelectorAll('#est-mode-btns button').forEach(x => x.classList.toggle('active', x === b));
      updateAll();
    });
  });

  document.getElementById('toggle-ci').addEventListener('change', ev => {
    state.showCI = ev.target.checked;
    renderMarginalChart();
    renderHoleForestPlot();
    updateAll();
  });

  document.getElementById('toggle-berry12').addEventListener('change', ev => {
    state.include12 = ev.target.checked;
    renderMarginalChart();
  });

  document.getElementById('toggle-qq-fuzz').addEventListener('change', ev => {
    state.qqFuzz = ev.target.checked;
    renderQQChart();
  });

  document.getElementById('btn-back').addEventListener('click', () => {
    if (!state.history.length) return;
    const prev = state.history.pop();
    focusMask(prev, false);
  });
  const mEmpty = arr => { let m = 4095; arr.forEach(s => { m ^= (1 << s); }); return m; };
  document.getElementById('btn-focus-empty').addEventListener('click', () => focusMask(0));
  document.getElementById('btn-focus-10common').addEventListener('click', () => focusMask(mEmpty([0, 3])));
  document.getElementById('btn-focus-9stall').addEventListener('click', () => focusMask(mEmpty([0, 3, 4])));
  document.getElementById('btn-focus-10bad').addEventListener('click', () => focusMask(mEmpty([0, 5])));
  document.getElementById('btn-focus-10good').addEventListener('click', () => focusMask(mEmpty([7, 8])));

  document.getElementById('btn-fill-all').addEventListener('click', () => focusMask(4095));
  document.getElementById('btn-clear-all').addEventListener('click', () => focusMask(0));
  document.getElementById('btn-hardest').addEventListener('click', () => {
    const ne = 12 - popcount(state.mask);
    if (ne === 0 || ne === 12) return;
    const byH = SLOTS.slice().sort((a, b) => b.weight - a.weight).slice(0, ne);
    focusMask(mEmpty(byH.map(s => s.slot)));
  });
  document.getElementById('btn-easiest').addEventListener('click', () => {
    const ne = 12 - popcount(state.mask);
    if (ne === 0 || ne === 12) return;
    const byE = SLOTS.slice().sort((a, b) => a.weight - b.weight).slice(0, ne);
    focusMask(mEmpty(byE.map(s => s.slot)));
  });

  document.querySelectorAll('#sit-mode-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.sitMode = b.dataset.mode;
      document.querySelectorAll('#sit-mode-btns button').forEach(x => x.classList.toggle('active', x === b));
      document.getElementById('custom-sit-rows').style.display = state.sitMode === 'custom' ? 'block' : 'none';
      updateAll();
    });
  });
  document.querySelectorAll('#opp-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.opp = b.dataset.opp;
      document.querySelectorAll('#opp-btns button').forEach(x => x.classList.toggle('active', x === b));
      updateAll();
    });
  });
  document.querySelectorAll('#mil-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.mil = b.dataset.mil;
      document.querySelectorAll('#mil-btns button').forEach(x => x.classList.toggle('active', x === b));
      updateAll();
    });
  });

  document.querySelectorAll('#combo-view-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.comboView = b.dataset.cview;
      document.querySelectorAll('#combo-view-btns button').forEach(x => x.classList.toggle('active', x === b));
      renderComboTable();
    });
  });
  document.getElementById('btn-tree-expand-top').addEventListener('click', () => {
    const top3 = SLOTS.slice().sort((a, b) => b.weight - a.weight).slice(0, 3).map(s => s.slot);
    state.expandedL1 = new Set(top3);
    renderComboTable();
  });
  document.getElementById('btn-tree-collapse-all').addEventListener('click', () => {
    state.expandedL1.clear();
    state.expandedL2.clear();
    renderComboTable();
  });
  document.querySelectorAll('#combo-sort-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.comboSort = b.dataset.csort;
      document.querySelectorAll('#combo-sort-btns button').forEach(x => x.classList.toggle('active', x === b));
      renderComboTable();
    });
  });

  document.querySelectorAll('#cluster-k-tabs button').forEach(b => {
    b.addEventListener('click', () => {
      state.clusterK = b.dataset.k;
      document.querySelectorAll('#cluster-k-tabs button').forEach(x => x.classList.toggle('active', x === b));
      renderClusterTable();
    });
  });
  document.querySelectorAll('#cluster-sort-btns button').forEach(b => {
    b.addEventListener('click', () => {
      state.clusterSort = b.dataset.sort;
      document.querySelectorAll('#cluster-sort-btns button').forEach(x => x.classList.toggle('active', x === b));
      renderClusterTable();
    });
  });
}

function updateAll() {
  renderQQChart();
  renderCumChart();
  renderNeighborhoodGraph();
  renderInteractiveHive();
  renderExplorerDetails();
  renderComboTable();
  renderClusterTable();
}

renderSummaryTiles();
renderMarginalChart();
renderHoleForestPlot();
wireControls();
updateAll();
</script>
</body>
</html>
'''


def main():
    data = json.loads(DATA_JSON.read_text())
    html_out = HTML_TEMPLATE.replace('__DATA_JSON__', json.dumps(data, separators=(',', ':')))
    OUT_HTML.write_text(html_out)
    (HERE / 'index.html').write_text(html_out)
    print(f'Wrote {OUT_HTML} and index.html ({OUT_HTML.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
