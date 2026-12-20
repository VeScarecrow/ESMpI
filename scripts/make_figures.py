# -*- coding: utf-8 -*-
"""Draw the result figures from the tables and frozen resamples.

  test_scatter             measured vs predicted pI (held-out proteins)
  ablations                error by sequence order, pI range, source, length
  scale_gain               gain of the ESM correction over each pKa scale
  pka_bootstrap            sampling distribution of the nine fitted pKa values
  pI_by_source             held-out pI distribution per data source
  pI_by_length             held-out pI distribution per length class
  encoder_comparison       RMSE of the six ESM encoders
  pka_bootstrap_exchange   fit after swapping held-out proteins into training

The runtime figure is produced by ``scripts.benchmark_runtime``.  Everything
here is deterministic and fast: the bootstrap panels read the frozen
per-resample pKa values written by ``scripts.bootstrap_pka``, and the shuffled
bar reads the metrics written by ``scripts.evaluate_shuffle``.

Usage   python -m scripts.make_figures [main|si|all]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, FIGURES, TABLES  # noqa: E402
from gbms import PKA_IPC1  # noqa: E402

FROZEN = Path(__file__).resolve().parents[1] / "data" / "external" / "frozen_uncertainty"
SHUFFLE = DERIVED / "shuffle_control"
DPI = 350

# ---------------------------------------------------- figure style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_OURS = "#E06A6F"
C_CI = "#DBD7B0"
C_SVR = "#D9D9D9"
C_PT = "#6E97B3"
C_PT_ED = "#35556B"
C_BR_ED = "#9A5442"
C_GRAY = "#9A9A9A"
C_OUTLIER = "#E67E22"
DASH = (0, (3.0, 3.2))
LIM = (3, 11.5)
TICKS2 = np.arange(3, 12, 2)

DIMS9 = ["N_TER", "C_TER", "asp", "glu", "his", "lys", "cys", "tyr", "arg"]
TITLES9 = {"N_TER": "N-terminus", "C_TER": "C-terminus", "asp": "Asp",
           "glu": "Glu", "his": "His", "lys": "Lys", "cys": "Cys",
           "tyr": "Tyr", "arg": "Arg"}
FBINS = np.linspace(3, 14, 41)
IPC2_PKA = {"N_TER": 5.779, "C_TER": 6.065, "asp": 3.766, "glu": 4.497,
            "his": 5.492, "lys": 9.247, "cys": 7.890, "tyr": 11.491,
            "arg": 10.223}
IPC_PKA = dict(zip(DIMS9, PKA_IPC1))   # Kozlowski 2016 IPC protein scale
# GBMS pKa scale fitted on the training partition (the ESMpI baseline).
with open(DERIVED / "pka_gbms.json", encoding="utf-8") as _f:
    _gbms = json.load(_f)["pka"]
GBMS_PKA = {k: float(_gbms[k]) for k in DIMS9}


def yticks_in(ax, labelsize=10):
    ax.tick_params(axis="y", direction="in", length=3.4, labelsize=labelsize)


def load_pp():
    pp = pd.read_csv(TABLES / "per_protein_test.csv")
    meta = pd.read_csv(DERIVED / "dataset.csv")[["global_idx", "source", "length"]]
    return pp.merge(meta, on="global_idx", how="left")


def save(fig, stem, pad=0.02):
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=pad)


# The error-breakdown panel defines the border standard: 0.9 pt border against ~8 pt text.
# Everything else keeps the same border-to-font ratio.
LW_PER_PT = 0.9 / 8.0


def scale_borders(axes, base_fontsize):
    lw = round(LW_PER_PT * base_fontsize, 2)
    for ax in axes:
        for sp in ax.spines.values():
            sp.set_linewidth(lw)
        ax.tick_params(axis="both", which="both", width=lw)
    return lw


# -------------------------------------------------- measured vs predicted
def plot_test_scatter():
    pp = load_pp()
    y = pp.exp_pI.to_numpy(float)
    ours = pp.pI_ESM_GBMS.to_numpy(float)
    k, b = np.polyfit(y, ours, 1)
    out = np.abs(ours - y) > 0.5
    k_out, b_out = np.polyfit(y[out], ours[out], 1)
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.scatter(y[~out], ours[~out], s=15, facecolor=C_PT, edgecolor=C_PT_ED,
               linewidths=0.45, alpha=0.85)
    ax.scatter(y[out], ours[out], s=17, facecolor="none", edgecolor=C_BR_ED,
               linewidths=0.9)
    ax.plot(LIM, LIM, ls=DASH, color=C_GRAY, lw=1.1)
    xx = np.linspace(3.5, 11.0, 50)
    ax.plot(xx, k * xx + b, "-", color="black", lw=1.7, label="All")
    ax.plot(xx, k_out * xx + b_out, "-", color=C_OUTLIER, lw=1.7, label="Outlier")
    ax.set_xlim(LIM)
    ax.set_ylim(LIM)
    ax.set_xticks(TICKS2)
    ax.set_yticks(TICKS2)
    ax.set_xlabel("Expt pI")
    ax.set_ylabel("ESMpI pI")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)
    scale_borders([ax], 13)
    save(fig, FIGURES / "test_scatter")
    plt.close(fig)
    print(f"[figures] test scatter n={len(y)} outliers={int(out.sum())}")


# -------------------------------------------------- error breakdown
def plot_ablations():
    pp = load_pp()
    yte = pp.exp_pI.to_numpy(float)
    ours = pp.pI_ESM_GBMS.to_numpy(float)
    base = pp.pI_GBMS.to_numpy(float)
    src = pp.source.to_numpy()
    lens = pp.length.to_numpy(float)

    fig, axes = plt.subplots(2, 2, figsize=(3.46, 3.46), dpi=DPI)
    plt.subplots_adjust(left=0.205, right=0.985, bottom=0.155, top=0.90,
                        wspace=0.46, hspace=0.58)

    def grouped_bars(ax, groups, ylabel=False, legend=False, explicit=None):
        xx = np.arange(len(groups))
        w = 0.38
        rmse = lambda p, mk: float(np.sqrt(np.mean((p[mk] - yte[mk]) ** 2)))
        if explicit is None:
            vo = [rmse(ours, mk) for _, mk in groups]
            vf = [rmse(base, mk) for _, mk in groups]
        else:
            vf, vo = explicit
        ax.bar(xx + w / 2, vo, w, color=C_OURS, edgecolor="none",
               label="ESMpI", zorder=3)
        ax.bar(xx - w / 2, vf, w, facecolor="none", edgecolor="black",
               linewidth=0.9, label="GBMS", zorder=5)
        ax.set_xticks(xx)
        ax.set_xticklabels([n for n, _ in groups], fontsize=7.0, linespacing=1.25)
        ax.set_ylim(0, 1.5)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.tick_params(axis="x", labelsize=7.4, length=2.2)
        yticks_in(ax, 7.4)
        ax.tick_params(axis="y", length=2.2)
        if ylabel:
            ax.set_ylabel("RMSE", fontsize=8.2)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for name in ("left", "bottom"):
            sp = ax.spines[name]
            sp.set_color("black")
            sp.set_alpha(1)
            sp.set_linewidth(0.9)
            sp.set_zorder(10)
        ax.tick_params(axis="both", width=0.9, color="black")
        if legend:
            _hh, _ll = ax.get_legend_handles_labels()
            _o = [_ll.index("GBMS"), _ll.index("ESMpI")]
            ax.legend([_hh[i] for i in _o], [_ll[i] for i in _o],
                      loc="upper right", bbox_to_anchor=(1.01, 1.12),
                      frameon=False, fontsize=7.6, borderaxespad=0.0,
                      borderpad=0.25, labelspacing=0.32,
                      handletextpad=0.4, handlelength=1.0)

    # A: held-out proteins vs their own sequence-shuffled versions.  Shuffling leaves
    # the composition/terminal features unchanged, so the GBMS RMSE is identical
    # on both; the ESMpI bar is the mean RMSE over the shuffle replicates.
    _rmse = lambda p: float(np.sqrt(np.mean((p - yte) ** 2)))
    base_rmse, full_rmse = _rmse(base), _rmse(ours)
    sh = pd.read_csv(SHUFFLE / "sequence_shuffle_metrics.csv")
    shuf_rmse = float(sh.rmse.mean())
    grouped_bars(axes[0][0],
                 [("measured", None), ("shuffled", None)],
                 ylabel=True,
                 explicit=([base_rmse, base_rmse], [full_rmse, shuf_rmse]))
    grouped_bars(axes[1][0], [("pI < 7", yte < 7), ("pI ≥ 7", yte >= 7)],
                 ylabel=True)
    grouped_bars(axes[0][1], [("SWISS-\n2DPAGE", src == "SWISS-2DPAGE"),
                              ("PIP-DB", src == "PIP-DB")],
                 ylabel=False, legend=True)
    grouped_bars(axes[1][1], [("S", lens <= 200),
                              ("M", (lens > 200) & (lens <= 400)),
                              ("L", lens > 400)])
    # Place each panel letter directly above the y-axis label of that panel.
    # Panels without a y label (C, D) mirror the label offset of panel A so
    # the letters align at the same position relative to their axes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x_label = {}
    ax00_x0 = axes[0][0].get_position().x0
    for (r, c), lab in [((0, 0), "A"), ((0, 1), "C"), ((1, 0), "B"), ((1, 1), "D")]:
        ax = axes[r][c]
        text = ax.yaxis.label.get_text()
        if text.strip():
            bb = ax.yaxis.label.get_window_extent(renderer)
            x_fig = fig.transFigure.inverted().transform(
                ((bb.x0 + bb.x1) / 2, bb.y0))[0]
            x_label[(r, c)] = x_fig
        else:
            ref_x = x_label.get((0, 0))
            if ref_x is None:
                x_fig = ax.get_position().x0
            else:
                x_fig = ax.get_position().x0 + (ref_x - ax00_x0)
        fig.text(x_fig, ax.get_position().y1 + 0.004, lab, fontsize=11.9,
                 fontweight="bold", ha="center", va="bottom")

    save(fig, FIGURES / "ablations")
    plt.close(fig)
    print("[figures] ablations")


# -------------------------------------------------- pI distributions
def plot_pI_by_source():
    """Held-out pI distribution per data source (PIP-DB vs SWISS-2DPAGE)."""
    ds = pd.read_csv(DERIVED / "dataset.csv", usecols=["global_idx", "exp_pI", "source"])
    split = pd.read_csv(DERIVED / "pidb_split.csv")
    te = ds[ds.global_idx.isin(split.loc[split.part == "test", "global_idx"])]
    assert len(te) == 396

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 14, "axes.labelsize": 14,
                         "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "legend.fontsize": 11.5})
    bins = np.arange(2.0, 12.5, 0.25)
    fig, ax = plt.subplots(figsize=(6, 3.9))
    for lab, colr in [("PIP-DB", "steelblue"), ("SWISS-2DPAGE", "#dd8452")]:
        v = te.loc[te.source == lab, "exp_pI"]
        ax.hist(v, bins=bins, alpha=0.7, color=colr, edgecolor="white",
                linewidth=0.3, label=lab)
    ax.set_xlabel("Experimental pI")
    ax.set_ylabel("Count")
    ax.set_xlim(2, 12.5)
    ax.set_xticks(np.arange(2, 13, 2))
    ax.legend(frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.46)
    ax.tick_params(axis="both", width=1.46)
    fig.tight_layout()
    save(fig, FIGURES / "pI_by_source")
    plt.close(fig)
    print("[figures] pI by source:", te.source.value_counts().to_dict())


def plot_pI_by_length():
    """Held-out pI distribution per sequence-length class (S/M/L)."""
    ds = pd.read_csv(DERIVED / "dataset.csv")
    part = pd.read_csv(DERIVED / "pidb_split.csv")
    te = ds.merge(part[part.part == "test"][["global_idx"]], on="global_idx")
    assert len(te) == 396

    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    })
    # Stratified by absolute sequence length (the same S/M/L windows as
    # the error-by-length panel).  Bin counts are joined by straight lines.
    # so the three overlapping classes stay readable.
    classes = [("S", te.length <= 200, "\u2264200 aa"),
               ("M", (te.length > 200) & (te.length <= 400), "200\u2013400 aa"),
               ("L", te.length > 400, ">400 aa")]
    edges = np.arange(2.0, 12.5 + 0.25, 0.25)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (lab, m, span), colr in zip(classes, ["steelblue", "#dd8452", "#55a868"]):
        v = te.loc[m, "exp_pI"].to_numpy(float)
        cnt, _ = np.histogram(v, bins=edges)
        nz = np.flatnonzero(cnt)
        ax.plot(centres[nz[0]:nz[-1] + 1], cnt[nz[0]:nz[-1] + 1],
                color=colr, linewidth=1.5, label=lab)
    ax.set_xlabel("Experimental pI")
    ax.set_ylabel("Count")
    ax.set_xlim(2, 12.5)
    ax.set_xticks(np.arange(2, 13, 2))
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    scale_borders([ax], 13)
    plt.tight_layout()
    save(fig, FIGURES / "pI_by_length")
    plt.close(fig)
    print("[figures] pI by length:",
          {lab: int(m.sum()) for lab, m, _ in classes})


def plot_encoder_comparison():
    """Held-out RMSE for the six ESM encoders (GBMS pKa as dashed line)."""
    grid = pd.read_csv(TABLES / "encoder_grid.csv")
    base = float(pd.read_csv(TABLES / "esmpi_metrics.csv")
                 .query("method == 'GBMS'").RMSE.iloc[0])
    enc = ["ESM2-35M", "ESM2-150M", "ESM2-650M", "ESMC-300M", "ESMC-600M",
           "ESM3-1.4B"]
    vals = []
    for e in enc:
        r = grid[(grid.encoder == e) & (grid.pka_set == "GBMS (pIDB)")]
        assert len(r) == 1, e
        vals.append(float(r.test_rmse.iloc[0]))

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 12.5, "axes.labelsize": 12.5,
                         "xtick.labelsize": 11, "ytick.labelsize": 11.5,
                         "legend.fontsize": 11})
    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=DPI)
    xx = np.arange(len(enc))
    ax.bar(xx, vals, width=0.55, color="#4C72B0", edgecolor="none",
           zorder=3, label="GBMS+ESM")
    ax.axhline(base, color="#D64545", lw=1.6, ls="--", zorder=4,
               label="GBMS")
    ax.set_xticks(xx)
    ax.set_xticklabels(enc, rotation=20, ha="right")
    ax.set_ylim(0.808, 0.861)
    ax.set_yticks([0.82, 0.84, 0.86])
    ax.set_ylabel("RMSE")
    ax.legend(frameon=False, loc="upper right", ncol=1, handlelength=2.0,
              labelspacing=0.35, borderaxespad=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.29)
    ax.tick_params(axis="both", width=1.29)
    fig.tight_layout()
    save(fig, FIGURES / "encoder_comparison")
    plt.close(fig)
    print("[figures] encoder gains:", dict(zip(enc, np.round(vals, 4))))


# -------------------------------------------------- pKa sampling distributions
def _pka_grid(samp, summ, vline_color, vline_label, stem, y10_dims=("glu",),
              legend_panel=(0, 2), vline_pka=None, scheme=None):
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(3, 3, figsize=(7.09, 6.9), dpi=DPI)
    plt.subplots_adjust(left=0.105, right=0.985, bottom=0.09, top=0.925,
                        wspace=0.19, hspace=0.36)
    for j, dim in enumerate(DIMS9):
        ax = axes[j // 3][j % 3]
        col = samp[dim].to_numpy(float)
        if scheme is None:
            ax.axvspan(float(summ.loc[dim].ci_lo), float(summ.loc[dim].ci_hi),
                       color=C_CI, alpha=0.35, lw=0, zorder=1,
                       label="95% confidence interval")
            ax.hist(np.clip(col, 3.01, 13.99), bins=FBINS,
                    weights=np.ones(len(col)) / len(col), facecolor="white",
                    edgecolor="black", linewidth=1.2, zorder=2)
        else:
            # filled bars without bin-separating vertical lines, a light CI
            # band, and a contrasting dashed GBMS line.
            c_hist, c_ci, c_line = scheme
            ax.axvspan(float(summ.loc[dim].ci_lo), float(summ.loc[dim].ci_hi),
                       color=c_ci, alpha=0.65, lw=0, zorder=1,
                       label="95% confidence interval")
            ax.hist(np.clip(col, 3.01, 13.99), bins=FBINS,
                    weights=np.ones(len(col)) / len(col), facecolor=c_hist,
                    alpha=0.9, edgecolor="none", zorder=3)
        ax.axvline(vline_pka[dim], color=vline_color, lw=1.6, ls="--", zorder=6,
                   label=vline_label)
        ax.set_xlim(3, 14)
        ax.set_xticks(np.arange(4, 15, 2))
        if dim in y10_dims:
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticks([0.25, 0.75], minor=True)
        else:
            ax.set_ylim(0, 0.6)
            ax.set_yticks([0, 0.3, 0.6])
            ax.set_yticks([0.15, 0.45], minor=True)
        if j // 3 == 2:
            ax.text(0.04, 0.90, TITLES9[dim], transform=ax.transAxes,
                    ha="left", va="top", fontsize=11.5)
        else:
            ax.text(0.96, 0.90, TITLES9[dim], transform=ax.transAxes,
                    ha="right", va="top", fontsize=11.5)
        ax.tick_params(axis="x", labelsize=9, width=1.18)
        yticks_in(ax, 9)
        ax.tick_params(axis="y", width=1.18)
        ax.tick_params(axis="y", which="minor", direction="in", length=1.7,
                       width=1.18)
        for sp in ax.spines.values():
            sp.set_linewidth(1.18)
        if j % 3 == 0:
            ax.set_ylabel("Probability", fontsize=10.5)
        if j // 3 == 2:
            ax.set_xlabel("$\\mathrm{p}K_{\\mathrm{a}}$", fontsize=10.5)
        ax.set_title(chr(65 + j), fontsize=15, fontweight="bold", loc="left", pad=3)
    r, c = legend_panel
    axes[r][c].legend(loc="center right", fontsize=8.4, frameon=False,
                      borderpad=0.3, labelspacing=0.3, handletextpad=0.4)
    save(fig, stem)
    plt.close(fig)


def plot_pka_bootstrap():
    # Bootstrap of the nine pKa values on the training partition (the split on which the
    # GBMS pKa set was re-optimized).
    samp = pd.read_csv(FROZEN / "bootstrap_pka_pidb.csv")
    summ = pd.read_csv(FROZEN / "bootstrap_pka_pidb_summary.csv").set_index("dim")
    _pka_grid(samp, summ, vline_color="#2471A3",
              vline_label="GBMS $\\mathrm{p}K_{\\mathrm{a}}$",
              stem=FIGURES / "pka_bootstrap", y10_dims=("glu",),
              vline_pka=GBMS_PKA,
              scheme=("#9099A2", "#E8EBEE", "#2471A3"))
    print("[figures] pKa bootstrap")


def plot_bootstrap_exchange():
    # Data-exchange bootstrap: held-out proteins are randomly swapped into
    # pIDB-train and the nine parameters re-optimized, 1000 times.
    samp = pd.read_csv(FROZEN / "perm_pka_samples_pidb.csv")
    summ = pd.read_csv(FROZEN / "perm_pka_summary_pidb.csv").set_index("dim")
    _pka_grid(samp, summ, vline_color="#2471A3",
              vline_label="GBMS $\\mathrm{p}K_{\\mathrm{a}}$",
              stem=FIGURES / "pka_bootstrap_exchange",
              y10_dims=("glu", "his"), legend_panel=(0, 2),
              vline_pka=GBMS_PKA,
              scheme=("#9099A2", "#E8EBEE", "#2471A3"))
    print("[figures] pKa bootstrap exchange")


# -------------------------------------------------- gain per pKa scale
def plot_scale_gain():
    """Gain of the ESM correction over every external pKa scale."""
    g = pd.read_csv(TABLES / "scale_gain.csv")
    g = g[~g.pka_set.str.startswith("GBMS")].copy()
    g = g[g.pka_set != "Patrickios"].copy()
    g = g.sort_values("physics_396", ascending=True).reset_index(drop=True)
    from matplotlib.ticker import NullLocator
    fig = plt.figure(figsize=(5.6, 4.05), dpi=DPI)
    gsb = fig.add_gridspec(1, 1, left=0.245, right=0.975, top=0.93, bottom=0.13)
    axb = fig.add_subplot(gsb[0])
    yy = np.arange(len(g))
    xmax = 1.13
    for i, r in g.iterrows():
        axb.plot([r.physics_396, r.esm_396], [i, i], color="#cfcfcf", lw=1.6,
                 zorder=1)
    axb.scatter(g.physics_396, yy, s=38, facecolor="white", edgecolor="#5f5f5f",
                linewidths=1.2, zorder=3, label="Reference $\\mathrm{p}K_{\\mathrm{a}}$")
    axb.scatter(g.esm_396, yy, s=38, facecolor=C_OURS, edgecolor="none",
                zorder=4, label="Reference $\\mathrm{p}K_{\\mathrm{a}}$+ESM")
    axb.set_yticks(yy)
    axb.set_yticklabels(list(g.pka_set), fontsize=11.5)
    axb.set_xlim(0.77, xmax)
    axb.set_xticks([0.8, 0.9, 1.0, 1.1])
    axb.set_xticklabels(["0.8", "0.9", "1.0", "1.1"])
    axb.xaxis.set_minor_locator(NullLocator())
    axb.set_ylim(len(g) - 0.5, -0.5)
    axb.set_xlabel("RMSE")
    _h, _l = axb.get_legend_handles_labels()
    fig.legend(_h, _l, loc="upper right", bbox_to_anchor=(0.972, 0.918),
               frameon=False, handletextpad=0.4, labelspacing=0.35,
               borderaxespad=0.0)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    for sp in axb.spines.values():
        sp.set_linewidth(1.29)
    axb.tick_params(axis="both", width=1.29, color="black")

    save(fig, FIGURES / "scale_gain")
    plt.close(fig)
    print(f"[figures] scale gain ({len(g)} external scales)")


if __name__ == "__main__":
    cmds = sys.argv[1:] or ["all"]
    if "main" in cmds or "all" in cmds:
        plot_test_scatter()
        plot_ablations()
        plot_scale_gain()
        plot_pka_bootstrap()
    if "si" in cmds or "all" in cmds:
        plot_pI_by_source()
        plot_pI_by_length()
        plot_encoder_comparison()
        plot_bootstrap_exchange()
    print("[figures] DONE ->", FIGURES)
