"""Markdown report + PNG figures + JSON decision log + CSV forecast."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def _save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{d}g}"


def _md_table(df, index=False, floatfmt=3):
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append(_fmt(float(v), floatfmt + 1))
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ figures
def fig_overview(res, path):
    h, fc = res.history, res.forecast
    tail = h.iloc[-max(4 * res.ctx.H, min(len(h), int(3 * (res.ctx.p_main or 10)), 400)):]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(tail.index, tail.values, color=MUTED, lw=1.2, label="history")
    levels = sorted(res.cfg.interval_levels, reverse=True)
    for lev, a in zip(levels, (0.15, 0.3)):
        t = f"{int(round(lev * 100))}"
        ax.fill_between(fc.index, fc[f"lo_{t}"], fc[f"hi_{t}"], color=BLUE, alpha=a, lw=0, label=f"{lev:.0%} interval")
    ax.plot(fc.index, fc["forecast"], color=BLUE, lw=2, label=f"forecast ({res.winner})")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    _style(ax, "Forecast", ylabel="value")
    _save(fig, path)


def fig_decomp(res, path):
    st = res.ctx.profile.stl
    if not st:
        return False
    idx = st["index"]
    z = res.ctx.z[: len(idx)]
    parts = [("series (transformed)", z), ("trend", st["trend"])]
    for p, s in st["seasonal"].items():
        parts.append((f"seasonal, period {p:g}", s))
    parts.append(("remainder", st["resid"]))
    fig, axes = plt.subplots(len(parts), 1, figsize=(9, 1.5 * len(parts) + 0.4), sharex=True)
    for ax, (nm, v), c in zip(np.atleast_1d(axes), parts, [INK, BLUE, ORANGE, AQUA, YELLOW, MUTED]):
        ax.plot(idx, v, color=c, lw=0.9)
        _style(ax)
        ax.set_ylabel(nm, fontsize=7, color=MUTED, rotation=0, ha="right", va="center")
    _save(fig, path)
    return True


def fig_leaderboard(res, path):
    lb = res.leaderboard.sort_values("select_mase")
    y = np.arange(len(lb))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(lb) + 1.4))
    ax.barh(y - 0.18, lb.select_mase, height=0.34, color=BLUE, label="selection windows")
    ax.barh(y + 0.18, lb.test_mase, height=0.34, color=ORANGE, label="test windows (untouched)")
    ax.set_yticks(y)
    ax.set_yticklabels([m + (" ★" if w else "") for m, w in zip(lb.model, lb.is_winner)], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(1.0, color=MUTED, lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, "MASE by model (lower is better; 1 = in-sample seasonal naive)", xlabel="MASE")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def fig_horizon(res, path):
    ph = res.per_horizon
    fig, ax = plt.subplots(figsize=(8, 3))
    for c, col in zip([c for c in ph.columns if c != "horizon"], SERIES):
        ax.plot(ph.horizon, ph[c], color=col, lw=1.8, marker="o", ms=3, label=c)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Error by forecast step (selection + test windows)", xlabel="steps ahead", ylabel="MASE")
    _save(fig, path)


def fig_origins(res, path):
    n_sel = len(res.plan.select)
    os_ = res.plan.test or res.plan.select[-2:]
    sel = slice(n_sel, None) if res.plan.test else slice(n_sel - len(os_), n_sel)
    P = res.preds[res.winner][sel]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    H = res.ctx.H
    lo = max(0, os_[0] - 3 * H)
    ax.plot(res.history.index[lo: os_[-1] + H + 1], res.ctx.y[lo: os_[-1] + H + 1], color=MUTED, lw=1.2, label="actual")
    for i, (o, p) in enumerate(zip(os_, P)):
        ax.plot(res.ctx.index[o + 1: o + 1 + H], p, color=BLUE, lw=1.8, label=res.winner if i == 0 else None)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"What the winner would have forecast on the {'test' if res.plan.test else 'latest'} windows")
    _save(fig, path)


def fig_bar(d, path):
    labels, vals = d["labels"], np.array(d["values"], float)
    vertical = d.get("vertical")
    fig, ax = plt.subplots(figsize=(8, 3 if vertical else 0.28 * len(labels) + 1.2))
    cols = [BLUE if v >= 0 else ORANGE for v in vals] if d.get("signed") else BLUE
    if vertical:
        ax.bar(range(len(vals)), vals, color=cols, width=0.7)
        b = d.get("band")
        if b:
            ax.axhspan(-b, b, color=GRID, alpha=0.7, lw=0)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=6)
    else:
        ax.barh(range(len(vals)), vals, color=cols, height=0.65)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
    _style(ax, d["title"])
    if not vertical:
        ax.grid(axis="y", visible=False)
    _save(fig, path)


def fig_lines(d, path):
    fig, ax = plt.subplots(figsize=(8, 3))
    for (nm, ys), c in zip(d["series"].items(), SERIES + [INK, MUTED]):
        ax.plot(d["x"], ys, color=c, lw=1.6, label=nm)
    if d.get("logx"):
        ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, d["title"], d.get("xlabel"), d.get("ylabel"))
    _save(fig, path)


def fig_trials(trials, path):
    v = [t["value"] for t in trials]
    ok = [x for x in v if np.isfinite(x)]
    if len(ok) < 2:
        return False
    best = np.minimum.accumulate([x if np.isfinite(x) else np.inf for x in v])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.scatter(range(len(v)), v, s=14, color=MUTED, label="trial")
    ax.step(range(len(v)), best, where="post", color=BLUE, lw=2, label="best so far")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Tuning history", xlabel="trial", ylabel="MASE (tuning windows)")
    _save(fig, path)
    return True


# ------------------------------------------------------------------------------------------ text
def _decisions_md(log, scope):
    rows = log.scope(scope)
    out = []
    for d in rows:
        flag = "⚠️ " if d.level == "warning" else ""
        s = f"- {flag}**{d.title}:** {d.choice}."
        if d.evidence:
            s += f" *Evidence:* {d.evidence}."
        if d.rule:
            s += f" *Rule:* {d.rule}."
        if d.alternatives:
            s += f" *Alternatives not taken:* {d.alternatives}."
        out.append(s)
    return "\n".join(out) if out else "_No decisions recorded._"


def write_report(res, out_dir, filename="report.md"):
    out = Path(out_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    ctx, cfg, log, lb, prof = res.ctx, res.cfg, res.decisions, res.leaderboard, res.ctx.profile
    H = ctx.H
    w = lb[lb.model == res.winner].iloc[0]
    nb = lb[lb.family == "naive"].sort_values("select_mase").iloc[0]
    L = []
    add = L.append

    fig_overview(res, figs / "forecast.png")
    has_dec = fig_decomp(res, figs / "decomposition.png")
    fig_leaderboard(res, figs / "leaderboard.png")
    fig_horizon(res, figs / "horizon.png")
    fig_origins(res, figs / "origins.png")

    fc = res.forecast
    tags = [f"{int(round(l * 100))}" for l in sorted(cfg.interval_levels)]
    # ---- 1 summary
    add("# Forecast report\n")
    verdict = ("beats" if w.test_mase < nb.test_mase else "does not beat")
    add("## 1. Summary\n")
    add(f"- **Series:** {len(res.history):,} observations used ({res.history.index[0].date()} → {res.history.index[-1].date()}), "
        f"frequency `{ctx.freq}`, horizon **{H} steps**.")
    add(f"- **Selected model:** **{res.winner}** — {w.description}.")
    add(f"- **Out-of-sample accuracy (untouched test windows):** MASE {w.test_mase:.3f}, MAE {_fmt(w.test_mae)}, RMSE {_fmt(w.test_rmse)}. "
        f"The selected model {verdict} the best naive benchmark (`{nb.model}`, MASE {nb.test_mase:.3f}).")
    add(f"- **Next {H} steps:** {fc.index[0].date()} → {fc.index[-1].date()}, mean forecast {_fmt(float(fc.forecast.mean()))}.")
    if log.warnings():
        add(f"- **{len(log.warnings())} warning(s)** need a look — see section 9.")
    add(f"\n![Forecast](figures/forecast.png)\n")
    t = fc.copy()
    t.index = t.index.strftime("%Y-%m-%d %H:%M" if ctx.info.unit in ("hour", "sub-hour") else "%Y-%m-%d")
    add(_md_table(t.round(3).rename_axis("date"), index=True))
    add("\n*MASE = mean absolute error divided by the in-sample error of a seasonal-naive forecast; below 1 beats that benchmark, lower is better.*\n")

    # ---- 2 configuration
    add("## 2. Configuration\n")
    cfgd = cfg.to_dict()
    rows = [(k, v) for k, v in cfgd.items() if k not in ("verbose",)]
    add(_md_table(pd.DataFrame(rows, columns=["setting", "value"]).astype(str)))
    add("\n" + _decisions_md(log, "config") + "\n")

    # ---- 3 data
    add("## 3. Data decisions\n")
    add(_decisions_md(log, "data") + "\n")

    # ---- 4 profile
    add("## 4. What the series looks like\n")
    add(_decisions_md(log, "profile") + "\n")
    if prof.periods:
        add("**Candidate seasonal periods** (period in steps):\n")
        add(_md_table(pd.DataFrame([dict(period=p.period, label=p.label, source=p.source, strength=p.strength,
                                         kept=p.confirmed, reason=p.reason) for p in prof.periods])))
        add("")
    add(f"Trend strength {prof.trend_strength:.2f}; zeros {prof.zero_frac:.1%}; demand class `{prof.demand_class}`; "
        f"{prof.n_outliers} points flagged as outliers (flagged only — never modified or removed).\n")
    if has_dec:
        add("![Decomposition](figures/decomposition.png)\n")

    # ---- 5 evaluation
    add("## 5. How models were judged\n")
    add(_decisions_md(log, "evaluation") + "\n")
    pl = res.plan
    add(f"Window origins (position in history): tuning {pl.tune}, selection {pl.select}, test {pl.test}.\n")

    # ---- 6 families
    add("## 6. Models\n")
    for k, m in res.models.items():
        if m.family == "naive":
            continue
        add(f"### 6.{list(k for k in res.models if res.models[k].family != 'naive').index(k) + 1} {m.label}\n")
        add(f"**Chosen configuration:** {m.describe()}.  \n"
            f"Tuning {getattr(m, 'tune_seconds', 0):.1f}s, backtest fitting {getattr(m, 'fit_seconds', 0):.1f}s.\n")
        add(_decisions_md(log, m.family) + "\n")
        for j, d in enumerate(res.explanations.get(k, [])):
            kind = d["kind"]
            if kind == "text":
                add(d["text"] + "\n")
            elif kind == "table":
                add(f"**{d['title']}**\n")
                add(_md_table(d["df"], index=True if d["df"].index.name or not isinstance(d["df"].index, pd.RangeIndex) else False) + "\n")
            elif kind in ("bar", "lines", "trials"):
                fn = f"{k}_{j}.png"
                ok = True
                if kind == "bar":
                    fig_bar(d, figs / fn)
                elif kind == "lines":
                    fig_lines(d, figs / fn)
                else:
                    ok = fig_trials(d["trials"], figs / fn)
                if ok:
                    add(f"![{k} {kind}](figures/{fn})\n")
    if res.skipped:
        add("### Families not run\n")
        for k, v in res.skipped.items():
            add(f"- **{k}:** {v}")
        add("")

    # ---- 7 comparison
    add("## 7. Comparison and choice\n")
    add("![Leaderboard](figures/leaderboard.png)\n")
    show = lb[["model", "description", "select_mase", "test_mase", "test_mae", "test_rmse", "test_bias", "fit_s", "tune_s", "tied_with_best"]]
    add(_md_table(show.rename(columns={"tied_with_best": "tied"})) + "\n")
    add(_decisions_md(log, "selection").replace("\n- ", "\n- ") + "\n")
    add("**Tie analysis on selection windows** (gap vs. best, paired t-test on per-window MASE):\n")
    tr = pd.DataFrame(res.tie_rows)[["model", "mean_mase", "gap_vs_best", "p_value", "tied"]].sort_values("mean_mase")
    add(_md_table(tr) + "\n")
    add("![By horizon](figures/horizon.png)\n")
    add("![Test windows](figures/origins.png)\n")

    # ---- 8 forecast
    add("## 8. Final forecast and uncertainty\n")
    add(_decisions_md(log, "intervals") + "\n")
    add("**Interval calibration on the untouched test windows** (the quantiles came from the selection windows only):\n")
    add(_md_table(res.coverage.rename(columns={"test_coverage": "observed coverage"})) + "\n")
    add("With a handful of test windows these coverage figures are noisy; treat them as a sanity check, not a guarantee.\n")

    # ---- 9 limitations
    add("## 9. Warnings and limitations\n")
    ws = log.warnings()
    if ws:
        for d in ws:
            add(f"- ⚠️ **{d.title}:** {d.choice}. {d.evidence}")
    add("- No external variables (holidays, promotions, weather) are used; events outside the history cannot be anticipated.")
    add("- Accuracy is measured on a few rolling windows; a different period could rank models differently.")
    add("- Intervals assume future forecast errors look like the backtest errors.")
    if ctx.transform.kind != "none":
        add(f"- Models were fitted on a transformed scale ({ctx.transform.describe()}); forecasts are converted back to the original scale, so the mean of the transformed forecast is closer to a median.")
    add("")

    # ---- 10 reproducibility
    add("## 10. Reproducibility\n")
    import importlib.metadata as md
    vers = {}
    for p in ("numpy", "pandas", "scikit-learn", "statsmodels", "statsforecast", "lightgbm", "prophet", "optuna", "torch"):
        try:
            vers[p] = md.version(p)
        except Exception:
            pass
    add(f"autoforecast {__version__}, Python {platform.python_version()}, " + ", ".join(f"{k} {v}" for k, v in vers.items()) + f". Seed {cfg.seed}.\n")
    add("Run time (s): " + ", ".join(f"{k} {v:.1f}" for k, v in res.timings.items()) + ".\n")
    add("Files next to this report: `forecast.csv`, `leaderboard.csv`, `decisions.json`, `figures/`.\n")

    (out / filename).write_text("\n".join(L), encoding="utf-8")
    res.forecast.to_csv(out / "forecast.csv", index_label="timestamp")
    res.leaderboard.to_csv(out / "leaderboard.csv", index=False)
    (out / "decisions.json").write_text(json.dumps(log.to_dicts(), indent=2, default=str), encoding="utf-8")
    return out / filename
