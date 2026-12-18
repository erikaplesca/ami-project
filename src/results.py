"""
Tabele și figuri pentru raport (Roberta, punctul 4 din docs/PLAN_ECHIPA.md).

Pași:
  1. build_scores(): adună tot în results/scores.csv, formatul din contract (docs/PLAN_ECHIPA.md, secțiunea 6):
       recipe, participant, model, regressor, split, layer, roi, metric, value
     - results/reproduction/*.csv      -> recipe = schrimpf (OLS, propoziții amestecate)
     - results/ours/*.csv              -> recipe = ours (cele 4 combinații regresie x împărțire)
     - results/evaluation/roi_scores.csv   -> recipe = ours, câte un rând per zonă (roi = LH_IFG etc.)
     - results/evaluation/n_sig_voxels.csv -> recipe = ours, ridge + passage; metricile n_sig_voxels și
                                              frac_sig_voxels (n_sig_voxels / voxeli cu date)
  2. Tabelele din raport, DOAR din scores.csv (și wilcoxon.csv, produs de evaluation.py):
       results/tables/reproduction_table.tex   noi vs. neural-nlp
       results/tables/main_table.tex           modele x metode, pentru ambele rețete
       results/tables/design_table.tex         designul 2 x 2 (regresie x împărțire)
       results/tables/wilcoxon.tex             testele pereche
  3. Figurile:
       results/figures/layers.pdf    brain score pe straturi (ambele rețete)
       results/figures/roi.pdf       brain score pe cele 12 zone, cel mai bun strat
       results/figures/sig_voxels.pdf  % voxeli semnificativi per model
       results/figures/paired.pdf    scorul fiecărui participant: model vs. control

Rulare:
  python src/results.py            # pe rezultatele reale
  python src/results.py --demo     # pe scoruri INVENTATE (scrie în folderele demo/), doar pentru format
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COLUMNS = ["recipe", "participant", "model", "regressor", "split", "layer", "roi", "metric", "value"]

# Modelele din tabelul principal, în ordinea în care apar.
MODELS = ["control", "glove", "gpt2-untrained", "bert-base-uncased", "gpt2"]
LABELS = {"control": "Control (length + position)", "sentence-length": "Sentence length",
          "glove": "GloVe", "gpt2-untrained": "GPT-2 untrained", "bert-base-uncased": "BERT-base",
          "gpt2": "GPT-2"}
SHORT = {"control": "Control", "glove": "GloVe", "gpt2-untrained": "GPT-2 untrained",
         "bert-base-uncased": "BERT", "gpt2": "GPT-2"}
# Culoarea urmează entitatea (model), nu rangul. Primele 5 hue-uri din paleta de referință.
COLORS = {"gpt2": "#257de0", "bert-base-uncased": "#f47230", "gpt2-untrained": "#00b894",
          "glove": "#f2a600", "control": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LAYERED = ["gpt2", "bert-base-uncased", "gpt2-untrained"]
RECIPES = {"schrimpf": ("schrimpf", "ols", "sentence", "Schrimpf recipe (OLS, shuffled sentences)"),
           "ours": ("ours", "ridge", "passage", "Our recipe (Ridge, whole passages)")}
# Valorile publicate în neural-nlp (precomputed-scores.csv, benchmark Pereira2018-encoding), cel mai bun strat.
PUBLISHED = {"gpt2": ("encoder.h.11", 0.826, 0.168), "bert-base-uncased": ("encoder.layer.11.output", 0.571, 0.072),
             "gpt2-untrained": ("encoder.h.5", 0.535, 0.047), "glove": ("projection", 0.129, 0.054)}


# ---------------------------------------------------------------- 1. results/scores.csv
def build_scores(out=RES / "scores.csv"):
    parts = []
    for f in sorted((RES / "reproduction").glob("*_topic.csv")):
        d = pd.read_csv(f, dtype={"participant": str})
        d["recipe"], d["split"] = "schrimpf", "sentence"
        parts.append(d)
    for f in sorted((RES / "ours").glob("*_*_*.csv")):
        if f.stem == "timing":
            continue
        d = pd.read_csv(f, dtype={"participant": str})
        d["recipe"] = "ours"
        parts.append(d)
    roi_f = RES / "evaluation" / "roi_scores.csv"
    if roi_f.exists():
        d = pd.read_csv(roi_f, dtype={"participant": str})
        d["recipe"] = "ours"
        parts.append(d)
    sig_f = RES / "evaluation" / "n_sig_voxels.csv"
    if sig_f.exists():
        s = pd.read_csv(sig_f, dtype={"participant": str})
        base = dict(recipe="ours", regressor="ridge", split="passage")
        for metric, val in [("n_sig_voxels", s.n_sig_voxels), ("frac_sig_voxels", s.n_sig_voxels / s.n_voxels)]:
            d = s[["participant", "model", "layer", "roi"]].copy()
            d["metric"], d["value"] = metric, val
            for k, v in base.items():
                d[k] = v
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)[COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


# ---------------------------------------------------------------- Ajutătoare
def select(df, recipe, regressor, split, metric="brain_score", roi="all"):
    return df[(df.recipe == recipe) & (df.regressor == regressor) & (df.split == split)
              & (df.metric == metric) & (df.roi == roi)]


def best_layers(df, recipe, regressor, split):
    """Cel mai bun strat per model: maximul medianei pe participanți (ca în neural-nlp)."""
    d = select(df, recipe, regressor, split)
    med = d.groupby(["model", "layer"], sort=False)["value"].median()
    return {m: med.loc[m].idxmax() for m in med.index.get_level_values(0).unique()}


def per_participant(df, recipe, regressor, split, model, layer=None, metric="brain_score", roi="all"):
    layer = layer or best_layers(df, recipe, regressor, split)[model]
    d = select(df, recipe, regressor, split, metric, roi)
    return d[(d.model == model) & (d.layer == layer)].set_index("participant")["value"].sort_index()


def med_mad(x):
    return float(np.median(x)), float(median_abs_deviation(x, scale="normal"))


def pm(x, nd=2):
    m, e = med_mad(x)
    return f"{m:.{nd}f} $\\pm$ {e:.{nd}f}"


def tex_layer(layer):
    """Numele stratului pe scurt, pentru tabele: encoder.h.11 -> h.11, encoder.layer.4.output -> layer.4."""
    return str(layer).replace("encoder.", "").replace(".output", "").replace("_", r"\_")


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 2. Tabele
def reproduction_table(df, out):
    """Noi vs. neural-nlp: cel mai bun strat și scorul (mediana +- MAD pe participanți)."""
    rows = []
    best = best_layers(df, "schrimpf", "ols", "sentence")
    models = [m for m in ["gpt2", "bert-base-uncased", "gpt2-untrained", "glove", "sentence-length", "control"]
              if m in best]
    for m in models:
        x = per_participant(df, "schrimpf", "ols", "sentence", m)
        ours = f"{tex_layer(best[m])} & {pm(x, 3)}"
        if m in PUBLISHED:
            l, s, e = PUBLISHED[m]
            pub = f"{tex_layer(l)} & {s:.3f} $\\pm$ {e:.3f}"
        else:
            pub = "-- & --"
        rows.append(f"{LABELS[m]} & {ours} & {pub} \\\\")
    for seed in (1, 2):   # seed-urile suplimentare ale modelului neantrenat
        m = f"gpt2-untrained-seed{seed}"
        if m in best:
            x = per_participant(df, "schrimpf", "ols", "sentence", m)
            rows.insert(3 + seed - 1, f"\\quad GPT-2 untrained, seed {seed} & {tex_layer(best[m])} & {pm(x, 3)} & -- & -- \\\\")
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{lllll}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{Our reproduction}} & \multicolumn{2}{c}{\textbf{neural-nlp (published)}} \\",
             r"\textbf{Model} & Best layer & Score & Best layer & Score \\", r"\midrule",
             *rows, r"\bottomrule", r"\end{tabular}",
             r"\caption{Brain score (median $\pm$ MAD over the 10 participants, divided by the noise ceiling 0.3186) "
             r"of the best layer, with the original recipe (OLS, 5-fold cross-validation over shuffled sentences). "
             r"Published values: \texttt{precomputed-scores.csv} of neural-nlp. Sentence length and the control "
             r"features are not precomputed there.}",
             r"\label{tab:reproduction}", r"\end{table*}"]
    out.write_text("\n".join(lines) + "\n")


def main_table(df, out):
    """Modele x metode, pentru ambele rețete (cel mai bun strat al fiecărui model)."""
    has_sig = (df.metric == "n_sig_voxels").any()
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "ll" + "lll" + "}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{Schrimpf recipe}} & \multicolumn{3}{c}{\textbf{Our recipe}} \\",
             r" & \multicolumn{2}{c}{OLS, shuffled sentences} & \multicolumn{3}{c}{Ridge, whole passages} \\",
             r"\textbf{Model} & Layer & Brain score & Layer & Brain score & Sig. voxels \\", r"\midrule"]
    bl_s = best_layers(df, "schrimpf", "ols", "sentence")
    bl_o = best_layers(df, "ours", "ridge", "passage")
    for m in MODELS:
        cells = []
        lay = (lambda b: tex_layer(b[m]) if m in LAYERED else "--")
        if m in bl_s:
            cells += [lay(bl_s), pm(per_participant(df, "schrimpf", "ols", "sentence", m))]
        else:
            cells += ["--", "--"]
        if m in bl_o:
            cells += [lay(bl_o), pm(per_participant(df, "ours", "ridge", "passage", m))]
        else:
            cells += ["--", "--"]
        sig = df[(df.recipe == "ours") & (df.metric == "frac_sig_voxels") & (df.model == m) & (df.roi == "all")]
        if has_sig and len(sig):
            v = sig.set_index("participant")["value"] * 100
            n = df[(df.recipe == "ours") & (df.metric == "n_sig_voxels") & (df.model == m) & (df.roi == "all")]
            cells.append(f"{n.value.median():.0f} ({v.median():.1f}\\%)")
        else:
            cells.append("--")
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Median $\pm$ MAD over the 10 participants of the brain score (median Pearson $r$ over voxels, "
              r"divided by the noise ceiling 0.3186), at the best layer of each model. "
              r"Sig.\ voxels: median over participants of the number (and percentage) of voxels whose "
              r"correlation is above chance (permutation over whole passages, Benjamini--Hochberg FDR $q=0.05$ "
              r"per participant).}",
              r"\label{tab:results}", r"\end{table*}"]
    out.write_text("\n".join(lines) + "\n")


def design_table(df, out):
    """Designul 2 x 2: efectul regresiei și al împărțirii, pentru fiecare model."""
    combos = [("ols", "sentence"), ("ols", "passage"), ("ridge", "sentence"), ("ridge", "passage")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{OLS}} & \multicolumn{2}{c}{\textbf{Ridge}} \\",
             r"\textbf{Model} & sentences & passages & sentences & passages \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for reg, sp in combos:
            bl = best_layers(df, "ours", reg, sp)
            cells.append(pm(per_participant(df, "ours", reg, sp, m, bl[m])) if m in bl else "--")
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Brain score (median $\pm$ MAD over participants, best layer chosen separately in each "
              r"column) for the four combinations of regression (OLS or Ridge) and cross-validation split "
              r"(shuffled sentences or whole passages).}",
              r"\label{tab:design}", r"\end{table*}"]
    out.write_text("\n".join(lines) + "\n")


def wilcoxon_table(wil, out):
    names = {"glove": "GloVe", "gpt2": "GPT-2", "bert-base-uncased": "BERT", "gpt2-untrained": "GPT-2 untrained",
             "control": "control"}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrr}", r"\toprule",
             r" & \textbf{Comparison} & Median diff. & Participants higher & $p$ & $p$ (Holm) \\", r"\midrule"]
    first = True
    for key in ["schrimpf", "ours"]:
        rec, reg, sp, title = RECIPES[key]
        w = wil[(wil.recipe == rec) & (wil.regressor == reg) & (wil.split == sp)]
        if not first:
            lines.append(r"\midrule")
        first = False
        lines.append(r"\multicolumn{6}{l}{\textit{%s}} \\" % title)
        for _, r in w.iterrows():
            lines.append(f"& {names[r.model]} vs.\\ {names[r.baseline]} & {r.median_diff:+.3f} & "
                         f"{int(r.n_model_higher)}/{int(r.n)} & {pfmt(r.p)} & {pfmt(r.p_holm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Paired Wilcoxon signed-rank tests over participants on the brain score of the best layer "
              r"of each model (exact test, two-sided). Median diff.: median over participants of the first minus the "
              r"second model. With 10 participants the smallest possible $p$ is 0.002. Holm: correction over the "
              r"seven comparisons of each recipe.}",
              r"\label{tab:wilcoxon}", r"\end{table*}"]
    text = "\n".join(lines) + "\n"
    out.write_text(text)


# ---------------------------------------------------------------- 3. Figuri
def layers_figure(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for ax, key in zip(axes, ["schrimpf", "ours"]):
        rec, reg, sp, title = RECIPES[key]
        d = select(df, rec, reg, sp)
        for m in LAYERED:
            g = d[d.model == m]
            if g.empty:
                continue
            order = list(dict.fromkeys(g.layer))           # ordinea straturilor din fișier
            piv = g.pivot_table(index="layer", columns="participant", values="value").loc[order]
            mu, se = piv.mean(1).to_numpy(), piv.sem(1).to_numpy()
            x = np.arange(len(order))
            ax.plot(x, mu, color=COLORS[m], lw=1.6, ls="--" if m == "gpt2-untrained" else "-", label=SHORT[m])
            ax.fill_between(x, mu - se, mu + se, color=COLORS[m], alpha=.15, lw=0)
        for m in ["glove", "control"]:                      # un singur strat: linie orizontală
            if m in best_layers(df, rec, reg, sp):
                v = per_participant(df, rec, reg, sp, m).mean()
                ax.axhline(v, color=COLORS[m], lw=1.1, ls=":", label=SHORT[m])
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(title.replace(" (", "\n("), fontsize=7.5, color=INK)
        ax.set_xlabel("Layer (0 = embeddings)", fontsize=7.5, color=INK2)
        ax.set_xticks(range(0, 13, 2))
        style(ax)
    axes[0].set_ylabel("Brain score (mean $\\pm$ s.e.m.)", fontsize=7.5, color=INK2)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


ZONES = ["IFG", "IFGorb", "MFG", "AntTemp", "PostTemp", "AngG"]


def roi_figure(df, out, models=("control", "glove", "gpt2")):
    """Brain score per zonă (12 zone, LH și RH), cel mai bun strat din setul 'all' al rețetei noastre."""
    rec, reg, sp, _ = RECIPES["ours"]
    d = df[(df.recipe == rec) & (df.regressor == reg) & (df.split == sp) & (df.metric == "brain_score")]
    bl = best_layers(df, rec, reg, sp)
    zones = sorted(z for z in d.roi.unique() if z != "all")
    zones = [f"{h}_{z}" for z in ZONES for h in ("LH", "RH") if f"{h}_{z}" in zones] or zones
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = d[(d.model == m) & (d.layer == bl[m]) & (d.roi.isin(zones))].groupby("roi")["value"]
        mu, se = g.mean().reindex(zones), g.sem().reindex(zones)
        ax.bar(np.arange(len(zones)) + i * w - 0.4 + w / 2, mu, w * 0.9, yerr=se, color=COLORS[m], ecolor=INK2,
               error_kw=dict(lw=0.7, capsize=1.5), label=f"{SHORT[m]} (layer {tex_plain(bl[m])})" if m in LAYERED else SHORT[m])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(np.arange(len(zones)), [z.replace("_", "\n") for z in zones], fontsize=6.5, color=INK2)
    ax.set_ylabel("Brain score (mean $\\pm$ s.e.m.)", fontsize=7.5, color=INK2)
    style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def tex_plain(layer):
    return str(layer).replace("encoder.", "").replace(".output", "")


def sig_figure(df, out):
    d = df[(df.recipe == "ours") & (df.metric == "frac_sig_voxels") & (df.roi == "all")]
    if d.empty:
        return
    models = [m for m in MODELS if m in set(d.model)]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        v = d[d.model == m].set_index("participant")["value"] * 100
        ax.bar(i, v.median(), 0.55, color=COLORS[m], alpha=.35, lw=0)
        ax.scatter(i + rng.uniform(-.14, .14, len(v)), v, s=14, color=COLORS[m], edgecolor="white", lw=.6, zorder=3)
    ax.set_xticks(range(len(models)), [SHORT[m] for m in models], fontsize=7, color=INK2)
    ax.set_ylabel("Significant voxels (% of voxels)", fontsize=7.5, color=INK2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def paired_figure(df, out):
    """Scorul fiecărui participant la model și la control: linii pereche (vizualizează testul Wilcoxon)."""
    rec, reg, sp, _ = RECIPES["ours"]
    bl = best_layers(df, rec, reg, sp)
    if "control" not in bl:
        return
    ctrl = per_participant(df, rec, reg, sp, "control")
    models = [m for m in ["glove", "gpt2-untrained", "bert-base-uncased", "gpt2"] if m in bl]
    fig, axes = plt.subplots(1, len(models), figsize=(1.55 * len(models) + .4, 2.6), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        x = per_participant(df, rec, reg, sp, m)
        for p in x.index.intersection(ctrl.index):
            ax.plot([0, 1], [ctrl[p], x[p]], color=COLORS[m], lw=.9, alpha=.8)
        ax.scatter(np.zeros(len(x)), ctrl.reindex(x.index), s=10, color=COLORS["control"], zorder=3)
        ax.scatter(np.ones(len(x)), x, s=10, color=COLORS[m], zorder=3)
        ax.set_xticks([0, 1], ["Control", SHORT[m]], fontsize=6.5, color=INK2)
        ax.set_xlim(-.3, 1.3)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Brain score (one line per participant)", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Demo
def demo_scores(seed=0):
    """Date INVENTATE, doar ca să vezi formatul. Nu le folosi în raport."""
    rng = np.random.default_rng(seed)
    base = {"control": .30, "glove": .25, "gpt2-untrained": .30, "bert-base-uncased": .35, "gpt2": .45}
    zones = [f"{h}_{z}" for z in ZONES for h in ("LH", "RH")]
    rows = []
    for rec, reg, sp in [("schrimpf", "ols", "sentence"), ("ours", "ridge", "passage")]:
        for pid in [f"P{i:02d}" for i in range(10)]:
            for m, b in base.items():
                layers = [f"L{i}" for i in range(13)] if m in LAYERED else ["only"]
                for i, L in enumerate(layers):
                    v = b * np.exp(-((i - 8) / 6) ** 2) + rng.normal(0, .04)
                    rows.append((rec, pid, m, reg, sp, L, "all", "brain_score", v))
                    if rec == "ours" and L in (layers[-1], "only") and m in ("control", "glove", "gpt2"):
                        for z in zones:
                            rows.append((rec, pid, m, reg, sp, L, z, "brain_score", v + rng.normal(0, .08)))
            if rec == "ours":
                for m, b in base.items():
                    last = "L8" if m in LAYERED else "only"
                    f = max(0, b * .3 + rng.normal(0, .03))
                    rows.append((rec, pid, m, reg, sp, last, "all", "frac_sig_voxels", f))
                    rows.append((rec, pid, m, reg, sp, last, "all", "n_sig_voxels", f * 1350))
    return pd.DataFrame(rows, columns=COLUMNS)


def make_all(df, wil, tables, figs):
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    reproduction_table(df, tables / "reproduction_table.tex")
    main_table(df, tables / "main_table.tex")
    design_table(df, tables / "design_table.tex")
    if wil is not None and len(wil):
        wilcoxon_table(wil, tables / "wilcoxon.tex")
    layers_figure(df, figs / "layers.pdf")
    roi_figure(df, figs / "roi.pdf")
    sig_figure(df, figs / "sig_voxels.pdf")
    paired_figure(df, figs / "paired.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        from evaluation import paired_tests
        df = demo_scores()
        sc = df[(df.recipe == "ours") & (df.metric == "brain_score") & (df.roi == "all")]
        wil = pd.DataFrame(paired_tests(sc[["model", "layer", "participant", "value"]], "ours", "ridge", "passage"))
        wil = pd.concat([wil, wil.assign(recipe="schrimpf", regressor="ols", split="sentence")])
        tables, figs = RES / "tables" / "demo", RES / "figures" / "demo"
    else:
        df = build_scores()
        wf = RES / "evaluation" / "wilcoxon.csv"
        wil = pd.read_csv(wf) if wf.exists() else None
        tables, figs = RES / "tables", RES / "figures"
        print(f"scores.csv: {len(df)} randuri")
    make_all(df, wil, tables, figs)
    print("Scrise:", *sorted(p.relative_to(ROOT) for p in list(tables.glob("*.tex")) + list(figs.glob("*.pdf"))), sep="\n  ")
