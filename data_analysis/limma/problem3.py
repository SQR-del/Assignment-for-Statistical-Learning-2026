"""Problem 3 — label noise and the MRRMSE floor (consolidated).

This single script replaces the previous 09_build_pseudobulk.py,
09_dmso_null_summary.py, 10_floor_by_strength.py, 11_error_decomp_exact.py and
12_leakage_check.py, plus the ``norm`` variant of 01_pseudobulk.py.

Subcommands
-----------
  pseudobulk   official-style well x cell-type pseudobulk for limma
  norm         donor-level normalised pseudobulk (problem 4 baseline)
  split        split the well pseudobulk into per-cell dirs for the R null
  summary      DMSO pseudo-drug null floor table + figure
  floor        row-strength-dependent floor + figure
  decomp       error decomposition with the exact null floor + figure
  leakage      row/gene permutation and shared-control leakage checks
  all          run every Python step that has its inputs available

The two R steps are in ``problem3_limma.R`` (``core`` and ``null``).
"""
from __future__ import annotations

import argparse
import json
import os
import re

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(HERE, "outputs")
DMSO_OUT = os.path.join(OUT, "dmso_null")
FIG = os.path.join(DMSO_OUT, "figures")
SEED = 20251126

CELLS6 = ["T cells CD4+", "T regulatory cells", "T cells CD8+", "NK cells",
          "B cells", "Myeloid cells"]
PREFIX = {"B cells": "null_B", "Myeloid cells": "null_Myeloid",
          "NK cells": "null_NK", "T cells CD4+": "null_CD4",
          "T cells CD8+": "null_CD8", "T regulatory cells": "null_Treg"}
THEORY = float(np.sqrt(2.0 / (np.log(10.0) ** 2)))


def _rng():
    return np.random.default_rng(SEED)


def _ensure():
    os.makedirs(DMSO_OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)


def safe_cell(cell):
    return cell.replace("+", "p").replace(" ", "_")


# --------------------------------------------------------------------------- #
# 1. pseudobulk builders
# --------------------------------------------------------------------------- #
def build_well_pseudobulk(filter_obs=False, out_dir=DMSO_OUT):
    """Official-style well x cell-type pseudobulk used by limma."""
    os.makedirs(out_dir, exist_ok=True)
    genes = pd.read_csv(os.path.join(OUT, "genes.csv")).gene.tolist()
    obs = pd.read_csv(os.path.join(DATA, "adata_obs_meta.csv"))
    if filter_obs:
        keep = pd.Series(True, index=obs.index)
        keep &= obs.sm_name != "Alvocidib"
        keep &= ~((obs.sm_name == "BMS-387032") & (obs.donor_id == "Donor 2"))
        keep &= ~((obs.sm_name == "BMS-387032") &
                  obs.cell_type.isin(["B cells", "Myeloid cells"]))
        keep &= obs.sm_name != "CGP 60474"
        keep &= ~((obs.sm_name == "Canertinib") & (obs.cell_type == "Myeloid cells"))
        keep &= ~((obs.sm_name == "Foretinib") & (obs.cell_type == "Myeloid cells"))
        keep &= ~((obs.sm_name == "Ganetespib (STA-9090)") & (obs.donor_id == "Donor 2"))
        keep &= ~((obs.sm_name == "IN1451") & (obs.donor_id == "Donor 2"))
        keep &= ~((obs.sm_name == "Navitoclax") & (obs.donor_id == "Donor 3"))
        keep &= ~((obs.sm_name == "PF-04691502") & (obs.cell_type == "Myeloid cells"))
        keep &= ~((obs.sm_name == "Proscillaridin A;Proscillaridin-A") &
                  (obs.cell_type == "Myeloid cells"))
        keep &= ~((obs.sm_name == "R428") & (obs.cell_type == "NK cells"))
        keep &= obs.sm_name != "UNII-BXU45ZH6LI"
        obs = obs[keep].copy()
        print(f"filter_obs: kept {len(obs):,} cells")

    obs["sample_key"] = (obs.plate_name.astype(str) + "|" + obs.well.astype(str) +
                         "|" + obs.cell_type.astype(str))
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{os.path.join(out_dir, 'duck_tmp')}'")
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    con.register("obs", obs[["obs_id", "sample_key"]])
    con.register("genes", pd.DataFrame({"gene": genes}))
    exclude = os.path.join(DATA, "adata_excluded_ids.csv")
    if os.path.exists(exclude):
        con.execute("CREATE TABLE excluded AS SELECT obs_id, gene FROM read_csv_auto(?, header=true)",
                    [exclude])
        anti = "ANTI JOIN excluded e ON c.obs_id = e.obs_id AND c.gene = e.gene"
    else:
        anti = ""
    con.execute(f"""
        CREATE TABLE pb AS
        SELECT o.sample_key, c.gene, sum(c.count)::BIGINT AS count
        FROM read_parquet('{os.path.join(DATA, "adata_train.parquet")}') c
        JOIN obs o ON c.obs_id = o.obs_id
        JOIN genes g ON c.gene = g.gene
        {anti}
        GROUP BY 1, 2
    """)
    print("pseudobulk long rows:", con.execute("SELECT count(*) FROM pb").fetchone()[0])
    con.execute(
        f"COPY (SELECT * FROM pb) TO '{os.path.join(out_dir, 'pseudobulk_long.parquet')}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)")
    pb = con.execute("SELECT sample_key, gene, count FROM pb").df()
    samples = sorted(pb.sample_key.unique())
    sidx = pd.Categorical(pb.sample_key, categories=samples).codes
    gidx = pd.Categorical(pb.gene, categories=genes).codes
    assert (gidx >= 0).all(), "unexpected gene outside genes.csv"
    mat = sparse.coo_matrix((pb["count"].to_numpy(np.float64), (sidx, gidx)),
                            shape=(len(samples), len(genes))).toarray()
    del pb
    lib = mat.sum(1)
    keep_s = lib > 0
    mat, samples = mat[keep_s], [s for s, k in zip(samples, keep_s) if k]
    print(f"samples: {len(samples):,} x genes: {len(genes):,}")
    meta = (obs.drop_duplicates("sample_key").set_index("sample_key")
            .loc[samples].reset_index())
    meta["sample_index"] = np.arange(len(meta), dtype=np.int32)
    meta = meta[["sample_index", "sample_key", "sm_name", "cell_type", "plate_name",
                 "donor_id", "well", "control", "sm_lincs_id", "SMILES"]]
    meta.to_csv(os.path.join(out_dir, "pseudobulk_meta.csv"), index=False)
    pd.DataFrame({"gene": genes}).to_csv(os.path.join(out_dir, "pseudobulk_genes.csv"), index=False)
    mat.astype(np.float64).tofile(os.path.join(out_dir, "pseudobulk_counts.bin"))
    print("saved", out_dir)


def build_norm_pseudobulk(out_path=None):
    """Donor-level normalised pseudobulk; used as the problem-4 baseline."""
    out_path = out_path or os.path.join(OUT, "normpseudobulk_long.parquet")
    obs = pd.read_csv(os.path.join(DATA, "adata_obs_meta.csv"))
    genes = pd.read_csv(os.path.join(OUT, "genes.csv"))
    genes["gene_id"] = np.arange(1, len(genes) + 1, dtype=np.int32)
    keys = obs[["cell_type", "donor_id", "sm_name", "dose_uM", "control"]].drop_duplicates().reset_index(drop=True)
    keys.insert(0, "group_id", np.arange(len(keys), dtype=np.int32))
    obs_map = obs[["obs_id", "cell_type", "donor_id", "sm_name", "dose_uM", "control"]].merge(
        keys, on=["cell_type", "donor_id", "sm_name", "dose_uM", "control"], how="left")
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{os.path.join(OUT, 'duck_tmp')}'")
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    con.register("om", obs_map)
    con.register("gene_map", genes)
    con.execute(f"""
        CREATE TABLE pb AS
        SELECT o.group_id, g.gene_id, sum(c.normalized_count) AS agg_value
        FROM read_parquet('{os.path.join(DATA, "adata_train.parquet")}') c
        JOIN om o ON c.obs_id = o.obs_id
        JOIN gene_map g ON c.gene = g.gene
        GROUP BY 1, 2
    """)
    con.register("keys", keys)
    con.execute(f"""
        COPY (
          SELECT k.cell_type, k.donor_id, k.sm_name, k.dose_uM, k.control,
                 g.gene, p.agg_value AS norm_sum
          FROM pb p JOIN keys k USING(group_id) JOIN gene_map g USING(gene_id)
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    con.close()
    print("saved", out_path, f"({os.path.getsize(out_path) / 1e6:.1f} MB)")


def split_cells(src_dir=DMSO_OUT):
    """Split the well pseudobulk into per-cell dirs consumed by problem3_limma.R null."""
    genes = pd.read_csv(os.path.join(src_dir, "pseudobulk_genes.csv")).gene.tolist()
    meta = pd.read_csv(os.path.join(src_dir, "pseudobulk_meta.csv"))
    counts = np.fromfile(os.path.join(src_dir, "pseudobulk_counts.bin"), dtype="<f8")
    counts = counts.reshape(len(meta), len(genes))
    root = os.path.join(src_dir, "cells")
    for cell in CELLS6:
        sub = meta[meta.cell_type == cell]
        if sub.empty:
            continue
        d = os.path.join(root, safe_cell(cell))
        os.makedirs(d, exist_ok=True)
        mat = counts[sub.sample_index.to_numpy()]
        mat.astype(np.float64).tofile(os.path.join(d, "counts.bin"))
        sub.to_csv(os.path.join(d, "meta.csv"), index=False)
        pd.DataFrame({"gene": genes}).to_csv(os.path.join(d, "genes.csv"), index=False)
        print(f"{cell:22s} -> {d}  ({len(sub)} samples)")


# --------------------------------------------------------------------------- #
# 2. DMSO pseudo-drug null summary (E3.1)
# --------------------------------------------------------------------------- #
def summary():
    _ensure()
    rng = _rng()
    old = _old_floors()
    labs = _label_stats()
    rows, null_by_cell = [], {}
    for cell, prefix in PREFIX.items():
        path = os.path.join(DMSO_OUT, prefix + "_draws.csv")
        if not os.path.exists(path):
            continue
        draws = pd.read_csv(path)
        genes = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_genes.csv")).gene.tolist()
        lab = np.fromfile(os.path.join(DMSO_OUT, prefix + "_null_labels.bin"),
                          dtype="<f8").reshape(len(draws), len(genes))
        rmse = draws.rmse_to_zero.to_numpy(float)
        lo, hi = _boot_ci(rmse, rng)
        null_by_cell[cell] = {"rmse": rmse, "label": lab, "draws": draws}
        rows.append({
            "cell_type": cell, "n_draws": len(rmse),
            "null_floor": float(rmse.mean()), "null_sd": float(rmse.std(ddof=1)),
            "null_median": float(np.median(rmse)), "ci_lo": lo, "ci_hi": hi,
            "label_mean": float(lab.mean()), "label_sd": float(lab.std()),
            "label_mean_abs": float(np.abs(lab).mean()),
            "frac_abs_lt1": float((np.abs(lab) < 1).mean()),
            "theory_0.615": THEORY,
            "old_technical": float(old.loc[cell, "floor_tech"]),
            "old_donor": float(old.loc[cell, "floor_donor"]),
            "label_rms": float(labs.loc[cell, "label_rms"]) if cell in labs.index else np.nan,
        })
    res = pd.DataFrame(rows).set_index("cell_type")
    if res.empty or "B cells" not in null_by_cell:
        print("no DMSO-null outputs found; run problem3_limma.R null first")
        return
    res["old_over_new"] = res.old_technical / res.null_floor
    res["noise_share_label_var"] = (res.null_floor / res["label_rms"]) ** 2
    res.to_csv(os.path.join(DMSO_OUT, "null_floor_by_cell.csv"))

    w = {"B cells": 128, "Myeloid cells": 127}
    b = null_by_cell["B cells"]["rmse"]
    m = null_by_cell["Myeloid cells"]["rmse"]
    point = (w["B cells"] * b.mean() + w["Myeloid cells"] * m.mean()) / sum(w.values())
    bs = []
    for _ in range(10000):
        bb = b[rng.integers(0, len(b), len(b))]
        mm = m[rng.integers(0, len(m), len(m))]
        bs.append((w["B cells"] * bb.mean() + w["Myeloid cells"] * mm.mean()) / sum(w.values()))
    test_ci = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))

    val = _validate_pipeline()
    val.to_csv(os.path.join(DMSO_OUT, "pipeline_validation.csv"), index=False)
    with open(os.path.join(DMSO_OUT, "null_floor_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"theory_uniform_p_floor": THEORY,
                   "test_weighted_floor_B128_Myeloid127": float(point),
                   "test_weighted_ci": test_ci,
                   "per_cell": res.reset_index().to_dict(orient="records"),
                   "pipeline_validation": val.to_dict(orient="records")},
                  f, indent=2, ensure_ascii=False)

    print(res[["n_draws", "null_floor", "ci_lo", "ci_hi", "old_technical",
               "label_rms"]].round(4).to_string())
    print(f"official-test weighted floor: {point:.4f} [{test_ci[0]:.4f}, {test_ci[1]:.4f}]")

    order = [c for c in PREFIX if c in res.index]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.bar(x - 0.25, res.loc[order, "old_technical"], width=0.25, color="#B0B0B0",
           label="old 05_noise technical")
    ax.bar(x, res.loc[order, "null_floor"], width=0.25, color="#4C72B0",
           label="exact DMSO null")
    ax.axhline(THEORY, color="#C44E52", ls="--", lw=1.2,
               label=f"uniform-p benchmark {THEORY:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("T cells ", "T ").replace(" cells", "") for c in order],
                       rotation=25, ha="right")
    ax.set_ylabel("mrrmse floor")
    ax.set_title("DMSO pseudo-drug null vs old noise estimate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "dmso_null_floor.png"), dpi=150)
    plt.close(fig)


def _old_floors():
    path = os.path.join(OUT, "noise_by_row.csv")
    if not os.path.exists(path):
        return pd.DataFrame(index=CELLS6, data={"floor_tech": np.nan, "floor_donor": np.nan})
    n = pd.read_csv(path)
    n["floor_tech"] = np.sqrt(n.noise_technical)
    n["floor_donor"] = np.sqrt(n.noise_donor)
    return n.groupby("cell_type")[["floor_tech", "floor_donor"]].mean()


def _label_stats():
    path = os.path.join(DATA, "de_train.parquet")
    if not os.path.exists(path):
        return pd.DataFrame(index=CELLS6, data={"label_rms": np.nan, "mean_abs": np.nan,
                                                "n_rows": 0})
    de = pd.read_parquet(path)
    de = de[~de.control]
    genes = pd.read_csv(os.path.join(OUT, "genes.csv")).gene.tolist()
    rows = []
    for cell, sub in de.groupby("cell_type"):
        y = sub[genes].to_numpy(np.float64)
        rows.append({"cell_type": cell, "label_rms": float(np.sqrt(np.mean(y ** 2))),
                     "mean_abs": float(np.mean(np.abs(y))), "n_rows": int(len(sub))})
    return pd.DataFrame(rows).set_index("cell_type")


def _validate_pipeline():
    de_path = os.path.join(DATA, "de_train.parquet")
    if not os.path.exists(de_path):
        return pd.DataFrame()
    de = pd.read_parquet(de_path)
    out = []
    for cell, prefix in [("B cells", "validate_B"), ("Myeloid cells", "validate_Myeloid"),
                         ("T cells CD4+", "validate_cd4_row")]:
        rows = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_rows.csv"))
        genes = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_genes.csv")).gene.tolist()
        lab = np.fromfile(os.path.join(DMSO_OUT, prefix + ".bin"),
                          dtype="<f8").reshape(len(rows), len(genes))
        key = {(r.cell_type, r.sm_name): i for i, r in rows.iterrows()}
        sub = de[de.cell_type == cell]
        Y, P = [], []
        for _, r in sub.iterrows():
            k = (r.cell_type, r.sm_name)
            if k in key:
                Y.append(r[genes].to_numpy(np.float64))
                P.append(lab[key[k]])
        if not Y:
            continue
        Y, P = np.asarray(Y), np.asarray(P)
        d = Y - P
        out.append({"cell_type": cell, "n_rows": len(Y),
                    "mean_abs_diff": float(np.abs(d).mean()),
                    "max_abs_diff": float(np.abs(d).max()),
                    "pearson": float(np.mean([np.corrcoef(y, p)[0, 1] for y, p in zip(Y, P)])),
                    "spearman": float(pd.Series([pd.Series(y).corr(pd.Series(p), method="spearman")
                                                 for y, p in zip(Y, P)]).mean()),
                    "slope_median": float(np.median([np.polyfit(p, y, 1)[0] for y, p in zip(Y, P)]))})
    return pd.DataFrame(out)


def _boot_ci(x, rng, n=10000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    bs = x[idx].mean(1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


# --------------------------------------------------------------------------- #
# 3. row-strength-dependent floor (E3.2)
# --------------------------------------------------------------------------- #
CELLS_STRENGTH = {"B cells": dict(prefix="validate_B_stats", null="null_B"),
                  "Myeloid cells": dict(prefix="validate_Myeloid_stats", null="null_Myeloid")}
FACTOR2 = {"B cells": 1.01, "Myeloid cells": 0.96}
TEST_ROWS = {"B cells": 128, "Myeloid cells": 127}


def _sim_var_grid(df, lam_grid, rng, nsim=15000):
    var, mean = np.empty(len(lam_grid)), np.empty(len(lam_grid))
    for i, lam in enumerate(lam_grid):
        tt = stats.nct.rvs(df=df, nc=lam, size=nsim, random_state=rng)
        pp = 2 * stats.t.sf(np.abs(tt), df)
        L = -np.log10(np.maximum(pp, 1e-300)) * np.sign(tt)
        var[i], mean[i] = np.var(L), np.mean(L)
    return mean, var


def floor_by_strength():
    _ensure()
    if not os.path.exists(os.path.join(DMSO_OUT, "validate_B_stats_t.bin")):
        print("no limma stats (validate_*_stats_t.bin); run problem3_limma.R core --save-stats first")
        return
    rng = _rng()
    lam_grid = np.linspace(0.0, 60.0, 241)
    per_row, summary = [], {}
    for cell, cfg in CELLS_STRENGTH.items():
        rows = pd.read_csv(os.path.join(DMSO_OUT, cfg["prefix"] + "_rows.csv"))
        genes = pd.read_csv(os.path.join(DMSO_OUT, cfg["prefix"] + "_genes.csv")).gene.tolist()
        t = np.fromfile(os.path.join(DMSO_OUT, cfg["prefix"] + "_t.bin"),
                        dtype="<f8").reshape(len(rows), len(genes))
        lab = np.fromfile(os.path.join(DMSO_OUT, cfg["prefix"] + ".bin"),
                          dtype="<f8").reshape(len(rows), len(genes))
        df = pd.read_csv(os.path.join(DMSO_OUT, cfg["prefix"] + "_df.csv")).df_total.to_numpy(float)
        df_med = float(np.median(df))
        _, var_grid = _sim_var_grid(df_med, lam_grid, rng)
        null_draws = pd.read_csv(os.path.join(DMSO_OUT, cfg["null"] + "_draws.csv")).rmse_to_zero.to_numpy(float)
        null_floor_mean = float(null_draws.mean())
        null_var = null_floor_mean ** 2
        lam_hat = np.sqrt(np.maximum(t ** 2 - df_med / (df_med - 2.0), 0.0))
        floor_bc = np.empty(len(rows))
        for i in range(len(rows)):
            v = np.interp(lam_hat[i], lam_grid, var_grid)
            floor_bc[i] = np.sqrt(null_var + np.maximum(v - var_grid[0], 0.0).mean())
        out = pd.DataFrame({"cell_type": cell, "sm_name": rows.sm_name,
                            "mean_abs_t": np.abs(t).mean(1),
                            "mean_abs_label": np.abs(lab).mean(1),
                            "rms_label": np.sqrt((lab ** 2).mean(1)),
                            "null_floor": null_floor_mean, "floor_bc": floor_bc,
                            "floor_minus_null": floor_bc - null_floor_mean})
        anchors = out[~out.sm_name.isin(["Dabrafenib", "Belinostat"])].copy()
        med = anchors.mean_abs_label.median()
        out["strength_group"] = np.where(out.sm_name.isin(["Dabrafenib", "Belinostat"]),
                                         "positive_control",
                                         np.where(out.mean_abs_label <= med, "weak", "strong"))
        per_row.append(out)
        weak, strong = out[out.strength_group == "weak"], out[out.strength_group == "strong"]
        summary[cell] = {"df_total_median": df_med, "null_floor": null_floor_mean,
                         "null_ci": [float(np.quantile(null_draws, 0.025)),
                                     float(np.quantile(null_draws, 0.975))],
                         "weak_floor_mean": float(weak.floor_bc.mean()),
                         "weak_floor_range": [float(weak.floor_bc.min()), float(weak.floor_bc.max())],
                         "strong_floor_mean": float(strong.floor_bc.mean()),
                         "strong_floor_range": [float(strong.floor_bc.min()), float(strong.floor_bc.max())],
                         "weak_mean_abs_label": float(weak.mean_abs_label.mean()),
                         "strong_mean_abs_label": float(strong.mean_abs_label.mean()),
                         "factor2_weak_ratio": FACTOR2[cell],
                         "large_model_null": float(null_floor_mean * FACTOR2[cell]),
                         "large_model_weak_floor": float(weak.floor_bc.mean() * FACTOR2[cell])}
    rows_df = pd.concat(per_row, ignore_index=True)
    rows_df.to_csv(os.path.join(DMSO_OUT, "floor_by_strength.csv"), index=False)
    lo = sum(TEST_ROWS[c] * summary[c]["large_model_null"] for c in CELLS_STRENGTH) / sum(TEST_ROWS.values())
    hi = sum(TEST_ROWS[c] * summary[c]["large_model_weak_floor"] for c in CELLS_STRENGTH) / sum(TEST_ROWS.values())
    summary["test_weighted"] = {"rows": TEST_ROWS, "large_model_null_weighted": float(lo),
                                "large_model_weak_floor_weighted": float(hi),
                                "range": [float(lo), float(hi)],
                                "note": "lower = zero-effect row under the large model; "
                                        "upper = weak-anchor non-central floor"}
    with open(os.path.join(DMSO_OUT, "floor_by_strength_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, cell in zip(axes, CELLS_STRENGTH):
        sub = rows_df[rows_df.cell_type == cell]
        for grp, color in [("weak", "#4C72B0"), ("strong", "#C44E52"),
                           ("positive_control", "0.35")]:
            s = sub[sub.strength_group == grp]
            ax.scatter(s.mean_abs_label, s.floor_bc, s=28, color=color, label=grp, alpha=0.85)
        ax.axhline(summary[cell]["null_floor"], color="#55A868", ls="--", lw=1.2,
                   label="DMSO null")
        ax.set_title(cell)
        ax.set_xlabel("mean |label| (anchor row)")
        ax.set_ylabel("mrrmse floor")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "floor_vs_strength.png"), dpi=150)
    plt.close(fig)
    print("test-weighted large-model range:", summary["test_weighted"]["range"])


# --------------------------------------------------------------------------- #
# 4. error decomposition (E3.3)
# --------------------------------------------------------------------------- #
P1 = {"NK cells": "P1__NK_cells.npz", "T cells CD4+": "P1__T_cells_CD4+.npz",
      "T cells CD8+": "P1__T_cells_CD8+.npz",
      "T regulatory cells": "P1__T_regulatory_cells.npz"}
STATS = {"NK cells": "validate_NK_stats", "T cells CD4+": "validate_CD4_stats",
         "T cells CD8+": "validate_CD8_stats", "T regulatory cells": "validate_Treg_stats"}


def _null_floor(cell):
    d = pd.read_csv(os.path.join(DMSO_OUT, PREFIX[cell] + "_draws.csv"))
    return float(d.rmse_to_zero.mean())


def error_decomp():
    _ensure()
    rng = _rng()
    per_row = []
    for cell, fname in P1.items():
        path = os.path.join(ROOT, "results", "predictions", fname)
        if not os.path.exists(path):
            print("skip (missing)", path)
            continue
        z = np.load(path, allow_pickle=True)
        rows = pd.DataFrame(z["rows"], columns=["cell_type", "sm_name"])
        genes = [str(g) for g in z["genes"]]
        y = z["y_test"].astype(np.float64)
        floors, kind, base = _row_floors(cell, genes, rows, rng)
        noise_row = floors ** 2
        models = {k: z[k].astype(np.float64) for k in z.files
                  if k not in ["y_test", "genes", "rows"]}
        models["zeros"] = np.zeros_like(y)
        for model, pred in models.items():
            total, direction, magnitude, noise_used, a = _decompose(y, pred, noise_row)
            per_row.append(pd.DataFrame({
                "cell_type": cell, "model": model, "sm_name": rows.sm_name,
                "total_mse": total, "direction_mse": direction, "magnitude_mse": magnitude,
                "noise_mse": noise_row, "noise_used": noise_used,
                "noise_share": noise_used / total,
                "direction_share": (direction - noise_used) / total,
                "magnitude_share": magnitude / total, "below_floor": total < noise_row,
                "alpha": a, "noise_kind": kind}))
        print(cell, "rows", len(rows), "floors", kind)
    if not per_row:
        print("no P1 predictions under results/predictions/; skip decomposition")
        return
    pr = pd.concat(per_row, ignore_index=True)
    pr.to_csv(os.path.join(DMSO_OUT, "error_decomp_rows.csv"), index=False)
    summary = pd.DataFrame([{"noise_kind": kind, "model": model, **_summarize(sub, rng)}
                            for (kind, model), sub in pr.groupby(["noise_kind", "model"])])
    summary.to_csv(os.path.join(DMSO_OUT, "error_decomp_summary.csv"), index=False)
    by_cell = pd.DataFrame([{"noise_kind": kind, "cell_type": cell, "model": model,
                             **_summarize(sub, rng)}
                            for (kind, cell, model), sub in pr.groupby(["noise_kind", "cell_type", "model"])])
    by_cell.to_csv(os.path.join(DMSO_OUT, "error_decomp_by_cell.csv"), index=False)
    with open(os.path.join(DMSO_OUT, "error_decomp_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary.to_dict(orient="records"),
                   "by_cell": by_cell.to_dict(orient="records")}, f, indent=2, ensure_ascii=False)
    print(summary.round(4).to_string(index=False))

    main_kind = summary.noise_kind.iloc[0]
    show = ["zeros", "drug_mean", "ridge", "krr_rbf_sig", "mlp_torch_wide", "ensemble"]
    sub = summary[(summary.noise_kind == main_kind) & (summary.model.isin(show))].set_index("model")
    sub = sub.loc[[m for m in show if m in sub.index]]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    idx = np.arange(len(sub))
    ax.bar(idx, sub.agg_direction_share, color="#4C72B0", label="direction")
    ax.bar(idx, sub.agg_magnitude_share, bottom=sub.agg_direction_share,
           color="#DD8452", label="magnitude")
    ax.bar(idx, sub.agg_noise_share, bottom=sub.agg_direction_share + sub.agg_magnitude_share,
           color="#55A868", label="noise")
    ax.set_xticks(idx)
    ax.set_xticklabels(sub.index, rotation=20, ha="right")
    ax.set_ylabel("share of total MSE")
    ax.set_title(f"Error decomposition ({main_kind} floor)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "error_decomp_exact.png"), dpi=150)
    plt.close(fig)


def _row_floors(cell, genes, rows, rng):
    base = _null_floor(cell)
    prefix = STATS[cell]
    t_path = os.path.join(DMSO_OUT, prefix + "_t.bin")
    if not os.path.exists(t_path):
        return np.full(len(rows), base), "null", base
    srows = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_rows.csv"))
    sgenes = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_genes.csv")).gene.tolist()
    df = pd.read_csv(os.path.join(DMSO_OUT, prefix + "_df.csv")).df_total.to_numpy(float)
    t = np.fromfile(t_path, dtype="<f8").reshape(len(srows), len(sgenes))
    gidx = {g: i for i, g in enumerate(sgenes)}
    gi = np.array([gidx[g] for g in genes])
    key = {(r.cell_type, r.sm_name): i for i, r in srows.iterrows()}
    lam_grid = np.linspace(0.0, 60.0, 241)
    df_med = float(np.median(df))
    _, var_grid = _sim_var_grid(df_med, lam_grid, rng)
    lam_hat_all = np.sqrt(np.maximum(t[:, gi] ** 2 - df_med / (df_med - 2.0), 0.0))
    floor = np.full(len(rows), base)
    for i, r in rows.reset_index(drop=True).iterrows():
        k = (r.cell_type, r.sm_name)
        if k not in key:
            continue
        v = np.interp(lam_hat_all[key[k]], lam_grid, var_grid)
        floor[i] = np.sqrt(base ** 2 + np.maximum(v - var_grid[0], 0.0).mean())
    return floor, "noncentral", base


def _decompose(y, pred, noise_row):
    total = np.mean((y - pred) ** 2, axis=1)
    denom = np.sum(pred ** 2, axis=1)
    a = np.zeros(len(y))
    nz = denom > 0
    a[nz] = np.sum(y[nz] * pred[nz], axis=1) / denom[nz]
    direction = np.mean((y - a[:, None] * pred) ** 2, axis=1)
    magnitude = np.mean(((a - 1)[:, None] * pred) ** 2, axis=1)
    noise_used = np.minimum(noise_row, direction)
    return total, direction, magnitude, noise_used, a


def _summarize(sub, rng):
    mt = float(sub.total_mse.mean())
    mn = float(sub.noise_used.mean())
    md = float(sub.direction_mse.mean())
    mm = float(sub.magnitude_mse.mean())
    mr = float(np.sqrt(sub.total_mse).mean())
    floor = float(np.sqrt(sub.noise_mse).mean())
    d = np.sqrt(sub.total_mse.to_numpy()) - np.sqrt(sub.noise_mse.to_numpy())
    lo, hi = _boot_ci(d, rng, n=2000)
    return dict(n_rows=int(len(sub)), mrrmse=mr, noise_rmse=floor, excess_mrrmse=mr - floor,
                excess_delta_mean=float(d.mean()), excess_delta_ci_lo=lo,
                excess_delta_ci_hi=hi, total_mse=mt, noise_mse_used=mn,
                direction_mse=md, magnitude_mse=mm, agg_noise_share=mn / mt,
                agg_direction_share=(md - mn) / mt, agg_magnitude_share=mm / mt,
                agg_noise_share_weak=float(np.minimum(sub.noise_mse * 1.15 ** 2,
                                                      sub.direction_mse).mean() / mt),
                agg_direction_share_weak=float((md - np.minimum(sub.noise_mse * 1.15 ** 2,
                                                                sub.direction_mse).mean()) / mt),
                row_noise_share_mean=float(sub.noise_share.mean()),
                row_direction_share_mean=float(sub.direction_share.mean()),
                row_magnitude_share_mean=float(sub.magnitude_share.mean()),
                row_noise_share_median=float(sub.noise_share.median()),
                below_floor=float(sub.below_floor.mean()),
                alpha_median=float(sub.alpha.median()))


# --------------------------------------------------------------------------- #
# 5. leakage checks (E3.4)
# --------------------------------------------------------------------------- #
SHOW = ["zeros", "drug_mean", "pca_ridge", "ridge", "krr_rbf_sig", "mlp_torch_wide", "ensemble"]
N_ROW_PERM, N_GENE_PERM = 50, 20


def leakage():
    _ensure()
    rng = _rng()
    rows = []
    for cell, fname in P1.items():
        path = os.path.join(ROOT, "results", "predictions", fname)
        if not os.path.exists(path):
            continue
        z = np.load(path, allow_pickle=True)
        y = z["y_test"].astype(np.float64)
        noise_mse = _null_floor(cell) ** 2
        models = {k: z[k].astype(np.float64) for k in z.files
                  if k not in ["y_test", "genes", "rows"]}
        models["zeros"] = np.zeros_like(y)
        for model in SHOW:
            if model not in models:
                continue
            pred = models[model]
            base_mr, base_bf = _mrrmse(y, pred), _below(y, pred, noise_mse)
            row_mr, row_bf = [], []
            for _ in range(N_ROW_PERM):
                perm = rng.permutation(len(pred))
                row_mr.append(_mrrmse(y, pred[perm])); row_bf.append(_below(y, pred[perm], noise_mse))
            gene_mr, gene_bf = [], []
            for _ in range(N_GENE_PERM):
                perm = rng.permutation(pred.shape[1])
                gene_mr.append(_mrrmse(y, pred[:, perm])); gene_bf.append(_below(y, pred[:, perm], noise_mse))
            rows.append({"cell_type": cell, "model": model, "mrrmse": base_mr,
                         "below_floor": base_bf, "row_perm_mrrmse": float(np.mean(row_mr)),
                         "row_perm_mrrmse_q05": float(np.quantile(row_mr, 0.05)),
                         "row_perm_mrrmse_q95": float(np.quantile(row_mr, 0.95)),
                         "row_perm_below_floor": float(np.mean(row_bf)),
                         "gene_perm_mrrmse": float(np.mean(gene_mr)),
                         "gene_perm_below_floor": float(np.mean(gene_bf))})
        print(cell, "done")
    if not rows:
        print("no P1 predictions under results/predictions/; skip leakage checks")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DMSO_OUT, "leakage_check.csv"), index=False)
    pooled = (df.groupby("model").agg(n=("mrrmse", "size"), mrrmse=("mrrmse", "mean"),
                                      below_floor=("below_floor", "mean"),
                                      row_perm_mrrmse=("row_perm_mrrmse", "mean"),
                                      row_perm_below_floor=("row_perm_below_floor", "mean"),
                                      gene_perm_mrrmse=("gene_perm_mrrmse", "mean"),
                                      gene_perm_below_floor=("gene_perm_below_floor", "mean"))
              .reset_index())
    z0 = pooled.loc[pooled.model == "zeros", "below_floor"].iloc[0]
    p0, n0 = z0, 514
    pooled["z_vs_zeros"] = np.nan
    for i, r in pooled.iterrows():
        if r.model == "zeros":
            continue
        n, p = 514, r.below_floor
        se = np.sqrt(max(p0 * (1 - p0) / n0 + p * (1 - p) / n, 1e-12))
        pooled.loc[i, "z_vs_zeros"] = (p - p0) / se
    pooled.to_csv(os.path.join(DMSO_OUT, "leakage_check_summary.csv"), index=False)
    control_share = (1 / 45) / (1 / 3 + 1 / 45)
    with open(os.path.join(DMSO_OUT, "leakage_check_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"row_permutations": N_ROW_PERM, "gene_permutations": N_GENE_PERM,
                   "shared_control_variance_share": control_share,
                   "max_floor_reduction_if_control_learned": 1 - np.sqrt(1 - control_share),
                   "pooled": pooled.to_dict(orient="records")}, f, indent=2, ensure_ascii=False)
    print(pooled.round(4).to_string(index=False))


def _mrrmse(y, pred):
    return float(np.sqrt(np.mean((y - pred) ** 2, axis=1)).mean())


def _below(y, pred, noise_mse):
    total = np.mean((y - pred) ** 2, axis=1)
    return float(np.mean(total < noise_mse))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Problem 3: label noise / MRRMSE floor")
    sub = p.add_subparsers(dest="mode", required=True)
    sp = sub.add_parser("pseudobulk"); sp.add_argument("--filter-obs", action="store_true")
    sub.add_parser("norm")
    sub.add_parser("split")
    sub.add_parser("summary")
    sub.add_parser("floor")
    sub.add_parser("decomp")
    sub.add_parser("leakage")
    sub.add_parser("all")
    a = p.parse_args()
    _ensure()
    if a.mode in ("pseudobulk", "all"):
        if a.mode == "all" and os.path.exists(os.path.join(DMSO_OUT, "pseudobulk_counts.bin")):
            print("pseudobulk exists, skip (use 'pseudobulk' to rebuild)")
        else:
            build_well_pseudobulk(getattr(a, "filter_obs", False))
    if a.mode in ("norm", "all"):
        build_norm_pseudobulk()
    if a.mode == "split":
        split_cells()
    if a.mode == "all":
        if os.path.exists(os.path.join(DMSO_OUT, "pseudobulk_counts.bin")):
            split_cells()
        summary(); floor_by_strength(); error_decomp(); leakage()
    if a.mode == "summary":
        summary()
    if a.mode == "floor":
        floor_by_strength()
    if a.mode == "decomp":
        error_decomp()
    if a.mode == "leakage":
        leakage()
    if a.mode in ("pseudobulk", "split", "all"):
        print("\nR steps:")
        print("  Rscript problem3_limma.R core --counts outputs/dmso_null/pseudobulk_counts.bin "
              "--meta outputs/dmso_null/pseudobulk_meta.csv --genes outputs/dmso_null/pseudobulk_genes.csv "
              "--out outputs/dmso_null/validate_B_stats --design percell "
              "--covariates 'plate_name + row' --cell 'B cells' --save-stats")
        print("  Rscript problem3_limma.R null --cell-dir outputs/dmso_null/cells/B_cells "
              "--draws 100 --out outputs/dmso_null/null_B --seed 1 --ncores 8")


if __name__ == "__main__":
    main()
