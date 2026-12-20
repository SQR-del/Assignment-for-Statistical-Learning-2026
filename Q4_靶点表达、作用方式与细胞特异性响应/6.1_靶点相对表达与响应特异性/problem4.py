"""Problem 4 — can cell-type-specific responses be explained by target expression?

Consolidated, single-file implementation of the former ``te_common.py``,
``assoc.py`` and ``01_targets.py`` ... ``09_figures.py``.

Subcommands
-----------
  targets       build the curated drug -> target-gene annotation
  baseline      per-cell-type DMSO baseline logCPM (from normpseudobulk)
  response      variance decomposition -> strength / specificity tables
  assoc         target expression vs response strength / specificity
  permutation   N1 drug-target, N2 matched-gene, N3 response permutations
  pairwise      shared-target drug pairs have more similar specificity
  axl           6-cell anchor analysis + AXL/Myeloid positive control
  robustness    sensitivity checks for the 4-cell association
  figures       fig1 ... fig8
  all           run every step above

Reproduce: ``python problem4.py all`` (needs ``data/de_train.parquet`` and the
DMSO baseline produced by ``problem3.py norm`` or the archived
``limma/outputs/normpseudobulk_long.parquet``).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
try:  # 修订：服务器无 statsmodels 时跳过 OLS 附表（不属于主统计量）
    import statsmodels.formula.api as smf
except ImportError:
    smf = None
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(HERE, "outputs")
FIG = os.path.join(OUT, "figures")
SEED = 20261001
SEED_PAIR = 20261002
SEED_AXL = 20261003

CELLS = ["T cells CD4+", "T regulatory cells", "T cells CD8+", "NK cells",
         "B cells", "Myeloid cells"]
FULL = CELLS[:4]
SHORT = {"T cells CD4+": "CD4+", "T regulatory cells": "Treg", "T cells CD8+": "CD8+",
         "NK cells": "NK", "B cells": "B", "Myeloid cells": "Myeloid"}


# =========================================================================== #
# shared helpers
# =========================================================================== #
def _ensure():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)


def load_de(drop_controls=True):
    df = pd.read_parquet(os.path.join(DATA, "de_train.parquet"))
    if drop_controls:
        df = df[~df.control].reset_index(drop=True)
    return df


def load_targets():
    return pd.read_csv(os.path.join(OUT, "target_annotation.csv"), encoding="utf-8")


def load_baseline_long():
    return pd.read_parquet(os.path.join(OUT, "baseline_logcpm.parquet"))


def baseline_matrix(cells=None):
    long = load_baseline_long()
    if cells is not None:
        long = long[long.cell_type.isin(cells)]
    wide = long.pivot(index="gene", columns="cell_type", values="logcpm")
    if cells is not None:
        wide = wide[cells]
    return wide.dropna(axis=0)


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def partial_spearman_control(a, b, control):
    a, b, c = map(lambda x: stats.rankdata(np.asarray(x, float)), (a, b, control))
    def resid(y, x):
        X = np.column_stack([np.ones_like(x), x])
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    ra, rb = resid(a, c), resid(b, c)
    return float(np.corrcoef(ra, rb)[0, 1])


# =========================================================================== #
# 1. target annotation
# =========================================================================== #
TARGETS = {
    # kinase / signalling
    "ABT-199 (GDC-0199)": (["BCL2"], "BCL2 inhibitor", "high"),
    "ABT737": (["BCL2", "BCL2L1"], "BCL2/BCL-xL inhibitor", "high"),
    "AMD-070 (hydrochloride)": (["CXCR4"], "CXCR4 antagonist", "high"),
    "AT 7867": (["AKT1", "AKT2", "AKT3", "PRKACA"], "AKT/PKA inhibitor", "high"),
    "AT13387": (["HSP90AA1", "HSP90AB1"], "HSP90 inhibitor", "high"),
    "AVL-292": (["BTK"], "BTK inhibitor", "high"),
    "AZ628": (["BRAF", "RAF1"], "RAF inhibitor", "high"),
    "AZD-8330": (["MAP2K1", "MAP2K2"], "MEK inhibitor", "high"),
    "AZD3514": (["AR"], "androgen receptor downregulator", "high"),
    "AZD4547": (["FGFR1", "FGFR2", "FGFR3"], "FGFR inhibitor", "high"),
    "BAY 61-3606": (["SYK"], "SYK inhibitor", "high"),
    "BI-D1870": (["RPS6KA1", "RPS6KA3"], "RSK inhibitor", "high"),
    "BMS-265246": (["CDK1", "CDK2"], "CDK1/2 inhibitor", "medium"),
    "BMS-387032": (["CDK2", "CDK7", "CDK9"], "CDK inhibitor", "high"),
    "BMS-536924": (["IGF1R", "INSR"], "IGF1R/IR inhibitor", "high"),
    "BMS-777607": (["MET", "AXL", "TYRO3"], "MET/AXL/TYRO3 inhibitor", "high"),
    "BX 912": (["PDPK1"], "PDK1 inhibitor", "high"),
    "Bosutinib": (["ABL1", "SRC"], "ABL/SRC inhibitor", "high"),
    "CC-401": (["MAPK8", "MAPK9"], "JNK inhibitor", "high"),
    "CGP 60474": (["CDK1", "CDK2", "CDK4"], "CDK inhibitor", "medium"),
    "CHIR-99021": (["GSK3B", "GSK3A"], "GSK3 inhibitor", "high"),
    "Cabozantinib": (["MET", "AXL", "RET"], "MET/AXL/RET inhibitor", "high"),
    "Canertinib": (["EGFR", "ERBB2"], "pan-ERBB inhibitor", "high"),
    "Ceritinib": (["ALK", "IGF1R", "INSR"], "ALK inhibitor", "high"),
    "CEP-37440": (["PTK2", "ALK"], "FAK/ALK inhibitor", "medium"),
    "Crizotinib": (["ALK", "MET", "ROS1"], "ALK/MET/ROS1 inhibitor", "high"),
    "Dactolisib": (["PIK3CA", "PIK3CB", "PIK3CD", "MTOR"], "PI3K/mTOR inhibitor", "high"),
    "Dasatinib": (["ABL1", "SRC", "KIT", "PDGFRB"], "multi-kinase (ABL/SRC) inhibitor", "high"),
    "Defactinib": (["PTK2"], "FAK inhibitor", "high"),
    "Dovitinib": (["FLT3", "KDR", "FGFR1", "PDGFRA"], "multi-kinase inhibitor", "high"),
    "Foretinib": (["MET", "AXL", "KDR"], "MET/AXL/VEGFR inhibitor", "high"),
    "GLPG0634": (["JAK1"], "JAK1 inhibitor", "high"),
    "GO-6976": (["PRKCA", "PRKCB"], "PKC inhibitor", "high"),
    "GSK-1070916": (["AURKB", "AURKC"], "Aurora-B/C inhibitor", "high"),
    "GSK256066": (["PDE4B"], "PDE4 inhibitor", "high"),
    "GW843682X": (["PLK1", "PLK3"], "PLK inhibitor", "high"),
    "Ganetespib (STA-9090)": (["HSP90AA1", "HSP90AB1"], "HSP90 inhibitor", "high"),
    "HMN-214": (["PLK1"], "PLK1 inhibitor", "medium"),
    "I-BET151": (["BRD2", "BRD3", "BRD4"], "BET bromodomain inhibitor", "high"),
    "IKK Inhibitor VII": (["IKBKE", "TBK1"], "IKKepsilon/TBK1 inhibitor", "medium"),
    "IMD-0354": (["IKBKB"], "IKKbeta inhibitor", "high"),
    "Idelalisib": (["PIK3CD", "PIK3CG"], "PI3Kdelta inhibitor", "high"),
    "Imatinib": (["ABL1", "KIT", "PDGFRA", "PDGFRB"], "ABL/KIT/PDGFR inhibitor", "high"),
    "K-02288": (["ACVR1", "ACVR1B", "BMPR1A"], "ALK2/3/6 inhibitor", "high"),
    "LDN 193189": (["ACVR1", "ACVR1B", "BMPR1A"], "ALK2/3/6 inhibitor", "high"),
    "LY2090314": (["GSK3A", "GSK3B"], "GSK3 inhibitor", "high"),
    "Lapatinib": (["EGFR", "ERBB2"], "EGFR/ERBB2 inhibitor", "high"),
    "MGCD-265": (["MET", "AXL", "KDR"], "MET/AXL/VEGFR inhibitor", "high"),
    "MK-5108": (["AURKA"], "Aurora-A inhibitor", "high"),
    "Masitinib": (["KIT", "PDGFRA"], "KIT/PDGFR inhibitor", "high"),
    "Midostaurin": (["FLT3", "PRKCA", "PRKCB"], "FLT3/PKC inhibitor", "high"),
    "Mubritinib (TAK 165)": (["ERBB2"], "ERBB2 inhibitor", "high"),
    "Navitoclax": (["BCL2", "BCL2L1"], "BCL2/BCL-xL inhibitor", "high"),
    "Nilotinib": (["ABL1", "KIT", "PDGFRA"], "ABL/KIT/PDGFR inhibitor", "high"),
    "OSI-930": (["KIT", "KDR"], "KIT/VEGFR inhibitor", "high"),
    "PD-0325901": (["MAP2K1", "MAP2K2"], "MEK inhibitor", "high"),
    "PF-03814735": (["AURKA", "AURKB"], "Aurora inhibitor", "high"),
    "PF-04691502": (["PIK3CA", "PIK3CB", "MTOR"], "PI3K/mTOR inhibitor", "high"),
    "PRT-062607": (["SYK"], "SYK inhibitor", "high"),
    "Palbociclib": (["CDK4", "CDK6"], "CDK4/6 inhibitor", "high"),
    "Quizartinib": (["FLT3"], "FLT3 inhibitor", "high"),
    "R428": (["AXL"], "AXL inhibitor", "high"),
    "RG7090": (["GRM5"], "mGluR5 antagonist", "high"),
    "RG7112": (["MDM2"], "MDM2 inhibitor", "high"),
    "RVX-208": (["BRD4"], "BET bromodomain inhibitor", "medium"),
    "Ruxolitinib": (["JAK1", "JAK2"], "JAK1/2 inhibitor", "high"),
    "SB525334": (["TGFBR1"], "ALK5/TGFbetaR inhibitor", "high"),
    "SLx-2119": (["ROCK2"], "ROCK2 inhibitor", "high"),
    "Saracatinib": (["SRC", "ABL1"], "SRC/ABL inhibitor", "high"),
    "Selumetinib": (["MAP2K1", "MAP2K2"], "MEK inhibitor", "high"),
    "Sgc-cbp30": (["CREBBP", "EP300"], "CBP/p300 bromodomain inhibitor", "high"),
    "Sunitinib": (["KDR", "FLT3", "KIT", "PDGFRA"], "multi-kinase inhibitor", "high"),
    "TGX 221": (["PIK3CB", "PIK3CD"], "PI3Kbeta/delta inhibitor", "high"),
    "TIE2 Kinase Inhibitor": (["TEK"], "TIE2 inhibitor", "medium"),
    "TL_HRAS26": (["HRAS"], "RAS inhibitor", "low"),
    "TPCA-1": (["IKBKB"], "IKKbeta inhibitor", "high"),
    "TR-14035": (["ITGA4", "ITGB7"], "alpha4beta7 integrin antagonist", "high"),
    "Tamatinib": (["SYK"], "SYK inhibitor", "high"),
    "Tivantinib": (["MET"], "MET inhibitor", "high"),
    "Tivozanib": (["KDR", "FLT1", "FLT4"], "VEGFR inhibitor", "high"),
    "Trametinib": (["MAP2K1", "MAP2K2"], "MEK inhibitor", "high"),
    "Vandetanib": (["EGFR", "KDR", "RET"], "EGFR/VEGFR/RET inhibitor", "high"),
    "YK 4-279": (["EWSR1", "FLI1"], "EWS-FLI1 inhibitor", "medium"),
    # epigenetics
    "Azacitidine": (["DNMT1"], "DNMT inhibitor", "high"),
    "Decitabine": (["DNMT1"], "DNMT inhibitor", "high"),
    "Resminostat": (["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "HDAC inhibitor", "high"),
    "Ricolinostat": (["HDAC6"], "HDAC6 inhibitor", "high"),
    "Scriptaid": (["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "HDAC inhibitor", "high"),
    "Vorinostat": (["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "HDAC inhibitor", "high"),
    "Belinostat": (["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "HDAC inhibitor", "high"),
    # proteasome / proteostasis
    "CEP-18770 (Delanzomib)": (["PSMB5"], "proteasome inhibitor", "high"),
    "MLN 2238": (["PSMB5"], "proteasome inhibitor", "high"),
    "Oprozomib (ONX 0912)": (["PSMB5"], "proteasome inhibitor", "high"),
    "Tosedostat": (["LAP3", "ANPEP"], "aminopeptidase inhibitor", "medium"),
    "Tipifarnib": (["FNTA", "FNTB"], "farnesyltransferase inhibitor", "high"),
    "Disulfiram": (["ALDH1A1", "DBH"], "ALDH/DBH inhibitor", "medium"),
    "FK 866": (["NAMPT"], "NAMPT inhibitor", "high"),
    # cell cycle / cytoskeleton
    "Alvocidib": (["CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "CDK9"], "CDK inhibitor", "high"),
    "Colchicine": (["TUBB", "TUBA1A"], "microtubule inhibitor", "high"),
    "Ixabepilone": (["TUBB"], "microtubule stabilizer", "high"),
    "HYDROXYUREA": (["RRM1", "RRM2"], "ribonucleotide reductase inhibitor", "high"),
    "Doxorubicin": (["TOP2A", "TOP2B"], "topoisomerase II inhibitor", "high"),
    "Topotecan": (["TOP1"], "topoisomerase I inhibitor", "high"),
    # metabolic / other enzymes
    "Alogliptin": (["DPP4"], "DPP4 inhibitor", "high"),
    "Linagliptin": (["DPP4"], "DPP4 inhibitor", "high"),
    "Atorvastatin": (["HMGCR"], "HMGCR inhibitor", "high"),
    "Pitavastatin Calcium": (["HMGCR"], "HMGCR inhibitor", "high"),
    "Methotrexate": (["DHFR"], "DHFR inhibitor", "high"),
    "Ketoconazole": (["CYP51A1", "CYP3A4"], "CYP inhibitor", "high"),
    "Clotrimazole": (["CYP51A1"], "CYP51 inhibitor", "medium"),
    "Perhexiline": (["CPT1A"], "CPT1 inhibitor", "high"),
    "Riociguat": (["GUCY1A1", "GUCY1B1"], "soluble guanylate cyclase stimulator", "high"),
    "Colforsin": (["ADCY1"], "adenylyl cyclase activator", "medium"),
    "Proscillaridin A;Proscillaridin-A": (["ATP1A1"], "Na+/K+-ATPase inhibitor", "high"),
    # nuclear receptors / GPCRs / transporters
    "Flutamide": (["AR"], "androgen receptor antagonist", "high"),
    "Mometasone Furoate": (["NR3C1"], "glucocorticoid receptor agonist", "high"),
    "Prednisolone": (["NR3C1"], "glucocorticoid receptor agonist", "high"),
    "Raloxifene": (["ESR1"], "estrogen receptor modulator", "high"),
    "Tacalcitol": (["VDR"], "vitamin D receptor agonist", "high"),
    "O-Demethylated Adapalene": (["RARA", "RARB"], "retinoic acid receptor agonist", "medium"),
    "Buspirone": (["HTR1A"], "5-HT1A agonist", "high"),
    "Clomipramine": (["SLC6A4", "SLC6A2"], "serotonin/noradrenaline reuptake inhibitor", "high"),
    "Protriptyline": (["SLC6A2", "SLC6A4"], "noradrenaline reuptake inhibitor", "high"),
    "Nefazodone": (["HTR2A", "SLC6A4"], "5-HT2A antagonist / SRI", "high"),
    "Chlorpheniramine": (["HRH1"], "H1 antihistamine", "high"),
    "Clemastine": (["HRH1"], "H1 antihistamine", "high"),
    "Desloratadine": (["HRH1"], "H1 antihistamine", "high"),
    "Penfluridol": (["DRD2"], "dopamine receptor antagonist", "medium"),
    "Amiodarone": (["KCNH2"], "ion-channel blocker", "medium"),
    "Vanoxerine": (["SLC6A3"], "dopamine transporter inhibitor", "high"),
    "Vardenafil": (["PDE5A"], "PDE5 inhibitor", "high"),
    "SCH-58261": (["ADORA2A"], "adenosine A2A antagonist", "high"),
    "Phenylbutazone": (["PTGS1", "PTGS2"], "COX inhibitor", "high"),
    "Pomalidomide": (["CRBN"], "cereblon modulator", "high"),
    "Porcn Inhibitor III": (["PORCN"], "Porcupine inhibitor", "high"),
    "Dabrafenib": (["BRAF", "RAF1"], "BRAF inhibitor", "high"),
    # no reliable human target
    "5-(9-Isopropyl-8-methyl-2-morpholino-9H-purin-6-yl)pyrimidin-2-amine": ([], "unannotated", "low"),
    "BAY 87-2243": ([], "HIF-1/complex-I context, target unresolved", "low"),
    "CGM-097": ([], "unannotated", "low"),
    "IN1451": ([], "unannotated", "low"),
    "Isoniazid": ([], "anti-mycobacterial (KatG), no human target", "low"),
    "Lamivudine": ([], "antiviral (viral RT), no human target", "low"),
    "Oxybenzone": ([], "UV filter, no defined human target", "low"),
    "RN-486": ([], "unannotated", "low"),
    "STK219801": ([], "unannotated", "low"),
    "UNII-BXU45ZH6LI": ([], "unannotated", "low"),
}


def step_targets():
    _ensure()
    df = load_de(drop_controls=False)
    drugs = sorted(df["sm_name"].unique())
    missing = [d for d in drugs if d not in TARGETS]
    if missing:
        raise SystemExit("drugs without annotation entry: %s" % missing)
    genes = [c for c in df.columns if c not in
             ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
    geneset = set(genes)
    rows = []
    for d in drugs:
        tg, moa, conf = TARGETS[d]
        tg = list(dict.fromkeys(tg))
        matched = [g for g in tg if g in geneset]
        rows.append(dict(sm_name=d, target_symbols=";".join(tg),
                         matched_symbols=";".join(matched), n_targets=len(tg),
                         matched=len(matched), moa=moa, source="curated", confidence=conf))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "target_annotation.csv"), index=False, encoding="utf-8")
    ann = out[out.n_targets > 0]
    eff = out[out.matched > 0]
    cov = dict(n_drugs=int(len(out)), n_annotated=int(len(ann)),
               n_unannotated=int((out.n_targets == 0).sum()), n_effective=int(len(eff)),
               coverage_effective=float(len(eff) / len(out)),
               coverage=float(len(ann) / len(out)),
               n_target_genes_total=int(out.n_targets.sum()),
               n_matched_total=int(out.matched.sum()),
               match_rate=float(out.matched.sum() / max(out.n_targets.sum(), 1)),
               unannotated=sorted(out.loc[out.n_targets == 0, "sm_name"].tolist()),
               annotated_but_no_matched_gene=sorted(
                   out.loc[(out.n_targets > 0) & (out.matched == 0), "sm_name"].tolist()),
               genes_not_in_label=sorted({g for d in drugs for g in TARGETS[d][0]
                                          if g not in geneset}))
    with open(os.path.join(OUT, "target_coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, indent=2, ensure_ascii=False)
    print(json.dumps(cov, indent=2, ensure_ascii=False))


def target_dict():
    t = load_targets()
    out = {}
    for _, r in t.iterrows():
        syms = [] if pd.isna(r["matched_symbols"]) else str(r["matched_symbols"]).split(";")
        out[r["sm_name"]] = [s for s in syms if s]
    return out


# =========================================================================== #
# 2. baseline
# =========================================================================== #
def step_baseline(norm_path=None):
    _ensure()
    import duckdb
    norm_path = norm_path or os.path.join(ROOT, "data_analysis", "limma", "outputs",
                                          "normpseudobulk_long.parquet")
    long_path = os.path.join(OUT, "baseline_logcpm.parquet")
    con = duckdb.connect()
    con.execute(f"""
        COPY (
            WITH per_donor AS (
                SELECT cell_type, donor_id, gene,
                       avg(ln(norm_sum + 1.0) / ln(2.0)) AS logcpm
                FROM read_parquet('{norm_path.replace(os.sep, "/")}')
                WHERE control AND sm_name = 'Dimethyl Sulfoxide'
                GROUP BY 1, 2, 3
            )
            SELECT cell_type, gene, avg(logcpm) AS logcpm,
                   stddev_samp(logcpm) AS donor_sd, count(*) AS n_donor
            FROM per_donor GROUP BY 1, 2
        ) TO '{long_path.replace(os.sep, "/")}' (FORMAT PARQUET)
    """)
    long = pd.read_parquet(long_path)
    wide = long.pivot(index="gene", columns="cell_type", values="logcpm")[CELLS]
    wide.to_csv(os.path.join(OUT, "baseline_wide.csv"), encoding="utf-8")
    print("baseline rows:", len(long), "| genes:", wide.shape[0])


# =========================================================================== #
# 3. response decomposition
# =========================================================================== #
def step_response():
    _ensure()
    df = load_de(drop_controls=True)
    genes = [c for c in df.columns if c not in
             ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
    G = len(genes)
    Yall = df[genes].to_numpy(np.float64)
    pd.DataFrame({"cell_type": df["cell_type"].to_numpy(),
                  "sm_name": df["sm_name"].to_numpy(),
                  "strength": np.abs(Yall).mean(axis=1),
                  "rms": np.sqrt((Yall ** 2).mean(axis=1))}).to_csv(
        os.path.join(OUT, "strength_all.csv"), index=False, encoding="utf-8")

    sub = df[df.cell_type.isin(FULL)].copy()
    chem = sub[["sm_name", "cell_type"]].drop_duplicates()
    counts = chem.groupby("sm_name")["cell_type"].nunique()
    drugs = sorted(counts[counts == len(FULL)].index)
    print(f"balanced design: {len(FULL)} cells x {len(drugs)} drugs x {G} genes")
    Y = np.zeros((len(FULL), len(drugs), G), np.float32)
    key = {(c, d): i for i, (c, d) in enumerate(zip(sub.cell_type, sub.sm_name))}
    vals = sub[genes].to_numpy(np.float32)
    for ci, c in enumerate(FULL):
        for di, d in enumerate(drugs):
            Y[ci, di] = vals[key[(c, d)]]
    grand = Y.mean(axis=(0, 1))
    cellmean = Y.mean(axis=1)
    drugmean = Y.mean(axis=0)
    R = Y - cellmean[:, None, :] - drugmean[None, :, :] + grand[None, None, :]
    strength = np.abs(Y).mean(axis=2)
    spec = np.sqrt((R ** 2).mean(axis=2))
    cell_dev = Y - cellmean[:, None, :]
    specrel = spec / (np.sqrt((cell_dev ** 2).mean(axis=2)) + 1e-9)
    top_spec = spec.argmax(axis=0)
    rows = []
    for ci, c in enumerate(FULL):
        for di, d in enumerate(drugs):
            rows.append(dict(cell_type=c, sm_name=d, strength=float(strength[ci, di]),
                             spec=float(spec[ci, di]), specrel=float(specrel[ci, di]),
                             is_max_spec=bool(top_spec[di] == ci)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "specificity.csv"), index=False, encoding="utf-8")
    np.savez_compressed(os.path.join(OUT, "interaction_resid.npz"), R=R,
                        cells=np.array(FULL), drugs=np.array(drugs), genes=np.array(genes))
    print("spec mean by cell:")
    print(pd.Series(spec.mean(axis=1), index=FULL).to_string())


# =========================================================================== #
# 4. association
# =========================================================================== #
def load_spec():
    return pd.read_csv(os.path.join(OUT, "specificity.csv"), encoding="utf-8")


def target_expr_table(agg="max", cells=FULL, baseline=None, spec=None, tdict=None):
    if baseline is None:
        baseline = baseline_matrix(cells)
    if spec is None:
        spec = load_spec()
    if tdict is None:
        tdict = target_dict()
    spec = spec[spec.cell_type.isin(cells)].copy()
    rows = []
    for drug, genes in tdict.items():
        g = [x for x in genes if x in baseline.index]
        if not g:
            continue
        sub = baseline.loc[g, cells]
        E = (sub.max(axis=0) if agg == "max" else sub.mean(axis=0)).astype(float)
        sd = E.std(ddof=0)
        Z = (E - E.mean()) / sd if sd > 0 else pd.Series(0.0, index=cells)
        for c in cells:
            rows.append(dict(sm_name=drug, cell_type=c, E=float(E[c]), Z=float(Z[c]),
                             n_target=len(g), target_genes=";".join(g)))
    return pd.DataFrame(rows).merge(
        spec[["sm_name", "cell_type", "spec", "specrel", "strength"]],
        on=["sm_name", "cell_type"], how="inner")


def pooled_stats(df):
    d = df.dropna(subset=["Z", "spec", "strength"])
    res = {"rho_spec": spearman(d["Z"], d["spec"]),
           "rho_specrel": spearman(d["Z"], d["specrel"]),
           "rho_strength": spearman(d["Z"], d["strength"]),
           "partial_spec": partial_spearman_control(d["Z"], d["spec"], d["strength"]),
           "partial_specrel": partial_spearman_control(d["Z"], d["specrel"], d["strength"])}
    dd = d.copy()
    for col in ["Z", "spec", "specrel"]:
        dd[col] = dd[col] - dd.groupby("sm_name")[col].transform("mean")
    res["within_rho_spec"] = spearman(dd["Z"], dd["spec"])
    res["within_rho_specrel"] = spearman(dd["Z"], dd["specrel"])
    conc = []
    for _, g in d.groupby("sm_name"):
        if len(g) < 2 or g["Z"].std() == 0:
            continue
        conc.append(int(g.loc[g["Z"].idxmax(), "cell_type"] == g.loc[g["spec"].idxmax(), "cell_type"]))
    res["top1_concordance"] = float(np.mean(conc)) if conc else np.nan
    res["n_drugs"] = int(d["sm_name"].nunique())
    res["n_pairs"] = int(len(d))
    return res


def per_drug_stats(df):
    rows = []
    for drug, g in df.groupby("sm_name"):
        if len(g) < 3 or g["Z"].std() == 0 or g["spec"].std() == 0:
            continue
        rows.append(dict(sm_name=drug, rho_spec=spearman(g["Z"], g["spec"]),
                         rho_specrel=spearman(g["Z"], g["specrel"]),
                         rho_strength=spearman(g["Z"], g["strength"]),
                         top1=int(g.loc[g["Z"].idxmax(), "cell_type"] ==
                                  g.loc[g["spec"].idxmax(), "cell_type"])))
    return pd.DataFrame(rows)


def _fit_models(df, out_rows):
    if smf is None:
        return
    d = df.dropna(subset=["Z", "spec", "specrel", "strength"]).copy()
    for lhs in ["spec", "specrel"]:
        m = smf.ols(f"{lhs} ~ Z + strength + C(cell_type)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["sm_name"]})
        for term in ["Z", "strength"]:
            out_rows.append(dict(analysis="ols_cluster", metric=lhs, term=term,
                                 coef=float(m.params[term]), se=float(m.bse[term]),
                                 p=float(m.pvalues[term]), n=int(m.nobs)))
        dd = d.copy()
        for col in [lhs, "Z"]:
            dd[col] = dd[col] - dd.groupby("sm_name")[col].transform("mean")
        m2 = smf.ols(f"{lhs} ~ Z", data=dd).fit(
            cov_type="cluster", cov_kwds={"groups": dd["sm_name"]})
        out_rows.append(dict(analysis="ols_within_drug", metric=lhs, term="Z",
                             coef=float(m2.params["Z"]), se=float(m2.bse["Z"]),
                             p=float(m2.pvalues["Z"]), n=int(m2.nobs)))


def step_assoc():
    _ensure()
    spec = load_spec()
    tables, rows = {}, []
    for agg in ["max", "mean"]:
        tab = target_expr_table(agg=agg, cells=FULL, spec=spec)
        tables[agg] = tab
        tab.to_csv(os.path.join(OUT, f"assoc_table_{agg}.csv"), index=False, encoding="utf-8")
        st = pooled_stats(tab)
        for k, v in st.items():
            rows.append(dict(analysis=f"pooled_{agg}", metric=k, value=v, n=st["n_pairs"]))
        print(f"agg={agg}: drugs={st['n_drugs']} pairs={st['n_pairs']} rho_spec={st['rho_spec']:+.4f}")
    d = tables["max"].dropna(subset=["Z", "spec"])
    r, p = stats.spearmanr(d["Z"], d["spec"])
    r2, p2 = stats.spearmanr(d["Z"], d["specrel"])
    r3, p3 = stats.spearmanr(d["Z"], d["strength"])
    for name, rr, pp in [("rho_spec_analytic", r, p), ("rho_specrel_analytic", r2, p2),
                         ("rho_strength_analytic", r3, p3)]:
        rows.append(dict(analysis="analytic", metric=name, value=float(rr), p=float(pp), n=len(d)))
    st = pooled_stats(tables["max"])
    k = int(round(st["top1_concordance"] * st["n_drugs"]))
    bt = stats.binomtest(k, st["n_drugs"], 1 / len(FULL))
    rows.append(dict(analysis="top1_binomial", metric="p", value=float(bt.pvalue), n=st["n_drugs"]))
    _fit_models(tables["max"], rows)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "association_results.csv"), index=False, encoding="utf-8")
    per_drug_stats(tables["max"]).to_csv(os.path.join(OUT, "per_drug_assoc.csv"), index=False, encoding="utf-8")
    print(f"top1 {st['top1_concordance']:.3f} ({k}/{st['n_drugs']}), binom p={bt.pvalue:.4g}")


# =========================================================================== #
# 5. permutation
# =========================================================================== #
NPERM = 5000


def _as_matrices(tab, tdict):
    tab = tab.dropna(subset=["Z", "spec", "specrel", "strength"])
    cnt = tab.groupby("sm_name").size()
    keep = cnt[cnt == len(FULL)].index
    tab = tab[tab.sm_name.isin(keep)]
    piv = {col: tab.pivot(index="sm_name", columns="cell_type", values=col)[FULL]
           for col in ["Z", "spec", "specrel", "strength"]}
    drugs = piv["Z"].index.to_numpy()
    arrs = {k: v.to_numpy(float) for k, v in piv.items()}
    return drugs, arrs, [tdict[d] for d in drugs]


def _stats_from(Z, S, R, W):
    z, s = Z.ravel(), S.ravel()
    return {
        "rho_spec": spearman(z, s), "rho_specrel": spearman(z, R.ravel()),
        "rho_strength": spearman(z, W.ravel()),
        "partial_spec": _partial(z, s, W.ravel()),
        "partial_specrel": _partial(z, R.ravel(), W.ravel()),
        "within_rho_spec": spearman((Z - Z.mean(1, keepdims=True)).ravel(),
                                    (S - S.mean(1, keepdims=True)).ravel()),
        "within_rho_specrel": spearman((Z - Z.mean(1, keepdims=True)).ravel(),
                                       (R - R.mean(1, keepdims=True)).ravel()),
        "top1": float(np.mean(Z.argmax(1) == S.argmax(1)))}


def _partial(a, b, c):
    a, b, c = stats.rankdata(a), stats.rankdata(b), stats.rankdata(c)
    def res(y, x):
        X = np.column_stack([np.ones_like(x), x])
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(res(a, c), res(b, c))[0, 1])


def _z_from_genelists(gene_lists, B, gidx):
    Z = np.empty((len(gene_lists), B.shape[1]))
    for i, gl in enumerate(gene_lists):
        idx = [gidx[g] for g in gl if g in gidx]
        if not idx:
            Z[i] = 0.0
            continue
        E = B[idx].max(0)
        sd = E.std()
        Z[i] = (E - E.mean()) / sd if sd > 0 else 0.0
    return Z


def _perm_p(null, obs, direction="two-sided"):
    null = np.asarray(null, float)
    if direction == "two-sided":
        ext = np.abs(null - np.nanmean(null))
        return float((1 + np.sum(ext >= abs(obs - np.nanmean(null)))) / (len(null) + 1))
    if direction == "greater":
        return float((1 + np.sum(null >= obs)) / (len(null) + 1))
    return float((1 + np.sum(null <= obs)) / (len(null) + 1))


def step_permutation():
    _ensure()
    rng = np.random.default_rng(SEED)
    spec = load_spec()
    tdict = target_dict()
    tab = target_expr_table(agg="max", cells=FULL, spec=spec, tdict=tdict)
    drugs, arrs, gene_lists = _as_matrices(tab, tdict)
    Z, S, R, W = arrs["Z"], arrs["spec"], arrs["specrel"], arrs["strength"]
    base = baseline_matrix(FULL)
    B = base.to_numpy(float)
    gidx = {g: i for i, g in enumerate(base.index)}
    gene_lists = [[g for g in gl if g in gidx] for gl in gene_lists]
    obs = _stats_from(Z, S, R, W)
    print("balanced drugs:", len(drugs))

    null1 = {k: [] for k in obs}
    order = np.arange(len(drugs))
    for _ in range(NPERM):
        gl = [gene_lists[j] for j in rng.permutation(order)]
        st = _stats_from(_z_from_genelists(gl, B, gidx), S, R, W)
        for k in null1:
            null1[k].append(st[k])
    mean_e, var_e = B.mean(1), B.var(1)
    qm = np.nan_to_num(pd.qcut(mean_e, 5, labels=False, duplicates="drop").astype(float), nan=0).astype(int)
    qv = np.nan_to_num(pd.qcut(var_e, 5, labels=False, duplicates="drop").astype(float), nan=0).astype(int)
    strata = qm * 10 + qv
    pools = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    null2 = {k: [] for k in obs}
    for _ in range(NPERM):
        gl = [[int(rng.choice(pools[strata[gidx[g]]])) for g in genes] for genes in gene_lists]
        gl = [[base.index[j] for j in g] for g in gl]
        st = _stats_from(_z_from_genelists(gl, B, gidx), S, R, W)
        for k in null2:
            null2[k].append(st[k])
    null3 = {k: [] for k in obs}
    for _ in range(NPERM):
        perm = rng.permutation(order)
        st = _stats_from(Z, S[perm], R[perm], W[perm])
        for k in null3:
            null3[k].append(st[k])

    rows = []
    for k, o in obs.items():
        for name, null in [("N1_target_perm", null1), ("N2_matched_genes", null2),
                           ("N3_response_perm", null3)]:
            arr = np.array(null[k], float)
            rows.append(dict(stat=k, null=name, obs=o, null_mean=float(np.nanmean(arr)),
                             null_sd=float(np.nanstd(arr)),
                             p_two=_perm_p(arr, o, "two-sided"),
                             p_greater=_perm_p(arr, o, "greater"),
                             p_less=_perm_p(arr, o, "less")))
    res = pd.DataFrame(rows)
    res["q_two"] = np.nan
    for name, g in res.groupby("null"):
        res.loc[g.index, "q_two"] = bh_fdr(g["p_two"].values)
    res.to_csv(os.path.join(OUT, "permutation_results.csv"), index=False, encoding="utf-8")
    np.savez_compressed(os.path.join(OUT, "permutation_null.npz"),
                        **{f"{nm}_{k}": np.asarray(null[k]) for nm, null in
                           [("N1", null1), ("N2", null2), ("N3", null3)] for k in null})
    print(res[["stat", "null", "obs", "null_mean", "p_two", "p_greater", "p_less"]].to_string(index=False))


# =========================================================================== #
# 6. same-target pairwise
# =========================================================================== #
SEED_PAIR = 20261002


def _cosine(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T


def step_pairwise():
    _ensure()
    rng = np.random.default_rng(SEED_PAIR)
    d = np.load(os.path.join(OUT, "interaction_resid.npz"), allow_pickle=True)
    R, drugs = d["R"], list(d["drugs"])
    X = np.transpose(R, (1, 0, 2)).reshape(R.shape[1], -1).astype(np.float64)
    C = _cosine(X)
    td = target_dict()
    genes = sorted({g for s in td.values() for g in s})
    gpos = {g: i for i, g in enumerate(genes)}
    idx = [i for i, drug in enumerate(drugs) if td.get(drug)]
    M = np.zeros((len(idx), len(genes)), bool)
    for a, i in enumerate(idx):
        for g in td[drugs[i]]:
            M[a, gpos[g]] = True
    iu, ju = np.triu_indices(len(idx), k=1)
    Cv = C[np.ix_(idx, idx)][iu, ju]
    def stat(mm):
        shm = (mm @ mm.T) > 0
        sh = shm[iu, ju]
        return Cv[sh].mean() - Cv[~sh].mean(), int(sh.sum())
    obs, n_shared = stat(M)
    null = np.empty(20000)
    for k in range(20000):
        null[k] = stat(M[rng.permutation(len(idx))])[0]
    p = float((1 + np.sum(null >= obs)) / (len(null) + 1))
    pd.DataFrame([dict(test="same_target_vs_disjoint", n_shared=n_shared,
                       n_disjoint=int(len(iu) - n_shared), diff=obs, p_perm=p,
                       null_mean=float(null.mean()), n_drugs=len(idx))]).to_csv(
        os.path.join(OUT, "pairwise_same_target.csv"), index=False, encoding="utf-8")
    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            inter = set(td[drugs[idx[a]]]) & set(td[drugs[idx[b]]])
            if inter:
                pairs.append(dict(drug_a=drugs[idx[a]], drug_b=drugs[idx[b]],
                                  shared=";".join(sorted(inter)), cos=float(C[idx[a], idx[b]])))
    pd.DataFrame(pairs).sort_values("cos", ascending=False).to_csv(
        os.path.join(OUT, "shared_target_pairs.csv"), index=False, encoding="utf-8")
    print(f"same-target diff={obs:+.4f} p={p:.4g} shared_pairs={n_shared}")


# =========================================================================== #
# 7. 6-cell anchors + AXL
# =========================================================================== #
SEED_AXL = 20261003


def _decompose6(Y):
    grand = Y.mean(axis=(0, 1)); cellmean = Y.mean(axis=1); drugmean = Y.mean(axis=0)
    R = Y - cellmean[:, None, :] - drugmean[None, :, :] + grand[None, None, :]
    return np.sqrt((R ** 2).mean(axis=2)), np.abs(Y).mean(axis=2), R


def step_axl():
    _ensure()
    rng = np.random.default_rng(SEED_AXL)
    df = load_de(drop_controls=True)
    genes = [c for c in df.columns if c not in
             ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
    G = len(genes)
    anchors = sorted(df.loc[df.cell_type == "B cells", "sm_name"].unique())
    common6 = sorted(set.intersection(*[set(df.loc[df.cell_type == c, "sm_name"]) for c in CELLS]))
    key = {(c, d): i for i, (c, d) in enumerate(zip(df.cell_type, df.sm_name))}
    vals = df[genes].to_numpy(np.float32)
    Y6 = np.zeros((len(CELLS), len(common6), G), np.float32)
    for ci, c in enumerate(CELLS):
        for di, d in enumerate(common6):
            Y6[ci, di] = vals[key[(c, d)]]
    spec6, strength6, R6 = _decompose6(Y6)
    spec6_df = pd.DataFrame(spec6, index=CELLS, columns=common6)
    str6_df = pd.DataFrame(strength6, index=CELLS, columns=common6)
    spec6_df.to_csv(os.path.join(OUT, "spec6_anchors.csv"), encoding="utf-8")
    str6_df.to_csv(os.path.join(OUT, "strength6_anchors.csv"), encoding="utf-8")
    base = baseline_matrix(CELLS)
    targets = load_targets().set_index("sm_name")
    tdict = {}
    for d in common6:
        ms = targets.at[d, "matched_symbols"]
        tdict[d] = [] if pd.isna(ms) else [x for x in str(ms).split(";") if x in base.index]
    def z6(d):
        g = tdict[d]
        if not g:
            return pd.Series(0.0, index=CELLS)
        E = base.loc[g, CELLS].max(axis=0)
        sd = E.std(ddof=0)
        return (E - E.mean()) / sd if sd > 0 else pd.Series(0.0, index=CELLS)
    rows = []
    for d in common6:
        z = z6(d)
        for c in CELLS:
            rows.append(dict(sm_name=d, cell_type=c, Z=float(z[c]),
                             spec=float(spec6_df.at[c, d]), strength=float(str6_df.at[c, d]),
                             n_target=len(tdict[d])))
    tab6 = pd.DataFrame(rows)
    tab6.to_csv(os.path.join(OUT, "assoc6_table.csv"), index=False, encoding="utf-8")
    per = []
    for d, g in tab6.groupby("sm_name"):
        if g.Z.std() == 0 or g.spec.std() == 0:
            continue
        per.append(dict(sm_name=d, rho_spec=spearman(g.Z, g.spec), rho_strength=spearman(g.Z, g.strength)))
    per = pd.DataFrame(per)
    tab6nz = tab6[tab6.n_target > 0]
    pooled_rho = spearman(tab6nz["Z"], tab6nz["spec"])
    pooled_rho_str = spearman(tab6nz["Z"], tab6nz["strength"])
    drugs_nz = sorted(tab6nz["sm_name"].unique())
    Zm = tab6nz.pivot(index="sm_name", columns="cell_type", values="Z")[CELLS].to_numpy(float)
    Sm = tab6nz.pivot(index="sm_name", columns="cell_type", values="spec")[CELLS].to_numpy(float)
    gl = [tdict[d] for d in drugs_nz]
    gidx = {g: i for i, g in enumerate(base.index)}
    def zmat(gene_lists):
        Z = np.empty((len(gene_lists), len(CELLS)))
        B = base.to_numpy(float)
        for i, gs in enumerate(gene_lists):
            idx = [gidx[g] for g in gs if g in gidx]
            E = B[idx].max(0) if idx else np.zeros(len(CELLS))
            sd = E.std()
            Z[i] = (E - E.mean()) / sd if sd > 0 else 0.0
        return Z
    obs6 = spearman(Zm.ravel(), Sm.ravel())
    null1 = np.array([spearman(zmat([gl[j] for j in rng.permutation(len(drugs_nz))]).ravel(),
                               Sm.ravel()) for _ in range(3000)])
    p6 = float((1 + np.sum(null1 >= obs6)) / (len(null1) + 1))
    B6 = base.to_numpy(float)
    qm = np.nan_to_num(pd.qcut(B6.mean(1), 5, labels=False, duplicates="drop").astype(float), nan=0).astype(int)
    qv = np.nan_to_num(pd.qcut(B6.var(1), 5, labels=False, duplicates="drop").astype(float), nan=0).astype(int)
    strata = qm * 10 + qv
    pools = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    null2 = []
    for _ in range(3000):
        gg = [[base.index[int(rng.choice(pools[strata[gidx[g]]]))] for g in gs] for gs in gl]
        null2.append(spearman(zmat(gg).ravel(), Sm.ravel()))
    null2 = np.array(null2)
    p6b = float((1 + np.sum(null2 >= obs6)) / (len(null2) + 1))
    loo = []
    for i, d in enumerate(drugs_nz):
        m = np.ones(len(drugs_nz), bool); m[i] = False
        loo.append(dict(dropped=d, rho=spearman(Zm[m].ravel(), Sm[m].ravel())))
    loo = pd.DataFrame(loo).sort_values("rho")

    axl_expr = base.loc["AXL", CELLS]
    axl_drugs = [d for d in common6 if "AXL" in tdict[d]]
    other = [d for d in common6 if d not in axl_drugs]
    mye = spec6_df.loc["Myeloid cells"]
    rank = mye.rank(ascending=False)
    ratio = str6_df.loc["Myeloid cells"] / str6_df.drop("Myeloid cells").mean(axis=0)
    ratio_rank = ratio.rank(ascending=False)
    obs_diff = float(mye[axl_drugs].mean() - mye[other].mean())
    k = len(axl_drugs)
    null = []
    vals_mye = mye.to_numpy()
    for _ in range(20000):
        pick = rng.choice(len(common6), size=k, replace=False)
        mask = np.zeros(len(common6), bool); mask[pick] = True
        null.append(vals_mye[mask].mean() - vals_mye[~mask].mean())
    null = np.array(null)
    p = float((1 + np.sum(null >= obs_diff)) / (len(null) + 1))
    ratio_vals = ratio.to_numpy()
    obs_ratio_diff = float(ratio[axl_drugs].mean() - ratio[other].mean())
    null_r = []
    for _ in range(20000):
        pick = rng.choice(len(common6), size=k, replace=False)
        mask = np.zeros(len(common6), bool); mask[pick] = True
        null_r.append(ratio_vals[mask].mean() - ratio_vals[~mask].mean())
    null_r = np.array(null_r)
    p_ratio = float((1 + np.sum(null_r >= obs_ratio_diff)) / (len(null_r) + 1))
    pd.DataFrame({"sm_name": common6, "spec6_myeloid": mye.to_numpy(),
                  "spec_rank": rank.to_numpy(), "myeloid_ratio": ratio.to_numpy(),
                  "ratio_rank": ratio_rank.to_numpy(),
                  "AXL_inhibitor": [d in axl_drugs for d in common6],
                  "target": [",".join(tdict[d]) for d in common6]}).to_csv(
        os.path.join(OUT, "anchor_myeloid_metrics.csv"), index=False, encoding="utf-8")
    out = dict(anchors=anchors, common6=common6, axl_drugs=axl_drugs,
               axl_expression=axl_expr.round(3).to_dict(),
               axl_mean_myeloid_spec=float(mye[axl_drugs].mean()),
               other_mean_myeloid_spec=float(mye[other].mean()), diff=obs_diff,
               perm_p=p, axl_ranks=rank[axl_drugs].tolist(),
               axl_ratio=float(ratio[axl_drugs].mean()), other_ratio=float(ratio[other].mean()),
               ratio_diff=obs_ratio_diff, ratio_perm_p=p_ratio,
               axl_ratio_ranks=ratio_rank[axl_drugs].tolist(),
               top_myeloid_anchor=mye.sort_values(ascending=False).head(5).round(3).to_dict(),
               top_ratio_anchor=ratio.sort_values(ascending=False).head(5).round(3).to_dict(),
               six_cell_pooled_rho_spec=pooled_rho, six_cell_pooled_rho_strength=pooled_rho_str,
               six_cell_perm_p=p6, six_cell_matched_p=p6b,
               six_cell_loo_min=float(loo.rho.min()), six_cell_loo_max=float(loo.rho.max()),
               n_drugs=len(common6))
    with open(os.path.join(OUT, "axl_case.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"AXL ratio diff={obs_ratio_diff:+.2f} p={p_ratio:.4g}; 6-cell rho={obs6:+.3f} p={p6:.4g}")


# =========================================================================== #
# 8. robustness
# =========================================================================== #
def _make_table(Z, spec_idx, cells=FULL):
    rows = []
    for d, zrow in Z.iterrows():
        for c in cells:
            if (d, c) not in spec_idx.index:
                continue
            rows.append(dict(sm_name=d, cell_type=c, Z=float(zrow[c]),
                             spec=float(spec_idx.at[(d, c), "spec"]),
                             specrel=float(spec_idx.at[(d, c), "specrel"]),
                             strength=float(spec_idx.at[(d, c), "strength"])))
    return pd.DataFrame(rows)


def _zprofiles(base, genes, cells=FULL):
    E = base.loc[genes, cells].max(axis=0)
    sd = E.std(ddof=0)
    return (E - E.mean()) / sd if sd > 0 else pd.Series(0.0, index=cells)


def step_robustness():
    _ensure()
    spec = pd.read_csv(os.path.join(OUT, "specificity.csv"), encoding="utf-8")
    spec_idx = spec.set_index(["sm_name", "cell_type"])
    tab0 = pd.read_csv(os.path.join(OUT, "assoc_table_max.csv"), encoding="utf-8")
    base = baseline_matrix(FULL)
    t = load_targets().set_index("sm_name")
    td = target_dict()
    rows = []
    Zb = {}
    for d, genes in td.items():
        if t.at[d, "confidence"] != "high":
            continue
        g = [x for x in genes if x in base.index]
        if g:
            Zb[d] = _zprofiles(base, g)
    st = pooled_stats(_make_table(pd.DataFrame(Zb).T, spec_idx))
    rows += [dict(analysis="high_conf_only", stat=k, value=st[k], n=st["n_pairs"])
             for k in ["rho_spec", "rho_specrel", "rho_strength", "partial_spec"]]
    med = tab0.groupby("sm_name")["strength"].median()
    keep = set(med[med <= med.quantile(0.90)].index)
    st = pooled_stats(tab0[tab0.sm_name.isin(keep)])
    rows += [dict(analysis="drop_top10pct_strength", stat=k, value=st[k], n=st["n_pairs"])
             for k in ["rho_spec", "rho_specrel", "rho_strength", "partial_spec"]]
    for col, src in [("rho_spec", "spec"), ("rho_specrel", "specrel")]:
        base_val = spearman(tab0["Z"], tab0[src])
        deltas = np.array([spearman(tab0.loc[tab0.sm_name != d, "Z"],
                                    tab0.loc[tab0.sm_name != d, src]) - base_val
                           for d in tab0.sm_name.unique()])
        rows.append(dict(analysis="LOO_influence", stat=f"{col}_max_abs_delta",
                         value=float(np.max(np.abs(deltas))), n=len(deltas)))
    D = np.load(os.path.join(OUT, "interaction_resid.npz"), allow_pickle=True)
    R, cells, drugs = D["R"], list(D["cells"]), list(D["drugs"])
    varg = (R ** 2).mean(axis=(0, 1))
    top = np.argsort(varg)[-1000:]
    spec_top = pd.DataFrame(np.sqrt((R[:, :, top] ** 2).mean(2)), index=cells, columns=drugs)
    rowsE = []
    for _, g in tab0.groupby("sm_name"):
        d = g["sm_name"].iloc[0]
        if d not in spec_top.columns:
            continue
        for _, r in g.iterrows():
            c = r["cell_type"]
            rowsE.append(dict(sm_name=d, cell_type=c, Z=r["Z"],
                              spec=float(spec_top.at[c, d]),
                              specrel=float(spec_top.at[c, d] / (r["strength"] + 1e-6)),
                              strength=r["strength"]))
    st = pooled_stats(pd.DataFrame(rowsE))
    rows += [dict(analysis="top1000_interaction_genes", stat=k, value=st[k], n=st["n_pairs"])
             for k in ["rho_spec", "rho_specrel", "partial_spec"]]
    long = load_baseline_long()
    long = long[long.cell_type.isin(FULL)]
    sdmap = long.groupby("gene")["donor_sd"].mean()
    Zf = {}
    for d, genes in td.items():
        g = [x for x in genes if x in base.index]
        rel = [x for x in g if (base.loc[x, FULL].max() - base.loc[x, FULL].min()) >
               2 * float(sdmap.get(x, 0.0))]
        if rel:
            Zf[d] = _zprofiles(base, rel)
    st = pooled_stats(_make_table(pd.DataFrame(Zf).T, spec_idx))
    rows += [dict(analysis="reliable_target_expr", stat=k, value=st[k], n=st["n_pairs"])
             for k in ["rho_spec", "rho_specrel", "partial_spec"]]
    rows.append(dict(analysis="reliable_target_expr", stat="n_drugs_kept", value=len(Zf), n=len(st)))
    X = np.transpose(R, (1, 0, 2)).reshape(R.shape[1], -1).astype(np.float64)
    C = _cosine(X)
    idx = [i for i, d in enumerate(drugs) if td.get(d)]
    for fname, fgenes in {"proteasome": {"PSMB5"},
                          "HDAC": {"HDAC1", "HDAC2", "HDAC3", "HDAC6"},
                          "MEK": {"MAP2K1", "MAP2K2"},
                          "HSP90": {"HSP90AA1", "HSP90AB1"}}.items():
        sh, dj = [], []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                inter = set(td[drugs[i]]) & set(td[drugs[j]])
                if inter & fgenes:
                    continue
                (sh if inter else dj).append(C[i, j])
        rows.append(dict(analysis=f"same_target_excl_{fname}", stat="diff",
                         value=float(np.mean(sh) - np.mean(dj)), n=len(sh)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "robustness.csv"), index=False, encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


# =========================================================================== #
# 9. figures (from problem4_report figures)
# =========================================================================== #
def step_figures():
    _ensure()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)
    base = pd.read_csv(os.path.join(OUT, "baseline_wide.csv"), index_col=0)
    genes = [g for g in ["AXL", "PSMB5", "HDAC1", "MAP2K1", "CDK4", "GSK3B", "NR3C1",
                         "HMGCR", "DPP4", "PIK3CA"] if g in base.index]
    mat = base.loc[genes, CELLS]
    z = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    im = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(CELLS)), [SHORT[c] for c in CELLS], rotation=30, ha="right")
    ax.set_yticks(range(len(genes)), genes)
    ax.set_title("Baseline (DMSO) target-gene expression, cross-cell z-score")
    fig.colorbar(im, ax=ax, label="z"); save(fig, "fig1_target_expression_heatmap.png")

    tab = pd.read_csv(os.path.join(OUT, "assoc_table_max.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for ax, col, title in [(axes[0], "spec", "interaction RMS (specificity)"),
                           (axes[1], "strength", "response strength")]:
        ax.scatter(tab["Z"], tab[col], s=10, alpha=0.35, color="#2b6cb0", edgecolor="none")
        ax.set_xlabel("target-expression selectivity Z"); ax.set_ylabel(title)
        ax.set_title(f"rho = {spearman(tab['Z'], tab[col]):+.3f} (n={len(tab)})")
    save(fig, "fig2_4cell_association.png")

    d = np.load(os.path.join(OUT, "permutation_null.npz"))
    res = pd.read_csv(os.path.join(OUT, "permutation_results.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, stat, lab in [(axes[0], "rho_spec", "Spec vs Z"), (axes[1], "rho_strength", "Strength vs Z")]:
        arr = d[f"N1_{stat}"]
        ax.hist(arr, bins=40, color="#a0aec0", alpha=0.8, density=True)
        obs = res[(res.stat == stat) & (res.null == "N1_target_perm")]["obs"].iloc[0]
        ax.axvline(obs, color="#c53030", lw=2, label=f"observed {obs:+.3f}")
        ax.set_title(f"N1 null: {lab}"); ax.set_xlabel("Spearman rho"); ax.legend(frameon=False)
    save(fig, "fig3_permutation_null.png")

    per = pd.read_csv(os.path.join(OUT, "per_drug_assoc.csv"))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.hist(per["rho_spec"], bins=20, color="#4a5568", alpha=0.8); ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("per-drug Spearman rho (Z vs spec, across 4 cells)"); ax.set_ylabel("drugs")
    ax.set_title(f"mean={per.rho_spec.mean():+.3f}, median={per.rho_spec.median():+.3f}")
    save(fig, "fig4_per_drug_rho.png")

    D = np.load(os.path.join(OUT, "interaction_resid.npz"), allow_pickle=True)
    R, drugs = D["R"], list(D["drugs"])
    X = np.transpose(R, (1, 0, 2)).reshape(R.shape[1], -1).astype(np.float64)
    C = _cosine(X); td = target_dict()
    idx = [i for i, x in enumerate(drugs) if td.get(x)]
    sh, dj = [], []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            (sh if (set(td[drugs[i]]) & set(td[drugs[j]])) else dj).append(C[i, j])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    axes[0].boxplot([dj, sh], tick_labels=["disjoint", "shared target"], showfliers=False)
    axes[0].set_ylabel("cosine of interaction profiles")
    pw = pd.read_csv(os.path.join(OUT, "pairwise_same_target.csv"))
    axes[0].set_title(f"diff={pw['diff'].iloc[0]:+.3f}, p={pw['p_perm'].iloc[0]:.3g}")
    pairs = pd.read_csv(os.path.join(OUT, "shared_target_pairs.csv")).head(8)
    axes[1].barh(range(len(pairs))[::-1], pairs["cos"], color="#2b6cb0")
    axes[1].set_yticks(range(len(pairs))[::-1],
                       [f"{a[:14]} / {b[:14]}" for a, b in zip(pairs.drug_a, pairs.drug_b)], fontsize=6)
    axes[1].set_xlabel("cosine"); axes[1].set_title("top shared-target pairs")
    save(fig, "fig5_same_target_pairs.png")

    axl = json.load(open(os.path.join(OUT, "axl_case.json"), encoding="utf-8"))
    spec6 = pd.read_csv(os.path.join(OUT, "spec6_anchors.csv"), index_col=0)
    str6 = pd.read_csv(os.path.join(OUT, "strength6_anchors.csv"), index_col=0)
    ratio = (str6.loc["Myeloid cells"] / str6.drop("Myeloid cells").mean(axis=0)).sort_values(ascending=False)
    axl_drugs = set(axl["axl_drugs"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    expr = pd.Series(axl["axl_expression"])[CELLS]
    axes[0].bar([SHORT[c] for c in CELLS], expr.to_numpy(), color="#805ad5")
    axes[0].set_ylabel("AXL logCPM (DMSO)"); axes[0].set_title("AXL is Myeloid-restricted")
    axes[0].tick_params(axis="x", rotation=30)
    cols = ["#c53030" if d in axl_drugs else "#a0aec0" for d in ratio.index]
    axes[1].barh(range(len(ratio))[::-1], ratio.to_numpy(), color=cols)
    axes[1].set_yticks(range(len(ratio))[::-1], ratio.index, fontsize=7)
    axes[1].set_xlabel("Myeloid |y| / mean other cells")
    axes[1].set_title("Myeloid enrichment (red = AXL inhibitor)")
    save(fig, "fig6_axl_case.png")

    t6 = pd.read_csv(os.path.join(OUT, "assoc6_table.csv"))
    t6 = t6[t6.n_target > 0]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(t6["Z"], t6["spec"], s=22, c="#2b6cb0")
    for d in axl_drugs:
        g = t6[(t6.sm_name == d) & (t6.cell_type == "Myeloid cells")]
        if len(g):
            ax.annotate(d, (g.Z.iloc[0], g.spec.iloc[0]), fontsize=7, color="#c53030")
    ax.set_xlabel("target-expression selectivity Z (6 cells)"); ax.set_ylabel("interaction RMS")
    ax.set_title(f"6-cell anchors: rho={axl['six_cell_pooled_rho_spec']:+.3f} "
                 f"(perm p={axl['six_cell_perm_p']:.2f})")
    save(fig, "fig7_6cell_association.png")

    rob = pd.read_csv(os.path.join(OUT, "robustness.csv"))
    sel = rob[rob["stat"].isin(["rho_spec", "rho_specrel"])]
    piv = sel.pivot_table(index="analysis", columns="stat", values="value")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(piv))
    ax.barh(y - 0.18, piv["rho_spec"], height=0.34, label="rho(Z, spec)", color="#2b6cb0")
    ax.barh(y + 0.18, piv["rho_specrel"], height=0.34, label="rho(Z, specrel)", color="#dd6b20")
    ax.axvline(0, color="k", lw=1); ax.set_yticks(y, piv.index, fontsize=7); ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7); ax.set_title("Robustness of the 4-cell association")
    save(fig, "fig8_robustness.png")
    print("figures written to", FIG)


# =========================================================================== #
# CLI
# =========================================================================== #
def main():
    p = argparse.ArgumentParser(description="Problem 4: target expression vs specificity")
    sub = p.add_subparsers(dest="mode", required=True)
    for m in ["targets", "baseline", "response", "assoc", "permutation", "pairwise",
              "axl", "robustness", "figures", "all"]:
        sp = sub.add_parser(m)
        if m == "baseline":
            sp.add_argument("--norm", default=None, help="path to normpseudobulk_long.parquet")
    a = p.parse_args()
    _ensure()
    steps = {"targets": step_targets, "baseline": lambda: step_baseline(getattr(a, "norm", None)),
             "response": step_response, "assoc": step_assoc,
             "permutation": step_permutation, "pairwise": step_pairwise,
             "axl": step_axl, "robustness": step_robustness, "figures": step_figures}
    if a.mode == "all":
        for name, fn in steps.items():
            print(f"\n===== {name} =====")
            fn()
    else:
        steps[a.mode]()


if __name__ == "__main__":
    main()
