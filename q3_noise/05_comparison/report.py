"""Rebuild Tables 5–6 with all 514 protocol A rows, as in the final report."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Q3 = HERE.parent
ROOT = Q3.parent


def errors(folder, column):
    data = pd.read_csv(ROOT / "q1_prediction/models" / folder / "rows.csv")
    return data.loc[data.proto == "A", ["name", "row", "err"]].rename(columns={"err": column})


zero = errors("baselines/00_zero", "zero")
blend = errors("anchor_transfer/15_blend_v2", "blend")
rows = zero.merge(blend, on=["name", "row"], validate="1:1")
ids = pd.read_csv(HERE / "results/stage4_protoA_preds_v2.csv").query("variant == 'blend_v2'")
rows = rows.merge(ids[["name", "row", "sm_name"]], on=["name", "row"], validate="1:1")
rows.rename(columns={"name": "cell_type"}, inplace=True)
key = ["cell_type", "sm_name"]
noise = pd.read_csv(Q3 / "04_controls/results/floor_by_row.csv").query("group == 'P1'")
rows = rows.merge(noise[key + ["floor_revised", "rms_label"]], on=key, validate="1:1")
np.testing.assert_allclose(rows.zero, rows.rms_label, rtol=1e-5)

# The 495 reference rows define the cutoffs. All 514 evaluation rows get a bin.
ref = pd.read_csv(Q3 / "02_resampling/results/stage1_rows.csv")
ref = ref[ref.cell_type.isin(rows.cell_type)]
ms = ref.pivot(index="sm_name", columns="cell_type", values="label_ms")
cuts = ref.loc[ref.in_scope, "strength_other"].quantile([1 / 3, 2 / 3])
rows["source_ms"] = [ms.loc[r.sm_name].drop(r.cell_type).mean() for r in rows.itertuples()]
rows["band"] = pd.cut(rows.source_ms, [-np.inf, *cuts, np.inf], labels=["weak", "mid", "strong"])
assert ref.in_scope.sum() == 495 and len(rows) == 514 and rows.band.notna().all()

# The within-well estimate covers a subset, unlike the control-based noise estimate.
sub = pd.read_csv(HERE / "results/stage3_v2_rows.csv")
matched = rows.merge(sub[["row", "strength_bin", "D_floor"]], on="row", validate="1:1")
assert len(matched) == 451 and matched.band.eq(matched.strength_bin).all()
print("Within-well resampling (451 rows):", round(matched.D_floor.mean(), 3))
rows["gain"] = rows.zero - rows.blend
rows["gap"] = rows.blend - rows.floor_revised
rows["win"] = rows.gain > 0
summary = rows.groupby("band", observed=True).agg(
    n=("row", "size"), noise=("floor_revised", "mean"), error=("blend", "mean"),
    gap=("gap", "mean"), zero=("zero", "mean"), gain=("gain", "mean"),
    wins=("win", "sum"), gain_share=("gain", "sum"))
summary.gain_share /= rows.gain.sum()
print(summary.round(5).to_string())
