"""Run the consolidated data-analysis pipeline in order.

Usage:
    python data_analysis/run_all.py                # EDA + problem 3/4 Python steps
    python data_analysis/run_all.py --skip-heavy   # skip the raw-count aggregation

The R steps (``problem3_limma.R core`` / ``null``) cannot be launched from here
because they need R + limma/edgeR; the script prints the exact commands when the
DMSO-null outputs are missing.  Large raw-data steps are optional:
``problem3.py pseudobulk`` rebuilds the 2.5k x 18,211 matrix, and
``problem3.py norm`` rebuilds the problem-4 baseline.
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
DMSO = os.path.join(HERE, "limma", "outputs", "dmso_null")
NORM = os.path.join(HERE, "limma", "outputs", "normpseudobulk_long.parquet")


def run(rel, extra):
    script = os.path.join(HERE, rel)
    print(f"[run ] {rel} {' '.join(extra)}".rstrip(), flush=True)
    subprocess.run([PY, script] + extra, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-heavy", action="store_true",
                   help="skip problem3.py norm (416M-row aggregation)")
    p.add_argument("--skip-eda", action="store_true", help="skip the EDA scripts")
    a = p.parse_args()

    if not a.skip_eda:
        for rel in ["eda/01_overview.py", "eda/02_de_train_analysis.py"]:
            if os.path.exists(os.path.join(HERE, rel)):
                run(rel, [])

    # problem-4 baseline (donor-level normalised pseudobulk)
    if a.skip_heavy:
        print("[skip] limma/problem3.py norm")
    elif not os.path.exists(NORM):
        run("limma/problem3.py", ["norm"])
    else:
        print("[skip] normpseudobulk_long.parquet exists")

    # problem-3 Python summaries (need R-produced null outputs)
    if os.path.exists(os.path.join(DMSO, "null_B_draws.csv")):
        for step in ["summary", "floor", "decomp", "leakage"]:
            run("limma/problem3.py", [step])
    else:
        print("[skip] problem3 summary/floor/decomp/leakage (no DMSO-null outputs)")
        print("       run: Rscript data_analysis/limma/problem3_limma.R core ...")
        print("            Rscript data_analysis/limma/problem3_limma.R null ...")

    # problem 4
    if os.path.exists(NORM):
        run("target_expression/problem4.py", ["all"])
    else:
        print("[skip] problem4 (missing normpseudobulk_long.parquet)")


if __name__ == "__main__":
    main()
