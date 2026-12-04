"""Bring question 3 (noise floor) into the layout of tools/restructure_moves.py (2026-12-04).

Moves "Question 3" -> "6_noise_floor" and rewrites the paths in its scripts and documents:
  Question 3 -> 6_noise_floor and Question 2 -> 2_label_generation (every script and document in the folder);
  code/ -> src/; methods/harness.py -> 3_validation/harness.py; methods/<m> -> 4_models/<category>/<m>;
  results/validation -> 3_validation/results.
Paths that exist only on the server (results/methods/..., teammate_Q3Q4/, Question 4/) are left as they are.
Result tables (out/, teammate/outputs/, teammate/logs/) are not touched.

Run from the project root. On the server: after tools/restructure_moves.py and tools/restructure_paths.py.
The local clone received the folder through this script on 2026-12-04.
    python tools/restructure_q3.py            # dry run
    python tools/restructure_q3.py --apply
Every literal replacement must match the expected number of times, else it stops (so it runs only once).
"""
import io, os, sys, glob, shutil

APPLY = "--apply" in sys.argv
SRC, DST = "Question 3", "6_noise_floor"


def rd(p):
    return io.open(p, encoding="utf-8").read()


if os.path.isdir(SRC):
    assert not os.path.exists(DST), DST + " already exists"
    print("move %r -> %r" % (SRC, DST))
    if APPLY:
        shutil.move(SRC, DST)
    root = DST if APPLY else SRC
else:
    assert os.path.isdir(DST), "neither %r nor %r found" % (SRC, DST)
    root = DST

# 1. folder names, in every script and document of the folder (not in the result tables)
PATTERNS = ["*.py", "*.R", "*.sh", "*.md", "drivers/*", "teammate/*.py", "teammate/*.R", "teammate/*.md"]
files = sorted({os.path.normpath(p) for pat in PATTERNS for p in glob.glob(os.path.join(root, pat)) if os.path.isfile(p)})
new = {}
for p in files:
    s = rd(p)
    t = s.replace("Question 3", DST).replace("Question 2", "2_label_generation")
    if t != s:
        new[p] = t
print("folder names rewritten in %d of %d files" % (len(new), len(files)))


# 2. cross-folder paths, file by file
def rep(rel, pairs):
    p = os.path.normpath(os.path.join(root, rel))
    s = new.get(p, rd(p))
    for a, b, n in pairs:
        c = s.count(a)
        assert c == n, (rel, a[:70], c, n)
        s = s.replace(a, b)
    new[p] = s


CODE = ('sys.path.insert(0, P + "/code")', 'sys.path.insert(0, P + "/src")', 1)
CHDIR = ('os.chdir(P + "/code")', 'os.chdir(P + "/src")', 1)
rep("28_floor_vs_models.py", [("results/validation/rows.csv", "3_validation/results/rows.csv", 2), CODE])
rep("29_v1w_vs_floor.py", [
    ("定义见 methods/harness.py", "定义见 3_validation/harness.py", 1),
    ("methods/{15_blend_v2,00_zero,03_compound_mean}/rows.csv",
     "4_models/{anchor_transfer/15_blend_v2,baselines/00_zero,baselines/03_compound_mean}/rows.csv", 1),
    ('R = pd.read_csv("%s/methods/%s/rows.csv" % (P, m))',
     'R = pd.read_csv(glob.glob("%s/4_models/*/%s/rows.csv" % (P, m))[0])', 1),
    ("import numpy as np\nimport pandas as pd", "import glob\nimport numpy as np\nimport pandas as pd", 1)])
rep("30_protoA_preds.py", [
    ("重跑 code/validate.py", "重跑 3_validation/validate.py", 1),
    ("results/validation/rows.csv", "3_validation/results/rows.csv", 1),
    ('os.path.join(P, "code")', 'os.path.join(P, "src")', 2),
    ('os.path.join(P, "results", "validation", "rows.csv")', 'os.path.join(P, "3_validation", "results", "rows.csv")', 1)])
rep("30b_protoA_preds_v2.py", [
    ("methods/15_blend_v2/run.py", "4_models/anchor_transfer/15_blend_v2/run.py", 1),
    ("methods/harness.py", "3_validation/harness.py", 1),
    ("methods/1x_*/rows.csv", "4_models/anchor_transfer/1x_*/rows.csv", 1),
    ("methods/{13,14,15}_*/rows.csv", "4_models/anchor_transfer/{13,14,15}_*/rows.csv", 1),
    ('os.path.join(P, "methods"))', 'os.path.join(P, "3_validation"))', 1),
    ('os.path.join(P, "code")', 'os.path.join(P, "src")', 2),
    ('os.path.join(P, "methods", f, "rows.csv")', 'os.path.join(P, "4_models", "anchor_transfer", f, "rows.csv")', 1)])
rep("32_v2_compare.py", [
    ("methods/15_blend_v2/rows.csv", "4_models/anchor_transfer/15_blend_v2/rows.csv", 1),
    ("methods/harness.py", "3_validation/harness.py", 1),
    CODE, CHDIR,
    ('os.path.join(P, "methods", f, "rows.csv")', 'os.path.join(P, "4_models", "anchor_transfer", f, "rows.csv")', 1)])
rep("teammate/q3r_decomp.py", [CODE, CHDIR])
rep("teammate/q3r_floor.py", [CODE, CHDIR])
rep("技术细节.md", [("`methods/harness.py`", "`3_validation/harness.py`", 1)])
rep("teammate/PROBLEM3_4_REPORT_revised.md", [("项目主线的 `methods/harness.py`", "项目主线的 `3_validation/harness.py`", 1)])

n = 0
for p in sorted(new):
    if new[p] != rd(p):
        n += 1
        print("patch", p)
        if APPLY:
            io.open(p, "w", encoding="utf-8", newline="\n").write(new[p])
print("%d files %s" % (n, "patched; ALL DONE" if APPLY else "would be patched (dry run; add --apply)"))
