"""Bring question 4 (target expression) into the layout of tools/restructure_moves.py (2026-12-04).

Moves "Question 4" -> "7_target_expression" and rewrites the paths in its scripts and documents:
  Question 4 -> 7_target_expression, Question 3 -> 6_noise_floor, Question 2 -> 2_label_generation;
  code/ -> src/ (followup/*.py and transfer/q4t_diag.py).
Left as they are:
  - transfer/PLAN.md and transfer/q4t_transfer.py stay byte-identical to the versions registered before the
    experiment ran (sha256 in transfer/out/plan_registered.txt; checked below). They keep the server's old
    folder names; to run q4t_transfer.py here, map code/ -> src/, methods/harness.py -> 3_validation/harness.py,
    methods/<m> -> 4_models/anchor_transfer/<m> and "Question 4" -> 7_target_expression;
  - the teammate's originals (problem4.py, PROBLEM4_REPORT.md, README_原版代码说明.md);
  - paths that exist only on the server (teammate_Q3Q4/, results/methods/...);
  - result tables and logs (outputs/, followup/out/, transfer/out/, logs/).

Run from the project root, after tools/restructure_q3.py (on the server: after restructure_moves/paths/q3).
The local clone received the folder through this script on 2026-12-04.
    python tools/restructure_q4.py            # dry run
    python tools/restructure_q4.py --apply
Every literal replacement must match the expected number of times, else it stops (so it runs only once).
"""
import io, os, sys, glob, shutil, hashlib

APPLY = "--apply" in sys.argv
SRC, DST = "Question 4", "7_target_expression"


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

# 0. the registered files must stay byte-identical
reg = rd(os.path.join(root, "transfer", "out", "plan_registered.txt"))
for name in ("PLAN.md", "q4t_transfer.py"):
    h = hashlib.sha256(open(os.path.join(root, "transfer", name), "rb").read()).hexdigest()
    assert "%s  %s" % (h, name) in reg, ("differs from the registered version", name)
print("transfer/PLAN.md and transfer/q4t_transfer.py match transfer/out/plan_registered.txt")

# 1. folder names, in the scripts and documents (not the registered files, the teammate's originals or results)
PATTERNS = ["README.md", "技术细节.md", "README_20261201.md", "REVISIONS.md", "q4r_run.py",
            "followup/*.py", "transfer/q4t_diag.py", "transfer/README.md", "figures/*.py"]
files = sorted({os.path.normpath(p) for pat in PATTERNS for p in glob.glob(os.path.join(root, pat)) if os.path.isfile(p)})
new = {}
for p in files:
    s = rd(p)
    t = s.replace("Question 4", DST).replace("Question 3", "6_noise_floor").replace("Question 2", "2_label_generation")
    if t != s:
        new[p] = t
print("folder names rewritten in %d of %d files" % (len(new), len(files)))


# 2. code/ -> src/, file by file
def rep(rel, pairs):
    p = os.path.normpath(os.path.join(root, rel))
    s = new.get(p, rd(p))
    for a, b, n in pairs:
        c = s.count(a)
        assert c == n, (rel, a[:70], c, n)
        s = s.replace(a, b)
    new[p] = s


CODE = ('os.path.join(P, "code")', 'os.path.join(P, "src")', 2)
for rel in ("followup/q4f_checks.py", "followup/q4f_ne_sensitivity.py", "followup/q4f_expressed_only.py",
            "transfer/q4t_diag.py"):
    rep(rel, [CODE])

n = 0
for p in sorted(new):
    if new[p] != rd(p):
        n += 1
        print("patch", p)
        if APPLY:
            io.open(p, "w", encoding="utf-8", newline="\n").write(new[p])
print("%d files %s" % (n, "patched; ALL DONE" if APPLY else "would be patched (dry run; add --apply)"))
