"""Independent check of the assembled SegPool repo against the tagged paper code.

    python3 release/verify_segpool_repo.py <repo>

1. Every copied file equals its source at tag paper-asilomar2026 (git show, not the working tree)
   or its external source, byte for byte, unless it is in the assembler's edit list.
2. Edited files: the diff against the source is printed in full and must contain only the listed edits
   (re-applying the listed edits to the source must reproduce the file exactly).
3. Every file in the repo is either from the manifest or in NEW_FILES (written for the release).
"""
import difflib, hashlib, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import assemble_segpool_repo as A   # noqa: E402  (manifest + edit list only; nothing is written)

NEW_FILES = {"README.md", "LICENSE", ".gitignore", "scripts/export_stl10_png.py",
             "env/pretrain.yml", "env/eval.yml", "env/patch_timm.sh", "env/pretrain.lock.txt", "env/eval.lock.txt",
             "docs/pipeline.jpg", "docs/qualitative.png", "docs/occlusion.png"}
repo = Path(sys.argv[1]).resolve()
ok = True
expected = {}
for src_name, rel, dst in A.MANIFEST:
    expected[dst] = (A.git_blob(A.LM if src_name == "LM" else A.HPM, rel), A.EDITS.get(dst, []))
for src, dst in A.EXTERNAL:
    if src.exists():
        expected[dst] = (src.read_bytes(), A.EXTERNAL_EDITS.get(dst, []))
for dst, (src, edits) in sorted(expected.items()):
    got = (repo / dst).read_bytes() if (repo / dst).exists() else None
    want = src
    for old, new, count in edits:
        want = want.decode().replace(old, new).encode()
    if got != want:
        ok = False; print(f"FAIL {dst}: differs from source + listed edits")
    elif edits:
        print(f"--- {dst}: {len(edits)} listed edit(s)")
        sys.stdout.writelines(l for l in difflib.unified_diff(src.decode().splitlines(True), got.decode().splitlines(True), n=0)
                              if l[:1] in "+-" and not l.startswith(("+++", "---")))
tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True).stdout.split()
files = set(tracked) if tracked else {str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
extra = sorted(f for f in files if f not in expected and f not in NEW_FILES)
missing_new = sorted(f for f in NEW_FILES if f not in files)
if extra: ok = False; print("FAIL files not from the manifest and not declared new:", extra)
if missing_new: ok = False; print("FAIL declared new files missing:", missing_new)
n_same = sum(1 for d, (_, e) in expected.items() if not e)
print(f"\n{len(expected)} sourced files ({n_same} byte-identical, {len(expected) - n_same} with listed edits), "
      f"{len(NEW_FILES)} new release files -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
