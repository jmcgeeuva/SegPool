"""Assemble the public SegPool repository from the frozen paper code (tag paper-asilomar2026).

    python3 release/assemble_segpool_repo.py <dest>      # dest must not exist or be empty of code

Every file is copied byte-for-byte from the two tagged trees, EXCEPT the explicit EDITS below.
Each edit is an exact string replacement that must match the stated number of times, so a
silent drift in the source makes assembly fail instead of producing a different repo.
release/verify_segpool_repo.py re-checks the result (hashes + edit list) independently.

Source trees (both at tag paper-asilomar2026):
  LM  = learnable_masks           evaluation, SAM 2 precompute, SLURM chains
  HPM = learnable_masks/baselines/hpm   HPM's code + SegPool (fork of Haochen-Wang409/HPM)
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

LM = Path(__file__).resolve().parents[1]
HPM = LM / "baselines" / "hpm"
TAG = "paper-asilomar2026"
RUNS = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")

# ---------------------------------------------------------------- manifest: (src_root, src, dst)
LM_FILES = """
main.py
data/__init__.py data/datasets.py data/segcache.py data/prepare/__init__.py data/prepare/fetch.py
engine/__init__.py engine/diagnostics.py engine/eval.py engine/finetune.py engine/logging.py
engine/pretrain.py engine/utils.py engine/visualize.py
models/__init__.py models/backbone.py models/decoder.py models/mae.py models/patchify.py
models/masking/__init__.py models/masking/base.py models/masking/controls.py models/masking/heuristic.py
models/masking/learned.py models/masking/prior.py models/masking/schedule.py
tasks/__init__.py tasks/segmentation.py
configs/base.yaml configs/pretrain/stl10.yaml
scripts/convert_hpm_orig.py scripts/precompute_segmentations.py scripts/sam_preview.py scripts/transfer_suite.py
scripts/slurm/common.sh scripts/slurm/eval.sbatch scripts/slurm/transfer_suite.sbatch scripts/slurm/finetune.sbatch
scripts/slurm/hpm_orig_convert_wait.sbatch scripts/slurm/hpm_orig_eval_chain.sh scripts/slurm/hpm_orig_pretrain.sbatch
scripts/slurm/download_segmentations.sbatch scripts/slurm/parallel_download_segmentations.sbatch
""".split()
HPM_FILES = """
LICENSE README.md main_pretrain.py engine_pretrain.py mask_transform.py models_clip.py models_mae.py
models_mae_learn_feature_loss.py models_mae_learn_loss.py segpool_hpm.py segpool_target.py controls_hpm.py
util/datasets.py util/lr_sched.py util/misc.py util/pos_embed.py util/utils.py
""".split()
MANIFEST = [("LM", f, f) for f in LM_FILES] + [("HPM", f, f"hpm/{f}") for f in HPM_FILES]
# The evaluation config every paper eval used lived in a run directory on /scratch; ship it.
EXTERNAL = [(RUNS / "random500_fix_stl10_s0" / "config.json", "configs/eval/stl10_eval.json")]
# Saved evaluation outputs behind Tables I-III (small JSONs), so the tables rebuild without any run.
PAPER = LM / "paper" / "6b0ecba4972b823f21f2b7e1"          # Overleaf clone; make_tables_hpmcode.py
TAGS = [f"{a}orig500{s}" for a in ("mae", "hpm", "segpool") for s in ("", "_s1", "_s2")] + [
    "blockorig500", "segment_randomorig500", "segpoolorig500_lam1", "segpoolorig500_slic",
    "segpoolorig500_lam0", "segpoolorig500_lam0_s1", "segpoolorig500_lam0_s2"]
for t in TAGS:
    for sub in (f"evals/{t}_epoch0499/summary.json", f"transfer/{t}_epoch0499/transfer_suite.json",
                f"finetune/{t}_epoch0499_cifar100_seed0/summary.json"):
        EXTERNAL.append((RUNS / sub, f"results/stl10_epoch500/{sub}"))
EXTERNAL.append((PAPER / "make_tables_hpmcode.py", "scripts/make_paper_tables.py"))
EXTERNAL_EDITS = {"scripts/make_paper_tables.py": [
    ("    python paper/make_tables_hpmcode.py      # writes paper/tables/{main,ablation,occlusion}.tex",
     "    python scripts/make_paper_tables.py      # writes tables/{main,ablation,occlusion}.tex", 1),
    ("Sources: /scratch/tkg5kq/unimask_runs/segpool_pretrain/{evals,transfer,finetune}/<tag>_epoch0499*.",
     "Sources: results/stl10_epoch500/{evals,transfer,finetune}/<tag>_epoch0499* (or $SEGPOOL_RESULTS).", 1),
    ("import json, statistics as st\n", "import json, os, statistics as st\n", 1),
    ('O = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")\nT = Path(__file__).resolve().parent / "tables"\n',
     'O = Path(os.environ.get("SEGPOOL_RESULTS", Path(__file__).resolve().parents[1] / "results" / "stl10_epoch500"))\n'
     'T = Path(os.environ.get("SEGPOOL_TABLES", Path(__file__).resolve().parents[1] / "tables"))\n'
     'T.mkdir(parents=True, exist_ok=True)\n', 1)]}

# ---------------------------------------------------------------- edits: dst -> [(old, new, count)]
SBATCH_ACCOUNT = ("#SBATCH --account=eng_viva\n", "", 1)   # site-specific; users set SBATCH_ACCOUNT
EDITS = {
    "hpm/segpool_hpm.py": [("REPO = Path(__file__).resolve().parents[2]", "REPO = Path(__file__).resolve().parents[1]", 1)],
    "hpm/controls_hpm.py": [("REPO = Path(__file__).resolve().parents[2]", "REPO = Path(__file__).resolve().parents[1]", 1)],
    "scripts/convert_hpm_orig.py": [(
        'DEFAULT_CONFIG = "/scratch/tkg5kq/unimask_runs/segpool_pretrain/random500_fix_stl10_s0/config.json"',
        'DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "eval" / "stl10_eval.json")', 1)],
    "scripts/slurm/hpm_orig_pretrain.sbatch": [
        SBATCH_ACCOUNT,
        ('EXT="/scratch/${USER}/unimask_runs/external"', 'EXT="${SEGPOOL_RUNS:-/scratch/${USER}/unimask_runs}/external"', 1),
        ('PY="/scratch/${USER}/.conda/envs/hpm_orig/bin/python"', 'PY="${HPM_PYTHON:-/scratch/${USER}/.conda/envs/hpm_orig/bin/python}"', 1),
        ('cd "${REPO_ROOT}/baselines/hpm"', 'cd "${REPO_ROOT}/hpm"', 1)],
    "scripts/slurm/hpm_orig_convert_wait.sbatch": [
        SBATCH_ACCOUNT,
        ('RUN="/scratch/${USER}/unimask_runs/external/hpm_orig/${RUN_NAME}"',
         'RUN="${SEGPOOL_RUNS:-/scratch/${USER}/unimask_runs}/external/hpm_orig/${RUN_NAME}"', 1)],
    "scripts/slurm/hpm_orig_eval_chain.sh": [
        ('RUN="/scratch/${USER}/unimask_runs/external/hpm_orig/${RUN_NAME}"',
         'RUN="${SEGPOOL_RUNS:-/scratch/${USER}/unimask_runs}/external/hpm_orig/${RUN_NAME}"', 1),
        ('OUT="/scratch/${USER}/unimask_runs/segpool_pretrain"', 'OUT="${SEGPOOL_RUNS:-/scratch/${USER}/unimask_runs}/segpool_pretrain"', 1),
        ('CFG="${CFG:-${OUT}/random500_fix_stl10_s0/config.json}"', 'CFG="${CFG:-${REPO_ROOT}/configs/eval/stl10_eval.json}"', 1)],
    "scripts/slurm/eval.sbatch": [SBATCH_ACCOUNT],
    "scripts/slurm/transfer_suite.sbatch": [SBATCH_ACCOUNT],
    "scripts/slurm/finetune.sbatch": [SBATCH_ACCOUNT],
    "scripts/slurm/download_segmentations.sbatch": [SBATCH_ACCOUNT],
    "scripts/slurm/parallel_download_segmentations.sbatch": [SBATCH_ACCOUNT],
}


def git_blob(root: Path, rel: str) -> bytes:
    """The file as committed at TAG (not the working tree), so later local edits cannot leak in."""
    return subprocess.run(["git", "-C", str(root), "show", f"{TAG}:{rel}"], check=True, capture_output=True).stdout


def build(dest: Path) -> dict:
    record = {"tag": TAG, "files": {}}
    for src_name, rel, dst in MANIFEST:
        data = git_blob(LM if src_name == "LM" else HPM, rel)
        record["files"][dst] = {"source": f"{src_name}:{rel}", "source_sha256": hashlib.sha256(data).hexdigest()}
        for old, new, count in EDITS.get(dst, []):
            text = data.decode()
            n = text.count(old)
            if n != count:
                sys.exit(f"edit mismatch in {dst}: {old!r} occurs {n}x, expected {count}x")
            data = text.replace(old, new).encode()
        record["files"][dst]["edited"] = dst in EDITS
        out = dest / dst
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        shutil.copymode(LM / rel if src_name == "LM" else HPM / rel, out)
    for src, dst in EXTERNAL:
        if not src.exists():
            print(f"  missing (skipped, re-run when it exists): {src}")
            continue
        data = src.read_bytes()
        record["files"][dst] = {"source": str(src), "source_sha256": hashlib.sha256(data).hexdigest(),
                                "edited": dst in EXTERNAL_EDITS}
        for old, new, count in EXTERNAL_EDITS.get(dst, []):
            text = data.decode()
            if text.count(old) != count:
                sys.exit(f"edit mismatch in {dst}: {old!r} occurs {text.count(old)}x, expected {count}x")
            data = text.replace(old, new).encode()
        out = dest / dst
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    unused = set(EDITS) - {d for _, _, d in MANIFEST}
    if unused:
        sys.exit(f"edits for files not in the manifest: {unused}")
    return record


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    rec = build(dest)
    (Path(__file__).parent / "assembly_record.json").write_text(json.dumps(rec, indent=1))
    n_edit = sum(v["edited"] for v in rec["files"].values())
    print(f"assembled {len(rec['files'])} files into {dest} ({n_edit} with listed edits)")
