# Sizing a job on this cluster

GPUs are rarely the binding constraint here. **Memory is.** A node can have four
idle GPUs and still refuse a four-GPU job because its RAM is already committed to
someone else's work.

Measured 2026-09-07 on partition `gpu`:

| type | GPUs/node | CPUs/node | RAM/node | per-GPU share |
|---|---|---|---|---|
| a6000 | 8 | 48 | 257 G | 6 CPU, 32 G |
| a40 | 8 | 96 | 1500 G | 12 CPU, 187 G |
| a100 | 8 | 128 | 1000–2000 G | 16 CPU, 125–250 G |

**Request at or below the per-GPU share.** A 4-GPU a6000 job asking for 32 CPUs
and 200 G is asking for 78% of the node's RAM to go with half its GPUs, and it
sits in `(Resources)` indefinitely while nodes with four free GPUs pass it by.
The same job at 20 CPUs / 80 G started within a minute.

## Do not trust `sbatch --test-only`

It reports a backfill projection, not live availability. On 2026-09-07 it claimed
a 4×a40 job would start immediately while every a40 GPU on the cluster was
allocated, and separately projected 4×a6000 for the next day while 40 a6000 GPUs
sat idle. Query the live allocation instead:

```bash
# free GPUs, CPUs and RAM per node, for one GPU type
python - <<'PY'
import subprocess, re
out = subprocess.run(["sinfo","-p","gpu","-h","-N","-o","%n %G %t"],
                     capture_output=True, text=True).stdout
for line in out.strip().splitlines():
    p = line.split()
    if len(p) < 3 or not p[1].startswith("gpu:a6000"):
        continue
    sc = subprocess.run(["scontrol","show","node",p[0]],
                        capture_output=True, text=True).stdout
    cfg = re.search(r"CfgTRES=(\S+)", sc).group(1)
    alloc = re.search(r"AllocTRES=(\S*)", sc).group(1)
    g = lambda pat, s: int(m.group(1)) if (m := re.search(pat, s)) else 0
    free_gpu = g(r"gres/gpu=(\d+)", cfg) - g(r"gres/gpu=(\d+)", alloc)
    if free_gpu > 0:
        print(p[0], "freeGPU", free_gpu,
              "freeCPU", g(r"cpu=(\d+)", cfg) - g(r"cpu=(\d+)", alloc))
PY
```

## Throughput, measured (ViT-B/16 @ 224, batch 64/GPU, bf16)

| type | 1 GPU | notes |
|---|---|---|
| a100 | 396 img/s | scarce; a 4-GPU job projected 7 days out |
| a6000 | 287 img/s | usually the most available |
| a40 | 274 img/s | large RAM, so easy to size, but often fully allocated |

Four a6000 give ~1070 img/s with the `unet` generator and ~1240 img/s with
`random` -- the 14% gap is the mask generator's own forward and backward pass,
and it is a real cost of the method rather than measurement noise.

`scripts/analysis/budget.py` turns these into GPU-hours. Re-measure with
`configs/timing.yaml` after any change to the forward pass.
