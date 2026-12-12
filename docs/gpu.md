# GPU

The training runs on the Radeon 780M through burn and Vulkan: 1.55× faster than
the 16-thread CPU for the 72k-ladder-192k-pre configuration, with the same holdout line.

## The route

- The machine has no CUDA device: `lspci` shows an AMD Radeon 760M/780M
  integrated GPU, `vulkaninfo --summary` names `AMD Radeon 780M Graphics (RADV
  PHOENIX)` at Vulkan 1.4.354, Mesa 26.2.8, and `nvcc` is absent.
- Candle has CUDA and Metal backends only, so it cannot reach this GPU. Burn
  0.23 with `burn-wgpu` runs on Vulkan.
- The `gpu` feature adds burn and burn-wgpu; `src/gpu/` re-implements the forward
  and the step loop against burn tensors. The candle path stays the default
  build.
- `chess-distill eval-gpu` and `chess-distill train-gpu` select
  `Device::vulkan(IntegratedGpu(0))`. A run that landed on `llvmpipe` would name
  it in the device line; none did.

`--resume <dir>` continues a run from a checkpoint's weights on both paths,
`train` (candle) and `train-gpu` (burn). Adam's moments restart and the
schedule restarts at step 1, so it is a warm start, not a restore of the
optimiser's state.

`train-gpu` requires `device = "vulkan"` in the train config and refuses any
other value, and `train` (candle) accepts `cpu`, `cuda` or `metal` and rejects
`vulkan`. Before this, the field was simply ignored on the GPU path, so every
GPU run's config said `cpu` while its numbers came from the Radeon — a signal
about the wrong backend. The configs under `docs/runs/` now follow the split:
the four pre-encoding runs and `72k-slow-1536k-cpu` say `cpu`, every other run
says `vulkan`.

## The numbers

The same corpus, batch size, steps, schedule and initialisers on both backends,
one seed each:

| | CPU, 16 threads | GPU, Radeon 780M |
|---|---|---|
| 6,000 steps at batch 32, 72k corpus | 39m16s | 25m23s |
| ratio | 1.00× | **1.55×** |
| holdout loss | 2.5548 | 2.5566 |
| holdout KL | 1.6739 | 1.6757 |
| holdout overlap | 0.1894 | 0.1874 |
| holdout top-1 | 0.3740 | 0.3770 |
| holdout value | 0.3727 | 0.3862 |

The 0.0018-nat KL difference is run-to-run: the two runs differ only in
backend, and with no seed their initialisations differ too. The GPU run
`metrics.csv` leaves `top1` and `overlap` empty, because both need a
per-position argmax read back from the device; the holdout line above is where
those two numbers come from.

## Fidelity

The burn forward was pinned to candle before any training claim. It loads the
candle checkpoint `checkpoints/72k-ladder-192k-pre/final` and reproduces its holdout line on
all six numbers, exactly on five of them:

```
candle  positions 2000 loss 2.5548 entropy 0.8809 kl 1.6739 overlap 0.1894 top1 0.3740 value 0.3727
burn    positions 2000 loss 2.5548 entropy 0.8809 kl 1.6739 overlap 0.1894 top1 0.3740 value 0.3728
```

`eval-gpu` scores the same 2,000 positions as `eval`, with the same batcher and
the same six metrics. On `checkpoints/72k-single-48k-p34/final` the two agree on all six
numbers to four decimals, value included, so the GELU difference the earlier check
saw does not show at this scale.

## The lookahead

`Net::forward_with_lookahead` implements the same one-ply rule as
`src/model/lookahead.rs`, so `train-gpu` and `eval-gpu` honour the checkpoint's
`lookahead` instead of silently training the plain head. The arm at
`docs/runs/72k-single-48k-la8/` was trained and scored entirely through burn; the baseline
beside it, `docs/runs/72k-single-48k/`, is the same configuration on the same
device, so the pair carries neither the device nor the schedule into the
difference.

## Ops the backend lacked

None. The port needed matmul, transpose, swap, reshape, narrow, expand, select,
softmax, log-softmax, gelu, tanh, mean and the elementwise arithmetic, and burn
has all of them on the wgpu backend. The differences were names, not gaps:
`gelu` is a free function rather than a tensor method, the device is a
`Device::vulkan(...)` handle rather than a backend type parameter, and a tensor
is `Tensor<D>` with the backend erased.

## The first run is the slow one

The first GPU invocation compiles the SPIR-V kernels: an eval that takes 4.8 s
warm took 1m46 s cold. The 6,000-step run above already had the cache, so its
25m23s is the steady state.

## What a CUDA machine would change

Nothing in the code: `Device::cuda(...)` is the same burn device call, and the
model and loop are backend-agnostic. What changes is the ratio. The 780M has 12
compute units and shares system memory, so 1.55× is near its ceiling; a discrete
card would move the same loop by an order of magnitude more. The same code would
also run in a browser through burn's WebGPU backend, which is the reason the
burn port exists rather than a CUDA-only path.

## Artifacts

`docs/runs/72k-ladder-192k-pre-gpu/` holds the GPU run's `metrics.csv`, `train.toml`,
`eval.txt` and `run.txt`, beside the CPU run's in `docs/runs/72k-ladder-192k-pre/`.
