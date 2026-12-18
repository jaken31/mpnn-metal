# mpnn-metal

Close-to-the-metal end-to-end characterization of Linear MPNNs (**GCN**, **GraphSAGE**, **GCNII**) across modern **NVIDIA (A100, H100, H200)** and **AMD (MI300X)** GPUs.

## Scope

* **GPUs:** Stage 1: `A100`, `H100`, `H200` (Explorer) → Stage 2: + `MI300X` (`rocprof-compute`) & unlocked `ncu`
* **Models:** `GCN` (3L), `GCNII` (16L), `GraphSAGE` (3L, directed $\tilde{A} \neq \tilde{A}^T$)
* **Graphs:** `PubMed`/`Flickr`, `ogbn-arxiv`, `Reddit`, `ogbn-products` + controlled 2 MB–1 GB cache-cliff sweep
* **Settings:** $d \in \{64, 128, 256, 512\}$; **FP32 & BF16** (+ targeted FP16 overflow check); Inference & Training

## Methodology

* **Two-Layer Design:** Transparent PyTorch E2E (`COO` → `Explicit-CSR A/A^T` → `BF16` → `torch.compile` → `CUDA/HIP Graphs` → `Transform-First`) paired with bare-metal C++ CUDA/HIP probes (`cuSPARSE`/`rocSPARSE`, sub-warp gather, skinny $G_W$).
* **Measurement Hygiene:** Empirical STREAM & random-gather calibration, True-Cold / read-only LLC-Cold / Warm states, merged-interval host gaps (`nsys`/`rocprofv3`), live clock auditing (`pynvml`/`amdsmi`), and *EuroSys '24* gradient/convergence checks.

## Layout

```text
src/mpnn_metal/{data,telemetry,e2e}/  # Graph builder, clock/trace utils, PyTorch models & runner
probes/{cuda,hip}/                    # Bare-metal calibration, SpMM, gather, and skinny GEMM probes
scripts/slurm/                        # Explorer & MI300X Slurm job scripts
analysis/                             # Roofline, Zero-Fit 5-Regime Classifier, and plots
```

## Quickstart

```bash
uv sync
uv run python -m mpnn_metal.data.build_graphs --graphs ogbn-arxiv reddit ogbn-products
make -C probes/cuda && ./probes/cuda/calibrate --out results/results.jsonl
uv run python -m mpnn_metal.e2e.runner --model gcn --graph ogbn-arxiv --out results/results.jsonl
```
