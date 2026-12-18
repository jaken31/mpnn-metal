# mpnn-metal

**Close-to-the-Metal End-to-End Characterization of Linear MPNNs Across Modern NVIDIA and AMD GPUs**

This repository provides a reproducible, two-layer profiling suite designed to isolate **true GPU hardware bottlenecks** in Linear Message Passing Neural Networks (**GCN**, **GraphSAGE**, **GCNII**) across GPU generations and vendors—stripping away framework overhead, hidden matrix transposes, launch latency, and cache-state artifacts.

---

## Research Goal

Prior GNN characterizations either targeted older single-generation hardware (e.g., Volta V100 with eager FP32 PyG/DGL) or focused on CPU-sampling / PCIe-bound mini-batch pipelines, while sparse kernel papers evaluate isolated `SpMM` microbenchmarks outside full end-to-end training.

This project combines **transparent end-to-end PyTorch training/inference** with **framework-free bare-metal CUDA/HIP micro-probes** to:
1. Separate **Software Tax** vs. **Vendor Library Tax** (`cuSPARSE` / `rocSPARSE`) vs. **True Silicon Limits** (HBM bandwidth, L2/Infinity Cache cliffs, 32-thread warps vs. 64-thread wavefronts, hub load imbalance).
2. Track how end-to-end bottlenecks shift across **Ampere → Hopper → Blackwell** and **NVIDIA vs. AMD Instinct**.
3. Distill cross-vendor measurements into a predictive **5-Regime Performance Model** validated with surgical close-the-loop case studies.

---

## Target Matrix

| Dimension | Stage 1 (Active — NURC Explorer) | Stage 2 (Full Cross-Vendor Study) |
| :--- | :--- | :--- |
| **GPUs** | NVIDIA **A100**, **H100**, **H200** *(+ optional **L40**)* | + NVIDIA **B200**, AMD **MI250X / MI300X** (`rocprofv3`), unlocked `ncu` |
| **Models** | `GCN` (3L), `GCNII` (16L, 32L) | + `GraphSAGE` (3–4L, directed $\tilde{A} \neq \tilde{A}^T$) |
| **Graphs** | `ogbn-arxiv`, `Reddit`, `ogbn-products` | + `PubMed`/`Flickr` (L2-resident), `ogbn-proteins` (dense) |
| **Sweeps** | $d \in \{64, 128, 256, 512\}$; FP32 / FP16 / BF16; Inference & Training | Full matrix + NVIDIA vs. AMD hardware primitive probes |

---

## Methodology Highlights

* **Empirical Hardware Calibration First:** Every GPU SKU is calibrated for empirical STREAM HBM bandwidth, dense GEMM peak, and null-kernel launch latency before running GNN workloads.
* **Three Launch States:** Every bare-metal SpMM benchmark reports **Cold** (first-run init + preprocess), **Cache-Cold** (explicit ≥512 MB / 1 GB cache flush between reps), and **Warm** steady-state timings.
* **6-Step Software Peel Ladder:** `Naive COO (FP32)` → `CSR (FP32)` → `Explicit A^T Backward` → `BF16 / FP16` → `CUDA / HIP Graphs` → `Transform-First vs. Aggregate-First`.
* **Clock & Timer Hygiene:** Cross-checks `cudaEvent`/`hipEvent`, host `perf_counter_ns`, and `nsys`/`rocprofv3` hardware timestamps while auditing live SM/memory clocks and throttling; reports median, IQR, and p95.
* **Training Correctness (*EuroSys '24* Hygiene):** Preserves all backward activation state tensors and verifies gradient equivalence and convergence accuracy.

---

## Repository Structure

```text
mpnn-metal/
├── data/            # Canonical graph download, normalization (A & A^T), binary CSR/COO exporter
├── telemetry/       # Vendor-portable GPU clock/power sampler (pynvml / amdsmi) & 3-timer harness
├── probes/
│   ├── cuda/        # Bare-metal C++/CUDA probes (STREAM, null-launch, cusparseSpMM, gather/scatter, G_W)
│   └── hip/         # 1:1 AMD HIP / rocSPARSE / rocBLAS ports (Stage 2)
├── e2e/             # Transparent PyTorch GCN/GraphSAGE/GCNII, explicit A^T autograd, CUDA/HIP Graph runner
├── scripts/slurm/   # Slurm job scripts for Explorer / AICR / AMD nodes
└── analysis/        # Roofline metrics, 5-Regime Model fitting, and paper plot generation (from results.jsonl)
```

---

## Quickstart (Stage 1 — NVIDIA CUDA)

```bash
# 1. Prepare canonical binary CSR/COO graphs (pre-normalized once)
python data/prepare_graphs.py --graphs ogbn-arxiv reddit ogbn-products

# 2. Build and run bare-metal calibration & SpMM probes
make -C probes/cuda
./probes/cuda/calibrate --out results/results.jsonl
./probes/cuda/spmm_probe --graph data/bin/ogbn-arxiv.csr --out results/results.jsonl

# 3. Run end-to-end Linear MPNN software-peel suite
python e2e/runner.py --model gcn --graph ogbn-arxiv --out results/results.jsonl

# 4. User-space Nsight Systems profiling (no root / hardware counters required)
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  -o traces/gcn_arxiv python e2e/runner.py --model gcn --graph ogbn-arxiv
```

---

## Status

- [x] Literature review, experimental protocol, and Stage-1/Stage-2 design specs
- [ ] Stage 1: Hardware calibration + bare-metal CUDA probes on Explorer (A100 / H100 / H200 / L40)
- [ ] Stage 1: Transparent `GCN` & `GCNII` E2E software-peel sweeps + 4 pilot plots
- [ ] Stage 2: AMD ROCm/HIP port, `GraphSAGE` + full 5-graph suite, hardware counters (`ncu`/`rocprofv3`), 5-Regime Model, and surgical case studies

