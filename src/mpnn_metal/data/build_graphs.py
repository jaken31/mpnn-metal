import argparse
import time
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import scipy.sparse as sp 
import torch 
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage


MAGIC = b"GBIN0001"
HEADER_FMT = "<8siiIIQ"

#Bitflag to make graph_io
FLAG_DIRECTED = 1 << 0
FLAG_SYMMETRIC = 1 << 1
FLAG_SELF_LOOPS = 1 << 2 
FLAG_TRANSPOSE = 1 << 3 

NORM_NONE = 0
NORM_SYM_GCN = 1 
NORM_ROW_INV_DEG = 2

def load_raw_dataset(name: str, raw_dir: Path):
    if name.startswith("ogbn-"):
        with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
            dataset = PygNodePropPredDataset(name=name, root=str(raw_dir))
        data = dataset[0]
        split = dataset.get_idx_split()
        V = int(data.num_nodes)

        def idx_to_mask(idx):
            m = torch.zeros(V, dtype=torch.bool)
            m[idx] = True 
            return m 
        
        train_mask = idx_to_mask(split["train"])
        val_mask = idx_to_mask(split["valid"])
        test_mask = idx_to_mask(split["test"])
        num_classes = int(dataset.num_classes)

    else:
        raise ValueError(f"Add PyG dataset branch for {name} next")

    edge_index = data.edge_index.numpy()
    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)

    tensors = {
        "x": data.x.contiguous().float(),
        "y": data.y.squeeze(-1).contiguous().long(),
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "num_classes": num_classes
    }

    return V, src, dst, tensors

def audit_raw_graph(V: int, row: np.ndarray, col: np.ndarray) -> dict: 
    raw_E = int(len(row))
    raw_self_loops = int(np.sum(row == col))

    raw_csr = sp.csr_matrix(
        (np.ones(raw_E, dtype=np.int32), (row, col)), shape=(V,V) 
    )
    raw_csr.sum_duplicates()
    raw_dups = int(raw_E - raw_csr.nnz)
    raw_csr.data[:] = 1
    raw_csr.sort_indices()
    raw_t = raw_csr.T.tocsr()

    diff = raw_csr - raw_t
    diff.eliminate_zeros()
    raw_is_directed = bool(diff.nnz > 0)

    in_deg = np.diff(raw_csr.indptr)
    out_deg = np.diff(raw_t.indptr)
    return {
        "raw_V": V,
        "raw_E": raw_E,
        "raw_is_directed": raw_is_directed,
        "raw_num_duplicates": raw_dups,
        "raw_num_self_loops": raw_self_loops,
        "raw_isolated_in": int(np.sum(in_deg == 0)),
        "raw_isolated_out": int(np.sum(out_deg == 0)),
    }

def build_sym_csr(V: int, row: np.ndarray, col: np.ndarray) -> sp.csr_matrix:
    diag = np.arange(V, dtype=np.int64)
    all_r = np.concatenate([row, col, diag])
    all_c = np.concatenate([col, row, diag])

    csr = sp.csr_matrix(
        (np.ones(len(all_r), dtype=np.float64), (all_r, all_c)), shape=(V,V)
    )
    csr.sum_duplicates()
    csr.data[:] = 1.0
    csr.sort_indices()

    deg = np.diff(csr.indptr).astype(np.float64)
    d_inv_sqrt = np.zeros(V, dtype=np.float64) 
    nz = deg > 0
    d_inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])

    row_ids = np.repeat(np.arange(V, dtype=np.int32), np.diff(csr.indptr))
    csr.data = (d_inv_sqrt[row_ids] * d_inv_sqrt[csr.indices]).astype(np.float32)
    return csr

def build_dir_csr(V: int, row: np.ndarray, col: np.ndarray):
    keep = row != col
    r, c = row[keep], col[keep]

    csr = sp.csr_matrix(
        (np.ones(len(r), dtype=np.float64), (r, c)), shape=(V, V)
    )

    csr.sum_duplicates()
    csr.data[:] = 1.0
    csr.sort_indices()

    deg = np.diff(csr.indptr).astype(np.float64)
    d_inv = np.zeros(V, dtype=np.float64)
    nz = deg > 0
    d_inv[nz] = 1.0 / deg[nz]

    row_ids = np.repeat(np.arange(V, dtype=np.int32), np.diff(csr.indptr))
    csr.data = d_inv[row_ids].astype(np.float32) 

    csr_t = csr.T.tocsr() 
    csr_t.sort_indices()
    return csr, csr_t

def write_gbin(out_path: Path, csr: sp.csr_matrix, flags: int, norm_id: int) -> str:
    V = csr.shape[0]
    E = int(csr.nnz)
    assert V < 2**31 - 1 and E < 2**31 - 1, "Exceeds int32 CSR limit"
    assert csr.has_sorted_indices, "CSR indices must be sorted"

    rowptr = np.ascontiguousarray(csr.indptr, dtype="<i4")
    colind = np.ascontiguousarray(csr.indices, dtype="<i4")
    vals = np.ascontiguousarray(csr.data, dtype="<f4")

    header = struct.pack(HEADER_FMT, MAGIC, V, E, flags, norm_id, 0)

    tmp_path = out_path.with_suffix(".gbin.tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        rowptr.tofile(f)
        colind.tofile(f)
        vals.tofile(f)
    os.replace(tmp_path, out_path)

    h = hashlib.sha256()
    with open(out_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def degree_stats(csr: sp.csr_matrix) -> dict:
    deg = np.diff(csr.indptr).astype(np.float64)
    p50, p90, p95, p99, p999 = np.percentile(deg, [50, 90, 95, 99, 99.9])
    mean, std = float(deg.mean()), float(deg.std())
    top1_k = max(1, int(np.ceil(0.01 * len(deg))))
    top1_share = float(
        np.partition(deg, -top1_k)[-top1_k:].sum() / max(deg.sum(), 1.0)
    )
    return {
        "min": int(deg.min()),
        "avg": mean,
        "std": std,
        "cv": std / mean if mean > 0 else 0.0,
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "p999": float(p999),
        "max": int(deg.max()),
        "skew_p99_p50": float(p99 / max(p50, 1.0)),
        "top1pct_edge_share": top1_share,
        "zero_deg_rows": int(np.sum(deg == 0)),
    }

def write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical binary CSR graphs")
    parser.add_argument("--dataset", type=str, default="ogbn-arxiv")
    parser.add_argument("--out-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    V, src, dst, tensors = load_raw_dataset(args.dataset, args.raw_dir)
    row, col = dst, src
    raw_audit = audit_raw_graph(V, row, col)

    tensor_meta = {
        "num_features": int(tensors["x"].shape[1]),
        "num_classes": int(tensors["num_classes"]),
        "train_nodes": int(tensors["train_mask"].sum().item()),
        "val_nodes": int(tensors["val_mask"].sum().item()),
        "test_nodes": int(tensors["test_mask"].sum().item()),
    }

    sym_csr = build_sym_csr(V, row, col)
    sym_path = args.out_dir / f"{args.dataset}_sym.gbin"
    sym_sha = write_gbin(
        sym_path, sym_csr, FLAG_SYMMETRIC | FLAG_SELF_LOOPS, NORM_SYM_GCN
    )
    sym_deg = degree_stats(sym_csr)
    sym_meta = {
        "dataset": args.dataset,
        "variant": "sym_gcn",
        "edge_orientation": "row=dst, col=src",
        "normalization": "D^-1/2 (A_sym + I) D^-1/2",
        "V": V,
        "E": int(sym_csr.nnz),
        "is_symmetric": True,
        "has_self_loops": True,
        "csr_bytes": 4 * (V + 1) + 8 * int(sym_csr.nnz),
        "gbin_sha256": sym_sha,
        "val_min": float(sym_csr.data.min()) if sym_csr.nnz else 0.0,
        "val_max": float(sym_csr.data.max()) if sym_csr.nnz else 0.0,
        "val_sum": float(sym_csr.data.astype(np.float64).sum()),
        "degree": sym_deg,
        "raw_audit": raw_audit,
        "tensors": tensor_meta,
    }
    write_json(args.out_dir / f"{args.dataset}_sym.meta.json", sym_meta)

    dir_fwd, dir_bwd = build_dir_csr(V, row, col)
    base_dir_flag = FLAG_DIRECTED if raw_audit["raw_is_directed"] else 0 
    fwd_path = args.out_dir / f"{args.dataset}_dir_fwd.gbin"
    bwd_path = args.out_dir / f"{args.dataset}_dir_bwd.gbin"
    fwd_sha = write_gbin(fwd_path, dir_fwd, base_dir_flag, NORM_ROW_INV_DEG)
    bwd_sha = write_gbin(bwd_path, dir_bwd, base_dir_flag | FLAG_TRANSPOSE, NORM_ROW_INV_DEG)
    fwd_deg = degree_stats(dir_fwd)
    bwd_deg = degree_stats(dir_bwd)
    dir_meta = {
        "dataset": args.dataset,
        "variant": "dir_sage",
        "edge_orientation": "row=dst, col=src",
        "normalization": "D_in^-1 A",
        "V": V,
        "E": int(dir_fwd.nnz),
        "is_directed": raw_audit["raw_is_directed"],
        "is_symmetric": False,
        "has_self_loops": False,
        "csr_bytes": 4 * (V + 1) + 8 * int(dir_fwd.nnz),
        "fwd_gbin_sha256": fwd_sha,
        "bwd_gbin_sha256": bwd_sha,
        "val_min": float(dir_fwd.data.min()) if dir_fwd.nnz else 0.0,
        "val_max": float(dir_fwd.data.max()) if dir_fwd.nnz else 0.0,
        "val_sum": float(dir_fwd.data.astype(np.float64).sum()),
        "fwd_degree": fwd_deg,
        "bwd_degree": bwd_deg,
        "raw_audit": raw_audit,
        "tensors": tensor_meta,
    }
    write_json(args.out_dir / f"{args.dataset}_dir.meta.json", dir_meta)

    torch.save(tensors, args.out_dir / f"{args.dataset}_tensors.pt")

    dt = time.perf_counter() - t0
    print(f"[{args.dataset}] Built in {dt:.2f}s | V={V:,} raw_E = {raw_audit['raw_E']:,} raw_directed={raw_audit['raw_is_directed']}")
    print(f"  sym : E={sym_csr.nnz:,} | avg={sym_deg['avg']:.2f} p50={sym_deg['p50']:.0f} p99={sym_deg['p99']:.0f} max={sym_deg['max']} zero_rows={sym_deg['zero_deg_rows']}")
    print(f"  dir : E={dir_fwd.nnz:,} | fwd_max={fwd_deg['max']} (zero={fwd_deg['zero_deg_rows']}) | bwd_max={bwd_deg['max']} (zero={bwd_deg['zero_deg_rows']})")

if __name__ == "__main__":
    main()
