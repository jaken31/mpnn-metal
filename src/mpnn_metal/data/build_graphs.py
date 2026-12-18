import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import scipy.sparse as sp 
import torch 
from ogb.nodeeproppred import PygNodePropPredDataset

def load_raw_dataset(name: str, raw_dir: Path):
    if name.startswith("ogbn-"):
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
    dst = edge_index[0].astype(np.int64)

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
        (np.ones(raw_E, dtype=np.int32), (row, col), shape=(V,V)) 
    )
    raw_csr.sum_duplicates()
    raw_dups = int(raw_E - raw_csr.nnz)
    raw_csr.data[:] = 1
    raw_csr.sort_indices()

    diff = raw_csr - raw_csr.T.tocsr()
    diff.eliminate_zeros()
    raw_is_directed = bool(diff.nnz > 0)

    in_deg = np.diff(raw_csr.indptr)
    out_deg = np.diff(raw_csr.T.tocsr().indptr)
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
    all_r = np.concatencate([row, col, diag])
    all_c = np.concatencate([col, row, diag])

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
