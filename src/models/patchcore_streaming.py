"""Two-pass streaming GPU-projected greedy k-center coreset builder for PatchCore.

Creates a mathematically identical memory bank to `src/models/patchcore.py` (`PatchCore.fit`
and `PatchCore._greedy_coreset`) WITHOUT modifying `src/models/patchcore.py` or any frozen
repository file, and WITHOUT duplicating the full `[N, 1536]` raw FP32 feature bank in RAM.

Why this is required on 16 GB RAM / 6 GB VRAM:
- `train_200` (409,600 x 1536 FP32): original `torch.cat` duplicates 2.34 GiB -> ~4.69 GiB peak
  and hits CPU greedy fallback (~100.5 min).
- `train_full` (1,646,592 x 1536 FP32): original `torch.cat` peaks at ~19.63 GiB (> 15.23 GB RAM)
  and CPU greedy fallback takes ~27.08 hrs.

How it preserves exact mathematical parity:
1. Pass 1 streams normal training images (`shuffle=False`, `augment_180` in identical view order),
   projects `[B*H*W, 1536]` -> `[B*H*W, 128]` on CUDA using the EXACT same RNG call order
   (`np.random.default_rng(seed)` -> `standard_normal((1536, 128))` -> `/ sqrt(128.0)` -> `integers(0, N)`),
   and writes directly into a pre-allocated `[N, 128]` FP32 CUDA buffer (200 MiB for 200 imgs;
   804 MiB for 804 imgs). Full raw `[N, 1536]` embeddings are never materialized.
2. Runs exact greedy k-center selection on CUDA over the `[N, 128]` projected matrix (`cdist`,
   or independently equivalence-verified `sqnorm_gemm` / `sub_norm`), preserving initial center,
   iteration order, and `torch.argmax` tie-breaking.
3. Pass 2 re-runs the exact deterministic extraction stream and gathers only the `target_count`
   selected `1536`-dim original embeddings into a pre-allocated CPU FP32 tensor in exact
   `selected_idx` order (240 MiB for 200 imgs; 965 MiB for 804 imgs).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from .patchcore import PatchCore

VALID_DISTANCE_MODES = ("cdist", "sqnorm_gemm", "sub_norm")


@torch.no_grad()
def greedy_coreset_indices(
    pts: torch.Tensor,
    target_size: int,
    initial_idx: int,
    distance_mode: str = "cdist",
    progress_cb: Callable[[int, int, float], None] | None = None,
    progress_every: int = 5000,
) -> tuple[list[int], dict]:
    """Select `target_size` coreset indices using exact greedy k-center on `pts` (`[N, D]`)."""
    if distance_mode not in VALID_DISTANCE_MODES:
        raise ValueError(f"Unsupported distance_mode: {distance_mode!r}. Expected one of {VALID_DISTANCE_MODES}")

    n = int(pts.shape[0])
    if target_size >= n:
        return list(range(n)), {"distance_mode": distance_mode, "iters": 0, "coreset_seconds": 0.0, "ms_per_iter": 0.0}

    t0 = time.perf_counter()
    selected_idx = [int(initial_idx)]

    if distance_mode == "cdist":
        min_d = torch.cdist(pts, pts[selected_idx]).squeeze(1)
    elif distance_mode == "sqnorm_gemm":
        pts_norm2 = (pts * pts).sum(dim=1)
        c = pts[initial_idx]
        min_d = torch.clamp(pts_norm2 + pts_norm2[initial_idx] - 2.0 * (pts @ c), min=0.0)
    else:  # sub_norm
        c = pts[initial_idx]
        min_d = torch.linalg.vector_norm(pts - c, dim=1)

    for step in range(1, target_size):
        next_idx = int(torch.argmax(min_d).item())
        selected_idx.append(next_idx)

        if distance_mode == "cdist":
            nd = torch.cdist(pts, pts[next_idx:next_idx + 1]).squeeze(1)
        elif distance_mode == "sqnorm_gemm":
            c = pts[next_idx]
            nd = torch.clamp(pts_norm2 + pts_norm2[next_idx] - 2.0 * (pts @ c), min=0.0)
        else:  # sub_norm
            nd = torch.linalg.vector_norm(pts - pts[next_idx], dim=1)

        torch.minimum(min_d, nd, out=min_d)

        if progress_cb is not None and (step % progress_every == 0 or step == target_size - 1):
            if pts.is_cuda:
                torch.cuda.synchronize()
            progress_cb(step + 1, target_size, time.perf_counter() - t0)

    if pts.is_cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    iters = max(0, target_size - 1)
    return selected_idx, {
        "distance_mode": distance_mode,
        "iters": iters,
        "coreset_seconds": round(dt, 2),
        "ms_per_iter": round(1000.0 * dt / max(1, iters), 4),
    }


@torch.no_grad()
def fit_patchcore_streaming(
    model: PatchCore,
    dataloader,
    device: torch.device,
    augment_180: bool = True,
    proj_dim: int = 128,
    distance_mode: str = "cdist",
    verify_pass2_repro: bool = True,
    progress_cb: Callable[[int, int, float], None] | None = None,
    progress_every: int = 5000,
) -> dict:
    """Two-pass streaming GPU-projected PatchCore fit matching `PatchCore.fit()` exactly."""
    model.to(device)
    model.backbone.eval()

    n_images = len(dataloader.dataset)
    views_per_img = 2 if augment_180 else 1

    # Probe first batch to determine exact (H, W) and embedding dim without duplicating buffers
    first_batch = next(iter(dataloader))
    probe_imgs = first_batch["image"][:1].to(device)
    probe_emb, hw = model.extract_patch_embeddings(probe_imgs)
    fh, fw = hw
    emb_dim = int(probe_emb.shape[1])
    patches_per_view = int(fh * fw)
    full_count = n_images * views_per_img * patches_per_view
    target_count = max(128, int(round(full_count * model.coreset_sampling_ratio)))
    model.feature_map_size = (fh, fw)

    # Exact RNG sequence matching `src/models/patchcore.py` lines 97-106
    rng = np.random.default_rng(model.seed)
    proj: torch.Tensor | None = None
    if emb_dim > proj_dim:
        proj_np = rng.standard_normal((emb_dim, proj_dim)).astype(np.float32)
        proj = torch.from_numpy(proj_np).to(device) / float(np.sqrt(float(proj_dim)))
        active_dim = proj_dim
    else:
        active_dim = emb_dim

    # Pre-allocate projected bank directly on GPU (200 MiB for 200 imgs, 804 MiB for 804 imgs)
    pts = torch.empty((full_count, active_dim), dtype=torch.float32, device=device)

    # Pass 1: streaming extraction + immediate GPU projection
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_p1 = time.perf_counter()
    cursor = 0
    for batch in dataloader:
        imgs = batch["image"].to(device)
        emb, _ = model.extract_patch_embeddings(imgs)
        chunk_n = int(emb.shape[0])
        pts[cursor:cursor + chunk_n] = (emb @ proj) if proj is not None else emb
        cursor += chunk_n

        if augment_180:
            imgs_rot = torch.rot90(imgs, k=2, dims=(-2, -1))
            emb_rot, _ = model.extract_patch_embeddings(imgs_rot)
            chunk_r = int(emb_rot.shape[0])
            pts[cursor:cursor + chunk_r] = (emb_rot @ proj) if proj is not None else emb_rot
            cursor += chunk_r

    if device.type == "cuda":
        torch.cuda.synchronize()
    pass1_s = round(time.perf_counter() - t_p1, 2)
    assert cursor == full_count, f"Pass 1 patch count mismatch: {cursor} != {full_count}"

    # Pick initial center using EXACT same RNG state after projection matrix generation
    initial_idx = int(rng.integers(0, full_count))

    # Greedy k-center coreset selection on CUDA projected matrix
    selected_idx, cs_stats = greedy_coreset_indices(
        pts,
        target_size=target_count,
        initial_idx=initial_idx,
        distance_mode=distance_mode,
        progress_cb=progress_cb,
        progress_every=progress_every,
    )

    # Snapshot first few selected projected vectors if deterministic pass-2 check enabled
    check_ref_idx: dict[int, torch.Tensor] = {}
    if verify_pass2_repro and proj is not None:
        for gi in selected_idx[:min(16, len(selected_idx))]:
            check_ref_idx[gi] = pts[gi].cpu().clone()

    del pts
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Build global_index -> list of coreset output positions (preserves exact selection order!)
    idx_to_pos: dict[int, list[int]] = {}
    for pos, gi in enumerate(selected_idx):
        idx_to_pos.setdefault(int(gi), []).append(pos)

    # Pass 2: deterministic recovery of selected 1536-dim embeddings into pre-allocated CPU tensor
    coreset = torch.empty((len(selected_idx), emb_dim), dtype=torch.float32, device="cpu")
    repro_max_diff = 0.0
    recovered = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_p2 = time.perf_counter()
    cursor = 0

    def _scatter(emb_gpu: torch.Tensor, start: int) -> None:
        nonlocal recovered, repro_max_diff
        n_c = int(emb_gpu.shape[0])
        end = start + n_c
        # Fast filter: check only keys belonging to [start, end)
        local_keys = [gi for gi in range(start, end) if gi in idx_to_pos]
        if local_keys:
            local_offsets = torch.tensor([gi - start for gi in local_keys], dtype=torch.long, device=emb_gpu.device)
            gathered_gpu = emb_gpu.index_select(0, local_offsets)
            if verify_pass2_repro and proj is not None:
                for k_i, gi in enumerate(local_keys):
                    if gi in check_ref_idx:
                        p_chk = (gathered_gpu[k_i:k_i + 1] @ proj).squeeze(0).cpu()
                        diff = float((p_chk - check_ref_idx[gi]).abs().max().item())
                        if diff > repro_max_diff:
                            repro_max_diff = diff
            gathered_cpu = gathered_gpu.cpu()
            for k_i, gi in enumerate(local_keys):
                for pos in idx_to_pos[gi]:
                    coreset[pos] = gathered_cpu[k_i]
                    recovered += 1

    for batch in dataloader:
        imgs = batch["image"].to(device)
        emb, _ = model.extract_patch_embeddings(imgs)
        _scatter(emb, cursor)
        cursor += int(emb.shape[0])

        if augment_180:
            imgs_rot = torch.rot90(imgs, k=2, dims=(-2, -1))
            emb_rot, _ = model.extract_patch_embeddings(imgs_rot)
            _scatter(emb_rot, cursor)
            cursor += int(emb_rot.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    pass2_s = round(time.perf_counter() - t_p2, 2)
    assert cursor == full_count and recovered == len(selected_idx), (
        f"Pass 2 recovery mismatch: cursor={cursor}/{full_count}, recovered={recovered}/{len(selected_idx)}"
    )

    model.memory_bank = coreset.contiguous()

    return {
        "full_bank_patches": full_count,
        "coreset_patches": int(model.memory_bank.shape[0]),
        "embedding_dim": emb_dim,
        "proj_dim": active_dim,
        "feature_map_size": [fh, fw],
        "initial_idx": initial_idx,
        "selected_idx": selected_idx,
        "pass1_extract_project_seconds": pass1_s,
        "pass2_recover_seconds": pass2_s,
        "pass2_repro_max_proj_diff": repro_max_diff,
        "proj_mb": round(full_count * active_dim * 4 / (1024 ** 2), 2),
        "coreset_bank_mb": round(model.memory_bank.numel() * 4 / (1024 ** 2), 2),
        "feature_extraction_seconds": round(pass1_s + pass2_s, 2),
        **cs_stats,
    }
