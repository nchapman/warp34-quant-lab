"""Bit-exact ternary packing/unpacking codecs (Flat 2-bit, 5-trit, BITCOS, and Warp-Tile BITCOS) and stats."""

from __future__ import annotations

import math
from typing import Any

import torch

from warp_quant.rco.options import decode_candidate, pack_candidate


def validate_ternary_codes(codes: torch.Tensor) -> None:
    """Ensure `codes` is a 2D integer tensor with values strictly in {-1, 0, +1}."""
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D ternary codes tensor, got shape={tuple(codes.shape)}")
    if codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"Expected signed integer ternary codes, got dtype={codes.dtype}")
    if codes.numel() > 0:
        c_min = int(codes.min().item())
        c_max = int(codes.max().item())
        if c_min < -1 or c_max > 1:
            raise ValueError(f"Ternary codes must lie in [-1, 1], got range [{c_min}, {c_max}]")


def _pack_bits_u32_le(bits_bool: torch.Tensor) -> torch.Tensor:
    """Pack a 1D boolean tensor into little-endian int32 words (`ceil(L / 32)` words)."""
    flat = bits_bool.reshape(-1)
    n = flat.numel()
    n_words = (n + 31) // 32
    if n_words == 0:
        return torch.empty(0, dtype=torch.int32, device=bits_bool.device)
    pad = n_words * 32 - n
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.bool, device=bits_bool.device)], dim=0)
    shifts = torch.arange(32, device=bits_bool.device, dtype=torch.int64)
    words = (flat.view(n_words, 32).to(torch.int64) << shifts).sum(dim=-1)
    # Convert unsigned [0, 2^32) into signed int32 via two's-complement wrap
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    return words.contiguous()


def _unpack_bits_u32_le(words_i32: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Unpack `num_bits` booleans from little-endian int32 words."""
    if num_bits == 0:
        return torch.empty(0, dtype=torch.bool, device=words_i32.device)
    shifts = torch.arange(32, device=words_i32.device, dtype=torch.int32)
    bits = ((words_i32.unsqueeze(-1) >> shifts) & 1).to(torch.bool).reshape(-1)
    return bits[:num_bits].contiguous()


def pack_flat_2bit(codes: torch.Tensor, scales: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    """Pack ternary codes {-1, 0, +1} into standard compressed-tensors W2A16 (`uint2b2`) int32 layout."""
    validate_ternary_codes(codes)
    n_out, k_in = codes.shape
    if k_in % group_size != 0 or scales.shape != (n_out, k_in // group_size):
        raise ValueError(
            f"Scale shape {tuple(scales.shape)} incompatible with codes {tuple(codes.shape)}, group_size={group_size}"
        )
    out = pack_candidate(codes.to(torch.int8), scales, num_bits=2)
    out["group_size"] = torch.tensor(group_size, dtype=torch.int32, device=codes.device)
    return out


def unpack_flat_2bit(payload: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Unpack `pack_flat_2bit` payload back to `(codes_i8, scales_bf16, group_size)`."""
    packed = payload["weight_packed"]
    scales = payload["weight_scale"].to(torch.bfloat16)
    n_out, k_in = (int(x) for x in payload["weight_shape"].tolist())
    group_size = int(payload["group_size"].item()) if "group_size" in payload else k_in // scales.shape[1]
    shifts = torch.arange(0, 32, 2, device=packed.device, dtype=torch.int32)
    codes = (((packed.unsqueeze(-1) >> shifts) & 0x3).to(torch.int8) - 2).reshape(n_out, k_in)
    validate_ternary_codes(codes)
    return codes.contiguous(), scales.contiguous(), group_size


def pack_five_trit(codes: torch.Tensor, scales: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    """Group-aligned 5-trit-per-byte base-3 packing (`ceil(group_size / 5)` uint8 bytes per group)."""
    validate_ternary_codes(codes)
    n_out, k_in = codes.shape
    if k_in % group_size != 0:
        raise ValueError(f"k_in={k_in} not divisible by group_size={group_size}")
    num_groups = k_in // group_size
    if scales.shape != (n_out, num_groups):
        raise ValueError(f"Expected scales shape {(n_out, num_groups)}, got {tuple(scales.shape)}")

    bytes_per_group = math.ceil(group_size / 5)
    padded_len = bytes_per_group * 5
    grouped_u = (codes.to(torch.int16) + 1).view(n_out, num_groups, group_size)
    if padded_len > group_size:
        pad = torch.ones((n_out, num_groups, padded_len - group_size), dtype=torch.int16, device=codes.device)
        grouped_u = torch.cat([grouped_u, pad], dim=-1)
    weights_3 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=codes.device)
    trit_bytes = (
        (grouped_u.view(n_out, num_groups, bytes_per_group, 5) * weights_3).sum(dim=-1).to(torch.uint8)
    )
    return {
        "trit_packed": trit_bytes.contiguous(),
        "weight_scale": scales.to(torch.bfloat16).contiguous(),
        "weight_shape": torch.tensor([n_out, k_in], dtype=torch.int64, device=codes.device),
        "group_size": torch.tensor(group_size, dtype=torch.int32, device=codes.device),
    }


def unpack_five_trit(payload: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Unpack `pack_five_trit` payload back to `(codes_i8, scales_bf16, group_size)`."""
    trit_bytes = payload["trit_packed"].to(torch.int16)
    scales = payload["weight_scale"].to(torch.bfloat16)
    n_out, k_in = (int(x) for x in payload["weight_shape"].tolist())
    group_size = int(payload["group_size"].item())
    num_groups = k_in // group_size
    divs = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=trit_bytes.device)
    trits = ((trit_bytes.unsqueeze(-1) // divs) % 3) - 1
    codes = trits.reshape(n_out, num_groups, -1)[:, :, :group_size].reshape(n_out, k_in).to(torch.int8)
    validate_ternary_codes(codes)
    return codes.contiguous(), scales.contiguous(), group_size


def pack_bitcos(codes: torch.Tensor, scales: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    """BITCOS (`arXiv:2609.16338`): dense presence bitmap + compacted non-zero sign vector (`2 - z` bpw).

    Stores:
    - `presence_words`: `[K // 32, N]` int32 (each word holds 32 reduction positions for output row `n`)
    - `sign_words`: `[ceil(nnz / 32)]` int32 (`1` = negative `-1`, `0` = positive `+1`, in `(n, k)` order)
    - `row_sign_offsets`: `[N + 1]` int32 bit offsets into `sign_words` for parallel row entry
    """
    validate_ternary_codes(codes)
    n_out, k_in = codes.shape
    if k_in % 32 != 0:
        raise ValueError(f"BITCOS requires k_in={k_in} divisible by 32")
    if k_in % group_size != 0:
        raise ValueError(f"k_in={k_in} not divisible by group_size={group_size}")

    nz_mask = codes != 0  # [N, K]
    # Pack [N, K // 32, 32] -> [N, K // 32] -> transpose to [K // 32, N] coalesced across output columns
    shifts = torch.arange(32, device=codes.device, dtype=torch.int64)
    p_words_nk = (nz_mask.view(n_out, k_in // 32, 32).to(torch.int64) << shifts).sum(dim=-1)
    p_words_nk = torch.where(p_words_nk >= (1 << 31), p_words_nk - (1 << 32), p_words_nk).to(torch.int32)
    presence_words = p_words_nk.transpose(0, 1).contiguous()  # [K // 32, N]

    row_counts = nz_mask.sum(dim=-1, dtype=torch.int64)
    row_sign_offsets = torch.zeros(n_out + 1, dtype=torch.int64, device=codes.device)
    row_sign_offsets[1:] = torch.cumsum(row_counts, dim=0)
    total_nnz = int(row_sign_offsets[-1].item())
    if total_nnz >= (1 << 31):
        raise ValueError(f"BITCOS row_sign_offsets overflow int32 for nnz={total_nnz}")

    neg_bits = codes[nz_mask] < 0
    sign_words = _pack_bits_u32_le(neg_bits)
    return {
        "presence_words": presence_words,
        "sign_words": sign_words,
        "row_sign_offsets": row_sign_offsets.to(torch.int32).contiguous(),
        "weight_scale": scales.to(torch.bfloat16).contiguous(),
        "weight_shape": torch.tensor([n_out, k_in], dtype=torch.int64, device=codes.device),
        "group_size": torch.tensor(group_size, dtype=torch.int32, device=codes.device),
    }


def unpack_bitcos(payload: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Unpack `pack_bitcos` payload back to `(codes_i8, scales_bf16, group_size)`."""
    presence_words = payload["presence_words"]
    sign_words = payload["sign_words"]
    row_sign_offsets = payload["row_sign_offsets"].to(torch.int64)
    scales = payload["weight_scale"].to(torch.bfloat16)
    n_out, k_in = (int(x) for x in payload["weight_shape"].tolist())
    group_size = int(payload["group_size"].item())

    p_words_nk = presence_words.transpose(0, 1).contiguous()
    shifts = torch.arange(32, device=presence_words.device, dtype=torch.int32)
    nz_mask = ((p_words_nk.unsqueeze(-1) >> shifts) & 1).to(torch.bool).reshape(n_out, k_in)

    total_nnz = int(row_sign_offsets[-1].item())
    if int(nz_mask.sum().item()) != total_nnz:
        raise ValueError("BITCOS presence popcount mismatch against row_sign_offsets[-1]")
    neg_bits = _unpack_bits_u32_le(sign_words, total_nnz)
    nz_vals = torch.where(
        neg_bits,
        torch.tensor(-1, dtype=torch.int8, device=presence_words.device),
        torch.tensor(1, dtype=torch.int8, device=presence_words.device),
    )
    codes = torch.zeros((n_out, k_in), dtype=torch.int8, device=presence_words.device)
    codes[nz_mask] = nz_vals
    return codes.contiguous(), scales.contiguous(), group_size


def pack_tile_bitcos(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    tile_n: int = 32,
    tile_k: int = 64,
) -> dict[str, torch.Tensor]:
    """Warp-Tile BITCOS layout for coalesced CUDA (`warp34`) ternary GEMV / split-K GEMM.

    Partitions `[N, K]` into `[N // tile_n, K // tile_k]` independent warp tiles (default `32 x 64` =
    1 warp of 32 output lanes x 1 `H_64` input Hadamard block = 2,048 weights/tile):
    - `tile_presence`: `[num_tiles_n, num_tiles_k, tile_k // 32, tile_n]` int32 (coalesced 128B warp loads)
    - `tile_sign_word_offsets`: `[num_tiles + 1]` int32 word offsets into `tile_sign_words`
    - `tile_sign_words`: word-aligned per-tile compacted non-zero sign packets (<= 64 int32 = 256B per tile),
      eliminating per-lane global sign gathers via warp `popc` prefix scan + shared/register shuffle.
    """
    validate_ternary_codes(codes)
    n_out, k_in = codes.shape
    if tile_n <= 0 or tile_k <= 0 or tile_k % 32 != 0:
        raise ValueError(f"Invalid tile shape ({tile_n}, {tile_k}); tile_k must be a multiple of 32")
    if n_out % tile_n != 0 or k_in % tile_k != 0:
        raise ValueError(f"Shape {(n_out, k_in)} not divisible by tile {(tile_n, tile_k)}")
    if k_in % group_size != 0:
        raise ValueError(f"k_in={k_in} not divisible by group_size={group_size}")

    nt_n = n_out // tile_n
    nt_k = k_in // tile_k
    num_tiles = nt_n * nt_k
    words_k = tile_k // 32

    # Reshape to tiles: [nt_n, nt_k, tile_n, tile_k]
    tiled = codes.view(nt_n, tile_n, nt_k, tile_k).permute(0, 2, 1, 3).contiguous()
    nz_tiled = tiled != 0

    shifts = torch.arange(32, device=codes.device, dtype=torch.int64)
    # [nt_n, nt_k, tile_n, words_k, 32] -> [nt_n, nt_k, words_k, tile_n] for coalesced lane reads
    p_u64 = (nz_tiled.view(nt_n, nt_k, tile_n, words_k, 32).to(torch.int64) << shifts).sum(dim=-1)
    p_i32 = torch.where(p_u64 >= (1 << 31), p_u64 - (1 << 32), p_u64).to(torch.int32)
    tile_presence = p_i32.permute(0, 1, 3, 2).contiguous()

    # Word-pack each tile's compacted signs independently in lane-major (lane 0..31, k 0..tile_k-1) order
    flat_tiles = tiled.view(num_tiles, tile_n * tile_k)
    flat_nz = nz_tiled.view(num_tiles, tile_n * tile_k)
    tile_nnz = flat_nz.sum(dim=-1, dtype=torch.int64)
    tile_words = (tile_nnz + 31) // 32

    word_offsets = torch.zeros(num_tiles + 1, dtype=torch.int64, device=codes.device)
    word_offsets[1:] = torch.cumsum(tile_words, dim=0)
    total_words = int(word_offsets[-1].item())
    if total_words >= (1 << 31):
        raise ValueError(f"tile_sign_word_offsets overflow int32: total_words={total_words}")

    # Vectorized compaction per tile using argsort on ~flat_nz (stable puts True first in lane-major order)
    max_words = max(int(tile_words.max().item()), 1) if num_tiles > 0 else 1
    max_bits = max_words * 32
    order = torch.argsort((~flat_nz).to(torch.int8), dim=-1, stable=True)[:, :max_bits]
    gathered_codes = torch.gather(flat_tiles, 1, order)
    pos_idx = torch.arange(max_bits, device=codes.device).unsqueeze(0)
    valid_sign_bit = (pos_idx < tile_nnz.unsqueeze(1)) & (gathered_codes < 0)

    tile_packed_2d = (valid_sign_bit.view(num_tiles, max_words, 32).to(torch.int64) << shifts).sum(dim=-1)
    tile_packed_2d = torch.where(tile_packed_2d >= (1 << 31), tile_packed_2d - (1 << 32), tile_packed_2d).to(
        torch.int32
    )
    word_valid_mask = torch.arange(max_words, device=codes.device).unsqueeze(0) < tile_words.unsqueeze(1)
    tile_sign_words = tile_packed_2d[word_valid_mask].contiguous()

    return {
        "tile_presence": tile_presence,
        "tile_sign_words": tile_sign_words,
        "tile_sign_word_offsets": word_offsets.to(torch.int32).contiguous(),
        "tile_shape": torch.tensor([tile_n, tile_k], dtype=torch.int32, device=codes.device),
        "weight_scale": scales.to(torch.bfloat16).contiguous(),
        "weight_shape": torch.tensor([n_out, k_in], dtype=torch.int64, device=codes.device),
        "group_size": torch.tensor(group_size, dtype=torch.int32, device=codes.device),
    }


def unpack_tile_bitcos(payload: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Unpack `pack_tile_bitcos` payload back to `(codes_i8, scales_bf16, group_size)`."""
    tile_presence = payload["tile_presence"]
    tile_sign_words = payload["tile_sign_words"]
    word_offsets = payload["tile_sign_word_offsets"].to(torch.int64)
    tile_n, tile_k = (int(x) for x in payload["tile_shape"].tolist())
    scales = payload["weight_scale"].to(torch.bfloat16)
    n_out, k_in = (int(x) for x in payload["weight_shape"].tolist())
    group_size = int(payload["group_size"].item())

    nt_n = n_out // tile_n
    nt_k = k_in // tile_k
    num_tiles = nt_n * nt_k

    # [nt_n, nt_k, words_k, tile_n] -> [nt_n, nt_k, tile_n, words_k, 32]
    p_lane = tile_presence.permute(0, 1, 3, 2).contiguous()
    shifts = torch.arange(32, device=tile_presence.device, dtype=torch.int32)
    nz_flat = ((p_lane.unsqueeze(-1) >> shifts) & 1).to(torch.bool).view(num_tiles, tile_n * tile_k)

    # Simulate warp-level prefix-sum decode per tile
    tile_words = word_offsets[1:] - word_offsets[:-1]
    max_words = max(int(tile_words.max().item()), 1)
    padded_words = torch.zeros((num_tiles, max_words), dtype=torch.int32, device=tile_presence.device)
    word_valid_mask = torch.arange(max_words, device=tile_presence.device).unsqueeze(
        0
    ) < tile_words.unsqueeze(1)
    padded_words[word_valid_mask] = tile_sign_words

    sign_bits_2d = ((padded_words.unsqueeze(-1) >> shifts) & 1).to(torch.bool).view(num_tiles, max_words * 32)
    # Rank of each element within its tile's non-zero stream (= exclusive prefix popcount)
    ranks = (nz_flat.to(torch.int64).cumsum(dim=-1) - 1).clamp(min=0, max=max_words * 32 - 1)
    neg_at_pos = torch.gather(sign_bits_2d, 1, ranks)

    codes_tiled = torch.where(
        ~nz_flat,
        torch.tensor(0, dtype=torch.int8, device=tile_presence.device),
        torch.where(
            neg_at_pos,
            torch.tensor(-1, dtype=torch.int8, device=tile_presence.device),
            torch.tensor(1, dtype=torch.int8, device=tile_presence.device),
        ),
    )
    codes = codes_tiled.view(nt_n, nt_k, tile_n, tile_k).permute(0, 2, 1, 3).reshape(n_out, k_in)
    return codes.contiguous(), scales.contiguous(), group_size


@torch.no_grad()
def summarize_ternary_matrix(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    tile_n: int = 32,
    tile_k: int = 64,
) -> dict[str, Any]:
    """Compute exact symbol distribution and byte/bpw costs across all 4 ternary layouts."""
    validate_ternary_codes(codes)
    n_out, k_in = codes.shape
    numel = n_out * k_in
    n_zero = int((codes == 0).sum().item())
    n_pos = int((codes == 1).sum().item())
    n_neg = int((codes == -1).sum().item())
    nnz = n_pos + n_neg
    z = n_zero / max(numel, 1)
    p_neg = n_neg / max(numel, 1)
    p_pos = n_pos / max(numel, 1)
    entropy = -sum(p * math.log2(p) for p in (p_neg, z, p_pos) if p > 0.0)

    scale_bytes = n_out * (k_in // group_size) * 2
    scale_bpw = (scale_bytes * 8.0) / max(numel, 1)

    flat2_sym_bytes = numel // 4
    five_trit_sym_bytes = n_out * (k_in // group_size) * math.ceil(group_size / 5)
    bitcos_presence_bytes = numel // 8
    bitcos_sign_bytes = ((nnz + 31) // 32) * 4
    bitcos_offset_bytes = (n_out + 1) * 4
    bitcos_sym_bytes = bitcos_presence_bytes + bitcos_sign_bytes

    if n_out % tile_n == 0 and k_in % tile_k == 0 and tile_k % 32 == 0:
        nt_n, nt_k = n_out // tile_n, k_in // tile_k
        nz_tiled = (codes != 0).view(nt_n, tile_n, nt_k, tile_k).permute(0, 2, 1, 3)
        tile_nnz = nz_tiled.reshape(nt_n * nt_k, tile_n * tile_k).sum(dim=-1, dtype=torch.int64)
        tile_sign_words = int(((tile_nnz + 31) // 32).sum().item())
        tile_sign_bytes = tile_sign_words * 4
        tile_offset_bytes = (nt_n * nt_k + 1) * 4
        tile_total_sym_bytes = bitcos_presence_bytes + tile_sign_bytes + tile_offset_bytes
    else:
        tile_total_sym_bytes = bitcos_sym_bytes + bitcos_offset_bytes

    return {
        "shape": [n_out, k_in],
        "numel": numel,
        "group_size": group_size,
        "counts": {"neg": n_neg, "zero": n_zero, "pos": n_pos, "nnz": nnz},
        "zero_density": round(z, 6),
        "shannon_entropy_bpw": round(entropy, 6),
        "scale_bytes": scale_bytes,
        "scale_bpw": round(scale_bpw, 6),
        "flat_2bit": {
            "symbol_bytes": flat2_sym_bytes,
            "total_bytes": flat2_sym_bytes + scale_bytes,
            "symbol_bpw": 2.0,
            "total_bpw": round(2.0 + scale_bpw, 6),
        },
        "five_trit": {
            "symbol_bytes": five_trit_sym_bytes,
            "total_bytes": five_trit_sym_bytes + scale_bytes,
            "symbol_bpw": round((five_trit_sym_bytes * 8.0) / max(numel, 1), 6),
            "total_bpw": round(((five_trit_sym_bytes + scale_bytes) * 8.0) / max(numel, 1), 6),
        },
        "bitcos": {
            "symbol_bytes": bitcos_sym_bytes,
            "index_bytes": bitcos_offset_bytes,
            "total_bytes": bitcos_sym_bytes + bitcos_offset_bytes + scale_bytes,
            "symbol_bpw": round((bitcos_sym_bytes * 8.0) / max(numel, 1), 6),
            "total_bpw": round(
                ((bitcos_sym_bytes + bitcos_offset_bytes + scale_bytes) * 8.0) / max(numel, 1), 6
            ),
        },
        "tile_bitcos": {
            "tile_shape": [tile_n, tile_k],
            "symbol_plus_index_bytes": tile_total_sym_bytes,
            "total_bytes": tile_total_sym_bytes + scale_bytes,
            "symbol_bpw": round((tile_total_sym_bytes * 8.0) / max(numel, 1), 6),
            "total_bpw": round(((tile_total_sym_bytes + scale_bytes) * 8.0) / max(numel, 1), 6),
        },
    }


@torch.no_grad()
def summarize_ternary_allocation(
    manifest: dict[str, Any],
    candidates: dict[str, list[dict[str, Any]]],
    choices: list[int] | tuple[int, ...],
) -> dict[str, Any] | None:
    """Aggregate BITCOS / Tile-BITCOS / 5-trit / W4 mixed-precision byte & bpw stats across an RCO allocation."""
    groups = manifest["groups"]
    if len(choices) != len(groups):
        raise ValueError(f"choices length {len(choices)} != groups length {len(groups)}")

    per_matrix: dict[str, dict[str, Any]] = {}
    ternary_numel = 0
    ternary_zeros = 0
    non_ternary_numel = 0
    non_ternary_bytes = 0

    tot_flat2 = 0
    tot_5trit = 0
    tot_bitcos = 0
    tot_tile_bitcos = 0

    for grp, choice in zip(groups, choices, strict=True):
        c_idx = int(choice)
        for m_name in grp["members"]:
            cand = candidates[m_name][c_idx]
            codes = cand["codes"]
            scales = cand["scales"]
            gsize = int(cand["group_size"])
            is_tern = bool(cand.get("ternary", False)) or (
                int(cand["num_bits"]) == 2
                and float(cand.get("code_offset", 0.0)) == 0.0
                and int(codes.min().item()) >= -1
                and int(codes.max().item()) <= 1
            )
            if is_tern:
                st = summarize_ternary_matrix(codes, scales, gsize)
                per_matrix[m_name] = st
                ternary_numel += int(st["numel"])
                ternary_zeros += int(st["counts"]["zero"])
                tot_flat2 += int(st["flat_2bit"]["total_bytes"])
                tot_5trit += int(st["five_trit"]["total_bytes"])
                tot_bitcos += int(st["bitcos"]["total_bytes"])
                tot_tile_bitcos += int(st["tile_bitcos"]["total_bytes"])
            else:
                numel = int(codes.numel())
                b_cost = int(cand["bytes"])
                non_ternary_numel += numel
                non_ternary_bytes += b_cost

    if ternary_numel == 0:
        return None

    total_numel = ternary_numel + non_ternary_numel
    agg_z = ternary_zeros / max(ternary_numel, 1)
    return {
        "ternary_matrices": len(per_matrix),
        "ternary_weights": ternary_numel,
        "non_ternary_weights": non_ternary_numel,
        "total_eligible_weights": total_numel,
        "ternary_zero_density": round(agg_z, 6),
        "ternary_only_bpw": {
            "flat_2bit": round((tot_flat2 * 8.0) / ternary_numel, 6),
            "five_trit": round((tot_5trit * 8.0) / ternary_numel, 6),
            "bitcos": round((tot_bitcos * 8.0) / ternary_numel, 6),
            "tile_bitcos": round((tot_tile_bitcos * 8.0) / ternary_numel, 6),
        },
        "eligible_text_total_bytes": {
            "ct_flat_2bit_plus_high": tot_flat2 + non_ternary_bytes,
            "five_trit_plus_high": tot_5trit + non_ternary_bytes,
            "bitcos_plus_high": tot_bitcos + non_ternary_bytes,
            "tile_bitcos_plus_high": tot_tile_bitcos + non_ternary_bytes,
        },
        "eligible_text_effective_bpw": {
            "ct_flat_2bit_plus_high": round(((tot_flat2 + non_ternary_bytes) * 8.0) / total_numel, 6),
            "five_trit_plus_high": round(((tot_5trit + non_ternary_bytes) * 8.0) / total_numel, 6),
            "bitcos_plus_high": round(((tot_bitcos + non_ternary_bytes) * 8.0) / total_numel, 6),
            "tile_bitcos_plus_high": round(((tot_tile_bitcos + non_ternary_bytes) * 8.0) / total_numel, 6),
        },
        "matrices": per_matrix,
    }


def dequantize_ternary(
    codes: torch.Tensor, scales: torch.Tensor, group_size: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize validated ternary codes and group scales."""
    validate_ternary_codes(codes)
    return decode_candidate(codes, scales, group_size, dtype=dtype, code_offset=0.0)


def build_bitcos_nibble_lut4() -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 256-entry (`1 KiB`) `(m4 << 4) | s4 -> int8x4` LUT for PDEP-free CUDA `dp4a` unpacking.

    Sign bit polarity matches `pack_bitcos` and `pack_tile_bitcos` (IEEE-754 sign convention:
    `bit = 1` encodes `-1`, `bit = 0` encodes `+1`).

    Returns:
      - `lut4`: `[256, 4]` `int8` table mapping `(m4 << 4) | (s_pack & ((1 << popc(m4)) - 1))`
        to the exact 4 ternary weights in `{-1, 0, +1}^4`.
      - `popc4`: `[16]` `int32` popcount table for 4-bit non-zero masks `m4 in 0..15`.
    """
    lut4 = torch.zeros((256, 4), dtype=torch.int8)
    popc4 = torch.zeros(16, dtype=torch.int32)
    for m4 in range(16):
        c = bin(m4).count("1")
        popc4[m4] = c
        for s4 in range(1 << c):
            idx = (m4 << 4) | s4
            s_cur = 0
            for j in range(4):
                if (m4 >> j) & 1:
                    neg_bit = (s4 >> s_cur) & 1
                    lut4[idx, j] = -1 if neg_bit else 1
                    s_cur += 1
    return lut4, popc4
