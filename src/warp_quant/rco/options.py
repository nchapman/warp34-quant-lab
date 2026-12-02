"""Declarative quantization options, MSE scale search, Cholesky GPTQ candidate solver, and lossless CT packing."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuantOption:
    name: str
    num_bits: int
    group_size: int
    mse_scale: bool = True
    actorder: str | None = "weight"
    code_offset: float = 0.0
    ternary: bool = False

    def validate(self) -> None:
        if self.ternary and self.num_bits != 2:
            raise ValueError(
                f"Ternary QuantOption {self.name} requires carrier num_bits=2, got {self.num_bits}"
            )
        if self.ternary and self.code_offset != 0.0:
            raise ValueError(
                f"Ternary QuantOption {self.name} requires code_offset=0.0, got {self.code_offset}"
            )
        if self.num_bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported num_bits={self.num_bits} in {self.name}")
        if self.group_size <= 0 or (self.group_size & (self.group_size - 1)) != 0:
            raise ValueError(f"group_size must be a positive power of 2, got {self.group_size}")
        if self.actorder not in (None, "none", "weight", "static"):
            raise ValueError(f"Unsupported actorder={self.actorder}")
        if not (-1.0 <= self.code_offset <= 1.0):
            raise ValueError(f"code_offset must be in [-1.0, 1.0], got {self.code_offset}")

    @property
    def qmin(self) -> int:
        return -1 if self.ternary else -(1 << (self.num_bits - 1))

    @property
    def qmax(self) -> int:
        return 1 if self.ternary else (1 << (self.num_bits - 1)) - 1

    @property
    def bpw(self) -> float:
        base_bits = 1.585 if self.ternary else float(self.num_bits)
        return base_bits + 16.0 / float(self.group_size)


OPTIONS: dict[str, QuantOption] = {
    "w158_g32": QuantOption("w158_g32", num_bits=2, group_size=32, ternary=True),
    "w158_g64": QuantOption("w158_g64", num_bits=2, group_size=64, ternary=True),
    "w158_g128": QuantOption("w158_g128", num_bits=2, group_size=128, ternary=True),
    "w2_g64": QuantOption("w2_g64", num_bits=2, group_size=64),
    "w2_g64_sym": QuantOption("w2_g64_sym", num_bits=2, group_size=64, code_offset=0.5),
    "w2_g128": QuantOption("w2_g128", num_bits=2, group_size=128),
    "w2_g128_sym": QuantOption("w2_g128_sym", num_bits=2, group_size=128, code_offset=0.5),
    "w4_g32": QuantOption("w4_g32", num_bits=4, group_size=32),
    "w4_g64": QuantOption("w4_g64", num_bits=4, group_size=64),
    "w4_g128": QuantOption("w4_g128", num_bits=4, group_size=128),
    "w8_g64": QuantOption("w8_g64", num_bits=8, group_size=64),
    "w8_g128": QuantOption("w8_g128", num_bits=8, group_size=128),
}

_SPEC_RE = re.compile(r"^w(158|[248])_g(\d+)(_sym)?$")


def resolve_option(spec: str | QuantOption) -> QuantOption:
    if isinstance(spec, QuantOption):
        spec.validate()
        return spec
    if spec in OPTIONS:
        return OPTIONS[spec]
    m = _SPEC_RE.match(spec)
    if not m:
        raise ValueError(
            f"Unknown QuantOption spec '{spec}' (expected e.g. 'w158_g64', 'w158_g128', 'w2_g64', 'w4_g64', 'w8_g64')"
        )
    is_ternary = m.group(1) == "158"
    if is_ternary and m.group(3):
        raise ValueError(f"Ternary option '{spec}' is already symmetric; drop '_sym'")
    opt = QuantOption(
        name=spec,
        num_bits=2 if is_ternary else int(m.group(1)),
        group_size=int(m.group(2)),
        code_offset=0.5 if m.group(3) else 0.0,
        ternary=is_ternary,
    )
    opt.validate()
    return opt


def resolve_options(
    specs: list[str | QuantOption] | tuple[str | QuantOption, ...],
) -> tuple[QuantOption, ...]:
    if len(specs) < 1:
        raise ValueError("RCO requires at least one quantization option")
    opts = tuple(resolve_option(s) for s in specs)
    names = [o.name for o in opts]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate quantization options: {names}")
    return opts


@torch.no_grad()
def find_mse_scale(
    w_f32: torch.Tensor,
    num_bits: int,
    group_size: int,
    grid_points: int = 81,
    *,
    code_offset: float = 0.0,
    ternary: bool = False,
) -> torch.Tensor:
    """Vectorized MSE clipping search for signed integer grid [-2^(b-1), 2^(b-1)-1] (or {-1,0,+1} when ternary)."""
    n_out, k_in = w_f32.shape
    if k_in % group_size != 0:
        raise ValueError(f"in_features={k_in} not divisible by group_size={group_size}")
    grouped = w_f32.view(n_out, k_in // group_size, group_size)
    amax = grouped.abs().amax(dim=-1)
    if ternary:
        if code_offset != 0.0:
            raise ValueError(f"ternary MSE scale search requires code_offset=0.0, got {code_offset}")
        # Exact Max-Lloyd ternary search: sweep deadzone threshold tau = r * amax, assign {-1, 0, +1},
        # and solve exact closed-form least-squares BF16 scale s* = sum(|w_i| for |w_i| > tau) / nnz.
        best_scale = (amax * 0.5).clamp(min=1e-7).to(torch.bfloat16).float()
        best_err = torch.full_like(best_scale, float("inf"))
        n_pts = max(grid_points, 101)
        for r in torch.linspace(0.05, 0.90, n_pts, device=w_f32.device, dtype=torch.float32):
            tau = (amax * r).unsqueeze(-1)
            c_int = torch.where(grouped > tau, 1.0, torch.where(grouped < -tau, -1.0, 0.0))
            nnz = c_int.abs().sum(dim=-1).clamp(min=1.0)
            s_ls = ((grouped * c_int).sum(dim=-1) / nnz).clamp(min=1e-7).to(torch.bfloat16).float()
            # Re-quantize with the actual BF16 scale so Voronoi boundaries match `round(w / s_bf16)`
            c_rt = torch.clamp(torch.round(grouped / s_ls.unsqueeze(-1)), -1.0, 1.0)
            q = c_rt * s_ls.unsqueeze(-1)
            err = (grouped - q).square().sum(dim=-1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_scale = torch.where(mask, s_ls, best_scale)
        return best_scale.to(torch.bfloat16)

    qmin = -(1 << (num_bits - 1))
    qmax = (1 << (num_bits - 1)) - 1
    max_level = max(abs(qmin + code_offset), abs(qmax + code_offset))
    denom = float(qmax + code_offset) if num_bits > 2 else max(max_level, 1.5)
    base_scale = (amax / denom).clamp(min=1e-7)
    best_scale = (amax / float(max(max_level, 1.0))).clamp(min=1e-7).to(torch.bfloat16).float()
    best_err = torch.full_like(base_scale, float("inf"))
    for r in torch.linspace(0.20, 1.05, grid_points, device=w_f32.device, dtype=torch.float32):
        cand = (base_scale * r).clamp(min=1e-7).to(torch.bfloat16).float()
        c_int = torch.clamp(torch.round(grouped / cand.unsqueeze(-1) - code_offset), qmin, qmax)
        q = (c_int + code_offset) * cand.unsqueeze(-1)
        err = (grouped - q).square().sum(dim=-1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_scale = torch.where(mask, cand, best_scale)
    return best_scale.to(torch.bfloat16)


def packed_byte_cost(shape: tuple[int, int], option: QuantOption) -> int:
    """Exact byte cost of compressed-tensors (weight_packed [int32], weight_scale [bf16], weight_shape [int64])."""
    n_out, k_in = shape
    if k_in % option.group_size != 0:
        raise ValueError(f"k_in={k_in} not divisible by group_size={option.group_size}")
    lanes = 32 // option.num_bits
    if k_in % lanes != 0:
        raise ValueError(f"k_in={k_in} not divisible by packing lanes={lanes}")
    packed_bytes = n_out * (k_in // lanes) * 4
    scale_bytes = n_out * (k_in // option.group_size) * 2
    shape_bytes = 2 * 8
    return packed_bytes + scale_bytes + shape_bytes


@torch.no_grad()
def refine_hessian_cd(
    weight_f32: torch.Tensor,
    norm_hessian: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    num_bits: int,
    group_size: int,
    *,
    passes: int = 4,
    dampening_frac: float = 0.01,
    code_offset: float = 0.0,
    ternary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Seidel coordinate descent over group scales and integer codes on Tr((W - Q) H (W - Q)^T)."""
    if passes <= 0:
        return codes, scales
    qmin = -1 if ternary else -(1 << (num_bits - 1))
    qmax = 1 if ternary else (1 << (num_bits - 1)) - 1
    w_f = weight_f32.detach().float()
    h_f = norm_hessian.detach().float().clone()
    diag_mean = h_f.diagonal().mean().clamp(min=1e-12)
    h_f.diagonal().add_(dampening_frac * diag_mean)
    h_diag = h_f.diagonal().clamp(min=1e-12)

    c_mat = codes.to(device=w_f.device, dtype=torch.float32).clone()
    eff_c_mat = c_mat + code_offset
    s_mat = scales.to(device=w_f.device, dtype=torch.bfloat16).float().clone()
    n_out, k_in = w_f.shape
    num_groups = k_in // group_size
    idx = torch.arange(k_in, device=w_f.device).view(num_groups, group_size)
    h_blocks = h_f[idx.unsqueeze(2), idx.unsqueeze(1)].contiguous()

    q_mat = (eff_c_mat.view(n_out, num_groups, group_size) * s_mat.unsqueeze(-1)).view(n_out, k_in)
    rh = (w_f - q_mat) @ h_f

    for _ in range(passes):
        for g in range(num_groups):
            g0, g1 = g * group_size, (g + 1) * group_size
            s_g = s_mat[:, g]
            c_g = c_mat[:, g0:g1]
            eff_c_g = eff_c_mat[:, g0:g1]
            q_g_old = q_mat[:, g0:g1].clone()
            q_g = q_g_old.clone()
            rh_g = rh[:, g0:g1].clone()
            h_gg = h_blocks[g]
            hd_g = h_diag[g0:g1]

            # 1. Exact 1-group Newton scale step before column code sweep
            ch_g = eff_c_g @ h_gg
            num = (eff_c_g * rh_g).sum(dim=-1)
            den = (eff_c_g * ch_g).sum(dim=-1).clamp(min=1e-12)
            s_new = (s_g + num / den).clamp(min=1e-7).to(torch.bfloat16).float()
            ds = s_new - s_g
            s_g = s_new
            q_g = eff_c_g * s_g.unsqueeze(-1)
            rh_g = rh_g - ch_g * ds.unsqueeze(-1)

            # 2. Exact coordinate-descent code sweep within group g
            for j in range(group_size):
                q_j = q_g[:, j]
                q_star = q_j + rh_g[:, j] / hd_g[j]
                c_new = torch.clamp(torch.round(q_star / s_g - code_offset), qmin, qmax)
                eff_new = c_new + code_offset
                q_new = eff_new * s_g
                dq = q_new - q_j
                c_g[:, j] = c_new
                eff_c_g[:, j] = eff_new
                q_g[:, j] = q_new
                rh_g.addmm_(dq.unsqueeze(1), h_gg[j : j + 1, :], alpha=-1.0)

            # 3. Exact 1-group Newton scale polish after column code sweep
            ch_g = eff_c_g @ h_gg
            num = (eff_c_g * rh_g).sum(dim=-1)
            den = (eff_c_g * ch_g).sum(dim=-1).clamp(min=1e-12)
            s_new = (s_g + num / den).clamp(min=1e-7).to(torch.bfloat16).float()
            s_g = s_new
            q_g = eff_c_g * s_g.unsqueeze(-1)

            s_mat[:, g] = s_g
            q_mat[:, g0:g1] = q_g
            dq_g = q_g - q_g_old
            rh.addmm_(dq_g, h_f[g0:g1, :], alpha=-1.0)

    return c_mat.to(torch.int8), s_mat.to(torch.bfloat16)


@torch.no_grad()
def refine_hessian_cd_3d(
    weights_3d_f32: torch.Tensor,
    norm_hessians_3d: torch.Tensor,
    codes_3d: torch.Tensor,
    scales_3d: torch.Tensor,
    num_bits: int,
    group_size: int,
    *,
    passes: int = 2,
    dampening_frac: float = 0.01,
    code_offset: float = 0.0,
    ternary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 3D Gauss-Seidel coordinate descent for per-expert weights [E, N, K] and Hessians [E, K, K]."""
    if passes <= 0:
        return codes_3d, scales_3d
    qmin = -1 if ternary else -(1 << (num_bits - 1))
    qmax = 1 if ternary else (1 << (num_bits - 1)) - 1
    w_f = weights_3d_f32.detach().float()
    h_f = norm_hessians_3d.detach().float().clone()
    num_exp, n_out, k_in = w_f.shape
    num_groups = k_in // group_size

    diag = h_f.diagonal(dim1=-2, dim2=-1)
    diag_mean = diag.mean(dim=-1, keepdim=True).clamp(min=1e-12)
    diag.add_(dampening_frac * diag_mean)
    h_diag = h_f.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12)

    c_mat = codes_3d.to(device=w_f.device, dtype=torch.float32).clone()
    eff_c_mat = c_mat + code_offset
    s_mat = scales_3d.to(device=w_f.device, dtype=torch.bfloat16).float().clone()
    idx = torch.arange(k_in, device=w_f.device).view(num_groups, group_size)
    h_blocks = h_f[:, idx.unsqueeze(2), idx.unsqueeze(1)].contiguous()

    q_mat = (eff_c_mat.view(num_exp, n_out, num_groups, group_size) * s_mat.unsqueeze(-1)).view(
        num_exp, n_out, k_in
    )
    rh = torch.bmm(w_f - q_mat, h_f)

    for _ in range(passes):
        for g in range(num_groups):
            g0, g1 = g * group_size, (g + 1) * group_size
            s_g = s_mat[:, :, g]
            c_g = c_mat[:, :, g0:g1]
            eff_c_g = eff_c_mat[:, :, g0:g1]
            q_g_old = q_mat[:, :, g0:g1].clone()
            q_g = q_g_old.clone()
            rh_g = rh[:, :, g0:g1].clone()
            h_gg = h_blocks[:, g]
            hd_g = h_diag[:, g0:g1]

            ch_g = torch.bmm(eff_c_g, h_gg)
            num = (eff_c_g * rh_g).sum(dim=-1)
            den = (eff_c_g * ch_g).sum(dim=-1).clamp(min=1e-12)
            s_new = (s_g + num / den).clamp(min=1e-7).to(torch.bfloat16).float()
            ds = s_new - s_g
            s_g = s_new
            q_g = eff_c_g * s_g.unsqueeze(-1)
            rh_g = rh_g - ch_g * ds.unsqueeze(-1)

            for j in range(group_size):
                q_j = q_g[:, :, j]
                q_star = q_j + rh_g[:, :, j] / hd_g[:, j : j + 1]
                c_new = torch.clamp(torch.round(q_star / s_g - code_offset), qmin, qmax)
                eff_new = c_new + code_offset
                q_new = eff_new * s_g
                dq = q_new - q_j
                c_g[:, :, j] = c_new
                eff_c_g[:, :, j] = eff_new
                q_g[:, :, j] = q_new
                rh_g.baddbmm_(dq.unsqueeze(2), h_gg[:, j : j + 1, :], alpha=-1.0)

            ch_g = torch.bmm(eff_c_g, h_gg)
            num = (eff_c_g * rh_g).sum(dim=-1)
            den = (eff_c_g * ch_g).sum(dim=-1).clamp(min=1e-12)
            s_new = (s_g + num / den).clamp(min=1e-7).to(torch.bfloat16).float()
            s_g = s_new
            q_g = eff_c_g * s_g.unsqueeze(-1)

            s_mat[:, :, g] = s_g
            q_mat[:, :, g0:g1] = q_g
            dq_g = q_g - q_g_old
            rh.baddbmm_(dq_g, h_f[:, g0:g1, :], alpha=-1.0)

    return c_mat.to(torch.int8), s_mat.to(torch.bfloat16)


@torch.no_grad()
def _cholesky_gptq_with_offset_3d(
    w_3d_f32: torch.Tensor,
    norm_h_3d: torch.Tensor,
    scale_3d: torch.Tensor,
    num_bits: int,
    group_size: int,
    *,
    code_offset: float,
    blocksize: int = 128,
    dampening_frac: float = 0.01,
) -> torch.Tensor:
    """Batched 3D block Cholesky GPTQ supporting non-zero half-integer code_offset (e.g. +0.5)."""
    num_exp, n_out, k_in = w_3d_f32.shape
    qmin = -(1 << (num_bits - 1))
    qmax = (1 << (num_bits - 1)) - 1
    h_f = norm_h_3d.detach().float().clone()
    diag = h_f.diagonal(dim1=-2, dim2=-1)
    diag_mean = diag.mean(dim=-1, keepdim=True).clamp(min=1e-12)
    diag.add_(dampening_frac * diag_mean)

    h_inv_u = None
    last_exc: RuntimeError | None = None
    for extra_damp in (0.0, 0.05, 0.15, 0.50):
        if extra_damp > 0.0:
            diag.add_(extra_damp * diag_mean)
        try:
            l_mat = torch.linalg.cholesky(h_f)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv_u = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError as exc:
            last_exc = exc
    if h_inv_u is None:
        raise RuntimeError(
            f"Batched 3D Cholesky GPTQ failed after escalating dampening (shape={tuple(w_3d_f32.shape)}): {last_exc}"
        ) from last_exc

    w_work = w_3d_f32.detach().float().clone()
    s_exp = scale_3d.detach().float().repeat_interleave(group_size, dim=-1)
    c_out = torch.empty((num_exp, n_out, k_in), dtype=torch.int8, device=w_3d_f32.device)

    for b0 in range(0, k_in, blocksize):
        b1 = min(b0 + blocksize, k_in)
        w_blk = w_work[:, :, b0:b1].clone()
        err_blk = torch.empty_like(w_blk)
        hinv_blk = h_inv_u[:, b0:b1, b0:b1]
        for j in range(b1 - b0):
            col = w_blk[:, :, j]
            sj = s_exp[:, :, b0 + j]
            d_jj = hinv_blk[:, j, j].unsqueeze(-1)
            c_col = torch.clamp(torch.round(col / sj - code_offset), qmin, qmax)
            c_out[:, :, b0 + j] = c_col.to(torch.int8)
            q_col = (c_col + code_offset) * sj
            err = (col - q_col) / d_jj
            err_blk[:, :, j] = err
            if j + 1 < b1 - b0:
                w_blk[:, :, j + 1 :].baddbmm_(err.unsqueeze(2), hinv_blk[:, j : j + 1, j + 1 :], alpha=-1.0)
        if b1 < k_in:
            w_work[:, :, b1:].baddbmm_(err_blk, h_inv_u[:, b0:b1, b1:], alpha=-1.0)

    return c_out.contiguous()


@torch.no_grad()
def _cholesky_gptq_with_offset(
    w_f32: torch.Tensor,
    norm_h: torch.Tensor,
    scale: torch.Tensor,
    num_bits: int,
    group_size: int,
    *,
    code_offset: float,
    actorder: str | None,
    blocksize: int,
    dampening_frac: float,
    ternary: bool = False,
) -> tuple[torch.Tensor, float]:
    """Exact block Cholesky GPTQ supporting non-zero half-integer code_offset or symmetric ternary {-1,0,+1}."""
    n_out, k_in = w_f32.shape
    qmin = -1 if ternary else -(1 << (num_bits - 1))
    qmax = 1 if ternary else (1 << (num_bits - 1)) - 1
    h_f = norm_h.detach().float().clone()
    diag_mean = h_f.diagonal().mean().clamp(min=1e-12)
    h_f.diagonal().add_(dampening_frac * diag_mean)

    if actorder == "weight":
        perm = torch.argsort(w_f32.square().sum(dim=0), descending=True)
    elif actorder == "static":
        perm = torch.argsort(h_f.diagonal(), descending=True)
    else:
        perm = torch.arange(k_in, device=w_f32.device)
    inv_perm = torch.argsort(perm)

    w_p = w_f32[:, perm].clone()
    h_p = h_f[perm][:, perm]
    h_inv_u = None
    last_exc: RuntimeError | None = None
    for extra_damp in (0.0, 0.05, 0.15, 0.50):
        if extra_damp > 0.0:
            h_p.diagonal().add_(extra_damp * diag_mean)
        try:
            chol_l = torch.linalg.cholesky(h_p)
            h_inv = torch.cholesky_inverse(chol_l)
            h_inv_u = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError as exc:
            last_exc = exc
    if h_inv_u is None:
        raise RuntimeError(
            f"2D Cholesky GPTQ failed after escalating dampening (shape={tuple(w_f32.shape)}): {last_exc}"
        ) from last_exc

    s_exp_p = scale.float().repeat_interleave(group_size, dim=1)[:, perm]
    c_p = torch.empty((n_out, k_in), dtype=torch.int8, device=w_f32.device)
    loss_acc = torch.zeros(1, dtype=torch.float32, device=w_f32.device)

    for b0 in range(0, k_in, blocksize):
        b1 = min(b0 + blocksize, k_in)
        w_blk = w_p[:, b0:b1].clone()
        err_blk = torch.empty_like(w_blk)
        hinv_blk = h_inv_u[b0:b1, b0:b1]
        for j in range(b1 - b0):
            col = w_blk[:, j]
            sj = s_exp_p[:, b0 + j]
            d_jj = hinv_blk[j, j]
            c_col = torch.clamp(torch.round(col / sj - code_offset), qmin, qmax)
            c_p[:, b0 + j] = c_col.to(torch.int8)
            q_col = (c_col + code_offset) * sj
            err = (col - q_col) / d_jj
            err_blk[:, j] = err
            loss_acc.add_(err.square().sum() * 0.5)
            if j + 1 < b1 - b0:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * hinv_blk[j, j + 1 :].unsqueeze(0)
        if b1 < k_in:
            w_p[:, b1:] -= err_blk @ h_inv_u[b0:b1, b1:]

    return c_p[:, inv_perm].contiguous(), float(loss_acc.item())


@torch.no_grad()
def quantize_candidate(
    weight_rot: torch.Tensor,
    hessian_rot: torch.Tensor,
    num_samples: torch.Tensor | int,
    option: QuantOption,
    *,
    dampening_frac: float = 0.01,
    blocksize: int = 128,
    cd_passes: int | None = None,
) -> dict[str, torch.Tensor | int | float | str]:
    """Run Cholesky GPTQ + Hessian coordinate descent for one QuantOption."""
    from compressed_tensors.quantization import QuantizationArgs
    from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight

    option.validate()
    if weight_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape={tuple(weight_rot.shape)}")
    n_out, k_in = weight_rot.shape
    w_f32 = weight_rot.detach().float().clone()
    qmin = option.qmin
    qmax = option.qmax
    if option.mse_scale:
        scale = find_mse_scale(
            w_f32,
            option.num_bits,
            option.group_size,
            code_offset=option.code_offset,
            ternary=option.ternary,
        )
    else:
        max_level = float(max(abs(qmin + option.code_offset), abs(qmax + option.code_offset), 1.0))
        grouped = w_f32.view(n_out, k_in // option.group_size, option.group_size)
        scale = (grouped.abs().amax(dim=-1) / max_level).clamp(min=1e-7).to(torch.bfloat16)

    actorder = None if option.actorder in (None, "none") else option.actorder
    if isinstance(num_samples, torch.Tensor):
        denom = num_samples.clamp(min=1).to(hessian_rot.device, dtype=torch.float32)
    else:
        denom = float(max(int(num_samples), 1))
    norm_h = (hessian_rot.detach().to(torch.float32) / denom).contiguous()

    if option.code_offset == 0.0 and not option.ternary:
        zp = torch.zeros_like(scale, dtype=torch.int32)
        qargs = QuantizationArgs(
            num_bits=option.num_bits,
            type="int",
            symmetric=True,
            strategy="group",
            group_size=option.group_size,
            actorder=actorder,
        )
        # Pass clones because quantize_weight overwrites weights and hessians in-place under actorder!
        q_w_batch, losses, used_rtn = quantize_weight(
            weights=w_f32.clone().unsqueeze(0),
            hessians=norm_h.clone().unsqueeze(0),
            scale=scale.unsqueeze(0),
            zero_point=zp.unsqueeze(0),
            global_scale=None,
            quant_args=qargs,
            blocksize=blocksize,
            percdamp=dampening_frac,
        )
        if used_rtn[0].item():
            raise RuntimeError(f"GPTQ fell back to RTN for option {option.name}")
        q_w = q_w_batch[0]
        scale_exp = scale.float().repeat_interleave(option.group_size, dim=1)
        codes = torch.clamp(torch.round(q_w.float() / scale_exp), qmin, qmax).to(torch.int8)
        gptq_loss = float(losses[0].item())
    else:
        codes, gptq_loss = _cholesky_gptq_with_offset(
            w_f32,
            norm_h,
            scale,
            option.num_bits,
            option.group_size,
            code_offset=option.code_offset,
            actorder=actorder,
            blocksize=blocksize,
            dampening_frac=dampening_frac,
            ternary=option.ternary,
        )

    if cd_passes is None:
        cd_passes = 4 if option.num_bits <= 3 else (2 if option.num_bits == 4 else 0)
    if cd_passes > 0:
        codes, scale = refine_hessian_cd(
            w_f32,
            norm_h,
            codes,
            scale,
            option.num_bits,
            option.group_size,
            passes=cd_passes,
            dampening_frac=dampening_frac,
            code_offset=option.code_offset,
            ternary=option.ternary,
        )
    scale_exp = scale.float().repeat_interleave(option.group_size, dim=1)

    # Exact Hessian-weighted quadratic reconstruction error Tr((W - Q) H (W - Q)^T)
    decoded_f32 = (codes.float() + option.code_offset) * scale_exp
    diff = w_f32 - decoded_f32
    hessian_loss = float((diff @ norm_h * diff).sum().item())
    weight_mse = float(diff.square().mean().item())
    weight_norm_sq = float(w_f32.square().sum().item())
    zero_density = float((codes == 0).float().mean().item())

    return {
        "option": option.name,
        "num_bits": option.num_bits,
        "group_size": option.group_size,
        "code_offset": float(option.code_offset),
        "ternary": bool(option.ternary),
        "zero_density": zero_density,
        "shape": (n_out, k_in),
        "codes": codes.contiguous().cpu(),
        "scales": scale.contiguous().cpu(),
        "bytes": packed_byte_cost((n_out, k_in), option),
        "hessian_loss": hessian_loss,
        "gptq_loss": gptq_loss,
        "weight_mse": weight_mse,
        "rel_mse": float(diff.square().sum().item() / max(weight_norm_sq, 1e-12)),
    }


def decode_candidate(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    code_offset: float = 0.0,
) -> torch.Tensor:
    """Decode signed int8 codes (+ optional code_offset) and BF16 group scales to a 2D weight tensor."""
    n_out, k_in = codes.shape
    c_f32 = codes.to(torch.float32)
    if code_offset != 0.0:
        c_f32 = c_f32 + code_offset
    return (
        (c_f32.view(n_out, k_in // group_size, group_size) * scales.to(torch.float32).unsqueeze(-1))
        .view(n_out, k_in)
        .to(dtype)
    )


def pack_candidate(
    codes: torch.Tensor,
    scales: torch.Tensor,
    num_bits: int,
) -> dict[str, torch.Tensor]:
    """Lossless little-endian offset-binary int32 packing matching compressed-tensors."""
    if num_bits not in (2, 4, 8):
        raise ValueError(f"pack-quantized int32 packing requires num_bits in (2, 4, 8), got {num_bits}")
    qmin = -(1 << (num_bits - 1))
    qmax = (1 << (num_bits - 1)) - 1
    if (codes < qmin).any() or (codes > qmax).any():
        raise ValueError(f"codes out of signed {num_bits}-bit range [{qmin}, {qmax}]")
    lanes = 32 // num_bits
    n_out, k_in = codes.shape
    if k_in % lanes != 0:
        raise ValueError(f"k_in={k_in} not divisible by lanes={lanes}")
    unsigned = (codes.to(torch.int64) + (1 << (num_bits - 1))).reshape(n_out, k_in // lanes, lanes)
    shifts = torch.arange(lanes, device=codes.device, dtype=torch.int64) * num_bits
    packed = (unsigned << shifts).sum(dim=-1).to(torch.int32)
    return {
        "weight_packed": packed.contiguous(),
        "weight_scale": scales.to(torch.bfloat16).contiguous(),
        "weight_shape": torch.tensor([n_out, k_in], dtype=torch.int64, device=codes.device),
    }
