"""Post-training 1.58-bit ternary quantization (H-GPTQ + H-CD, CAT-Q, AYOT, and BITCOS / Warp-Tile BITCOS)."""

from warp_quant.ternary.ayot import (
    extract_prompt_prefix,
    format_completion_into_assistant_content,
    generate_ayot_calibration,
)
from warp_quant.ternary.catq import (
    CATQTernaryParametrization,
    build_catq_bank,
    soft_ternarize,
)
from warp_quant.ternary.packing import (
    build_bitcos_nibble_lut4,
    dequantize_ternary,
    pack_bitcos,
    pack_five_trit,
    pack_flat_2bit,
    pack_tile_bitcos,
    summarize_ternary_allocation,
    summarize_ternary_matrix,
    unpack_bitcos,
    unpack_five_trit,
    unpack_flat_2bit,
    unpack_tile_bitcos,
    validate_ternary_codes,
)

__all__ = [
    "CATQTernaryParametrization",
    "build_bitcos_nibble_lut4",
    "build_catq_bank",
    "dequantize_ternary",
    "extract_prompt_prefix",
    "format_completion_into_assistant_content",
    "generate_ayot_calibration",
    "pack_bitcos",
    "pack_five_trit",
    "pack_flat_2bit",
    "pack_tile_bitcos",
    "soft_ternarize",
    "summarize_ternary_allocation",
    "summarize_ternary_matrix",
    "unpack_bitcos",
    "unpack_five_trit",
    "unpack_flat_2bit",
    "unpack_tile_bitcos",
    "validate_ternary_codes",
]
