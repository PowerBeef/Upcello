"""Comprehensive pytest suite for Upcello's M1 offline model packer & oracle."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from upcello_packer.oracle import (
    compute_psnr,
    patchify_exact,
    periodic_hann_window_2d,
    timestep_for,
    unpatchify_exact,
)
from upcello_packer.prebake import (
    build_static_rope_tables,
    conv_oihw_to_hwio,
    prune_vae_encoder_conv_out,
    verify_prebake_bit_exact,
)
from upcello_packer.quantize import (
    dequantize_w4_dual_scale,
    dequantize_w8a8,
    fwht_block,
    pack_int4_signed,
    quantize_w4_dual_scale_ue8m0,
    quantize_w4_hadamard_per_channel,
    quantize_w8a8_per_channel,
    unpack_int4_signed,
)
from upcello_packer.spec import (
    BAKED_TIMESTEPS,
    MTLTensorDataType,
    PAGE_ALIGN,
    TENSOR_ALIGN,
    TierID,
)
from upcello_packer.upcm import pack_kandinsky_checkpoint, verify_upcm_file


def test_prebake_adaln_bit_exact() -> None:
    torch.manual_seed(42)
    d = 64
    time_embed = torch.randn(19, 32, dtype=torch.float32)
    mod_w = torch.randn(9 * d, 32, dtype=torch.float32) * 0.1
    mod_b = torch.randn(9 * d, dtype=torch.float32) * 0.1
    xb = torch.randn(19, d, dtype=torch.float32) * 0.05
    x = torch.randn(1, 16, d, dtype=torch.bfloat16)

    for t_idx in (0, 5, 12, 18):
        diff = verify_prebake_bit_exact(x, time_embed, mod_w, mod_b, xb, t_idx)
        assert diff == 0.0, f"Expected bit-exact pre-bake (0.0 diff), got {diff}"


def test_static_rope_tables_and_pruning() -> None:
    rope = build_static_rope_tables()
    assert rope["rope.cos_h"].shape == (64, 24)
    assert rope["rope.sin_w"].shape == (64, 24)
    total_bytes = sum(a.nbytes for a in rope.values())
    assert total_bytes == 64 * 24 * 4 * 4  # 24 KiB? Wait: 4 arrays * 64*24*4 = 24,576 B (12 KiB per axis!)
    assert np.allclose(rope["rope.cos_h"][0], 1.0)
    assert np.allclose(rope["rope.sin_h"][0], 0.0)

    w = torch.randn(32, 64, 3, 3, dtype=torch.bfloat16)
    b = torch.randn(32, dtype=torch.bfloat16)
    wp, bp = prune_vae_encoder_conv_out(w, b, latent_channels=16)
    assert wp.shape == (16, 64, 3, 3)
    assert bp.shape == (16,)
    assert torch.equal(wp, w[:16])

    hwio = conv_oihw_to_hwio(wp)
    assert hwio.shape == (3, 3, 64, 16)
    assert torch.equal(hwio[1, 2, 5, 7], wp[7, 5, 1, 2])


def test_int4_nibble_pack_roundtrip() -> None:
    vals = np.array([[-8, -7, -1, 0, 1, 2, 6, 7], [7, -8, 3, -4, 5, -2, 0, -1]], dtype=np.int8)
    packed = pack_int4_signed(vals)
    assert packed.shape == (2, 4)
    assert packed.dtype == np.uint8
    unpacked = unpack_int4_signed(packed)
    assert np.array_equal(unpacked, vals)


def test_w8a8_and_dual_scale_w4_accuracy() -> None:
    torch.manual_seed(7)
    w = torch.randn(128, 256, dtype=torch.float32) * 0.05
    x = torch.randn(64, 256, dtype=torch.float32)
    y_ref = (x @ w.T).numpy()

    # Studio W8A8
    q8 = quantize_w8a8_per_channel(w, act_absmax=x.abs().amax(dim=0))
    w8 = dequantize_w8a8(q8)
    y_w8 = (x @ w8.T).numpy()
    psnr_w8 = compute_psnr(y_ref, y_w8, data_range=float(np.max(np.abs(y_ref)) * 2.0))
    assert psnr_w8 > 52.0, f"W8A8 PSNR too low: {psnr_w8:.2f} dB"

    # Compact Dual-Scale W4A16-BF16(UE8M0 blk-32)
    q4 = quantize_w4_dual_scale_ue8m0(w)
    assert q4.packed_i4.shape == (128, 128)
    assert q4.ue8m0_scales.shape == (128, 8)  # K/32 tightly packed
    assert np.all((q4.fine_ch_scale >= 1.0) & (q4.fine_ch_scale < 2.0))
    w4 = dequantize_w4_dual_scale(q4)
    y_w4 = (x @ w4.T).numpy()
    psnr_w4 = compute_psnr(y_ref, y_w4, data_range=float(np.max(np.abs(y_ref)) * 2.0))
    assert psnr_w4 > 34.0, f"Dual-Scale W4 PSNR too low: {psnr_w4:.2f} dB"

    # Verify Hadamard transform is orthogonal (self-inverse!)
    h_rt = fwht_block(fwht_block(x, block_size=128), block_size=128)
    assert float((x - h_rt).abs().max().item()) < 1e-4
    packed_h, scale_h = quantize_w4_hadamard_per_channel(w, block_size=128)
    assert packed_h.shape == (128, 128) and scale_h.shape == (128,)


def test_asymmetric_patchify_unpatchify_and_hann() -> None:
    latent = torch.arange(16 * 128 * 128, dtype=torch.float32).view(1, 16, 128, 128)
    patched = patchify_exact(latent)
    assert patched.shape == (1, 4096, 64)
    # Verify patchify != naive transpose of unpatchify!
    naive_wrong = unpatchify_exact(patched)
    assert not torch.equal(naive_wrong, latent), "Patchify and unpatchify must be asymmetric!"

    # Verify exact permutation relation between (pH, pW, C) and (C, pH, pW)
    reordered = patched.view(1, 4096, 4, 16).permute(0, 1, 3, 2).reshape(1, 4096, 64)
    recovered = unpatchify_exact(reordered)
    assert torch.equal(recovered, latent)

    # Periodic Hann window boundary check
    w_tl = periodic_hann_window_2d(1024, True, False, True, False)
    assert np.all(w_tl[:512, :512] == 1.0)
    assert w_tl[1023, 0] < 0.01

    assert len(BAKED_TIMESTEPS) == 26
    assert timestep_for(1, 4) == (0.0500, 6)
    assert timestep_for(2, 4) == (0.1500, 12)
    assert timestep_for(4, 4) == (0.2440, 19)


def test_prebake_from_upstream_baked_table() -> None:
    from upcello_packer.prebake import prebake_block_conditioning_from_table

    torch.manual_seed(11)
    vmt = torch.randn(26, 6 * 64, dtype=torch.bfloat16)
    xb = torch.randn(26, 64, dtype=torch.float32)
    cond = prebake_block_conditioning_from_table(vmt, xb)
    assert cond.shape == (26, 7, 64) and cond.dtype == torch.float32
    sa_s, sa_sc, sa_g, ff_s, ff_sc, ff_g = vmt.float().chunk(6, dim=-1)
    assert torch.equal(cond[:, 0], sa_s)
    assert torch.equal(cond[:, 1], sa_sc + 1.0)
    assert torch.equal(cond[:, 2], sa_g)
    assert torch.equal(cond[:, 3], xb)
    assert torch.equal(cond[:, 4], ff_s)
    assert torch.equal(cond[:, 5], ff_sc + 1.0)
    assert torch.equal(cond[:, 6], ff_g)


def _create_mini_kandinsky_dir(root: Path, num_blocks: int = 4, dim: int = 64, ff_dim: int = 128) -> Path:
    """Create a structurally exact miniature Kandinsky-ImageSR-2.0 safetensors directory."""
    tr_dir = root / "transformer"
    vae_dir = root / "vae"
    tr_dir.mkdir(parents=True, exist_ok=True)
    vae_dir.mkdir(parents=True, exist_ok=True)

    (tr_dir / "config.json").write_text(
        json.dumps(
            {
                "num_visual_blocks": num_blocks,
                "model_dim": dim,
                "ff_dim": ff_dim,
                "axes_dims": [16, 24, 24],
                "baked_latent_size": 128,
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(123)
    tr_tensors: dict[str, torch.Tensor] = {
        "time_embed_table": torch.randn(19, 32, dtype=torch.float32),
        "visual_embeddings.in_layer.weight": torch.randn(dim, 64, dtype=torch.bfloat16),
        "visual_embeddings.in_layer.bias": torch.randn(dim, dtype=torch.bfloat16),
        "out_layer.modulation.out_layer.weight": torch.randn(2 * dim, 32, dtype=torch.float32),
        "out_layer.modulation.out_layer.bias": torch.randn(2 * dim, dtype=torch.float32),
        "out_layer.out_layer.weight": torch.randn(64, dim, dtype=torch.bfloat16),
        "out_layer.out_layer.bias": torch.randn(64, dtype=torch.bfloat16),
    }
    for i in range(num_blocks):
        p = f"visual_transformer_blocks.{i}"
        tr_tensors[f"{p}.visual_modulation.out_layer.weight"] = torch.randn(9 * dim, 32, dtype=torch.float32)
        tr_tensors[f"{p}.visual_modulation.out_layer.bias"] = torch.randn(9 * dim, dtype=torch.float32)
        tr_tensors[f"{p}.xattn_bias_table"] = torch.randn(19, dim, dtype=torch.float32)
        for proj in ("to_query", "to_key", "to_value", "out_layer"):
            tr_tensors[f"{p}.self_attention.{proj}.weight"] = torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05
            tr_tensors[f"{p}.self_attention.{proj}.bias"] = torch.randn(dim, dtype=torch.bfloat16) * 0.01
        tr_tensors[f"{p}.self_attention.query_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tr_tensors[f"{p}.self_attention.key_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tr_tensors[f"{p}.feed_forward.in_layer.weight"] = torch.randn(ff_dim, dim, dtype=torch.bfloat16) * 0.05
        tr_tensors[f"{p}.feed_forward.out_layer.weight"] = torch.randn(dim, ff_dim, dtype=torch.bfloat16) * 0.05

    save_file(tr_tensors, str(tr_dir / "diffusion_pytorch_model.safetensors"))

    vae_tensors: dict[str, torch.Tensor] = {
        "encoder.conv_in.weight": torch.randn(16, 3, 3, 3, dtype=torch.bfloat16),
        "encoder.conv_in.bias": torch.randn(16, dtype=torch.bfloat16),
        "encoder.conv_out.weight": torch.randn(32, 16, 3, 3, dtype=torch.bfloat16),
        "encoder.conv_out.bias": torch.randn(32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_q.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_k.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_v.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_q.bias": torch.randn(32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_k.bias": torch.randn(32, dtype=torch.bfloat16),
        "encoder.mid_block.attentions.0.to_v.bias": torch.randn(32, dtype=torch.bfloat16),
        "decoder.conv_out.weight": torch.randn(3, 16, 3, 3, dtype=torch.bfloat16),
        "decoder.conv_out.bias": torch.randn(3, dtype=torch.bfloat16),
    }
    save_file(vae_tensors, str(vae_dir / "diffusion_pytorch_model.safetensors"))
    return root


@pytest.mark.parametrize("tier", [TierID.COMPACT, TierID.STUDIO, TierID.REFERENCE])
def test_upcm_streaming_pack_and_verify_all_tiers(tmp_path: Path, tier: TierID) -> None:
    src = _create_mini_kandinsky_dir(tmp_path / "mini_src", num_blocks=5, dim=64, ff_dim=128)
    out_file = tmp_path / f"mini_{tier.name.lower()}.upcello"

    receipt = pack_kandinsky_checkpoint(src, out_file, tier=tier, upstream_revision="test-sha")
    assert out_file.exists()
    assert receipt["size_bytes"] == out_file.stat().st_size
    assert receipt["slab_count"] == 2 + 5  # Shared + VAE + 5 DiT blocks

    verified = verify_upcm_file(out_file)
    assert verified["valid"] is True
    manifest = verified["manifest"]

    # Check 16 KiB slab alignment and 128 B tensor alignment
    for slab in manifest["slabs"]:
        assert slab["offset"] % PAGE_ALIGN == 0
        assert slab["length"] % PAGE_ALIGN == 0

    tensors_by_name = {t["name"]: t for t in manifest["tensors"]}
    assert "block_cond_table" in tensors_by_name
    assert "out_cond_table" in tensors_by_name
    assert "vae.encoder.conv_out.weight_hwio" in tensors_by_name
    # Dead logvar channels 16..31 pruned: HWIO shape [3, 3, 16, 16] -> Metal reversed [16, 16, 3, 3]
    assert tensors_by_name["vae.encoder.conv_out.weight_hwio"]["shape"] == [16, 16, 3, 3]

    # Check exact Compact hybrid (Attn W8A8 + Boundary FFN W8A8 + Bulk FFN FWHT-W4A8) dtypes
    blk0_ff = tensors_by_name["blk.0.ff.in.weight"]
    blk3_attn = tensors_by_name["blk.3.attn.qkv.weight"]
    blk3_ff = tensors_by_name["blk.3.ff.in.weight"]
    for t in (blk0_ff, blk3_attn, blk3_ff):
        assert t["data_offset"] % TENSOR_ALIGN == 0
    if tier == TierID.COMPACT:
        assert blk0_ff["dtype"] == int(MTLTensorDataType.INT8)
        assert blk3_attn["dtype"] == int(MTLTensorDataType.INT8)  # All 50 Attention projections W8A8!
        assert blk3_ff["dtype"] == int(MTLTensorDataType.INT4)
        assert blk3_ff["data_offset"] % PAGE_ALIGN == 0           # 16 KiB aligned for offset==0 binding!
        assert blk3_ff["scale_block_k"] == 0                      # Unscaled FWHT-128 W4A8 (25.7 TOPS!)
        assert blk3_ff["scale_bytes"] == 0
        assert blk3_ff["fine_scale_bytes"] == 128 * 4
    elif tier == TierID.STUDIO:
        assert blk0_ff["dtype"] == int(MTLTensorDataType.INT8)
        assert blk3_ff["dtype"] == int(MTLTensorDataType.INT8)
        assert blk3_ff["scale_bytes"] == 0  # Unscaled int8!
    else:
        assert blk0_ff["dtype"] == int(MTLTensorDataType.BFLOAT16)
        assert blk3_ff["dtype"] == int(MTLTensorDataType.BFLOAT16)
