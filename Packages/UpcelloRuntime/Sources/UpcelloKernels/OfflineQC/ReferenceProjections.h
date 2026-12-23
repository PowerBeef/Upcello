// ---- BF16 Write-Only Projections (`QKV`: ep0+bias, `FF_In`: ep1 GELU, 32x256 4sg) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_bf16_store_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> C_ten,
    device const bfloat* bias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_bf16.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));
    auto tC = C_ten.slice<NT, MT>(static_cast<int32_t>(nBase), static_cast<int32_t>(mBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    auto cBf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            float v = cT[i];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            if (kDitEpilogueMode == 1u) {
                cBf[i] = bfloat(dit_exact_gelu(float(bfloat(v))));
            } else {
                cBf[i] = bfloat(v);
            }
        }
    }
    cBf.store(tC);
}

kernel void dit_matmul_bf16_32x256_store(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16 [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> C_ten  [[buffer(2)]],
    device const bfloat*                        bias   [[buffer(3)]],
    constant K2Params&                          params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_bf16_store_core<32, 256, 4, 2560>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_bf16_store_core<32, 256, 4, 10240>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    } else {
        dit_bf16_store_core<32, 256, 4, dynamic_extent>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    }
}

// ---- BF16 Residual Projection (`AttnOut`: 32x256 4sg, ep2 bias+gate+xattn, 0B TG) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_bf16_res_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    device bfloat* C_raw,
    device const bfloat* bias,
    device const float* gate,
    device const float* xattnBias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_bf16.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            const uint32_t m = mBase + uint32_t(idx[1]);
            float v = cT[i];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            const float x0 = float(C_raw[m * outStride + n]);
            const bfloat x1 = bfloat(x0 + gate[n] * float(bfloat(v)));
            if (kDitEpilogueMode == 2u) {
                C_raw[m * outStride + n] = bfloat(float(x1) + xattnBias[n]);
            } else {
                C_raw[m * outStride + n] = x1;
            }
        }
    }
}

kernel void dit_matmul_bf16_32x256_res(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16    [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16    [[buffer(1)]],
    device bfloat*                              C_raw     [[buffer(2)]],
    device const bfloat*                        bias      [[buffer(3)]],
    device const float*                         gate      [[buffer(4)]],
    device const float*                         xattnBias [[buffer(5)]],
    constant K2Params&                          params    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_bf16_res_core<32, 256, 4, 2560>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_bf16_res_core<32, 256, 4, 10240>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    } else {
        dit_bf16_res_core<32, 256, 4, dynamic_extent>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    }
}

// ---- BF16 Residual Projection with TG-Cached Gate (`FF_Out`: 64x256 8sg or 128x256 16sg, ep3, 1.0 KiB TG) ----
template <size_t KEXT, int MT = 64, int NSG = 8>
static inline void dit_bf16_ffout_tg_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    device bfloat* C_raw,
    device const float* gate,
    constant K2Params& params,
    uint2 tgid,
    uint tid,
    threadgroup float* tgGate)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), 256u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * 256u;

    constexpr auto desc = matmul2d_descriptor(
        MT, 256, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_bf16.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, 256>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    // Both tile heights share a 256-column gate. All SIMD groups join the barrier.
    if (tid < 256u) tgGate[tid] = gate[nBase + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const uint32_t off = (mBase + lm) * outStride + (nBase + ln);
            const float x0 = float(C_raw[off]);
            C_raw[off] = bfloat(x0 + tgGate[ln] * float(bfloat(cT[i])));
        }
    }
}

kernel void dit_matmul_bf16_128x256_res_tg(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16 [[buffer(1)]],
    device bfloat*                              C_raw  [[buffer(2)]],
    device const float*                         gate   [[buffer(3)]],
    constant K2Params&                          params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgGate[256];
    dit_bf16_ffout_tg_core<10240, 128, 16>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
}

kernel void dit_matmul_bf16_64x256_res_tg(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16 [[buffer(1)]],
    device bfloat*                              C_raw  [[buffer(2)]],
    device const float*                         gate   [[buffer(3)]],
    constant K2Params&                          params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgGate[256];
    if (kDitStaticK == 10240u) {
        dit_bf16_ffout_tg_core<10240>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    } else if (kDitStaticK == 2560u) {
        dit_bf16_ffout_tg_core<2560>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    } else {
        dit_bf16_ffout_tg_core<dynamic_extent>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    }
}

kernel void dit_matmul_bf16_qkv_fused(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16   [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16   [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> V_hm_ten [[buffer(2)]],
    device half*                                Q_hm     [[buffer(3)]],
    device half*                                K_hm     [[buffer(4)]],
    device const bfloat*                        bias     [[buffer(5)]],
    device const bfloat*                        qNormW   [[buffer(6)]],
    device const bfloat*                        kNormW   [[buffer(7)]],
    device const float*                         ropeTab  [[buffer(8)]],
    constant uint64_t*                          ropeOffs [[buffer(9)]],
    uint2 pos  [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint2 tgid = dit_qkv_tile(pos, grid);
    constexpr uint32_t kStrideH = 136u;
    threadgroup bfloat tgHead[32 * 136]; // 8.5 KiB
    threadgroup float  tgBias[128];

    const uint32_t mBase = tgid.y * 64u;
    const uint32_t nBase = tgid.x * 128u;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<2560, 128>(0, static_cast<int32_t>(nBase));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    tgBias[tid] = float(bias[nBase + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgid.x >= 40u) {
        const uint32_t head = tgid.x - 40u;
        auto tV_out = V_hm_ten.slice<128, 64>(0, static_cast<int32_t>(head * 4096u + mBase));
        auto cBf = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                cBf[i] = bfloat(cT[i] + tgBias[uint32_t(idx[0])]);
            }
        }
        cBf.store(tV_out);
        return;
    }

    device const uint8_t* ropeBase = reinterpret_cast<device const uint8_t*>(ropeTab);
    device const float* ropeCosH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[0]);
    device const float* ropeSinH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[1]);
    device const float* ropeCosW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[2]);
    device const float* ropeSinW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[3]);

    const bool isQ = (tgid.x < 20u);
    const uint32_t head = isQ ? tgid.x : (tgid.x - 20u);
    device const bfloat* normW = isQ ? qNormW : kNormW;
    device half* dstBase = isQ ? Q_hm : K_hm;

    #pragma clang loop unroll(full)
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        const uint32_t lmLo = hb * 32u;
        const uint32_t lmHi = lmLo + 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(idx[1]);
                if (lm >= lmLo && lm < lmHi) {
                    const uint32_t ln = uint32_t(idx[0]);
                    tgHead[(lm - lmLo) * kStrideH + ln] = bfloat(cT[i] + tgBias[ln]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dit_qkv_fused_qk_epilogue_4sg(
            tgHead, normW, ropeCosH, ropeSinH, ropeCosW, ropeSinW,
            dstBase, head, mBase, lmLo, isQ, sg, lane
        );
        if (hb == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
