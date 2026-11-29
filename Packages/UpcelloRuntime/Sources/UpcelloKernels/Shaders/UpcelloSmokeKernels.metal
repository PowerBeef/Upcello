#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Abramowitz & Stegun 7.1.26 minimax rational erf(x): max error < 1.5e-7 across R.
// Matches PyTorch exact erf GELU (Kandinsky-ImageSR-2.0 uses exact erf GELU, not tanh).
static inline float upcello_exact_erf(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

static inline float upcello_exact_gelu(float x) {
    return 0.5f * x * (1.0f + upcello_exact_erf(x * 0.7071067811865475244f));
}

// Desktop Studio (all 50 blocks) & Mobile boundary blocks (0..2, 47..49):
// Unscaled int8 x int8 -> int32 on Apple10 GPU Neural Accelerators + FP32 per-token/per-channel epilogue.
// NEVER attach tensor_blockwise UE8M0 to int32-accumulating matmuls or int8 weights!
kernel void upcello_smoke_matmul_w8a8(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8      [[buffer(0)]], // [K, M]
    tensor<device int8_t, dextents<int32_t, 2>> B_i8      [[buffer(1)]], // [K, N], transpose_right = true
    tensor<device bfloat, dextents<int32_t, 2>> C_bf16    [[buffer(2)]], // [N, M]
    device const float*                         actScale  [[buffer(3)]], // [M]
    device const float*                         chScale   [[buffer(4)]], // [N]
    constant uint32_t&                          applyGelu [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64));
    auto tB = B_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64));
    auto tC = C_bf16.slice<64, 64>(static_cast<int32_t>(tgid.x * 64), static_cast<int32_t>(tgid.y * 64));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float v = float(cT[i]) * actScale[tgid.y * 64 + uint32_t(idx[1])] * chScale[tgid.x * 64 + uint32_t(idx[0])];
            if (applyGelu != 0u) {
                v = upcello_exact_gelu(v);
            }
            tC[idx] = bfloat(v);
        }
    }
}

// Apple10+ hardware smoke probe: Dual-Scale W4A16-BF16(UE8M0 blk-32) matmul2d.
// Dual-Scale W4A16-BF16 using hardware-exact UE8M0 block-32 scales + FP32 fine per-channel scale.
using W4ScaledTensor = tensor<
    device int4b_format,
    dextents<int32_t, 2>,
    tensor_handle,
    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>
>;

kernel void upcello_smoke_matmul_w4a16_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16  [[buffer(0)]], // [K, M]
    W4ScaledTensor                              B_w4    [[buffer(1)]], // [K, N], transpose_right = true
    tensor<device bfloat, dextents<int32_t, 2>> C_bf16  [[buffer(2)]], // [N, M]
    device const float*                         chScale [[buffer(3)]], // [N]
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64));
    auto tB = B_w4.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64));
    auto tC = C_bf16.slice<64, 64>(static_cast<int32_t>(tgid.x * 64), static_cast<int32_t>(tgid.y * 64));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float v = cT[i] * chScale[tgid.x * 64 + uint32_t(idx[0])];
            tC[idx] = bfloat(v);
        }
    }
}

// Apple10+ hardware smoke probe: unscaled W4A8 (int8 x int4 -> int32) matmul2d.
// Unscaled FWHT-128 Clip-W4A8 (`int8_t x int4b_format -> int32_t`, 25.7 TOPS on Apple10/11!).
// Zero UE8M0 scale plane: FP32 actScale * chScale applied once in register epilogue.
kernel void upcello_smoke_matmul_w4a8_i8xi4(
    tensor<device int8_t,       dextents<int32_t, 2>> A_i8      [[buffer(0)]], // [K, M]
    tensor<device int4b_format, dextents<int32_t, 2>> B_i4      [[buffer(1)]], // [K, N], transpose_right = true
    tensor<device bfloat,       dextents<int32_t, 2>> C_bf16    [[buffer(2)]], // [N, M]
    device const float*                               actScale  [[buffer(3)]], // [M]
    device const float*                               chScale   [[buffer(4)]], // [N]
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64));
    auto tB = B_i4.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64));
    auto tC = C_bf16.slice<64, 64>(static_cast<int32_t>(tgid.x * 64), static_cast<int32_t>(tgid.y * 64));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float v = float(cT[i]) * actScale[tgid.y * 64 + uint32_t(idx[1])] * chScale[tgid.x * 64 + uint32_t(idx[0])];
            tC[idx] = bfloat(v);
        }
    }
}
