/*******************************************************************************
 * Copyright 2026 ZTE Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

/* Declarations shared between the library and its test executables only.
 * This header is deliberately outside include/rvcl/: it is not part of the
 * public API, is never installed, and carries no stability promise.
 *
 * The scoring wrappers below are the rvcl_kernel_cost_fn implementations the
 * backends bind instead of rvcl_kernel_cost_zero(). They estimate a
 * non-negative cycle count (smaller = better) from the request shape and the
 * host capability snapshot so dispatch can order surviving candidates by an
 * explainable heuristic. Real-machine calibration that turns the default
 * coefficients into measured data does not change this interface. */

#ifndef RVCL_COST_MODEL_H
#define RVCL_COST_MODEL_H

#include "rvcl/kernel.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * MatMul, RVV backend category: heuristic cost = per-element coefficient
 * (cheap) x shape heuristic x VLEN-tier gain. All matmul-rvv entries share
 * this wrapper, so they tie among themselves and dispatch resolves the tie
 * by registration order (dedicated tiers high -> low, then generic), the
 * same outcome the zero-cost default produced. The wrapper stays below the
 * reference cost whenever it survives filtering, so an RVV entry always
 * wins over the reference on a capable host.
 */
RVCL_API uint64_t rvcl_cost_matmul_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * MatMul, IME backend category: the hardware matrix path scores at or
 * below the RVV category on a host that reports the extension, so the
 * more specialized kernel wins outright or ties and is resolved by
 * registration order (IME registers first). Off such a host it scores
 * one step above the RVV category, which keeps the portable IME entry
 * behind the RVV entry so the existing selection is unchanged. A reduction
 * that pads the K work at least 4x (k <= 2 of a tile) over a small output
 * (at most 64 tiles), or an output that fills no tile at all (both m and n
 * below the tile), also scores one step above RVV: there the matrix kernel
 * pads the reduction or spends a whole tile on a sliver, work the vector
 * kernel does not pay and a small output cannot amortize. An empty output
 * dimension (n = 0) takes the same gated branch, so the exported score
 * stays defined for a caller that bypasses the dispatcher's
 * positive-dimension check. Larger and merely ragged requests keep the
 * matrix entry. Above the gate the shape heuristic uses the kernel's
 * preferred tile.
 */
RVCL_API uint64_t rvcl_cost_matmul_ime(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * MatMul, reference backend category: heuristic cost = per-element
 * coefficient (expensive, the correctness-first triple loop) x shape
 * heuristic, no tier gain. Registered last as the unbounded fallback, so
 * it only wins when no matmul-rvv candidate survives filtering. The
 * wrapper forwards to the public cost hint at the reference coefficient
 * (64 x 256 fixed-point), the same single scoring path out-of-tree
 * kernels bind; the coefficient is an exact multiple of the fixed-point
 * scale, so the score stays identical to the direct computation.
 */
RVCL_API uint64_t rvcl_cost_matmul_reference(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Conv2D, RVV backend category (im2col + packed-B GEMM): same per-element
 * cheap coefficient and VLEN-tier gain as rvcl_cost_matmul_rvv, scored on
 * the GEMM view of the convolution (m = mb*OH*OW, n = oc, k = ic*kh*kw).
 * The im2col materialization overhead is folded into the coefficient.
 */
RVCL_API uint64_t rvcl_cost_conv2d_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Inner product, RVV backend category (packed-B GEMM): same per-element
 * cheap coefficient and VLEN-tier gain as rvcl_cost_matmul_rvv, scored on
 * the descriptor's own GEMM projection (m = mb, n = oc, k = folded
 * reduction). The weight transpose at pack time is folded into the
 * coefficient.
 */
RVCL_API uint64_t rvcl_cost_inner_product_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Pooling, RVV backend category (row-wise window reduction): same
 * per-element cheap coefficient and VLEN-tier gain as rvcl_cost_matmul_rvv,
 * scored on the descriptor's own row view (m = mb*OH, n = OW, k = 1). The
 * row-staging and the window arithmetic are folded into the coefficient.
 */
RVCL_API uint64_t rvcl_cost_pooling_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Layer norm, RVV backend category (row-wise ordered reduction): same
 * per-element cheap coefficient and VLEN-tier gain as rvcl_cost_matmul_rvv,
 * scored on the descriptor's own row view (m = rows, n = norm_size, k = 1).
 * The two reduction passes and the write-back pass are folded into the
 * coefficient.
 */
RVCL_API uint64_t rvcl_cost_layer_norm_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Batch norm, RVV backend category (per-channel scalar precompute + a
 * vectorized element sweep): same per-element cheap coefficient and
 * VLEN-tier gain as rvcl_cost_matmul_rvv, scored on the descriptor's own row
 * view (m = c, n = mb*spatial, k = 1). The scalar precompute is amortized
 * over the element sweep and folded into the coefficient.
 */
RVCL_API uint64_t rvcl_cost_batch_norm_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * Softmax, RVV backend category (row-wise ordered reduction): same
 * per-element cheap coefficient and VLEN-tier gain as rvcl_cost_matmul_rvv,
 * scored on the descriptor's own row view (m = rows, n = axis_size, k = 1).
 * The max, denominator and write-back passes are folded into the
 * coefficient.
 */
RVCL_API uint64_t rvcl_cost_softmax_rvv(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap);

/*
 * VLEN tier gain (fixed-point, 256 = 1.0x) applied to the matmul-rvv
 * category: wider vector registers amortize the micro-kernel overhead, so
 * the gain shrinks as the host tier grows. Exported for the test
 * executables to pin the tier-gain table directly (the combined wrapper
 * score floors to 1 at the current cheap per-element coefficient, so the
 * gain is not observable through rvcl_cost_matmul_rvv alone). Not
 * installed as API.
 */
RVCL_API uint64_t vlen_tier_gain(const rvcl_capability_t *cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RVCL_COST_MODEL_H */
