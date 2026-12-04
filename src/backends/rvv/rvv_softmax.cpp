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

/* Row-wise dense softmax: the work row m names one row of axis_size
 * elements, and the three passes over that row run in ascending element
 * order on every path:
 *   - max: the row maximum, seeded from -FLT_MAX and folded left to right;
 *   - denominator: d = x - max, denom += expf(d) accumulated left to right;
 *   - write-back: inv = denom ? 1 / denom : 1 and y = expf(x - max) * inv.
 * The write-back recomputes expf instead of staging the denominator pass's
 * exponentials. expf is deterministic, so recomputing is bit-identical to
 * staging, and it keeps the kernel workspace-free: a shared staging buffer
 * would be clobbered by the scheduler running several m slices of one
 * request concurrently through the same kernel instance, while recomputing
 * touches only the slice's own rows.
 *
 * The RVV path vectorizes the row load, the max (vfredmax, order-safe) and
 * the denominator reduction (vfredosum, the ordered form; vfredusum is
 * deliberately not used). The exponential has no vector libm, so it runs as
 * a scalar expf over a stack strip: the strip's d values are stored, expf'd
 * one element at a time and reloaded, and vfredosum folds the strip into
 * the running scalar in element order, reproducing the scalar left-to-right
 * sum bit for bit. The write-back likewise reloads the strip, applies
 * scalar expf and the one multiply by inv, and stores the result. The
 * destination is fp32 (the dtype's accumulation width), so the
 * up-conversion of a narrow input is exact and the result is bit-comparable
 * with the golden. */

#include "rvv_internal.hpp"

#include "../../common/dtype_traits.hpp"
#include "../../runtime/cost_model.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rvv_bf16.hpp"
#include "rvv_fp16.hpp"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

/* ------------------------------------------------------------- helpers */

/* Narrows the per-dtype soft conversions to one conversion pair the row
 * loops call without branching. */
typedef struct {
    size_t elt; /* source element size in bytes */
    float (*to_f32)(const void *src); /* one stored sample -> fp32 */
} sm_conv_t;

static float conv_f32(const void *src) {
    float v;
    memcpy(&v, src, sizeof(v));
    return v;
}

static float conv_f16(const void *src) {
    uint16_t h;
    memcpy(&h, src, sizeof(h));
    return rvv_f16_to_f32(h);
}

static float conv_bf16(const void *src) {
    uint16_t h;
    memcpy(&h, src, sizeof(h));
    return rvv_bf16_to_f32(h);
}

template <rvcl_dtype_t DT>
static const sm_conv_t *sm_conv(void);

template <>
const sm_conv_t *sm_conv<RVCL_DTYPE_FP32>(void) {
    static const sm_conv_t c = {sizeof(float), conv_f32};
    return &c;
}

template <>
const sm_conv_t *sm_conv<RVCL_DTYPE_FP16>(void) {
    static const sm_conv_t c = {sizeof(uint16_t), conv_f16};
    return &c;
}

template <>
const sm_conv_t *sm_conv<RVCL_DTYPE_BF16>(void) {
    static const sm_conv_t c = {sizeof(uint16_t), conv_bf16};
    return &c;
}

/* ------------------------------------------------------- instance state */

typedef struct rvv_softmax_s rvv_softmax_t;
struct rvv_softmax_s {
    rvcl_kernel_t base; /* must be first */
    rvcl_softmax_desc_t d; /* validated request, configured once */
    const sm_conv_t *conv; /* source element size + up-conversion */
    /* Row executor: the C loop on every host, the row-wise vector path on
     * vector builds. Both are bit-identical (see the file header). */
    void (*rows)(rvv_softmax_t *rk, const uint8_t *src, float *dst,
            int64_t row_begin, int64_t row_end);
};

/* ------------------------------------------------------ C-portable path */

/* The three passes of one row on one stored sample at a time. The
 * destination is fp32 (the dtype's accumulation width), so the result is
 * written as the fp32 value itself and is bit-comparable with the golden. */
static void sm_row_scalar(const rvcl_softmax_desc_t *d, const sm_conv_t *cv,
        const uint8_t *src, float *dst) {
    const int64_t n = d->axis_size;
    const size_t elt = cv->elt;

    float max = -FLT_MAX;
    for (int64_t c = 0; c < n; c++) {
        const float x = cv->to_f32(src + (size_t)c * elt);
        if (x > max) max = x;
    }

    float denom = 0.0f;
    for (int64_t c = 0; c < n; c++) {
        const float x = cv->to_f32(src + (size_t)c * elt);
        denom += expf(x - max);
    }

    /* oneDNN's dense reference divides once and multiplies; a zero
     * denominator substitutes 1 (a NaN denominator is nonzero and
     * propagates). */
    const float inv = denom != 0.0f ? 1.0f / denom : 1.0f;
    for (int64_t c = 0; c < n; c++) {
        const float x = cv->to_f32(src + (size_t)c * elt);
        dst[c] = expf(x - max) * inv;
    }
}

/* The portable row executor: the only path on a non-vector build. */
static void sm_rows_scalar(rvv_softmax_t *rk, const uint8_t *src, float *dst,
        int64_t row_begin, int64_t row_end) {
    const rvcl_softmax_desc_t *d = &rk->d;
    const sm_conv_t *cv = rk->conv;
    const size_t row_in_bytes = (size_t)d->axis_size * cv->elt;
    const size_t row_out_bytes = (size_t)d->axis_size * sizeof(float);

    for (int64_t r = row_begin; r < row_end; r++)
        sm_row_scalar(d, cv, src + (size_t)r * row_in_bytes,
                (float *)((uint8_t *)dst + (size_t)r * row_out_bytes));
}

#if defined(__riscv_vector)

/* ------------------------------------------------------ RVV vector path */

/* Source kinds the widening loader switches on. */
enum { SM_SRC_F32 = 0, SM_SRC_F16 = 1, SM_SRC_BF16 = 2 };

/* Upper bound of VLMAX(e32m2): at the 1024-bit top tier it is 64, so 256
 * leaves room for every tier the descriptor vocabulary admits. The scalar
 * exp strips below are sized by it. */
enum { SM_VLMAX = 256 };

/* One strip of a row widened to fp32 lanes. f32 loads directly, f16 widens
 * through vfwcvt (the exact fp16 -> fp32 conversion) and bf16 widens by the
 * exact integer zero-extend plus shift that rvv_bf16_to_f32 performs. f16
 * and bf16 load e16m1, whose element count matches e32m2 at the same
 * VLMAX, so one vsetvli serves both the load and the fp32 arithmetic. */
static vfloat32m2_t sm_load_f32v(const uint8_t *p, int kind, long vl) {
    if (kind == SM_SRC_F32)
        return __riscv_vle32_v_f32m2((const float *)p, (size_t)vl);
    if (kind == SM_SRC_F16) {
        const vfloat16m1_t h
                = __riscv_vle16_v_f16m1((const _Float16 *)p, (size_t)vl);
        return __riscv_vfwcvt_f_f_v_f32m2(h, (size_t)vl);
    }
    const vuint16m1_t h
            = __riscv_vle16_v_u16m1((const uint16_t *)p, (size_t)vl);
    const vuint32m2_t w = __riscv_vsll_vx_u32m2(
            __riscv_vzext_vf2_u32m2(h, (size_t)vl), 16, (size_t)vl);
    return __riscv_vreinterpret_f32m2(w);
}

/* Row maximum: the row is streamed in VL-sized strips and each strip's
 * vfredmax folds into the running scalar. Maximum is order-safe (and has
 * no rounding), so this matches the scalar sequential max for every finite
 * row. */
static float sm_max_rvv(const uint8_t *src, int64_t n, size_t elt, int kind) {
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(-FLT_MAX, 1);
    for (int64_t c = 0; c < n;) {
        const long vl = __riscv_vsetvl_e32m2((size_t)(n - c));
        const vfloat32m2_t v = sm_load_f32v(src + (size_t)c * elt, kind, vl);
        acc = __riscv_vfredmax_vs_f32m2_f32m1(v, acc, (size_t)vl);
        c += (int64_t)vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(acc);
}

/* Ordered denominator: each strip is centered on max with vfsub, expf'd one
 * element at a time (no vector libm) and folded with vfredosum, whose
 * reduction is ordered, so chaining the strips through one accumulator
 * scalar reproduces the scalar left-to-right sum bit for bit. */
static float sm_denom_rvv(
        const uint8_t *src, int64_t n, size_t elt, int kind, float max) {
    float dbuf[SM_VLMAX];
    float ebuf[SM_VLMAX];
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (int64_t c = 0; c < n;) {
        const long vl = __riscv_vsetvl_e32m2((size_t)(n - c));
        const size_t avl = (size_t)vl;
        const vfloat32m2_t v = sm_load_f32v(src + (size_t)c * elt, kind, vl);
        const vfloat32m2_t dv = __riscv_vfsub_vf_f32m2(v, max, avl);
        __riscv_vse32_v_f32m2(dbuf, dv, avl);
        for (size_t i = 0; i < avl; i++)
            ebuf[i] = expf(dbuf[i]);
        const vfloat32m2_t ev = __riscv_vle32_v_f32m2(ebuf, avl);
        acc = __riscv_vfredosum_vs_f32m2_f32m1(ev, acc, avl);
        c += (int64_t)vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(acc);
}

/* One row: the max and denominator passes above, then the element-wise
 * write-back that recomputes expf and applies the single multiply by inv
 * (the same formula order as the scalar path and golden). */
static void sm_row_rvv(const rvcl_softmax_desc_t *d, int kind, size_t elt,
        const uint8_t *src, float *dst) {
    const int64_t n = d->axis_size;
    const float max = sm_max_rvv(src, n, elt, kind);
    const float denom = sm_denom_rvv(src, n, elt, kind, max);
    const float inv = denom != 0.0f ? 1.0f / denom : 1.0f;

    float xbuf[SM_VLMAX];
    float ybuf[SM_VLMAX];
    for (int64_t c = 0; c < n;) {
        const long vl = __riscv_vsetvl_e32m2((size_t)(n - c));
        const size_t avl = (size_t)vl;
        const vfloat32m2_t v = sm_load_f32v(src + (size_t)c * elt, kind, vl);
        __riscv_vse32_v_f32m2(xbuf, v, avl);
        for (size_t i = 0; i < avl; i++)
            ybuf[i] = expf(xbuf[i] - max) * inv;
        const vfloat32m2_t yv = __riscv_vle32_v_f32m2(ybuf, avl);
        __riscv_vse32_v_f32m2(dst + c, yv, avl);
        c += (int64_t)vl;
    }
}

static void sm_rows_rvv(rvv_softmax_t *rk, const uint8_t *src, float *dst,
        int64_t row_begin, int64_t row_end) {
    const rvcl_softmax_desc_t *d = &rk->d;
    const int kind = d->dtype_a == RVCL_DTYPE_FP32
            ? SM_SRC_F32
            : (d->dtype_a == RVCL_DTYPE_FP16 ? SM_SRC_F16 : SM_SRC_BF16);
    const size_t row_in_bytes = (size_t)d->axis_size * rk->conv->elt;

    for (int64_t r = row_begin; r < row_end; r++)
        sm_row_rvv(d, kind, rk->conv->elt, src + (size_t)r * row_in_bytes,
                dst + (size_t)r * d->axis_size);
}

#endif /* __riscv_vector */

/* ------------------------------------------------------------- lifecycle */

/* Every kernel instance serves exactly one (A,B,acc,C) tuple and the output
 * is fp32 (the dtype's accumulation width), so the tuple is part of the
 * instance's contract: a request for another tuple is rejected here rather
 * than computed through a mismatched conversion. */
template <rvcl_dtype_t DT>
static rvcl_status_t softmax_validate_tuple(const rvcl_op_desc_t *desc) {
    const rvcl_softmax_desc_t *d = &desc->softmax;
    if (d->rows <= 0 || d->axis_size <= 0) return RVCL_ERROR_INVALID_ARGUMENT;
    /* Softmax has one operand, so the B slot is unused: AUTO ("not
     * specified") and the operand's own dtype are the two spellings that
     * describe it, and both are accepted here exactly as the dispatch
     * validator accepts them. */
    if (d->dtype_a != DT || (d->dtype_b != RVCL_DTYPE_AUTO && d->dtype_b != DT)
            || d->dtype_c != RVCL_DTYPE_FP32)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* AUTO is the request-side "derive it" marker for the accumulator. */
    if (d->dtype_acc != RVCL_DTYPE_AUTO && d->dtype_acc != RVCL_DTYPE_FP32)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* Softmax has no bias term: AUTO is the only accepted value. */
    if (d->dtype_bias != RVCL_DTYPE_AUTO) return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* Quantization is not served by the softmax path yet: reject the
     * request here rather than compute it as if it were unquantized. */
    if (d->quant.enabled) return RVCL_UNSUPPORTED;
    return RVCL_SUCCESS;
}

template <rvcl_dtype_t DT>
static rvcl_status_t softmax_validate(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap) {
    (void)cap; /* the row-wise vector path is plain RVV, gated by features */
    return softmax_validate_tuple<DT>(desc);
}

static rvcl_status_t softmax_configure(rvcl_kernel_t *k,
        const rvcl_op_desc_t *desc, rvcl_workspace_req_t *ws_req, int *num_ws) {
    rvv_softmax_t *rk = (rvv_softmax_t *)k;
    const rvcl_softmax_desc_t *d = &desc->softmax;
    if (d->rows <= 0 || d->axis_size <= 0) return RVCL_ERROR_INVALID_ARGUMENT;
    rk->d = *d;
    /* No packing, no workspace: run() reads the source and writes the
     * destination directly. */
    if (ws_req) *ws_req = rvcl_workspace_req_t {};
    if (num_ws) *num_ws = 0;
    return RVCL_SUCCESS;
}

static rvcl_status_t softmax_run(rvcl_kernel_t *k,
        const rvcl_tensor_pack_t *pack, const rvcl_work_range_t *range) {
    rvv_softmax_t *rk = (rvv_softmax_t *)k;
    const rvcl_tensor_t *a = rvcl_tensor_pack_get(pack, RVCL_TENSOR_SRC_A);
    const rvcl_tensor_t *c = rvcl_tensor_pack_get(pack, RVCL_TENSOR_DST);
    if (!a || !c || !a->data || !c->data) return RVCL_ERROR_INVALID_ARGUMENT;
    if (!range) return RVCL_ERROR_INVALID_ARGUMENT;
    /* Full n and k only: a work row is a whole softmax row and there is no
     * splittable reduction axis. */
    if (range->m_begin < 0 || range->m_end > rk->d.rows
            || range->m_begin > range->m_end || range->n_begin != 0
            || range->n_end != rk->d.axis_size || range->k_begin != 0
            || range->k_end != 1)
        return RVCL_ERROR_INVALID_ARGUMENT;

    rk->rows(rk, (const uint8_t *)a->data, (float *)c->data, range->m_begin,
            range->m_end);
    return RVCL_SUCCESS;
}

static void softmax_destroy(rvcl_kernel_t *k) {
    (void)k;
}

/* One vtable per dtype: validate() carries the instance's tuple. */
template <rvcl_dtype_t DT>
static const rvcl_kernel_vtable_t *softmax_vtable(void) {
    static const rvcl_kernel_vtable_t vt = {
            .validate = softmax_validate<DT>,
            .configure = softmax_configure,
            .pack_a = NULL, /* no packing: one input tensor */
            .pack_b = NULL,
            .run = softmax_run,
            .destroy = softmax_destroy,
    };
    return &vt;
}

/* --------------------------------------------------- per-dtype factories */

static rvcl_status_t make_softmax_kernel(rvcl_kernel_t **out,
        const rvcl_kernel_desc_t *desc, const rvcl_kernel_vtable_t *vt,
        const sm_conv_t *conv,
        void (*rows)(
                rvv_softmax_t *, const uint8_t *, float *, int64_t, int64_t)) {
    const rvcl_status_t st
            = rvcl_kernel_alloc(out, desc, sizeof(rvv_softmax_t));
    if (st != RVCL_SUCCESS) return st;
    rvv_softmax_t *rk = (rvv_softmax_t *)*out;
    rk->base.vt = vt;
    rk->conv = conv;
    rk->rows = rows;
    return RVCL_SUCCESS;
}

template <rvcl_dtype_t DT>
static rvcl_status_t create_softmax(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
#if defined(__riscv_vector)
    /* The vector build keeps the portable executor compiled as the in-file
     * scalar reference; naming it here keeps that use visible. */
    (void)sm_rows_scalar;
    return make_softmax_kernel(
            out, desc, softmax_vtable<DT>(), sm_conv<DT>(), sm_rows_rvv);
#else
    return make_softmax_kernel(
            out, desc, softmax_vtable<DT>(), sm_conv<DT>(), sm_rows_scalar);
#endif
}

static rvcl_status_t create_softmax_f32(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_softmax<RVCL_DTYPE_FP32>(out, desc);
}

static rvcl_status_t create_softmax_f16(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_softmax<RVCL_DTYPE_FP16>(out, desc);
}

static rvcl_status_t create_softmax_bf16(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_softmax<RVCL_DTYPE_BF16>(out, desc);
}

/* ------------------------------------------------------- registration */

/* Registration tuple per dtype: (A,B) are the storage dtype, acc and C are
 * fp32 — the wide-output habit that keeps up-conversion exact and the result
 * bit-comparable with the golden. */
static rvcl_status_t softmax_register_one(const char *name, rvcl_dtype_t dt,
        rvcl_feature_id_t f0, rvcl_feature_id_t f1,
        rvcl_kernel_create_fn create) {
    rvcl_kernel_desc_t d;
    memset(&d, 0, sizeof(d));

    snprintf(d.name, RVCL_KERNEL_NAME_MAX, "%s", name);
    d.operation = RVCL_OP_SOFTMAX;
    d.dtype_a = dt;
    d.dtype_b = dt;
    d.dtype_acc = RVCL_DTYPE_FP32;
    d.dtype_c = RVCL_DTYPE_FP32;
    d.quant_support = RVCL_QUANT_NONE;
    /* Assertion level from the dtype trait default (fp32 bit-exact, the
     * fp16 family tolerant), same habit as the pooling entries. */
    d.assert_level = rvcl_dtype_traits(dt).assert_level_default;
    d.required_features[0] = f0;
    d.required_features[1] = f1;
    int nfeat = 0;
    if (f0 != RVCL_FEATURE_NONE) {
        nfeat = 1;
        if (f1 != RVCL_FEATURE_NONE) nfeat = 2;
    }
    d.num_required_features = nfeat;
    d.alignment_a = d.alignment_b = d.alignment_c = 4;
    /* ANY on purpose: the row-wise vector path is plain RVV, so the tier
     * split carries no information (one code serves every VLEN). */
    d.vlen_tier = RVCL_VLEN_TIER_ANY;
    d.cost_fn = rvcl_cost_softmax_rvv;

    return rvcl_register_kernel(&d, create);
}

#if defined(__riscv_vector)

RVCL_API rvcl_status_t rvcl_rvv_register_softmax(void) {
    rvcl_status_t st
            = softmax_register_one("rvcl_softmax_f32_rvv", RVCL_DTYPE_FP32,
                    RVCL_FEATURE_RVV, RVCL_FEATURE_NONE, create_softmax_f32);
    if (st != RVCL_SUCCESS) return st;
    /* The f16 widening uses vfwcvt, so the entry requires Zvfhmin/Zvfh. */
    st = softmax_register_one("rvcl_softmax_f16_rvv", RVCL_DTYPE_FP16,
            RVCL_FEATURE_RVV, RVCL_FEATURE_FP16, create_softmax_f16);
    if (st != RVCL_SUCCESS) return st;
    /* bf16 up-converts by integer widen+shift, no Zvfbfmin needed. */
    return softmax_register_one("rvcl_softmax_bf16_rvv", RVCL_DTYPE_BF16,
            RVCL_FEATURE_RVV, RVCL_FEATURE_NONE, create_softmax_bf16);
}

RVCL_API rvcl_status_t rvcl_rvv_register_softmax_portable(void) {
    return RVCL_SUCCESS; /* vector build: portable entries stay out */
}

#else /* !__riscv_vector */

RVCL_API rvcl_status_t rvcl_rvv_register_softmax(void) {
    return RVCL_SUCCESS; /* non-vector build: generic entries stay out */
}

/* Portable scalar entries: no feature requirement (serve any host). */
RVCL_API rvcl_status_t rvcl_rvv_register_softmax_portable(void) {
    rvcl_status_t st
            = softmax_register_one("rvcl_softmax_f32_rvv_c", RVCL_DTYPE_FP32,
                    RVCL_FEATURE_NONE, RVCL_FEATURE_NONE, create_softmax_f32);
    if (st != RVCL_SUCCESS) return st;
    st = softmax_register_one("rvcl_softmax_f16_rvv_c", RVCL_DTYPE_FP16,
            RVCL_FEATURE_NONE, RVCL_FEATURE_NONE, create_softmax_f16);
    if (st != RVCL_SUCCESS) return st;
    return softmax_register_one("rvcl_softmax_bf16_rvv_c", RVCL_DTYPE_BF16,
            RVCL_FEATURE_NONE, RVCL_FEATURE_NONE, create_softmax_bf16);
}

#endif /* __riscv_vector */
