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

/* Inference-mode batch normalization: the work row m names one channel of
 * the NCHW [mb][c][spatial] source, and the row executor sweeps that
 * channel's mb*spatial elements. The per-channel factors are scalar:
 *   sm = scale / sqrt(variance + eps)   (one division, libm sqrtf)
 *   sv = shift
 * and the element sweep writes y = fmaf(sm, x - mean, sv): the deviation is
 * one subtract and the update one fused multiply-add, so the product
 * sm * (x - mean) is fused with the + sv addend and rounded once. The RVV
 * path precomputes the same scalars and vectorizes the element sweep with
 * vfsub for the deviation and vfmacc.vf (vd + rs1 * vs2) for the fused
 * update, so it is bit-identical to the scalar path and to the golden. The
 * destination is fp32 (the dtype's accumulation width), so the
 * up-conversion of a narrow input is exact and the result is bit-comparable
 * with the golden. There is no packing and no workspace: run() reads the
 * source and writes the destination directly. */

#include "rvv_internal.hpp"

#include "../../common/dtype_traits.hpp"
#include "../../runtime/cost_model.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rvv_bf16.hpp"
#include "rvv_fp16.hpp"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

/* ------------------------------------------------------------- helpers */

/* Narrows the per-dtype soft conversions to one conversion pair the element
 * loops call without branching. */
typedef struct {
    size_t elt; /* source element size in bytes */
    float (*to_f32)(const void *src); /* one stored sample -> fp32 */
} bn_conv_t;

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
static const bn_conv_t *bn_conv(void);

template <>
const bn_conv_t *bn_conv<RVCL_DTYPE_FP32>(void) {
    static const bn_conv_t c = {sizeof(float), conv_f32};
    return &c;
}

template <>
const bn_conv_t *bn_conv<RVCL_DTYPE_FP16>(void) {
    static const bn_conv_t c = {sizeof(uint16_t), conv_f16};
    return &c;
}

template <>
const bn_conv_t *bn_conv<RVCL_DTYPE_BF16>(void) {
    static const bn_conv_t c = {sizeof(uint16_t), conv_bf16};
    return &c;
}

/* Per-channel scale factor: one division of scale (or the substituted 1) by
 * sqrt(variance + eps). Both executors call this, so the division is the
 * same single rounding on both paths. */
static inline float bn_scale(const rvcl_batch_norm_desc_t *d,
        const float *scale, const float *var, int64_t ch) {
    const float denom = sqrtf(var[ch] + d->eps);
    return (d->use_scale ? scale[ch] : 1.0f) / denom;
}

/* Per-channel shift addend: the vector value or the substituted 0. */
static inline float bn_shift(
        const rvcl_batch_norm_desc_t *d, const float *shift, int64_t ch) {
    return d->use_shift ? shift[ch] : 0.0f;
}

/* ------------------------------------------------------- instance state */

typedef struct rvv_batch_norm_s rvv_batch_norm_t;
struct rvv_batch_norm_s {
    rvcl_kernel_t base; /* must be first */
    rvcl_batch_norm_desc_t d; /* validated request, configured once */
    const bn_conv_t *conv; /* source element size + up-conversion */
    /* Channel-band executor: the C loop on every host, the vectorized
     * element sweep on vector builds. Both are bit-identical (see the file
     * header). */
    void (*channels)(rvv_batch_norm_t *rk, const uint8_t *src,
            const float *mean, const float *var, const float *scale,
            const float *shift, float *dst, int64_t ch_begin, int64_t ch_end);
};

/* ------------------------------------------------------ C-portable path */

/* One channel on one stored sample at a time. The destination is fp32 (the
 * dtype's accumulation width), so the result is written as the fp32 value
 * itself and is bit-comparable with the golden. */
static void bn_channel_scalar(const rvcl_batch_norm_desc_t *d,
        const bn_conv_t *cv, int64_t ch, const uint8_t *src, const float *mean,
        const float *var, const float *scale, const float *shift, float *dst) {
    const float sm = bn_scale(d, scale, var, ch);
    const float sv = bn_shift(d, shift, ch);
    const float m = mean[ch];
    const size_t elt = cv->elt;
    const int64_t sp = d->spatial;
    const int64_t c = d->c;

    for (int64_t b = 0; b < d->mb; b++) {
        const int64_t base = (b * c + ch) * sp;
        const uint8_t *row = src + (size_t)base * elt;
        float *out = dst + (size_t)base;
        for (int64_t s = 0; s < sp; s++) {
            const float x = cv->to_f32(row + (size_t)s * elt);
            out[s] = fmaf(sm, x - m, sv);
        }
    }
}

/* The portable channel executor: the only path on a non-vector build. */
static void bn_channels_scalar(rvv_batch_norm_t *rk, const uint8_t *src,
        const float *mean, const float *var, const float *scale,
        const float *shift, float *dst, int64_t ch_begin, int64_t ch_end) {
    const rvcl_batch_norm_desc_t *d = &rk->d;
    const bn_conv_t *cv = rk->conv;
    for (int64_t ch = ch_begin; ch < ch_end; ch++)
        bn_channel_scalar(d, cv, ch, src, mean, var, scale, shift, dst);
}

#if defined(__riscv_vector)

/* ------------------------------------------------------ RVV vector path */

/* Source kinds the widening loader switches on. */
enum { BN_SRC_F32 = 0, BN_SRC_F16 = 1, BN_SRC_BF16 = 2 };

/* One strip of a channel widened to fp32 lanes. f32 loads directly, f16
 * widens through vfwcvt (the exact fp16 -> fp32 conversion) and bf16 widens
 * by the exact integer zero-extend plus shift that rvv_bf16_to_f32
 * performs. f16 and bf16 load e16m1, whose element count matches e32m2 at
 * the same VLMAX, so one vsetvli serves both the load and the fp32
 * arithmetic. */
static vfloat32m2_t bn_load_f32v(const uint8_t *p, int kind, long vl) {
    if (kind == BN_SRC_F32)
        return __riscv_vle32_v_f32m2((const float *)p, (size_t)vl);
    if (kind == BN_SRC_F16) {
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

/* One channel: the scalar factors above, then the element sweep with vfsub
 * for the deviation and vfmacc.vf (vd + rs1 * vs2) for the fused update,
 * which is the same fmaf(sm, dev, sv) grouping as the scalar path and the
 * golden, so the single rounding agrees bit for bit. */
static void bn_channel_rvv(const rvcl_batch_norm_desc_t *d, int kind,
        size_t elt, int64_t ch, const uint8_t *src, const float *mean,
        const float *var, const float *scale, const float *shift, float *dst) {
    const float sm = bn_scale(d, scale, var, ch);
    const float sv = bn_shift(d, shift, ch);
    const float m = mean[ch];
    const int64_t sp = d->spatial;
    const int64_t c = d->c;

    for (int64_t b = 0; b < d->mb; b++) {
        const int64_t base = (b * c + ch) * sp;
        const uint8_t *row = src + (size_t)base * elt;
        float *out = dst + (size_t)base;
        for (int64_t s = 0; s < sp;) {
            const long vl = __riscv_vsetvl_e32m2((size_t)(sp - s));
            const size_t avl = (size_t)vl;
            const vfloat32m2_t v
                    = bn_load_f32v(row + (size_t)s * elt, kind, vl);
            const vfloat32m2_t dev = __riscv_vfsub_vf_f32m2(v, m, avl);
            /* vfmacc.vf fuses sm*dev and adds sv: the same
             * fmaf(sm, dev, sv) grouping as the scalar path and golden. */
            const vfloat32m2_t vsh = __riscv_vfmv_v_f_f32m2(sv, avl);
            const vfloat32m2_t vy = __riscv_vfmacc_vf_f32m2(vsh, sm, dev, avl);
            __riscv_vse32_v_f32m2(out + s, vy, avl);
            s += (int64_t)vl;
        }
    }
}

static void bn_channels_rvv(rvv_batch_norm_t *rk, const uint8_t *src,
        const float *mean, const float *var, const float *scale,
        const float *shift, float *dst, int64_t ch_begin, int64_t ch_end) {
    const rvcl_batch_norm_desc_t *d = &rk->d;
    const int kind = d->dtype_a == RVCL_DTYPE_FP32
            ? BN_SRC_F32
            : (d->dtype_a == RVCL_DTYPE_FP16 ? BN_SRC_F16 : BN_SRC_BF16);
    for (int64_t ch = ch_begin; ch < ch_end; ch++)
        bn_channel_rvv(
                d, kind, rk->conv->elt, ch, src, mean, var, scale, shift, dst);
}

#endif /* __riscv_vector */

/* ------------------------------------------------------------- lifecycle */

/* Every kernel instance serves exactly one (A,B,acc,C) tuple and the output
 * is fp32 (the dtype's accumulation width), so the tuple is part of the
 * instance's contract: a request for another tuple is rejected here rather
 * than computed through a mismatched conversion. */
template <rvcl_dtype_t DT>
static rvcl_status_t batch_norm_validate_tuple(const rvcl_op_desc_t *desc) {
    const rvcl_batch_norm_desc_t *d = &desc->batch_norm;
    if (d->mb <= 0 || d->c <= 0 || d->spatial <= 0)
        return RVCL_ERROR_INVALID_ARGUMENT;
    /* eps sits under the square root: a negative value turns the whole
     * channel into NaN, which is a request error rather than a numeric
     * outcome. */
    if (!(d->eps >= 0.0f)) return RVCL_ERROR_INVALID_ARGUMENT;
    /* Batch norm has one operand, so the B slot is unused: AUTO ("not
     * specified") and the operand's own dtype are the two spellings that
     * describe it, and both are accepted here exactly as the dispatch
     * validator accepts them. */
    if (d->dtype_a != DT || (d->dtype_b != RVCL_DTYPE_AUTO && d->dtype_b != DT)
            || d->dtype_c != RVCL_DTYPE_FP32)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* AUTO is the request-side "derive it" marker for the accumulator. */
    if (d->dtype_acc != RVCL_DTYPE_AUTO && d->dtype_acc != RVCL_DTYPE_FP32)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* Batch norm has no bias term: AUTO is the only accepted value. */
    if (d->dtype_bias != RVCL_DTYPE_AUTO) return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* Quantization is not served by the batch norm path yet: reject the
     * request here rather than compute it as if it were unquantized. */
    if (d->quant.enabled) return RVCL_UNSUPPORTED;
    return RVCL_SUCCESS;
}

template <rvcl_dtype_t DT>
static rvcl_status_t batch_norm_validate(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap) {
    (void)cap; /* the per-channel vector path is plain RVV, gated by features */
    return batch_norm_validate_tuple<DT>(desc);
}

static rvcl_status_t batch_norm_configure(rvcl_kernel_t *k,
        const rvcl_op_desc_t *desc, rvcl_workspace_req_t *ws_req, int *num_ws) {
    rvv_batch_norm_t *rk = (rvv_batch_norm_t *)k;
    const rvcl_batch_norm_desc_t *d = &desc->batch_norm;
    if (d->mb <= 0 || d->c <= 0 || d->spatial <= 0)
        return RVCL_ERROR_INVALID_ARGUMENT;
    if (!(d->eps >= 0.0f)) return RVCL_ERROR_INVALID_ARGUMENT;
    rk->d = *d;
    /* No packing, no workspace: run() reads the source and writes the
     * destination directly. */
    if (ws_req) *ws_req = rvcl_workspace_req_t {};
    if (num_ws) *num_ws = 0;
    return RVCL_SUCCESS;
}

static rvcl_status_t batch_norm_run(rvcl_kernel_t *k,
        const rvcl_tensor_pack_t *pack, const rvcl_work_range_t *range) {
    rvv_batch_norm_t *rk = (rvv_batch_norm_t *)k;
    const rvcl_tensor_t *a = rvcl_tensor_pack_get(pack, RVCL_TENSOR_SRC_A);
    const rvcl_tensor_t *c = rvcl_tensor_pack_get(pack, RVCL_TENSOR_DST);
    if (!a || !c || !a->data || !c->data) return RVCL_ERROR_INVALID_ARGUMENT;
    if (!range) return RVCL_ERROR_INVALID_ARGUMENT;
    /* The statistics are inputs and always live; the optional parameters
     * ride the other two stat slots. A missing slot for a live flag is a
     * caller error rather than a silently substituted constant. */
    const rvcl_tensor_t *tm = rvcl_tensor_pack_get(pack, RVCL_TENSOR_STAT_MEAN);
    const rvcl_tensor_t *tv
            = rvcl_tensor_pack_get(pack, RVCL_TENSOR_STAT_VARIANCE);
    const rvcl_tensor_t *ts
            = rvcl_tensor_pack_get(pack, RVCL_TENSOR_STAT_SCALE);
    const rvcl_tensor_t *th
            = rvcl_tensor_pack_get(pack, RVCL_TENSOR_STAT_SHIFT);
    if (!tm || !tv || !tm->data || !tv->data)
        return RVCL_ERROR_INVALID_ARGUMENT;
    const float *mean = (const float *)tm->data;
    const float *var = (const float *)tv->data;
    const float *scale = ts ? (const float *)ts->data : NULL;
    const float *shift = th ? (const float *)th->data : NULL;
    if ((rk->d.use_scale && !scale) || (rk->d.use_shift && !shift))
        return RVCL_ERROR_INVALID_ARGUMENT;
    /* Full n and k only: a work row is one channel's element sweep and
     * there is no splittable reduction axis. */
    if (range->m_begin < 0 || range->m_end > rk->d.c
            || range->m_begin > range->m_end || range->n_begin != 0
            || range->n_end != rk->d.mb * rk->d.spatial || range->k_begin != 0
            || range->k_end != 1)
        return RVCL_ERROR_INVALID_ARGUMENT;

    rk->channels(rk, (const uint8_t *)a->data, mean, var, scale, shift,
            (float *)c->data, range->m_begin, range->m_end);
    return RVCL_SUCCESS;
}

static void batch_norm_destroy(rvcl_kernel_t *k) {
    (void)k;
}

/* One vtable per dtype: validate() carries the instance's tuple. */
template <rvcl_dtype_t DT>
static const rvcl_kernel_vtable_t *batch_norm_vtable(void) {
    static const rvcl_kernel_vtable_t vt = {
            .validate = batch_norm_validate<DT>,
            .configure = batch_norm_configure,
            .pack_a = NULL, /* no packing: one input tensor */
            .pack_b = NULL,
            .run = batch_norm_run,
            .destroy = batch_norm_destroy,
    };
    return &vt;
}

/* --------------------------------------------------- per-dtype factories */

static rvcl_status_t make_batch_norm_kernel(rvcl_kernel_t **out,
        const rvcl_kernel_desc_t *desc, const rvcl_kernel_vtable_t *vt,
        const bn_conv_t *conv,
        void (*channels)(rvv_batch_norm_t *, const uint8_t *, const float *,
                const float *, const float *, const float *, float *, int64_t,
                int64_t)) {
    const rvcl_status_t st
            = rvcl_kernel_alloc(out, desc, sizeof(rvv_batch_norm_t));
    if (st != RVCL_SUCCESS) return st;
    rvv_batch_norm_t *rk = (rvv_batch_norm_t *)*out;
    rk->base.vt = vt;
    rk->conv = conv;
    rk->channels = channels;
    return RVCL_SUCCESS;
}

template <rvcl_dtype_t DT>
static rvcl_status_t create_batch_norm(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
#if defined(__riscv_vector)
    /* The vector build keeps the portable executor compiled as the in-file
     * scalar reference; naming it here keeps that use visible. */
    (void)bn_channels_scalar;
    return make_batch_norm_kernel(
            out, desc, batch_norm_vtable<DT>(), bn_conv<DT>(), bn_channels_rvv);
#else
    return make_batch_norm_kernel(out, desc, batch_norm_vtable<DT>(),
            bn_conv<DT>(), bn_channels_scalar);
#endif
}

static rvcl_status_t create_batch_norm_f32(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_batch_norm<RVCL_DTYPE_FP32>(out, desc);
}

static rvcl_status_t create_batch_norm_f16(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_batch_norm<RVCL_DTYPE_FP16>(out, desc);
}

static rvcl_status_t create_batch_norm_bf16(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return create_batch_norm<RVCL_DTYPE_BF16>(out, desc);
}

/* ------------------------------------------------------- registration */

/* Registration tuple per dtype: (A,B) are the storage dtype, acc and C are
 * fp32 — the wide-output habit that keeps up-conversion exact and the result
 * bit-comparable with the golden. */
static rvcl_status_t batch_norm_register_one(const char *name, rvcl_dtype_t dt,
        rvcl_feature_id_t f0, rvcl_feature_id_t f1,
        rvcl_kernel_create_fn create) {
    rvcl_kernel_desc_t d;
    memset(&d, 0, sizeof(d));

    snprintf(d.name, RVCL_KERNEL_NAME_MAX, "%s", name);
    d.operation = RVCL_OP_BATCH_NORM;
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
    /* ANY on purpose: the per-channel vector path is plain RVV, so the
     * tier split carries no information (one code serves every VLEN). */
    d.vlen_tier = RVCL_VLEN_TIER_ANY;
    d.cost_fn = rvcl_cost_batch_norm_rvv;

    return rvcl_register_kernel(&d, create);
}

#if defined(__riscv_vector)

RVCL_API rvcl_status_t rvcl_rvv_register_batch_norm(void) {
    rvcl_status_t st = batch_norm_register_one("rvcl_batch_norm_f32_rvv",
            RVCL_DTYPE_FP32, RVCL_FEATURE_RVV, RVCL_FEATURE_NONE,
            create_batch_norm_f32);
    if (st != RVCL_SUCCESS) return st;
    /* The f16 widening uses vfwcvt, so the entry requires Zvfhmin/Zvfh. */
    st = batch_norm_register_one("rvcl_batch_norm_f16_rvv", RVCL_DTYPE_FP16,
            RVCL_FEATURE_RVV, RVCL_FEATURE_FP16, create_batch_norm_f16);
    if (st != RVCL_SUCCESS) return st;
    /* bf16 up-converts by integer widen+shift, no Zvfbfmin needed. */
    return batch_norm_register_one("rvcl_batch_norm_bf16_rvv", RVCL_DTYPE_BF16,
            RVCL_FEATURE_RVV, RVCL_FEATURE_NONE, create_batch_norm_bf16);
}

RVCL_API rvcl_status_t rvcl_rvv_register_batch_norm_portable(void) {
    return RVCL_SUCCESS; /* vector build: portable entries stay out */
}

#else /* !__riscv_vector */

RVCL_API rvcl_status_t rvcl_rvv_register_batch_norm(void) {
    return RVCL_SUCCESS; /* non-vector build: generic entries stay out */
}

/* Portable scalar entries: no feature requirement (serve any host). */
RVCL_API rvcl_status_t rvcl_rvv_register_batch_norm_portable(void) {
    rvcl_status_t st = batch_norm_register_one("rvcl_batch_norm_f32_rvv_c",
            RVCL_DTYPE_FP32, RVCL_FEATURE_NONE, RVCL_FEATURE_NONE,
            create_batch_norm_f32);
    if (st != RVCL_SUCCESS) return st;
    st = batch_norm_register_one("rvcl_batch_norm_f16_rvv_c", RVCL_DTYPE_FP16,
            RVCL_FEATURE_NONE, RVCL_FEATURE_NONE, create_batch_norm_f16);
    if (st != RVCL_SUCCESS) return st;
    return batch_norm_register_one("rvcl_batch_norm_bf16_rvv_c",
            RVCL_DTYPE_BF16, RVCL_FEATURE_NONE, RVCL_FEATURE_NONE,
            create_batch_norm_bf16);
}

#endif /* __riscv_vector */
