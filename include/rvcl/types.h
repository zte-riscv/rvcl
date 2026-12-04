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

/* Basic types shared by all RVCL public headers: status codes, data types,
 * operations and feature ids. */

#ifndef RVCL_TYPES_H
#define RVCL_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public symbol export: RVCL_BUILDING is defined when compiling the
 * library itself; consumers get default-hidden visibility plus these
 * declarations marked visible. */
#if defined(RVCL_BUILDING)
#define RVCL_API __attribute__((visibility("default")))
#else
#define RVCL_API
#endif

/* ---------------------------------------------------------------- version */

#define RVCL_VERSION_MAJOR 0
#define RVCL_VERSION_MINOR 1
#define RVCL_VERSION_PATCH 0
#define RVCL_VERSION_STRING "0.1.0"

/* ----------------------------------------------------------------- status */

typedef enum {
    RVCL_SUCCESS = 0,
    RVCL_ERROR_INVALID_ARGUMENT = 1,
    RVCL_ERROR_OUT_OF_MEMORY = 2,
    RVCL_ERROR_INTERNAL = 3,
    /* Dispatch / kernel selection */
    RVCL_UNSUPPORTED = 10, /* no kernel can serve the request */
    RVCL_UNSUPPORTED_DTYPE_COMBO = 11, /* (A,B,acc,C) tuple is rejected */
    RVCL_ERROR_ALREADY_REGISTERED = 12,
    RVCL_ERROR_NOT_FOUND = 13,
    RVCL_ERROR_ALREADY_INITIALIZED = 14,
    /* Unregistering would break the per-tuple fallback invariant
     * (every live datatype tuple keeps at least one unbounded kernel). */
    RVCL_ERROR_REGISTRY_INVARIANT = 15,
} rvcl_status_t;

/* ------------------------------------------------------------- data types */
/* Storage / compute / accumulation roles are separate. */

typedef enum {
    RVCL_DTYPE_AUTO = 0, /* derive from habit rules when unspecified */
    RVCL_DTYPE_FP32,
    RVCL_DTYPE_FP16,
    RVCL_DTYPE_BF16,
    RVCL_DTYPE_INT8,
    RVCL_DTYPE_UINT8,
    RVCL_DTYPE_INT4, /* weights only in the roadmap */
    RVCL_DTYPE_INT32, /* accumulators / quantized intermediates */
    RVCL_DTYPE_FP8_E4M3, /* reserved (no ratified base extension yet) */
    RVCL_DTYPE_FP8_E5M2, /* reserved */
    RVCL_DTYPE_E8M0, /* OCP MX block exponent, 1 byte, 2^e */
    RVCL_DTYPE_MXFP8_E4M3, /* MX: 32-element block + E8M0 scale */
    RVCL_DTYPE_MXFP8_E5M2, /* MX: 32-element block + E8M0 scale */
    RVCL_DTYPE_NVFP4, /* nvfp4: 16-element block + E4M3 scale */
    RVCL_DTYPE_MXFP4, /* MX: 32-element block + E8M0 scale */
} rvcl_dtype_t;

/* Per-element storage size in bits; 0 for RVCL_DTYPE_AUTO / unknown. */
RVCL_API size_t rvcl_dtype_bits(rvcl_dtype_t dt);

/* Per-element storage size in bytes: ceil(rvcl_dtype_bits(dt) / 8). For a
 * sub-byte dtype (e.g. INT4) this is 1 byte = the storage granularity that
 * packs several elements; 0 for RVCL_DTYPE_AUTO / unknown. */
RVCL_API size_t rvcl_dtype_size(rvcl_dtype_t dt);

/* Block-scale attribute of a datatype: 0 = not a block-scale dtype. */
RVCL_API size_t rvcl_dtype_block_size(rvcl_dtype_t dt);
/* Scale datatype of a block-scale dtype; RVCL_DTYPE_AUTO when none. */
RVCL_API rvcl_dtype_t rvcl_dtype_scale_dtype(rvcl_dtype_t dt);

/* --------------------------------------------------------------- calendar */

typedef enum {
    RVCL_OP_MATMUL = 0,
    RVCL_OP_GEMV,
    RVCL_OP_CONV2D,
    /* Reserved extension slot: never registered by the runtime, available
     * to test executables as a freely registerable operator whose dispatch
     * table entry is absent until they add one. Its value stays 3; new
     * operators are appended after it so no existing value moves. */
    RVCL_OP_RESERVED,
    RVCL_OP_INNER_PRODUCT,
    RVCL_OP_POOLING,
    RVCL_OP_LAYER_NORM,
    RVCL_OP_BATCH_NORM,
    RVCL_OP_SOFTMAX,
    RVCL_OP_COUNT,
} rvcl_operation_t;

/* ------------------------------------------------------------- capability */
/*
 * Feature ids are stable identifiers used by both the capability model and
 * kernel descriptors ("required_features"). Vendor/TPE extensions add new
 * ids without touching the dispatch model.
 */

typedef enum {
    RVCL_FEATURE_NONE = 0,
    RVCL_FEATURE_RV64,
    RVCL_FEATURE_RVV,
    RVCL_FEATURE_IME,
    RVCL_FEATURE_VME,
    RVCL_FEATURE_AME,
    /* datatype features */
    RVCL_FEATURE_FP32,
    RVCL_FEATURE_FP16, /* implies Zvfh */
    RVCL_FEATURE_BF16, /* implies Zvfbfmin (+ Zvfbfwma for wfma) */
    RVCL_FEATURE_INT8,
    RVCL_FEATURE_INT4,
    /* Upper bound of the standard feature range: registration validates
     * standard ids as [RVCL_FEATURE_RV64, RVCL_FEATURE_STD_LAST); the
     * sentinel itself is not a feature. New standard features are added
     * just before it, so the range derives from the enum instead of a
     * hard-coded last name. */
    RVCL_FEATURE_STD_LAST,
    /* vendor/TPE slot: values from RVCL_FEATURE_VENDOR_FIRST are assigned
     * by registration; TPE lands here without model changes. */
    RVCL_FEATURE_VENDOR_FIRST = 0x1000,
} rvcl_feature_id_t;

#define RVCL_MAX_FEATURES 32

typedef struct {
    rvcl_feature_id_t id;
    /* Feature detail: 1 = present with no further detail; for
     * RVCL_FEATURE_RVV the vector length in bits (128/256/...) when
     * readable from the host. Presence is queried via
     * rvcl_capability_has(), never inferred from this field. */
    uint32_t value;
} rvcl_feature_t;

/* VLEN tier vocabulary for kernel descriptors. The enum value IS the tier
 * width in bits, so validation and comparison are
 * direct numeric checks. Kernels compiled for a specific VLEN declare that
 * tier; dispatch excludes a kernel when the host tier is lower. The host
 * tier itself is an internal dispatch input, not part of the public API. */
typedef enum {
    RVCL_VLEN_TIER_ANY = 0, /* no VLEN requirement */
    RVCL_VLEN_TIER_128 = 128,
    RVCL_VLEN_TIER_256 = 256,
    RVCL_VLEN_TIER_512 = 512,
    RVCL_VLEN_TIER_1024 = 1024,
} rvcl_vlen_tier_t;

/* ------------------------------------------------------------ work ranges */
/*
 * Partial output ranges for external parallelism: kernels never create
 * threads; the scheduler slices work ranges and calls run() per slice.
 */

typedef struct {
    int64_t m_begin, m_end;
    int64_t n_begin, n_end;
    int64_t k_begin, k_end; /* full K per slice for plain GEMM; partial-K
                             * reduction requires a split-K plan (v0.4+) */
} rvcl_work_range_t;

/* Full-range constant initializer. */
RVCL_API rvcl_work_range_t rvcl_work_range_full(
        int64_t m, int64_t n, int64_t k);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RVCL_TYPES_H */
