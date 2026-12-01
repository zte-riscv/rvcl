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

/* IME backend adapter: f16 path selection, host gate and registry
 * integration.
 *
 * The knob RVCL_IME_KERNEL (auto | c | ime, read once per process) resolves
 * through the path table in ime_paths.hpp; an unknown name or a
 * forced-but-unavailable path fails loudly (stderr reason, NULL return),
 * never silently binds a different path.
 *
 * The host gate (ime_instruction_path_available) answers what the host can
 * really execute: the instruction path is compiled in and the capability
 * snapshot reports the floating-point matrix extension. This backend
 * contributes that feature through its own capability probe (below); the
 * result is conservative (any failure reports unavailable), because
 * executing the instruction on a core without it raises an illegal
 * instruction fault. The gate reads the host snapshot, not the served
 * one, so a test-injected feature can never make the instruction path run
 * where the host cannot execute it.
 *
 * The adapter mirrors the RVV backend: one registry entry per build flavor
 * (hardware-bound when the instruction path compiles, portable C
 * otherwise), one shared vtable, and a factory that binds the knob-aware
 * selector, so what dispatch runs and what a kernel-only benchmark measures
 * are the same function. */

#include "ime_internal.hpp"
#include "ime_paths.hpp"
#include "rvcl/capability.h"

#include "../../common/dtype_traits.hpp"
#include "../../runtime/capability_internal.h"
#include "../../runtime/cost_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------ capability contribution
 *
 * The floating-point matrix extension is a per-core run-time fact that the
 * generic detector cannot own: executing its instruction on a core without
 * it raises an illegal instruction fault, and no compile-time macro proves
 * every core of the affinity mask carries it. The IME backend therefore
 * registers its own capability probe, invoked during the single capability
 * build.
 *
 * The probe answers the question that decides safety: can a hart execute
 * the matrix instruction, and does one fp16 tile fit in one vector
 * register? It pins the calling thread to every CPU of the process
 * affinity mask in turn, executes the instruction under SIGILL protection,
 * then checks the width from the vlenb CSR. The trial comes first: a hart
 * without the V extension traps inside the guard and never reaches the CSR
 * read, which would fault there unguarded. A trap, a failed affinity
 * switch or a width mismatch on any CPU counts as absent: capability
 * degrades, never errors or crashes.
 *
 * The trial writes caller-saved vector registers only and touches no
 * memory, so it needs no state saved across it. The probe lives here, not
 * in the generic runtime layer, so a build without the backend performs no
 * probing at all. */
#if defined(__riscv) && defined(__linux__) && defined(__riscv_vector)

#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <unistd.h>

/* The tile geometry needs one fp16 tile (64 halves) in one vector register,
 * so the probe must pin the exact width, not a lower bound. */
#define RVCL_IME_VLEN_BITS 1024

/* The trial execution is the run-time detector: an assembler that knows the
 * instruction is required to build this translation unit (the micro-kernel
 * below uses it too), but only a trial on the actual hart proves the core
 * implements it. The SIGILL handler is process-global; the probe runs on
 * the single-threaded snapshot build, which is the supported pattern. */
static sigjmp_buf g_ime_jmp;

static void ime_ill_handler(int sig) {
    (void)sig;
    siglongjmp(g_ime_jmp, 1);
}

/* VLEN in bits from the vlenb CSR. The probe calls this only after the
 * guarded trial ran on the same hart, which proves V is present; reading a
 * vector CSR any earlier would fault unguarded on a hart without V. A
 * nonsense reading (vlenb is a power of two, at most VLEN 65536 bits)
 * counts as absent. */
static int ime_read_vlenb_bits(uint32_t *bits) {
    unsigned long vlenb;
    __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    if (vlenb < 1 || vlenb > 8192 || (vlenb & (vlenb - 1)) != 0) return 0;
    *bits = (uint32_t)vlenb * 8;
    return 1;
}

/* Executes the matrix instruction once on the current hart under SIGILL
 * protection. All three operands are zeroed in place, so the trial touches
 * no memory and leaves no data behind; v2/v3/v6/v7 are caller-saved in the
 * vector calling convention, so clobbering them across this call is legal.
 * The vtype write is caller-saved too. */
static int ime_hart_executes_instruction(void) {
    struct sigaction sa, old;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ime_ill_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old) != 0) return 0;
    volatile int ok = 0;
    if (sigsetjmp(g_ime_jmp, 1) == 0) {
        __asm__ volatile(
                ".option push\n"
                ".option arch, +xsmtvdotii\n"
                /* vl goes to a GPR: discarding it while taking the AVL
                 * from x0 is not a universally accepted encoding, and the
                 * micro-kernel uses the same safe form. */
                "vsetvli t0, zero, e16, m1, ta, ma\n"
                "vmv.v.i v2, 0\n"
                "vmv.v.i v3, 0\n"
                "vmv.v.i v6, 0\n"
                "vmv.v.i v7, 0\n"
                "smt.vfwmadot v2, v6, v7\n"
                ".option pop\n"
                :
                :
                : "v2", "v3", "v6", "v7", "t0");
        ok = 1;
    }
    (void)sigaction(SIGILL, &old, NULL);
    return ok;
}

/* Restricts the calling thread to cpu and waits until the migration has
 * landed; the affinity call alone does not tell when the thread actually
 * runs there. */
static int ime_pin_to(int cpu) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    if (sched_setaffinity(0, sizeof(one), &one) != 0) return 0;
    for (int i = 0; i < 64; i++) {
        if (sched_getcpu() == cpu) return 1;
        sched_yield();
    }
    return 0;
}

/* Runs the instruction trial and the width check on every CPU of the
 * affinity mask, restoring the original mask on every exit path. */
static int ime_all_harts_support_instruction(void) {
    cpu_set_t orig;
    if (sched_getaffinity(0, sizeof(orig), &orig) != 0) return 0;
    if (CPU_COUNT(&orig) == 0) return 0;
    int all = 1;
    for (int cpu = 0; cpu < CPU_SETSIZE && all; cpu++) {
        if (!CPU_ISSET(cpu, &orig)) continue;
        uint32_t bits = 0;
        if (!ime_pin_to(cpu) || !ime_hart_executes_instruction()
                || !ime_read_vlenb_bits(&bits) || bits != RVCL_IME_VLEN_BITS)
            all = 0;
        if (sched_setaffinity(0, sizeof(orig), &orig) != 0) all = 0;
    }
    return all;
}

static rvcl_status_t ime_capability_probe(rvcl_capability_t *cap) {
    if (!ime_all_harts_support_instruction()) return RVCL_SUCCESS;

    const uint32_t bits = RVCL_IME_VLEN_BITS;
    /* The executed instruction proves FP16 and the vector width: record
     * the extension, imply FP16, and upgrade the RVV width if the generic
     * detector left it at the present-but-unknown value. */
    rvcl_capability_add_feature(cap, RVCL_FEATURE_IME);
    rvcl_capability_add_feature(cap, RVCL_FEATURE_FP16);
    for (int i = 0; i < cap->num_features; i++) {
        if (cap->features[i].id != RVCL_FEATURE_RVV) continue;
        if (bits > cap->features[i].value) cap->features[i].value = bits;
        break;
    }
    return RVCL_SUCCESS;
}

rvcl_status_t ime_register_capability_probe(void) {
    return rvcl_capability_register_probe(&ime_capability_probe);
}

/* Register before the capability snapshot is built. The pre-main
 * constructor covers an application that queries capability before
 * rvcl_init(); library init calls the same function again so a build
 * where constructor ordering (or a static-link dead-strip) skipped it
 * still registers before dispatch. Both calls are idempotent: registering
 * the already-registered probe is a no-op, and a closed window returns
 * ALREADY_INITIALIZED, which init treats as done. */
__attribute__((constructor)) static void ime_probe_register(void) {
    (void)ime_register_capability_probe();
}

#else /* __riscv && __linux__ && __riscv_vector */

rvcl_status_t ime_register_capability_probe(void) {
    return RVCL_SUCCESS; /* no probe on this build */
}

#endif /* __riscv && __linux__ && __riscv_vector */

/* ------------------------------------------------------------- host gate */

__attribute__((visibility("default"))) int ime_instruction_path_available(
        void) {
#if defined(__riscv) && defined(__riscv_vector)
    /* The snapshot is built once per process and cached by the capability
     * layer; the process affinity mask is expected to be pinned before the
     * first query. */
    return rvcl_capability_has(rvcl_capability_host(), RVCL_FEATURE_IME);
#else
    return 0; /* instruction path not compiled in on this target */
#endif
}

/* ------------------------------------------------- micro-kernel selection */

/* RVCL_IME_KERNEL knob, read once per process. Values: auto | c | ime.
 * An empty value counts as unset, matching the RVV knob's behavior. */
static const char *ime_kernel_knob(void) {
    static const char *knob = getenv("RVCL_IME_KERNEL");
    return knob;
}

__attribute__((visibility("default"))) ime_gemm_fn ime_pick_gemm_f16_by_name(
        const char *name) {
    if (!name) {
        fprintf(stderr,
                "rvcl: f16 kernel path is NULL (want auto, c or ime)\n");
        return NULL;
    }
    return ime_path_by_name(&ime_f16_paths, name);
}

__attribute__((visibility("default"))) ime_gemm_fn ime_pick_gemm_f16(void) {
    const char *knob = ime_kernel_knob();
    if (knob && *knob) return ime_pick_gemm_f16_by_name(knob);
    return ime_pick_gemm_f16_by_name("auto");
}

/* ------------------------------------------------------- instance state */

typedef struct {
    rvcl_kernel_t base; /* must be first */
    int64_t m, n, k;
    ime_gemm_fn gemm;
} ime_matmul_t;

/* ------------------------------------------------------------- lifecycle */

/* Shared by both entries: the dtype tuple, the shape and the quantization
 * contract are identical; only the entry's required features differ, and
 * dispatch's capability stage enforces those. */
static rvcl_status_t ime_validate(
        const rvcl_op_desc_t *desc, const rvcl_capability_t *cap) {
    (void)cap;
    const rvcl_matmul_desc_t *d = &desc->matmul;
    if (d->m <= 0 || d->n <= 0 || d->k <= 0) return RVCL_ERROR_INVALID_ARGUMENT;
    if (d->quant.enabled) return RVCL_UNSUPPORTED;
    if (d->dtype_a != RVCL_DTYPE_FP16 || d->dtype_b != RVCL_DTYPE_FP16
            || d->dtype_c != RVCL_DTYPE_FP32)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    /* AUTO is a request-side marker; the semantic layer resolves it before
     * dispatch, but a by-name drive may still see the raw value. */
    if (d->dtype_acc != RVCL_DTYPE_FP32 && d->dtype_acc != RVCL_DTYPE_AUTO)
        return RVCL_UNSUPPORTED_DTYPE_COMBO;
    return RVCL_SUCCESS;
}

static rvcl_status_t ime_configure(rvcl_kernel_t *k, const rvcl_op_desc_t *desc,
        rvcl_workspace_req_t *ws_req, int *num_ws) {
    ime_matmul_t *rk = (ime_matmul_t *)k;
    const rvcl_matmul_desc_t *d = &desc->matmul;
    if (d->m <= 0 || d->n <= 0 || d->k <= 0) return RVCL_ERROR_INVALID_ARGUMENT;
    rk->m = d->m;
    rk->n = d->n;
    rk->k = d->k;

    /* Slot 0: packed-B tile buffer. Lifetime KERNEL so the host may pack
     * once via rvcl_kernel_pack_b() and hold the tiles across runs of the
     * same B (the host guarantees B stays unchanged for that span). */
    const size_t bytes = ime_packed_b_bytes(d->k, d->n, sizeof(uint16_t));
    if (bytes == 0) return RVCL_ERROR_OUT_OF_MEMORY; /* size overflow */
    if (ws_req) {
        ws_req[IME_WS_PACKED_B] = rvcl_workspace_req_t {
                .size = (int64_t)bytes,
                .alignment = 64,
                .lifetime = RVCL_WS_LIFETIME_KERNEL,
        };
    }
    if (num_ws) *num_ws = 1;
    return RVCL_SUCCESS;
}

/* pack_b: pre-packs the B tiles for rvcl_kernel_pack_b(); the instance
 * carries the configured shape, so the layout needs only that. */
static rvcl_status_t ime_pack_b(
        rvcl_kernel_t *k, const rvcl_tensor_t *src, rvcl_tensor_t *dst) {
    ime_matmul_t *rk = (ime_matmul_t *)k;
    if (!rk || rk->m <= 0) return RVCL_ERROR_INVALID_ARGUMENT;
    return ime_pack_b_tiles(src, dst, rk->m, rk->n, rk->k, sizeof(uint16_t));
}

static rvcl_status_t ime_run(rvcl_kernel_t *k, const rvcl_tensor_pack_t *pack,
        const rvcl_work_range_t *r) {
    const ime_matmul_t *rk = (const ime_matmul_t *)k;
    const rvcl_tensor_t *a = rvcl_tensor_pack_get(pack, RVCL_TENSOR_SRC_A);
    const rvcl_tensor_t *b = rvcl_tensor_pack_get(pack, RVCL_TENSOR_SRC_B);
    const rvcl_tensor_t *c = rvcl_tensor_pack_get(pack, RVCL_TENSOR_DST);
    const rvcl_tensor_t *bias = rvcl_tensor_pack_get(pack, RVCL_TENSOR_BIAS);
    const rvcl_tensor_t *ws = rvcl_tensor_pack_get(
            pack, (rvcl_tensor_slot_t)(RVCL_TENSOR_AUX_0 + IME_WS_PACKED_B));
    /* ws is required either way: the in-run packing target, or the
     * endorsed pre-packed buffer (flag set but no workspace is a broken
     * host pack — fail loudly, never read a missing buffer). */
    if (!a || !b || !c || !ws) return RVCL_ERROR_INVALID_ARGUMENT;

    if (!pack->src_b_packed) {
        const rvcl_status_t st = ime_pack_b_tiles(
                b, (rvcl_tensor_t *)ws, rk->m, rk->n, rk->k, sizeof(uint16_t));
        if (st != RVCL_SUCCESS) return st;
    }

#if defined(__riscv_vector)
    /* Last-line defence, not the primary gate: create_ime() and dispatch's
     * feature filter already keep the instruction path off a host without
     * the extension. This branch is reachable only when an instance was
     * built against a test-injected snapshot (which create_ime accepts as
     * the served one) and later run against the real host, or when the
     * kernel is built by hand through the registry factory bypass. Either
     * way the instruction must never execute on a host that cannot. */
    if (rk->gemm == ime_gemm_f16_ime && !ime_instruction_path_available())
        return RVCL_UNSUPPORTED;
#endif
    rk->gemm(a->data, ws->data, bias ? bias->data : NULL, c->data, rk->m, rk->n,
            rk->k, r);
    return RVCL_SUCCESS;
}

static void ime_destroy(rvcl_kernel_t *k) {
    (void)k;
}

static const rvcl_kernel_vtable_t g_ime_vtable = {
        .validate = ime_validate,
        .configure = ime_configure,
        .pack_a = NULL, /* A consumed unpacked; the micro-kernel stages tiles */
        .pack_b = ime_pack_b,
        .run = ime_run,
        .destroy = ime_destroy,
};

/* ------------------------------------------------------------- factory */

static rvcl_status_t make_ime_kernel(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc, ime_gemm_fn gemm) {
    rvcl_status_t st = rvcl_kernel_alloc(out, desc, sizeof(ime_matmul_t));
    if (st != RVCL_SUCCESS) return st;
    ime_matmul_t *rk = (ime_matmul_t *)*out;
    rk->base.vt = &g_ime_vtable;
    rk->gemm = gemm;
    return RVCL_SUCCESS;
}

/* The hardware-bound entry must be creatable only when the effective
 * capability snapshot says the extension is usable: dispatch's feature
 * filter already enforces this, but a by-name drive reaches the factory
 * directly and must fail the same way instead of binding a kernel that
 * cannot run. The selector's auto policy binds the instruction path when
 * the host allows it and the portable C path otherwise; a forced-but-
 * unavailable path returns NULL and the creation fails loudly. */
#if defined(__riscv_vector)
static rvcl_status_t create_ime_hardware(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    if (!rvcl_capability_has(rvcl_get_capability(), RVCL_FEATURE_IME))
        return RVCL_UNSUPPORTED;
    ime_gemm_fn gemm = ime_pick_gemm_f16();
    if (!gemm) return RVCL_UNSUPPORTED; /* the selector already explained */
    return make_ime_kernel(out, desc, gemm);
}
#else
/* The portable entry carries no feature requirement: it is the f16 path of
 * a build without the instruction path, so the factory must not repeat the
 * hardware gate. */
static rvcl_status_t create_ime_portable(
        rvcl_kernel_t **out, const rvcl_kernel_desc_t *desc) {
    return make_ime_kernel(out, desc, ime_gemm_f16_c);
}
#endif

/* ---------------------------------------------------------- registration */

static rvcl_status_t register_ime(const char *name, rvcl_vlen_tier_t tier,
        rvcl_feature_id_t f0, rvcl_feature_id_t f1,
        rvcl_kernel_create_fn create) {
    rvcl_kernel_desc_t d;
    memset(&d, 0, sizeof(d));
    snprintf(d.name, RVCL_KERNEL_NAME_MAX, "%s", name);
    d.operation = RVCL_OP_MATMUL;
    d.dtype_a = RVCL_DTYPE_FP16;
    d.dtype_b = RVCL_DTYPE_FP16;
    d.dtype_acc = RVCL_DTYPE_FP32;
    d.dtype_c = RVCL_DTYPE_FP32;
    d.quant_support = RVCL_QUANT_NONE;
    d.assert_level = rvcl_dtype_traits(RVCL_DTYPE_FP16).assert_level_default;
    d.required_features[0] = f0;
    d.required_features[1] = f1;
    int nfeat = 0;
    if (f0 != RVCL_FEATURE_NONE) {
        nfeat = 1;
        if (f1 != RVCL_FEATURE_NONE) nfeat = 2;
    }
    d.num_required_features = nfeat;
    d.preferred_m = IME_M_TILE;
    d.preferred_n = IME_N_TILE;
    d.preferred_k = IME_K_TILE;
    d.alignment_a = 2;
    d.alignment_b = 2;
    d.alignment_c = 4;
    d.vlen_tier = tier;
    d.cost_fn = rvcl_cost_matmul_ime;
    return rvcl_register_kernel(&d, create);
}

__attribute__((visibility("default"))) rvcl_status_t rvcl_ime_register(void) {
#if defined(__riscv_vector)
    return register_ime("rvcl_matmul_f16_ime_1024", RVCL_VLEN_TIER_1024,
            RVCL_FEATURE_IME, RVCL_FEATURE_FP16, create_ime_hardware);
#else
    return RVCL_SUCCESS; /* builds without the instruction path own no entry */
#endif
}

__attribute__((visibility("default"))) rvcl_status_t rvcl_ime_register_portable(
        void) {
#if defined(__riscv_vector)
    return RVCL_SUCCESS; /* vector builds register the hardware-bound entry */
#else
    return register_ime("rvcl_matmul_f16_ime_c", RVCL_VLEN_TIER_ANY,
            RVCL_FEATURE_NONE, RVCL_FEATURE_NONE, create_ime_portable);
#endif
}
