cmake_minimum_required(VERSION 3.16)
project(rvcl
    VERSION 0.1.0
    DESCRIPTION "RISC-V Compute Library — unified kernel abstraction and dispatch runtime"
    LANGUAGES CXX)

# ------------------------------------------------------------------ options
# Backends are independently buildable.
option(RVCL_ENABLE_RVV   "Enable RVV backend"        ON)  # v0.1
option(RVCL_ENABLE_IME   "Enable IME backend"        OFF) # lands in v0.3
option(RVCL_ENABLE_VME   "Enable VME backend"        OFF) # lands in v0.3
option(RVCL_ENABLE_AME   "Enable AME backend"        OFF) # lands in v0.3
option(RVCL_ENABLE_OMP   "Built-in OpenMP scheduler backend" OFF)
option(RVCL_BUILD_TESTS  "Build tests"               ON)
option(RVCL_BUILD_EXAMPLES "Build examples"          ON)
option(RVCL_BUILD_BENCH  "Build benchmark harness"   ON)
option(RVCL_ENABLE_WERROR "Treat compiler warnings as errors" OFF)

# Enabled RVV VLEN tiers (comma list of 128/256/512/1024). Each tier t
# defines RVCL_RVV_TIERS_t, which the RVV backend turns into one dedicated
# registry descriptor. Declared here rather than under RVCL_ENABLE_RVV so
# the option stays visible in every configuration; a typo must fail the
# configure step instead of silently shipping a build with missing tiers.
set(RVCL_RVV_TIERS "128,256,512,1024" CACHE STRING
    "Enabled RVV VLEN tiers (comma list of 128/256/512/1024)")
if(RVCL_RVV_TIERS STREQUAL "" OR RVCL_RVV_TIERS MATCHES "(^,|,,|,$)")
    message(FATAL_ERROR "RVCL_RVV_TIERS: empty list or empty element")
endif()
string(REPLACE "," ";" _rvcl_tiers "${RVCL_RVV_TIERS}")
set(_rvcl_tiers_seen)
foreach(_t IN LISTS _rvcl_tiers)
    if(NOT _t MATCHES "^(128|256|512|1024)$")
        message(FATAL_ERROR
            "RVCL_RVV_TIERS: '${_t}' is not one of 128/256/512/1024")
    endif()
    if(_t IN_LIST _rvcl_tiers_seen)
        message(FATAL_ERROR "RVCL_RVV_TIERS: duplicate tier '${_t}'")
    endif()
    list(APPEND _rvcl_tiers_seen "${_t}")
endforeach()
# Canonical high-to-low order, independent of the user's spelling.
list(SORT _rvcl_tiers COMPARE NATURAL ORDER DESCENDING)
set(_rvcl_tier_defs)
foreach(_t IN LISTS _rvcl_tiers)
    list(APPEND _rvcl_tier_defs "RVCL_RVV_TIERS_${_t}")
endforeach()

# Comma-separated sanitizer list, e.g. "address,undefined". Adds the
# corresponding -fsanitize flags for both compile and link so every target
# (library, tests, examples, bench) is instrumented. -fno-omit-frame-pointer
# keeps sanitizer stack traces usable. Off by default: sanitizers slow the
# build and are reserved for the dedicated CI jobs and local debugging.
# "thread" (TSan) must be configured alone: the TSan runtime cannot be
# linked together with ASan/UBSan, so that combination fails the configure
# step loudly instead of dying in the linker.
set(RVCL_SANITIZER "" CACHE STRING
    "Sanitizers to enable (comma list, e.g. address,undefined; thread alone)")
if(RVCL_SANITIZER)
    # Normalize first (strip each item, drop empty ones) so a stray-space
    # spelling like "address, thread" is judged and passed to the compiler
    # as the canonical list, keeping every rejection at configure time.
    string(REPLACE "," ";" _rvcl_san_list "${RVCL_SANITIZER}")
    list(TRANSFORM _rvcl_san_list STRIP)
    list(REMOVE_ITEM _rvcl_san_list "")
    list(LENGTH _rvcl_san_list _rvcl_san_count)
    if(_rvcl_san_count EQUAL 0)
        message(FATAL_ERROR "RVCL_SANITIZER: no sanitizer named")
    endif()
    if("thread" IN_LIST _rvcl_san_list AND _rvcl_san_count GREATER 1)
        message(FATAL_ERROR
            "RVCL_SANITIZER: 'thread' must be used alone (the TSan runtime "
            "cannot link with ASan/UBSan)")
    endif()
    list(JOIN _rvcl_san_list "," _rvcl_san_flags)
    add_compile_options(-fsanitize=${_rvcl_san_flags} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${_rvcl_san_flags})
endif()

# The rvcl target always carries -Wall -Wextra; this gate extends the same
# bar to tests/examples/bench and makes any warning fatal.
if(RVCL_ENABLE_WERROR)
    add_compile_options(-Wall -Wextra -Werror)
endif()

# The reference backend is always built: golden path + host-agnostic CI.
set(RVCL_ENABLE_REFERENCE ON)

# Guard against in-source builds: a stale ./CMakeCache.txt next to the
# sources builds an out-of-date configuration (e.g. RVV disabled) that
# shadows build/.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    file(REMOVE ${CMAKE_CURRENT_SOURCE_DIR}/CMakeCache.txt
                ${CMAKE_CURRENT_SOURCE_DIR}/CMakeFiles)
    message(FATAL_ERROR
        "In-source builds are disabled. Use:\n"
        "    cmake -B build && cmake --build build")
endif()

set(RVCL_RUNTIME_SOURCES
    src/common/types.cpp
    src/common/dtype_traits.cpp
    src/common/memory.cpp
    src/runtime/capability.cpp
    src/runtime/kernel.cpp
    src/runtime/registry.cpp
    src/runtime/dispatch.cpp
    src/runtime/cost_model.cpp
    src/runtime/init.cpp
    src/runtime/scheduler/scheduler.cpp
    src/operators/matmul.cpp
    src/operators/conv2d.cpp
    src/operators/inner_product.cpp
    src/operators/pooling.cpp
    src/operators/layer_norm.cpp
    src/operators/batch_norm.cpp
    src/operators/softmax.cpp
    src/backends/reference/reference_matmul.cpp
    src/backends/reference/reference_gemv.cpp
)

# ------------------------------------------------------------ RVV backend
# Compiles on any host: the micro-kernels are guarded by __riscv_vector;
# on non-RISC-V hosts the translation units reduce to the C-portable
# fallback so the framework side (packing, registration, cache) is fully
# testable on non-vector hosts.
if(RVCL_ENABLE_RVV)
    list(APPEND RVCL_RUNTIME_SOURCES
        src/backends/rvv/rvv_backend.cpp
        src/backends/rvv/rvv_pack.cpp
        src/backends/rvv/rvv_gemm_f32.cpp
        src/backends/rvv/rvv_gemm_f16.cpp
        src/backends/rvv/rvv_gemm_bf16.cpp
        src/backends/rvv/rvv_gemm_fp8.cpp
        src/backends/rvv/rvv_gemm_s8u8.cpp
        src/backends/rvv/rvv_gemm_mxfp8.cpp
        src/backends/rvv/rvv_gemm_fp4.cpp
        src/backends/rvv/rvv_gemv_f32.cpp
        src/backends/rvv/rvv_conv2d.cpp
        src/backends/rvv/rvv_inner_product.cpp
        src/backends/rvv/rvv_pooling.cpp
        src/backends/rvv/rvv_layer_norm.cpp
        src/backends/rvv/rvv_batch_norm.cpp
        src/backends/rvv/rvv_softmax.cpp
    )
    # The JIT micro-kernels compile on RISC-V hosts only, always at the
    # baseline -march and never under the RVCL_RVV_MARCH override below:
    # the JIT path exists to keep a single rv64gc binary that probes the
    # vector extension at run time, so its translation unit must not see
    # __riscv_vector at compile time. Non-RISC-V hosts do not build it at
    # all (see the rvcl_jit_probe target below for analysis coverage).
    # rvv_gemm_f16_jit.cpp is a pure-JIT TU like the f32 one; the bf16 JIT
    # is co-located in rvv_gemm_bf16.cpp under RVCL_HAVE_JIT, so that file
    # is already compiled by the line above.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        list(APPEND RVCL_RUNTIME_SOURCES
            src/backends/rvv/jit/rvv_gemm_f32_jit.cpp
            src/backends/rvv/jit/rvv_gemm_f16_jit.cpp
            src/backends/rvv/jit/rvv_gemm_fp8_jit.cpp
            src/backends/rvv/jit/rvv_gemm_mxfp8_jit.cpp
            src/backends/rvv/jit/rvv_gemm_s8u8_jit.cpp)
    endif()
endif()

# IME backend: the f16 matrix-extension micro-kernels. Compiles on any
# host — the instruction path is guarded by __riscv_vector inside the
# translation units, everything else (packing, path selection, host
# gate) is portable C and stays testable on any CI host.
if(RVCL_ENABLE_IME)
    list(APPEND RVCL_RUNTIME_SOURCES
        src/backends/ime/ime_backend.cpp
        src/backends/ime/ime_pack.cpp
        src/backends/ime/ime_gemm_f16.cpp)
endif()

# OpenMP scheduler backend: zero-injection default parallelism for the
# standalone product shape. OFF by default so the default build carries no
# libgomp dependency and the source list stays OMP-free. The omp_scheduler
# TU is appended before add_library; the RVCL_HAVE_OMP macro and the OpenMP
# link are applied to the target below.
if(RVCL_ENABLE_OMP)
    find_package(OpenMP REQUIRED)
    list(APPEND RVCL_RUNTIME_SOURCES
        src/runtime/scheduler/omp_scheduler.cpp)
endif()

add_library(rvcl SHARED ${RVCL_RUNTIME_SOURCES})

set_target_properties(rvcl PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    PUBLIC_HEADER
        "include/rvcl/rvcl.h;include/rvcl/types.h;include/rvcl/init.h;\
include/rvcl/capability.h;include/rvcl/memory.h;include/rvcl/scheduler.h;\
include/rvcl/kernel.h;include/rvcl/registry.h;include/rvcl/dispatch.h;\
include/rvcl/matmul.h;include/rvcl/conv2d.h;include/rvcl/inner_product.h;\
include/rvcl/pooling.h;include/rvcl/layer_norm.h;include/rvcl/batch_norm.h;\
include/rvcl/softmax.h"
)

target_include_directories(rvcl
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)

target_compile_options(rvcl PRIVATE -Wall -Wextra -fvisibility=hidden)
find_package(Threads REQUIRED)
target_link_libraries(rvcl PUBLIC Threads::Threads)

target_compile_definitions(rvcl PRIVATE RVCL_BUILDING)

if(RVCL_ENABLE_RVV)
    target_compile_definitions(rvcl PRIVATE RVCL_ENABLE_RVV_BUILD)
    # One dedicated descriptor per enabled tier; the intrinsics
    # implementation is shared across tiers for now (A-07).
    target_compile_definitions(rvcl PRIVATE ${_rvcl_tier_defs})
endif()

# Marks the IME backend as compiled into the library (its registration
# hook and internal-header consumers key off it).
if(RVCL_ENABLE_IME)
    target_compile_definitions(rvcl PRIVATE RVCL_ENABLE_IME_BUILD)
endif()

# RVCL_HAVE_OMP marks the omp_scheduler TU compiled in; scheduler.cpp's
# non-OpenMP stub is excluded and the lazy default resolves to it.
if(RVCL_ENABLE_OMP)
    target_compile_definitions(rvcl PRIVATE RVCL_HAVE_OMP)
    target_link_libraries(rvcl PRIVATE OpenMP::OpenMP_CXX)
endif()

# On real RVV targets ensure the vector extension is enabled in -march.
# rvv_backend.cpp MUST be in the list: create_f32/create_f16 bind the
# intrinsics micro-kernels only when __riscv_vector is defined in that
# translation unit — without the override they silently bind the C
# fallback and the intrinsics path is unreachable. capability.cpp MUST
# be in the list too: the compile-time detection layer only reports RVV
# / FP16 features when the __riscv_* macros are visible there.
if(RVCL_ENABLE_RVV)
    # The vendored xbyak_riscv headers stay off the global include path:
    # only the JIT translation units resolve includes against them — both
    # when they compile on RISC-V hosts and in their compile-database
    # entries elsewhere. rvv_gemm_f16_jit.cpp is a pure-JIT TU; the bf16
    # JIT is co-located in rvv_gemm_bf16.cpp, so that file also needs the
    # vendored path for its RVCL_HAVE_JIT section.
    set_source_files_properties(
        src/backends/rvv/jit/rvv_gemm_f32_jit.cpp
        src/backends/rvv/jit/rvv_gemm_f16_jit.cpp
        src/backends/rvv/jit/rvv_gemm_fp8_jit.cpp
        src/backends/rvv/jit/rvv_gemm_mxfp8_jit.cpp
        src/backends/rvv/jit/rvv_gemm_s8u8_jit.cpp
        src/backends/rvv/rvv_gemm_bf16.cpp
        PROPERTIES INCLUDE_DIRECTORIES
                    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xbyak_riscv")
endif()

# clang-tidy analysis (CI and CONTRIBUTING) runs against the compile
# database on any host and covers every C/C++ file in a PR diff — including
# the JIT translation units that only build on RISC-V hosts. This target is
# never built (EXCLUDE_FROM_ALL) and exists only so the database exports
# those TUs' compile commands on the other hosts; the vendored include path
# rides on the source-file property above. RVCL_HAVE_JIT is set here so the
# bf16 JIT section co-located in rvv_gemm_bf16.cpp (guarded by that macro)
# is included in the analysis; the pure-JIT f32/f16 TUs carry no guard.
if(RVCL_ENABLE_RVV AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
    add_library(rvcl_jit_probe EXCLUDE_FROM_ALL
        src/backends/rvv/jit/rvv_gemm_f32_jit.cpp
        src/backends/rvv/jit/rvv_gemm_f16_jit.cpp
        src/backends/rvv/jit/rvv_gemm_fp8_jit.cpp
        src/backends/rvv/jit/rvv_gemm_mxfp8_jit.cpp
        src/backends/rvv/jit/rvv_gemm_s8u8_jit.cpp
        src/backends/rvv/rvv_gemm_bf16.cpp)
    set_target_properties(rvcl_jit_probe PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED YES)
    target_compile_definitions(rvcl_jit_probe PRIVATE RVCL_HAVE_JIT)
    # The probe never builds; its compile-database entries must still
    # resolve the public headers the JIT TUs include alongside the
    # vendored generator path from the source-file property.
    target_include_directories(rvcl_jit_probe PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

if(RVCL_ENABLE_RVV AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
    # RVCL_HAVE_JIT marks that the JIT translation unit is compiled in
    # (non-RISC-V hosts build none of it); call sites and tests guard the
    # host-side entry points with #if defined(RVCL_HAVE_JIT).
    target_compile_definitions(rvcl PRIVATE RVCL_HAVE_JIT)

    set(RVCL_RVV_MARCH "" CACHE STRING "Extra -march vector flags for RVV files")
    if(RVCL_RVV_MARCH)
        set_source_files_properties(
            src/runtime/capability.cpp
            src/backends/rvv/rvv_backend.cpp
            src/backends/rvv/rvv_pack.cpp
            src/backends/rvv/rvv_gemm_f32.cpp
            src/backends/rvv/rvv_gemm_f16.cpp
            src/backends/rvv/rvv_pooling.cpp
            src/backends/rvv/rvv_layer_norm.cpp
            src/backends/rvv/rvv_batch_norm.cpp
            src/backends/rvv/rvv_softmax.cpp
            PROPERTIES COMPILE_OPTIONS "-march=${RVCL_RVV_MARCH}")
        # rvv_gemm_bf16.cpp is deliberately NOT in the march list: it has no
        # __riscv_vector intrinsics (the C path uses soft conversions, the
        # JIT path emits its own instructions), and its RVCL_HAVE_JIT section
        # must stay at the baseline march like the other JIT TUs.
        # The GEMV C-portable kernel is the operator's only compute path and
        # the differential oracle. Under the vector -march override the cross
        # gcc auto-vectorizes its scalar K reduction into a non-fused
        # vfmul+vfredosum, landing 1 ulp off the scalar golden that compiles
        # at the baseline march. -fno-tree-vectorize keeps the loop a fused
        # fmadd chain (the reference and golden compile identically), so the
        # rvv GEMV kernel stays bit-exact on the vector tier. The file has no
        # intrinsics path, so disabling vectorization costs nothing here.
        set_source_files_properties(src/backends/rvv/rvv_gemv_f32.cpp
            PROPERTIES COMPILE_OPTIONS
                        "-march=${RVCL_RVV_MARCH};-fno-tree-vectorize")
    endif()
endif()

# Same per-file vector override for the IME backend. ime_backend.cpp MUST
# be in the list, for the same reason as rvv_backend.cpp above: the path
# table binds the instruction micro-kernel only in translation units where
# __riscv_vector is visible — without the override the selector silently
# binds the C fallback and the instruction path is unreachable.
# ime_gemm_f16.cpp hosts the instruction path itself. An empty knob (the
# default) leaves both at the global -march, which is how the no-vector
# baseline build keeps the instruction path out. A non-empty knob must name
# a vector -march and a toolchain whose assembler knows the matrix
# instruction: GNU binutils >= 2.47 (xsmtvdotii), or a vendor-patched
# assembler. Configure rejects a knob that cannot assemble it.
if(RVCL_ENABLE_IME AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
    set(RVCL_IME_MARCH "" CACHE STRING
        "Vector -march override for the IME backend files (rv64gcv*; the \
assembler must accept the matrix instruction, GNU binutils >= 2.47 or a \
vendor-patched toolchain)")
    if(RVCL_IME_MARCH)
        # The instruction path is inline assembly, so the assembler (not the
        # compiler's option table) decides whether the build works. Fail here
        # with the toolchain requirement instead of an opaque assembler error.
        include(CheckCXXSourceCompiles)
        # Drop a cached verdict from an earlier knob value: the check is
        # cheap and must always describe the current march.
        unset(RVCL_IME_ASM_SUPPORTED CACHE)
        set(CMAKE_REQUIRED_FLAGS "-march=${RVCL_IME_MARCH}")
        # Semicolons separate the assembly statements: the probe source must
        # not carry escaped newlines through CMake's check-source writer. The
        # macro guard rejects a march without the vector extension: the
        # assembler would still accept the mnemonic through .option arch, but
        # the backend translation units would compile the C path only.
        check_cxx_source_compiles(
            "int main() {
                #ifndef __riscv_vector
                #error IME march must select the vector extension
                #endif
                __asm__ volatile(\".option push; .option arch, +xsmtvdotii; \"
                                 \"smt.vfwmadot v2, v6, v7; .option pop\"
                                 ::: \"v2\", \"v3\", \"v6\", \"v7\");
                return 0;
            }" RVCL_IME_ASM_SUPPORTED)
        unset(CMAKE_REQUIRED_FLAGS)
        if(NOT RVCL_IME_ASM_SUPPORTED)
            message(FATAL_ERROR "RVCL_IME_MARCH='${RVCL_IME_MARCH}' does "
                "not build the IME instruction path: use a vector -march and "
                "a toolchain whose assembler accepts xsmtvdotii (GNU binutils "
                ">= 2.47 or a vendor-patched one), or leave RVCL_IME_MARCH "
                "empty for the portable C path only")
        endif()
        set_source_files_properties(
            src/backends/ime/ime_backend.cpp
            src/backends/ime/ime_gemm_f16.cpp
            PROPERTIES COMPILE_OPTIONS "-march=${RVCL_IME_MARCH}")
    endif()
endif()

# Backends (RVCL_ENABLE_*): each adds sources + a rvcl_<backend>_register()
# call in init.cpp's register_all():
#   cmake -DRVCL_ENABLE_RVV=ON -DRVCL_ENABLE_IME=OFF ...

# ------------------------------------------------------------------- tests
# Shared golden helpers: the single data-semantics point for the test
# executables (differential + bench C mode). Corpus parsers stay
# deliberately double-implemented — cross-validation is the feature.
if(RVCL_BUILD_TESTS OR RVCL_BUILD_BENCH)
    add_library(rvcl_test_golden STATIC tests/golden.cpp)
    # Test-side dtype operation table (tests/dtype_ops.cpp): owns the
    # per-dtype test facts and references the library trait table.
    add_library(rvcl_test_dtype_ops STATIC tests/dtype_ops.cpp)
    target_link_libraries(rvcl_test_dtype_ops PUBLIC rvcl rvcl_test_golden)
    # Test-side operator slot table (tests/op_slots.cpp): owns the per-operator
    # test facts (corpus name, dtype set, golden routing, run family) and
    # routes through the internal rvcl_dispatch_op entry. matmul is the first
    # row; a new operator adds a row here plus a corpus directory.
    add_library(rvcl_test_op_slots STATIC tests/op_slots.cpp)
    target_link_libraries(
        rvcl_test_op_slots PUBLIC rvcl rvcl_test_golden rvcl_test_dtype_ops)
endif()

if(RVCL_BUILD_TESTS)
    enable_testing()

    # Environment gate, registered first: prints the capability summary
    # and asserts RVCL_EXPECT_FEATURES (comma list) when set. The
    # riscv64 CI runs it before any numerical target — a misconfigured
    # emulator (e.g. QEMU too old for hwprobe) must fail loudly instead
    # of degrading to a green-but-meaningless run. Without the variable
    # it is print-only, so local ctest runs stay host-agnostic.
    add_executable(rvcl_capability_assert tests/capability_assert.cpp)
    target_link_libraries(rvcl_capability_assert PRIVATE rvcl)
    add_test(NAME capability_assert COMMAND rvcl_capability_assert)

    add_executable(rvcl_smoke tests/smoke_test.cpp)
    target_link_libraries(rvcl_smoke PRIVATE rvcl)
    add_test(NAME smoke COMMAND rvcl_smoke)

    add_executable(rvcl_differential tests/differential_test.cpp)
    target_link_libraries(
            rvcl_differential PRIVATE rvcl m rvcl_test_golden rvcl_test_dtype_ops
            rvcl_test_op_slots)
    add_test(NAME differential COMMAND rvcl_differential)
    # The IME differential hook includes the backend's internal header (the
    # direct C-vs-instruction cross-check), so the target sees the same
    # backend build macro the library uses.
    if(RVCL_ENABLE_IME)
        target_compile_definitions(rvcl_differential
            PRIVATE RVCL_ENABLE_IME_BUILD)
    endif()

    # Concurrent driver: T pthreads take exclusive M slices through one
    # kernel instance + one tensor pack (the host-parallel contract).
    # Registered unconditionally like the smoke suite — small fixed shape,
    # seconds-fast, and the run target of the TSan CI profile.
    add_executable(rvcl_concurrent tests/concurrent_test.cpp)
    target_link_libraries(rvcl_concurrent PRIVATE rvcl rvcl_test_golden)
    add_test(NAME concurrent COMMAND rvcl_concurrent)

    # OpenMP scheduler backend tests: only in OpenMP builds, as an
    # independent process (its own ctest) so the lazy-default and nested-guard
    # assertions run before any set-once injection.
    if(RVCL_ENABLE_OMP)
        add_executable(rvcl_scheduler_omp tests/scheduler_omp_test.cpp)
        target_link_libraries(
            rvcl_scheduler_omp PRIVATE rvcl rvcl_test_golden OpenMP::OpenMP_CXX)
        add_test(NAME scheduler_omp COMMAND rvcl_scheduler_omp)
    endif()

    # Registry unit tests (always registered, independent of RVCL_TEST_SET):
    # registration/unregistration contracts, validation, fallback
    # invariant, registration order and concurrent access safety.
    add_executable(rvcl_unit_registry tests/unit_registry.cpp)
    target_link_libraries(rvcl_unit_registry PRIVATE rvcl rvcl_test_golden)
    # The build configuration decides the enabled tier set, so the
    # test must see the same RVCL_RVV_TIERS_<T> definitions as the library.
    if(RVCL_ENABLE_RVV)
        target_compile_definitions(rvcl_unit_registry PRIVATE ${_rvcl_tier_defs})
    endif()
    add_test(NAME unit_registry COMMAND rvcl_unit_registry)
    # Fresh-process init-path regressions: the whole-table fallback check
    # must accept a legal bounded+unbounded pair registered before the
    # first init and reject a lone bounded tuple, and a failed init must
    # restore the pre-init registry.
    add_test(NAME unit_registry_preinit_fallback
        COMMAND rvcl_unit_registry --preinit-fallback)
    add_test(NAME unit_registry_preinit_lone_bounded
        COMMAND rvcl_unit_registry --preinit-lone-bounded)

    # Per-operation registry structure tests (always registered,
    # independent of RVCL_TEST_SET): cross-operation name uniqueness,
    # shared global capacity, mixed-operation iteration order, pre-main
    # registration safety and cross-operation fallback-invariant
    # independence.
    add_executable(rvcl_unit_registry_expand tests/unit_registry_expand.cpp)
    target_link_libraries(rvcl_unit_registry_expand PRIVATE rvcl)
    add_test(NAME unit_registry_expand COMMAND rvcl_unit_registry_expand)

    # Capability unit tests (always registered, independent of
    # RVCL_TEST_SET): detection output, snapshot caching and concurrent
    # first-call consistency, summary contract, VLEN-tier conversion.
    # Host-dependent expectations branch on the running snapshot, so the
    # binary is runnable on any host.
    add_executable(rvcl_unit_capability tests/unit_capability.cpp)
    target_link_libraries(rvcl_unit_capability PRIVATE rvcl rvcl_test_golden)
    add_test(NAME unit_capability COMMAND rvcl_unit_capability)

    # Snapshot-override subset of the same binary: mutates process-global
    # capability state, so it runs as its own fresh-process invocation
    # (the override facility lives in the non-installed internal header
    # src/runtime/capability_internal.h).
    add_test(NAME unit_capability_inject
        COMMAND rvcl_unit_capability --inject)

    # Vendor-probe subsets of the same binary: the capability snapshot is
    # built at most once per process and the probe window closes after the
    # first query, so each vendor scenario (probe registered / not /
    # late / malformed increment / hint pinning) is a fresh-process
    # invocation of its own ctest.
    add_test(NAME unit_capability_vendor_probe
        COMMAND rvcl_unit_capability --vendor-probe)
    add_test(NAME unit_capability_vendor_probe_noreg
        COMMAND rvcl_unit_capability --vendor-probe-noreg)
    add_test(NAME unit_capability_vendor_probe_late
        COMMAND rvcl_unit_capability --vendor-probe-late)
    # In-tree probe channel: standard ids admitted, RVCL_FEATURE_NONE
    # dropped, late registration refused (fresh process, same window).
    add_test(NAME unit_capability_probe_internal
        COMMAND rvcl_unit_capability --probe-internal)
    # Duplicate registration of the same probe while the window is open is
    # a no-op: one table slot, one snapshot-build run.
    add_test(NAME unit_capability_probe_idempotent
        COMMAND rvcl_unit_capability --probe-idempotent)
    add_test(NAME unit_capability_vendor_probe_sanitize
        COMMAND rvcl_unit_capability --vendor-probe-sanitize)
    add_test(NAME unit_capability_vendor_hint
        COMMAND rvcl_unit_capability --vendor-hint)

    # Snapshot assembly dedup: the override install is a served-snapshot
    # path of its own, so a duplicate injected through it must collapse
    # (one entry per feature id, first entry wins).
    add_test(NAME unit_capability_snapshot_dedup
        COMMAND rvcl_unit_capability --snapshot-dedup)

    # Dispatch unit tests (always registered, independent of
    # RVCL_TEST_SET): six-stage filtering, AUTO resolution, cost-driven
    # selection with registration-order tie-break, cache semantics,
    # failure paths, the dispatch/execute boundary, and concurrent
    # dispatch under registry churn. The build decides which VLEN tiers
    # exist, so the test sees the same RVCL_RVV_TIERS_<T> definitions as
    # the library.
    add_executable(rvcl_unit_dispatch tests/unit_dispatch.cpp)
    target_link_libraries(rvcl_unit_dispatch PRIVATE rvcl rvcl_test_golden)
    if(RVCL_ENABLE_RVV)
        target_compile_definitions(rvcl_unit_dispatch PRIVATE ${_rvcl_tier_defs})
    endif()
    add_test(NAME unit_dispatch COMMAND rvcl_unit_dispatch)

    # Capability-injection subset of the same binary: mutates
    # process-global snapshot state, so it runs as its own fresh-process
    # invocation and covers the non-host VLEN tiers and feature sets.
    add_test(NAME unit_dispatch_inject
        COMMAND rvcl_unit_dispatch --inject)

    # Dtype trait table + assertion-level unit tests: element size facts,
    # AUTO accumulation habit, default assertion levels, tolerance class,
    # registry/ dispatch routing. Independent of RVCL_TEST_SET.
    add_executable(rvcl_unit_dtype_traits tests/unit_dtype_traits.cpp)
    target_link_libraries(rvcl_unit_dtype_traits PRIVATE rvcl rvcl_test_golden)
    add_test(NAME unit_dtype_traits COMMAND rvcl_unit_dtype_traits)

    # IME backend kernel tests (direct-driven, no dispatch/registry):
    # pack-layout oracles, micro-kernel numerics, and the path-selector
    # matrix. Registered when the IME backend is compiled in; the
    # binaries are host-adaptive (instruction-path cases self-skip where
    # the host gate says no), so the same ctest set runs on any host.
    # The numeric/paths sources reference the instruction-path symbol,
    # so on RISC-V they see the same vector -march override as the
    # backend files; elsewhere the declaration guard compiles them out.
    if(RVCL_ENABLE_IME)
        add_executable(rvcl_ime_pack tests/ime_pack_test.cpp)
        target_link_libraries(rvcl_ime_pack PRIVATE rvcl rvcl_test_golden)
        add_test(NAME ime_pack COMMAND rvcl_ime_pack)

        add_executable(rvcl_ime_numeric tests/ime_numeric_test.cpp)
        target_link_libraries(rvcl_ime_numeric PRIVATE rvcl rvcl_test_golden)
        add_test(NAME ime_numeric COMMAND rvcl_ime_numeric)
        add_test(NAME ime_numeric_c COMMAND rvcl_ime_numeric --c-only)

        add_executable(rvcl_ime_paths tests/ime_paths_test.cpp)
        target_link_libraries(rvcl_ime_paths PRIVATE rvcl)
        add_test(NAME ime_paths COMMAND rvcl_ime_paths)

        # Concurrent run() on the hardware entry with a pre-packed B: the
        # shared packed workspace must stay read-only across M slices. The
        # case self-skips where the run-time gate reports the path absent.
        add_executable(rvcl_ime_concurrent tests/ime_concurrent_test.cpp)
        target_link_libraries(rvcl_ime_concurrent PRIVATE rvcl rvcl_test_golden)
        add_test(NAME ime_concurrent COMMAND rvcl_ime_concurrent)

        # One entry per RVCL_IME_KERNEL value: the knob is read once per
        # process, so each value gets its own fresh-process invocation.
        foreach(knob IN ITEMS auto c ime bogus)
            add_test(NAME ime_paths_env_${knob} COMMAND rvcl_ime_paths)
            set_tests_properties(ime_paths_env_${knob}
                PROPERTIES ENVIRONMENT "RVCL_IME_KERNEL=${knob}")
        endforeach()

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv" AND RVCL_IME_MARCH)
            set_source_files_properties(
                tests/ime_numeric_test.cpp tests/ime_paths_test.cpp
                PROPERTIES COMPILE_OPTIONS "-march=${RVCL_IME_MARCH}")
        endif()
    endif()

    # Corpus registration: one line per corpus file -> one modeC ctest
    # target running the differential (the assertion engine) over it.
    # RVCL_TEST_SET picks the tier at configure time (smoke < ci < all,
    # default smoke — fast local builds; CI raises it explicitly);
    # run-time LABELS allow `ctest -L corpus|smoke|ci` selection. The <op>
    # parameter is the multi-operator landing point: a new operator
    # directory registers the same way.
    set(RVCL_TEST_SET "smoke" CACHE STRING
        "Corpus tier registered as ctest targets: smoke | ci | all")
    if(NOT RVCL_TEST_SET MATCHES "^(smoke|ci|all)$")
        message(FATAL_ERROR "RVCL_TEST_SET must be smoke, ci or all")
    endif()
    # <gemm> marks the operators whose compute is carried by a per-dtype
    # micro-kernel that rvv_pick_gemm_* selects: matmul, and conv2d whose
    # im2col GEMM rides the same per-dtype entries. Only those have
    # forced-path targets worth registering, because the RVCL_RVV_KERNEL pin
    # is read by rvv_pick_gemm_* alone: for such an operator the forced
    # variant really does drive a different inner kernel, while for any
    # other operator it would just repeat the auto target. Per-kernel
    # coverage for the non-gemm operators comes from legal_kernels_for +
    # run_named inside the differential instead.
    function(rvcl_add_corpus op set file dtypes gemm)
        if(RVCL_TEST_SET STREQUAL "all"
                OR (RVCL_TEST_SET STREQUAL "ci" AND NOT "${set}" STREQUAL "weekly")
                OR (RVCL_TEST_SET STREQUAL "smoke" AND "${set}" STREQUAL "smoke"))
            add_test(NAME test_${op}_modeC_${set}
                COMMAND rvcl_differential
                        --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/${op}/${file})
            set_tests_properties(test_${op}_modeC_${set}
                PROPERTIES LABELS "corpus;${set}")

            # Forced micro-kernel-path variants of the same corpus: the
            # RVCL_RVV_KERNEL environment pin drives the selection off auto
            # so every path keeps its own regression surface (auto binds
            # JIT-when-RVV, c is the portable oracle, intrinsics exist only
            # under the RVCL_RVV_MARCH vector override). <dtypes> scopes the
            # forced targets to the dtypes the operator serves (matmul:
            # f32/f16/bf16/fp8), so a dtype with no kernel for the op never
            # gets a forced target. The intrinsics path exists only for f32.
            # RISC-V hosts only — the x86 build stays host-agnostic.
            if(${gemm} AND RVCL_ENABLE_RVV AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
                # dtypes with a JIT micro-kernel (fp4's JIT is deferred, so
                # its forced variants are scoped to the portable C oracle).
                set(rvcl_jit_dtypes
                    f32 f16 bf16 f8_e4m3 f8_e5m2 mxfp8e4m3 mxfp8e5m2 s8 u8)
                foreach(dt IN LISTS dtypes)
                    set(rvcl_forced_paths c)
                    if(dt IN_LIST rvcl_jit_dtypes)
                        list(PREPEND rvcl_forced_paths jit)
                    endif()
                    if(dt STREQUAL "f32" AND RVCL_RVV_MARCH)
                        list(APPEND rvcl_forced_paths intrinsics)
                    endif()
                    foreach(path IN LISTS rvcl_forced_paths)
                        add_test(NAME test_${op}_modeC_${set}_${dt}_${path}
                            COMMAND rvcl_differential
                                    --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/${op}/${file}
                                    --dt=${dt})
                        set_tests_properties(
                            test_${op}_modeC_${set}_${dt}_${path}
                            PROPERTIES LABELS "corpus;${set}"
                            ENVIRONMENT "RVCL_RVV_KERNEL=${path}")
                    endforeach()
                endforeach()
            endif()
        endif()
    endfunction()

    rvcl_add_corpus(matmul smoke test_matmul_smoke "f32;f16;bf16;f8_e4m3;f8_e5m2;mxfp8e4m3;mxfp8e5m2;s8;u8;nvfp4;mxfp4" TRUE)
    rvcl_add_corpus(matmul ci    test_matmul_ci    "f32;f16;bf16;f8_e4m3;f8_e5m2;mxfp8e4m3;mxfp8e5m2;s8;u8;nvfp4;mxfp4" TRUE)
    rvcl_add_corpus(gemv   smoke test_gemv_smoke   "f32" FALSE)
    rvcl_add_corpus(gemv   ci    test_gemv_ci      "f32" FALSE)
    rvcl_add_corpus(conv2d smoke test_conv2d_smoke "f32;f16;bf16" TRUE)
    rvcl_add_corpus(conv2d ci    test_conv2d_ci    "f32;f16;bf16" TRUE)
    rvcl_add_corpus(pooling smoke test_pooling_smoke "f32;f16;bf16" FALSE)
    rvcl_add_corpus(pooling ci    test_pooling_ci    "f32;f16;bf16" FALSE)

    # Pooling vector path: the row-wise kernel is intrinsics-only (there is
    # no separate micro-kernel to pin), so its own ctest target is the same
    # corpus compiled with the vector -march, pinned to the auto selection.
    # Without the override the RVV TU compiles at the baseline march and the
    # target repeats the auto one, so it is registered only when the
    # override is set.
    if(RVCL_ENABLE_RVV AND RVCL_RVV_MARCH
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        foreach(set smoke ci)
            if(RVCL_TEST_SET STREQUAL "all"
                    OR (RVCL_TEST_SET STREQUAL "ci"
                        AND NOT "${set}" STREQUAL "weekly")
                    OR (RVCL_TEST_SET STREQUAL "smoke"
                        AND "${set}" STREQUAL "smoke"))
                set(file test_pooling_${set})
                foreach(dt f32 f16 bf16)
                    add_test(NAME test_pooling_modeC_${set}_${dt}_vec
                        COMMAND rvcl_differential
                                --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/pooling/${file}
                                --dt=${dt})
                    set_tests_properties(test_pooling_modeC_${set}_${dt}_vec
                        PROPERTIES LABELS "corpus;${set}"
                        ENVIRONMENT "RVCL_RVV_KERNEL=auto")
                endforeach()
            endif()
        endforeach()
    endif()
    rvcl_add_corpus(inner_product smoke test_inner_product_smoke "f32;f16;bf16" TRUE)
    rvcl_add_corpus(inner_product ci    test_inner_product_ci    "f32;f16;bf16" TRUE)
    rvcl_add_corpus(layer_norm smoke test_layer_norm_smoke "f32;f16;bf16" FALSE)
    rvcl_add_corpus(layer_norm ci    test_layer_norm_ci    "f32;f16;bf16" FALSE)
    rvcl_add_corpus(batch_norm smoke test_batch_norm_smoke "f32;f16;bf16" FALSE)
    rvcl_add_corpus(batch_norm ci    test_batch_norm_ci    "f32;f16;bf16" FALSE)
    rvcl_add_corpus(softmax smoke test_softmax_smoke "f32;f16;bf16" FALSE)
    rvcl_add_corpus(softmax ci    test_softmax_ci    "f32;f16;bf16" FALSE)

    # Layer norm vector path: like pooling, the row-wise kernel is
    # intrinsics-only (there is no separate micro-kernel to pin), so its own
    # ctest target is the same corpus compiled with the vector -march, pinned
    # to the auto selection. Without the override the RVV TU compiles at the
    # baseline march and the target repeats the auto one, so it is registered
    # only when the override is set.
    if(RVCL_ENABLE_RVV AND RVCL_RVV_MARCH
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        foreach(set smoke ci)
            if(RVCL_TEST_SET STREQUAL "all"
                    OR (RVCL_TEST_SET STREQUAL "ci"
                        AND NOT "${set}" STREQUAL "weekly")
                    OR (RVCL_TEST_SET STREQUAL "smoke"
                        AND "${set}" STREQUAL "smoke"))
                set(file test_layer_norm_${set})
                foreach(dt f32 f16 bf16)
                    add_test(NAME test_layer_norm_modeC_${set}_${dt}_vec
                        COMMAND rvcl_differential
                                --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/layer_norm/${file}
                                --dt=${dt})
                    set_tests_properties(test_layer_norm_modeC_${set}_${dt}_vec
                        PROPERTIES LABELS "corpus;${set}"
                        ENVIRONMENT "RVCL_RVV_KERNEL=auto")
                endforeach()
            endif()
        endforeach()
    endif()

    # Batch norm vector path: same shape as the layer norm target — the
    # per-channel sweep is intrinsics-only, so its own ctest target is the
    # same corpus compiled with the vector -march, pinned to the auto
    # selection, and registered only when the override is set.
    if(RVCL_ENABLE_RVV AND RVCL_RVV_MARCH
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        foreach(set smoke ci)
            if(RVCL_TEST_SET STREQUAL "all"
                    OR (RVCL_TEST_SET STREQUAL "ci"
                        AND NOT "${set}" STREQUAL "weekly")
                    OR (RVCL_TEST_SET STREQUAL "smoke"
                        AND "${set}" STREQUAL "smoke"))
                set(file test_batch_norm_${set})
                foreach(dt f32 f16 bf16)
                    add_test(NAME test_batch_norm_modeC_${set}_${dt}_vec
                        COMMAND rvcl_differential
                                --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/batch_norm/${file}
                                --dt=${dt})
                    set_tests_properties(test_batch_norm_modeC_${set}_${dt}_vec
                        PROPERTIES LABELS "corpus;${set}"
                        ENVIRONMENT "RVCL_RVV_KERNEL=auto")
                endforeach()
            endif()
        endforeach()
    endif()

    # Softmax vector path: same shape as the layer norm target — the row-wise
    # kernel is intrinsics-only, so its own ctest target is the same corpus
    # compiled with the vector -march, pinned to the auto selection, and
    # registered only when the override is set.
    if(RVCL_ENABLE_RVV AND RVCL_RVV_MARCH
            AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        foreach(set smoke ci)
            if(RVCL_TEST_SET STREQUAL "all"
                    OR (RVCL_TEST_SET STREQUAL "ci"
                        AND NOT "${set}" STREQUAL "weekly")
                    OR (RVCL_TEST_SET STREQUAL "smoke"
                        AND "${set}" STREQUAL "smoke"))
                set(file test_softmax_${set})
                foreach(dt f32 f16 bf16)
                    add_test(NAME test_softmax_modeC_${set}_${dt}_vec
                        COMMAND rvcl_differential
                                --batch=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/softmax/${file}
                                --dt=${dt})
                    set_tests_properties(test_softmax_modeC_${set}_${dt}_vec
                        PROPERTIES LABELS "corpus;${set}"
                        ENVIRONMENT "RVCL_RVV_KERNEL=auto")
                endforeach()
            endif()
        endforeach()
    endif()
endif()

# ---------------------------------------------------------------- examples
if(RVCL_BUILD_EXAMPLES)
    add_executable(example_matmul examples/matmul.cpp)
    target_link_libraries(example_matmul PRIVATE rvcl)
    add_test(NAME example_matmul COMMAND example_matmul)

    add_executable(example_dispatch examples/dispatch.cpp)
    target_link_libraries(example_dispatch PRIVATE rvcl)
    add_test(NAME example_dispatch COMMAND example_dispatch)

    add_executable(example_scheduler examples/scheduler.cpp)
    target_link_libraries(example_scheduler PRIVATE rvcl)
    add_test(NAME example_scheduler COMMAND example_scheduler)

    add_executable(example_multicore examples/matmul_multicore.cpp)
    target_link_libraries(example_multicore PRIVATE rvcl)
    # RVCL_HAVE_OMP is a PRIVATE definition of the rvcl target and is not
    # visible to example targets; inject the same macro separately on the
    # example so its builtin mode compiles only in OpenMP builds.
    if(RVCL_ENABLE_OMP)
        target_compile_definitions(example_multicore PRIVATE RVCL_HAVE_OMP)
        target_link_libraries(example_multicore PRIVATE OpenMP::OpenMP_CXX)
    endif()
    # ctest runs correctness only (no timing) on a small shape with up to
    # 8 threads; the scaling table is captured on the host via
    # RVCL_MULTICORE_BENCH=1. The builtin (zero-injection) mode runs in
    # OpenMP builds only.
    add_test(NAME example_multicore
        COMMAND example_multicore pool 8 128 128 128)
    if(RVCL_ENABLE_OMP)
        add_test(NAME example_multicore_builtin
            COMMAND example_multicore builtin 8 128 128 128)
    endif()

    # Out-of-tree vendor kernel integration walkthrough: demonstrates the
    # public plugin contract (ABI handshake, probe registration, cost hint,
    # registration, dispatch visibility, factory self-check).
    add_executable(example_vendor examples/vendor_kernel.cpp)
    target_link_libraries(example_vendor PRIVATE rvcl)
    add_test(NAME example_vendor COMMAND example_vendor)
endif()

# -------------------------------------------------------------------- bench
if(RVCL_BUILD_BENCH)
    add_executable(rvcl_bench tests/bench_matmul.cpp)
    target_link_libraries(
            rvcl_bench PRIVATE rvcl m rvcl_test_golden rvcl_test_dtype_ops
            rvcl_test_op_slots)
    # kernel-only measurement for the IME f16 entries needs the backend's
    # packing and selector entry points (internal header).
    if(RVCL_ENABLE_IME)
        target_compile_definitions(rvcl_bench PRIVATE RVCL_ENABLE_IME_BUILD)
    endif()
endif()

# ------------------------------------------------------------------ install
include(GNUInstallDirs)
install(TARGETS rvcl
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rvcl)
