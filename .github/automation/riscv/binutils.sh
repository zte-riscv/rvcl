#!/usr/bin/env bash
# *******************************************************************************
# Copyright 2026 ZTE Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# *******************************************************************************
#
# Build a GNU binutils release whose assembler knows the IME extension
# (xsmtvdotii, binutils >= 2.47) and stage only that assembler, so the
# cross gcc from the distro keeps its own linker and sysroot. The staged
# directory is what the CI configure passes through -B.
#
# Environment:
#   BINUTILS_VERSION  release to build (e.g. 2.47)
#   BINUTILS_SHA256   expected tarball checksum
#   PREFIX            install prefix
#   STAGE             directory whose bin/ receives the assembler symlink

set -o errexit -o pipefail -o noclobber

: "${BINUTILS_VERSION:?BINUTILS_VERSION must be set}"
: "${BINUTILS_SHA256:?BINUTILS_SHA256 must be set}"
: "${PREFIX:?PREFIX must be set}"
: "${STAGE:?STAGE must be set}"

TARBALL="binutils-${BINUTILS_VERSION}.tar.xz"
URL="https://ftp.gnu.org/gnu/binutils/${TARBALL}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

curl --fail --location --retry 3 --output "${WORK_DIR}/${TARBALL}" "${URL}"
echo "${BINUTILS_SHA256}  ${WORK_DIR}/${TARBALL}" | sha256sum --check -
tar -C "${WORK_DIR}" -xf "${WORK_DIR}/${TARBALL}"

mkdir -p "${WORK_DIR}/build"
(
    cd "${WORK_DIR}/build"
    ../binutils-${BINUTILS_VERSION}/configure \
        --target=riscv64-linux-gnu \
        --prefix="${PREFIX}" \
        --disable-gdb \
        --disable-gdbserver \
        --disable-sim \
        --disable-gprofng \
        --disable-gold \
        --disable-ld \
        --disable-nls \
        --disable-werror
    # Only the assembler is needed: keep the build (and the cache) small.
    make --jobs "$(nproc)" all-gas
    make install-gas
)

# Copy rather than symlink: the stage is cached and restored into a
# possibly different workspace path than the one it was built in.
mkdir -p "${STAGE}/bin"
install -m 0755 "${PREFIX}/bin/riscv64-linux-gnu-as" \
    "${STAGE}/bin/riscv64-linux-gnu-as"
"${STAGE}/bin/riscv64-linux-gnu-as" --version | head -1
