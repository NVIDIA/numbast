#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -exuo pipefail

export CMAKE_GENERATOR=Ninja
export CMAKE_BUILD_PARALLEL_LEVEL="${CPU_COUNT}"

# Build LLVM with the Conda compiler/sysroot. Keep the installation outside
# the package prefix so only the linked objects are shipped.
llvm_prefix="${AST_CANOPY_STATIC_LLVM_PREFIX:-${SRC_DIR}/llvm-install}"
llvm_dir="${llvm_prefix}/lib/cmake/llvm"
clang_dir="${llvm_prefix}/lib/cmake/clang"
if [[ ! -f "${llvm_dir}/LLVMConfig.cmake" || ! -f "${clang_dir}/ClangConfig.cmake" ]]; then
  (
    cd "${SRC_DIR}"
    export GITHUB_WORKSPACE="${SRC_DIR}"
    export LLVM_INSTALL_DIR="${llvm_prefix}"
    export CMAKE_EXTRA_ARGS="-DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_LIBPFM=OFF"
    bash ci/llvm-build-static.sh
  )
fi

static_llvm_args=(
  "-DLLVM_DIR=${llvm_dir}"
  "-DClang_DIR=${clang_dir}"
  -DLLVM_LINKAGE=STATIC
)

# Preserve the standalone C++ library as well as the self-contained Python module.
cd "${SRC_DIR}/ast_canopy"
cmake -S cpp -B cpp/build \
  ${CMAKE_ARGS:-} \
  "${static_llvm_args[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
  -DAST_CANOPY_HIDE_LLVM_SYMBOLS=ON
cmake --build cpp/build --target install

export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_AST_CANOPY="${PKG_VERSION}"
${PYTHON} -m pip install . -vv --no-deps --no-build-isolation \
  --config-settings="cmake.define.LLVM_DIR=${llvm_dir}" \
  --config-settings="cmake.define.Clang_DIR=${clang_dir}" \
  --config-settings=cmake.define.LLVM_LINKAGE=STATIC \
  --config-settings=cmake.define.AST_CANOPY_EMBED_PARSER=ON

# Check the actual installed files, including the Python extension.
python_module=$("${PYTHON}" -c 'import sysconfig; from pathlib import Path
print(Path(sysconfig.get_path("platlib")) / "ast_canopy" / ("pylibastcanopy" + sysconfig.get_config_var("EXT_SUFFIX")))')
for library in "${PREFIX}/lib/libastcanopy.so" "${python_module}"; do
  dynamic=$("${READELF:-readelf}" --dynamic --wide "${library}")
  symbols=$("${NM:-nm}" --dynamic "${library}")
  if grep -Eq 'NEEDED.*lib(LLVM|clang)' <<< "${dynamic}" ||
     grep -Eq ' (_Z[NKTGVS]+(4llvm|5clang)|LLVM[A-Z]|clang_)' <<< "${symbols}"; then
    echo "Unexpected LLVM/Clang dynamic dependency or symbol in ${library}" >&2
    exit 1
  fi
done
if "${READELF:-readelf}" --dynamic --wide "${python_module}" | grep 'NEEDED.*libastcanopy'; then
  echo "The Python extension must use its embedded parser" >&2
  exit 1
fi
