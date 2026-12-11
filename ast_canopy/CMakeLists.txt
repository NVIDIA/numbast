# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.29)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" _version_raw)
string(STRIP ${_version_raw} _version)

# Oddly, C language is needed here to build in PyTorch image on aarch64
# machine

project(${SKBUILD_PROJECT_NAME}
        VERSION ${SKBUILD_PROJECT_VERSION}
	LANGUAGES C CXX)

# Prevent C++ modules from being scanned (not used in this project).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
option(AST_CANOPY_EMBED_PARSER "Embed the static parser in the Python extension" OFF)
if(AST_CANOPY_EMBED_PARSER)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT LLVM_LINKAGE STREQUAL "STATIC")
    message(FATAL_ERROR "AST_CANOPY_EMBED_PARSER requires static LLVM on Linux")
  endif()
  add_subdirectory(cpp)
  set(astcanopy_target astcanopy)
else()
  find_package(astcanopy ${_version} REQUIRED)
  set(astcanopy_target astcanopy::astcanopy)
endif()

python_add_library(pylibastcanopy MODULE ast_canopy/pylibastcanopy.cpp WITH_SOABI)

set_property(TARGET pylibastcanopy PROPERTY CXX_STANDARD 17)

# Ensure RTTI is enabled for the Python bindings as well
target_compile_options(pylibastcanopy PRIVATE -frtti)

target_link_libraries(pylibastcanopy
  PRIVATE pybind11::headers
  PRIVATE ${astcanopy_target})

if(AST_CANOPY_EMBED_PARSER)
  set(export_map "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cmake/pylibastcanopy.exports")
  target_link_options(pylibastcanopy PRIVATE "LINKER:--version-script=${export_map}")
  set_property(TARGET pylibastcanopy APPEND PROPERTY LINK_DEPENDS "${export_map}")
endif()

install(TARGETS pylibastcanopy LIBRARY DESTINATION ast_canopy)

# Ensure header shims are shipped inside the wheel under:
#   site-packages/ast_canopy/shim_include/
# scikit-build-core builds wheels from the CMake install tree, so non-built
# sources must be installed explicitly.
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ast_canopy/shim_include
  DESTINATION ast_canopy
)
