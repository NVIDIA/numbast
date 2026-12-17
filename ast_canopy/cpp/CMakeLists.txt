# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION" _version_raw)
string(STRIP ${_version_raw} _version)

project(astcanopy VERSION ${_version} LANGUAGES C CXX)

# Prevent C++ modules from being scanned (not used in this project).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Define the sources to compile for astcanopy here.
add_library(astcanopy
  src/ast_canopy.cpp
  src/enum.cpp
  src/class_template.cpp
  src/field.cpp
  src/function.cpp
  src/function_template.cpp
  src/method.cpp
  src/param_var.cpp
  src/record.cpp
  src/template.cpp
  src/template_param.cpp
  src/type.cpp
  src/typedef.cpp
  src/evaluated_const_decl.cpp
  src/class_template_specialization.cpp
  src/detail/matchers/function_matcher.cpp
  src/detail/matchers/record_matcher.cpp
  src/detail/matchers/typedef_matcher.cpp
  src/detail/matchers/function_template_matcher.cpp
  src/detail/matchers/class_template_matcher.cpp
  src/detail/matchers/enum_matcher.cpp
  src/detail/matchers/constant_vardecl_matcher.cpp
  src/detail/matchers/class_template_partial_specialization_matcher.cpp
  src/detail/matchers/class_template_specialization_matcher.cpp
)

add_library(astcanopy::astcanopy ALIAS astcanopy)

# Define the public headers for astcanopy here.
target_sources(astcanopy
  PUBLIC
  FILE_SET public_headers
  TYPE HEADERS
  BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
  FILES include/ast_canopy/ast_canopy.hpp
  include/ast_canopy/error.hpp)

# Add path to LLVM modules and our own modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake" "${LLVM_CMAKE_DIR}")

# import our own CMake functions
include(ast_canopy_llvm)

set(CLANG_LIBRARY_DIR ${CLANG_INSTALL_PREFIX}/lib)

target_include_directories(astcanopy PUBLIC ${CLANG_INCLUDE_DIRS}
                                      PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                      PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/detail/>
                                      INTERFACE $<INSTALL_INTERFACE:include>)

# Ensure RTTI is enabled for this target
target_compile_options(astcanopy PRIVATE -frtti)

# Link required clang libraries - clangTooling alone is not sufficient
# We need additional libraries that contain AST matcher symbols with RTTI
ast_canopy_target_link_clang(astcanopy)

set_property(TARGET astcanopy PROPERTY POSITION_INDEPENDENT_CODE ON)

# For distro-independent install dirs
include(GNUInstallDirs)


# Install built library into host environment
install(TARGETS astcanopy
  EXPORT astcanopy-targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT astcanopy-cpp
  PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILE_SET public_headers COMPONENT astcanopy-cpp
)

install(EXPORT astcanopy-targets
  NAMESPACE astcanopy::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/astcanopy
  COMPONENT astcanopy-cpp
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/astcanopy-config-version.cmake
  VERSION ${_version}
  COMPATIBILITY SameMajorVersion)

# Note that this is a workaround to add dependency finding.
# Once EXPORT_PACKAGE_DEPENDENCIES is no longer experimental,
# that mechanism should be preferred.
configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/astcanopy-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/astcanopy-config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/astcanopy
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/astcanopy-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/astcanopy-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/astcanopy
  COMPONENT astcanopy-cpp
)
