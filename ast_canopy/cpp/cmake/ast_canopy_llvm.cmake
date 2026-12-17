# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

option(LLVM_LINKAGE "The linkage of LLVM that should be checked for" "")

find_package(Clang REQUIRED COMPONENTS clangAST
  clangTooling clangASTMatchers clangBasic clangFrontend
  clangSerialization clangDriver clangParse clangSema
  clangAnalysis clangEdit clangRewrite clangLex
)
if(Clang_VERSION VERSION_LESS 18 OR Clang_VERSION VERSION_GREATER_EQUAL 22)
  message(FATAL_ERROR "Unsupported Clang Version ${Clang_VERSION}")
else()
  message(STATUS "Found Clang ${Clang_VERSION}")
endif()

function(ast_canopy_check_llvm_linkage library_target)
  if(NOT DEFINED LLVM_LINKAGE)
    message(STATUS "LLVM_LINKAGE is not defined, using SHARED")
    set(LLVM_LINKAGE "SHARED")
  endif()
endfunction()

function(ast_canopy_target_link_clang library_target)
  # Check that we are getting the linkage requested for Clang and LLVM
  set(_clang_targets_public
    clangAST
  )
  set(_clang_targets_private
    clangTooling
    clangASTMatchers
    clangBasic
    clangFrontend
    clangSerialization
    clangDriver
    clangParse
    clangSema
    clangAnalysis
    clangEdit
    clangRewrite
    clangLex
  )

  target_link_libraries(${library_target}
    PUBLIC ${_clang_targets_public}
    PRIVATE ${_clang_targets_private}
  )

  if(NOT DEFINED LLVM_LINKAGE OR NOT LLVM_LINKAGE)
    message(STATUS "LLVM_LINKAGE is not defined, using SHARED")
    set(LLVM_LINKAGE "SHARED")
  else()
    message(STATUS "LLVM_LINKAGE set to ${LLVM_LINKAGE}")
  endif()

  foreach(_clang_target IN LISTS _clang_targets_public _clang_targets_private)
    get_target_property(_clang_target_type ${_clang_target} TYPE)
    if(NOT "${_clang_target_type}" STREQUAL "${LLVM_LINKAGE}_LIBRARY")
      get_target_property(_clang_target_location ${_clang_target} LOCATION)
      message(STATUS "Library file path: ${_clang_target_location}")
      if("${LLVM_LINKAGE}" STREQUAL "STATIC")
        message(FATAL_ERROR "LLVM_LINKAGE is set to ${LLVM_LINKAGE}, but "
                            "${_clang_target} is of type ${_clang_target_type}. "
                            "Please install a correctly compiled Clang/LLVM.")
      else()
        message(STATUS "Warning:LLVM_LINKAGE is set to ${LLVM_LINKAGE}, but "
                       "${_clang_target} is of type ${_clang_target_type}.")
      endif()
    endif()
  endforeach()
endfunction()

set(ast_canopy_clang_dependency_finder "find_dependency(Clang REQUIRED COMPONENTS clangAST)")
