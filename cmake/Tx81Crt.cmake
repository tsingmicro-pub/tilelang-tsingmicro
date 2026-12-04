# Build the vendored TX81 CRT (libvr.a) with the Xuantie cross compiler.
#
# The TX81 kernel pipeline links against libvr.a. Building it as part of the
# CMake build keeps the archive fresh whenever the vendored sources change, so
# kernel compilation only links it. Set TSM_BUILD_TX81_CRT=OFF to skip it.

macro(tsm_add_tx81_crt crt_source_dir)
  option(TSM_BUILD_TX81_CRT "Build the vendored TX81 CRT (libvr.a)" ON)
  if(NOT TSM_BUILD_TX81_CRT)
    message(STATUS "TX81 CRT: disabled (TSM_BUILD_TX81_CRT=OFF)")
    return()
  endif()

  if(NOT TX8_DEPS_ROOT AND DEFINED ENV{TX8_DEPS_ROOT})
    set(TX8_DEPS_ROOT "$ENV{TX8_DEPS_ROOT}")
  endif()
  if(NOT TX8_DEPS_ROOT)
    message(FATAL_ERROR
      "TX81 CRT: set TX8_DEPS_ROOT or configure with -DTSM_BUILD_TX81_CRT=OFF")
  endif()

  # The Xuantie GCC SDK ships inside TX8_DEPS_ROOT. Pick the newest SDK
  # directory below it that provides the cross compiler.
  file(GLOB_RECURSE _xuantie_candidates LIST_DIRECTORIES true
    "${TX8_DEPS_ROOT}/Xuantie-900-gcc-elf-newlib-*")
  list(SORT _xuantie_candidates)
  set(XUANTIE_DIR "")
  foreach(_candidate IN LISTS _xuantie_candidates)
    if(EXISTS "${_candidate}/bin/riscv64-unknown-elf-gcc")
      set(XUANTIE_DIR "${_candidate}")
    endif()
  endforeach()
  if(NOT XUANTIE_DIR)
    message(FATAL_ERROR
      "TX81 CRT: Xuantie GCC not found under ${TX8_DEPS_ROOT}; "
      "configure with -DTSM_BUILD_TX81_CRT=OFF to skip the CRT")
  endif()

  if(NOT LLVM_SYSPATH AND DEFINED ENV{LLVM_SYSPATH})
    set(LLVM_SYSPATH "$ENV{LLVM_SYSPATH}")
  endif()
  if(NOT LLVM_SYSPATH)
    # Only consulted by the CRT project in simulator mode.
    set(LLVM_SYSPATH "${XUANTIE_DIR}")
  endif()

  message(STATUS "TX81 CRT: ${crt_source_dir} (Xuantie: ${XUANTIE_DIR})")
  add_subdirectory("${crt_source_dir}" crt)
endmacro()
