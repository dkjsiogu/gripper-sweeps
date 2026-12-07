# CUDA (Jetson 上的 CUDA 12.6)。电脑上不需要装 CUDA:
#   - 头文件和运行库 (cudart、NPP 图像库) 来自 Jetson 的 sysroot (tools/sync_sysroot.sh)
#   - 自己写的 GPU 内核 (.cu) 由 clang 直接编译: 主机部分编成 aarch64; GPU 部分编成 PTX, 再用 NVIDIA 的 ptxas
#     编成 Orin (sm_87) 的机器码, 打包进程序。ptxas 是 x86_64 版本, 由 tools/get_cuda_tools.sh 下载,
#     版本和 Jetson 上的 CUDA 完全一致
#
# 找到后: VISION_CUDA_FOUND = TRUE, 提供目标 cuda::cudart、cuda::npp, 以及函数
#   vision_cuda_sources(<目标> <.cu 文件>...)   把 .cu 文件加进目标, 用 clang 按 CUDA 编译

set(VISION_CUDA_ARCH 87 CACHE STRING "GPU 架构 (Orin = 87)")
if(CMAKE_CROSSCOMPILING)
  set(_cuda_tools_default "$ENV{HOME}/nvidia/cuda-tools-12.6")
  if(DEFINED ENV{CUDA_TOOLS})
    set(_cuda_tools_default "$ENV{CUDA_TOOLS}")
  endif()
else()
  set(_cuda_tools_default /usr/local/cuda)
endif()
set(VISION_CUDA_TOOLS "${_cuda_tools_default}" CACHE PATH
    "clang 编译 .cu 用的 CUDA 目录 (要有 bin/ptxas、nvvm/libdevice、include; 交叉编译时由 tools/get_cuda_tools.sh 生成)")

set(_cuda_roots /usr/local/cuda/targets/aarch64-linux /usr/local/cuda)

find_path(VISION_CUDA_INCLUDE_DIR cuda_runtime_api.h
  PATHS ${_cuda_roots} PATH_SUFFIXES include NO_DEFAULT_PATH)
find_library(VISION_CUDART_LIBRARY cudart
  PATHS ${_cuda_roots} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)

set(_npp_components nppc nppicc nppidei)
set(_npp_libraries "")
set(_npp_ok TRUE)
foreach(_c IN LISTS _npp_components)
  find_library(VISION_${_c}_LIBRARY ${_c} PATHS ${_cuda_roots} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
  if(VISION_${_c}_LIBRARY)
    list(APPEND _npp_libraries ${VISION_${_c}_LIBRARY})
  else()
    set(_npp_ok FALSE)
  endif()
endforeach()

if(VISION_CUDA_INCLUDE_DIR AND VISION_CUDART_LIBRARY AND _npp_ok)
  set(VISION_CUDA_FOUND TRUE)
  if(NOT EXISTS "${VISION_CUDA_TOOLS}/bin/ptxas" OR NOT EXISTS "${VISION_CUDA_TOOLS}/nvvm/libdevice")
    message(FATAL_ERROR "找不到编译 GPU 内核用的 CUDA 工具 (${VISION_CUDA_TOOLS}/bin/ptxas)。\n"
                        "先运行一次 tools/get_cuda_tools.sh; 或者加 -DVISION_WITH_CUDA=OFF 只用 CPU")
  endif()
  if(NOT TARGET cuda::cudart)
    add_library(cuda::cudart SHARED IMPORTED)
    set_target_properties(cuda::cudart PROPERTIES
      IMPORTED_LOCATION "${VISION_CUDART_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${VISION_CUDA_INCLUDE_DIR}")
    add_library(cuda::npp INTERFACE IMPORTED)
    set_target_properties(cuda::npp PROPERTIES
      INTERFACE_LINK_LIBRARIES "${_npp_libraries};cuda::cudart")
  endif()
  message(STATUS "CUDA: ${VISION_CUDA_INCLUDE_DIR}, GPU 内核编译成 sm_${VISION_CUDA_ARCH} (工具: ${VISION_CUDA_TOOLS})")
else()
  set(VISION_CUDA_FOUND FALSE)
endif()

# .cu 文件交给 clang 按 CUDA 编译 (-x cuda)。CMake 自带的 CUDA 语言支持要求找到完整的 CUDA 工具链,
# 交叉编译时很难满足, 所以这里把 .cu 当 C++ 文件, 只多加几个 clang 选项。
function(vision_cuda_sources target)
  target_sources(${target} PRIVATE ${ARGN})
  set_source_files_properties(${ARGN} PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;cuda;--cuda-path=${VISION_CUDA_TOOLS};--cuda-gpu-arch=sm_${VISION_CUDA_ARCH};-Wno-unknown-cuda-version")
endfunction()
