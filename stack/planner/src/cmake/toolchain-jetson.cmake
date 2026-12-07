# 交叉编译到 Jetson Orin (aarch64, Ubuntu 22.04 / JetPack 6)
#
# 用 clang + lld, 头文件和库 (包括 GCC 11 的 libstdc++) 全部来自从 Jetson 同步过来的 sysroot,
# 所以编出来的程序和在 Jetson 上本地编译的 ABI 完全一致, 不会出现 GLIBCXX 版本不对的问题。
# sysroot 用 tools/sync_sysroot.sh 生成。

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(_triple aarch64-linux-gnu)

if(DEFINED ENV{JETSON_SYSROOT})
  set(_sysroot "$ENV{JETSON_SYSROOT}")
else()
  set(_sysroot "$ENV{HOME}/nvidia/sysroot-jp621")
endif()
if(NOT EXISTS "${_sysroot}/usr/include")
  message(FATAL_ERROR "找不到 Jetson sysroot: ${_sysroot}\n请先运行 tools/sync_sysroot.sh")
endif()

set(CMAKE_SYSROOT "${_sysroot}")
set(CMAKE_LIBRARY_ARCHITECTURE ${_triple})

set(CMAKE_C_COMPILER clang)
set(CMAKE_C_COMPILER_TARGET ${_triple})
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CXX_COMPILER_TARGET ${_triple})

# Orin 的 CPU 是 Cortex-A78AE
set(CMAKE_C_FLAGS_INIT "-mcpu=cortex-a78")
set(CMAKE_CXX_FLAGS_INIT "-mcpu=cortex-a78")

# lld 链接; sysroot 里没同步的库 (CUDA/TensorRT 等) 只在运行时由 Jetson 提供, 链接时不检查
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld -Wl,--allow-shlib-undefined")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld")

# 只在 sysroot 里找库和头文件, 程序 (pkg-config 等) 用电脑本机的
set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# pkg-config 也只看 sysroot 里的 .pc 文件
set(ENV{PKG_CONFIG_SYSROOT_DIR} "${CMAKE_SYSROOT}")
set(ENV{PKG_CONFIG_LIBDIR}
    "${CMAKE_SYSROOT}/usr/lib/${_triple}/pkgconfig:${CMAKE_SYSROOT}/usr/share/pkgconfig:${CMAKE_SYSROOT}/usr/lib/pkgconfig")
unset(ENV{PKG_CONFIG_PATH})
