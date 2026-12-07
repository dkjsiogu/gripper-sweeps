# gpu: CUDA 基础设施 (统一内存分配器、stream、错误检查、设备信息)。
# 只在找到 CUDA 时编译; 其他模块通过 VISION_HAS_CUDA 判断能不能用。
add_library(vision_gpu
  src/cuda.cpp
)
add_library(vision::gpu ALIAS vision_gpu)

target_include_directories(vision_gpu PUBLIC include)
target_link_libraries(vision_gpu PUBLIC vision::core cuda::cudart)
