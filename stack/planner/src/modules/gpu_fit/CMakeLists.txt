# gpu_fit: Jetson Orin (sm_87) 原生 CUDA 共享库 libvision_gpu_fit.so
#   - 阶段 1: 批处理双视角 3D 立体 LM 拟合 + 3D 可见内部折面棱线打分
#   - 阶段 2: to_gantry/rise/ok、阴影无关前景差分、RampDropVerifier、BGR2Lab、ROI GMM、并行凸性拆块
# 纯 C ABI 接口，同时支持 Python (ctypes) 和 C++ 直调，零 OpenCV / PyTorch 外部依赖。

add_library(vision_gpu_fit SHARED src/side_split.cpp src/solid_rays.cpp)
add_library(vision::gpu_fit ALIAS vision_gpu_fit)

vision_cuda_sources(vision_gpu_fit
  src/solid_lm.cu
  src/scene_ops.cu
)

target_include_directories(vision_gpu_fit PUBLIC include PRIVATE src)
target_link_libraries(vision_gpu_fit PRIVATE cuda::cudart)
target_link_options(vision_gpu_fit PRIVATE -Wl,--allow-shlib-undefined)
set_target_properties(vision_gpu_fit PROPERTIES
  BUILD_RPATH "/usr/local/cuda/lib64"
  INSTALL_RPATH "/usr/local/cuda/lib64"
)

install(TARGETS vision_gpu_fit LIBRARY DESTINATION lib)
