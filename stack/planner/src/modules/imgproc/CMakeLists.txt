# imgproc: 相机原始数据 -> Frame (BGR8 / Mono8, 以及对齐好的深度图)
#   cpu:  OpenCV cvtColor
#   cuda: NPP 在 GPU 上去马赛克 + 自己写的 CUDA 内核 (YUYV->BGR, 深度对齐; cuda_kernels.cu),
#         读写的都是统一内存 (CPU/GPU 共用, 不拷贝)
#   depth_align: 深度图对齐到彩色图 (RGB-D 相机), cpu / cuda 两种实现
#   color_gains: 软件白平衡 (每个通道乘固定增益), 补相机色温调不掉的偏绿 / 偏品红
add_library(vision_imgproc
  src/color_gains.cpp
  src/converter.cpp
  src/cpu_converter.cpp
  src/depth_align.cpp
)
add_library(vision::imgproc ALIAS vision_imgproc)

target_include_directories(vision_imgproc PUBLIC include PRIVATE src)
target_link_libraries(vision_imgproc
  PUBLIC  vision::core
  PRIVATE opencv_imgproc opencv_calib3d
)

if(VISION_WITH_CUDA)
  target_sources(vision_imgproc PRIVATE
    src/cuda_converter.cpp
    src/cuda_depth_align.cpp
  )
  vision_cuda_sources(vision_imgproc src/cuda_kernels.cu)   # GPU 内核 (YUYV->BGR, 深度对齐)
  target_link_libraries(vision_imgproc PRIVATE vision::gpu cuda::npp)
  target_compile_definitions(vision_imgproc PRIVATE VISION_HAS_CUDA=1)
endif()
