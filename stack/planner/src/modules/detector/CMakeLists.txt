# detector: 积木识别 (视觉侧)。输入一帧彩色 + 对齐的深度, 输出每块积木的类别、在相机坐标系里的位置和顶面形状。
# 只依赖 core 和 OpenCV, 不知道龙门的存在; 换算到龙门坐标是 task 模块 (手眼标定) 的事。算法见 docs/detector.md
#   detector.hpp        IDetector / Block / Features, make_detector()
#   block_detector.hpp  积木识别器 (深度 + 颜色 + 几何, 示教式分类)
#   table.hpp           桌面平面和桌面坐标系
add_library(vision_detector
  src/detector.cpp
  src/block_detector.cpp
  src/shape_classifier.cpp
  src/table.cpp
  src/scene.cpp
  src/tray.cpp
  src/regions.cpp
  src/footprint.cpp
  src/separate.cpp
  src/classify.cpp
)
add_library(vision::detector ALIAS vision_detector)

find_path(VISION_TRT_INCLUDE_DIR NvInferRuntime.h
  PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/include)
if(VISION_TRT_INCLUDE_DIR AND VISION_CUDA_INCLUDE_DIR)
  target_include_directories(vision_detector SYSTEM PRIVATE "${VISION_TRT_INCLUDE_DIR}" "${VISION_CUDA_INCLUDE_DIR}")
  target_compile_definitions(vision_detector PRIVATE VISION_HAS_TRT_HEADERS)
  message(STATUS "detector: 已找到 TensorRT 头文件 (${VISION_TRT_INCLUDE_DIR}), 启用运行时 dlopen FP16 推理")
endif()

target_include_directories(vision_detector PUBLIC include PRIVATE src)
target_link_libraries(vision_detector
  PUBLIC  vision::core
  PRIVATE opencv_imgproc opencv_imgcodecs opencv_calib3d ${CMAKE_DL_LIBS}
)

if(VISION_WITH_CUDA)
  vision_cuda_sources(vision_detector src/detector_cuda.cu)
  target_link_libraries(vision_detector PRIVATE vision::gpu)
  target_compile_definitions(vision_detector PRIVATE VISION_HAS_CUDA=1)
endif()
