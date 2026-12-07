# core: 所有模块共用的基础设施, 不依赖任何相机、GPU 或算法
#   frame.hpp         RawImage (相机原始数据, 零拷贝) / Frame (转换好的图像)
#   pixel_format.hpp  GenICam 像素格式编码
#   memory.hpp        内存分配器接口 + 缓冲池
#   latest_slot.hpp   "只保留最新一帧" 的线程间邮箱
#   frame_io.hpp      一帧存成文件 / 读回来 (离线调试、测试)
#   logger.hpp / config.hpp
add_library(vision_core
  src/logger.cpp
  src/config.cpp
  src/memory.cpp
  src/pixel_format.cpp
  src/frame_io.cpp
)
add_library(vision::core ALIAS vision_core)

target_include_directories(vision_core PUBLIC include)
target_link_libraries(vision_core PUBLIC opencv_core PRIVATE opencv_imgcodecs)
