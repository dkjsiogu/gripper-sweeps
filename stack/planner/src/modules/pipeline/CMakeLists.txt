# pipeline: 采集流水线 —— 独立线程 "相机 -> 格式转换 -> 最新帧邮箱",
# 处理端 (检测/跟踪) 在自己的线程里取最新帧, 两边互不阻塞。
add_library(vision_pipeline
  src/capture_pipeline.cpp
)
add_library(vision::pipeline ALIAS vision_pipeline)

find_package(Threads REQUIRED)
target_include_directories(vision_pipeline PUBLIC include)
target_link_libraries(vision_pipeline
  PUBLIC  vision::core vision::camera vision::imgproc
  PRIVATE Threads::Threads
)
