# drive: 执行层, 把 motion 规划的轨迹交给 control 的 Gantry 走 (TRJ 轨迹流)。motion 和 control 互不依赖, 只有这一层同时认识两边。
# 不依赖 OpenCV, 电脑上就能编译测试。
add_library(vision_drive
  src/motion_driver.cpp
)
add_library(vision::drive ALIAS vision_drive)
target_include_directories(vision_drive PUBLIC include)
target_link_libraries(vision_drive PUBLIC vision::motion vision::control)
