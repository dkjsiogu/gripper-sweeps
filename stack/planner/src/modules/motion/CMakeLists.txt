# motion: 轨迹 MPC (最短时间, 避障, 滚动优化) 和单片机跟踪的仿真。不依赖 OpenCV / 相机 / control, 电脑上就能编译测试。
#   types      位姿、运动状态、约束、轨迹
#   scene      高度场、夹爪形状、沿路径的 "Z 最多能下到多少" 剖面
#   corridor   把一段移动允许的空间切成几个盒子 (走廊)
#   ocp_ipm    线性 MPC 的内点法 (Riccati 递推, 自己写的, 不依赖别的库)
#   planner    最短时间轨迹 (二分到达步数 + 改分配)
#   executor   滚动执行 (发轨迹点、换目标时接着规划) + 单片机跟踪仿真
add_library(vision_motion
  src/scene.cpp
  src/corridor.cpp
  src/ocp_ipm.cpp
  src/planner.cpp
  src/executor.cpp
)
add_library(vision::motion ALIAS vision_motion)
target_include_directories(vision_motion PUBLIC include)
