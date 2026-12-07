cmake_minimum_required(VERSION 3.16)
project(vision VERSION 0.4.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- 功能开关 ----
option(VISION_WITH_ARAVIS "Aravis 相机后端: 开源, 支持所有 USB3 Vision / GigE Vision 工业相机" ON)
option(VISION_WITH_REALSENSE "RealSense 相机后端 (D400 系列深度相机, 需要 librealsense2)" ON)
option(VISION_WITH_CUDA "CUDA 加速 (Jetson 统一内存零拷贝 + NPP GPU 去马赛克)" ON)

add_compile_options(-Wall -Wextra -Wpedantic)
enable_testing()

# 视觉部分要 OpenCV。没有 OpenCV 时 (例如在电脑上本地编译) 只编译不依赖它的 control 模块和它的测试,
# 这样控制部分在电脑上几秒钟就能编译 + 测试完: cmake --preset host && cmake --build --preset host && ctest --preset host
find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs highgui calib3d)
if(OpenCV_FOUND)
  set(VISION_BUILD_VISION ON)
else()
  set(VISION_BUILD_VISION OFF)
  message(WARNING "没找到 OpenCV: 只编译 control 模块和它的测试 (视觉部分要交叉编译到 Jetson: cmake --preset jetson)")
endif()

if(VISION_BUILD_VISION AND VISION_WITH_CUDA)
  include(cmake/cuda.cmake)
  if(NOT VISION_CUDA_FOUND)
    message(WARNING "没找到 CUDA, 关闭 CUDA 加速 (只用 CPU)")
    set(VISION_WITH_CUDA OFF)
  endif()
endif()

# ---- 模块 (每个模块一个静态库, 依赖只朝一个方向) ----
#   core      基础设施: 帧结构 / 内存池 / 日志 / 配置
#   camera    相机接口 + 后端 (只出原始数据, 零拷贝)
#   gpu       CUDA 基础设施 (统一内存分配器、stream、错误检查), 需要 CUDA
#   imgproc   原始数据 -> BGR/Mono (CPU 或 GPU), 深度图对齐到彩色图
#   pipeline  采集线程: 相机 -> 转换 -> 最新帧邮箱
#   detector  积木识别: 一帧彩色 + 深度 -> 积木的类别和相机坐标
#   control   下位机 (龙门夹爪) 控制: 串口协议 + 动作接口。不依赖上面任何一个, 视觉也不依赖它
#   motion    轨迹 MPC: 最短时间、避障、滚动优化 (自己写的 Riccati 内点法); 单片机跟踪的仿真。不依赖 OpenCV
#   drive     执行层: motion 规划的轨迹 -> control 的 Gantry (TRJ 轨迹流), 按时间发点、走着换目标、记 Z 齿条贴哪面
#   task      把视觉和控制接起来: 手眼标定、"看一眼桌面"、分拣流程 (只有这一层同时认识两边)
#   hmi       屏幕界面的基础: 状态板 (任务程序写、界面读的共享内存)、软件画布、预先渲染的字体、X11 窗口。不依赖 OpenCV
add_subdirectory(modules/control)
add_subdirectory(modules/motion)
add_subdirectory(modules/drive)
add_subdirectory(modules/hmi)
# 屏幕界面 (Jetson 的 7 寸屏, 开机自启动): 不依赖 OpenCV, 电脑上也编译
add_subdirectory(apps/hmi)
if(VISION_BUILD_VISION)
  find_package(PkgConfig REQUIRED)
  add_subdirectory(modules/core)
  add_subdirectory(modules/camera)
  if(VISION_WITH_CUDA)
    add_subdirectory(modules/gpu)
    add_subdirectory(modules/gpu_fit)
  endif()
  add_subdirectory(modules/imgproc)
  add_subdirectory(modules/pipeline)
  add_subdirectory(modules/detector)
  add_subdirectory(modules/task)

  # ---- 可执行程序 ----
  add_subdirectory(apps/grab_one)
  add_subdirectory(apps/bench_camera)
  add_subdirectory(apps/preview)
  add_subdirectory(apps/rgbd_view)
  add_subdirectory(apps/gantry_ctl)
  add_subdirectory(apps/grasp_plan)
  add_subdirectory(apps/picker)
  add_subdirectory(apps/place_calib)
  add_subdirectory(apps/blocks_view)
endif()

# ---- 测试 ----
add_subdirectory(tests)

# 安装布局 (tools/deploy.sh 把它原样同步到 Jetson 的 ~/vision):
#   bin/     可执行程序 + 测试 + profile_threads.sh
#   config/  配置文件
#   setup/   Jetson 系统设置脚本 (jetson/ 下除了刷机脚本以外的), 用 tools/jetson_setup.sh 运行
#   handeye/ 手眼标定脚本 (在 Jetson 上运行, 见 docs/hand_eye.md)
install(DIRECTORY config/ DESTINATION config)
install(DIRECTORY jetson/ DESTINATION setup USE_SOURCE_PERMISSIONS
        PATTERN "flash_*" EXCLUDE
        PATTERN "README.md" EXCLUDE)
install(PROGRAMS tools/profile_threads.sh DESTINATION bin)
install(DIRECTORY tools/handeye/ DESTINATION handeye USE_SOURCE_PERMISSIONS)
