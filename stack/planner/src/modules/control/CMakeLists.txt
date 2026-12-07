# control: 下位机 (分拣装置的龙门 + 夹爪 + 储物盒) 控制。不依赖 OpenCV / 相机 / CUDA; 视觉那边只通过 Gantry 的动作接口用它。
#   protocol     和下位机的文本行协议 (sorter_comm.c 那一套): 一行文字 <-> 结构体
#   transport    字节通道: 串口 / 内存里的模拟链路
#   gantry       动作接口: 标定 / 移动 / 夹 / 松 / 储物盒 / 急停 / 查状态
#   skills       组合动作: 平移 / 抓取 / 放下
#   sim          模拟下位机 (没有硬件时测试用)
find_package(Threads REQUIRED)

add_library(vision_control
  src/protocol.cpp
  src/serial.cpp
  src/loopback.cpp
  src/gantry.cpp
  src/skills.cpp
  src/sim.cpp
)
add_library(vision::control ALIAS vision_control)
target_include_directories(vision_control PUBLIC include)
target_link_libraries(vision_control PUBLIC Threads::Threads)

# 读 config/gantry.yaml 用的 (vision/control/config.hpp, 要 vision::core 的 YAML 工具, 所以要有 OpenCV)
if(VISION_BUILD_VISION)
  add_library(vision_control_config INTERFACE)
  add_library(vision::control_config ALIAS vision_control_config)
  target_link_libraries(vision_control_config INTERFACE vision::control vision::core)
endif()
