# camera: 相机抽象接口 ICamera + 各厂商后端。只负责把原始数据 (RawImage) 零拷贝地交出来,
# 格式转换在 imgproc 模块里做。上层只 #include "vision/camera/camera.hpp"。
add_library(vision_camera
  src/camera.cpp          # 配置读取 + 工厂 (按 backend 名字创建相机)
)
add_library(vision::camera ALIAS vision_camera)

target_include_directories(vision_camera PUBLIC include PRIVATE src)
target_link_libraries(vision_camera PUBLIC vision::core)

# ---- 后端: Aravis (开源 GenICam 库, 支持 USB3 Vision / GigE Vision) ----
if(VISION_WITH_ARAVIS)
  pkg_check_modules(ARAVIS REQUIRED IMPORTED_TARGET aravis-0.8)
  target_sources(vision_camera PRIVATE src/aravis_camera.cpp)
  target_link_libraries(vision_camera PRIVATE PkgConfig::ARAVIS)
  target_compile_definitions(vision_camera PRIVATE VISION_HAS_ARAVIS=1)
endif()

# ---- 后端: RealSense (Intel / RealSense 深度相机, 彩色 + 深度) ----
# librealsense 在电脑上交叉编译后装进 sysroot 和 Jetson 的 /usr/local, 见 tools/build_librealsense.sh
if(VISION_WITH_REALSENSE)
  find_package(realsense2 CONFIG QUIET)
  if(realsense2_FOUND)
    target_sources(vision_camera PRIVATE src/realsense_camera.cpp)
    target_link_libraries(vision_camera PRIVATE realsense2::realsense2)
    target_compile_definitions(vision_camera PRIVATE VISION_HAS_REALSENSE=1)
    message(STATUS "RealSense 后端: librealsense ${realsense2_VERSION}")
  else()
    message(WARNING "没找到 librealsense, 不编译 RealSense 后端 (先运行 tools/build_librealsense.sh)")
  endif()
endif()

# 以后加海康 MVS 后端的写法 (示例):
#   option(VISION_WITH_MVS ...) ; target_sources(... src/mvs_camera.cpp) ;
#   target_link_libraries(... MvCameraControl) ; target_compile_definitions(... VISION_HAS_MVS=1)
