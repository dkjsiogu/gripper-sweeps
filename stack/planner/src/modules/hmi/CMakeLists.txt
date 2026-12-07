# hmi: 屏幕界面 (apps/hmi) 的基础, 不依赖 OpenCV, 电脑上就能编译、测试、截图。
#   board    状态板: 任务程序写、界面读的共享内存 (/dev/shm/vision_hmi)
#   canvas   软件画布 (抗锯齿的形状、贴图、写字)
#   font     预先渲染的字体 (tools/hmi/bake_fonts.py 生成 fonts.bin)
#   labels   自动分类的类别名 -> 中文名、色块颜色
#   slots    储物盒槽位表 (tools/slots.py 写的文本文件: 每个槽装的哪一类、几块)
#   records  分拣记录 (tools/records.py 写的: 每进盒一件的序号、名称、图片、总数)
#   png      画布存成 PNG (截图)
#   window   X11 全屏窗口 (vision_hmi_window, 有 X11 时才编译)
find_package(Threads REQUIRED)

add_library(vision_hmi
  src/board.cpp
  src/canvas.cpp
  src/font.cpp
  src/labels.cpp
  src/png.cpp
  src/records.cpp
  src/slots.cpp
)
add_library(vision::hmi ALIAS vision_hmi)
target_include_directories(vision_hmi PUBLIC include)
target_link_libraries(vision_hmi PUBLIC Threads::Threads)

find_package(X11 QUIET)
if(X11_FOUND)
  add_library(vision_hmi_window src/window_x11.cpp)
  add_library(vision::hmi_window ALIAS vision_hmi_window)
  target_link_libraries(vision_hmi_window PUBLIC vision::hmi X11::X11)
  set(VISION_HMI_WINDOW ON PARENT_SCOPE)
else()
  message(WARNING "没找到 X11: 界面程序只能截图 (hmi --snapshot), 不能显示")
  set(VISION_HMI_WINDOW OFF PARENT_SCOPE)
endif()

# 字体: 编译时在电脑上渲染 (要 python3-pil 和 fonts-noto-cjk), 装到 share/hmi/fonts.bin
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(fonts ${CMAKE_BINARY_DIR}/share/hmi/fonts.bin)
file(GLOB_RECURSE font_sources CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/modules/*.cpp ${PROJECT_SOURCE_DIR}/modules/*.hpp ${PROJECT_SOURCE_DIR}/apps/*.cpp
  ${PROJECT_SOURCE_DIR}/apps/*.hpp)
add_custom_command(
  OUTPUT ${fonts}
  COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/hmi/bake_fonts.py --src ${PROJECT_SOURCE_DIR} --out ${fonts}
  DEPENDS ${PROJECT_SOURCE_DIR}/tools/hmi/bake_fonts.py ${font_sources}
  COMMENT "界面字体 (fonts.bin)"
  VERBATIM)
add_custom_target(vision_hmi_fonts ALL DEPENDS ${fonts})
install(FILES ${fonts} DESTINATION share/hmi)
# 编译目录里直接运行 (还没 install) 时去哪找字体
set(VISION_HMI_FONTS ${fonts} PARENT_SCOPE)
