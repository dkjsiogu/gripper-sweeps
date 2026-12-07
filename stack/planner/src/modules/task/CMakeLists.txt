# task: 把视觉和控制接起来。视觉和控制互不依赖, 只有这一层同时认识两边。
#   hand_eye   手眼标定: 相机坐标 (mm) -> 龙门坐标 (mm)
#   eye        "看一眼桌面" 的接口: 真相机 (采集 + 识别 + 手眼标定) / 模拟 (读模拟下位机的桌面)
#   sorter     分拣流程: 让开相机 -> 看 -> 抓 -> 放, 直到桌上没有要抓的积木
#   identity   积木身份 (分拣前 tools/identity_plan.py 认好的分组) -> 按位置对上看到的积木
add_library(vision_task
  src/hand_eye.cpp
  src/camera_eye.cpp
  src/sim_eye.cpp
  src/wrist_eye.cpp
  src/plan.cpp
  src/reach.cpp
  src/sorter.cpp
  src/identity.cpp
)
add_library(vision::task ALIAS vision_task)

target_include_directories(vision_task PUBLIC include)
target_link_libraries(vision_task
  PUBLIC  vision::control vision::core vision::motion vision::imgproc
  PRIVATE vision::drive vision::pipeline vision::detector opencv_calib3d opencv_imgproc opencv_imgcodecs
)
