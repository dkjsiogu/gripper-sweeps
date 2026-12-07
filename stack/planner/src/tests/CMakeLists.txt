# 测试程序。都不需要相机和下位机。
#   电脑上 (只有 control 的测试): ctest --preset host
#   全部 (在 Jetson 上跑):        tools/run_tests.sh
# 交叉编译出来的测试安装到 bin/, 部署后在 Jetson 上运行。

function(vision_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
  install(TARGETS ${name} RUNTIME DESTINATION bin)
endfunction()

# 控制模块: 文本协议、模拟下位机上的各个动作、同时动、急停、故障、卡住、死机、串口 (伪终端)、单片机复位后重连
vision_add_test(test_gantry vision::control)
# 轨迹 MPC: 最短时间规划不超限、不碰东西、边抬边走、走到一半换目标
vision_add_test(test_motion vision::motion)
# 执行层: 规划的轨迹在模拟下位机上走 (TRJ 轨迹流), 一个来回、换齿面的记忆、走着换目标、取消、卡住、上位机退出
vision_add_test(test_drive vision::drive)
# 屏幕界面: 字体、画布、PNG、状态板 (跨进程读写一致、程序崩溃、接管)、各个页面画得出来
vision_add_test(test_hmi vision_hmi_ui)
target_compile_definitions(test_hmi PRIVATE VISION_HMI_FONTS_BUILD="${VISION_HMI_FONTS}")
add_dependencies(test_hmi vision_hmi_fonts)
# 节拍对比 (不是测试, 打印一张表): 一段一段做 vs 轨迹 MPC, 一个积木一个来回; 再假设 Z 换成更快的限幅
add_executable(bench_motion bench_motion.cpp)
target_link_libraries(bench_motion PRIVATE vision::motion)
install(TARGETS bench_motion RUNTIME DESTINATION bin)
# 工具 (不是测试): 把几段典型移动写成上位机会发的 TRJ 行, 给固件仿真 control/gcc/simtest/sim.c 用
add_executable(export_trj export_trj.cpp)
target_link_libraries(export_trj PRIVATE vision::motion)

if(VISION_BUILD_VISION)
  # 格式转换 (合成图): YUYV/UYVY 和 OpenCV 逐位一致, CPU/CUDA 一致
  vision_add_test(test_convert vision::imgproc opencv_core opencv_imgproc)
  # 深度对齐 (合成数据): 理论值检查 + CPU/CUDA 一致 + 测速
  vision_add_test(test_depth_align vision::imgproc opencv_core)
  # 任务层 (模拟下位机): 手眼标定拟合、抓取计划 (Z 两种方向)、完整分拣到储物盒、标定偏了时的处理
  vision_add_test(test_task vision::task)
  # 积木识别 (光线追踪的合成场景): 桌面拟合、示教、识别类别和位置、遮挡、配置文件
  vision_add_test(test_detector vision::detector opencv_core opencv_imgproc)
  if(VISION_WITH_CUDA)
    # GPU 加速模块单元测试 (Stage 1 3D 拟合 + Stage 2 场景算子 + Stage 3 TensorRT 零拷贝)
    vision_add_test(test_gpu_fit vision::gpu_fit vision::detector opencv_core opencv_imgproc)
    set_target_properties(test_gpu_fit PROPERTIES
      BUILD_RPATH "$ORIGIN/../modules/gpu_fit:/usr/local/cuda/lib64"
      INSTALL_RPATH "$ORIGIN/../lib:/usr/local/cuda/lib64"
    )
  endif()
endif()
