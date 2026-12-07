# grasp_plan: 夹爪抓取规划 (tools/grab_run.py 用), 不碰下位机和相机
add_executable(grasp_plan main.cpp)
target_link_libraries(grasp_plan PRIVATE vision::task vision::control_config opencv_core)
install(TARGETS grasp_plan RUNTIME DESTINATION bin)
