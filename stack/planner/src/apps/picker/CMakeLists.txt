add_executable(picker main.cpp hmi_bridge.cpp watch.cpp)
target_link_libraries(picker PRIVATE vision::task vision::pipeline vision::detector vision::control_config vision::hmi
                      opencv_imgcodecs opencv_imgproc)
install(TARGETS picker RUNTIME DESTINATION bin)
