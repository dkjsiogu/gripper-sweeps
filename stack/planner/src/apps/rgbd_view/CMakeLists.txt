add_executable(rgbd_view main.cpp)
target_link_libraries(rgbd_view PRIVATE vision::pipeline opencv_imgproc opencv_imgcodecs opencv_highgui)
install(TARGETS rgbd_view RUNTIME DESTINATION bin)
