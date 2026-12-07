add_executable(preview main.cpp)
target_link_libraries(preview PRIVATE vision::pipeline opencv_imgproc opencv_imgcodecs opencv_highgui)
install(TARGETS preview RUNTIME DESTINATION bin)
