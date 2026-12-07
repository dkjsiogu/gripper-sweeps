add_executable(blocks_view main.cpp)
target_link_libraries(blocks_view PRIVATE vision::detector vision::pipeline opencv_imgproc opencv_imgcodecs opencv_highgui)
install(TARGETS blocks_view RUNTIME DESTINATION bin)
