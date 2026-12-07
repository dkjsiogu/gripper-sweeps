add_executable(grab_one main.cpp)
target_link_libraries(grab_one PRIVATE vision::pipeline opencv_imgcodecs opencv_imgproc)
install(TARGETS grab_one RUNTIME DESTINATION bin)
