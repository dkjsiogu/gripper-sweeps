add_executable(bench_camera main.cpp)
target_link_libraries(bench_camera PRIVATE vision::pipeline)
install(TARGETS bench_camera RUNTIME DESTINATION bin)
