add_executable(place_calib main.cpp)
target_link_libraries(place_calib PRIVATE vision::task vision::pipeline vision::detector vision::control_config)
install(TARGETS place_calib RUNTIME DESTINATION bin)
