add_executable(gantry_ctl main.cpp)
target_link_libraries(gantry_ctl PRIVATE vision::control_config vision::drive)
install(TARGETS gantry_ctl RUNTIME DESTINATION bin)
