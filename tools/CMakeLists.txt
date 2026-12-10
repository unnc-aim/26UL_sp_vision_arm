cmake_minimum_required(VERSION 3.16)

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)

add_library(tools STATIC
    exiter.cpp
    extended_kalman_filter.cpp
    ransac_sine_fitter.cpp
    img_tools.cpp
    math_tools.cpp
    plotter.cpp
    trajectory.cpp
    recorder.cpp
    logger.cpp
    profile_log.cpp
    pid.cpp
    crc.cpp
    rga_preprocessor.cpp
)

if(SP_VISION_HAS_RGA)
    target_compile_definitions(tools PUBLIC SP_VISION_USE_RGA)
    target_include_directories(tools PUBLIC ${RGA_INCLUDE_DIR})
    target_link_libraries(tools ${OpenCV_LIBS} fmt::fmt ${RGA_LIB})
else()
    target_link_libraries(tools ${OpenCV_LIBS} fmt::fmt)
endif()
