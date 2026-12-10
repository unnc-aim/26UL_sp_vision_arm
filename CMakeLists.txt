cmake_minimum_required(VERSION 3.16.3)

project(sp_vision)
list(INSERT CMAKE_PREFIX_PATH 0 "/opt/ros/jazzy")
set(fastcdr_DIR "/opt/ros/jazzy/lib/cmake/fastcdr/" CACHE PATH "fastcdr cmake path")

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
message(STATUS "--------------------CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}--------------------")

# RK3588 (Cortex-A76/A55 ARM64) optimization
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_compile_options(-O3 -mcpu=cortex-a76)
endif()

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(fastcdr REQUIRED)

# RKNN NPU Runtime (required on RK3588)
find_path(RKNN_INCLUDE_DIR rknn_api.h
    HINTS "${PROJECT_SOURCE_DIR}/third_party/rknn/include" /usr/local/include /usr/include
    REQUIRED)
find_library(RKNN_RT_LIB NAMES rknnrt
    HINTS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu
    REQUIRED)
message(STATUS "RKNN NPU Runtime: include=${RKNN_INCLUDE_DIR}, lib=${RKNN_RT_LIB}")

# RGA 2D Hardware Accelerator (optional, enabled automatically when present)
find_path(RGA_INCLUDE_DIR rga/im2d.h HINTS /usr/include /usr/local/include)
find_library(RGA_LIB NAMES rga HINTS /usr/lib/aarch64-linux-gnu /usr/lib /usr/local/lib)
set(SP_VISION_HAS_RGA OFF)
if(RGA_INCLUDE_DIR AND RGA_LIB)
    set(SP_VISION_HAS_RGA ON)
    add_compile_definitions(SP_VISION_USE_RGA)
    include_directories(${RGA_INCLUDE_DIR})
    message(STATUS "RGA 2D Accelerator ENABLED: include=${RGA_INCLUDE_DIR}, lib=${RGA_LIB}")
else()
    message(WARNING "librga not found; preprocessing will use OpenCV CPU fallback.")
endif()

set(SP_VISION_INFER_LIBS ${RKNN_RT_LIB})
if(SP_VISION_HAS_RGA)
    list(APPEND SP_VISION_INFER_LIBS ${RGA_LIB})
endif()

include_directories(${EIGEN3_INCLUDE_DIR})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${RKNN_INCLUDE_DIR})
include_directories(${PROJECT_SOURCE_DIR})

# Keep runtime resources available from build directory.
if(EXISTS ${CMAKE_BINARY_DIR}/configs AND NOT IS_SYMLINK ${CMAKE_BINARY_DIR}/configs)
    file(REMOVE_RECURSE ${CMAKE_BINARY_DIR}/configs)
endif()
if(EXISTS ${CMAKE_BINARY_DIR}/assets AND NOT IS_SYMLINK ${CMAKE_BINARY_DIR}/assets)
    file(REMOVE_RECURSE ${CMAKE_BINARY_DIR}/assets)
endif()
if(NOT EXISTS ${CMAKE_BINARY_DIR}/configs)
    file(CREATE_LINK ${PROJECT_SOURCE_DIR}/configs ${CMAKE_BINARY_DIR}/configs SYMBOLIC)
endif()
if(NOT EXISTS ${CMAKE_BINARY_DIR}/assets)
    file(CREATE_LINK ${PROJECT_SOURCE_DIR}/assets ${CMAKE_BINARY_DIR}/assets SYMBOLIC)
endif()

add_subdirectory(tools)
add_subdirectory(io)
add_subdirectory(tasks/auto_aim)
add_subdirectory(tasks/omniperception)

# Camera & offline test tools
add_executable(camera_test tests/camera_test.cpp)
target_link_libraries(camera_test ${OpenCV_LIBS} fmt::fmt yaml-cpp io tools)

add_executable(auto_aim_test tests/auto_aim_test.cpp)
target_link_libraries(auto_aim_test
    ${OpenCV_LIBS}
    fmt::fmt
    yaml-cpp
    auto_aim
    omniperception
    tools
    io
    ${SP_VISION_INFER_LIBS}
)

add_executable(detector_video_test tests/detector_video_test.cpp)
target_link_libraries(detector_video_test
    ${OpenCV_LIBS}
    fmt::fmt
    yaml-cpp
    auto_aim
    tools
    io
    ${SP_VISION_INFER_LIBS}
)

add_executable(rknn_bench_test tests/rknn_bench_test.cpp)
target_link_libraries(rknn_bench_test ${RKNN_RT_LIB} pthread)

# ROS 2 Sentry target
find_package(ament_cmake QUIET)
find_package(rclcpp QUIET)
find_package(std_msgs QUIET)
find_package(sensor_msgs QUIET)
find_package(rosidl_typesupport_cpp QUIET)
find_package(sp_msgs QUIET)
if(ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND sensor_msgs_FOUND AND rosidl_typesupport_cpp_FOUND AND sp_msgs_FOUND)
    add_executable(sentry src/sentry.cpp)
    target_link_libraries(sentry
        ${OpenCV_LIBS}
        fmt::fmt
        yaml-cpp
        auto_aim
        omniperception
        tools
        io
        ${SP_VISION_INFER_LIBS}
        rclcpp::rclcpp
    )
else()
    message(STATUS "ROS2 environment not found, skipping sentry target.")
    foreach(pkg ament_cmake rclcpp std_msgs sensor_msgs rosidl_typesupport_cpp sp_msgs)
        if(${pkg}_FOUND)
            message(STATUS "  ROS2 found: ${pkg}")
        else()
            message(STATUS "  ROS2 missing: ${pkg}")
        endif()
    endforeach()
endif()

install(TARGETS camera_test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(TARGET sentry)
    install(TARGETS sentry RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY configs assets DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME})
