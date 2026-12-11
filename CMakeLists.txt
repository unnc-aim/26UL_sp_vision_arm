cmake_minimum_required(VERSION 3.16.3)

project(sp_vision)
list(INSERT CMAKE_PREFIX_PATH 0 "/opt/ros/jazzy")   # 设置路径，让环境中可以找到ros包
set(fastcdr_DIR "/opt/ros/jazzy/lib/cmake/fastcdr/" CACHE PATH "fastcdr cmake path")    # 规定fast cdr的位置

include(GNUInstallDirs)     # 使Cmake自定义一套标准路径变量

# 默认开启优化
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
message(STATUS "--------------------CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}--------------------")

# 针对 RK3588 (Cortex-A76/A55 ARM64) 的优化指令，如果之后换了别的设备，请进行更换
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_compile_options(-O3 -mcpu=cortex-a76)
endif()

# 在当前环境变量中搜寻所有的依赖
find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(fastcdr REQUIRED)

# RKNN NPU Runtime (required on RK3588) 由于这类库安装的时候并不自带.cmake文件
# 所以无法通过find_package直接找到，需要用以下方式去寻找
find_path(RKNN_INCLUDE_DIR rknn_api.h
    HINTS "${PROJECT_SOURCE_DIR}/third_party/rknn/include" /usr/local/include /usr/include
    REQUIRED)
find_library(RKNN_RT_LIB NAMES rknnrt
    HINTS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu
    REQUIRED)
message(STATUS "RKNN NPU Runtime: include=${RKNN_INCLUDE_DIR}, lib=${RKNN_RT_LIB}")

# RGA 2D 硬件加速器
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

# 设置sp_vision
set(SP_VISION_INFER_LIBS ${RKNN_RT_LIB})
if(SP_VISION_HAS_RGA)
    list(APPEND SP_VISION_INFER_LIBS ${RGA_LIB})
endif()

include_directories(${EIGEN3_INCLUDE_DIR})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${RKNN_INCLUDE_DIR})
include_directories(${PROJECT_SOURCE_DIR})

# 建立软链接，同时确保旧文件被删除，不会出现逻辑错误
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

# 分成四个部分分别用内部CMakeList进行编译，并提供给后面的编译当作依赖
add_subdirectory(tools)
add_subdirectory(io)
add_subdirectory(tasks/auto_aim)
add_subdirectory(tasks/omniperception)

# 相机和离线测试的部分
add_executable(camera_test tests/camera_test.cpp)
target_link_libraries(camera_test ${OpenCV_LIBS} fmt::fmt yaml-cpp io tools)

# 自瞄算法的部分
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

# 离线测试识别效果的部分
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

# 测试 NPU 的运行情况（firefly的RK3588上）
add_executable(rknn_bench_test tests/rknn_bench_test.cpp)
target_link_libraries(rknn_bench_test ${RKNN_RT_LIB} pthread)

# Infantry (Standard) & UAV targets (no ROS2 dependency required)
add_executable(standard src/standard.cpp)
target_link_libraries(standard
    ${OpenCV_LIBS}
    fmt::fmt
    yaml-cpp
    auto_aim
    tools
    io
    ${SP_VISION_INFER_LIBS}
)

add_executable(uav src/uav.cpp)
target_link_libraries(uav
    ${OpenCV_LIBS}
    fmt::fmt
    yaml-cpp
    auto_aim
    tools
    io
    ${SP_VISION_INFER_LIBS}
)

# 构建sentry用于自瞄的可执行文件，只有当所有依赖都满足的时候才会编译成功
# 否则一定情况下会跳过编译（至于什么是一定情况，看看代码就知道了）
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

# 用于系统级安装
install(TARGETS camera_test standard uav RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(TARGET sentry)
    install(TARGETS sentry RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY configs assets DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME})
