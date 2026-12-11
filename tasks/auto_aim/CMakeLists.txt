cmake_minimum_required(VERSION 3.16)

add_subdirectory(planner/tinympc)

add_library(auto_aim OBJECT
    armor.cpp
    classifier.cpp
    detector.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    yolo.cpp
    yolos/rknn_yolo.cpp
    multithread/commandgener.cpp
    multithread/mt_detector.cpp
    pipeline.cpp
    planner/planner.cpp
)

target_include_directories(auto_aim PUBLIC ${RKNN_INCLUDE_DIR})
target_link_libraries(auto_aim io tools tinympcstatic ${SP_VISION_INFER_LIBS})
