# 26UL_sp_vision_25_rosy（RK3588 原生移植版）

基于同济 SuperPower `sp_vision_25` 改造的 **RoboMaster 2026 哨兵 / 自瞄视觉系统（RK3588 ARM64 专属版）**。  
项目已彻底移除原 x86 OpenVINO 依赖，全面适配 **RKNN 3 核 NPU 并行推理 + RGA DMA-BUF 硬件预处理 + Cortex-A55 小核异步可视化 + ROS 2 Jazzy**，在接相机开启可视化调试状态下实测稳定 **110–150 FPS**。

---

## 一、目标硬件与板材说明（Firefly RK3588）

### 1.1 板卡硬件规格

| 组件 | 规格说明 | 项目中的用途与驱动状态 |
| :--- | :--- | :--- |
| **主控 SoC** | **Rockchip RK3588**（ARMv8.2-A `aarch64`） | 编译启用 `-O3 -mcpu=cortex-a76` 与 NEON/FP16/INT8 指令集 |
| **CPU（8 核大小核）** | 4× **Cortex-A76**（CPU 4–7）+ 4× **Cortex-A55**（CPU 0–3） | A76 大核负责采集、NPU 调度、PnP/EKF 与控制；A55 小核独占异步可视化线程 |
| **NPU（6 TOPS INT8）** | **3 核独立 NPU**（Core 0 / Core 1 / Core 2） | 内核驱动 `RKNPU v0.9.8`（`/dev/dri/renderD129`），运行时 `/usr/lib/librknnrt.so`（v2.3.2） |
| **RGA（2D 硬件加速）** | 多核 RGA2 / RGA3 图像加速单元 | 驱动 `v1.3.9`（`/dev/rga` + `/dev/dma_heap/system`），运行时 `librga v2.1.0` |
| **GPU** | ARM Mali-G610（Valhall） | 桌面/HDMI 渲染（`libmali-valhall-g610`） |
| **内存** | 16 GB LPDDR4X（可用约 15 GiB） | 充裕支持 3 路 DMA-BUF 与多核权重共享 |
| **操作系统与基础库** | Ubuntu 24.04.5 LTS（内核 `Linux 6.1.118 aarch64`） | ROS 2 Jazzy、OpenCV 4.6.0、Eigen 3.4.0、yaml-cpp、fmt、spdlog |
| **工业相机** | 海康机器人 GigE / USB3（当前实测 `MV-CS016-10GC`, `1440×1080`） | 海康 MVS SDK（`/opt/MVS`），需加载 `/etc/profile` 中的 `MVCAM_*` 环境变量 |

### 1.2 RK3588 异构算力分配策略

- **为什么用 RKNN + RGA 替代 OpenVINO**：OpenVINO 在 ARM64 上仅有纯 CPU 后端，且部分 YOLOv8 算子在 ARM NEON 上直接报错；RKNN 可直接驱动 3 核 NPU（混合量化 INT8 主干 + FP16 输出头），单核延迟 `~38 ms`，3 核并行吞吐达 **`107+ FPS`**。
- **为什么 RGA 必须用预分配 DMA-BUF**：真机实测若用 `virtualaddr` 每帧动态映射 `cv::Mat`，`get_user_pages` + Cache 刷写耗时 `5.90 ms`（比 OpenCV CPU `5.67 ms` 还慢）；改用 `/dev/dma_heap/system` 预分配并提前 `importbuffer_fd` 复用后，单帧预处理降至 **`3.01 ms`** 且释放大量 CPU。
- **为什么可视化线程绑 A55 小核**：画框、`0.33×` 缩放与 ROS 2 DDS 图像发布在 A55（CPU 0–3）独立运行，与主循环通过容量为 1 的“最新帧槽位”（丢旧保新 + `std::move`）解耦，主循环交接仅 **`0.001–0.003 ms`**。

---

## 二、项目架构

### 2.1 运行时数据流与线程架构

```mermaid
flowchart LR
    CAM["海康工业相机<br/>MV-CS016-10GC (1440x1080)"] -->|capture_thread| Q["Job Queue"]
    Q --> W0["NPU Core 0 Worker<br/>RGA DMA-BUF + RKNN"]
    Q --> W1["NPU Core 1 Worker<br/>RGA DMA-BUF + RKNN"]
    Q --> W2["NPU Core 2 Worker<br/>RGA DMA-BUF + RKNN"]
    W0 & W1 & W2 -->|按帧序保序| MAIN["自瞄主循环 (A76)<br/>21ch 解码 / 滤波 / PnP / EKF<br/>Aimer / Shooter / ROS2 控制指令"]
    MAIN --> CMD["ROS 2 / CBoard<br/>AutoAimCommand & TargetInfo"]
    MAIN -->|单槽 latest_viz<br/>std::move <0.003ms| VIZ["异步可视化线程 (A55 Core 0-3)<br/>draw_overlay + 0.33x resize"]
    VIZ --> RQT["ROS 2 话题<br/>/sp_vision/image_autoaim"]
```

### 2.2 代码目录结构

```text
26UL_sp_vision_25_rosy/
├── CMakeLists.txt                  # 顶层构建（纯 RKNN + RGA，零 OpenVINO）
├── assets/
│   ├── Infantry-v8n_hybrid.rknn    # RK3588 装甲板 4 点检测模型（INT8主干+FP16输出头, 640x480）
│   ├── tiny_resnet.onnx            # 传统方法 / 14ch 模型用的数字分类器（按需加载）
│   └── demo/                       # 离线测试视频 demo.avi + 四元数 demo.txt
├── configs/
│   ├── sentry.yaml                 # 哨兵实车运行主配置
│   ├── demo_rknn.yaml              # RKNN 离线视频测试配置
│   └── camera.yaml                 # 相机独立测试配置
├── io/                             # 硬件抽象层（HikRobot GigE/USB3、MindVision、CBoard、IMU、ROS2 桥接）
├── tasks/
│   ├── auto_aim/
│   │   ├── yolos/rknn_yolo.{hpp,cpp}       # RKNN 推理 + 21ch/14ch/22ch/50ch 统一后处理
│   │   ├── multithread/mt_detector.{hpp,cpp} # 3 核 NPU 并发流水线（rknn_dup_context）
│   │   ├── classifier.{hpp,cpp}            # OpenCV DNN CPU 数字分类器（按需构造）
│   │   ├── detector / solver / tracker / aimer / shooter / planner(TinyMPC)
│   └── omniperception/             # 目标过滤、优先级决策与多相机全向感知
├── tools/
│   ├── rga_preprocessor.{hpp,cpp}  # RGA 预分配 DMA-BUF 硬件缩放+转色（自动回退 OpenCV）
│   └── extended_kalman_filter / trajectory / profile_log / plotter / logger ...
├── src/
│   ├── sentry.cpp                  # 哨兵主程序（采集线程 + 3核NPU + A55异步可视化）
│   └── 26UL_dji_referee_protocol/  # DJI 裁判系统串口协议 ROS 2 功能包
├── tests/
│   ├── rknn_bench_test.cpp         # 纯离线 RKNN 单核/3核 NPU 基准测试
│   ├── detector_video_test.cpp     # 离线视频四点检测可视化测试
│   ├── auto_aim_test.cpp           # 离线完整自瞄链路测试
│   └── camera_test.cpp             # 工业相机取流与序列号测试
├── scripts/
│   └── convert_onnx_to_rknn.py     # ONNX -> RK3588 混合量化 .rknn 转换脚本
└── third_party/rknn/include/       # RKNN Runtime C API 头文件（v2.3.2）
```

---

## 三、外部依赖说明

### 3.1 RK3588 硬件加速运行时

| 依赖项 | 版本 / 路径 | 说明 |
| :--- | :--- | :--- |
| **RKNPU 内核驱动** | `v0.9.8`（`/dev/dri/renderD129`） | 系统镜像自带，NPU 硬件运行前提 |
| **RKNN Runtime (`librknnrt`)** | `v2.3.2`（`/usr/lib/librknnrt.so`） | **必需**，头文件 `third_party/rknn/include/rknn_api.h` 已随仓内置 |
| **RGA 2D 驱动与库 (`librga`)** | 驱动 `v1.3.9` / 库 `v2.1.0`（`/usr/lib/aarch64-linux-gnu/librga.so`、`/usr/include/rga/im2d.h`、`/dev/rga`、`/dev/dma_heap/system`） | 推荐开启（自动探测），缺失时自动回退 OpenCV CPU 预处理 |

### 3.2 C++ 基础第三方库（Ubuntu 24.04 `apt`）

| 依赖库 | 实测版本 | 安装包参考 | 用途 |
| :--- | :---: | :--- | :--- |
| **GCC / CMake** | GCC 13.3 / CMake >= 3.16.3 | `build-essential cmake` | C++17 编译与构建 |
| **OpenCV** | `4.6.0` | `libopencv-dev` | 图像处理、PnP 解算、NMS、OpenCV DNN 分类器、GUI 调试 |
| **Eigen3** | `3.4.0` | `libeigen3-dev` | 矩阵运算、EKF、坐标变换、TinyMPC |
| **yaml-cpp** | 系统版 | `libyaml-cpp-dev` | 解析 `configs/*.yaml` 配置文件 |
| **fmt / spdlog** | 系统版 | `libfmt-dev libspdlog-dev` | 格式化与高性能日志输出 |
| **nlohmann-json** | `3.11.3` | `nlohmann-json3-dev` | PlotJuggler 数据推送与 JSON 序列化 |
| **libusb-1.0** | 系统版 | `libusb-1.0-0-dev` | USB 工业相机底层通信依赖 |
| **Ceres**（可选） | `2.2.0` | `libceres-dev` | 仅编译 `tasks/auto_buff` 打符模块时需要 |

### 3.3 ROS 2 与自定义消息工作空间（编译 `sentry` 必需）

- **ROS 2 Jazzy**（`/opt/ros/jazzy`）：依赖 `ament_cmake`、`rclcpp`、`std_msgs`、`sensor_msgs`、`rosidl_typesupport_cpp`、`fastcdr`；可视化调试依赖 `rqt_image_view`（`ros-jazzy-rqt-image-view`）。
- **`sp_msgs`**（位于 `~/Sp_msgs/install/setup.bash`）：提供 `AutoAimCommandMsg`、`AutoaimTargetMsg`、`EnemyStatusMsg` 自定义消息。
- **`dji_referee_protocol`**（位于 `~/referee_ws/install/setup.bash` 或仓库 `src/26UL_dji_referee_protocol/`）：提供裁判系统 `SelfColor`、`Constants` 等自定义消息。

### 3.4 工业相机驱动 SDK

- **海康机器人 MVS SDK（ARM64）**：安装于 `/opt/MVS`，运行前必须 `source /etc/profile` 加载 `MVCAM_COMMON_RUNENV=/opt/MVS/lib` 与 `LD_LIBRARY_PATH=/opt/MVS/lib/aarch64`（否则枚举相机将报错 `0x80000006`）；链接库亦内置于 `io/hikrobot/lib/arm64`。
- **迈德威视 MVSDK（ARM64）**：链接库已内置于 `io/mindvision/lib/arm64`。

### 3.5 模型离线转换依赖（仅 x86_64 开发机，板端运行不需要）

- **`rknn-toolkit2==2.3.2`**（必须与板端 `librknnrt.so` 版本一致，仅支持 x86_64 Linux / WSL Docker）
- **Python 3.10 依赖**：`numpy==1.26.4`、`onnx==1.16.1`、`onnxruntime==1.18.1`、`opencv-python-headless==4.10.0.84`、`protobuf==4.25.4`、`ruamel.yaml`、`scipy==1.13.1`、`torch==2.4.0+cpu`（已封装为本地 Docker 镜像 `rknn-toolkit2:2.3.2-cpu`）。

---

## 四、编译、测试与使用教程

### 4.1 环境准备与编译

```bash
cd ~/26UL_sp_vision_25_rosy

# 1. 加载海康 MVS、ROS 2 Jazzy 与自定义消息环境
source /etc/profile
source /opt/ros/jazzy/setup.bash
source ~/Sp_msgs/install/setup.bash
[ -f ~/referee_ws/install/setup.bash ] && source ~/referee_ws/install/setup.bash

# 2. 编译全部目标（统一输出至 build/）
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

编译产物位于 `build/`：`sentry`、`camera_test`、`detector_video_test`、`auto_aim_test`、`rknn_bench_test`。  
可运行 `ldd build/sentry | grep -E "rknn|rga"` 确认仅链接 `librknnrt.so` 与 `librga.so.2`。

---

### 4.2 离线测试（无需连接相机）

1. **RK3588 NPU 单核 / 3 核纯推理基准测试**（纯终端可跑）：
   ```bash
   ./build/rknn_bench_test assets/Infantry-v8n_hybrid.rknn 100 3
   ```
   参考输出：单核 Core 0 `~38 ms`（`~26 FPS`），3 核并行 **`~107 FPS`**。

2. **离线视频四点检测可视化**（需 HDMI 桌面 / NoMachine，或 `ssh -X`）：
   ```bash
   ./build/detector_video_test -c=configs/demo_rknn.yaml assets/demo/demo.avi
   ```
   弹出 `detection` 窗口实时显示 4 个关键点、颜色与类别标签，按 `q` 退出。

3. **离线完整自瞄测试（检测 + PnP + EKF 预测 + 瞄准点）**：
   ```bash
   ./build/auto_aim_test -c=configs/demo_rknn.yaml assets/demo/demo
   ```

---

### 4.3 工业相机检测与稳定性排查

1. **硬件链路检查**：
   - USB3 相机：`lsusb | grep -i 2bdf`、`lsusb -t`（确认 `5000M`）、`dmesg -w | grep -i usb`
   - GigE 相机：`ip addr`、`ip -s link show eth0`（检查 RX `dropped/errors`）、`ethtool eth0`（确认 `1000Mb/s`）
2. **SDK 枚举与取流测试**：
   ```bash
   source /etc/profile
   ./build/camera_test configs/camera.yaml
   ```
   终端会打印枚举到的型号与 `serial`（例如 `MV-CS016-10GC, serial: DA2886440`），按 `q` 退出。也可在桌面运行 `/opt/MVS/bin/MVS.sh` 查看 `Received / Lost / Error` 硬件丢帧统计。

---

### 4.4 实车运行与可视化调试（`sentry`）

1. **核对 `configs/sentry.yaml` 核心参数**：
   ```yaml
   # 目标颜色过滤
   auto_aim_red: false
   auto_aim_blue: true

   # 工业相机
   serial_number: "DA2886440"           # 留空 "" 则自动连接第一台相机
   use_back_camera: false
   use_usb_cameras: false

   # RKNN 3 核 NPU 推理
   use_traditional: false
   min_confidence: 0.5
   yolo_name: yolov8
   inference_backend: rknn
   rknn_model_path: assets/Infantry-v8n_hybrid.rknn
   rknn_input_rgb: true
   rknn_num_threads: 3                  # >1 自动启用 3 核 NPU 异步流水线

   # 可视化与性能分析
   enable_ros2_image_publish: true      # 比赛正式上场建议改为 false
   enable_ros2_raw_image_publish: false # 默认只发叠加图，不重复发原图
   ros2_image_scale: 0.33               # 发布前缩放到 0.33x，避免 rqt 卡顿
   profile_log_stdout_enabled: false    # 需要排查耗时时改为 true
   ```

2. **启动哨兵主程序**：
   ```bash
   cd ~/26UL_sp_vision_25_rosy
   source /etc/profile
   source /opt/ros/jazzy/setup.bash
   source ~/Sp_msgs/install/setup.bash
   [ -f ~/referee_ws/install/setup.bash ] && source ~/referee_ws/install/setup.bash

   ./build/sentry configs/sentry.yaml
   ```

3. **在 HDMI 桌面或局域网查看实时叠加画面**：
   ```bash
   # 若通过 SSH 投屏到板端 HDMI，先执行 export DISPLAY=:0
   source /opt/ros/jazzy/setup.bash
   ros2 run rqt_image_view rqt_image_view /sp_vision/image_autoaim
   ```

---

### 4.5 自定义 YOLO 模型转 `.rknn` 教程

`rknn-toolkit2==2.3.2` 需在 **x86_64 Linux**（或本地已构建好的 Docker 镜像 `rknn-toolkit2:2.3.2-cpu`）下运行：

```bash
# 推荐混合量化模式（INT8 主干 + FP16 输出头，避免 [0..1] 概率被 [0..640] 坐标量化压零）
python3 scripts/convert_onnx_to_rknn.py \
    --onnx your_armor_model.onnx \
    --output assets/your_model_hybrid.rknn \
    --dataset dataset.txt \
    --mode hybrid
```
转换完成后将 `.rknn` 拷贝到板端 `assets/`，在 `configs/sentry.yaml` 中更新 `rknn_model_path` 即可生效。

---

## 五、实测性能参考（RK3588 + `MV-CS016-10GC` `1440×1080`）

| 优化阶段 | 单帧主循环耗时 | 实测帧率 |
| :--- | :---: | :---: |
| 初始单线程 + 单相机重复推理 | `~100 ms` | `~10 FPS` |
| 3 核 RKNN NPU + 消除重复推理 | `~15.4 ms` | `~65 FPS` |
| **当前最终版（RGA DMA-BUF + 3 核 RKNN + A55 异步可视化 `0.33×`）** | **`6.6 – 8.9 ms`** | **`112 – 150 FPS`** |
