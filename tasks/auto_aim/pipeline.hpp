#ifndef AUTO_AIM__PIPELINE_HPP
#define AUTO_AIM__PIPELINE_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <thread>

#include "io/camera.hpp"
#include "io/command.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/profile_log.hpp"

namespace auto_aim
{

/**
 * @brief 每帧处理完成后的上下文信息，供上层兵种入口做额外发布或日志记录。
 */
struct PipelineFrameContext
{
  const std::list<Armor> & armors;
  const std::list<Target> & targets;
  const io::Command & command;
  const Eigen::Vector3d & gimbal_ypr;
  const std::string & tracker_state;
  double fps{0.0};
};

/**
 * @brief 可插拔的策略与 IO 回调集合，彻底解耦底座与具体电控/ROS2/兵种逻辑。
 */
struct PipelineHooks
{
  // 获取指定时间戳对应的云台四元数（用于 PnP 坐标变换与时间同步）
  std::function<Eigen::Quaterniond(std::chrono::steady_clock::time_point)> get_imu;

  // 获取当前弹速与射击模式
  std::function<double()> get_bullet_speed;
  std::function<io::ShootMode()> get_shoot_mode;

  // 在送入 Tracker 前对识别到的装甲板做过滤与优先级排序（如哨兵 Decider）
  std::function<void(std::list<Armor> &)> filter_armors;

  // 当 Tracker 处于 lost 状态时的备选决策（如哨兵多相机全向感知）
  std::function<std::optional<io::Command>(const Eigen::Vector3d & gimbal_ypr)> on_lost;

  // 输出最终自瞄控制指令（可接 CBoard / EtherCAT / ROS2）
  std::function<void(const io::Command &)> on_command;

  // 每帧结束时的扩展回调（如哨兵发布 target_info）
  std::function<void(const PipelineFrameContext &)> on_frame_done;

  // 在 Cortex-A55 异步可视化线程中回调，提供缩放后的原图（可选）与叠加图
  std::function<void(const cv::Mat & raw_img, const cv::Mat & overlay_img)> on_viz_frame;

  // 相机连续空帧时的回调
  std::function<void()> on_no_camera_frame;

  // 可视化叠加文本使用的颜色状态标签（可选）
  std::function<std::pair<std::string, std::string>()> get_color_labels;

  // ProfileLog 输出转发回调（例如转发到 ROS2 话题）
  std::function<void(const std::string &)> on_profile_log;
};

/**
 * @brief RK3588 通用自瞄运行底座。
 *
 * 封装了硬件采集线程、3核 RKNN NPU 并发流水线（或单核/传统回退）、
 * Solver/Tracker/Aimer/Shooter 3D 自瞄链路、Pitch 命令保护、ProfileLog 性能打点，
 * 以及绑定在 Cortex-A55 小核上的异步可视化线程。
 */
class AutoAimPipeline
{
public:
  AutoAimPipeline(
    const std::string & config_path, const std::string & profile_name,
    PipelineHooks hooks = {});
  ~AutoAimPipeline();

  AutoAimPipeline(const AutoAimPipeline &) = delete;
  AutoAimPipeline & operator=(const AutoAimPipeline &) = delete;

  /// 阻塞运行主循环，直到收到退出信号（Ctrl+C）或调用 stop()
  void run(tools::Exiter & exiter);

  /// 请求停止主循环与后台线程
  void stop();

  /// 控制是否暂发控制指令（例如空闲模式时仅做感知或直接停发）
  void set_control_enabled(bool enabled) { control_enabled_.store(enabled); }
  bool control_enabled() const { return control_enabled_.load(); }

  /// 通用敌我颜色与无效装甲板过滤工具，供步兵/无人机等无 Decider 的兵种复用
  static void filter_armors_by_color(
    std::list<Armor> & armors, const std::string & enemy_color);

  tools::ProfileLog & profile_log() { return profile_log_; }

private:
  struct VizFrame
  {
    cv::Mat img;
    std::list<Armor> armors;
    io::Command command;
    std::string tracker_state;
    std::string search_color;
    std::string self_color;
    double fps{0.0};
    std::optional<cv::Point> aim_point_px;
  };

  void start_viz_thread();
  void stop_viz_thread();
  void apply_pitch_guard(io::Command & command, const Eigen::Vector3d & gimbal_ypr);

  std::string config_path_;
  PipelineHooks hooks_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> control_enabled_{true};

  // 可视化与日志配置
  bool enable_viz_{true};
  bool enable_raw_viz_{false};
  double viz_scale_{1.0};
  double overlay_font_scale_{2.0};

  // Pitch 命令保护参数
  bool pitch_guard_enabled_{true};
  double pitch_guard_max_error_deg_{8.0};
  double pitch_guard_max_error_rad_{8.0 / 57.3};
  double pitch_cmd_max_step_rad_{1.5 / 57.3};
  double pitch_cmd_min_rad_{-25.0 / 57.3};
  double pitch_cmd_max_rad_{40.0 / 57.3};
  bool last_pitch_cmd_valid_{false};
  double last_pitch_cmd_{0.0};
  int pitch_guard_log_counter_{0};

  // 核心硬件与算法组件
  io::Camera camera_;
  std::unique_ptr<YOLO> yolo_;
  std::unique_ptr<multithread::MultiThreadDetector> mt_detector_;
  Solver solver_;
  Tracker tracker_;
  Aimer aimer_;
  Shooter shooter_;
  tools::ProfileLog profile_log_;

  // 异步可视化线程（绑定 Cortex-A55 小核）
  std::mutex viz_mtx_;
  std::condition_variable viz_cv_;
  std::optional<VizFrame> latest_viz_;
  std::atomic<bool> viz_stop_{false};
  std::thread viz_thread_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PIPELINE_HPP
