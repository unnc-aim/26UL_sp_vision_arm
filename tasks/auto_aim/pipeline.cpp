#include "tasks/auto_aim/pipeline.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{

tools::ProfileLog make_profile_log(
  const YAML::Node & yaml, const std::string & profile_name,
  std::function<void(const std::string &)> callback)
{
  bool enabled = yaml["profile_log_enabled"] ? yaml["profile_log_enabled"].as<bool>() : true;
  std::size_t flush_every =
    yaml["profile_log_flush_every"] ? yaml["profile_log_flush_every"].as<std::size_t>() : 200;

  tools::ProfileLogOutputConfig cfg;
  cfg.stdout_enabled =
    yaml["profile_log_stdout_enabled"] ? yaml["profile_log_stdout_enabled"].as<bool>() : false;
  cfg.file_enabled =
    yaml["profile_log_file_enabled"] ? yaml["profile_log_file_enabled"].as<bool>() : true;
  cfg.ros2_topic_enabled =
    yaml["profile_log_ros2_topic_enabled"] ? yaml["profile_log_ros2_topic_enabled"].as<bool>() : false;

  return tools::ProfileLog(profile_name, flush_every, enabled, cfg, std::move(callback));
}

void draw_autoaim_overlay(
  cv::Mat & image, const std::list<Armor> & armors, const io::Command & command,
  const std::string & tracker_state, const std::string & search_color,
  const std::string & self_color, double fps, double font_scale,
  const std::optional<cv::Point> & aim_point_px)
{
  const double safe_font_scale = std::max(0.1, font_scale);

  double max_confidence = -1.0;
  for (const auto & armor : armors) {
    max_confidence = std::max(max_confidence, armor.confidence);
  }

  const auto confidence_text = max_confidence >= 0.0
                                 ? fmt::format("confidence={:.0f}%", max_confidence * 100.0)
                                 : std::string("confidence=n/a");

  for (const auto & armor : armors) {
    if (armor.box.width > 0 && armor.box.height > 0) {
      cv::rectangle(image, armor.box, cv::Scalar(0, 255, 0), 2);
    }

    if (armor.points.size() >= 4) {
      std::array<cv::Point, 4> pts = {
        cv::Point(static_cast<int>(armor.points[0].x), static_cast<int>(armor.points[0].y)),
        cv::Point(static_cast<int>(armor.points[1].x), static_cast<int>(armor.points[1].y)),
        cv::Point(static_cast<int>(armor.points[2].x), static_cast<int>(armor.points[2].y)),
        cv::Point(static_cast<int>(armor.points[3].x), static_cast<int>(armor.points[3].y))};

      for (int i = 0; i < 4; ++i) {
        cv::line(image, pts[i], pts[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
      }
      cv::line(image, pts[0], pts[3], cv::Scalar(255, 0, 0), 2);
      cv::line(image, pts[1], pts[2], cv::Scalar(255, 0, 0), 2);
    }

    tools::draw_points(image, armor.points, {0, 255, 0}, 2);
    cv::circle(image, armor.center, 3, cv::Scalar(0, 255, 255), -1);

    auto conf_str = fmt::format("conf={:.0f}%", armor.confidence * 100.0);
    auto conf_pos = cv::Point(armor.box.x, std::max(20, armor.box.y - 30));
    auto conf_size =
      cv::getTextSize(conf_str, cv::FONT_HERSHEY_SIMPLEX, 0.6 * safe_font_scale, 2, nullptr);
    cv::Rect conf_box(
      conf_pos.x, conf_pos.y - conf_size.height - 6, conf_size.width + 10, conf_size.height + 10);
    cv::rectangle(image, conf_box, cv::Scalar(0, 255, 255), cv::FILLED);
    tools::draw_text(
      image, conf_str, {conf_pos.x + 5, conf_pos.y}, {0, 0, 0}, 0.6 * safe_font_scale, 2);

    auto label =
      fmt::format("{}:{} {:.2f}", COLORS[armor.color], ARMOR_NAMES[armor.name], armor.confidence);
    cv::Point text_pos{armor.box.x, std::max(20, armor.box.y - 8)};
    tools::draw_text(image, label, text_pos, {0, 255, 0}, 0.6 * safe_font_scale, 2);
  }

  auto color_status = fmt::format("self_color={} search_color={}", self_color, search_color);
  tools::draw_text(
    image, color_status, {10, static_cast<int>(std::lround(15.0 * safe_font_scale))},
    {255, 255, 0}, 0.75 * safe_font_scale, 2);

  auto status = fmt::format(
    "state={} ctrl={} shoot={} yaw={:.3f} pitch={:.3f}", tracker_state, command.control,
    command.shoot, command.yaw, command.pitch);
  tools::draw_text(
    image, status, {10, static_cast<int>(std::lround(32.0 * safe_font_scale))}, {0, 255, 255},
    0.65 * safe_font_scale, 2);

  auto fps_text = fmt::format("fps={:.1f}", fps);
  tools::draw_text(
    image, fps_text, {10, static_cast<int>(std::lround(48.0 * safe_font_scale))}, {255, 255, 255},
    0.65 * safe_font_scale, 2);

  tools::draw_text(
    image, confidence_text, {10, static_cast<int>(std::lround(65.0 * safe_font_scale))},
    {0, 255, 255}, 0.7 * safe_font_scale, 2);

  if (aim_point_px.has_value()) {
    auto p = aim_point_px.value();
    cv::drawMarker(image, p, cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 20, 2);
    tools::draw_text(
      image, "aim_point", {p.x + 8, p.y - 8}, {0, 0, 255}, 0.6 * safe_font_scale, 2);
  }
}

}  // namespace

AutoAimPipeline::AutoAimPipeline(
  const std::string & config_path, const std::string & profile_name, PipelineHooks hooks)
: config_path_(config_path),
  hooks_(std::move(hooks)),
  camera_(config_path),
  solver_(config_path),
  tracker_(config_path, solver_),
  aimer_(config_path),
  shooter_(config_path),
  profile_log_(make_profile_log(
    YAML::LoadFile(config_path), profile_name,
    [this](const std::string & line) {
      if (hooks_.on_profile_log) hooks_.on_profile_log(line);
    }))
{
  auto yaml = YAML::LoadFile(config_path_);

  if (yaml["enable_ros2_image_publish"]) {
    enable_viz_ = yaml["enable_ros2_image_publish"].as<bool>();
  } else if (yaml["enable_viz"]) {
    enable_viz_ = yaml["enable_viz"].as<bool>();
  }
  if (yaml["enable_ros2_raw_image_publish"]) {
    enable_raw_viz_ = yaml["enable_ros2_raw_image_publish"].as<bool>();
  }
  if (yaml["ros2_image_scale"]) {
    viz_scale_ = std::clamp(yaml["ros2_image_scale"].as<double>(), 0.1, 1.0);
  }
  if (yaml["overlay_font_scale"]) {
    overlay_font_scale_ = std::max(0.1, yaml["overlay_font_scale"].as<double>());
  }

  // Pitch 命令保护参数
  if (yaml["pitch_guard_enabled"]) {
    pitch_guard_enabled_ = yaml["pitch_guard_enabled"].as<bool>();
  }
  if (yaml["pitch_guard_max_error_deg"]) {
    pitch_guard_max_error_deg_ = yaml["pitch_guard_max_error_deg"].as<double>();
  }
  double pitch_cmd_max_step_deg =
    yaml["pitch_cmd_max_step_deg"] ? yaml["pitch_cmd_max_step_deg"].as<double>() : 1.5;
  double pitch_cmd_min_deg =
    yaml["pitch_cmd_min_deg"] ? yaml["pitch_cmd_min_deg"].as<double>() : -25.0;
  double pitch_cmd_max_deg =
    yaml["pitch_cmd_max_deg"] ? yaml["pitch_cmd_max_deg"].as<double>() : 40.0;

  pitch_guard_max_error_rad_ = pitch_guard_max_error_deg_ / 57.3;
  pitch_cmd_max_step_rad_ = std::max(0.0, pitch_cmd_max_step_deg / 57.3);
  pitch_cmd_min_rad_ = pitch_cmd_min_deg / 57.3;
  pitch_cmd_max_rad_ = pitch_cmd_max_deg / 57.3;

  // 推理后端选择：满足条件时自动启用 3 核 RKNN 多线程并发流水线
  const bool use_traditional = yaml["use_traditional"] ? yaml["use_traditional"].as<bool>() : false;
  const std::string infer_backend =
    yaml["inference_backend"] ? yaml["inference_backend"].as<std::string>() : "";
  const int rknn_num_threads = yaml["rknn_num_threads"] ? yaml["rknn_num_threads"].as<int>() : 1;
  const bool use_mt_rknn = (!use_traditional) && (infer_backend == "rknn") && (rknn_num_threads > 1);

  if (use_mt_rknn) {
    mt_detector_ = std::make_unique<multithread::MultiThreadDetector>(config_path_, false);
    tools::logger()->info("[AutoAimPipeline] Enabled {}-core RKNN MultiThreadDetector pipeline.",
                          std::min(3, rknn_num_threads));
  } else {
    yolo_ = std::make_unique<YOLO>(config_path_, false);
    tools::logger()->info("[AutoAimPipeline] Using single-thread YOLO/Detector backend.");
  }
}

AutoAimPipeline::~AutoAimPipeline()
{
  stop();
  stop_viz_thread();
}

void AutoAimPipeline::stop()
{
  stop_requested_.store(true);
  if (mt_detector_) {
    mt_detector_->stop();
  }
  stop_viz_thread();
}

void AutoAimPipeline::filter_armors_by_color(
  std::list<Armor> & armors, const std::string & enemy_color)
{
  if (enemy_color == "red") {
    armors.remove_if([](const Armor & a) { return a.color != Color::red; });
  } else if (enemy_color == "blue") {
    armors.remove_if([](const Armor & a) { return a.color != Color::blue; });
  }
  armors.remove_if([](const Armor & a) {
    return a.name == ArmorName::not_armor || a.name == ArmorName::five;
  });
}

void AutoAimPipeline::start_viz_thread()
{
  if (!enable_viz_ || !hooks_.on_viz_frame || viz_thread_.joinable()) {
    return;
  }

  viz_stop_.store(false);
  viz_thread_ = std::thread([this]() {
#ifdef __linux__
    // 将可视化线程绑定至 RK3588 Cortex-A55 小核（CPU 0-3），避免抢占 A76 主循环
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int c = 0; c < 4; ++c) CPU_SET(c, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif

    while (true) {
      VizFrame frame;
      {
        std::unique_lock<std::mutex> lk(viz_mtx_);
        viz_cv_.wait(lk, [this]() { return viz_stop_.load() || latest_viz_.has_value(); });
        if (viz_stop_.load() && !latest_viz_.has_value()) break;
        frame = std::move(*latest_viz_);
        latest_viz_.reset();
      }
      if (frame.img.empty()) continue;

      cv::Mat scaled_raw;
      if (enable_raw_viz_) {
        if (viz_scale_ < 0.999) {
          cv::resize(frame.img, scaled_raw, {}, viz_scale_, viz_scale_);
        } else {
          scaled_raw = frame.img.clone();
        }
      }

      // Isolate buffer before in-place overlay drawing in case upstream shares refcount (e.g., timeout fallback)
      cv::Mat overlay_img = frame.img.clone();
      draw_autoaim_overlay(
        overlay_img, frame.armors, frame.command, frame.tracker_state, frame.search_color,
        frame.self_color, frame.fps, overlay_font_scale_, frame.aim_point_px);

      cv::Mat scaled_overlay;
      if (viz_scale_ < 0.999) {
        cv::resize(overlay_img, scaled_overlay, {}, viz_scale_, viz_scale_);
      } else {
        scaled_overlay = std::move(overlay_img);
      }

      hooks_.on_viz_frame(scaled_raw, scaled_overlay);
    }
  });

  tools::logger()->info(
    "[AutoAimPipeline] Enabled async visualization thread on A55 cores (scale={:.2f}, raw={})",
    viz_scale_, enable_raw_viz_);
}

void AutoAimPipeline::stop_viz_thread()
{
  viz_stop_.store(true);
  viz_cv_.notify_all();
  if (viz_thread_.joinable()) {
    viz_thread_.join();
  }
}

void AutoAimPipeline::apply_pitch_guard(
  io::Command & command, const Eigen::Vector3d & gimbal_ypr)
{
  if (!pitch_guard_enabled_ || !command.control) {
    return;
  }

  double pitch_err = command.pitch - gimbal_ypr[1];
  if (std::fabs(pitch_err) > pitch_guard_max_error_rad_) {
    command.pitch =
      gimbal_ypr[1] + (pitch_err > 0 ? pitch_guard_max_error_rad_ : -pitch_guard_max_error_rad_);
    if (++pitch_guard_log_counter_ >= 20) {
      pitch_guard_log_counter_ = 0;
      tools::logger()->warn(
        "[PITCH-GUARD] large error clipped: err={:.2f}deg limit={:.2f}deg tracker={}",
        pitch_err * 57.3, pitch_guard_max_error_deg_, tracker_.state());
    }
  }

  if (!last_pitch_cmd_valid_) {
    last_pitch_cmd_ = command.pitch;
    last_pitch_cmd_valid_ = true;
  } else {
    double step = command.pitch - last_pitch_cmd_;
    if (std::fabs(step) > pitch_cmd_max_step_rad_) {
      command.pitch =
        last_pitch_cmd_ + (step > 0 ? pitch_cmd_max_step_rad_ : -pitch_cmd_max_step_rad_);
    }
  }

  command.pitch = tools::limit_min_max(command.pitch, pitch_cmd_min_rad_, pitch_cmd_max_rad_);
  last_pitch_cmd_ = command.pitch;
}

void AutoAimPipeline::run(tools::Exiter & exiter)
{
  stop_requested_.store(false);
  start_viz_thread();

  std::thread capture_thread;
  if (mt_detector_) {
    capture_thread = std::thread([this, &exiter]() {
      cv::Mat cap_img;
      std::chrono::steady_clock::time_point cap_ts;
      while (!exiter.exit() && !stop_requested_.load()) {
        camera_.read(cap_img, cap_ts);
        if (!cap_img.empty()) {
          mt_detector_->push(std::move(cap_img), cap_ts);
        }
      }
      mt_detector_->stop();
    });
  }

  auto fps_window_begin = std::chrono::steady_clock::now();
  int fps_window_frames = 0;
  double publish_fps = 0.0;
  int autoaim_log_counter = 0;
  int imu_log_counter = 0;

  while (!exiter.exit() && !stop_requested_.load()) {
    profile_log_.next_frame();
    tools::ProfileScope loop_scope(profile_log_, "loop.total");

    cv::Mat img;
    std::list<Armor> armors;
    std::chrono::steady_clock::time_point timestamp;

    if (mt_detector_) {
      tools::ProfileScope scope(profile_log_, "mt_detector.pop");
      auto [pop_img, pop_armors, pop_ts] = mt_detector_->debug_pop();
      img = std::move(pop_img);
      armors = std::move(pop_armors);
      timestamp = pop_ts;
      if (img.empty()) {
        if (exiter.exit() || stop_requested_.load()) break;
        continue;
      }
    } else {
      tools::ProfileScope scope(profile_log_, "camera.read");
      camera_.read(img, timestamp);
    }

    if (img.empty()) {
      if (hooks_.on_no_camera_frame) {
        hooks_.on_no_camera_frame();
      }
      continue;
    }

    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    if (hooks_.get_imu) {
      tools::ProfileScope scope(profile_log_, "io.get_imu");
      q = hooks_.get_imu(timestamp);
    }

    if (++imu_log_counter >= 200) {
      imu_log_counter = 0;
      tools::logger()->info(
        "[AUTOAIM-IMU] q=({:.4f},{:.4f},{:.4f},{:.4f}) norm={:.4f}", q.w(), q.x(), q.y(), q.z(),
        q.norm());
    }

    {
      tools::ProfileScope scope(profile_log_, "solver.set_R_gimbal2world");
      solver_.set_R_gimbal2world(q);
    }

    Eigen::Vector3d gimbal_pos;
    {
      tools::ProfileScope scope(profile_log_, "tools.eulers");
      gimbal_pos = tools::eulers(solver_.R_gimbal2world(), 2, 1, 0);
    }

    if (!mt_detector_) {
      tools::ProfileScope scope(profile_log_, "detector.yolo.detect");
      armors = yolo_->detect(img);
    }

    if (hooks_.filter_armors) {
      tools::ProfileScope scope(profile_log_, "hooks.filter_armors");
      hooks_.filter_armors(armors);
    }

    std::list<Target> targets;
    {
      tools::ProfileScope scope(profile_log_, "tracker.track");
      targets = tracker_.track(armors, timestamp);
    }

    io::Command command{false, false, 0, 0};
    if (tracker_.state() == "lost") {
      if (hooks_.on_lost) {
        tools::ProfileScope scope(profile_log_, "hooks.on_lost");
        if (auto lost_cmd = hooks_.on_lost(gimbal_pos); lost_cmd.has_value()) {
          command = *lost_cmd;
        }
      }
    } else {
      tools::ProfileScope scope(profile_log_, "aimer.aim");
      const double bullet_speed = hooks_.get_bullet_speed ? hooks_.get_bullet_speed() : 0.0;
      const io::ShootMode shoot_mode =
        hooks_.get_shoot_mode ? hooks_.get_shoot_mode() : io::ShootMode::left_shoot;
      command = aimer_.aim(targets, timestamp, bullet_speed, shoot_mode);
    }

    apply_pitch_guard(command, gimbal_pos);

    {
      tools::ProfileScope scope(profile_log_, "shooter.shoot");
      command.shoot = shooter_.shoot(command, aimer_, targets, gimbal_pos);
    }

    if (!control_enabled_.load()) {
      command.control = false;
      command.shoot = false;
    }

    if (command.control) {
      if (++autoaim_log_counter >= 20) {
        autoaim_log_counter = 0;
        auto aim_xyz = aimer_.debug_aim_point.xyza.head(3);
        tools::logger()->info(
          "[AUTOAIM-CMD] yaw={:.4f} pitch={:.4f} shoot={} | aim_xyz=({:.3f},{:.3f},{:.3f}) | "
          "tracker={} | armors={}",
          command.yaw, command.pitch, command.shoot, aim_xyz.x(), aim_xyz.y(), aim_xyz.z(),
          tracker_.state(), armors.size());
      }
    } else {
      autoaim_log_counter = 0;
    }

    if (hooks_.on_command) {
      tools::ProfileScope scope(profile_log_, "hooks.on_command");
      hooks_.on_command(command);
    }

    // 统计 1 秒窗口帧率
    fps_window_frames++;
    auto now = std::chrono::steady_clock::now();
    auto fps_elapsed =
      std::chrono::duration_cast<std::chrono::milliseconds>(now - fps_window_begin).count();
    if (fps_elapsed >= 1000) {
      publish_fps = fps_window_frames * 1000.0 / static_cast<double>(fps_elapsed);
      fps_window_begin = now;
      fps_window_frames = 0;
    }

    if (hooks_.on_frame_done) {
      tools::ProfileScope scope(profile_log_, "hooks.on_frame_done");
      PipelineFrameContext ctx{armors, targets, command, gimbal_pos, tracker_.state(), publish_fps};
      hooks_.on_frame_done(ctx);
    }

    if (enable_viz_ && hooks_.on_viz_frame) {
      tools::ProfileScope scope(profile_log_, "viz.enqueue");
      std::optional<cv::Point> aim_point_px = std::nullopt;
      if (aimer_.debug_aim_point.valid) {
        auto aim_xyz = aimer_.debug_aim_point.xyza.head(3);
        std::vector<cv::Point3f> world_points = {cv::Point3f(
          static_cast<float>(aim_xyz.x()), static_cast<float>(aim_xyz.y()),
          static_cast<float>(aim_xyz.z()))};
        auto projected = solver_.world2pixel(world_points);
        if (!projected.empty()) {
          aim_point_px = cv::Point(
            static_cast<int>(projected.front().x), static_cast<int>(projected.front().y));
        }
      }

      std::string search_color = "n/a";
      std::string self_color = "n/a";
      if (hooks_.get_color_labels) {
        std::tie(self_color, search_color) = hooks_.get_color_labels();
      }

      VizFrame vf{std::move(img),        std::move(armors), command, tracker_.state(),
                  search_color,          self_color,        publish_fps, aim_point_px};
      {
        std::lock_guard<std::mutex> lk(viz_mtx_);
        latest_viz_ = std::move(vf);
      }
      viz_cv_.notify_one();
    }
  }

  stop_viz_thread();
  if (mt_detector_) mt_detector_->stop();
  if (capture_thread.joinable()) capture_thread.join();
}

}  // namespace auto_aim
