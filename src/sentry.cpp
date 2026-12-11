#include <yaml-cpp/yaml.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>

#include "io/camera.hpp"
#include "io/cboard.hpp"
#include "io/ros2/ros2.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tasks/auto_aim/pipeline.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/omniperception/decider.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                     | 输出命令行参数说明}"
  "{@config-path   | configs/sentry.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto config_path = cli.get<std::string>(0);
  if (config_path.empty()) {
    cli.printMessage();
    return 0;
  }
  auto yaml = YAML::LoadFile(config_path);

  const bool cboard_enabled = yaml["cboard_enabled"] ? yaml["cboard_enabled"].as<bool>() : true;
  const bool use_usb_cameras = yaml["use_usb_cameras"] ? yaml["use_usb_cameras"].as<bool>() : true;
  const bool use_back_camera = yaml["use_back_camera"] ? yaml["use_back_camera"].as<bool>() : true;
  const bool enable_ros2_image_publish =
    yaml["enable_ros2_image_publish"] ? yaml["enable_ros2_image_publish"].as<bool>() : true;
  const bool enable_ros2_raw_image_publish =
    yaml["enable_ros2_raw_image_publish"] ? yaml["enable_ros2_raw_image_publish"].as<bool>() : false;

  tools::Exiter exiter;
  io::ROS2 ros2;

  std::unique_ptr<io::CBoard> cboard;
  if (cboard_enabled) {
    cboard = std::make_unique<io::CBoard>(config_path);
  } else {
    tools::logger()->info(
      "[Sentry] CBoard disabled by config. Running with ROS2 IMU and no CAN output.");
  }

  auto config_dir = std::filesystem::path(config_path).parent_path();
  auto back_camera_config = (config_dir / "camera.yaml").string();

  std::unique_ptr<io::Camera> back_camera;
  if (use_back_camera) {
    back_camera = std::make_unique<io::Camera>(back_camera_config);
  } else {
    tools::logger()->info("[Sentry] Back camera disabled by config. Single-camera mode active.");
  }

  std::unique_ptr<io::USBCamera> usbcam1;
  std::unique_ptr<io::USBCamera> usbcam2;
  if (use_usb_cameras) {
    usbcam1 = std::make_unique<io::USBCamera>("video0", config_path);
    usbcam2 = std::make_unique<io::USBCamera>("video2", config_path);
  } else {
    tools::logger()->info(
      "[Sentry] USB cameras disabled by config. Omniperception will skip USB cameras.");
  }

  // 仅当开启多相机全向感知时，按需创建单路 YOLO 供副相机/USB 相机使用
  std::unique_ptr<auto_aim::YOLO> aux_yolo;
  if (use_usb_cameras || use_back_camera) {
    aux_yolo = std::make_unique<auto_aim::YOLO>(config_path, false);
  }

  omniperception::Decider decider(config_path);

  auto_aim::PipelineHooks hooks;

  hooks.get_imu = [&](std::chrono::steady_clock::time_point ts) {
    if (cboard) {
      return cboard->imu_at(ts - 1ms);
    }
    return ros2.subscribe_imu();
  };

  hooks.get_bullet_speed = [&]() { return cboard ? cboard->bullet_speed : 0.0; };
  hooks.get_shoot_mode = [&]() {
    return cboard ? cboard->shoot_mode : io::ShootMode::left_shoot;
  };

  hooks.filter_armors = [&](std::list<auto_aim::Armor> & armors) {
    decider.set_self_color(ros2.subscribe_self_color());
    decider.get_invincible_armor(ros2.subscribe_enemy_status());
    decider.armor_filter(armors);
    decider.set_priority(armors);
  };

  hooks.on_lost = [&](const Eigen::Vector3d & gimbal_ypr) -> std::optional<io::Command> {
    if (use_usb_cameras && usbcam1 && usbcam2 && back_camera && aux_yolo) {
      return decider.decide(
        *aux_yolo, gimbal_ypr, *usbcam1, *usbcam2, *back_camera, use_back_camera);
    }
    if (use_back_camera && back_camera && aux_yolo) {
      return decider.decide(*aux_yolo, gimbal_ypr, *back_camera, true);
    }
    return std::nullopt;
  };

  hooks.on_command = [&](const io::Command & command) {
    if (cboard) {
      cboard->send(command);
    }
    ros2.publish_autoaim_command(command);
  };

  hooks.on_frame_done = [&](const auto_aim::PipelineFrameContext & ctx) {
    auto target_info = decider.get_target_info(ctx.armors, ctx.targets);
    ros2.publish(target_info);
  };

  hooks.get_color_labels = [&]() {
    return std::make_pair(
      decider.current_self_color_text(), decider.current_search_color_text());
  };

  hooks.on_viz_frame = [&](const cv::Mat & raw_img, const cv::Mat & overlay_img) {
    if (enable_ros2_raw_image_publish && !raw_img.empty()) {
      ros2.publish_raw_image(raw_img);
    }
    if (!overlay_img.empty()) {
      ros2.publish_autoaim_image(overlay_img);
    }
  };

  hooks.on_no_camera_frame = [&]() {
    if (!enable_ros2_image_publish) return;
    cv::Mat placeholder(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
    tools::draw_text(placeholder, "SP Vision: no camera frame", {30, 60}, {0, 0, 255}, 3.0, 2);
    ros2.publish_raw_image(placeholder);
    ros2.publish_autoaim_image(placeholder);
  };

  hooks.on_profile_log = [&](const std::string & line) { ros2.publish_profile_log(line); };

  auto_aim::AutoAimPipeline pipeline(config_path, "sentry_profile", std::move(hooks));
  pipeline.run(exiter);

  return 0;
}
