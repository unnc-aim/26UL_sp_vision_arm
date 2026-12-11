#include <yaml-cpp/yaml.h>

#include <chrono>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

#include "io/cboard.hpp"
#include "tasks/auto_aim/pipeline.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml | 位置参数，yaml配置文件路径 }";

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
  const std::string enemy_color =
    yaml["enemy_color"] ? yaml["enemy_color"].as<std::string>() : "";

  tools::Exiter exiter;

  std::unique_ptr<io::CBoard> cboard;
  if (cboard_enabled) {
    cboard = std::make_unique<io::CBoard>(config_path);
  } else {
    tools::logger()->info(
      "[Standard] CBoard disabled by config. Running with identity IMU and no CAN output.");
  }

  auto last_mode = io::Mode::idle;
  auto_aim::PipelineHooks hooks;

  hooks.get_imu = [&](std::chrono::steady_clock::time_point ts) {
    if (!cboard) return Eigen::Quaterniond::Identity();
    if (last_mode != cboard->mode) {
      tools::logger()->info("[Standard] Switch to {}", io::MODES[cboard->mode]);
      last_mode = cboard->mode;
    }
    return cboard->imu_at(ts - 1ms);
  };

  hooks.get_bullet_speed = [&]() { return cboard ? cboard->bullet_speed : 0.0; };

  hooks.filter_armors = [&](std::list<auto_aim::Armor> & armors) {
    auto_aim::AutoAimPipeline::filter_armors_by_color(armors, enemy_color);
  };

  hooks.on_command = [&](const io::Command & command) {
    if (cboard) {
      cboard->send(command);
    }
  };

  auto_aim::AutoAimPipeline pipeline(config_path, "standard_profile", std::move(hooks));
  pipeline.run(exiter);

  return 0;
}
