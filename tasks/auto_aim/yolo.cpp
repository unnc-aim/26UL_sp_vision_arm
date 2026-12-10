#include "yolo.hpp"

#include <yaml-cpp/yaml.h>

#include "detector.hpp"
#include "tools/logger.hpp"
#include "yolos/rknn_yolo.hpp"

namespace auto_aim
{
namespace
{
class TraditionalBackend : public YOLOBase
{
public:
  explicit TraditionalBackend(const std::string & config_path) : detector_(config_path, false)
  {
    tools::logger()->info("AutoAim backend: traditional detector (use_traditional=true)");
  }

  std::list<Armor> detect(const cv::Mat & img, int frame_count) override
  {
    return detector_.detect(img, frame_count);
  }

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override
  {
    (void)scale;
    (void)output;
    (void)bgr_img;
    (void)frame_count;
    return {};
  }

private:
  Detector detector_;
};
}  // namespace

YOLO::YOLO(const std::string & config_path, bool debug)
{
  auto yaml = YAML::LoadFile(config_path);
  const bool use_traditional = yaml["use_traditional"] ? yaml["use_traditional"].as<bool>() : false;

  if (use_traditional) {
    yolo_ = std::make_unique<TraditionalBackend>(config_path);
  } else {
    yolo_ = std::make_unique<RknnYolo>(config_path, debug, true);
  }
}

std::list<Armor> YOLO::detect(const cv::Mat & img, int frame_count)
{
  return yolo_->detect(img, frame_count);
}

std::list<Armor> YOLO::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return yolo_->postprocess(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
