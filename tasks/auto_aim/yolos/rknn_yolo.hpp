#ifndef AUTO_AIM__RKNN_YOLO_HPP
#define AUTO_AIM__RKNN_YOLO_HPP

#include <rknn_api.h>

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/classifier.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/rga_preprocessor.hpp"

namespace auto_aim
{
class RknnYolo : public YOLOBase
{
public:
  // Set init_context=false when only using postprocess() (e.g. inside MultiThreadDetector).
  RknnYolo(const std::string & config_path, bool debug = false, bool init_context = true);
  ~RknnYolo() override;

  RknnYolo(const RknnYolo &) = delete;
  RknnYolo & operator=(const RknnYolo &) = delete;

  std::list<Armor> detect(const cv::Mat & raw_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

  int input_width() const { return input_w_; }
  int input_height() const { return input_h_; }
  bool input_rgb() const { return input_rgb_; }
  const std::string & model_path() const { return model_path_; }

private:
  enum class ModelType { YOLOV5, YOLOV8, YOLO11 };

  std::string config_path_;
  std::string model_path_;
  std::string yolo_name_;
  ModelType model_type_{ModelType::YOLOV5};
  bool debug_{false};
  bool use_roi_{false};
  bool use_traditional_{false};
  bool input_rgb_{true};

  float nms_threshold_{0.3f};
  float score_threshold_{0.7f};
  double min_confidence_{0.8};

  cv::Rect roi_;
  cv::Point2f offset_;

  rknn_context ctx_{0};
  rknn_input_output_num io_num_{};
  std::vector<rknn_tensor_attr> input_attrs_;
  std::vector<rknn_tensor_attr> output_attrs_;
  int input_w_{640};
  int input_h_{480};
  int input_c_{3};

  tools::RgaPreprocessor preproc_;
  std::unique_ptr<Detector> detector_;
  std::unique_ptr<Classifier> classifier_;

  Detector & ensure_detector();
  Classifier & ensure_classifier();

  static double sigmoid(double x);
  static void sort_keypoints(std::vector<cv::Point2f> & keypoints);
  static cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center);

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;
  cv::Mat get_pattern(const cv::Mat & bgr_img, const Armor & armor) const;
  void draw_detections(
    const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;

  std::list<Armor> parse_yolov5(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> parse_yolov8(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> parse_yolov8_21ch(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> parse_yolo11(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__RKNN_YOLO_HPP
