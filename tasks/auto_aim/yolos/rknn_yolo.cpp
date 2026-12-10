#include "rknn_yolo.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
std::vector<unsigned char> load_binary_file(const std::string & path)
{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Failed to open RKNN model file: " + path);
  }
  const auto size = ifs.tellg();
  if (size <= 0) {
    throw std::runtime_error("RKNN model file is empty: " + path);
  }
  std::vector<unsigned char> buffer(static_cast<size_t>(size));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char *>(buffer.data()), size)) {
    throw std::runtime_error("Failed to read RKNN model file: " + path);
  }
  return buffer;
}

rknn_core_mask parse_core_mask(const std::string & core_str)
{
  if (core_str == "0" || core_str == "core0") return RKNN_NPU_CORE_0;
  if (core_str == "1" || core_str == "core1") return RKNN_NPU_CORE_1;
  if (core_str == "2" || core_str == "core2") return RKNN_NPU_CORE_2;
  if (core_str == "0_1") return RKNN_NPU_CORE_0_1;
  if (core_str == "0_1_2" || core_str == "all") return RKNN_NPU_CORE_0_1_2;
  return RKNN_NPU_CORE_AUTO;
}
}  // namespace

RknnYolo::RknnYolo(const std::string & config_path, bool debug, bool init_context)
: config_path_(config_path), debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  yolo_name_ = yaml["yolo_name"] ? yaml["yolo_name"].as<std::string>() : "yolov8";
  if (yaml["rknn_model_path"]) {
    model_path_ = yaml["rknn_model_path"].as<std::string>();
  } else if (yaml[yolo_name_ + "_rknn_model_path"]) {
    model_path_ = yaml[yolo_name_ + "_rknn_model_path"].as<std::string>();
  } else {
    throw std::runtime_error(
      "Missing 'rknn_model_path' (or '" + yolo_name_ + "_rknn_model_path') in " + config_path);
  }

  if (yolo_name_.find("yolo11") != std::string::npos) {
    model_type_ = ModelType::YOLO11;
  } else if (yolo_name_.find("yolov8") != std::string::npos) {
    model_type_ = ModelType::YOLOV8;
  } else {
    model_type_ = ModelType::YOLOV5;
  }

  min_confidence_ = yaml["min_confidence"] ? yaml["min_confidence"].as<double>() : 0.5;
  use_roi_ = yaml["use_roi"] ? yaml["use_roi"].as<bool>() : false;
  use_traditional_ = yaml["use_traditional"] ? yaml["use_traditional"].as<bool>() : false;
  input_rgb_ = yaml["rknn_input_rgb"] ? yaml["rknn_input_rgb"].as<bool>() : true;

  if (yaml["roi"]) {
    int x = yaml["roi"]["x"].as<int>();
    int y = yaml["roi"]["y"].as<int>();
    int width = yaml["roi"]["width"].as<int>();
    int height = yaml["roi"]["height"].as<int>();
    roi_ = cv::Rect(x, y, width, height);
    offset_ = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
  }

  if (!init_context) {
    return;
  }

  auto model_data = load_binary_file(model_path_);
  int ret =
    rknn_init(&ctx_, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr);
  if (ret < 0) {
    throw std::runtime_error("rknn_init failed with error code: " + std::to_string(ret));
  }

  std::string core_str = yaml["rknn_core_mask"] ? yaml["rknn_core_mask"].as<std::string>() : "auto";
  ret = rknn_set_core_mask(ctx_, parse_core_mask(core_str));
  if (ret < 0) {
    tools::logger()->warn("rknn_set_core_mask({}) failed: {}", core_str, ret);
  }

  ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
  if (ret < 0 || io_num_.n_input < 1 || io_num_.n_output < 1) {
    rknn_destroy(ctx_);
    ctx_ = 0;
    throw std::runtime_error("rknn_query(IN_OUT_NUM) failed: " + std::to_string(ret));
  }

  input_attrs_.resize(io_num_.n_input);
  for (uint32_t i = 0; i < io_num_.n_input; ++i) {
    std::memset(&input_attrs_[i], 0, sizeof(rknn_tensor_attr));
    input_attrs_[i].index = i;
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
    if (ret < 0) {
      rknn_destroy(ctx_);
      ctx_ = 0;
      throw std::runtime_error("rknn_query(INPUT_ATTR) failed: " + std::to_string(ret));
    }
  }

  if (input_attrs_[0].fmt == RKNN_TENSOR_NCHW) {
    input_c_ = static_cast<int>(input_attrs_[0].dims[1]);
    input_h_ = static_cast<int>(input_attrs_[0].dims[2]);
    input_w_ = static_cast<int>(input_attrs_[0].dims[3]);
  } else {
    input_h_ = static_cast<int>(input_attrs_[0].dims[1]);
    input_w_ = static_cast<int>(input_attrs_[0].dims[2]);
    input_c_ = static_cast<int>(input_attrs_[0].dims[3]);
  }

  output_attrs_.resize(io_num_.n_output);
  for (uint32_t i = 0; i < io_num_.n_output; ++i) {
    std::memset(&output_attrs_[i], 0, sizeof(rknn_tensor_attr));
    output_attrs_[i].index = i;
    ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
    if (ret < 0) {
      rknn_destroy(ctx_);
      ctx_ = 0;
      throw std::runtime_error("rknn_query(OUTPUT_ATTR) failed: " + std::to_string(ret));
    }
  }

  tools::logger()->info(
    "RknnYolo initialized: model={}, type={}, input={}x{}x{}, outputs={}, core_mask={}",
    model_path_, yolo_name_, input_w_, input_h_, input_c_, io_num_.n_output, core_str);
}

RknnYolo::~RknnYolo()
{
  if (ctx_ != 0) {
    rknn_destroy(ctx_);
    ctx_ = 0;
  }
}

Detector & RknnYolo::ensure_detector()
{
  if (!detector_) {
    detector_ = std::make_unique<Detector>(config_path_, false);
  }
  return *detector_;
}

Classifier & RknnYolo::ensure_classifier()
{
  if (!classifier_) {
    classifier_ = std::make_unique<Classifier>(config_path_);
  }
  return *classifier_;
}

std::list<Armor> RknnYolo::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty() || ctx_ == 0) {
    if (raw_img.empty()) tools::logger()->warn("Empty img!, camera drop!");
    return {};
  }

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) roi_.width = raw_img.cols;
    if (roi_.height == -1) roi_.height = raw_img.rows;
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  double scale = 1.0;
  uint8_t * input_buf = preproc_.process(bgr_img, input_w_, input_h_, input_rgb_, scale);

  rknn_input inputs[1]{};
  inputs[0].index = 0;
  inputs[0].type = RKNN_TENSOR_UINT8;
  inputs[0].fmt = RKNN_TENSOR_NHWC;
  inputs[0].size = static_cast<uint32_t>(input_w_ * input_h_ * input_c_);
  inputs[0].buf = input_buf;

  int ret = rknn_inputs_set(ctx_, 1, inputs);
  if (ret < 0) {
    tools::logger()->error("rknn_inputs_set failed: {}", ret);
    return {};
  }

  ret = rknn_run(ctx_, nullptr);
  if (ret < 0) {
    tools::logger()->error("rknn_run failed: {}", ret);
    return {};
  }

  rknn_output outputs[1]{};
  outputs[0].index = 0;
  outputs[0].want_float = 1;

  ret = rknn_outputs_get(ctx_, 1, outputs, nullptr);
  if (ret < 0) {
    tools::logger()->error("rknn_outputs_get failed: {}", ret);
    return {};
  }

  const int dim1 = static_cast<int>(output_attrs_[0].dims[1]);
  const int dim2 = static_cast<int>(output_attrs_[0].dims[2]);
  cv::Mat output_mat(dim1, dim2, CV_32F, outputs[0].buf);
  cv::Mat output_copy = output_mat.clone();
  rknn_outputs_release(ctx_, 1, outputs);

  return postprocess(scale, output_copy, raw_img, frame_count);
}

std::list<Armor> RknnYolo::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  if (output.rows == 21) {
    return parse_yolov8_21ch(scale, output, bgr_img, frame_count);
  }
  if (model_type_ == ModelType::YOLO11 || output.rows == 50) {
    return parse_yolo11(scale, output, bgr_img, frame_count);
  }
  if (model_type_ == ModelType::YOLOV8 || output.rows == 14) {
    return parse_yolov8(scale, output, bgr_img, frame_count);
  }
  return parse_yolov5(scale, output, bgr_img, frame_count);
}

std::list<Armor> RknnYolo::parse_yolov5(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < output.rows; r++) {
    double score = sigmoid(output.at<float>(r, 8));
    if (score < score_threshold_) continue;

    cv::Mat color_scores = output.row(r).colRange(9, 13);
    cv::Mat classes_scores = output.row(r).colRange(13, 22);
    cv::Point class_id, color_id;
    double score_color = 0.0, score_num = 0.0;
    cv::minMaxLoc(classes_scores, nullptr, &score_num, nullptr, &class_id);
    cv::minMaxLoc(color_scores, nullptr, &score_color, nullptr, &color_id);

    std::vector<cv::Point2f> armor_key_points = {
      cv::Point2f(output.at<float>(r, 0) / scale, output.at<float>(r, 1) / scale),
      cv::Point2f(output.at<float>(r, 6) / scale, output.at<float>(r, 7) / scale),
      cv::Point2f(output.at<float>(r, 4) / scale, output.at<float>(r, 5) / scale),
      cv::Point2f(output.at<float>(r, 2) / scale, output.at<float>(r, 3) / scale),
    };

    float min_x = armor_key_points[0].x, max_x = armor_key_points[0].x;
    float min_y = armor_key_points[0].y, max_y = armor_key_points[0].y;
    for (size_t i = 1; i < armor_key_points.size(); ++i) {
      min_x = std::min(min_x, armor_key_points[i].x);
      max_x = std::max(max_x, armor_key_points[i].x);
      min_y = std::min(min_y, armor_key_points[i].y);
      max_y = std::max(max_y, armor_key_points[i].y);
    }

    color_ids.emplace_back(color_id.x);
    num_ids.emplace_back(class_id.x);
    boxes.emplace_back(
      static_cast<int>(min_x), static_cast<int>(min_y), static_cast<int>(max_x - min_x),
      static_cast<int>(max_y - min_y));
    confidences.emplace_back(static_cast<float>(score));
    armors_key_points.emplace_back(std::move(armor_key_points));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    if (use_roi_) {
      armors.emplace_back(
        color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it) || !check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    if (use_traditional_) ensure_detector().detect(*it, bgr_img);
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);
  return armors;
}

std::list<Armor> RknnYolo::parse_yolov8(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  cv::transpose(output, output);

  constexpr int class_num = 2;
  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < output.rows; r++) {
    auto xywh = output.row(r).colRange(0, 4);
    auto scores = output.row(r).colRange(4, 4 + class_num);
    auto one_key_points = output.row(r).colRange(4 + class_num, 14);

    double score = 0.0;
    cv::Point max_point;
    cv::minMaxLoc(scores, nullptr, &score, nullptr, &max_point);
    if (score < score_threshold_) continue;

    float x = xywh.at<float>(0), y = xywh.at<float>(1);
    float w = xywh.at<float>(2), h = xywh.at<float>(3);
    int left = static_cast<int>((x - 0.5f * w) / scale);
    int top = static_cast<int>((y - 0.5f * h) / scale);
    int width = static_cast<int>(w / scale);
    int height = static_cast<int>(h / scale);

    std::vector<cv::Point2f> armor_key_points;
    for (int i = 0; i < 4; i++) {
      armor_key_points.emplace_back(
        one_key_points.at<float>(0, i * 2 + 0) / scale,
        one_key_points.at<float>(0, i * 2 + 1) / scale);
    }
    ids.emplace_back(max_point.x);
    confidences.emplace_back(static_cast<float>(score));
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(armor_key_points));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    sort_keypoints(armors_key_points[i]);
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  for (auto it = armors.begin(); it != armors.end();) {
    it->pattern = get_pattern(bgr_img, *it);
    ensure_classifier().classify(*it);
    if (!check_name(*it) || !check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);
  return armors;
}

std::list<Armor> RknnYolo::parse_yolov8_21ch(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  // SZURPVision Infantry-v8n [21, 6300] -> transpose to [6300, 21]
  // [0..3]: color scores (blue, red, white, purple)
  // [4..12]: 9 armor class scores
  // [13..20]: 4 keypoints (tl, bl, br, tr) -> map to sp_vision (tl, tr, br, bl)
  cv::transpose(output, output);

  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < output.rows; ++r) {
    cv::Mat color_scores = output.row(r).colRange(0, 4);
    cv::Mat class_scores = output.row(r).colRange(4, 13);
    cv::Point color_pt, class_pt;
    double score_color = 0.0, score_num = 0.0;
    cv::minMaxLoc(color_scores, nullptr, &score_color, nullptr, &color_pt);
    cv::minMaxLoc(class_scores, nullptr, &score_num, nullptr, &class_pt);

    const double score = std::min(score_color, score_num);
    if (score < min_confidence_) continue;

    std::vector<cv::Point2f> kpts = {
      cv::Point2f(output.at<float>(r, 13) / scale, output.at<float>(r, 14) / scale),
      cv::Point2f(output.at<float>(r, 19) / scale, output.at<float>(r, 20) / scale),
      cv::Point2f(output.at<float>(r, 17) / scale, output.at<float>(r, 18) / scale),
      cv::Point2f(output.at<float>(r, 15) / scale, output.at<float>(r, 16) / scale),
    };
    sort_keypoints(kpts);

    float min_x = kpts[0].x, max_x = kpts[0].x;
    float min_y = kpts[0].y, max_y = kpts[0].y;
    for (size_t i = 1; i < kpts.size(); ++i) {
      min_x = std::min(min_x, kpts[i].x);
      max_x = std::max(max_x, kpts[i].x);
      min_y = std::min(min_y, kpts[i].y);
      max_y = std::max(max_y, kpts[i].y);
    }

    color_ids.emplace_back(color_pt.x);
    num_ids.emplace_back(class_pt.x);
    boxes.emplace_back(
      static_cast<int>(min_x), static_cast<int>(min_y), static_cast<int>(max_x - min_x),
      static_cast<int>(max_y - min_y));
    confidences.emplace_back(static_cast<float>(score));
    armors_key_points.emplace_back(std::move(kpts));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(
    boxes, confidences, static_cast<float>(min_confidence_), nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    if (use_roi_) {
      armors.emplace_back(
        color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it) || !check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    if (use_traditional_) ensure_detector().detect(*it, bgr_img);
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);
  return armors;
}

std::list<Armor> RknnYolo::parse_yolo11(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  cv::transpose(output, output);

  constexpr int class_num = 38;
  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < output.rows; r++) {
    auto xywh = output.row(r).colRange(0, 4);
    auto scores = output.row(r).colRange(4, 4 + class_num);
    auto one_key_points = output.row(r).colRange(4 + class_num, 50);

    double score = 0.0;
    cv::Point max_point;
    cv::minMaxLoc(scores, nullptr, &score, nullptr, &max_point);
    if (score < score_threshold_) continue;

    float x = xywh.at<float>(0), y = xywh.at<float>(1);
    float w = xywh.at<float>(2), h = xywh.at<float>(3);
    int left = static_cast<int>((x - 0.5f * w) / scale);
    int top = static_cast<int>((y - 0.5f * h) / scale);
    int width = static_cast<int>(w / scale);
    int height = static_cast<int>(h / scale);

    std::vector<cv::Point2f> armor_key_points;
    for (int i = 0; i < 4; i++) {
      armor_key_points.emplace_back(
        one_key_points.at<float>(0, i * 2 + 0) / scale,
        one_key_points.at<float>(0, i * 2 + 1) / scale);
    }
    ids.emplace_back(max_point.x);
    confidences.emplace_back(static_cast<float>(score));
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(armor_key_points));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    sort_keypoints(armors_key_points[i]);
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it) || !check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);
  return armors;
}

bool RknnYolo::check_name(const Armor & armor) const
{
  return armor.name != ArmorName::not_armor && armor.confidence > min_confidence_;
}

bool RknnYolo::check_type(const Armor & armor) const
{
  return (armor.type == ArmorType::small)
           ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
           : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
              armor.name != ArmorName::outpost);
}

cv::Point2f RknnYolo::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center)
{
  return {center.x / bgr_img.cols, center.y / bgr_img.rows};
}

double RknnYolo::sigmoid(double x)
{
  if (x > 0) return 1.0 / (1.0 + std::exp(-x));
  const double exp_x = std::exp(x);
  return exp_x / (1.0 + exp_x);
}

void RknnYolo::sort_keypoints(std::vector<cv::Point2f> & keypoints)
{
  if (keypoints.size() != 4) return;
  std::sort(keypoints.begin(), keypoints.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });
  std::vector<cv::Point2f> top_points = {keypoints[0], keypoints[1]};
  std::vector<cv::Point2f> bottom_points = {keypoints[2], keypoints[3]};
  std::sort(top_points.begin(), top_points.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.x < b.x;
  });
  std::sort(
    bottom_points.begin(), bottom_points.end(),
    [](const cv::Point2f & a, const cv::Point2f & b) { return a.x < b.x; });
  keypoints[0] = top_points[0];
  keypoints[1] = top_points[1];
  keypoints[2] = bottom_points[1];
  keypoints[3] = bottom_points[0];
}

cv::Mat RknnYolo::get_pattern(const cv::Mat & bgr_img, const Armor & armor) const
{
  auto tl = armor.points[0];
  auto tr = armor.points[1];
  auto br = armor.points[2];
  auto bl = armor.points[3];

  auto lt2b = bl - tl;
  auto rt2b = br - tr;
  auto tl1 = (tl + bl) / 2 - lt2b;
  auto bl1 = (tl + bl) / 2 + lt2b;
  auto br1 = (tr + br) / 2 + rt2b;
  auto tr1 = (tr + br) / 2 - rt2b;

  auto tl2tr = tr1 - tl1;
  auto bl2br = br1 - bl1;
  auto tl2 = (tl1 + tr) / 2 - 0.75 * tl2tr;
  auto tr2 = (tl1 + tr) / 2 + 0.75 * tl2tr;
  auto bl2 = (bl1 + br) / 2 - 0.75 * bl2br;
  auto br2 = (bl1 + br) / 2 + 0.75 * bl2br;

  std::vector<cv::Point> points = {tl2, tr2, br2, bl2};
  auto armor_rotaterect = cv::minAreaRect(points);
  cv::Rect boundingBox = armor_rotaterect.boundingRect();
  if (
    boundingBox.x < 0 || boundingBox.y < 0 || boundingBox.x + boundingBox.width > bgr_img.cols ||
    boundingBox.y + boundingBox.height > bgr_img.rows) {
    return {};
  }
  return bgr_img(boundingBox);
}

void RknnYolo::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 0, 255});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }
  if (use_roi_) {
    cv::rectangle(detection, roi_, cv::Scalar(0, 255, 0), 2);
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection", detection);
}

}  // namespace auto_aim
