#include "mt_detector.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "tools/logger.hpp"
#include "tools/rga_preprocessor.hpp"

namespace auto_aim
{
namespace multithread
{
namespace
{
std::vector<unsigned char> load_binary_file(const std::string & path)
{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Failed to open RKNN model file: " + path);
  auto sz = ifs.tellg();
  std::vector<unsigned char> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  ifs.read(reinterpret_cast<char *>(buf.data()), sz);
  return buf;
}
}  // namespace

MultiThreadDetector::MultiThreadDetector(const std::string & config_path, bool debug)
: postprocessor_(config_path, debug, false)
{
  auto yaml = YAML::LoadFile(config_path);
  const std::string & model_path = postprocessor_.model_path();
  rknn_input_rgb_ = postprocessor_.input_rgb();

  int num_workers = yaml["rknn_num_threads"] ? yaml["rknn_num_threads"].as<int>() : 3;
  num_workers = std::max(1, std::min(3, num_workers));

  auto data = load_binary_file(model_path);
  rknn_ctxs_.resize(num_workers, 0);
  int ret = rknn_init(&rknn_ctxs_[0], data.data(), static_cast<uint32_t>(data.size()), 0, nullptr);
  if (ret < 0) {
    throw std::runtime_error("MultiThreadDetector rknn_init failed: " + std::to_string(ret));
  }

  rknn_tensor_attr in_attr{};
  in_attr.index = 0;
  rknn_query(rknn_ctxs_[0], RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
  if (in_attr.fmt == RKNN_TENSOR_NCHW) {
    rknn_in_c_ = static_cast<int>(in_attr.dims[1]);
    rknn_in_h_ = static_cast<int>(in_attr.dims[2]);
    rknn_in_w_ = static_cast<int>(in_attr.dims[3]);
  } else {
    rknn_in_h_ = static_cast<int>(in_attr.dims[1]);
    rknn_in_w_ = static_cast<int>(in_attr.dims[2]);
    rknn_in_c_ = static_cast<int>(in_attr.dims[3]);
  }

  rknn_tensor_attr out_attr{};
  out_attr.index = 0;
  rknn_query(rknn_ctxs_[0], RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
  rknn_out_dim1_ = static_cast<int>(out_attr.dims[1]);
  rknn_out_dim2_ = static_cast<int>(out_attr.dims[2]);

  const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
  rknn_set_core_mask(rknn_ctxs_[0], masks[0]);
  for (int i = 1; i < num_workers; ++i) {
    ret = rknn_dup_context(&rknn_ctxs_[0], &rknn_ctxs_[i]);
    if (ret < 0) {
      throw std::runtime_error("MultiThreadDetector rknn_dup_context failed: " + std::to_string(ret));
    }
    rknn_set_core_mask(rknn_ctxs_[i], masks[i % 3]);
  }

  for (int i = 0; i < num_workers; ++i) {
    rknn_workers_.emplace_back(&MultiThreadDetector::rknn_worker_loop, this, i);
  }
  tools::logger()->info(
    "[MultiThreadDetector] RKNN NPU initialized with {} workers ({}x{}, model={})", num_workers,
    rknn_in_w_, rknn_in_h_, model_path);
}

MultiThreadDetector::~MultiThreadDetector()
{
  stop();
  for (auto & w : rknn_workers_) {
    if (w.joinable()) w.join();
  }
  for (size_t i = rknn_ctxs_.size(); i > 0; --i) {
    if (rknn_ctxs_[i - 1] != 0) rknn_destroy(rknn_ctxs_[i - 1]);
  }
  rknn_ctxs_.clear();
}

void MultiThreadDetector::stop()
{
  rknn_stop_.store(true);
  job_cv_.notify_all();
  result_cv_.notify_all();
}

void MultiThreadDetector::rknn_worker_loop(int worker_id)
{
  rknn_context ctx = rknn_ctxs_[worker_id];
  tools::RgaPreprocessor preproc;
  while (true) {
    RknnJob job;
    {
      std::unique_lock<std::mutex> lk(job_mtx_);
      job_cv_.wait(lk, [&] { return rknn_stop_.load() || !job_queue_.empty(); });
      if (rknn_stop_.load() && job_queue_.empty()) break;
      job = std::move(job_queue_.front());
      job_queue_.pop_front();
    }

    double scale = 1.0;
    uint8_t * input_buf = preproc.process(job.img, rknn_in_w_, rknn_in_h_, rknn_input_rgb_, scale);

    rknn_input inputs[1]{};
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = static_cast<uint32_t>(rknn_in_w_ * rknn_in_h_ * rknn_in_c_);
    inputs[0].buf = input_buf;

    cv::Mat output_copy;
    if (rknn_inputs_set(ctx, 1, inputs) >= 0 && rknn_run(ctx, nullptr) >= 0) {
      rknn_output outputs[1]{};
      outputs[0].index = 0;
      outputs[0].want_float = 1;
      if (rknn_outputs_get(ctx, 1, outputs, nullptr) >= 0) {
        cv::Mat out_mat(rknn_out_dim1_, rknn_out_dim2_, CV_32F, outputs[0].buf);
        output_copy = out_mat.clone();
        rknn_outputs_release(ctx, 1, outputs);
      }
    }

    {
      std::lock_guard<std::mutex> lk(result_mtx_);
      ready_results_[job.seq] = {std::move(job.img), std::move(output_copy), scale, job.t};
    }
    result_cv_.notify_all();
  }
}

void MultiThreadDetector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  std::lock_guard<std::mutex> lk(job_mtx_);
  if (job_queue_.size() >= 16) {
    tools::logger()->debug("[MultiThreadDetector] RKNN job queue full, dropping oldest");
    job_queue_.pop_front();
  }
  job_queue_.push_back({next_push_seq_++, std::move(img), t});
  job_cv_.notify_one();
}

std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> MultiThreadDetector::pop()
{
  RknnResult res;
  {
    std::unique_lock<std::mutex> lk(result_mtx_);
    result_cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
      return rknn_stop_.load() || !ready_results_.empty();
    });
    if (ready_results_.empty()) return {std::list<Armor>{}, std::chrono::steady_clock::now()};
    auto it = ready_results_.begin();
    res = std::move(it->second);
    next_pop_seq_ = it->first + 1;
    ready_results_.erase(it);
  }
  if (res.output.empty()) return {std::list<Armor>{}, res.t};
  auto armors = postprocessor_.postprocess(res.scale, res.output, res.img, 0);
  return {std::move(armors), res.t};
}

std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point>
MultiThreadDetector::debug_pop()
{
  RknnResult res;
  {
    std::unique_lock<std::mutex> lk(result_mtx_);
    result_cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
      return rknn_stop_.load() || !ready_results_.empty();
    });
    if (ready_results_.empty()) {
      return {cv::Mat(), std::list<Armor>{}, std::chrono::steady_clock::now()};
    }
    auto it = ready_results_.begin();
    res = std::move(it->second);
    next_pop_seq_ = it->first + 1;
    ready_results_.erase(it);
  }
  std::list<Armor> armors;
  if (!res.output.empty()) {
    armors = postprocessor_.postprocess(res.scale, res.output, res.img, 0);
  }
  return {std::move(res.img), std::move(armors), res.t};
}

}  // namespace multithread
}  // namespace auto_aim
