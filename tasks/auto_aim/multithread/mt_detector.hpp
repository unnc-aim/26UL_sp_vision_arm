#ifndef AUTO_AIM__MT_DETECTOR_HPP
#define AUTO_AIM__MT_DETECTOR_HPP

#include <rknn_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "tasks/auto_aim/yolos/rknn_yolo.hpp"

namespace auto_aim
{
namespace multithread
{

class MultiThreadDetector
{
public:
  /* 
    读取配置文件，把模型加载进NPU。
    复制出3份 NPU 上下文
    直接启动3个后台线程
  */
  MultiThreadDetector(const std::string & config_path, bool debug = false);
  ~MultiThreadDetector();

  // 将采集的图片分配给空闲的NPU线程
  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  void stop();

  // 取处理后的图片，用于后续的PnP和EKF解算
  std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> pop();

  // 多返回一个原始图片，用于调试
  std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point> debug_pop();

private:
  struct RknnJob
  {
    uint64_t seq{0};
    cv::Mat img;
    std::chrono::steady_clock::time_point t;
  };
  struct RknnResult
  {
    cv::Mat img;
    cv::Mat output;
    double scale{1.0};
    std::chrono::steady_clock::time_point t;
  };

  void rknn_worker_loop(int worker_id);

  // Postprocess-only RknnYolo (init_context=false, zero duplicate NPU context)
  RknnYolo postprocessor_;

  std::vector<rknn_context> rknn_ctxs_;
  std::vector<std::thread> rknn_workers_;   // 管理三个线程，分别代表NPU的0，1，2三个核
  int rknn_in_w_{640};
  int rknn_in_h_{480};
  int rknn_in_c_{3};
  bool rknn_input_rgb_{true};
  int rknn_out_dim1_{0};
  int rknn_out_dim2_{0};

  std::atomic<bool> rknn_stop_{false};
  uint64_t next_push_seq_{0};
  uint64_t next_pop_seq_{0};

  std::mutex job_mtx_;
  std::condition_variable job_cv_;
  std::list<RknnJob> job_queue_;

  std::mutex result_mtx_;
  std::condition_variable result_cv_;
  std::map<uint64_t, RknnResult> ready_results_;
};

}  // namespace multithread
}  // namespace auto_aim

#endif  // AUTO_AIM__MT_DETECTOR_HPP
