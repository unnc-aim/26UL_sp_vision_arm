#ifndef TOOLS__RGA_PREPROCESSOR_HPP
#define TOOLS__RGA_PREPROCESSOR_HPP

#include <cstdint>
#include <opencv2/opencv.hpp>

#ifdef SP_VISION_USE_RGA
#include <cstddef>
#include <rga/im2d.h>
#include <rga/rga.h>
#endif

namespace tools
{

class RgaPreprocessor
{
public:
  RgaPreprocessor() = default;
  ~RgaPreprocessor();

  RgaPreprocessor(const RgaPreprocessor &) = delete;
  RgaPreprocessor & operator=(const RgaPreprocessor &) = delete;

  // Letterbox resize BGR src -> RGB/BGR dst (dst_w x dst_h, uint8 NHWC).
  // Returns pointer to contiguous uint8 buffer (dst_w * dst_h * 3) valid until next call.
  uint8_t * process(
    const cv::Mat & src_bgr, int dst_w, int dst_h, bool to_rgb, double & out_scale);

  bool using_rga() const { return rga_active_; }

private:
  bool rga_active_{false};
  cv::Mat fallback_buf_;

#ifdef SP_VISION_USE_RGA
  bool ensure_buffers(int src_w, int src_h, int dst_w, int dst_h);
  void release_buffers();
  static int alloc_dma_buf(size_t size, void ** vaddr);

  int src_w_{0}, src_h_{0};
  int dst_w_{0}, dst_h_{0};
  int src_fd_{-1}, dst_fd_{-1};
  void * src_vaddr_{nullptr};
  void * dst_vaddr_{nullptr};
  size_t src_bytes_{0}, dst_bytes_{0};
  rga_buffer_handle_t src_handle_{0};
  rga_buffer_handle_t dst_handle_{0};
  bool rga_disabled_{false};
#endif
};

}  // namespace tools

#endif  // TOOLS__RGA_PREPROCESSOR_HPP
