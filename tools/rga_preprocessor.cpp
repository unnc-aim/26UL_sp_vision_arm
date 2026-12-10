#include "rga_preprocessor.hpp"

#include <algorithm>
#include <cstring>

#include "tools/logger.hpp"

#ifdef SP_VISION_USE_RGA
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tools
{

RgaPreprocessor::~RgaPreprocessor()
{
#ifdef SP_VISION_USE_RGA
  release_buffers();
#endif
}

#ifdef SP_VISION_USE_RGA
int RgaPreprocessor::alloc_dma_buf(size_t size, void ** vaddr)
{
  int heap_fd = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  if (heap_fd < 0) return -1;

  struct dma_heap_allocation_data alloc{};
  alloc.len = size;
  alloc.fd_flags = O_RDWR | O_CLOEXEC;
  if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0) {
    close(heap_fd);
    return -1;
  }
  close(heap_fd);

  void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, alloc.fd, 0);
  if (ptr == MAP_FAILED) {
    close(alloc.fd);
    return -1;
  }
  *vaddr = ptr;
  return static_cast<int>(alloc.fd);
}

void RgaPreprocessor::release_buffers()
{
  if (src_handle_) {
    releasebuffer_handle(src_handle_);
    src_handle_ = 0;
  }
  if (dst_handle_) {
    releasebuffer_handle(dst_handle_);
    dst_handle_ = 0;
  }
  if (src_vaddr_) {
    munmap(src_vaddr_, src_bytes_);
    src_vaddr_ = nullptr;
  }
  if (dst_vaddr_) {
    munmap(dst_vaddr_, dst_bytes_);
    dst_vaddr_ = nullptr;
  }
  if (src_fd_ >= 0) {
    close(src_fd_);
    src_fd_ = -1;
  }
  if (dst_fd_ >= 0) {
    close(dst_fd_);
    dst_fd_ = -1;
  }
  src_w_ = src_h_ = dst_w_ = dst_h_ = 0;
  src_bytes_ = dst_bytes_ = 0;
}

bool RgaPreprocessor::ensure_buffers(int src_w, int src_h, int dst_w, int dst_h)
{
  if (rga_disabled_) return false;
  if (
    src_fd_ >= 0 && dst_fd_ >= 0 && src_w_ == src_w && src_h_ == src_h && dst_w_ == dst_w &&
    dst_h_ == dst_h) {
    return true;
  }

  release_buffers();

  const size_t s_bytes = static_cast<size_t>(src_w) * src_h * 3;
  const size_t d_bytes = static_cast<size_t>(dst_w) * dst_h * 3;

  src_fd_ = alloc_dma_buf(s_bytes, &src_vaddr_);
  dst_fd_ = alloc_dma_buf(d_bytes, &dst_vaddr_);
  if (src_fd_ < 0 || dst_fd_ < 0) {
    tools::logger()->warn("[RgaPreprocessor] DMA-BUF allocation failed, falling back to OpenCV CPU");
    release_buffers();
    rga_disabled_ = true;
    return false;
  }

  src_bytes_ = s_bytes;
  dst_bytes_ = d_bytes;
  src_handle_ = importbuffer_fd(src_fd_, static_cast<int>(src_bytes_));
  dst_handle_ = importbuffer_fd(dst_fd_, static_cast<int>(dst_bytes_));
  if (!src_handle_ || !dst_handle_) {
    tools::logger()->warn("[RgaPreprocessor] importbuffer_fd failed, falling back to OpenCV CPU");
    release_buffers();
    rga_disabled_ = true;
    return false;
  }

  src_w_ = src_w;
  src_h_ = src_h;
  dst_w_ = dst_w;
  dst_h_ = dst_h;
  std::memset(dst_vaddr_, 0, dst_bytes_);
  tools::logger()->info(
    "[RgaPreprocessor] DMA-BUF ready: {}x{} -> {}x{}", src_w_, src_h_, dst_w_, dst_h_);
  return true;
}
#endif

uint8_t * RgaPreprocessor::process(
  const cv::Mat & src_bgr, int dst_w, int dst_h, bool to_rgb, double & out_scale)
{
  const double x_scale = static_cast<double>(dst_h) / src_bgr.rows;
  const double y_scale = static_cast<double>(dst_w) / src_bgr.cols;
  out_scale = std::min(x_scale, y_scale);
  const int h = static_cast<int>(src_bgr.rows * out_scale);
  const int w = static_cast<int>(src_bgr.cols * out_scale);

#ifdef SP_VISION_USE_RGA
  const bool aligned =
    src_bgr.isContinuous() && src_bgr.type() == CV_8UC3 && (src_bgr.cols % 16 == 0) &&
    (src_bgr.rows % 2 == 0) && (dst_w % 16 == 0) && (dst_h % 2 == 0) && (w % 2 == 0) &&
    (h % 2 == 0);

  if (aligned && ensure_buffers(src_bgr.cols, src_bgr.rows, dst_w, dst_h)) {
    std::memcpy(src_vaddr_, src_bgr.data, src_bytes_);
    if (w < dst_w || h < dst_h) {
      std::memset(dst_vaddr_, 0, dst_bytes_);
    }

    rga_buffer_t sb = wrapbuffer_handle(src_handle_, src_w_, src_h_, RK_FORMAT_BGR_888);
    rga_buffer_t db = wrapbuffer_handle(
      dst_handle_, dst_w_, dst_h_, to_rgb ? RK_FORMAT_RGB_888 : RK_FORMAT_BGR_888);
    im_rect srect = {0, 0, src_w_, src_h_};
    im_rect drect = {0, 0, w, h};
    IM_STATUS st = improcess(sb, db, {}, srect, drect, {}, IM_SYNC);
    if (st == IM_STATUS_SUCCESS) {
      rga_active_ = true;
      return static_cast<uint8_t *>(dst_vaddr_);
    }
    tools::logger()->warn(
      "[RgaPreprocessor] improcess failed ({}), falling back to OpenCV", imStrError(st));
  }
#endif

  rga_active_ = false;
  fallback_buf_.create(dst_h, dst_w, CV_8UC3);
  if (w < dst_w || h < dst_h) {
    fallback_buf_.setTo(cv::Scalar(0, 0, 0));
  }
  cv::Mat resized;
  cv::resize(src_bgr, resized, {w, h});
  if (to_rgb) {
    cv::cvtColor(resized, fallback_buf_(cv::Rect(0, 0, w, h)), cv::COLOR_BGR2RGB);
  } else {
    resized.copyTo(fallback_buf_(cv::Rect(0, 0, w, h)));
  }
  return fallback_buf_.data;
}

}  // namespace tools
