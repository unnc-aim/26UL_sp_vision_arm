#include <rknn_api.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
std::vector<unsigned char> load_file(const std::string & path)
{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Cannot open file: " + path);
  auto sz = ifs.tellg();
  std::vector<unsigned char> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  ifs.read(reinterpret_cast<char *>(buf.data()), sz);
  return buf;
}

void print_tensor_attr(const char * tag, const rknn_tensor_attr & a)
{
  std::cout << "  " << tag << "[" << a.index << "] name=" << a.name << " dims=[";
  for (uint32_t i = 0; i < a.n_dims; ++i) {
    std::cout << a.dims[i] << (i + 1 < a.n_dims ? "," : "");
  }
  std::cout << "] fmt=" << a.fmt << " type=" << a.type << "\n";
}
}  // namespace

int main(int argc, char ** argv)
{
  std::string model_path = "/usr/share/model/RK3588/mobilenet_v1.rknn";
  int iterations = 100;
  int num_threads = 3;

  if (argc > 1) model_path = argv[1];
  if (argc > 2) iterations = std::stoi(argv[2]);
  if (argc > 3) num_threads = std::stoi(argv[3]);

  std::cout << "[RKNN Bench] model=" << model_path << " iters=" << iterations
            << " threads=" << num_threads << "\n";

  auto data = load_file(model_path);
  rknn_context base_ctx = 0;
  int ret = rknn_init(&base_ctx, data.data(), static_cast<uint32_t>(data.size()), 0, nullptr);
  if (ret < 0) {
    std::cerr << "rknn_init failed: " << ret << "\n";
    return 1;
  }

  rknn_sdk_version ver{};
  if (rknn_query(base_ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) == 0) {
    std::cout << "  SDK api_version=" << ver.api_version << " drv_version=" << ver.drv_version
              << "\n";
  }

  rknn_input_output_num io_num{};
  rknn_query(base_ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  std::cout << "  n_input=" << io_num.n_input << " n_output=" << io_num.n_output << "\n";

  rknn_tensor_attr in_attr{};
  in_attr.index = 0;
  rknn_query(base_ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
  print_tensor_attr("IN", in_attr);

  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    rknn_tensor_attr out_attr{};
    out_attr.index = i;
    rknn_query(base_ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    print_tensor_attr("OUT", out_attr);
  }

  uint32_t in_h = (in_attr.fmt == RKNN_TENSOR_NCHW) ? in_attr.dims[2] : in_attr.dims[1];
  uint32_t in_w = (in_attr.fmt == RKNN_TENSOR_NCHW) ? in_attr.dims[3] : in_attr.dims[2];
  uint32_t in_c = (in_attr.fmt == RKNN_TENSOR_NCHW) ? in_attr.dims[1] : in_attr.dims[3];
  std::vector<uint8_t> dummy(in_h * in_w * in_c, 128);

  // Single-core benchmark
  rknn_set_core_mask(base_ctx, RKNN_NPU_CORE_0);
  auto run_once = [&](rknn_context ctx) {
    rknn_input inputs[1]{};
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = static_cast<uint32_t>(dummy.size());
    inputs[0].buf = dummy.data();
    rknn_inputs_set(ctx, 1, inputs);
    rknn_run(ctx, nullptr);
    std::vector<rknn_output> outputs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::memset(&outputs[i], 0, sizeof(rknn_output));
      outputs[i].index = i;
      outputs[i].want_float = 1;
    }
    rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
  };

  for (int i = 0; i < 5; ++i) run_once(base_ctx);  // warmup

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) run_once(base_ctx);
  auto t1 = std::chrono::steady_clock::now();
  double single_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
  std::cout << "[Single Core 0] avg latency = " << single_ms << " ms (" << (1000.0 / single_ms)
            << " FPS)\n";

  // Multi-core benchmark using rknn_dup_context
  const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
  std::vector<rknn_context> ctxs(num_threads, 0);
  ctxs[0] = base_ctx;
  for (int t = 1; t < num_threads; ++t) {
    ret = rknn_dup_context(&base_ctx, &ctxs[t]);
    if (ret < 0) {
      std::cerr << "rknn_dup_context failed: " << ret << "\n";
      return 1;
    }
  }
  for (int t = 0; t < num_threads; ++t) {
    rknn_set_core_mask(ctxs[t], masks[t % 3]);
  }

  std::atomic<int> counter{0};
  auto mt0 = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  for (int t = 0; t < num_threads; ++t) {
    workers.emplace_back([&, t]() {
      while (counter.fetch_add(1) < iterations) {
        run_once(ctxs[t]);
      }
    });
  }
  for (auto & w : workers) w.join();
  auto mt1 = std::chrono::steady_clock::now();
  double total_ms = std::chrono::duration<double, std::milli>(mt1 - mt0).count();
  std::cout << "[" << num_threads << " Cores Parallel] throughput = "
            << (iterations * 1000.0 / total_ms) << " FPS (total " << total_ms << " ms for "
            << iterations << " frames)\n";

  for (int t = 1; t < num_threads; ++t) rknn_destroy(ctxs[t]);
  rknn_destroy(base_ctx);
  return 0;
}
