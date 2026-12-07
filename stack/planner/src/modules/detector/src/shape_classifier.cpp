#include "vision/detector/shape_classifier.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "detector_cuda.hpp"
#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"

#ifdef VISION_HAS_TRT_HEADERS
#include <NvInferRuntime.h>
#endif

namespace vision::detector {
namespace {

namespace fs = std::filesystem;

std::vector<std::string> load_labels(const fs::path& path) {
  std::vector<std::string> out;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    if (!line.empty()) out.push_back(line);
  }
  return out;
}

fs::path resolve_path(const std::string& raw) {
  if (raw.empty()) return {};
  fs::path p(raw);
  std::error_code ec;
  if (fs::exists(p, ec)) return p;
  if (p.is_relative()) {
    const fs::path cfg_dir = default_config_path("picker.yaml").parent_path();
    const fs::path q = cfg_dir / p;
    if (fs::exists(q, ec)) return q;
  }
  return p;
}

/// 将 BGR8 图像转为 128x128 RGB float [0, 1] CHW 排布写入 dst
void preprocess_bgr(const cv::Mat& bgr, int sz, float* dst) {
  cv::Mat resized;
  if (bgr.cols == sz && bgr.rows == sz) {
    resized = bgr;
  } else {
    const int interp = (bgr.cols > sz || bgr.rows > sz) ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(bgr, resized, cv::Size(sz, sz), 0, 0, interp);
  }
  const std::size_t plane = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
  float* ch_r = dst;
  float* ch_g = dst + plane;
  float* ch_b = dst + 2 * plane;
  constexpr float kScale = 1.0f / 255.0f;
  for (int y = 0; y < sz; ++y) {
    const auto* row = resized.ptr<cv::Vec3b>(y);
    const std::size_t off = static_cast<std::size_t>(y) * static_cast<std::size_t>(sz);
    for (int x = 0; x < sz; ++x) {
      ch_b[off + x] = static_cast<float>(row[x][0]) * kScale;
      ch_g[off + x] = static_cast<float>(row[x][1]) * kScale;
      ch_r[off + x] = static_cast<float>(row[x][2]) * kScale;
    }
  }
}

ShapePrediction finalize_prediction(std::vector<float> probs, std::vector<float> embed,
                                    const std::vector<std::string>& labels) {
  ShapePrediction out;
  if (probs.empty()) return out;
  float sum = 0.0f;
  for (float& v : probs) {
    v = std::max(0.0f, v);
    sum += v;
  }
  if (sum > 1e-7f) {
    for (float& v : probs) v /= sum;
  }
  const auto it = std::max_element(probs.begin(), probs.end());
  out.class_id = static_cast<int>(it - probs.begin());
  out.confidence = *it;
  if (out.class_id >= 0 && static_cast<std::size_t>(out.class_id) < labels.size()) {
    out.shape = labels[static_cast<std::size_t>(out.class_id)];
  }
  out.probs = std::move(probs);
  // 保证 embed 单位化
  if (!embed.empty()) {
    double n2 = 0.0;
    for (float v : embed) n2 += static_cast<double>(v) * static_cast<double>(v);
    if (n2 > 1e-12) {
      const float inv = static_cast<float>(1.0 / std::sqrt(n2));
      for (float& v : embed) v *= inv;
    }
    out.embed = std::move(embed);
  }
  return out;
}

#ifdef VISION_HAS_TRT_HEADERS
class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kERROR) log::warn("TensorRT: ", msg);
    else if (s == Severity::kWARNING) log::debug("TensorRT: ", msg);
  }
};

struct CudaApi {
  using MallocFn = int (*)(void**, std::size_t);
  using FreeFn = int (*)(void*);
  using HostAllocFn = int (*)(void**, std::size_t, unsigned int);
  using FreeHostFn = int (*)(void*);
  using HostGetDevPtrFn = int (*)(void**, void*, unsigned int);
  using MemcpyAsyncFn = int (*)(void*, const void*, std::size_t, int, void*);
  using StreamCreateFlagsFn = int (*)(void**, unsigned int);
  using StreamCreateFn = int (*)(void**);
  using StreamSyncFn = int (*)(void*);
  using StreamDestroyFn = int (*)(void*);
  using StreamBeginCaptureFn = int (*)(void*, int);
  using StreamEndCaptureFn = int (*)(void*, void**);
  using GraphInstantiateFlagsFn = int (*)(void**, void*, unsigned long long);
  using GraphLaunchFn = int (*)(void*, void*);
  using GraphDestroyFn = int (*)(void*);
  using GraphExecDestroyFn = int (*)(void*);
  using CreateRuntimeFn = void* (*)(void*, std::int32_t);

  static constexpr int kH2D = 1;
  static constexpr int kD2H = 2;
  static constexpr unsigned int kHostAllocMapped = 2;
  static constexpr unsigned int kStreamNonBlocking = 1;
  static constexpr int kCaptureThreadLocal = 1;

  void* lib_trt = nullptr;
  void* lib_cuda = nullptr;
  CreateRuntimeFn create_runtime = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  HostAllocFn host_alloc = nullptr;
  FreeHostFn free_host = nullptr;
  HostGetDevPtrFn host_get_dev_ptr = nullptr;
  MemcpyAsyncFn memcpy_async = nullptr;
  StreamCreateFlagsFn stream_create_flags = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamSyncFn stream_sync = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamBeginCaptureFn stream_begin_capture = nullptr;
  StreamEndCaptureFn stream_end_capture = nullptr;
  GraphInstantiateFlagsFn graph_instantiate = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;

  bool load() {
    lib_trt = ::dlopen("libnvinfer.so.10", RTLD_NOW | RTLD_LOCAL);
    if (!lib_trt) lib_trt = ::dlopen("libnvinfer.so", RTLD_NOW | RTLD_LOCAL);
    lib_cuda = ::dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
    if (!lib_cuda) lib_cuda = ::dlopen("libcudart.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib_trt || !lib_cuda) return false;
    create_runtime = reinterpret_cast<CreateRuntimeFn>(::dlsym(lib_trt, "createInferRuntime_INTERNAL"));
    malloc_fn = reinterpret_cast<MallocFn>(::dlsym(lib_cuda, "cudaMalloc"));
    free_fn = reinterpret_cast<FreeFn>(::dlsym(lib_cuda, "cudaFree"));
    host_alloc = reinterpret_cast<HostAllocFn>(::dlsym(lib_cuda, "cudaHostAlloc"));
    free_host = reinterpret_cast<FreeHostFn>(::dlsym(lib_cuda, "cudaFreeHost"));
    host_get_dev_ptr = reinterpret_cast<HostGetDevPtrFn>(::dlsym(lib_cuda, "cudaHostGetDevicePointer"));
    memcpy_async = reinterpret_cast<MemcpyAsyncFn>(::dlsym(lib_cuda, "cudaMemcpyAsync"));
    stream_create_flags = reinterpret_cast<StreamCreateFlagsFn>(::dlsym(lib_cuda, "cudaStreamCreateWithFlags"));
    stream_create = reinterpret_cast<StreamCreateFn>(::dlsym(lib_cuda, "cudaStreamCreate"));
    stream_sync = reinterpret_cast<StreamSyncFn>(::dlsym(lib_cuda, "cudaStreamSynchronize"));
    stream_destroy = reinterpret_cast<StreamDestroyFn>(::dlsym(lib_cuda, "cudaStreamDestroy"));
    stream_begin_capture = reinterpret_cast<StreamBeginCaptureFn>(::dlsym(lib_cuda, "cudaStreamBeginCapture"));
    stream_end_capture = reinterpret_cast<StreamEndCaptureFn>(::dlsym(lib_cuda, "cudaStreamEndCapture"));
    graph_instantiate = reinterpret_cast<GraphInstantiateFlagsFn>(::dlsym(lib_cuda, "cudaGraphInstantiateWithFlags"));
    graph_launch = reinterpret_cast<GraphLaunchFn>(::dlsym(lib_cuda, "cudaGraphLaunch"));
    graph_destroy = reinterpret_cast<GraphDestroyFn>(::dlsym(lib_cuda, "cudaGraphDestroy"));
    graph_exec_destroy = reinterpret_cast<GraphExecDestroyFn>(::dlsym(lib_cuda, "cudaGraphExecDestroy"));
    return create_runtime && malloc_fn && free_fn && memcpy_async && stream_create && stream_sync && stream_destroy;
  }

  bool can_graph() const {
    return stream_begin_capture && stream_end_capture && graph_instantiate && graph_launch && graph_destroy &&
           graph_exec_destroy;
  }

  ~CudaApi() {
    if (lib_trt) ::dlclose(lib_trt);
    if (lib_cuda) ::dlclose(lib_cuda);
  }
};
#endif

}  // namespace

struct ShapeClassifier::Impl {
  std::vector<std::string> labels;
  int input_size = 128;
  int max_batch = 16;
  int num_classes = 0;
  int embed_dim = 0;
  bool ready = false;
  mutable std::mutex mu;

#ifdef VISION_HAS_TRT_HEADERS
  CudaApi api;
  TrtLogger trt_logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx;
  std::string in_name;
  std::string probs_name;
  std::string embed_name;
  void* stream = nullptr;
  bool zero_copy = false;
  void* d_in = nullptr;
  void* d_probs = nullptr;
  void* d_embed = nullptr;
  float* h_in_ptr = nullptr;
  float* h_probs_ptr = nullptr;
  float* h_embed_ptr = nullptr;
  mutable std::vector<float> h_in_vec;
  mutable std::vector<float> h_probs_vec;
  mutable std::vector<float> h_embed_vec;
  // 按 batch size 缓存 TensorRT CUDA Graph (消除多次小核启动 CPU 开销)
  mutable std::vector<void*> graph_execs;
  mutable std::vector<int> graph_state;  // 0=未捕获, 1=已捕获, -1=不支持回退 enqueueV3
#ifdef VISION_HAS_CUDA
  cuda::ShapeCropStage* crop_stage = nullptr;
#endif

  ~Impl() {
    if (stream && api.stream_sync) api.stream_sync(stream);
#ifdef VISION_HAS_CUDA
    if (crop_stage) {
      cuda::destroy_shape_crop_stage(crop_stage);
      crop_stage = nullptr;
    }
#endif
    for (void* ge : graph_execs) {
      if (ge && api.graph_exec_destroy) api.graph_exec_destroy(ge);
    }
    if (zero_copy) {
      if (h_in_ptr && api.free_host) api.free_host(h_in_ptr);
      if (h_probs_ptr && api.free_host) api.free_host(h_probs_ptr);
      if (h_embed_ptr && api.free_host) api.free_host(h_embed_ptr);
    } else {
      if (d_in && api.free_fn) api.free_fn(d_in);
      if (d_probs && api.free_fn) api.free_fn(d_probs);
      if (d_embed && api.free_fn) api.free_fn(d_embed);
    }
    if (stream && api.stream_destroy) api.stream_destroy(stream);
    ctx.reset();
    engine.reset();
    runtime.reset();
  }

  bool init_trt(const fs::path& engine_path) {
    if (!api.load()) {
      log::warn("形状分类器: 未找到 libnvinfer.so.10 / libcudart.so.12, 回退几何分类");
      return false;
    }
    std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
    if (!f) {
      log::warn("形状分类器: 打不开 TensorRT 引擎 ", engine_path.string());
      return false;
    }
    const std::streamsize bytes = f.tellg();
    if (bytes <= 0) return false;
    std::vector<char> blob(static_cast<std::size_t>(bytes));
    f.seekg(0);
    if (!f.read(blob.data(), bytes)) return false;

    runtime.reset(static_cast<nvinfer1::IRuntime*>(api.create_runtime(&trt_logger, NV_TENSORRT_VERSION)));
    if (!runtime) return false;
    engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) {
      log::warn("形状分类器: 反序列化 TensorRT 引擎失败 (TensorRT 版本不匹配?): ", engine_path.string());
      return false;
    }
    ctx.reset(engine->createExecutionContext());
    if (!ctx) return false;

    const std::int32_t n_io = engine->getNbIOTensors();
    for (std::int32_t i = 0; i < n_io; ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto mode = engine->getTensorIOMode(name);
      const auto dims = engine->getTensorShape(name);
      if (mode == nvinfer1::TensorIOMode::kINPUT) {
        in_name = name;
        if (dims.nbDims == 4 && dims.d[2] > 0) input_size = static_cast<int>(dims.d[2]);
        const auto max_dims = engine->getProfileShape(name, 0, nvinfer1::OptProfileSelector::kMAX);
        if (max_dims.nbDims == 4 && max_dims.d[0] > 0) {
          max_batch = static_cast<int>(max_dims.d[0]);
        } else if (dims.nbDims == 4 && dims.d[0] > 0) {
          max_batch = static_cast<int>(dims.d[0]);
        }
      } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
        const std::string sname(name);
        const int feat = (dims.nbDims >= 2 && dims.d[1] > 0) ? static_cast<int>(dims.d[1]) : 0;
        if (sname == "probs" || (probs_name.empty() && feat > 0 && feat <= 64)) {
          probs_name = sname;
          num_classes = feat;
        } else if (sname == "embed" || (embed_name.empty() && feat > 64)) {
          embed_name = sname;
          embed_dim = feat;
        }
      }
    }
    if (in_name.empty() || probs_name.empty() || num_classes <= 0) {
      log::warn("形状分类器: TensorRT 引擎输入输出张量不合法");
      return false;
    }
    if (labels.size() != static_cast<std::size_t>(num_classes)) {
      log::warn("形状分类器: 类别表数量 (", labels.size(), ") 与模型输出维数 (", num_classes, ") 不一致");
      return false;
    }

    const std::size_t in_elems = static_cast<std::size_t>(max_batch) * 3 * input_size * input_size;
    const std::size_t probs_elems = static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(num_classes);
    const std::size_t embed_elems = static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(std::max(1, embed_dim));

    const int s_rc = api.stream_create_flags ? api.stream_create_flags(&stream, CudaApi::kStreamNonBlocking)
                                             : api.stream_create(&stream);
    if (s_rc != 0) return false;

    // 优先使用 cudaHostAllocMapped 统一零拷贝内存 (Jetson Orin 免去全部 H2D/D2H cudaMemcpyAsync)
    bool mapped_ok = false;
    if (api.host_alloc && api.free_host && api.host_get_dev_ptr) {
      void* hi = nullptr;
      void* hp = nullptr;
      void* he = nullptr;
      if (api.host_alloc(&hi, in_elems * sizeof(float), CudaApi::kHostAllocMapped) == 0 &&
          api.host_alloc(&hp, probs_elems * sizeof(float), CudaApi::kHostAllocMapped) == 0 &&
          (embed_dim <= 0 || api.host_alloc(&he, embed_elems * sizeof(float), CudaApi::kHostAllocMapped) == 0) &&
          api.host_get_dev_ptr(&d_in, hi, 0) == 0 &&
          api.host_get_dev_ptr(&d_probs, hp, 0) == 0 &&
          (embed_dim <= 0 || api.host_get_dev_ptr(&d_embed, he, 0) == 0)) {
        h_in_ptr = static_cast<float*>(hi);
        h_probs_ptr = static_cast<float*>(hp);
        h_embed_ptr = static_cast<float*>(he);
        zero_copy = true;
        mapped_ok = true;
      } else {
        if (hi) api.free_host(hi);
        if (hp) api.free_host(hp);
        if (he) api.free_host(he);
        d_in = d_probs = d_embed = nullptr;
      }
    }
    if (!mapped_ok) {
      if (api.malloc_fn(&d_in, in_elems * sizeof(float)) != 0 ||
          api.malloc_fn(&d_probs, probs_elems * sizeof(float)) != 0) {
        return false;
      }
      if (embed_dim > 0 && api.malloc_fn(&d_embed, embed_elems * sizeof(float)) != 0) return false;
      h_in_vec.resize(in_elems);
      h_probs_vec.resize(probs_elems);
      if (embed_dim > 0) h_embed_vec.resize(embed_elems);
      h_in_ptr = h_in_vec.data();
      h_probs_ptr = h_probs_vec.data();
      h_embed_ptr = embed_dim > 0 ? h_embed_vec.data() : nullptr;
    }
    graph_execs.assign(static_cast<std::size_t>(max_batch) + 1, nullptr);
    graph_state.assign(static_cast<std::size_t>(max_batch) + 1, 0);
#ifdef VISION_HAS_CUDA
    crop_stage = cuda::create_shape_crop_stage();
#endif

    ready = true;
    log::info("形状分类器已加载 TensorRT 引擎: ", engine_path.filename().string(), " (", num_classes, " 类, ",
              input_size, "x", input_size, ", max_batch=", max_batch,
              embed_dim > 0 ? ", embed=" + std::to_string(embed_dim) : "",
              zero_copy ? ", 零拷贝统一内存" : "", ")");
    return true;
  }

  bool run_trt_for_batch(int bs) const {
    if (bs <= 0 || bs > max_batch) return false;
    // 如果已捕获该 batch size 的 CUDA Graph, 直接重放 (单次驱动发射, 极低 CPU 开销)
    if (static_cast<std::size_t>(bs) < graph_state.size() && graph_state[bs] == 1 && graph_execs[bs]) {
      return api.graph_launch(graph_execs[bs], stream) == 0;
    }

    nvinfer1::Dims4 dims{bs, 3, input_size, input_size};
    if (!ctx->setInputShape(in_name.c_str(), dims)) return false;
    ctx->setTensorAddress(in_name.c_str(), d_in);
    ctx->setTensorAddress(probs_name.c_str(), d_probs);
    if (embed_dim > 0 && !embed_name.empty()) ctx->setTensorAddress(embed_name.c_str(), d_embed);

    // 首次为该 batch size 预热一次, 紧接着尝试捕获 CUDA Graph (失败自动永久回退 enqueueV3)
    if (!ctx->enqueueV3(static_cast<cudaStream_t>(stream))) return false;
    if (zero_copy && api.can_graph() && static_cast<std::size_t>(bs) < graph_state.size() && graph_state[bs] == 0) {
      if (api.stream_sync(stream) == 0) {
        void* graph = nullptr;
        void* exec = nullptr;
        if (api.stream_begin_capture(stream, CudaApi::kCaptureThreadLocal) == 0) {
          const bool ok_enq = ctx->enqueueV3(static_cast<cudaStream_t>(stream));
          const int end_rc = api.stream_end_capture(stream, &graph);
          if (ok_enq && end_rc == 0 && graph && api.graph_instantiate(&exec, graph, 0) == 0 && exec) {
            graph_execs[bs] = exec;
            graph_state[bs] = 1;
          } else {
            graph_state[bs] = -1;
          }
          if (graph) api.graph_destroy(graph);
        } else {
          graph_state[bs] = -1;
        }
      }
    }
    return true;
  }

  std::vector<ShapePrediction> infer_batch(const std::vector<cv::Mat>& crops) const {
    std::vector<ShapePrediction> results(crops.size());
    if (!ready || crops.empty()) return results;
    std::lock_guard<std::mutex> lk(mu);

    const std::size_t per_img = 3u * static_cast<std::size_t>(input_size) * static_cast<std::size_t>(input_size);
    for (std::size_t start = 0; start < crops.size(); start += static_cast<std::size_t>(max_batch)) {
      const int bs = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(max_batch), crops.size() - start));
      for (int i = 0; i < bs; ++i) {
        const cv::Mat& img = crops[start + static_cast<std::size_t>(i)];
        if (img.empty() || img.type() != CV_8UC3) {
          std::memset(h_in_ptr + static_cast<std::size_t>(i) * per_img, 0, per_img * sizeof(float));
        } else {
          preprocess_bgr(img, input_size, h_in_ptr + static_cast<std::size_t>(i) * per_img);
        }
      }

      const std::size_t in_bytes = static_cast<std::size_t>(bs) * per_img * sizeof(float);
      const std::size_t p_bytes = static_cast<std::size_t>(bs) * static_cast<std::size_t>(num_classes) * sizeof(float);
      if (!zero_copy) {
        if (api.memcpy_async(d_in, h_in_ptr, in_bytes, CudaApi::kH2D, stream) != 0) continue;
      }
      if (!run_trt_for_batch(bs)) continue;
      if (!zero_copy) {
        if (api.memcpy_async(h_probs_ptr, d_probs, p_bytes, CudaApi::kD2H, stream) != 0) continue;
        if (embed_dim > 0 && !embed_name.empty()) {
          const std::size_t e_bytes = static_cast<std::size_t>(bs) * static_cast<std::size_t>(embed_dim) * sizeof(float);
          if (api.memcpy_async(h_embed_ptr, d_embed, e_bytes, CudaApi::kD2H, stream) != 0) continue;
        }
      }
      if (api.stream_sync(stream) != 0) continue;

      for (int i = 0; i < bs; ++i) {
        if (crops[start + static_cast<std::size_t>(i)].empty()) continue;
        const float* p0 = h_probs_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(num_classes);
        std::vector<float> pr(p0, p0 + num_classes);
        std::vector<float> em;
        if (embed_dim > 0) {
          const float* e0 = h_embed_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(embed_dim);
          em.assign(e0, e0 + embed_dim);
        }
        results[start + static_cast<std::size_t>(i)] = finalize_prediction(std::move(pr), std::move(em), labels);
      }
    }
    return results;
  }

  bool infer_rois_gpu(const cv::Mat& full_bgr, const cv::Mat& labels_i32, double scale,
                      const cv::Vec3b& tray_bgr, const std::vector<ShapeRoi>& rois,
                      std::vector<ShapePrediction>& results) const {
#ifdef VISION_HAS_CUDA
    if (!ready || !crop_stage || rois.empty() || full_bgr.empty() || full_bgr.type() != CV_8UC3) return false;
    std::lock_guard<std::mutex> lk(mu);
    results.assign(rois.size(), ShapePrediction{});

    for (std::size_t start = 0; start < rois.size(); start += static_cast<std::size_t>(max_batch)) {
      const int bs = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(max_batch), rois.size() - start));
      std::vector<cuda::RoiCropSpec> specs(static_cast<std::size_t>(bs));
      bool any_valid = false;
      for (int i = 0; i < bs; ++i) {
        const ShapeRoi& r = rois[start + static_cast<std::size_t>(i)];
        const int cl_x0 = std::max(0, r.ix0), cl_y0 = std::max(0, r.iy0);
        const int cl_x1 = std::min(full_bgr.cols, r.ix1), cl_y1 = std::min(full_bgr.rows, r.iy1);
        const bool eff_valid = r.valid && (cl_x1 > cl_x0) && (cl_y1 > cl_y0);
        if (eff_valid) any_valid = true;
        specs[static_cast<std::size_t>(i)] = {r.ix0, r.iy0, r.ix1, r.iy1, r.region_id, eff_valid ? 1 : 0};
      }
      if (!any_valid) continue;
      if (!cuda::enqueue_shape_crops(crop_stage, full_bgr, labels_i32, scale, tray_bgr, specs, input_size,
                                     static_cast<float*>(d_in), static_cast<cudaStream_t>(stream))) {
        return false;
      }
      if (!run_trt_for_batch(bs)) {
        api.stream_sync(stream);
        return false;
      }
      if (!zero_copy) {
        const std::size_t p_bytes = static_cast<std::size_t>(bs) * static_cast<std::size_t>(num_classes) * sizeof(float);
        if (api.memcpy_async(h_probs_ptr, d_probs, p_bytes, CudaApi::kD2H, stream) != 0) {
          api.stream_sync(stream);
          return false;
        }
        if (embed_dim > 0 && !embed_name.empty()) {
          const std::size_t e_bytes = static_cast<std::size_t>(bs) * static_cast<std::size_t>(embed_dim) * sizeof(float);
          if (api.memcpy_async(h_embed_ptr, d_embed, e_bytes, CudaApi::kD2H, stream) != 0) {
            api.stream_sync(stream);
            return false;
          }
        }
      }
      if (api.stream_sync(stream) != 0) return false;

      for (int i = 0; i < bs; ++i) {
        if (!specs[static_cast<std::size_t>(i)].valid) continue;
        const float* p0 = h_probs_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(num_classes);
        std::vector<float> pr(p0, p0 + num_classes);
        std::vector<float> em;
        if (embed_dim > 0) {
          const float* e0 = h_embed_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(embed_dim);
          em.assign(e0, e0 + embed_dim);
        }
        results[start + static_cast<std::size_t>(i)] = finalize_prediction(std::move(pr), std::move(em), labels);
      }
    }
    return true;
#else
    (void)full_bgr; (void)labels_i32; (void)scale; (void)tray_bgr; (void)rois; (void)results;
    return false;
#endif
  }
#else
  bool init_trt(const fs::path&) { return false; }
  std::vector<ShapePrediction> infer_batch(const std::vector<cv::Mat>& crops) const {
    return std::vector<ShapePrediction>(crops.size());
  }
  bool infer_rois_gpu(const cv::Mat&, const cv::Mat&, double, const cv::Vec3b&, const std::vector<ShapeRoi>&,
                      std::vector<ShapePrediction>&) const {
    return false;
  }
#endif
};

ShapeClassifier::ShapeClassifier(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ShapeClassifier::~ShapeClassifier() = default;

std::shared_ptr<ShapeClassifier> ShapeClassifier::load(const std::string& model_path, const std::string& labels_path) {
  if (model_path.empty()) return {};
  fs::path mp = resolve_path(model_path);
  std::error_code ec;
  if (mp.extension() == ".onnx") {
    fs::path eng = mp;
    eng.replace_extension(".engine");
    if (fs::exists(eng, ec)) mp = eng;
  }
  if (!fs::exists(mp, ec)) {
    log::warn("形状分类器: 找不到模型文件 ", mp.string(), ", 回退几何规则分类");
    return {};
  }

  fs::path lp;
  if (!labels_path.empty()) {
    lp = resolve_path(labels_path);
  } else {
    lp = mp.parent_path() / "block_shape_labels.txt";
    if (!fs::exists(lp, ec)) {
      lp = mp;
      lp.replace_extension(".txt");
    }
  }
  auto impl = std::make_unique<Impl>();
  impl->labels = load_labels(lp);
  if (impl->labels.empty()) {
    log::warn("形状分类器: 找不到或读不出类别表 ", lp.string());
    return {};
  }
  if (!impl->init_trt(mp)) return {};
  return std::shared_ptr<ShapeClassifier>(new ShapeClassifier(std::move(impl)));
}

bool ShapeClassifier::ready() const { return impl_ && impl_->ready; }
int ShapeClassifier::input_size() const { return impl_ ? impl_->input_size : 128; }
int ShapeClassifier::max_batch() const { return impl_ ? impl_->max_batch : 1; }
const std::vector<std::string>& ShapeClassifier::labels() const {
  static const std::vector<std::string> empty;
  return impl_ ? impl_->labels : empty;
}

ShapePrediction ShapeClassifier::classify(const cv::Mat& bgr_crop) const {
  if (!ready() || bgr_crop.empty()) return {};
  auto out = impl_->infer_batch({bgr_crop});
  return out.empty() ? ShapePrediction{} : std::move(out.front());
}

std::vector<ShapePrediction> ShapeClassifier::classify_batch(const std::vector<cv::Mat>& bgr_crops) const {
  if (!ready() || bgr_crops.empty()) return std::vector<ShapePrediction>(bgr_crops.size());
  return impl_->infer_batch(bgr_crops);
}

std::vector<ShapePrediction> ShapeClassifier::classify_rois(const cv::Mat& full_bgr, const cv::Mat& labels_i32,
                                                            double scale, const cv::Vec3b& tray_bgr,
                                                            const std::vector<ShapeRoi>& rois) const {
  if (!ready() || rois.empty()) return std::vector<ShapePrediction>(rois.size());
  std::vector<ShapePrediction> results;
  if (impl_->infer_rois_gpu(full_bgr, labels_i32, scale, tray_bgr, rois, results)) {
    return results;
  }
  // CPU 回退路径 (无 CUDA 时): 与原逻辑完全一致
  const int sz = input_size();
  std::vector<cv::Mat> crops;
  crops.reserve(rois.size());
  for (const auto& r : rois) {
    if (!r.valid) {
      crops.emplace_back();
      continue;
    }
    const int cl_x0 = std::max(0, r.ix0), cl_y0 = std::max(0, r.iy0);
    const int cl_x1 = std::min(full_bgr.cols, r.ix1), cl_y1 = std::min(full_bgr.rows, r.iy1);
    if (cl_x1 <= cl_x0 || cl_y1 <= cl_y0) {
      crops.emplace_back();
      continue;
    }
    cv::Mat patch = full_bgr(cv::Rect(cl_x0, cl_y0, cl_x1 - cl_x0, cl_y1 - cl_y0)).clone();
    const int pl = cl_x0 - r.ix0, pt = cl_y0 - r.iy0, pr = r.ix1 - cl_x1, pb = r.iy1 - cl_y1;
    if (pl > 0 || pt > 0 || pr > 0 || pb > 0) {
      cv::copyMakeBorder(patch, patch, pt, pb, pl, pr, cv::BORDER_REPLICATE);
    }
    if (!labels_i32.empty() && scale > 0.0) {
      const cv::Rect sroi(std::max(0, static_cast<int>(std::floor(r.ix0 / scale))),
                          std::max(0, static_cast<int>(std::floor(r.iy0 / scale))),
                          std::max(1, static_cast<int>(std::ceil((r.ix1 - r.ix0) / scale))),
                          std::max(1, static_cast<int>(std::ceil((r.iy1 - r.iy0) / scale))));
      const cv::Rect valid_s = sroi & cv::Rect(0, 0, labels_i32.cols, labels_i32.rows);
      if (valid_s.width > 0 && valid_s.height > 0) {
        cv::Mat l_roi = labels_i32(valid_s);
        cv::Mat other_s = (l_roi != 0) & (l_roi != r.region_id);
        if (cv::countNonZero(other_s) > 0) {
          cv::Mat self_s = (l_roi == r.region_id);
          cv::dilate(self_s, self_s, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
          other_s &= ~self_s;
          cv::Mat other_full;
          cv::resize(other_s, other_full, patch.size(), 0, 0, cv::INTER_NEAREST);
          for (int y = 0; y < patch.rows; ++y) {
            const auto* om = other_full.ptr<std::uint8_t>(y);
            auto* px = patch.ptr<cv::Vec3b>(y);
            for (int u = 0; u < patch.cols; ++u) {
              if (!om[u]) continue;
              for (int c = 0; c < 3; ++c) {
                px[u][c] = static_cast<uchar>(0.20f * px[u][c] + 0.80f * tray_bgr[c]);
              }
            }
          }
        }
      }
    }
    cv::Mat sq;
    cv::resize(patch, sq, cv::Size(sz, sz), 0, 0,
               (patch.cols > sz || patch.rows > sz) ? cv::INTER_AREA : cv::INTER_LINEAR);
    crops.push_back(std::move(sq));
  }
  return impl_->infer_batch(crops);
}

ShapePrediction ShapeClassifier::fuse(const ShapePrediction& a, float weight_a, const ShapePrediction& b,
                                      float weight_b, const std::vector<std::string>& labels) {
  if (!a.valid()) return b;
  if (!b.valid()) return a;
  if (a.probs.size() != b.probs.size()) return weight_b > weight_a ? b : a;
  const std::size_t n = a.probs.size();
  // 对数池化 + 线性平滑融合: 既保留高置信度视角的主导权, 又防止单一极端误判完全一票否决
  std::vector<float> fused(n, 0.0f);
  const float wa = std::max(0.0f, weight_a), wb = std::max(0.0f, weight_b);
  const float wsum = std::max(1e-6f, wa + wb);
  const float na = wa / wsum, nb = wb / wsum;
  for (std::size_t i = 0; i < n; ++i) {
    const float lin = na * a.probs[i] + nb * b.probs[i];
    const float geo = std::pow(std::max(a.probs[i], 1e-4f), na) * std::pow(std::max(b.probs[i], 1e-4f), nb);
    fused[i] = 0.55f * lin + 0.45f * geo;
  }
  std::vector<float> emb;
  if (!a.embed.empty() && a.embed.size() == b.embed.size()) {
    emb.resize(a.embed.size());
    for (std::size_t i = 0; i < emb.size(); ++i) emb[i] = na * a.embed[i] + nb * b.embed[i];
  } else {
    emb = !b.embed.empty() ? b.embed : a.embed;
  }
  return finalize_prediction(std::move(fused), std::move(emb), labels);
}

ShapePrediction ShapeClassifier::apply_depth_prior(const ShapePrediction& pred, float length_mm, float width_mm,
                                                   float fill, bool ridge, const std::vector<std::string>& labels) {
  if (!pred.valid() || pred.probs.size() != labels.size()) return pred;
  std::vector<float> p = pred.probs;
  const float aspect = (width_mm > 1.0f) ? (length_mm / width_mm) : 1.0f;

  auto idx_of = [&](const char* name) -> int {
    for (std::size_t i = 0; i < labels.size(); ++i) {
      if (labels[i] == name) return static_cast<int>(i);
    }
    return -1;
  };

  // 1. 深度 3D 长宽比精确消歧 cube vs bar (斜视透视缩短时深度量出的桌面真长宽比最可靠!)
  const int icube = idx_of("cube");
  const int ibar = idx_of("bar");
  const int itri = idx_of("triangle");
  const int iwedge = idx_of("wedge");
  if (icube >= 0 && ibar >= 0 && width_mm > 5.0f && !ridge) {
    if (aspect < 1.22f) {
      p[static_cast<std::size_t>(ibar)] *= 0.20f;
      p[static_cast<std::size_t>(icube)] *= 1.20f;
    } else if (aspect >= 1.27f) {
      p[static_cast<std::size_t>(icube)] *= 0.20f;
      p[static_cast<std::size_t>(ibar)] *= 1.35f;
    }
  }

  // 2. 深度明确量到顶上一条棱 (ridge): 物理上绝不可能是平顶多边形 (方块/长条/六角/五角/八角/梯形/菱形/十字/L形),
  //    只可能是侧躺三角块 (wedge/triangle)、侧躺圆柱或拱形
  if (ridge) {
    for (const char* flat : {"cube", "bar", "hexagon", "pentagon", "octagon", "trapezoid", "rhombus", "cross", "lblock"}) {
      const int k = idx_of(flat);
      if (k >= 0) p[static_cast<std::size_t>(k)] *= 0.01f;
    }
    if (iwedge >= 0) p[static_cast<std::size_t>(iwedge)] *= 2.0f;
    if (itri >= 0) p[static_cast<std::size_t>(itri)] *= 1.35f;
    const int icyl = idx_of("cylinder");
    const int iarch = idx_of("arch");
    if (icyl >= 0) p[static_cast<std::size_t>(icyl)] *= 1.15f;
    if (iarch >= 0) p[static_cast<std::size_t>(iarch)] *= 1.15f;
  } else {
    // 平顶 (无棱): 极少可能是侧躺三角块 (wedge)
    if (iwedge >= 0) p[static_cast<std::size_t>(iwedge)] *= 0.08f;
  }

  // 3. 3D 顶面填充率物理硬约束:
  //    - 凸三角形的填充率数学恒为 0.50 (实测含磨圆角上限 < 0.80), 实心平顶 (fill >= 0.88) 物理上绝不可能是三角形!
  //    - 反之平顶低填充率 (fill <= 0.64) 物理上绝不可能是实心方块/长条 (fill ~ 0.95)
  if (!ridge && fill >= 0.88f) {
    if (itri >= 0) p[static_cast<std::size_t>(itri)] *= 0.01f;
    if (iwedge >= 0) p[static_cast<std::size_t>(iwedge)] *= 0.01f;
  } else if (!ridge && fill > 0.0f && fill <= 0.64f) {
    if (icube >= 0) p[static_cast<std::size_t>(icube)] *= 0.02f;
    if (ibar >= 0) p[static_cast<std::size_t>(ibar)] *= 0.02f;
  }

  return finalize_prediction(std::move(p), pred.embed, labels);
}

float ShapeClassifier::embed_distance(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.empty() || a.size() != b.size()) return 0.0f;
  double dot = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return static_cast<float>(std::clamp(1.0 - dot, 0.0, 2.0));
}

}  // namespace vision::detector
