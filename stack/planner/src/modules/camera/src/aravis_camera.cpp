// Aravis 后端: 开源 GenICam 库 (https://github.com/AravisProject/aravis)。
// 海康 / Basler / 大恒 等所有符合 USB3 Vision、GigE Vision 标准的工业相机都能用。
// 整个项目里只有这个文件 #include <arv.h>。
//
// 性能相关的做法:
//   - USB3 相机用 libusb 异步传输 (Aravis 0.8 默认是同步, 高帧率下会丢帧)
//   - 接收缓冲区用外部传入的分配器分配 (CUDA 统一内存时 GPU 可以直接读, 不用拷贝)
//   - grab() 不拷贝数据, 直接把缓冲区借给上层, 用完自动还回来

#include <arv.h>

#include <algorithm>
#include <string>

#include "backends.hpp"
#include "vision/core/logger.hpp"

namespace vision::detail {
namespace {

std::string str(const char* s) { return s ? s : ""; }

/// Aravis 用 GError 报错: 有错就转成异常抛出
void check(GError*& err, const std::string& what) {
  if (!err) return;
  const std::string msg = what + ": " + str(err->message);
  g_clear_error(&err);
  throw CameraError(msg);
}

/// 可选的设置项失败只警告, 不中断 (不同型号支持的功能不一样)
void warn_on_error(GError*& err, const std::string& what) {
  if (!err) return;
  log::warn(what, " 失败: ", str(err->message));
  g_clear_error(&err);
}

/// 挂在 ArvBuffer 上的内存信息: ArvBuffer 销毁时用同一个分配器释放
struct BufferMemory {
  std::shared_ptr<Allocator> allocator;
  void* ptr;
};

void free_buffer_memory(gpointer data) {
  auto* mem = static_cast<BufferMemory*>(data);
  mem->allocator->deallocate(mem->ptr);
  delete mem;
}

class AravisCamera final : public ICamera {
 public:
  AravisCamera(CameraConfig config, std::shared_ptr<Allocator> allocator)
      : config_(std::move(config)), allocator_(std::move(allocator)) {}

  ~AravisCamera() override {
    try {
      close();
    } catch (...) {
    }
  }

  void open() override {
    if (camera_) return;
    GError* err = nullptr;
    const char* id = config_.device_id.empty() ? nullptr : config_.device_id.c_str();
    camera_ = arv_camera_new(id, &err);
    if (err || !camera_) {
      g_clear_object(&camera_);
      const std::string what =
          config_.device_id.empty() ? "没有找到相机" : "打不开相机 " + config_.device_id;
      if (!err) throw CameraError(what);
      check(err, what);
    }

    info_.backend = "aravis";
    info_.vendor = str(arv_camera_get_vendor_name(camera_, &err));
    warn_on_error(err, "读取厂商");
    info_.model = str(arv_camera_get_model_name(camera_, &err));
    warn_on_error(err, "读取型号");
    info_.serial = str(arv_camera_get_device_serial_number(camera_, &err));
    warn_on_error(err, "读取序列号");
    // USB3 Vision 相机 (比如海康) 一般没有 DeviceID 节点, 这时用序列号代替
    info_.id = str(arv_camera_get_device_id(camera_, &err));
    if (err) {
      g_clear_error(&err);
      info_.id = info_.serial;
    }

    if (arv_camera_is_uv_device(camera_)) {
      if (config_.usb_mode == "async") {
        arv_camera_uv_set_usb_mode(camera_, ARV_UV_USB_MODE_ASYNC);
      } else if (config_.usb_mode == "sync") {
        arv_camera_uv_set_usb_mode(camera_, ARV_UV_USB_MODE_SYNC);
      } else {
        log::warn("usb_mode 只能是 async 或 sync, 现在是 \"", config_.usb_mode, "\", 保持默认");
      }
    }

    apply_config();
  }

  void close() override {
    stop();
    g_clear_object(&camera_);
  }

  bool is_open() const override { return camera_ != nullptr; }

  void start() override {
    if (!camera_) throw CameraError("相机还没有打开");
    if (stream_) return;

    GError* err = nullptr;
    stream_ = arv_camera_create_stream(camera_, nullptr, nullptr, &err);
    if (err || !stream_) {
      g_clear_object(&stream_);
      if (!err) throw CameraError("创建数据流失败");
      check(err, "创建数据流");
    }

    const guint payload = arv_camera_get_payload(camera_, &err);
    if (err) g_clear_object(&stream_);
    check(err, "读取图像大小");

    // 接收缓冲区: 用外部分配器 (例如 CUDA 统一内存), 释放时也交给它
    const int n = std::max(2, config_.buffer_count);
    for (int i = 0; i < n; ++i) {
      void* mem = allocator_->allocate(payload);
      auto* owner = new BufferMemory{allocator_, mem};
      arv_stream_push_buffer(stream_, arv_buffer_new_full(payload, mem, owner, free_buffer_memory));
    }

    arv_camera_start_acquisition(camera_, &err);
    if (err) g_clear_object(&stream_);
    check(err, "开始采集");
    log::debug("开始采集: 每帧 ", payload, " 字节, ", n, " 个缓冲区 (", allocator_->name(), " 内存)");
  }

  void stop() override {
    if (!stream_) return;
    last_stats_ = stats();
    GError* err = nullptr;
    arv_camera_stop_acquisition(camera_, &err);
    warn_on_error(err, "停止采集");
    g_clear_object(&stream_);  // 借出去还没还的缓冲区各自持有 stream 的引用, 还回来后才真正释放
  }

  bool grab(RawImage& raw, int timeout_ms) override {
    if (!stream_) throw CameraError("还没有开始采集, 请先调用 start()");

    ArvBuffer* buffer =
        arv_stream_timeout_pop_buffer(stream_, static_cast<guint64>(std::max(0, timeout_ms)) * 1000);
    if (!buffer) return false;  // 超时

    const ArvBufferStatus status = arv_buffer_get_status(buffer);
    const ArvBufferPayloadType payload = arv_buffer_get_payload_type(buffer);
    if (status != ARV_BUFFER_STATUS_SUCCESS ||
        (payload != ARV_BUFFER_PAYLOAD_TYPE_IMAGE && payload != ARV_BUFFER_PAYLOAD_TYPE_EXTENDED_CHUNK_DATA)) {
      log::debug("丢弃坏帧: 状态 ", static_cast<int>(status), ", payload 类型 ", static_cast<int>(payload));
      arv_stream_push_buffer(stream_, buffer);
      return false;
    }

    size_t size = 0;
    raw.data = static_cast<const std::uint8_t*>(arv_buffer_get_data(buffer, &size));
    raw.size = size;
    raw.width = arv_buffer_get_image_width(buffer);
    raw.height = arv_buffer_get_image_height(buffer);
    raw.pixel_format = arv_buffer_get_image_pixel_format(buffer);
    raw.frame_id = arv_buffer_get_frame_id(buffer);
    raw.device_timestamp_ns = arv_buffer_get_timestamp(buffer);
    raw.host_timestamp = Clock::now();
    raw.gpu_accessible = allocator_->gpu_accessible();

    // 不拷贝: 把缓冲区借给上层, hold 释放时自动还给 Aravis 继续收图
    auto* stream = static_cast<ArvStream*>(g_object_ref(stream_));
    raw.hold = std::shared_ptr<void>(buffer, [stream](void* b) {
      arv_stream_push_buffer(stream, static_cast<ArvBuffer*>(b));
      g_object_unref(stream);
    });
    return true;
  }

  CameraInfo info() const override { return info_; }

  CameraStats stats() const override {
    if (!stream_) return last_stats_;
    guint64 completed = 0, failures = 0, underruns = 0;
    arv_stream_get_statistics(stream_, &completed, &failures, &underruns);
    return {completed, failures, underruns};
  }

 private:
  void apply_config() {
    GError* err = nullptr;

    arv_camera_set_acquisition_mode(camera_, ARV_ACQUISITION_MODE_CONTINUOUS, &err);
    warn_on_error(err, "设置连续采集模式");
    arv_camera_clear_triggers(camera_, &err);  // 关掉触发模式, 相机自由出图
    warn_on_error(err, "关闭触发模式");

    if (!config_.pixel_format.empty()) {
      arv_camera_set_pixel_format_from_string(camera_, config_.pixel_format.c_str(), &err);
      warn_on_error(err, "设置像素格式 " + config_.pixel_format);
    }

    if (config_.exposure_auto) {
      arv_camera_set_exposure_time_auto(camera_, *config_.exposure_auto ? ARV_AUTO_CONTINUOUS : ARV_AUTO_OFF,
                                        &err);
      warn_on_error(err, "设置自动曝光");
    }
    if (config_.exposure_us && !config_.exposure_auto.value_or(false)) {
      arv_camera_set_exposure_time(camera_, *config_.exposure_us, &err);
      warn_on_error(err, "设置曝光时间");
    }

    if (config_.gain_auto) {
      arv_camera_set_gain_auto(camera_, *config_.gain_auto ? ARV_AUTO_CONTINUOUS : ARV_AUTO_OFF, &err);
      warn_on_error(err, "设置自动增益");
    }
    if (config_.gain_db && !config_.gain_auto.value_or(false)) {
      arv_camera_set_gain(camera_, *config_.gain_db, &err);
      warn_on_error(err, "设置增益");
    }

    if (config_.frame_rate) {
      if (*config_.frame_rate <= 0) {
        if (arv_camera_is_feature_available(camera_, "AcquisitionFrameRateEnable", nullptr)) {
          arv_camera_set_boolean(camera_, "AcquisitionFrameRateEnable", FALSE, &err);
          warn_on_error(err, "取消帧率上限");
        }
      } else {
        arv_camera_set_frame_rate(camera_, *config_.frame_rate, &err);
        warn_on_error(err, "设置帧率");
      }
    }

    // 其他任意 GenICam 参数 (类型由相机的描述文件决定, Aravis 自动转换)
    ArvDevice* device = arv_camera_get_device(camera_);
    for (const auto& [name, value] : config_.features) {
      const std::string assignment = name + "=" + value;
      arv_device_set_features_from_string(device, assignment.c_str(), &err);
      warn_on_error(err, "设置 " + assignment);
    }

    // 把相机最终的实际参数打出来, 方便核对
    gint x = 0, y = 0, w = 0, h = 0;
    arv_camera_get_region(camera_, &x, &y, &w, &h, &err);
    warn_on_error(err, "读取分辨率");
    const std::string pf = str(arv_camera_get_pixel_format_as_string(camera_, &err));
    warn_on_error(err, "读取像素格式");
    const double exposure = arv_camera_get_exposure_time(camera_, &err);
    warn_on_error(err, "读取曝光时间");
    const double gain = arv_camera_get_gain(camera_, &err);
    warn_on_error(err, "读取增益");
    log::info("相机参数: ", w, "x", h, " ", pf, ", 曝光 ", exposure, " us, 增益 ", gain, " dB, USB 传输 ",
              config_.usb_mode);

    // 海康等相机会给出 "在当前曝光/带宽下理论能跑多少帧"
    if (arv_camera_is_feature_available(camera_, "ResultingFrameRate", nullptr)) {
      const double fps = arv_camera_get_float(camera_, "ResultingFrameRate", &err);
      if (!err) log::info("相机理论帧率: ", fps, " fps");
      g_clear_error(&err);
    }
  }

  CameraConfig config_;
  std::shared_ptr<Allocator> allocator_;
  CameraInfo info_;
  ArvCamera* camera_ = nullptr;
  ArvStream* stream_ = nullptr;
  mutable CameraStats last_stats_;
};

}  // namespace

std::unique_ptr<ICamera> make_aravis_camera(const CameraConfig& config, std::shared_ptr<Allocator> allocator) {
  return std::make_unique<AravisCamera>(config, std::move(allocator));
}

std::vector<CameraInfo> list_aravis_cameras() {
  arv_update_device_list();
  std::vector<CameraInfo> result;
  const unsigned n = arv_get_n_devices();
  for (unsigned i = 0; i < n; ++i) {
    CameraInfo c;
    c.backend = "aravis";
    c.id = str(arv_get_device_id(i));
    c.vendor = str(arv_get_device_vendor(i));
    c.model = str(arv_get_device_model(i));
    c.serial = str(arv_get_device_serial_nbr(i));
    result.push_back(std::move(c));
  }
  return result;
}

}  // namespace vision::detail
