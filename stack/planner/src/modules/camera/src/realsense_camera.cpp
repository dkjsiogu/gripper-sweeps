// RealSense 后端 (librealsense2): D400 系列深度相机, 一次输出 彩色 + 深度。
// 整个项目里只有这个文件 #include <librealsense2/...>。
//
// librealsense 用 RSUSB 后端编译 (直接走 libusb), Jetson 的内核不需要打补丁。
// 彩色流默认要 YUYV (相机原生格式, librealsense 不做转换), 转 BGR 由 imgproc 模块做;
// 深度图原样交出去, 对齐到彩色图也由 imgproc 模块 (DepthAligner) 做。
// 帧缓冲区由 librealsense 管理: grab() 不拷贝, 只是把 frameset 的引用挂在 RawImage::hold 上。

#include <librealsense2/rs.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "backends.hpp"
#include "vision/core/logger.hpp"
#include "vision/core/pixel_format.hpp"

namespace vision::detail {
namespace {

constexpr int kStartAttempts = 4;       ///< 启动失败最多试几次
constexpr int kRetryMs = 1000;          ///< 每次失败后等多久再试
constexpr unsigned kFirstFrameMs = 5000;  ///< 开流后等第一帧最多等多久

/// 开流时偶尔出的、再试一次多半就好的问题
struct StartGlitch : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string str(const char* s) { return s ? s : ""; }

/// "Laser Power" / "laser-power" / "LASER_POWER" 都变成 "laser_power", 用来不区分写法地匹配名字
std::string normalize(const std::string& s) {
  std::string out;
  for (char ch : s) {
    if (ch == ' ' || ch == '-' || ch == '_') {
      if (!out.empty() && out.back() != '_') out += '_';
    } else {
      out += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out;
}

std::string device_info(const rs2::device& dev, rs2_camera_info what) {
  return dev.supports(what) ? str(dev.get_info(what)) : "";
}

/// "RealSense D435IF" / "Intel RealSense D435IF" -> "D435IF"
std::string model_name(const rs2::device& dev) {
  std::string name = device_info(dev, RS2_CAMERA_INFO_NAME);
  for (const char* prefix : {"Intel RealSense ", "RealSense "}) {
    if (name.rfind(prefix, 0) == 0) return name.substr(std::string(prefix).size());
  }
  return name;
}

/// 按名字设置传感器选项。值可以是数字, 也可以是取值的名字 (例如 visual_preset: "High Accuracy")。
/// 不支持的选项只警告, 不中断 (不同型号支持的选项不一样)。
void apply_option(rs2::sensor sensor, const std::string& name, const std::string& value,
                  const std::string& label) {
  const std::string want = normalize(name);
  for (const rs2_option opt : sensor.get_supported_options()) {
    if (normalize(sensor.get_option_name(opt)) != want) continue;

    if (sensor.is_option_read_only(opt)) {
      log::warn(label, " 的选项 ", name, " 是只读的, 跳过");
      return;
    }
    const rs2::option_range range = sensor.get_option_range(opt);
    float v = 0;
    char* end = nullptr;
    const double number = std::strtod(value.c_str(), &end);
    if (end != value.c_str() && *end == '\0') {
      v = static_cast<float>(number);
    } else {
      // 按取值名字查找 (只有离散选项才有名字)
      bool found = false;
      if (range.step > 0) {
        for (float x = range.min; x <= range.max && !found; x += range.step) {
          const char* desc = sensor.get_option_value_description(opt, x);
          if (desc && normalize(desc) == normalize(value)) {
            v = x;
            found = true;
          }
        }
      }
      if (!found) {
        log::warn(label, " 的选项 ", name, " 不认识取值 \"", value, "\", 跳过");
        return;
      }
    }
    if (v < range.min || v > range.max) {
      log::warn(label, " 的选项 ", name, " = ", v, " 超出范围 [", range.min, ", ", range.max, "], 跳过");
      return;
    }
    sensor.set_option(opt, v);
    // 读回来核对: 有的设置相机收下了却没生效 (比如自动模式还开着时设的手动值)
    const float now = sensor.get_option(opt);
    if (std::abs(now - v) > std::max(0.5f * range.step, 1e-3f)) {
      log::warn(label, ": ", sensor.get_option_name(opt), " 设成 ", value, ", 相机却报告 ", now);
    } else {
      log::info(label, ": ", sensor.get_option_name(opt), " = ", value);
    }
    return;
  }

  std::ostringstream names;
  for (const rs2_option opt : sensor.get_supported_options()) names << " " << normalize(sensor.get_option_name(opt));
  log::warn(label, " 没有选项 ", name, ", 可用的有:", names.str());
}

Intrinsics to_intrinsics(const rs2_intrinsics& in) {
  Intrinsics out;
  out.width = in.width;
  out.height = in.height;
  out.fx = in.fx;
  out.fy = in.fy;
  out.cx = in.ppx;
  out.cy = in.ppy;
  const bool zero = std::all_of(std::begin(in.coeffs), std::end(in.coeffs), [](float c) { return c == 0; });
  if (zero) return out;
  if (in.model == RS2_DISTORTION_BROWN_CONRADY || in.model == RS2_DISTORTION_MODIFIED_BROWN_CONRADY) {
    for (int i = 0; i < 5; ++i) out.dist[i] = in.coeffs[i];
  } else {
    log::warn("相机给的畸变模型是 ", rs2_distortion_to_string(in.model), ", 暂不支持, 按无畸变处理");
  }
  return out;
}

Extrinsics to_extrinsics(const rs2_extrinsics& in) {
  Extrinsics out;
  // librealsense 的旋转矩阵按列存, 这里统一成按行存
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out.rotation[r * 3 + c] = in.rotation[c * 3 + r];
  }
  for (int i = 0; i < 3; ++i) out.translation[i] = in.translation[i];
  return out;
}

struct ColorFormat {
  const char* name;
  rs2_format rs;
  std::uint32_t pfnc;
};

constexpr ColorFormat kColorFormats[] = {
    {"YUYV", RS2_FORMAT_YUYV, pfnc::YUV422_8},  // 相机原生格式, 默认
    {"BGR8", RS2_FORMAT_BGR8, pfnc::BGR8},      // librealsense 在 CPU 上转好
    {"RGB8", RS2_FORMAT_RGB8, pfnc::RGB8},
};

const ColorFormat& color_format(const std::string& name) {
  if (name.empty()) return kColorFormats[0];
  for (const auto& f : kColorFormats) {
    if (normalize(name) == normalize(f.name)) return f;
  }
  throw CameraError("realsense 的 pixel_format 只能是 YUYV / BGR8 / RGB8, 现在是 \"" + name + "\"");
}

class RealSenseCamera final : public ICamera {
 public:
  explicit RealSenseCamera(CameraConfig config) : config_(std::move(config)) {}

  ~RealSenseCamera() override {
    try {
      close();
    } catch (...) {
    }
  }

  void open() override {
    if (open_) return;
    try {
      const rs2::device_list devices = ctx_.query_devices();
      if (devices.size() == 0) {
        throw CameraError("没有找到 RealSense 相机 (检查 USB 线, 以及 udev 规则 99-realsense-libusb.rules)");
      }
      bool found = false;
      for (std::uint32_t i = 0; i < devices.size() && !found; ++i) {
        const rs2::device dev = devices[i];
        if (config_.device_id.empty() || device_info(dev, RS2_CAMERA_INFO_SERIAL_NUMBER) == config_.device_id) {
          device_ = dev;
          found = true;
        }
      }
      if (!found) throw CameraError("没有找到序列号为 " + config_.device_id + " 的 RealSense 相机");

      info_.backend = "realsense";
      info_.vendor = "RealSense";
      info_.model = model_name(device_);
      info_.serial = device_info(device_, RS2_CAMERA_INFO_SERIAL_NUMBER);
      info_.id = info_.serial;

      const std::string fw = device_info(device_, RS2_CAMERA_INFO_FIRMWARE_VERSION);
      const std::string usb = device_info(device_, RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR);
      log::info("RealSense ", info_.model, ", 序列号 ", info_.serial, ", 固件 ", fw, ", USB ", usb);
      if (!usb.empty() && usb[0] == '2') {
        log::warn("相机现在是 USB2 连接, 带宽不够高分辨率/高帧率。换 USB3 口或 USB3 线");
      }
      const std::string recommended = device_info(device_, RS2_CAMERA_INFO_RECOMMENDED_FIRMWARE_VERSION);
      if (!recommended.empty() && recommended != fw) {
        log::info("librealsense 推荐的固件版本是 ", recommended, " (现在 ", fw, ")");
      }
    } catch (const rs2::error& e) {
      throw CameraError(std::string("RealSense 打开失败: ") + e.what());
    }
    open_ = true;
  }

  void close() override {
    stop();
    device_ = rs2::device();
    open_ = false;
  }

  bool is_open() const override { return open_; }

  /// USB 偶尔报 "Resource temporarily unavailable": 相机刚被别的程序关掉还没缓过来, 或者设置和开流撞在了一起。
  /// 等一下再试一般就好了
  void start() override {
    if (!open_) open();
    if (streaming_) return;
    for (int attempt = 1;; ++attempt) {
      std::string why;
      try {
        start_once();
        return;
      } catch (const rs2::error& e) {
        why = e.what();
      } catch (const StartGlitch& e) {
        why = e.what();
      }
      stop();
      if (attempt >= kStartAttempts) throw CameraError("RealSense 启动失败: " + why);
      log::warn("RealSense 启动失败 (", why, "), ", kRetryMs, " ms 后重试");
      std::this_thread::sleep_for(std::chrono::milliseconds(kRetryMs));
    }
  }

  void stop() override {
    if (!streaming_) return;
    streaming_ = false;
    try {
      pipe_.stop();
    } catch (const rs2::error& e) {
      log::warn("RealSense 停止时出错: ", e.what());
    }
  }

  bool grab(RawImage& raw, int timeout_ms) override {
    if (!streaming_) return false;
    rs2::frameset fs;
    try {
      if (!pipe_.try_wait_for_frames(&fs, static_cast<unsigned>(std::max(timeout_ms, 1)))) return false;
    } catch (const rs2::error& e) {
      throw CameraError(std::string("RealSense 取帧失败: ") + e.what());
    }

    const rs2::video_frame color = fs.get_color_frame();
    if (!color) return false;  // 刚开始的几组可能只有深度
    const int bpp = color.get_bytes_per_pixel();
    if (color.get_stride_in_bytes() != color.get_width() * bpp) {
      throw CameraError("彩色图每行有填充字节, 暂不支持");
    }

    raw.data = static_cast<const std::uint8_t*>(color.get_data());
    raw.size = static_cast<std::size_t>(color.get_data_size());
    raw.width = color.get_width();
    raw.height = color.get_height();
    raw.pixel_format = pixel_format_;
    raw.frame_id = color.get_frame_number();
    raw.device_timestamp_ns = static_cast<std::uint64_t>(color.get_timestamp() * 1e6);  // 毫秒 -> 纳秒
    raw.host_timestamp = Clock::now();
    if (color.get_frame_timestamp_domain() == RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME) {
      // 全局时间 = 相机时钟换算到本机 system_clock (毫秒), 再换到 steady_clock
      const double now_ms =
          std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
      const double age_ms = now_ms - color.get_timestamp();
      if (age_ms >= 0 && age_ms < 1000) {
        raw.capture_timestamp =
            raw.host_timestamp - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(age_ms));
      }
    }
    raw.gpu_accessible = false;  // librealsense 自己分配的普通内存
    raw.intrinsics = color_intrinsics_;

    if (config_.depth.enable) {
      if (const rs2::depth_frame depth = fs.get_depth_frame()) {
        if (depth.get_stride_in_bytes() != depth.get_width() * 2) throw CameraError("深度图每行有填充字节, 暂不支持");
        raw.depth.data = static_cast<const std::uint16_t*>(depth.get_data());
        raw.depth.width = depth.get_width();
        raw.depth.height = depth.get_height();
        raw.depth.units_m = depth_units_;
        raw.depth.intrinsics = depth_intrinsics_;
        raw.depth.to_color = depth_to_color_;
        // 调试: 每 30 帧打印一次彩色/深度帧的 "年龄" (相机开始送出 -> 现在), 用来分析配对等了多久
        if (log::level() <= log::Level::Debug && raw.frame_id % 30 == 0 &&
            depth.get_frame_timestamp_domain() == RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME &&
            color.get_frame_timestamp_domain() == RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME) {
          const double now_ms =
              std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
          log::debug("帧龄: 彩色 ", now_ms - color.get_timestamp(), " ms, 深度 ", now_ms - depth.get_timestamp(),
                     " ms, 彩色-深度时间戳差 ", color.get_timestamp() - depth.get_timestamp(), " ms");
        }
      }
    }

    raw.hold = std::make_shared<rs2::frameset>(std::move(fs));  // 帧的内存在 hold 释放前一直有效
    completed_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  CameraInfo info() const override { return info_; }

  CameraStats stats() const override {
    CameraStats s;
    s.completed = completed_.load(std::memory_order_relaxed);
    return s;
  }

 private:
  /// 开流, 出了第一帧再设置 (开流的同时设, USB 控制传输容易撞车失败)。
  /// 先设深度相机再设彩色相机: 深度相机的 visual_preset 会把彩色相机的自动曝光、自动白平衡重新打开
  /// (实测先设彩色再设预设, 手动曝光读回来是对的, 画面却不变)。
  /// 设置要通过 pipeline 自己的那个 device 做: 另开一个 device 对象去碰同一台相机会报 "failed to set power state"
  void start_once() {
    const ColorFormat& fmt = color_format(config_.pixel_format);
    const int width = config_.width > 0 ? config_.width : 1280;
    const int height = config_.height > 0 ? config_.height : 720;
    const int fps = config_.frame_rate && *config_.frame_rate > 0 ? static_cast<int>(*config_.frame_rate) : 30;

    rs2::config cfg;
    cfg.enable_device(info_.serial);
    cfg.enable_stream(RS2_STREAM_COLOR, width, height, fmt.rs, fps);
    if (config_.depth.enable) {
      cfg.enable_stream(RS2_STREAM_DEPTH, config_.depth.width, config_.depth.height, RS2_FORMAT_Z16, fps);
    }
    if (!cfg.can_resolve(pipe_)) {
      throw CameraError("相机不支持这组设置: 彩色 " + std::to_string(width) + "x" + std::to_string(height) + " " +
                        fmt.name + (config_.depth.enable ? ", 深度 " + std::to_string(config_.depth.width) + "x" +
                                                               std::to_string(config_.depth.height)
                                                         : "") +
                        " @ " + std::to_string(fps) + " fps (rs-enumerate-devices 可以查看支持的组合)");
    }
    // 开流前先把彩色相机白平衡与曝光锁成手动: D435i 冷启动时固件默认开启自动白平衡 (AWB=1),
    // 如果先 pipe_.start() 等出第一帧再关 AWB, 前 ~400 ms 里 RGB ISP 盯着橙色托盘跑 AWB 会把
    // 内部绿/品红校正锁偏 (即使随后关 AWB 并设 6500 K, 画面仍永久偏红直到断电重启)。
    try {
      apply_color_settings(device_.first<rs2::color_sensor>());
    } catch (const rs2::error& e) {
      log::warn("开流前预设彩色选项失败 (将在开流后重试): ", e.what());
    }

    const rs2::pipeline_profile profile = pipe_.start(cfg);
    streaming_ = true;
    pixel_format_ = fmt.pfnc;
    rs2::frameset first;
    if (!pipe_.try_wait_for_frames(&first, kFirstFrameMs)) {
      throw StartGlitch("开流后 " + std::to_string(kFirstFrameMs / 1000) + " 秒没有画面");
    }
    const rs2::device dev = profile.get_device();
    rs2::depth_sensor depth_sensor = dev.first<rs2::depth_sensor>();
    if (config_.depth.enable) {
      for (const auto& [name, value] : config_.depth.options) apply_option(depth_sensor, name, value, "深度相机");
    }
    apply_color_settings(dev.first<rs2::color_sensor>());

    const auto color = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
    color_intrinsics_ = to_intrinsics(color.get_intrinsics());
    log::info("彩色: ", color.width(), "x", color.height(), " ", fmt.name, " @ ", color.fps(),
              " fps, fx=", color_intrinsics_.fx, " fy=", color_intrinsics_.fy, " cx=", color_intrinsics_.cx,
              " cy=", color_intrinsics_.cy);

    if (config_.depth.enable) {
      depth_units_ = depth_sensor.get_depth_scale();

      const auto depth = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
      depth_intrinsics_ = to_intrinsics(depth.get_intrinsics());
      depth_to_color_ = to_extrinsics(depth.get_extrinsics_to(color));
      const auto& t = depth_to_color_.translation;
      log::info("深度: ", depth.width(), "x", depth.height(), " @ ", depth.fps(), " fps, 单位 ",
                depth_units_ * 1000, " mm, 深度->彩色 平移 (", t[0] * 1000, ", ", t[1] * 1000, ", ", t[2] * 1000,
                ") mm");
    }
  }

  void apply_color_settings(rs2::color_sensor sensor) {
    const std::string label = "彩色相机";
    if (config_.exposure_auto) {
      apply_option(sensor, "enable_auto_exposure", *config_.exposure_auto ? "1" : "0", label);
    }
    if (config_.exposure_us && !config_.exposure_auto.value_or(false)) {
      // 彩色相机的曝光单位是 100 微秒
      const double units = std::max(1.0, *config_.exposure_us / 100.0);
      apply_option(sensor, "exposure", std::to_string(static_cast<int>(units + 0.5)), label);
    }
    if (config_.gain_db && !config_.exposure_auto.value_or(false)) {
      apply_option(sensor, "gain", std::to_string(static_cast<int>(*config_.gain_db + 0.5)), label);
    }
    for (const auto& [name, value] : config_.features) apply_option(sensor, name, value, label);
  }

  CameraConfig config_;
  rs2::context ctx_;
  rs2::device device_;
  rs2::pipeline pipe_{ctx_};
  CameraInfo info_;
  bool open_ = false;
  bool streaming_ = false;

  std::uint32_t pixel_format_ = 0;
  Intrinsics color_intrinsics_;
  Intrinsics depth_intrinsics_;
  Extrinsics depth_to_color_;
  float depth_units_ = 0.001f;
  std::atomic<std::uint64_t> completed_{0};
};

}  // namespace

std::unique_ptr<ICamera> make_realsense_camera(const CameraConfig& config) {
  return std::make_unique<RealSenseCamera>(config);
}

std::vector<CameraInfo> list_realsense_cameras() {
  std::vector<CameraInfo> result;
  try {
    rs2::context ctx;
    for (const rs2::device dev : ctx.query_devices()) {
      CameraInfo c;
      c.backend = "realsense";
      c.vendor = "RealSense";
      c.model = model_name(dev);
      c.serial = device_info(dev, RS2_CAMERA_INFO_SERIAL_NUMBER);
      c.id = c.serial;
      result.push_back(std::move(c));
    }
  } catch (const rs2::error& e) {
    throw CameraError(std::string("RealSense 枚举相机失败: ") + e.what());
  }
  return result;
}

}  // namespace vision::detail
