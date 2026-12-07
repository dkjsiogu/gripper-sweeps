#pragma once

#include <memory>
#include <string>

#include "vision/core/frame.hpp"
#include "vision/core/memory.hpp"
#include "vision/imgproc/color_gains.hpp"

namespace vision {

/// 相机原始数据 (RawImage) -> Frame (BGR8 彩色 / Mono8 黑白)
class IFrameConverter {
 public:
  IFrameConverter() = default;
  IFrameConverter(const IFrameConverter&) = delete;
  IFrameConverter& operator=(const IFrameConverter&) = delete;
  virtual ~IFrameConverter() = default;

  /// 转换一帧。frame.image 的内存来自内部缓冲池, Frame 释放后自动归还。失败抛异常。
  virtual void convert(const RawImage& raw, Frame& frame) = 0;

  /// 可选: 设置软件白平衡查找表 (CUDA 转换器直接在 GPU 内核中融合乘增益, 消除 CPU 回读遍历)
  virtual void set_color_gains(const ColorGains&) {}

  /// 本转换器是否已在 convert() 内完成 color_gains (为 true 时调用方无需再跑 CPU ColorGains::apply)
  virtual bool handles_color_gains() const { return false; }

  /// "cpu" 或 "cuda"
  virtual const char* device() const = 0;
};

/// "auto" -> 有 CUDA 就是 "cuda", 否则 "cpu"; 其他值原样检查后返回
std::string resolve_convert_device(const std::string& requested);

/// 某种转换设备最合适的内存: cuda 用统一内存 (相机缓冲区也用它, 整条链路零拷贝), cpu 用普通内存
std::shared_ptr<Allocator> preferred_allocator(const std::string& device);

/// device: "cpu" / "cuda" / "auto"; allocator 为空时用 preferred_allocator(device)
std::unique_ptr<IFrameConverter> create_converter(const std::string& device,
                                                  std::shared_ptr<Allocator> allocator = nullptr);

}  // namespace vision
