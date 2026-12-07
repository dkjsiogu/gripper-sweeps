// CPU 转换: OpenCV cvtColor, 直接写进缓冲池里的内存 (每帧不重新分配)

#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

#include "converters.hpp"
#include "vision/core/pixel_format.hpp"

namespace vision::detail {
namespace {

struct CpuFormat {
  std::uint32_t code;
  int src_type;  ///< 原始数据的 OpenCV 类型
  int convert;   ///< cv::cvtColor 的转换码, -1 = 直接拷贝
};

// 注意 OpenCV 的 Bayer 命名和 GenICam 是错开的:
// GenICam BayerRG (第一行 R G) 对应 OpenCV 的 COLOR_BayerBG2BGR, 其余同理。
constexpr CpuFormat kFormats[] = {
    {pfnc::Mono8, CV_8UC1, -1},
    {pfnc::BayerRG8, CV_8UC1, cv::COLOR_BayerBG2BGR},
    {pfnc::BayerGB8, CV_8UC1, cv::COLOR_BayerGR2BGR},
    {pfnc::BayerGR8, CV_8UC1, cv::COLOR_BayerGB2BGR},
    {pfnc::BayerBG8, CV_8UC1, cv::COLOR_BayerRG2BGR},
    {pfnc::RGB8, CV_8UC3, cv::COLOR_RGB2BGR},
    {pfnc::BGR8, CV_8UC3, -1},
    {pfnc::YUV422_8, CV_8UC2, cv::COLOR_YUV2BGR_YUYV},
    {pfnc::YUV422_8_UYVY, CV_8UC2, cv::COLOR_YUV2BGR_UYVY},
};

class CpuConverter final : public IFrameConverter {
 public:
  explicit CpuConverter(std::shared_ptr<Allocator> allocator) : allocator_(std::move(allocator)) {}

  void convert(const RawImage& raw, Frame& frame) override {
    const CpuFormat* fmt = nullptr;
    for (const auto& f : kFormats) {
      if (f.code == raw.pixel_format) fmt = &f;
    }
    if (!fmt) {
      throw std::runtime_error("暂不支持的像素格式 " + pfnc::name(raw.pixel_format) +
                               ", 可以在配置里把 pixel_format 改成 BayerRG8 / Mono8 / BGR8");
    }
    if (raw.empty() || raw.width <= 0 || raw.height <= 0) throw std::runtime_error("图像数据为空");

    const std::size_t expected = static_cast<std::size_t>(raw.width) * raw.height * CV_ELEM_SIZE(fmt->src_type);
    if (raw.size < expected) {
      throw std::runtime_error("图像数据不完整: 收到 " + std::to_string(raw.size) + " 字节, 应为 " +
                               std::to_string(expected));
    }

    const int out_type = raw.pixel_format == pfnc::Mono8 ? CV_8UC1 : CV_8UC3;
    ensure_pool(pool_, allocator_, static_cast<std::size_t>(raw.width) * raw.height * CV_ELEM_SIZE(out_type));
    auto storage = pool_->acquire();

    const cv::Mat src(raw.height, raw.width, fmt->src_type, const_cast<std::uint8_t*>(raw.data));
    cv::Mat dst(raw.height, raw.width, out_type, storage.get());
    if (fmt->convert < 0) {
      src.copyTo(dst);
    } else {
      cv::cvtColor(src, dst, fmt->convert);  // dst 尺寸/类型已经对了, OpenCV 不会重新分配
    }

    frame.image = dst;
    color_gains_.apply(frame.image);
    frame.storage = std::move(storage);
    frame.gpu_accessible = allocator_->gpu_accessible();
    copy_metadata(raw, frame);
  }

  void set_color_gains(const ColorGains& gains) override { color_gains_ = gains; }
  bool handles_color_gains() const override { return true; }

  const char* device() const override { return "cpu"; }

 private:
  std::shared_ptr<Allocator> allocator_;
  std::shared_ptr<BufferPool> pool_;
  ColorGains color_gains_;
};

}  // namespace

std::unique_ptr<IFrameConverter> make_cpu_converter(std::shared_ptr<Allocator> allocator) {
  return std::make_unique<CpuConverter>(allocator ? std::move(allocator) : host_allocator());
}

}  // namespace vision::detail
