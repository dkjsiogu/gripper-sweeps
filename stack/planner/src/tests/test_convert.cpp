// 格式转换的正确性测试 (不需要相机):
// 用一张平滑的彩色渐变图, 做成 4 种 Bayer 排列, 分别用 CPU / CUDA 转回 BGR, 和原图比较。
// 能发现颜色通道顺序错、Bayer 排列对应错、零拷贝路径读错内存等问题。
//
// 用法: test_convert          全部通过返回 0

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/pixel_format.hpp"
#include "vision/imgproc/converter.hpp"

namespace {

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

/// 平滑渐变图: B 随 x 变, G 随 y 变, R 随 x+y 变 (去马赛克后应该几乎无损)
cv::Mat make_reference(int w, int h) {
  cv::Mat img(h, w, CV_8UC3);
  for (int y = 0; y < h; ++y) {
    auto* p = img.ptr<cv::Vec3b>(y);
    for (int x = 0; x < w; ++x) {
      p[x] = cv::Vec3b(static_cast<uchar>(x * 255 / (w - 1)), static_cast<uchar>(y * 255 / (h - 1)),
                       static_cast<uchar>((x + y) * 255 / (w + h - 2)));
    }
  }
  return img;
}

/// 按 GenICam 的 Bayer 排列取样。pattern 是左上角 2x2 的颜色, 例如 "RGGB"
cv::Mat mosaic(const cv::Mat& bgr, const char* pattern) {
  cv::Mat raw(bgr.rows, bgr.cols, CV_8UC1);
  auto channel = [](char c) { return c == 'B' ? 0 : c == 'G' ? 1 : 2; };
  for (int y = 0; y < bgr.rows; ++y) {
    for (int x = 0; x < bgr.cols; ++x) {
      raw.at<uchar>(y, x) = bgr.at<cv::Vec3b>(y, x)[channel(pattern[(y % 2) * 2 + (x % 2)])];
    }
  }
  return raw;
}

/// 去掉边缘 4 像素后的每通道平均绝对误差
cv::Scalar mean_abs_diff(const cv::Mat& a, const cv::Mat& b) {
  const cv::Rect inner(4, 4, a.cols - 8, a.rows - 8);
  cv::Mat diff;
  cv::absdiff(a(inner), b(inner), diff);
  return cv::mean(diff);
}

/// 把数据放进指定分配器的内存里, 包装成 RawImage (模拟相机缓冲区)
vision::RawImage make_raw(const cv::Mat& data, std::uint32_t pf, const std::shared_ptr<vision::Allocator>& alloc) {
  const std::size_t bytes = data.total() * data.elemSize();
  void* mem = alloc->allocate(bytes);
  std::memcpy(mem, data.data, bytes);
  vision::RawImage raw;
  raw.data = static_cast<const std::uint8_t*>(mem);
  raw.size = bytes;
  raw.width = data.cols;
  raw.height = data.rows;
  raw.pixel_format = pf;
  raw.gpu_accessible = alloc->gpu_accessible();
  raw.hold = std::shared_ptr<void>(mem, [alloc](void* p) { alloc->deallocate(p); });
  return raw;
}

void test_device(const std::string& device, const cv::Mat& ref) {
  const auto alloc = vision::preferred_allocator(device);
  auto conv = vision::create_converter(device, alloc);
  std::printf("[%s] 缓冲区内存 %s\n", conv->device(), alloc->name());

  struct Case {
    std::uint32_t pf;
    const char* pattern;
  };
  const Case cases[] = {{vision::pfnc::BayerRG8, "RGGB"},
                        {vision::pfnc::BayerBG8, "BGGR"},
                        {vision::pfnc::BayerGR8, "GRBG"},
                        {vision::pfnc::BayerGB8, "GBRG"}};
  for (const auto& c : cases) {
    // 两种来源: 和转换器同一种内存 (零拷贝路径), 以及普通内存 (需要先拷贝)
    for (const auto& src_alloc : {alloc, vision::host_allocator()}) {
      vision::Frame frame;
      conv->convert(make_raw(mosaic(ref, c.pattern), c.pf, src_alloc), frame);
      const cv::Scalar err = mean_abs_diff(frame.image, ref);
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s (%s 内存): 误差 B %.2f G %.2f R %.2f", vision::pfnc::name(c.pf).c_str(),
                    src_alloc->name(), err[0], err[1], err[2]);
      expect(frame.image.type() == CV_8UC3 && err[0] < 2 && err[1] < 2 && err[2] < 2, buf);
    }
  }

  // 非 Bayer 格式: 应该完全一致
  cv::Mat rgb;
  cv::Mat channels[3];
  cv::split(ref, channels);
  std::swap(channels[0], channels[2]);
  cv::merge(channels, 3, rgb);
  vision::Frame f1, f2, f3;
  conv->convert(make_raw(ref, vision::pfnc::BGR8, alloc), f1);
  expect(cv::norm(f1.image, ref, cv::NORM_INF) == 0, "BGR8 原样输出");
  conv->convert(make_raw(rgb, vision::pfnc::RGB8, alloc), f2);
  expect(cv::norm(f2.image, ref, cv::NORM_INF) == 0, "RGB8 -> BGR");
  conv->convert(make_raw(channels[1], vision::pfnc::Mono8, alloc), f3);
  expect(f3.image.type() == CV_8UC1 && cv::norm(f3.image, channels[1], cv::NORM_INF) == 0, "Mono8 原样输出");

  // YUV422 (RealSense 彩色相机的原生格式): 随机字节都是合法的 YUV, 结果要和 OpenCV 逐位一致
  cv::Mat yuv(ref.rows, ref.cols, CV_8UC2);
  cv::randu(yuv, 0, 256);
  const struct {
    std::uint32_t pf;
    int code;
    const char* name;
  } yuv_cases[] = {{vision::pfnc::YUV422_8, cv::COLOR_YUV2BGR_YUYV, "YUYV"},
                   {vision::pfnc::YUV422_8_UYVY, cv::COLOR_YUV2BGR_UYVY, "UYVY"}};
  for (const auto& c : yuv_cases) {
    cv::Mat expected;
    cv::cvtColor(yuv, expected, c.code);
    for (const auto& src_alloc : {alloc, vision::host_allocator()}) {
      vision::Frame f;
      conv->convert(make_raw(yuv, c.pf, src_alloc), f);
      const double err = cv::norm(f.image, expected, cv::NORM_INF);
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s -> BGR (%s 内存): 和 OpenCV 最大差 %.0f", c.name, src_alloc->name(), err);
      expect(f.image.type() == CV_8UC3 && err == 0, buf);
    }
  }

  // 软件白平衡 (ColorGains) 融合核: 和 CPU cv::LUT 逐位一致, Mono8 不受影响
  const vision::ColorGains gains(cv::Vec3d(0.783, 1.0, 0.922));
  conv->set_color_gains(gains);
  expect(conv->handles_color_gains(), "converter 声明支持融合 ColorGains");
  for (const auto& c : yuv_cases) {
    cv::Mat expected;
    cv::cvtColor(yuv, expected, c.code);
    gains.apply(expected);
    vision::Frame f;
    conv->convert(make_raw(yuv, c.pf, alloc), f);
    const double err = cv::norm(f.image, expected, cv::NORM_INF);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s + ColorGains 融合: 和 OpenCV 最大差 %.0f", c.name, err);
    expect(f.image.type() == CV_8UC3 && err == 0, buf);
  }
  {
    cv::Mat expected_bgr = ref.clone();
    gains.apply(expected_bgr);
    vision::Frame fg1, fg2, fg3;
    conv->convert(make_raw(ref, vision::pfnc::BGR8, alloc), fg1);
    expect(cv::norm(fg1.image, expected_bgr, cv::NORM_INF) == 0, "BGR8 + ColorGains 融合逐位一致");
    conv->convert(make_raw(rgb, vision::pfnc::RGB8, alloc), fg2);
    expect(cv::norm(fg2.image, expected_bgr, cv::NORM_INF) == 0, "RGB8 -> BGR + ColorGains 融合逐位一致");
    conv->convert(make_raw(channels[1], vision::pfnc::Mono8, alloc), fg3);
    expect(fg3.image.type() == CV_8UC1 && cv::norm(fg3.image, channels[1], cv::NORM_INF) == 0,
           "Mono8 + ColorGains 不受影响");
  }
  conv->set_color_gains(vision::ColorGains{});
  {
    vision::Frame f_reset;
    conv->convert(make_raw(ref, vision::pfnc::BGR8, alloc), f_reset);
    expect(cv::norm(f_reset.image, ref, cv::NORM_INF) == 0, "重置 ColorGains 为单位增益后 BGR8 恢复原值");
  }
}

}  // namespace

int main() {
  const cv::Mat ref = make_reference(1440, 1080);
  test_device("cpu", ref);
  if (vision::resolve_convert_device("auto") == "cuda") {
    test_device("cuda", ref);
  } else {
    std::printf("[cuda] 没有可用的 CUDA, 跳过\n");
  }
  std::printf("%s (%d 项失败)\n", g_failures == 0 ? "全部通过" : "有失败", g_failures);
  return g_failures == 0 ? 0 : 1;
}
