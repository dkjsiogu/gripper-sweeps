#pragma once

#include <cstdint>
#include <string>

// GenICam PFNC 像素格式编码。这是行业标准, Aravis / 海康 MVS / Basler 等用的是同一套数值。
namespace vision::pfnc {

inline constexpr std::uint32_t Mono8 = 0x01080001;
inline constexpr std::uint32_t BayerGR8 = 0x01080008;
inline constexpr std::uint32_t BayerRG8 = 0x01080009;
inline constexpr std::uint32_t BayerGB8 = 0x0108000A;
inline constexpr std::uint32_t BayerBG8 = 0x0108000B;
inline constexpr std::uint32_t RGB8 = 0x02180014;
inline constexpr std::uint32_t BGR8 = 0x02180015;
inline constexpr std::uint32_t YUV422_8 = 0x02100032;       ///< YUYV
inline constexpr std::uint32_t YUV422_8_UYVY = 0x0210001F;  ///< UYVY

/// 每个像素占多少位 (编码的 16~23 位)
constexpr int bits_per_pixel(std::uint32_t code) { return static_cast<int>((code >> 16) & 0xFF); }

constexpr bool is_bayer8(std::uint32_t code) {
  return code == BayerGR8 || code == BayerRG8 || code == BayerGB8 || code == BayerBG8;
}

/// 例如 0x01080009 -> "BayerRG8", 不认识的返回 "0x........"
std::string name(std::uint32_t code);

}  // namespace vision::pfnc
