#include "vision/core/pixel_format.hpp"

#include <cstdio>

namespace vision::pfnc {

std::string name(std::uint32_t code) {
  switch (code) {
    case Mono8: return "Mono8";
    case BayerGR8: return "BayerGR8";
    case BayerRG8: return "BayerRG8";
    case BayerGB8: return "BayerGB8";
    case BayerBG8: return "BayerBG8";
    case RGB8: return "RGB8";
    case BGR8: return "BGR8";
    case YUV422_8: return "YUV422_8";
    case YUV422_8_UYVY: return "YUV422_8_UYVY";
    default: break;
  }
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", code);
  return buf;
}

}  // namespace vision::pfnc
