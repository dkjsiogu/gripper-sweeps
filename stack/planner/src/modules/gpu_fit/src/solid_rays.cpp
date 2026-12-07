#include "vision/gpu_fit/solid_fit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

double dot(const double* a, const double* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

}  // namespace

void vision_solid_rays(const double* origin, const double* rays, const double* depth,
                       const uint8_t* own, int32_t n_rays, const double* normals,
                       const double* offsets, int32_t n_faces, double* hits, double* misses) {
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> numerator(n_faces);
  for (int face = 0; face < n_faces; ++face) {
    numerator[face] = offsets[face] - dot(origin, normals + 3 * face);
  }
  for (int i = 0; i < n_rays; ++i) {
    const double* ray = rays + 3 * i;
    double enter = -infinity;
    double exit = infinity;
    bool outside = false;
    for (int face = 0; face < n_faces; ++face) {
      const double dir = dot(ray, normals + 3 * face);
      if (dir < -1e-9) {
        enter = std::max(enter, numerator[face] / dir);
      } else if (dir > 1e-9) {
        exit = std::min(exit, numerator[face] / dir);
      } else if (numerator[face] < 0.) {
        outside = true;
      }
    }
    hits[i] = !outside && exit > enter && exit > 0. ? std::max(enter, 0.) : infinity;
    if (own[i]) {
      const double point[] = {origin[0] + depth[i] * ray[0], origin[1] + depth[i] * ray[1],
                              origin[2] + depth[i] * ray[2]};
      double miss = 0.;
      for (int face = 0; face < n_faces; ++face) {
        miss = std::max(miss, dot(point, normals + 3 * face) - offsets[face]);
      }
      *misses++ = miss;
    }
  }
}

int32_t vision_color_mode_seed(const float* lab, int32_t n, int32_t stride, float radius_sq) {
  int best_index = 0;
  int best_count = -1;
  for (int i = 0; i < n; i += stride) {
    int count = 0;
    const float* seed = lab + 3 * i;
    for (int j = 0; j < n; ++j) {
      const float* point = lab + 3 * j;
      const float l = point[0] - seed[0];
      const float a = point[1] - seed[1];
      const float b = point[2] - seed[2];
      count += (l * l + a * a) + b * b < radius_sq;
    }
    if (count > best_count) {
      best_count = count;
      best_index = i;
    }
  }
  return best_index;
}
