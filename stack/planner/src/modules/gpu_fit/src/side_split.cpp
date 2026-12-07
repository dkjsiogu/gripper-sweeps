#include "vision/gpu_fit/solid_fit.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {

struct Point {
  double x;
  double y;
};

double cross(const Point& a, const Point& b) {
  return a.x * b.y - a.y * b.x;
}

double turn(const Point& a, const Point& b, const Point& c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// Both chains are walked in the same lexicographic order. The endpoint edges
// cancel when subtracting their signed double areas.
class Hull {
 public:
  explicit Hull(int n) {
    lower_.reserve(n);
    upper_.reserve(n);
  }

  void reset() {
    lower_.clear();
    upper_.clear();
    lower_area_ = upper_area_ = 0.;
  }

  void add(const Point& p) {
    append(lower_, lower_area_, p, 1.);
    append(upper_, upper_area_, p, -1.);
  }

  double area() const { return .5 * std::abs(lower_area_ - upper_area_); }

 private:
  static void append(std::vector<Point>& chain, double& area, const Point& p, double sign) {
    while (chain.size() > 1 && sign * turn(chain[chain.size() - 2], chain.back(), p) <= 0.) {
      area -= cross(chain[chain.size() - 2], chain.back());
      chain.pop_back();
    }
    if (!chain.empty()) area += cross(chain.back(), p);
    chain.push_back(p);
  }

  std::vector<Point> lower_, upper_;
  double lower_area_ = 0., upper_area_ = 0.;
};

float median(std::vector<float>& values) {
  const auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  return values.size() % 2 ? *middle : (*middle + *std::max_element(values.begin(), middle)) * .5f;
}

struct Half {
  explicit Half(int n) : hull(n) {
    height.reserve(n);
    texture.reserve(n);
  }

  void reset() {
    hull.reset();
    height.clear();
    texture.clear();
  }

  Hull hull;
  std::vector<float> height, texture;
};

}  // namespace

int vision_side_split_best(const float* xy, const float* features, const uint8_t* visible, int32_t n,
                           const double* projections, const double* cuts, int32_t n_angles,
                           int32_t cuts_per_angle, int32_t min_part, float g_ref, float whole_area) {
  if (!xy || !features || !visible || !projections || !cuts || n <= 0 || n_angles <= 0 ||
      cuts_per_angle <= 0 || min_part < 1 || !(g_ref > 0.f)) {
    return -2;
  }
  // A half-plane mask preserves this order, so all of the nested cuts can
  // construct their hulls without sorting a fresh point array for each side.
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return xy[2 * a] == xy[2 * b] ? xy[2 * a + 1] < xy[2 * b + 1] : xy[2 * a] < xy[2 * b];
  });

  Half halves[2] = {Half(n), Half(n)};
  int best = -1;
  double best_score = 0.;
  const double original_solidity = n / std::max(static_cast<double>(whole_area), 1.);
  for (int angle = 0; angle < n_angles; ++angle) {
    const double* pr = projections + angle * n;
    for (int c = 0; c < cuts_per_angle; ++c) {
      const int candidate = angle * cuts_per_angle + c;
      const double cut = cuts[candidate];
      for (auto& half : halves) half.reset();
      double edge = 0., valley = 0.;
      int band_count = 0;
      for (int i : order) {
        const float* f = features + 4 * i;
        const double p = pr[i];
        auto& half = halves[p > cut];
        half.hull.add({xy[2 * i], xy[2 * i + 1]});
        half.height.push_back(f[3]);
        if (visible[i]) {
          half.texture.push_back(f[2]);
          if (std::abs(p - cut) <= 2.5) {
            edge += f[0];
            valley += f[1];
            ++band_count;
          }
        }
      }
      auto& a = halves[0];
      auto& b = halves[1];
      if (a.height.size() < static_cast<std::size_t>(min_part) ||
          b.height.size() < static_cast<std::size_t>(min_part) ||
          a.texture.size() < 80 || b.texture.size() < 80 || band_count < 12) {
        continue;
      }
      const double tex_a = median(a.texture) + 1.;
      const double tex_b = median(b.texture) + 1.;
      const double texture_jump = std::max(0., std::log(std::max(tex_a / tex_b, tex_b / tex_a)) - .35);
      const double convex_gain = std::max(0., n / std::max(a.hull.area() + b.hull.area(), 1.) - original_solidity);
      const double height_jump = std::abs(static_cast<double>(median(a.height)) - median(b.height)) / 12.;
      const double score = .9 * edge / (band_count * g_ref) + 1.2 * valley / (band_count * 15.) +
                           1.1 * texture_jump + 3. * convex_gain + .5 * height_jump;
      if (best == -1 || score > best_score) {
        best = candidate;
        best_score = score;
      }
    }
  }
  return best;
}
