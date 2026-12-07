#include "vision/control/skills.hpp"

#include <algorithm>
#include <cmath>

namespace vision::control {
namespace {

constexpr double kSame = 0.01;  ///< 差这么少 (mm) 就不用再动了

}  // namespace

void travel(Gantry& g, const Position& to, const PickParams& p) {
  const Position now = g.status().position;
  const Position tr = g.options().travel;
  const double cx = std::clamp(now.x, 0.0, tr.x);
  const double cy = std::clamp(now.y, 0.0, tr.y);
  if (std::fabs(now.z - p.travel_z) > kSame) g.move_to({cx, cy, p.travel_z});
  if (std::hypot(now.x - to.x, now.y - to.y) > kSame) g.move_to({to.x, to.y, p.travel_z});
  if (std::fabs(to.z - p.travel_z) > kSame) g.move_to(to);
}

void pick(Gantry& g, double x, double y, double z, const PickParams& p) {
  // 固件要求夹爪动作时三轴停着, 所以先张开再走 (以前是一边平移一边张开)
  if (p.open_before_descend) g.release();
  travel(g, {x, y, p.travel_z}, p);
  g.move_to({x, y, z});
  g.grab();
  g.move_to({x, y, p.travel_z});
}

void place(Gantry& g, const Position& at, const PickParams& p) {
  travel(g, at, p);
  g.release();
  if (std::fabs(at.z - p.travel_z) > kSame) g.move_to({at.x, at.y, p.travel_z});
}

}  // namespace vision::control
