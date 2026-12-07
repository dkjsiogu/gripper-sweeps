// 模拟的 "眼睛": 直接读模拟下位机托盘上的积木, 不需要相机。位置是准的 (相当于识别和标定都完美)

#include <utility>

#include "vision/control/sim.hpp"
#include "vision/task/eye.hpp"

namespace vision::task {
namespace {

class SimEye final : public IEye {
 public:
  explicit SimEye(const control::SimGantry& sim) : sim_(sim) {}

  std::vector<Target> look() override {
    const double table_z = sim_.config().table_z;
    std::vector<Target> targets;
    for (const auto& o : sim_.objects()) {
      if (o.held || o.box) continue;  // 在夹爪里 / 储物盒里, 不在托盘上
      Target t;
      t.label = o.label;
      t.top = t.camera = {o.x, o.y, table_z - o.height};
      t.height = o.height;
      const double h = o.size / 2;
      for (const auto& [dx, dy] : {std::pair{-h, -h}, {h, -h}, {h, h}, {-h, h}}) t.footprint.push_back({o.x + dx, o.y + dy, t.top.z});
      targets.push_back(t);
    }
    return targets;
  }

 private:
  const control::SimGantry& sim_;
};

}  // namespace

std::unique_ptr<IEye> make_sim_eye(const control::SimGantry& sim) { return std::make_unique<SimEye>(sim); }

}  // namespace vision::task
