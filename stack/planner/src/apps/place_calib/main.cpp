// place_calib: 不看夹爪的手眼标定 (检查 / 修正)。
//   夹爪夹起托盘上的一块积木, 放到托盘上一个个格点上; 每放一次退到拍照点看积木在哪。
//   "龙门放下它的位置 (编码器, 准到 0.05 mm)" <-> "相机看到它的顶面中心" 一对一对记到 CSV,
//   再用 tools/handeye/fit_place.py 拟合 hand_eye.correction (XY 二次修正)。
//   不需要看见夹爪, 托盘最里面 (离相机远、以前标定没覆盖的地方) 也能标。
//
//   place_calib                      真相机 + 真龙门, 默认 5 x 4 个格点
//   place_calib --grid 6x5 --area 5 10 85 140   格点数 (X 方向 x Y 方向) 和范围 [x0 y0 x1 y1]
//   place_calib --sim                模拟下位机 + 模拟托盘 (测流程)
//   place_calib -o place.csv         记录写到哪 (默认 place_calib.csv)
// 托盘上要有一块能抓的积木 (方块最好), 其它积木会被避开 (格点离它们太近就跳过)。Ctrl+C = 急停。
//
// 放下: 先快速下到 "夹起来时的高度上方 3 mm", 再慢速 (0.15) 往下 6 mm, 碰到底 (FAIL MOVE) 就算放好了, 松开。
// 夹回来: 在放下的位置 (不是看到的位置) 夹, 夹爪在 Y 方向会把积木摆正; X 方向积木在手指里的位置一直不变。

#include <pthread.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "vision/control/config.hpp"
#include "vision/control/gantry.hpp"
#include "vision/control/sim.hpp"
#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/detector/detector.hpp"
#include "vision/pipeline/capture_pipeline.hpp"
#include "vision/task/eye.hpp"
#include "vision/task/hand_eye.hpp"
#include "vision/task/sorter.hpp"

namespace {

using namespace vision;
using control::Position;

std::atomic<control::Gantry*> g_gantry{nullptr};

void signal_thread(sigset_t set) {
  bool stopped = false;
  while (true) {
    int sig = 0;
    if (sigwait(&set, &sig) != 0) continue;
    control::Gantry* g = g_gantry.load();
    if (g && !stopped) {
      stopped = true;
      try {
        g->stop();
        std::fprintf(stderr, "\n[急停已发送, 再按一次 Ctrl+C 直接退出]\n");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[急停失败: %s]\n", e.what());
      }
      continue;
    }
    std::_Exit(130);
  }
}

double dist_xy(const Position& a, const Position& b) { return std::hypot(a.x - b.x, a.y - b.y); }

std::string text(const Position& p) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "(%.2f, %.2f, %.2f)", p.x, p.y, p.z);
  return buf;
}

/// 沿 X、Y 各自的投影范围
void extents(const task::Target& t, double& wx, double& wy) {
  double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (const auto& p : t.footprint) {
    x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
  }
  wx = t.footprint.empty() ? 0 : x1 - x0;
  wy = t.footprint.empty() ? 0 : y1 - y0;
}

struct Calib {
  control::Gantry& g;
  task::IEye& eye;
  const task::SorterConfig& cfg;
  double down = 1;

  Position look_pose() const { return cfg.look.empty() ? cfg.park : cfg.look.front(); }

  /// 从现在的位置去 to: 先竖直到平移高度, 再平移, 再竖直
  void travel(const Position& to) { control::travel(g, to, cfg.pick); }

  std::vector<task::Target> look() {
    travel(look_pose());
    return eye.look();
  }

  /// 夹着积木放到 (x, y): 夹起来时夹爪在 grip_z (积木底面在托盘上); 放的地方底面可能高一点或低一点。返回松开时的 Z
  double put(double x, double y, double grip_z) {
    travel({x, y, cfg.pick.travel_z});
    g.move_to({x, y, grip_z - 3 * down});
    try {
      g.move_to({x, y, grip_z + 3 * down}, 0.15);
    } catch (const control::GantryError& e) {
      if (e.reason() != control::GantryError::Reason::Stuck) throw;
      log::info("  碰到底了 (FAIL MOVE), 停在 ", text(g.status().position));
    }
    const double z = g.status().position.z;
    g.release();
    g.move_to({x, y, cfg.pick.travel_z});
    return z;
  }

  void take(double x, double y, double grip_z) {
    travel({x, y, cfg.pick.travel_z});
    g.move_to({x, y, grip_z});
    g.grab();
    g.move_to({x, y, cfg.pick.travel_z});
  }
};

}  // namespace

int main(int argc, char** argv) {
  bool use_sim = false;
  int nx = 5, ny = 4;
  double area[4] = {10, 15, 85, 135};
  std::string out = "place_calib.csv";
  std::filesystem::path dir = default_config_path("picker.yaml").parent_path();
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--sim") use_sim = true;
    else if (arg == "--grid") {
      if (std::sscanf(value().c_str(), "%dx%d", &nx, &ny) != 2 || nx < 1 || ny < 1) {
        std::cerr << "--grid 写成 5x4\n";
        return 2;
      }
    } else if (arg == "--area") {
      for (double& a : area) a = std::atof(value().c_str());
    } else if (arg == "-o") out = value();
    else if (arg == "-C") dir = value();
    else {
      std::cerr << "用法: " << argv[0] << " [--sim] [--grid 5x4] [--area x0 y0 x1 y1] [-o place_calib.csv] [-C 配置目录]\n";
      return arg == "-h" || arg == "--help" ? 0 : 2;
    }
  }

  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);
  std::thread(signal_thread, set).detach();

  try {
    const auto picker_fs = open_config(dir / "picker.yaml");
    const auto gantry_fs = open_config(dir / "gantry.yaml");
    const auto gantry_cfg = control::GantryConfig::from_yaml(gantry_fs["gantry"], gantry_fs["pick"]);
    auto cfg = task::SorterConfig::from_yaml(picker_fs["task"], picker_fs["bins"], gantry_cfg.options.box_slots);
    cfg.pick = gantry_cfg.pick;

    std::unique_ptr<control::SimGantry> sim;
    std::unique_ptr<CapturePipeline> pipeline;
    std::unique_ptr<detector::IDetector> detector;
    std::unique_ptr<task::IEye> eye;
    std::unique_ptr<control::ITransport> link;
    if (use_sim) {
      control::SimConfig sc;
      sc.table_z = cfg.table_z;
      sc.drop = cfg.drop;
      sc.time_scale = 10;
      sc.travel = gantry_cfg.options.travel;
      auto setup = control::make_sim_gantry(sc);
      setup.sim->add_object(50, 70, 20, "cube");
      setup.sim->add_object(30, 120, 20, "other");
      sim = std::move(setup.sim);
      link = std::move(setup.link);
      eye = task::make_sim_eye(*sim);
    } else {
      const auto hand_eye = task::HandEye::from_yaml(picker_fs["hand_eye"]);
      detector = detector::make_detector(picker_fs["detector"]);
      const auto camera_fs = open_config(dir / "camera.yaml");
      pipeline = CapturePipeline::create(CameraConfig::from_yaml(camera_fs["camera"]),
                                         PipelineConfig::from_yaml(camera_fs["pipeline"]));
      pipeline->start();
      task::CameraEyeOptions eye_opt;
      eye_opt.settle_ms = read_or<int>(picker_fs["task"]["settle_ms"], eye_opt.settle_ms);
      eye = task::make_camera_eye(*pipeline, *detector, hand_eye, eye_opt);
      link = control::open_serial(gantry_cfg.device, gantry_cfg.baud);
    }

    control::Gantry gantry(std::move(link), gantry_cfg.options);
    g_gantry = &gantry;
    Calib c{gantry, *eye, cfg, cfg.down()};
    gantry.ready();
    gantry.release();

    // ---- 找一块能抓的 ----
    std::vector<task::Target> seen = c.look();
    const task::Plan p = task::plan(cfg, seen);
    if (p.steps.empty()) throw std::runtime_error("托盘上没有能抓的积木 (放一块方块在中间)");
    const task::Step first = p.steps.front();
    const double depth = (first.grip_z - first.target.top.z) * c.down;  // 夹在顶面以下多深
    log::info("用 ", first.target.label, " 顶面 ", text(first.target.top), " 夹在顶面以下 ", depth, " mm");
    std::vector<task::Target> others;  // 别的积木: 格点要躲开它们
    for (const auto& t : seen) {
      if (dist_xy(t.top, first.target.top) > 1) others.push_back(t);
    }
    c.take(first.target.top.x, first.target.top.y, first.grip_z);
    double grip_z = first.grip_z;

    // ---- 格点 (蛇形走), 离别的积木太近的跳过 ----
    std::vector<Position> grid;
    for (int i = 0; i < nx; ++i) {
      for (int k = 0; k < ny; ++k) {
        const int j = i % 2 ? ny - 1 - k : k;
        const double x = nx > 1 ? area[0] + (area[2] - area[0]) * i / (nx - 1) : (area[0] + area[2]) / 2;
        const double y = ny > 1 ? area[1] + (area[3] - area[1]) * j / (ny - 1) : (area[1] + area[3]) / 2;
        const bool clear = std::none_of(others.begin(), others.end(), [&](const task::Target& t) {
          double wx = 0, wy = 0;
          extents(t, wx, wy);
          // 手指沿 Y 张开到 ±36, 宽 15 (X); 放下的积木 20 mm
          return std::fabs(t.top.x - x) < wx / 2 + 7.5 + 12 && std::fabs(t.top.y - y) < wy / 2 + 36 + 3;
        });
        if (clear) grid.push_back({x, y, 0});
        else log::info("格点 (", x, ", ", y, ") 离别的积木太近, 跳过");
      }
    }

    std::ofstream csv(out);
    csv << "i,gx,gy,release_z,cx,cy,cz,mx,my,mz,wx,wy,label,visible\n";
    int n = 0;
    double sx = 0, sy = 0, sxx = 0, syy = 0;
    for (std::size_t i = 0; i < grid.size(); ++i) {
      const Position& g = grid[i];
      const double release_z = c.put(g.x, g.y, grip_z);
      seen = c.look();
      const task::Target* hit = nullptr;
      for (const auto& t : seen) {
        if (!hit || dist_xy(t.top, g) < dist_xy(hit->top, g)) hit = &t;
      }
      if (!hit || dist_xy(hit->top, g) > 25) {
        throw std::runtime_error("放在 (" + std::to_string(g.x) + ", " + std::to_string(g.y) + ") 以后看不到它了");
      }
      double wx = 0, wy = 0;
      extents(*hit, wx, wy);
      const double ex = hit->top.x - g.x, ey = hit->top.y - g.y;
      char line[256];
      std::snprintf(line, sizeof line, "%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%s,%d\n", i, g.x, g.y,
                    release_z, hit->camera.x, hit->camera.y, hit->camera.z, hit->top.x, hit->top.y, hit->top.z, wx, wy,
                    hit->label.c_str(), hit->visible ? 1 : 0);
      csv << line;
      csv.flush();
      std::printf("%2zu. 放在 (%6.1f, %6.1f)  看到 (%6.2f, %6.2f, %5.1f)  差 (%+5.2f, %+5.2f)  %s\n", i, g.x, g.y,
                  hit->top.x, hit->top.y, hit->top.z, ex, ey, hit->visible ? "" : "看不全");
      std::fflush(stdout);
      ++n, sx += ex, sy += ey, sxx += ex * ex, syy += ey * ey;
      // 夹回来: 在放下的位置夹, 深度按这次看到的顶面
      grip_z = hit->top.z + c.down * depth;
      if ((grip_z - cfg.table_z) * c.down > -1) grip_z = cfg.table_z - c.down;
      c.take(g.x, g.y, grip_z);
    }

    // ---- 放回原处 ----
    c.put(first.target.top.x, first.target.top.y, grip_z);
    control::travel(gantry, cfg.park, cfg.pick);
    if (n > 0) {
      const double mx = sx / n, my = sy / n;
      std::printf("\n%d 个点: 看到的 - 放的 平均 (%+.2f, %+.2f), 标准差 (%.2f, %.2f) mm。记录在 %s\n", n, mx, my,
                  std::sqrt(std::max(0.0, sxx / n - mx * mx)), std::sqrt(std::max(0.0, syy / n - my * my)), out.c_str());
      std::printf("拟合修正: python3 tools/handeye/fit_place.py %s\n", out.c_str());
    }
    g_gantry = nullptr;
    return 0;
  } catch (const control::GantryError& e) {
    g_gantry = nullptr;
    std::fprintf(stderr, "龙门出错: %s\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    g_gantry = nullptr;
    std::fprintf(stderr, "出错: %s\n", e.what());
    return 1;
  }
}
