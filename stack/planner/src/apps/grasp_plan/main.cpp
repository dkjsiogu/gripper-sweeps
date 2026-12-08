// grasp_plan: 夹爪抓取规划, 不碰下位机和相机。读 tools/identity_plan.py 认好的 plan.json (每块拟合出的立体:
// 底面轮廓、顶上的棱、顶高、夹多深), 用 task::plan (手指外形、墙、邻块、roll、少张开、拖出墙角那一套) 决定
// 能抓哪些、按什么顺序、转到几度、张开多宽、下到哪, 结果 JSON 写到标准输出, tools/grab_run.py 照着执行。
//
//   grasp_plan -C config PLAN.json [--skip X,Y ...]     --skip: 这个位置的积木 (夹了两次没带走) 这次不抓
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/persistence.hpp>

#include "vision/control/config.hpp"
#include "vision/task/sorter.hpp"

namespace {

using namespace vision;

cv::FileStorage open_yaml(const std::filesystem::path& p) {
  cv::FileStorage fs(p.string(), cv::FileStorage::READ);
  if (!fs.isOpened()) throw std::runtime_error("读不了 " + p.string());
  return fs;
}

std::string quoted(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (static_cast<unsigned char>(c) < 0x20) {
      out += ' ';
      continue;
    }
    out += c;
  }
  return out + "\"";
}

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3f", v);
  return buf;
}

std::string xyz(const control::Position& p) { return "[" + num(p.x) + ", " + num(p.y) + ", " + num(p.z) + "]"; }

std::string path_json(const std::vector<std::pair<double, double>>& path) {
  std::string out = "[";
  for (std::size_t i = 0; i < path.size(); ++i) {
    out += std::string(i ? ", " : "") + "[" + num(path[i].first) + ", " + num(path[i].second) + "]";
  }
  return out + "]";
}

struct Block {
  task::Target target;
  int slot = 0;
};

/// plan.json 里的一块 -> 规划器的目标。不能放的 (没分到格子、说不准、挡住) 类别名前面写 "不放:" (bins 里没有它)
Block read_block(const cv::FileNode& n) {
  Block b;
  const double x = static_cast<double>(n["x"]), y = static_cast<double>(n["y"]);
  const double height = static_cast<double>(n["height"]), z_floor = static_cast<double>(n["z_floor"]);
  const std::string label = n["label"].empty() ? std::string() : static_cast<std::string>(n["label"]);
  const std::string why = n["why"].empty() ? std::string() : static_cast<std::string>(n["why"]);
  b.slot = n["slot"].empty() ? 0 : static_cast<int>(n["slot"]);
  auto& t = b.target;
  t.label = b.slot > 0 && why.empty() ? label : "不放:" + (why.empty() ? std::string("没有格子") : why);
  t.top = {x, y, z_floor - height};
  t.height = height;
  for (const auto& q : n["footprint"]) t.footprint.push_back({static_cast<double>(q[0]), static_cast<double>(q[1]), t.top.z});
  for (const auto& q : n["ridge"]) t.ridge.push_back({static_cast<double>(q[0]), static_cast<double>(q[1]), t.top.z});
  if (n["lab"].size() == 3) {
    for (int k = 0; k < 3; ++k) t.lab[static_cast<std::size_t>(k)] = static_cast<float>(n["lab"][k]);
    t.has_lab = true;
  }
  if (!n["kind"].empty()) t.shape = static_cast<std::string>(n["kind"]);
  if (!n["grip_depth"].empty()) t.grip_depth = static_cast<double>(n["grip_depth"]);
  if (!n["grip_depth_min"].empty()) t.grip_depth_min = static_cast<double>(n["grip_depth_min"]);
  if (!n["visible"].empty()) t.visible = static_cast<int>(n["visible"]) != 0;
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path dir = "config", plan_path;
  std::vector<std::pair<double, double>> skips;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-C" && i + 1 < argc) {
      dir = argv[++i];
    } else if (a == "--skip" && i + 1 < argc) {
      double x = 0, y = 0;
      if (std::sscanf(argv[++i], "%lf,%lf", &x, &y) != 2) {
        std::cerr << "--skip 写成 X,Y\n";
        return 2;
      }
      skips.push_back({x, y});
    } else if (!a.empty() && a[0] != '-' && plan_path.empty()) {
      plan_path = a;
    } else {
      std::cerr << "用法: " << argv[0] << " -C 配置目录 PLAN.json [--skip X,Y ...]\n";
      return 2;
    }
  }
  if (plan_path.empty()) {
    std::cerr << "要给 plan.json\n";
    return 2;
  }
  try {
    const auto picker_fs = open_yaml(dir / "picker.yaml");
    const auto gantry_fs = open_yaml(dir / "gantry.yaml");
    const auto gantry_cfg = control::GantryConfig::from_yaml(gantry_fs["gantry"], gantry_fs["pick"]);
    auto cfg = task::SorterConfig::from_yaml(picker_fs["task"], picker_fs["bins"], gantry_cfg.options.box_slots);
    cfg.pick = gantry_cfg.pick;
    cfg.travel = gantry_cfg.options.travel;

    cv::FileStorage fs(plan_path.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fs.isOpened()) throw std::runtime_error("读不了 " + plan_path.string());
    std::vector<task::Target> seen;
    for (const auto& n : fs["blocks"]) seen.push_back(read_block(n).target);
    for (const auto& [sx, sy] : skips) {
      for (auto& t : seen) {
        if (std::hypot(t.top.x - sx, t.top.y - sy) <= 12) t.label = "不放:夹了两次没带走";
      }
    }
    std::vector<task::Bin> bins;
    for (const auto& g : fs["groups"]) {
      const int slot = static_cast<int>(g["slot"]);
      if (slot > 0) bins.push_back({static_cast<std::string>(g["label"]), slot});
    }
    const task::Plan p = task::plan(cfg, seen, task::Bins(bins, gantry_cfg.options.box_slots));

    auto index_of = [&](const task::Target& t) {
      int fallback = -1;
      for (std::size_t i = 0; i < seen.size(); ++i) {
        if (std::hypot(seen[i].top.x - t.top.x, seen[i].top.y - t.top.y) < 0.01 && seen[i].label == t.label) {
          if (std::fabs(seen[i].top.z - t.top.z) < 0.01) return static_cast<int>(i);
          if (fallback < 0) fallback = static_cast<int>(i);
        }
      }
      return fallback;
    };

    std::string out = "{\n";
    out += "\"travel_z\": " + num(cfg.pick.travel_z) + ", \"travel\": " + xyz(cfg.travel) + ",\n";
    out += "\"drop\": " + xyz(cfg.drop) + ", \"park\": " + xyz(cfg.park) + ", \"default_roll\": " +
           num(cfg.gripper.use_roll ? cfg.gripper.default_roll : -1) + ",\n\"steps\": [";
    for (std::size_t k = 0; k < p.steps.size(); ++k) {
      const auto& s = p.steps[k];
      // 和 sorter.cpp 的 pad_shift 一样: roll 偏心补偿 + 夹爪中点偏开积木中心
      const auto [rx, ry] = cfg.gripper.roll_shift(s.roll);
      const double cmd_x = std::clamp(s.target.top.x - (rx - s.aim_x), 0.0, cfg.travel.x);
      const double cmd_y = std::clamp(s.target.top.y - (ry - s.aim_y), 0.0, cfg.travel.y);
      const double grip_z = std::clamp(s.grip_z, 0.0, cfg.travel.z);
      out += std::string(k ? "," : "") + "\n {\"block\": " + std::to_string(index_of(s.target)) +
             ", \"label\": " + quoted(s.target.label) + ", \"slot\": " + std::to_string(s.bin.slot) +
             ", \"x\": " + num(s.target.top.x) + ", \"y\": " + num(s.target.top.y) + ", \"cmd_x\": " + num(cmd_x) +
             ", \"cmd_y\": " + num(cmd_y) + ", \"grip_z\": " + num(grip_z) + ", \"roll\": " + num(s.roll) +
             ", \"open_pulse\": " + num(s.open_pulse) + ", \"open_gap\": " + num(s.open_gap) +
             ", \"regrasp\": " + (s.regrasp ? "true" : "false") + ", \"slide\": [" + num(s.slide_x) + ", " +
             num(s.slide_y) + "], \"drag\": [" + num(s.drag_x) + ", " +
             num(s.drag_y) + "], \"crowded\": " + (s.crowded ? "true" : "false") + ", \"push\": [" + num(s.push_x) +
             ", " + num(s.push_y) + "], \"approach\": " + path_json(s.approach) + ", \"route\": " + path_json(s.route) + "}";
    }
    out += "\n],\n\"skipped\": [";
    for (std::size_t k = 0; k < p.skipped.size(); ++k) {
      out += std::string(k ? "," : "") + "\n {\"block\": " + std::to_string(index_of(p.skipped[k].target)) +
             ", \"reason\": " + quoted(p.skipped[k].reason) + "}";
    }
    out += "\n]\n}\n";
    std::fputs(out.c_str(), stdout);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "grasp_plan: " << e.what() << "\n";
    return 1;
  }
}
