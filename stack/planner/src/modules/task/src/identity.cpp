// 积木身份: 读 identity_plan.py 的结果, 按位置和高度对上识别器看到的积木

#include "vision/task/identity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include <opencv2/core/persistence.hpp>

namespace vision::task {

Identity Identity::load(const std::filesystem::path& path) {
  cv::FileStorage fs(path.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
  if (!fs.isOpened()) throw std::runtime_error("读不了积木身份 " + path.string());
  Identity id;
  for (const auto& n : fs["blocks"]) {
    IdentityBlock b;
    b.x = static_cast<double>(n["x"]);
    b.y = static_cast<double>(n["y"]);
    b.height = static_cast<double>(n["height"]);
    b.label = static_cast<std::string>(n["label"]);
    b.slot = static_cast<int>(n["slot"]);
    if (!n["why"].empty()) b.why = static_cast<std::string>(n["why"]);
    if (!n["desc"].empty()) b.desc = static_cast<std::string>(n["desc"]);
    if (!n["kind"].empty()) b.kind = static_cast<std::string>(n["kind"]);
    if (!n["z_floor"].empty()) b.z_floor = static_cast<double>(n["z_floor"]);
    for (const auto& q : n["footprint"]) b.footprint.push_back({static_cast<double>(q[0]), static_cast<double>(q[1]), 0});
    for (const auto& q : n["ridge"]) b.ridge.push_back({static_cast<double>(q[0]), static_cast<double>(q[1]), 0});
    if (n["lab"].size() == 3) {
      for (int k = 0; k < 3; ++k) b.lab[static_cast<std::size_t>(k)] = static_cast<float>(n["lab"][k]);
      b.has_lab = true;
    }
    b.x0 = b.x;
    b.y0 = b.y;
    for (auto& q : b.footprint) q.z = b.z_floor - b.height;
    for (auto& q : b.ridge) q.z = b.z_floor - b.height;
    id.blocks_.push_back(b);
  }
  for (const auto& n : fs["groups"]) {
    IdentityGroup g;
    g.label = static_cast<std::string>(n["label"]);
    g.slot = static_cast<int>(n["slot"]);
    g.count = static_cast<int>(n["count"]);
    g.unsure = static_cast<int>(n["unsure"]) != 0;
    id.groups_.push_back(g);
  }
  if (!fs["score"].empty()) id.score_ = static_cast<int>(fs["score"]);
  if (!fs["seconds"].empty()) id.seconds_ = static_cast<double>(fs["seconds"]);
  return id;
}

std::vector<Bin> Identity::bins() const {
  std::vector<Bin> out;
  for (const auto& g : groups_) {
    if (g.slot > 0) out.push_back({g.label, g.slot});
  }
  return out;
}

namespace {

/// 点到凸多边形的有符号距离 (里面是负的; 多边形顶点按顺序, 方向不限)
double polygon_distance(const std::vector<control::Position>& poly, double x, double y) {
  const std::size_t n = poly.size();
  if (n < 3) return 1e9;
  double cx = 0, cy = 0;
  for (const auto& q : poly) cx += q.x, cy += q.y;
  cx /= static_cast<double>(n), cy /= static_cast<double>(n);
  double worst = -1e9;
  for (std::size_t k = 0; k < n; ++k) {
    const auto& a = poly[k];
    const auto& b = poly[(k + 1) % n];
    double nx = b.y - a.y, ny = -(b.x - a.x);
    const double len = std::hypot(nx, ny);
    if (len < 1e-9) continue;
    nx /= len, ny /= len;
    if ((cx - a.x) * nx + (cy - a.y) * ny > 0) nx = -nx, ny = -ny;  // 朝外
    worst = std::max(worst, (x - a.x) * nx + (y - a.y) * ny);
  }
  return worst;
}

}  // namespace

int Identity::relabel(std::vector<Target>& seen, std::vector<Obstacle>* obstacles) {
  // 1. 所有 (看到的, 计划里的) 对, 在 max_xy 以内的按距离从近到远一一配上
  std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
  for (std::size_t i = 0; i < seen.size(); ++i) {
    for (std::size_t j = 0; j < blocks_.size(); ++j) {
      const auto& b = blocks_[j];
      if (b.gone) continue;
      const double d = std::hypot(seen[i].top.x - b.x, seen[i].top.y - b.y);
      if (d > max_xy) continue;
      if (seen[i].height > 0 && b.height > 0) {
        const double h_lim = b.anchored ? max_height : max_init_height;
        if (std::fabs(seen[i].height - b.height) > h_lim) continue;
      }
      pairs.emplace_back(d, i, j);
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<int> match(seen.size(), -1);
  std::vector<bool> used(blocks_.size(), false);
  int n = 0;
  for (const auto& [d, i, j] : pairs) {
    if (match[i] >= 0 || used[j]) continue;
    match[i] = static_cast<int>(j);
    used[j] = true;
    ++n;
  }
  // 2. 被推开、滑掉的: 剩下的里面, 离原处 max_track 以内、高度 (识别器量过的才比) 和颜色都一样, 而且一对一
  {
    auto fits = [&](std::size_t i, std::size_t j) {
      const auto& t = seen[i];
      const auto& b = blocks_[j];
      if (!t.visible || !b.anchored || t.height <= 0) return false;
      if (std::hypot(t.top.x - b.x, t.top.y - b.y) > max_track) return false;
      if (std::fabs(t.height - b.height) > max_height) return false;
      if (t.has_lab && b.has_lab) {
        if (std::hypot(t.lab[1] - b.lab[1], t.lab[2] - b.lab[2]) > max_ab) return false;
        if (std::fabs(t.lab[0] - b.lab[0]) > max_l) return false;
      }
      return true;
    };
    for (std::size_t i = 0; i < seen.size(); ++i) {
      if (match[i] >= 0) continue;
      int cand = -1, count = 0;
      for (std::size_t j = 0; j < blocks_.size(); ++j) {
        if (blocks_[j].gone || used[j] || !fits(i, j)) continue;
        cand = static_cast<int>(j);
        ++count;
      }
      if (count != 1) continue;
      // 这块计划里的也只有它一个解释
      int others = 0;
      for (std::size_t k = 0; k < seen.size(); ++k) {
        if (k != i && match[k] < 0 && fits(k, static_cast<std::size_t>(cand))) ++others;
      }
      if (others > 0) continue;
      match[i] = cand;
      used[static_cast<std::size_t>(cand)] = true;
      ++n;
    }
  }
  for (std::size_t i = 0; i < seen.size(); ++i) {
    if (match[i] < 0) {
      seen[i].label.clear();
      continue;
    }
    auto& b = blocks_[static_cast<std::size_t>(match[i])];
    seen[i].label = b.slot > 0 ? b.label : "不放:" + (b.why.empty() ? std::string("没有格子") : b.why);
    if (seen[i].visible) {  // 跟着识别器量的位置走; 高度第一次记下来以后就不改 (叠着、歪了的要对不上)
      b.x = seen[i].top.x;
      b.y = seen[i].top.y;
      if (!b.anchored && seen[i].height > 0) {
        b.height = seen[i].height;
        b.anchored = true;
      }
    }
  }
  // 3. 识别器漏报的: 立体所在的地方有够高的障碍点 = 还在, 按立体补一块
  if (obstacles) {
    for (std::size_t j = 0; j < blocks_.size(); ++j) {
      auto& b = blocks_[j];
      if (used[j] || b.gone || b.slot <= 0 || b.footprint.size() < 3) continue;
      const double dx = b.x - b.x0, dy = b.y - b.y0;
      std::vector<control::Position> poly = b.footprint;
      for (auto& q : poly) q.x += dx, q.y += dy;
      std::vector<double> heights;
      for (const auto& o : *obstacles) {
        if (o.height > 3 && polygon_distance(poly, o.top.x, o.top.y) <= 0) heights.push_back(o.height);
      }
      if (static_cast<int>(heights.size()) < min_points) continue;
      std::sort(heights.begin(), heights.end());
      const double top = heights[heights.size() * 95 / 100];
      if (std::fabs(top - b.height) > max_height) continue;  // 不够高: 剩下的是别的东西或者它倒了
      Target t(b.label);
      t.top = {b.x, b.y, b.z_floor - b.height};
      t.camera = {};  // 漏报补块只有龙门坐标, 严禁把龙门坐标误塞进相机坐标字段
      t.height = b.height;
      t.footprint = poly;
      for (auto q : b.ridge) t.ridge.push_back({q.x + dx, q.y + dy, q.z});
      t.lab = b.lab;
      t.has_lab = b.has_lab;
      t.shape = b.kind;
      seen.push_back(t);
      used[j] = true;
      ++n;
      // 它身上的障碍点去掉 (轮廓外 3 mm 以内的也算它的: 深度的侧面点往外偏 2~3 mm)
      obstacles->erase(std::remove_if(obstacles->begin(), obstacles->end(),
                                      [&](const Obstacle& o) { return polygon_distance(poly, o.top.x, o.top.y) <= 3; }),
                       obstacles->end());
    }
  }
  // 4. 抓走了的: 这次对上了 (或者补出来了) = 没带走; 没对上 = 真的拿走了
  for (std::size_t j = 0; j < blocks_.size(); ++j) {
    if (!blocks_[j].taken) continue;
    blocks_[j].taken = false;
    if (!used[j]) blocks_[j].gone = true;
  }
  return n;
}

bool Identity::take(const Target& t) {
  IdentityBlock* best = nullptr;
  double best_d = max_xy;
  for (auto& b : blocks_) {
    if (b.gone || b.taken || b.label != t.label) continue;
    const double d = std::hypot(t.top.x - b.x, t.top.y - b.y);
    if (d <= best_d) {
      best_d = d;
      best = &b;
    }
  }
  if (!best) return false;
  best->taken = true;
  return true;
}

int Identity::pending() const {
  return static_cast<int>(std::count_if(blocks_.begin(), blocks_.end(),
                                        [](const IdentityBlock& b) { return !b.gone && !b.taken && b.slot > 0; }));
}

std::vector<Target> IdentityEye::look() {
  last_ = inner_.look();
  obstacles_ = inner_.obstacles();
  if (identity_) identity_->relabel(last_, &obstacles_);
  return last_;
}

}  // namespace vision::task
