#include "ocp_ipm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace vision::motion::detail {
namespace {

/// 一条单边约束: g = sign × (c·z - bound) >= -s (软), s >= 0。sign = +1 下界, -1 上界
struct Side {
  int row;
  double sign;
  double bound;
};

}  // namespace

// 记号 (每条单边约束 j):
//   g + s - t = 0,  t >= 0 (松弛),  s >= 0 (违反量, 代价 rho·s)
//   乘子 lam (对 g + s - t = 0), eta (对 s >= 0);  KKT: ∇f - Σ ∇g lam = 0,  rho - lam - eta = 0,  t·lam = s·eta = mu
// 牛顿方向消掉 t, s, lam, eta 以后只剩 z (= 状态 + 输入) 的二次问题, 动力学是等式 -> Riccati 递推:
//   H~ = diag(Q, R) + Σ W ∇g ∇gᵀ,  g~ = ∇f - Σ ∇g (lam + W ψ)
//   W = 1 / (s/eta + t/lam),  ψ = -r1 + r4/eta + s·r2/eta - r3/lam
// 预测和校正只有 ψ (右边) 不一样, 矩阵分解 (K, Huu⁻¹) 每次迭代只做一次。
namespace {

// 维数是编译期常量 (XY: 6/2, Z、roll: 3/1), 小矩阵的循环能展开
template <int NX, int NU>
OcpResult solve_impl(const OcpQP& qp, int max_iter, double tol, double stop_violation) {
  constexpr int nx = NX, nu = NU;
  const int N = qp.N;
  const double rho = qp.rho;
  OcpResult res;
  res.x.assign(static_cast<std::size_t>(N + 1) * nx, 0.0);
  res.u.assign(static_cast<std::size_t>(N) * nu, 0.0);
  double* X = res.x.data();
  double* U = res.u.data();
  const double* A = qp.A.data();
  const double* B = qp.B.data();

  auto step_dyn = [&](const double* x, const double* u, double* xn) {
    for (int i = 0; i < nx; ++i) {
      double v = 0;
      for (int j = 0; j < nx; ++j) v += A[i * nx + j] * x[j];
      for (int j = 0; j < nu; ++j) v += B[i * nu + j] * u[j];
      xn[i] = v;
    }
  };
  // 初始: u = 0, x 按动力学推出来。之后每一步的修正都满足 (线性的) 动力学, 所以 x 和 u 一直一致
  for (int i = 0; i < nx; ++i) X[i] = qp.x0[i];
  for (int k = 0; k < N; ++k) step_dyn(X + k * nx, U + k * nu, X + (k + 1) * nx);

  // 单边约束, 按步分组
  std::vector<Side> sides;
  for (int r = 0; r < static_cast<int>(qp.rows.size()); ++r) {
    const OcpRow& row = qp.rows[r];
    if (row.stage > N || (row.input && row.stage >= N) || (!row.input && row.stage == 0)) continue;
    if (row.lo > -1e20) sides.push_back({r, 1.0, row.lo});
    if (row.hi < 1e20) sides.push_back({r, -1.0, row.hi});
  }
  const int m = static_cast<int>(sides.size());
  std::vector<std::vector<int>> xs(N + 1), us(std::max(N, 1));
  for (int j = 0; j < m; ++j) {
    const OcpRow& row = qp.rows[sides[j].row];
    (row.input ? us : xs)[row.stage].push_back(j);
  }
  auto row_dot = [&](const OcpRow& row, const double* z) {
    const int n = row.input ? nu : nx;
    double v = 0;
    for (int i = 0; i < n; ++i) v += row.c[i] * z[i];
    return v;
  };
  // sign × c·z (不减 bound)
  auto cz = [&](int j, const double* Xz, const double* Uz) {
    const OcpRow& row = qp.rows[sides[j].row];
    return sides[j].sign * row_dot(row, row.input ? Uz + row.stage * nu : Xz + row.stage * nx);
  };
  auto g_of = [&](int j) { return cz(j, X, U) - sides[j].sign * sides[j].bound; };

  std::vector<double> g(m), t(m), s(m), lam(m), eta(m), r1(m), r2(m), r3(m), r4(m), W(m), psi(m);
  std::vector<double> dt(m), ds(m), dlam(m), deta(m);
  for (int j = 0; j < m; ++j) {
    g[j] = g_of(j);
    s[j] = std::max(0.0, -g[j]) + 1.0;
    t[j] = g[j] + s[j];
    lam[j] = eta[j] = rho / 2;  // r2 = rho - lam - eta = 0 一开始就满足 (之后也一直满足)
  }

  // 每一步的分解结果
  std::vector<double> Ks(static_cast<std::size_t>(N) * nu * nx), Hinvs(static_cast<std::size_t>(N) * nu * nu);
  std::vector<double> kff(static_cast<std::size_t>(N) * nu);
  std::vector<double> dx(static_cast<std::size_t>(N + 1) * nx), du(static_cast<std::size_t>(N) * nu);
  std::array<double, nx * nx> Hx{}, P{}, PA{}, Hxx{};
  std::array<double, nx * nu> PB{}, Hux{};
  std::array<double, nu * nu> Hu{}, Huu{};
  std::array<double, nx> gx{}, p{}, gxk{};
  std::array<double, nu> gu{}, guk{};

  // 分解: 按当前的 W 做 Riccati 反向, 存每一步的 K、Huu⁻¹
  auto factor = [&]() {
    auto stage_H = [&](int k, bool input, auto& H) {
      const int n = input ? nu : nx;
      std::fill(H.begin(), H.end(), 0.0);
      for (int i = 0; i < n; ++i) H[i * n + i] = input ? qp.Rd[k * nu + i] : qp.Qd[k * nx + i];
      for (int j : (input ? us : xs)[k]) {
        const OcpRow& row = qp.rows[sides[j].row];
        for (int a = 0; a < n; ++a) {
          if (row.c[a] == 0) continue;
          for (int b = 0; b < n; ++b) H[a * n + b] += W[j] * row.c[a] * row.c[b];
        }
      }
    };
    stage_H(N, false, P);
    for (int k = N - 1; k >= 0; --k) {
      for (int a = 0; a < nx; ++a) {
        for (int b = 0; b < nx; ++b) {
          double v = 0;
          for (int c = 0; c < nx; ++c) v += P[a * nx + c] * A[c * nx + b];
          PA[a * nx + b] = v;
        }
        for (int b = 0; b < nu; ++b) {
          double v = 0;
          for (int c = 0; c < nx; ++c) v += P[a * nx + c] * B[c * nu + b];
          PB[a * nu + b] = v;
        }
      }
      stage_H(k, true, Hu);
      double* Hinv = &Hinvs[static_cast<std::size_t>(k) * nu * nu];
      double* K = &Ks[static_cast<std::size_t>(k) * nu * nx];
      for (int a = 0; a < nu; ++a) {
        for (int b = 0; b < nx; ++b) {
          double v = 0;
          for (int c = 0; c < nx; ++c) v += B[c * nu + a] * PA[c * nx + b];
          Hux[a * nx + b] = v;
        }
        for (int b = 0; b < nu; ++b) {
          double v = Hu[a * nu + b];
          for (int c = 0; c < nx; ++c) v += B[c * nu + a] * PB[c * nu + b];
          Huu[a * nu + b] = v;
        }
      }
      if (nu == 1) {
        Hinv[0] = 1.0 / Huu[0];
      } else {
        const double det = Huu[0] * Huu[3] - Huu[1] * Huu[2];
        Hinv[0] = Huu[3] / det, Hinv[1] = -Huu[1] / det, Hinv[2] = -Huu[2] / det, Hinv[3] = Huu[0] / det;
      }
      for (int a = 0; a < nu; ++a)
        for (int b = 0; b < nx; ++b) {
          double v = 0;
          for (int c = 0; c < nu; ++c) v -= Hinv[a * nu + c] * Hux[c * nx + b];
          K[a * nx + b] = v;
        }
      if (k == 0) break;
      // P = H~x + AᵀPA + Huxᵀ K
      stage_H(k, false, Hx);
      for (int a = 0; a < nx; ++a)
        for (int b = 0; b < nx; ++b) {
          double v = Hx[a * nx + b];
          for (int c = 0; c < nx; ++c) v += A[c * nx + a] * PA[c * nx + b];
          for (int c = 0; c < nu; ++c) v += Hux[c * nx + a] * K[c * nx + b];
          Hxx[a * nx + b] = v;
        }
      for (int a = 0; a < nx; ++a)  // 对称化
        for (int b = 0; b < nx; ++b) P[a * nx + b] = 0.5 * (Hxx[a * nx + b] + Hxx[b * nx + a]);
    }
  };

  // 给定 r3, r4: 右边 -> 方向 (dx, du) 和每条约束的 dt, ds, dlam, deta
  auto solve = [&]() {
    for (int j = 0; j < m; ++j) psi[j] = -r1[j] + r4[j] / eta[j] + s[j] * r2[j] / eta[j] - r3[j] / lam[j];
    auto stage_g = [&](int k, bool input, auto& gv) {
      const int n = input ? nu : nx;
      for (int i = 0; i < n; ++i)
        gv[i] = input ? qp.Rd[k * nu + i] * U[k * nu + i] + qp.rl[k * nu + i]
                      : qp.Qd[k * nx + i] * X[k * nx + i] + qp.ql[k * nx + i];
      for (int j : (input ? us : xs)[k]) {
        const OcpRow& row = qp.rows[sides[j].row];
        const double w = sides[j].sign * (lam[j] + W[j] * psi[j]);
        for (int a = 0; a < n; ++a) gv[a] -= row.c[a] * w;
      }
    };
    // 反向: p = 值函数的一次项。kff = -Huu⁻¹ (gu + Bᵀp),  p <- gx + Aᵀp + Kᵀ (gu + Bᵀp)
    stage_g(N, false, p);
    for (int k = N - 1; k >= 0; --k) {
      stage_g(k, true, gu);
      for (int a = 0; a < nu; ++a) {
        double v = gu[a];
        for (int c = 0; c < nx; ++c) v += B[c * nu + a] * p[c];
        guk[a] = v;
      }
      const double* Hinv = &Hinvs[static_cast<std::size_t>(k) * nu * nu];
      const double* K = &Ks[static_cast<std::size_t>(k) * nu * nx];
      for (int a = 0; a < nu; ++a) {
        double v = 0;
        for (int c = 0; c < nu; ++c) v -= Hinv[a * nu + c] * guk[c];
        kff[k * nu + a] = v;
      }
      if (k == 0) break;
      stage_g(k, false, gx);
      for (int a = 0; a < nx; ++a) {
        double v = gx[a];
        for (int c = 0; c < nx; ++c) v += A[c * nx + a] * p[c];
        for (int c = 0; c < nu; ++c) v += K[c * nx + a] * guk[c];
        gxk[a] = v;
      }
      p.swap(gxk);
    }
    // 正向
    for (int i = 0; i < nx; ++i) dx[i] = 0;
    for (int k = 0; k < N; ++k) {
      const double* K = &Ks[static_cast<std::size_t>(k) * nu * nx];
      for (int a = 0; a < nu; ++a) {
        double v = kff[k * nu + a];
        for (int b = 0; b < nx; ++b) v += K[a * nx + b] * dx[k * nx + b];
        du[k * nu + a] = v;
      }
      step_dyn(&dx[k * nx], &du[k * nu], &dx[(k + 1) * nx]);
    }
    for (int j = 0; j < m; ++j) {
      const double dg = cz(j, dx.data(), du.data());
      dlam[j] = W[j] * (psi[j] - dg);
      dt[j] = (-r3[j] - t[j] * dlam[j]) / lam[j];
      deta[j] = r2[j] - dlam[j];
      ds[j] = (-r4[j] - s[j] * deta[j]) / eta[j];
    }
  };
  auto max_step = [&]() {
    double a = 1.0;
    for (int j = 0; j < m; ++j) {
      if (dt[j] < 0) a = std::min(a, -t[j] / dt[j]);
      if (ds[j] < 0) a = std::min(a, -s[j] / ds[j]);
      if (dlam[j] < 0) a = std::min(a, -lam[j] / dlam[j]);
      if (deta[j] < 0) a = std::min(a, -eta[j] / deta[j]);
    }
    return a;
  };

  double shrink = 1;  // 初始残差缩小到了几分之几
  for (int it = 0; it < max_iter; ++it) {
    res.iterations = it + 1;
    double mu = 0, res1 = 0, res2 = 0, viol = 0;
    for (int j = 0; j < m; ++j) {
      g[j] = g_of(j);
      viol = std::max(viol, -g[j]);
      r1[j] = g[j] + s[j] - t[j];
      r2[j] = rho - lam[j] - eta[j];
      mu += t[j] * lam[j] + s[j] * eta[j];
      res1 = std::max(res1, std::abs(r1[j]));
      res2 = std::max(res2, std::abs(r2[j]));
    }
    mu = m > 0 ? mu / (2 * m) : 0;
    if (!std::isfinite(mu) || !std::isfinite(viol)) {  // 数值坏了 (不应该发生): 当作失败
      res.converged = false;
      res.max_violation = std::numeric_limits<double>::infinity();
      res.nan = true;
      return res;
    }
    if (stop_violation > 0 && viol < stop_violation) {
      res.converged = true;
      break;
    }
    // 线性部分的残差 (动力学消掉以后的梯度、r1、r2) 每一步都按 (1 - 步长) 缩小: 累计的缩小倍数也要够小才算收敛
    if (it > 0 && mu < tol && res1 < 1e-9 && res2 < 1e-9 * rho && shrink < 1e-9) {
      res.converged = true;
      break;
    }
    // 两边都很紧的约束 (例如等式拆成的两条) W 会非常大: 封顶, 免得 Riccati 里大数相减出 NaN
    for (int j = 0; j < m; ++j) W[j] = 1.0 / std::max(s[j] / eta[j] + t[j] / lam[j], 1e-12);
    factor();
    if (m == 0) {  // 没有约束: 一步牛顿就是精确解
      solve();
      for (std::size_t i = 0; i < res.u.size(); ++i) U[i] += du[i];
      for (std::size_t i = 0; i < res.x.size(); ++i) X[i] += dx[i];
      res.converged = true;
      break;
    }
    // 预测 (仿射方向)
    for (int j = 0; j < m; ++j) r3[j] = t[j] * lam[j], r4[j] = s[j] * eta[j];
    solve();
    const double a_aff = max_step();
    double mu_aff = 0;
    for (int j = 0; j < m; ++j)
      mu_aff += (t[j] + a_aff * dt[j]) * (lam[j] + a_aff * dlam[j]) + (s[j] + a_aff * ds[j]) * (eta[j] + a_aff * deta[j]);
    mu_aff /= 2 * m;
    const double sigma = std::min(1.0, std::pow(mu_aff / mu, 3));
    // 校正 (同一个分解)
    for (int j = 0; j < m; ++j) {
      r3[j] = t[j] * lam[j] + dt[j] * dlam[j] - sigma * mu;
      r4[j] = s[j] * eta[j] + ds[j] * deta[j] - sigma * mu;
    }
    solve();
    const double a = std::min(1.0, 0.995 * max_step());
    shrink *= 1 - a;
    for (std::size_t i = 0; i < res.u.size(); ++i) U[i] += a * du[i];
    for (std::size_t i = 0; i < res.x.size(); ++i) X[i] += a * dx[i];
    for (int j = 0; j < m; ++j) {
      t[j] += a * dt[j];
      s[j] += a * ds[j];
      lam[j] += a * dlam[j];
      eta[j] += a * deta[j];
    }
  }
  res.max_violation = 0;
  for (int j = 0; j < m; ++j)
    if (-g_of(j) > res.max_violation) res.max_violation = -g_of(j), res.worst_row = sides[j].row;
  return res;
}

}  // namespace

OcpResult solve_ocp(const OcpQP& qp, int max_iter, double tol, double stop_violation) {
  if (qp.nx == 6 && qp.nu == 2) return solve_impl<6, 2>(qp, max_iter, tol, stop_violation);
  if (qp.nx == 3 && qp.nu == 1) return solve_impl<3, 1>(qp, max_iter, tol, stop_violation);
  if (qp.nx == 3 && qp.nu == 2) return solve_impl<3, 2>(qp, max_iter, tol, stop_violation);
  if (qp.nx == 6 && qp.nu == 1) return solve_impl<6, 1>(qp, max_iter, tol, stop_violation);
  return {};  // 别的维数没用到
}

}  // namespace vision::motion::detail
