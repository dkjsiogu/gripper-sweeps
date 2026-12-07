#pragma once

// 内部: 线性 MPC 问题的内点法 (Mehrotra 预测-校正), 牛顿方向用 Riccati 递推算 (每步一个小矩阵, 总量 O(N)),
// 和 HPIPM / acados 的做法一样。比通用的 QP 求解器 (OSQP 的 ADMM) 在 "刚好可行 / 刚好不可行" 的问题上可靠得多,
// 迭代次数 (15~30) 基本不随问题变, 不用分解大矩阵, 时域长度 N 每次可以不一样。
//
//   min  Σ_k ½ Σ_i Qd x_ki² + ql x_ki  +  ½ Σ_i Rd u_ki² + rl u_ki        (对角权重)
//   s.t. x_{k+1} = A x_k + B u_k,  x_0 给定
//        lo <= c · x_k (或 c · u_k) <= hi                                 (每一行只涉及一步)
// 所有不等式都是 "软" 的: 违反 s 要付 rho·s 的代价 (精确罚函数: 原问题可行时解出来 s = 0)。所以任何问题都有解,
// 可不可行看最大的 s (max_violation)。

#include <array>
#include <vector>

namespace vision::motion::detail {

constexpr int kMaxNx = 6, kMaxNu = 2;

struct OcpRow {
  int stage = 0;       ///< 0..N (N = 终点, 只能是状态行; 第 0 步的状态是给定的, 不加约束)
  bool input = false;  ///< true: 约束 u_stage (stage < N); false: 约束 x_stage
  std::array<double, kMaxNx> c{};
  double lo = -1e30, hi = 1e30;  ///< 绝对值 >= 1e20 的一边不算
};

struct OcpQP {
  int nx = 0, nu = 0, N = 0;
  std::vector<double> A, B;  ///< nx×nx, nx×nu (行主序)
  std::vector<double> x0;    ///< nx
  std::vector<double> Qd, ql;  ///< (N+1)×nx
  std::vector<double> Rd, rl;  ///< N×nu, Rd 要 > 0
  std::vector<OcpRow> rows;
  double rho = 1e4;          ///< 违反约束的代价 (每 mm)
};

struct OcpResult {
  std::vector<double> x;  ///< (N+1)×nx
  std::vector<double> u;  ///< N×nu
  int iterations = 0;
  bool converged = false;
  double max_violation = 0;  ///< 最大的软约束违反量
  int worst_row = -1;        ///< 违反最多的那一行 (qp.rows 的下标)
  bool nan = false;          ///< 数值出了问题 (算出 NaN/inf)
};

/// stop_violation > 0: 只想知道可不可行 (二分用) —— 某一步的解已经满足所有约束 (违反 < stop_violation) 就停。
/// 每一步的解都精确满足动力学, 所以这时候的解本身就是一条能走的轨迹, 只是还不是最优的
OcpResult solve_ocp(const OcpQP& qp, int max_iter = 60, double tol = 1e-9, double stop_violation = 0);

}  // namespace vision::motion::detail
