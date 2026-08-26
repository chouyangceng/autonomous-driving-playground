# Autonomous Driving Path Planning Playground / 自动驾驶路径规划算法实验平台

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-green)]()

七种经典路径规划算法的 Python 实现与可视化对比——覆盖了 ROS2 Nav2 和自动驾驶系统常见的核心方法。

基准工具对重复运行报告成功率、平均耗时/方差和几何路径长度；随机规划器可指定种子，并在运行后恢复调用者的 NumPy 随机状态。

Five path planning algorithms implemented in Python with visual comparison — algorithms used in ROS2 Nav2 and production autonomous driving stacks.

---

## 中文简介 / Overview

本项目是自动驾驶路径规划算法的教学实验平台，用纯Python实现了从**图搜索**、**采样规划**到**运动学约束规划**三个阶段的核心算法。每个算法都配有可视化输出、动画演示和性能基准测试，适合作为自动驾驶感知-规划-控制技术栈的学习起点和面试作品集项目。

- **图搜索**：Dijkstra（无启发式基线）和 A*（启发式引导），展示启发函数对搜索效率的加速作用
- **采样规划**：RRT（快速随机探索树）和 PRM（概率路线图），适用于高维连续空间
- **渐近优化与增量重规划**：RRT* 通过 rewiring 持续降低路径代价，D* Lite 在地图变化后修复既有搜索树
- **运动学约束**：Hybrid A* 引入自行车模型的转向约束，是 Apollo/ Autoware 的标配规划器
- **后处理**：shortcutting 路径修剪 + B-spline 平滑，将离散路径转化为可行驶的连续曲线
- **Benchmark**：一键对比所有算法的耗时、展开节点数和路径长度
- **风险基准**：同一障碍场景重复运行 7 个规划器，比较成功率、加密碰撞检查、最小净空、路径长度和转角负担

---

## Algorithms / 算法

| Algorithm | Space | Constraint | Use Case / 应用场景 |
|-----------|-------|------------|----------|
| **Dijkstra** | Discrete grid | 8-connected | Uniform-cost baseline (uniform-cost search) |
| **A\*** | Discrete grid | 8-connected | Global path planning (Nav2 Global Planner) |
| **RRT** | Continuous 2D | Omnidirectional | Sampling-based anytime planning, 高维空间 |
| **RRT\*** | Continuous 2D | Omnidirectional | Asymptotically optimal sampling + rewiring |
| **PRM** | Continuous 2D | Omnidirectional | Multi-query in static maps, 仓储AMR离线建图 |
| **Hybrid A\*** | Continuous (x,y,θ) | Bicycle model | Kinematic-constrained, 自主泊车/窄道通行 |
| **D\* Lite** | Discrete grid | Incremental repair | Dynamic obstacle updates / 动态重规划 |

---

## Quick Start / 快速开始

```bash
pip install -r requirements.txt

# Interactive visualization / 交互式可视化
python demo.py

# Single planner / 单个算法
python demo.py --planner astar

# Different scenarios / 不同场景
python demo.py --scenario maze       # 迷宫
python demo.py --scenario narrow     # 窄通道
python demo.py --scenario parking    # 停车场

# Save output images / 保存结果图片
python demo.py --save

# Benchmark all planners / 性能对比
python demo.py --bench

# Reproducible safety-efficiency study with JSON/CSV/three figures
python experiments/risk_benchmark.py --fast --seed 7 --footprint-radius 0.9

# Search animation / 搜索过程动画
python demo.py --animate astar       # A* 展开过程
python demo.py --animate rrt         # RRT 树生长过程

# Run tests / 运行测试
pytest tests/ -v
```

---

## Project Structure / 项目结构

```
├── src/
│   ├── core/
│   │   ├── base.py              # Abstract BasePlanner / 规划器抽象基类
│   │   ├── metrics.py           # Benchmark & comparison utilities
│   │   └── smoothing.py         # Shortcut + B-spline path smoothing
│   ├── planners/
│   │   ├── dijkstra.py          # Uniform-cost grid search
│   │   ├── astar.py             # A* with octile heuristic
│   │   ├── rrt.py               # RRT with goal biasing
│   │   ├── prm.py               # PRM: sample → connect → A*
│   │   ├── hybrid_astar.py      # Kinematic bicycle model + A*
│   │   ├── d_star_lite.py       # Incremental dynamic replanning
│   │   └── rrt_star.py          # Asymptotically optimal sampling planner
│   └── utils/
│       └── visualization.py     # Matplotlib plotting + animation helpers
├── tests/
│   └── test_planners.py         # pytest unit tests
├── demo.py                      # Main demo entry point
├── experiments/risk_benchmark.py # Safety–efficiency reproducible study
├── output/                      # Generated PNG/GIF output
└── requirements.txt
```

---

## Algorithm Details / 算法细节

### Dijkstra (Uniform-Cost Search)
- **搜索空间**: 2D occupancy grid
- **估价函数**: g(n)  only（无启发式，保证最优但盲目展开）
- **复杂度**: O(N log N)，展开节点数显著多于 A*
- **教学意义**: 作为 A* 的对比 baseline，直观展示启发函数的加速效果

### A* (A-Star)
- **搜索空间**: 2D occupancy grid (0=free, 1=obstacle)
- **连通性**: 8-connected with √2 diagonal cost
- **启发函数**: Octile distance (admissible & consistent for 8-connected grids)
- **复杂度**: O(N log N)，实际展开节点远少于 Dijkstra
- **安全性**: 默认拒绝从两个障碍物夹角“斜穿”的 corner-cutting，并对越界起点/终点返回无路径结果

### RRT (Rapidly-exploring Random Tree)
- **搜索空间**: Continuous (x, y)
- **步长扩展**: Fixed step-size with goal biasing (default 15%)
- **碰撞检测**: Line-segment vs circular obstacle，10-sample 插值
- **性质**: Probabilistically complete — 存在路径则必能找到

### PRM (Probabilistic Roadmap)
- **离线建图**: 均匀采样 → k-nearest neighbor 连接 → 碰撞检查
- **在线查询**: A* graph search on the roadmap
- **适用场景**: 静态环境多次查询（如仓库 AMR 车队）

### Hybrid A*
- **状态空间**: (x, y, θ) — θ 离散化为 36 bins (10°分辨率)
- **运动学模型**: Kinematic bicycle model，可配置轴距和最大转向角
- **运动基元**: 3-7 个转向角 × 自行车模型积分 = 圆弧轨迹
- **连续碰撞检查**: 每个圆弧以亚网格步长积分并保留稠密轨迹，目标连接同样加密检查
- **启发函数**: Euclidean 距离 + 角度偏差加权
- **后处理**: Shortcutting 修剪冗余节点 → B-spline 生成平滑连续路径
- **参考文献**: Dolgov et al., "Path Planning for Autonomous Vehicles in Unknown Semi-structured Environments" (2010)

---

## Scenarios / 预设场景

| Scenario | 特征 | 测试重点 |
|----------|------|----------|
| `default` | 三道障碍墙 | 基本避障能力 |
| `maze` | 迷宫走廊 | A* vs Dijkstra 展开效率对比 |
| `narrow` | 窄通道（仅2像素宽） | 运动学约束（Hybrid A* 优势明显） |
| `parking` | 停车场布局 | 多障碍复杂场景 |

---

## Why This Matters / 工程价值

These algorithms form the foundation of production autonomous driving stacks:
- **Apollo**: Uses Hybrid A* for trajectory planning in structured environments
- **Autoware / Nav2**: A* variants serve as global planners in ROS2 Navigation2
- **L4 parking systems**: Hybrid A* is the standard approach for tight-maneuver planning
- **Warehouse AMR**: PRM enables offline roadmap construction for fleet-level multi-query planning

## Safety-Efficiency Benchmark / 安全-效率基准

`experiments/risk_benchmark.py` 将网格、采样和运动学约束规划器放在同一组圆形障碍中。
网格算法使用圆形障碍的栅格化版本，连续算法使用原始圆；每次随机运行重新构建规划器，避免
PRM 复用第一次 roadmap 造成虚假的零方差。路径质量沿每条线段加密采样，检查线段中间碰撞，
并报告最坏运行净空、无碰撞率和 RMS waypoint 转角。研究默认用半径 0.9 的圆形车辆外形
对所有规划器的障碍做一致膨胀，并从车身边界计算净空；定位误差和动态障碍预测仍未纳入。

---

## License

MIT — feel free to use as a learning resource or portfolio piece.
