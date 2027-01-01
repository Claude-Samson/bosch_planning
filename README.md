# Motion Planner（车型无关、学习无关的交互式运动规划框架）

本分支（`feat/motion-planner-core`）将原 `bosch_planning`（DTPP + PLUTO + Hydra 混合工程）中可独立复用的**传统运动规划、分层轨迹树搜索、动力学前向仿真与几何安全评价**模块完整提炼、去耦并排雷，重构为纯 NumPy/SciPy/Shapely 驱动的通用规划框架。

> **历史基线保留说明**：原始 DTPP / PLUTO / Hydra 训练与实验代码完整保留在 `master` 分支（commit `b2340f3`），可随时通过 `git checkout master` 或 `git show master:<path>` 查阅。

---

## 核心特性

- **车型无关（$K$-刚体统一包络）**：通过 `VehicleEnvelope(N, T, K, 4, 2)` 与 `MotionModel` 协议统一支持单刚体乘用车/机器人（`K=1`）与牵引车-半挂车（`K=2`，含内轮差、双体包络与防折刀约束）。
- **学习无关与全层解耦**：预测器（`Predictor`）、节点评分器（`NodeScorer`）、连续轨迹优化器（`TrajectoryOptimizer`，可直接对接 MINCO / OT-MPC / iLQR）、安全评价器（`SafetyEvaluator`）与独立安全屏蔽器（`SafetyShield`）全部通过 `Protocol` 注入。
- **核心零仿真器依赖**：核心包 `motion_planner` 不依赖 `nuplan` 或 `torch`；外部仿真器转换与边界校验隔离在 `motion_planner/adapters/`。
- **硬安全门禁与软评价分离**：`HardSafetyMask`（全向 $K$-刚体物理零碰撞、可行驶区、逆行、运动学与稳定性）作为硬门禁，软代价仅在可行集内排序；独立 `SafetyShield` 覆盖全速域（移除原 8 m/s 上限）并对急刹轨迹做闭环稳定性复验。

---

## 目录结构

```text
motion_planner/
├── core/          # 统一状态向量、K-刚体包络、车型参数、状态机与 SE(2) 工具
├── env/           # 场景快照、修复版 STRtree OccupancyMap、2D ESDFMap
├── topology/      # 环路安全 DFS/Dijkstra 路由图与速度自适应 Bezier+CubicSpline 路径生成
├── prediction/    # 恒速基线、地图感知贝叶斯多模态预测器与运动学可达集不确定性管预测器
├── dynamics/      # 可插拔 MotionModel（单刚体自行车 / 铰接半挂车）、批量 LQR 与前向仿真器
├── search/        # 强制动力学过滤的速度多项式采样器、确定性 TrajTree 与概率风险感知 Beam 搜索
├── evaluation/    # K-刚体批量 SAT 碰撞检测、动态占用世界、修复版 TTC 与硬门禁/长尾风险评价器
├── optimizer/     # SANDO 风格 K-刚体 2D 时空安全走廊（精确航向区间内缩）+ 含挂车伴随反传的五次 MINCO 优化器
├── shield/        # 全速域 SafetyShield 状态机（PASS_THROUGH / SOFT_BRAKE / HARD_EBRAKE / MRM）
├── sim/           # 离线滚动闭环仿真器、4 类标准交互场景、零依赖 SVG 可视化与指标基准套件
├── adapters/      # 薄边界适配层（如 NuPlanAdapter，懒加载 nuplan）
└── pipeline.py    # 顶层依赖注入组合器 MotionPlanningPipeline
tests/             # 单元测试、原仓库缺陷回归测试与乘用车/半挂车端到端闭环测试
```

---

## 快速验证

```bash
pip install -e ".[dev]"
pytest -v tests/
# 运行离线闭环多车型/多场景基准对比表
python -m motion_planner.sim.benchmark
# 在真实 NuPlan mini 数据集上运行闭环评测（需安装 nuplan-devkit 并指定数据/地图路径）
python -m motion_planner.adapters.nuplan_runner --max-scenarios 3 --num-steps 20
```

最小调用示例（可在单刚体乘用车与铰接半挂车之间一行切换）：

```python
from motion_planner import MotionPlanningPipeline
from motion_planner.core.types import ArticulatedParams, SingleBodyParams
from motion_planner.dynamics import ArticulatedTruckModel, KinematicBicycleModel

# 乘用车 (K=1)
car_pipeline = MotionPlanningPipeline(motion_model=KinematicBicycleModel(SingleBodyParams()))

# 半挂卡车 (K=2)
truck_pipeline = MotionPlanningPipeline(motion_model=ArticulatedTruckModel(ArticulatedParams()))

# result = truck_pipeline.plan(scene_snapshot)
```
