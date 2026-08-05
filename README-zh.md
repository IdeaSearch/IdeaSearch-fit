# IdeaSearch-fit

## 快速开始

运行以下指令以安装 IdeaSearch-fit：

```bash
pip install IdeaSearch-fit
```

## 项目概述

`IdeaSearch-fit` 是 [`IdeaSearch`](https://github.com/IdeaSearch/IdeaSearch-framework) 框架的符号回归应用。它提供 Helper 对象 `IdeaSearchFitter`，用于配置公式生成、数值参数拟合、评价和结果报告，再通过 `bind_helper()` 绑定到 `IdeaSearcher`。

## 适用范围

使用本软件可以针对数据 `X` 和目标 `y` 生成并比较候选表达式，也可以研究语义背景或 `IdeaSearch` 搜索设置如何影响结果。软件报告数值拟合质量和表达式复杂度，但不建立物理解释、因果有效性、稳健性或外推能力。应使用留出数据和领域检验验证选定表达式。

## 配置模型

| 阶段 | 主要配置或接口 | 结果 |
| --- | --- | --- |
| 数据 | `data`、`data_path`、`result_path` | 输入数组与输出目录 |
| 语义背景 | `variable_names`、`output_name`、单位、描述、`auto_polish` | 候选生成使用的提示词背景 |
| 表达式语法 | `functions`、`constant_whitelist`、`constant_map` | 可执行表达式允许使用的符号 |
| 生成模式 | `generate_fuzzy`、`fuzzy_translator` | 直接表达式或“假说—表达式”翻译 |
| 数值评价 | `optimization_method`、`optimization_trial_num`、度量映射设置 | 拟合参数与候选分数 |
| 智能体循环 | `IdeaSearcher.bind_helper()`、模型、记忆、岛屿、迁徙和预算设置 | 迭代式候选生成与评价 |
| 结果访问 | `get_best_fit()`、`get_pareto_frontier()` | 最佳数值拟合与精度—复杂度权衡 |

比较不同搜索配置时，除非某项设置正是待研究变量，否则应固定数据、表达式语法、度量、数值优化器、模型版本和随机设置。`result_path` 保存帕累托报告及数据，绑定后的 `IdeaSearcher` 数据库保存迭代搜索产物。

## 处理流程

`IdeaSearch-fit` 分两个阶段评价候选：

1. **候选结构生成**：大语言模型接收已配置的数据摘要、变量元数据、可选领域描述和表达式语法。模型直接返回表达式；当 `generate_fuzzy=True` 时，则先返回自然语言假说，再生成表达式。
2. **参数拟合与评分**：系统解析表达式，使用 `L-BFGS-B` 或 `differential-evolution` 拟合自由参数，并将配置的度量映射为 `IdeaSearch` 分数。

只有通过解析和已启用校验的表达式才会进入报告结果。

## 核心输入与输出

> **核心输入:**
>
> - **`X`**: 输入数据（自变量，支持多维）。
> - **`y`**: 目标数据（因变量，一维）。
> - **`error`** (可选): `y` 中每个数据点的测量不确定度。提供时用于带不确定度权重的拟合度量；未提供时使用均方误差。
>
> **核心输出:**
>
> - 一个**帕累托前沿 (Pareto Frontier)**，记录保留的精度—复杂度权衡；同时可以访问当前最佳数值拟合。

## 关键特性

- **进化式符号回归**: 依托 `IdeaSearch` 的多岛屿进化框架，在广阔的数学表达式空间中探索候选公式。

- **帕累托最优前沿**: `IdeaSearch-fit` 不会止步于寻找单一的最佳拟合，而是同时优化**精度（Metric）与简洁度（Complexity）这两个相互制约的目标。它最终会生成一份帕累托前沿 (Pareto Frontier)** 报告，提供了一系列在不同复杂度与精度组合下的最优解，供用户深入分析和权衡。

- **量纲一致性检查**: 内置量纲验证模块 (`unit_validator`)，在公式进化过程中检查物理量纲。量纲一致性是有用的科学约束，但其本身并不能证明公式在物理上正确。

- **双模态公式生成**:

  - **精确生成 (Precise Generation)**: 直接生成和进化严格遵循特定计算语法的数学表达式。
  - **模糊生成 (Fuzzy Generation)**: 首先，由大语言模型提出关于数据模式的**自然语言假说**；然后，由另一个 LLM 智能体将假说**翻译**为严格的数学表达式。该两阶段模式把语义背景变成公式搜索的一项显式输入。

- **自动语义补全**: 给定基础变量名和单位后，系统可以调用 LLM 提议输入、输出和变量含义的描述。这些描述会丰富搜索提示，并构成一项可通过修改或删除来检验其影响的显式语义输入。

- **高度集成与自动化**: 作为 `IdeaSearch` 的一个高度集成的模块，用户只需初始化 `IdeaSearchFitter` 类，它就能自动配置好 `IdeaSearch` 所需的评估函数 (`evaluate_func`)、提示词 (`prologue_section`, `epilogue_section`)、变异/交叉算子 (`mutation_func`, `crossover_func`) 等全部核心组件。

## 核心 API

`IdeaSearch-fit` 包的主要交互接口是 `IdeaSearchFitter` 类，它由构造函数和几个结果获取方法组成。

- `IdeaSearchFitter(__init__)`: ⭐️ **重要**

  - **功能**: 初始化一个 `IdeaSearchFitter` 实例。这是所有配置的统一入口，涵盖了数据加载、问题定义、表达式构建、搜索策略设定等所有环节。
  - **重要性**: 使用 `IdeaSearch-fit` 的第一步，决定了整个符号回归任务的框架。

- `get_best_fit()`:

  - **功能**: 从所有已评估的公式中，返回经最优参数拟合后的数值表达式字符串。该表达式在所有公式中达到了最低的度量值（如均方误差）。
  - **重要性**: 获取单一维度的最佳拟合结果。

- `get_pareto_frontier()`:

  - **功能**: 返回一个字典，包含了构成当前帕累托前沿的所有公式及其详细信息（复杂度、度量值、拟合参数等）。
  - **重要性**: 获取一系列在精度和复杂度之间取得最优权衡的拟合结果。

## 配置参数详解

`IdeaSearchFitter` 实例的所有配置都在其 `__init__` 构造函数中完成。参数已按逻辑功能划分，以便于理解和配置。

### 1\. 任务输入与输出

- **`data`**: `Optional[Dict[str, ndarray]]`
  - 以字典形式直接传入内存中的数据。必需包含键 `"x"` (输入, 2D array) 和 `"y"` (输出, 1D array)，可选包含 `"error"` (y 的误差, 1D array)。
- **`data_path`**: `Optional[str]`
  - 从本地 `.npz` 文件加载数据，与 `data` 参数二选一。文件内应包含与 `data` 参数相同的键。
- **`result_path`**: `str`
  - 一个**已存在的文件夹路径**，用于存储拟合过程的产出，如帕累托前沿报告 (`pareto_report.txt`) 和数据 (`pareto_data.json`)。

### 2\. 问题定义与量纲

- **`variable_names`**: `Optional[List[str]]`
  - 输入变量的名称列表 (如 `["mass", "velocity"]`)。若不提供，则默认为 `["x1", "x2", ...]`.
- **`output_name`**: `Optional[str]`
  - 输出变量的名称 (如 `"energy"`)。
- **`perform_unit_validation`**: `bool` (默认: `False`)
  - **[核心开关]** 是否开启严格的物理量纲验证。
- **`variable_units`**: `Optional[List[str]]`
  - 与 `variable_names` 对应的单位列表 (如 `["kg", "m s^-1"]`)。当 `perform_unit_validation` 为 `True` 时必需。
- **`output_unit`**: `Optional[str]`
  - 输出变量的单位 (如 `"J"` 或 `"kg m^2 s^-2"`)。当 `perform_unit_validation` 为 `True` 时必需。
- **`auto_polish`**: `bool` (默认: `True`)
  - 是否调用 LLM 为搜索提示词提议变量和输出描述。
- **`auto_polisher`**: `Optional[str]`
  - 用于执行 `auto_polish` 任务的 LLM 模型名称。若为 `None`，将自动选择可用模型。
- **`input_description`**, **`variable_descriptions`**, **`output_description`**: `Optional[str]`
  - 手动指定对整个系统、输入变量、输出变量的文字描述。如果提供了这些信息，`auto_polish` 步骤将被跳过。

### 3\. 表达式构建模块

- **`functions`**: `List[str]` (默认: 包含 `sin`, `cos`, `log`, `exp` 等常用函数)
  - 允许在表达式中使用的数学函数列表。所有函数必须受 `numexpr` 库支持。
- **`constant_whitelist`**: `List[str]` (默认: `[]`)
  - 允许在表达式中使用的常数名称列表（字符串形式）。
- **`constant_map`**: `Dict[str, float]` (默认: `{"pi": np.pi}`)
  - 将常数名称映射到其浮点数值的字典。

### 4\. 搜索与进化策略

- **LLM 生成策略**
  - **`generate_fuzzy`**: `bool` (默认: `True`)
    - **[核心开关]** 是否启用“模糊生成”模式。若为 `False`，LLM 将直接生成严格的数学表达式。
  - **`fuzzy_translator`**: `Optional[str]`
    - 在“模糊生成”模式下，用于将自然语言理论翻译成数学表达式的 LLM 模型名称。
- **数值优化策略**
  - **`optimization_method`**: `Literal["L-BFGS-B", "differential-evolution"]` (默认: `"L-BFGS-B"`)
    - 指定用于求解拟设参数的数值优化算法。`L-BFGS-B` 是一种高效的局部优化算法，适用于较为平滑的目标函数。`differential-evolution` 是一种全局优化算法，对于存在多个局部最优解的复杂问题可能更具鲁棒性。
  - **`optimization_trial_num`**: `int` (默认: `100`)
    - 每次拟合时，数值优化器的尝试次数。对于 `differential-evolution`，这对应于种群大小。对于非凸或复杂问题，增加此值可以提高找到全局最优解的概率，但会增加计算时间。
- **进化算子（开发中）**
  - **`enable_mutation`**: `bool` (默认: `False`)
    - 是否启用内置的表达式**变异**功能。
  - **`enable_crossover`**: `bool` (默认: `False`)
    - 是否启用内置的表达式**交叉**功能。

### 5\. 评分映射

- **`baseline_metric_value`**: `Optional[float]`
  - 定义一个“基准”度量值（如 MSE），该值将被映射为 `IdeaSearch` 的分数 `20.0`。若为 `None`，将使用朴素线性拟合的结果作为基准。
- **`good_metric_value`**: `Optional[float]`
  - 定义一个“良好”度量值，该值将被映射为 `IdeaSearch` 的分数 `80.0`。
- **`metric_mapping`**: `Literal["linear", "logarithm"]` (默认: `"linear"`)
  - 度量值到分数的映射方式。对数 (`logarithm`) 映射更适用于度量值数量级变化剧烈的情况。

### 6\. 杂项

- **`seed`**: `Optional[int]`
  - 拟合器本地随机数生成器的种子。重复完整运行还需要固定模型版本、API 设置和 `IdeaSearch` 配置。

## 工作流程

以下是一个完整的工作流程示例（[https://github.com/IdeaSearch/IdeaSearch-fit-test](https://github.com/IdeaSearch/IdeaSearch-fit-test)），展示了如何使用 `IdeaSearch-fit` 和 `IdeaSearch` 解决一个符号回归问题。

```python
# pip install IdeaSearch-fit
import numpy as np
from IdeaSearch import IdeaSearcher
from IdeaSearch_fit import IdeaSearchFitter


def build_data():
    """
    构建用于拟合的模拟数据。
    真实公式: x = 1.2*A + A*exp(-0.7*gamma*t) - A*exp(-0.5*gamma*t)*cos(3*omega*t)
    """
    n_samples = 1000
    rng = np.random.default_rng(seed=42)

    # 定义自变量的取值范围
    A_range = (1.0, 10.0)
    gamma_range = (0.1, 1.0)
    omega_range = (1.0, 5.0)
    t_range = (0.0, 10.0)

    # 在范围内随机采样
    A_samples = rng.uniform(A_range[0], A_range[1], n_samples)
    gamma_samples = rng.uniform(gamma_range[0], gamma_range[1], n_samples)
    omega_samples = rng.uniform(omega_range[0], omega_range[1], n_samples)
    t_samples = rng.uniform(t_range[0], t_range[1], n_samples)

    # 将自变量组合成 Fitter 需要的格式 (n_samples, n_features)
    x_data = np.stack([A_samples, gamma_samples, omega_samples, t_samples], axis=1)

    # 根据真实公式计算 y 值，并加入噪声
    y_true = (1.2 * A_samples +
              A_samples * np.exp(-0.7 * gamma_samples * t_samples) -
              A_samples * np.exp(-0.5 * gamma_samples * t_samples) * np.cos(3 * omega_samples * t_samples))
    error_data = 0.01 + 0.02 * np.abs(y_true)
    y_data = y_true + rng.normal(0, error_data)

    # 注意：本示例未将 error_data 传给 Fitter，因此将使用 MSE 作为度量
    return {
        "x": x_data,
        "y": y_data,
    }


def main():
    # 1. 准备数据
    data = build_data()

    # 2. 初始化 IdeaSearchFitter
    fitter = IdeaSearchFitter(
        result_path = "fit_results", # 确保此文件夹已创建
        data = data,
        variable_names = ["A", "gamma", "omega", "t"],
        variable_units = ["m", "s^-1", "s^-1", "s"],
        output_name = "x",
        output_unit = "m",
        constant_whitelist = ["1", "2", "pi"],
        constant_map = {"1": 1, "2": 2, "pi": np.pi},
        auto_polish = True,
        generate_fuzzy = True,
        perform_unit_validation = True,
        optimization_method = "L-BFGS-B",
        optimization_trial_num = 5,
    )

    # 3. 初始化 IdeaSearcher
    ideasearcher = IdeaSearcher()

    # 4. 基础配置
    ideasearcher.set_program_name("IdeaSearch Fitter Test")
    ideasearcher.set_database_path("database") # 确保此文件夹已创建
    ideasearcher.set_api_keys_path("api_keys.json")
    ideasearcher.set_models(["gemini-2.5-pro"]) # 使用您期望的模型

    ideasearcher.set_record_prompt_in_diary(True) # 可选配置：在日志中记录提示词

    # 5. 绑定 Fitter！ (最关键的一步)
    ideasearcher.bind_helper(fitter)

    # 6. 定义并执行进化循环
    island_num = 3
    cycle_num = 3
    unit_interaction_num = 20

    for _ in range(island_num):
        ideasearcher.add_island()

    for cycle in range(cycle_num):
        print(f"---[ 周期 {cycle + 1}/{cycle_num} ]---")
        if cycle != 0: ideasearcher.repopulate_islands()
        ideasearcher.run(unit_interaction_num)
        print("完成。")

    # 7. 获取并展示结果
    print("\n---[ 搜索完成 ]---")
    print(f"最佳拟合公式: {fitter.get_best_fit()}")

    print("\n帕累托前沿上的最优解集:")
    pareto_frontier = fitter.get_pareto_frontier()
    if not pareto_frontier:
        print("  - 未在帕累托前沿上找到解。")
    else:
        for complexity, info in sorted(pareto_frontier.items()):
            metric_key = "reduced chi squared" if "reduced chi squared" in info else "mean square error"
            metric_value = info.get(metric_key, float('nan'))
            print(f"  - 复杂度: {complexity}, 误差: {metric_value:.4g}, 公式: {info.get('ansatz', 'N/A')}")


if __name__ == "__main__":
    # 在运行前，请确保已创建 `./fit_results` 和 `./database` 文件夹
    # 并已正确配置 `api_keys.json` 文件
    main()
```
