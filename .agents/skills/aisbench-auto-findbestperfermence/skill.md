---
name: aisbench-pd-performance
description: 使用 benchmark 仓库原生 AIS-bench 执行纯 Prefill 与纯 Decode 性能测试和自动寻优。用户要求纯P、纯D、max_out_len=1、prefix cache 100%、TTFT或TPOT目标测试时使用；不用于精度评测或PD混合负载。
---

# AIS-bench 纯 P / 纯 D 性能寻优

## 1. 执行边界

- 在 `benchmark` 仓库根目录、具备 AIS-bench 运行依赖的 Linux 环境执行。
- 使用仓库原生 `ais_bench` CLI、模型配置和数据集配置。纯 P 和纯 D 均优先使用仓库内 `plugins/prefix_cache` 插件：纯 P 用唯一全长 seed + cold 模式生成精确 token 数据集，纯 D 用 warmup 模式和缓存验证。
- AIS-bench 是压测客户端，不代替用户启动模型服务。先检查服务、模型名、tokenizer、API 路径和测试授权。
- 接口与本文不一致时，以当前仓库源码、`ais_bench --help` 和 `ais-bench-prefix-cache --help` 为准，不混用其他版本参数。
- 每个试验使用独立输出目录并串行执行；上一试验完全结束后再启动下一试验。
- 先做小规模连通性测试，再开始寻优。服务配置、模型、输入长度、输出长度、请求数和统计口径在同一 CASE 内保持不变。

### 依赖安装

首次执行前确认环境联网、Python 3.10+，并在 `benchmark` 仓库根目录执行：

1. 安装 AISBench 及服务化压测依赖：

```bash
pip3 install -e ./ --use-pep517
pip3 install -r requirements/api.txt
pip3 install -r requirements/extra.txt
ais_bench --help
```

2. 安装 prefix_cache 插件（纯 P / 纯 D 正式流程都需要）：

```bash
pip3 install -e ./plugins/prefix_cache
ais-bench-prefix-cache --help
```

插件依赖包括 `ais-bench-benchmark`、`aiohttp`、`datasets>=2.12.0,<=3.6.0`、`Pillow`、`pyarrow<26.0.0`、`transformers`；如果 `run` 提示缺少服务化依赖，回到第 1 步补装 `requirements/api.txt` 和 `requirements/extra.txt`。

缺少 `ais_bench` 或 `ais-bench-prefix-cache` 命令时先安装并验证，不要跳过，也不要用 `synthetic_gen_tokenid` 作为正式回退。

## 2. 补齐 CASE 输入

至少确认以下字段；缺少目标值、请求数或搜索边界时先询问，不做无上限扫描。

首轮交互应一次性问齐必填项：`mode`（纯 P 或纯 D）、服务端点与模型名、tokenizer 路径、输入/输出长度、`N`、目标值及单位。其余字段有默认值（统计口径 P99、默认按硬上界验收、重复次数 1、纯 D 缓存目标 100%），未提供时按默认执行并在报告中声明，避免多轮往返询问。

| 字段 | 要求 |
|---|---|
| `case_id`、`mode` | `mode` 为 `pure_p` 或 `pure_d` |
| 服务配置 | 地址、端口或完整 URL、模型名、tokenizer 路径、API 类型、DP rank 数、Prefix Cache block_size |
| 输入/输出长度 | 纯 P 输出固定为 1；纯 D 输出必须大于 1 |
| `N` | 每次试验的正式请求总数，必须大于 0 |
| 并发搜索 | 初始并发、候选序列或步长、最大并发、最大试验轮数 |
| 速率搜索 | 纯 P 的最小速率步长、最大试验轮数；允许超过最大 QPS 时还需明确速率上限 |
| 目标 | 纯 P 的 TTFT 目标或纯 D 的 TPOT 目标，以及单位 |
| 统计口径 | 明确使用 P50、P90、P99 或 Average；未指定时使用 P99 并声明 |
| 容差 | 默认按硬上界验收（TTFT/TPOT ≤ 目标）；只有 CASE 明确要求“目标中心带”时才使用 ±10%，不得用容差把超过目标的点判为通过 |
| 重复次数 | 未指定时单次测量；波动明显时重测并报告中位数及离散情况 |
| 纯 D 缓存 | 目标命中率、Prefix Group、各 DP rank 覆盖要求；严格 CASE 默认 100%。按 5.1 的整 prompt 模式验收：块级 100%（4k 输入实测 token 级约 99.98%，仅剩 1 个不可缓存尾 token） |

`N` 选取须先估算单轮时长：纯 P 约 `N × 输入长度 / 实测 prefill 吞吐`；纯 D 约 `(N/K) × 输出长度 × TPOT + 预热时长`。例如输出 1k、TPOT 30ms、N=50 时单轮约 6 分钟；`N` 过大会拖慢整个并发搜索。

## 3. 原生配置和命令

### 3.1 纯 P 配置（prefix_cache 插件）

纯 P 使用 `plugins/prefix_cache` 生成精确 token 数的数据集，不再使用 `synthetic_gen_tokenid`。后者先 decode 随机 token id、再由服务端重新分词，`RequestSize` 4096 实测 4261~4351；插件生成会校验 `encode(decode(ids)) == ids`，`InputTokens` 精确等于配置值。

每个 `K` 一份 Scenario，关键配置：

| 配置 | 纯 P 要求 |
|---|---|
| `requests.count` | `N` |
| `requests.input_length` | 固定目标输入长度（如 4096） |
| `requests.output_length` | 固定 `1` |
| `prefix_cache.mode` | `cold` |
| `prefix_cache.target_hit_rate` | `0.0` |
| `prefix_cache.seed_blocks` | `input_length / block_size`（4096/128=32） |
| `prefix_cache.minimum_non_shared_length` | `input_length`（4096） |
| `aisbench.model.batch_size` | 当前并发 `K` |
| `aisbench.model.max_out_len` | `1` |
| `aisbench.model.stream` | `true` |
| `aisbench.extra_args` | `--num-warmups 0` |

- `seed_blocks` 覆盖整个输入，`shared_prefix_tokens=0`，每条请求都是唯一的全长 seed；不能沿用默认 `seed_blocks=1`，否则 3968 token 的共享前缀会在 cold 模式下命中缓存，TTFT/QPS 不再是纯 P。
- cold 模式会 reset 缓存；`shared_prefix_tokens=0` 时 inferencer 跳过逐 lane 串行，`batch_size` 才能真正形成并发（修复前平均并发会被压到 1）。
- 检查 `full.jsonl` 的 `actual_input_tokens` 和性能 CSV 的 `InputTokens` 都等于配置的 `input_length`；实测命中率必须为 0.00%。

示例 Scenario 片段：

```json
"requests": {
  "count": 200,
  "input_length": {"mode": "fixed", "value": 4096},
  "output_length": {"mode": "fixed", "value": 1}
},
"prefix_cache": {
  "mode": "cold",
  "target_hit_rate": 0.0,
  "seed_blocks": 32,
  "minimum_non_shared_length": 4096,
  "groups": {"count": 1, "assignment": {"mode": "uniform"}}
},
"aisbench": {
  "model": {"batch_size": 13, "max_out_len": 1, "stream": true},
  "extra_args": {"--num-warmups": 0}
}
```

每个 K 执行：

```bash
ais-bench-prefix-cache prepare --mode text --scenario "$SCENARIO" --overwrite
ais-bench-prefix-cache run --scenario "$SCENARIO"
```

- 每个 K 使用独立 Scenario 和输出目录，只改 `aisbench.model.batch_size`、`run.run_id` 和 `run.output_dir`。
- `ais-bench-prefix-cache run` 会 reset 缓存、取 baseline、执行正式请求并输出性能 CSV；纯 P 使用 cold 模式，不产生 warmup 请求。
- 旧 `synthetic_gen_tokenid` 命令仅作为诊断/兼容保留，不用于本 skill 的纯 P 正式结果；它无法保证输入长度。

### 3.2 原生结果读取

原生 AIS-bench 结果通常位于：

```text
<work_dir>/<timestamp>/performances/<model_abbr>/
├── <dataset_abbr>.json
├── <dataset_abbr>.csv
└── <dataset_abbr>_details.jsonl
```

插件结果位于：

```text
<run_dir>/result/<run_id>.analysis.json / .full.jsonl / .requests.jsonl / .manifest.json
<run_dir>/aisbench/<timestamp>/performances/<run_id>-vllm/<run_id>.csv|json
```

- 纯 P 检查 `full.jsonl` 的 `actual_input_tokens` 和性能 CSV 的 `InputTokens` 都等于配置的 `input_length`；`analysis.json` 的实测命中率必须为 0.00%。

- 从 JSON 的公共指标读取 `Total Requests`、`Successful Requests`、`Failed Requests` 和 `Request Throughput`。
- 实测 QPS 只取 `Request Throughput`，不得把配置的 `request_rate` 当作实测 QPS。
- 从 CSV 读取 TTFT、TPOT 和并发。筛选 `Benchmark Stage=benchmark` 及当前并发对应的行；Percentile 使用 `Performance Stage=average` 行。
- TTFT 和 TPOT 在性能 CSV 中以 ms 表示。比较前统一转换为目标单位，原始文件保留原单位。
- `_details.jsonl` 用于逐请求审计；汇总指标以 JSON/CSV 为准，不用手工均值替代选定统计口径。
- 同时保存命令、配置快照、日志、结果路径和缓存证据。缺失字段保持 `UNVERIFIED`，不填 0。

## 4. 纯 P：满足 TTFT 上界的最大并发寻优

### 阶段一：R=0 扫描并发，找 TTFT 边界

1. 每个 K 使用 3.1 的插件 Scenario；固定 `N`、输入长度和 `max_out_len=1`，设置 `aisbench.model.batch_size=K`，不启用请求速率限制（等价 `R=0`）。
2. 按 CASE 候选序列增加整数并发；未给序列时从 1 开始按 2 倍增长，但不得超过最大并发。
3. 每个有效结果记录 `K`、实测 QPS、TTFT、TPOT、E2E Latency、总请求数、失败数和结果路径。
4. 同时跟踪两件事：QPS 是否平台化（相邻 K 的 QPS 增幅 <2%），以及 TTFT 是否越过目标上界。QPS 平台化**不是**停止条件：若 TTFT 仍低于目标上界，继续增加 K，直到 TTFT 首次超过上界或达到最大并发/轮次上限。
5. 形成“低并发点 TTFT ≤ 上界、高并发点 TTFT > 上界”的区间后，对区间内未测试整数 K 做二分：
   - TTFT > 上界：更新高并发边界；
   - TTFT ≤ 上界：更新低并发边界并记录候选。
   默认选择“TTFT ≤ 上界中最大的 K”；只有 CASE 明确要求目标中心带时，才改选 TTFT 最接近目标的 K。
6. 若 K=1 时 TTFT 已超过上界，进入阶段二降速率；若达到最大并发时 TTFT 仍低于上界，报告“边界内最大 K”，不得外推。
7. 记录最终点定义：
   - `A`：最终 K 的实测 QPS（`Request Throughput`）。
   - `B`：最终并发 K。
   - `C`：该点实际完成的请求总数，本流程应等于 `N`。
8. 对最终候选至少复核一次；记录复核值及波动。

### 阶段二：只在需要时搜索请求速率

1. 仅在以下情况使用：K=1、R=0 时 TTFT 已超过上界；或 CASE 明确要求固定请求速率 R / 允许 R>A 并给出速率上限。
2. 固定阶段一选出的 K、请求数、输入长度和输出长度，只改变 R；在 `aisbench.extra_args` 中增加 `--request-rate R`，并发仍由 `aisbench.model.batch_size` 控制。
3. 首次设置 R=A（阶段一的实测 QPS），读取选定统计口径的 TTFT。
4. TTFT 高于目标上界时，将该速率记为高速率上界，下一次将速率减半，直到出现首个不超过目标上界的点。
5. 形成“低速率点不超过上界、高速率点超过上界”的区间后，对速率做二分微调；最终选择不超过上界且相对目标误差最小的点。
6. 速率变化小于最小步长、区间无可测试点或达到轮次上限时停止。
7. 若 R=0 时 TTFT 已在目标上界内，R=0 就是该 K 下的最大吞吐点，不需要阶段二；不得为了“凑目标中心”而降低速率。
8. 对最终候选至少复核一次；若波动导致结果跨出上界，报告波动，不挑选单次最好值冒充稳定结果。

## 5. 纯 D：100% 缓存条件下的 TPOT 并发寻优

### 5.1 严格缓存验证路径

优先使用 `benchmark/plugins/prefix_cache`，参考：

- `plugins/prefix_cache/README.md`
- `plugins/prefix_cache/config_examples/scenario.example.json`

每个并发试验使用独立 Scenario 和输出目录，关键配置为：

| 配置 | 要求 |
|---|---|
| `prefix_cache.mode` | `warmup` |
| `prefix_cache.target_hit_rate` | 默认 seed 模式：设为目标；100% 整 prompt 模式：可设 `1.0`，但 token 级理论上限约 99.98%，`target_reachable=false` 属预期；也可直接设为公式上限 |
| `prefix_cache.seed_blocks` / `minimum_non_shared_length` | 默认 `1` / `≥block_size×seed_blocks`（防伪共享 seed）；100% 整 prompt 模式设 `0` / `0`（无 seed、无自然后缀） |
| `prefix_cache.prefix_groups` | 固定 Prefix Group；需要各 rank 一致覆盖时配置 `replicate_per_dp` |
| `prefix_cache.reset_before_run` | 按 CASE 隔离要求设置并记录 |
| `requests.count` | 固定为 `N` |
| `requests.input_length`、`output_length` | 固定；输出长度必须大于 1；100% 整 prompt 模式用 `L = k × block_size + 1` |
| `aisbench.model.stream` | `true` |
| `aisbench.model.batch_size` | 当前整数并发 `K` |
| `aisbench.model.generation_kwargs.ignore_eos` | `true` |
| `aisbench.extra_args` | 至少设置 `--num-warmups 0`，由插件负责缓存预热 |

- 当前任务对缺省 `request_rate` 使用 0。检查生成配置及任务配置，确认没有非零值或时间戳回放；不要向 Scenario 添加未定义字段。
- 插件预热和原生 `--num-warmups` 是两套机制。正式结果使用插件预热后的测量，原生额外预热保持为 0。
- 数据行输出长度会覆盖模型兜底值，因此必须设置 `requests.output_length`，不能只修改模型参数。

依次执行：

```bash
ais-bench-prefix-cache inspect --scenario "$SCENARIO"
ais-bench-prefix-cache prepare --scenario "$SCENARIO" --mode text
ais-bench-prefix-cache validate --scenario "$SCENARIO"
ais-bench-prefix-cache run --scenario "$SCENARIO"
```

每轮均检查：

1. `inspect` 未发现路径、参数或环境错误。
2. `validate` 的预热覆盖满足所有 Prefix Group 和 DP rank 要求。
3. `theoretical_hit_rate` 不超过本 CASE 按 5.1 公式算出的可达上限；若 target 设为该上限，则应等于上限。100% 整 prompt 模式下 `target_reachable=false` 属预期（token 级上限 <1），不得据此判失败。
4. 正式运行后的实测命中率与理论值差值 ≤0.1pp；严格 CASE 要求总体及每个 Prefix Group、DP rank 都达到各自理论值（块级 100%）。
5. 命中率、请求计数和性能结果齐全。理论可达不等于实测达到，配置目标也不等于实测值。

严格 token 级 100% 受 block 粒度限制，但块级 100% 可达：

- vLLM 前缀哈希最多覆盖 `floor((L-1)/B)` 个完整块；最后一块即使刚好满块也不缓存。
- `L` 为 `B` 的整数倍时，最大命中 `(L/B-1)×B/L`（4k 实测 31/32=96.88%）。
- `L = k×B + 1` 时，k 个完整块全部命中，唯一未命中的是 1 个尾 token：命中率 `k×B/(k×B+1)`。4k+1 实测 99.98%；8193 约 99.99%；16385 约 99.994%。不要试图通过“只加 1 个 token”提高命中率（会变成 2 个尾 token，反而降到 99.95%），也不要补满尾块（最后一块会被排除，降到 96.97%）。
- 插件默认 seed 模式另有 ≥1 个 block 的唯一 seed；100% 整 prompt 模式把 `seed_blocks` 和 `minimum_non_shared_length` 都设为 0，只保留上述尾 token 限制。
- 默认 seed 模式的通用上限是 `floor((L-S)/B)×B/L`（`S = seed_blocks×B`，且 `minimum_non_shared_length ≥ S`）；无 seed 整 prompt 模式的上限是 `floor((L-1)/B)×B/L`。
- warmup 必须与正式请求使用相同的总长度（含自然尾块）。若 warmup 以整块结束，最后一个共享块不会被缓存；插件已按“warmup 使用该 group 正式请求的最大总长度”实现。

验收口径改为：实测命中率与 `theoretical_hit_rate` 差值 ≤0.1pp，且块级命中全部完整块。严格 CASE 的“100%”应理解为“100% 的完整块 + 唯一不可缓存的尾 token”，不得把 token 级 99.98% 表述为 token 级 100%。

若 CASE 坚持 token 级严格 100%，先说明 block 粒度限制并请用户确认放宽到“块级 100% / 实测≈理论”；不得静默把 ≥95% 或某个四舍五入值当作 100%。若缺少 `/metrics`、缓存重置、DP 路由或逐 rank 证据，则将缓存状态标为 `UNVERIFIED`，该试验不得作为严格纯 D 的有效候选。

### 5.2 原生 tokenid 数据的作用与限制

原生 tokenid 路径不再是纯 P/纯 D 的主路径（纯 P 用 3.1 的插件路径，纯 D 用 5.1）；仅在兼容旧数据或诊断时使用，且仍受 vLLM 最后一块规则和实际长度漂移限制：

- vLLM 前缀哈希覆盖 `floor((L-1)/B)` 个完整块。`PrefixLen=RequestSize` 且 L 恰好整块结束时，最后一个完整块不会命中（4k 实测 31/32=96.88%）；把输入改为 `k×B+1`（保留 1 个尾 token）后，所有完整块可命中，token 级约 99.98%。
- 之前观测到的“96%~97%”是累计 counter 口径：包含 1 个冷 warmup 请求和尾部非整块。按 warmup 后 baseline 差值统计，且 warmup 使用与正式请求相同的总长度（含尾 token）时，正式实测可等于理论值。
- 原生 `--num-warmups` 不保证每个 DP rank 都预热到相同前缀；`dp_size=1` 且 `PrefixLen=RequestSize` 时全同 prompt，预热天然覆盖。
- 前缀每次运行随机生成，外部预热无法命中正式请求的前缀；预热必须在同一 ais_bench 进程内完成，使用 `--num-warmups 1`（预热样本与正式样本取自同一 prompt 池），并让预热长度与正式请求一致。
- 只有在另有逐 DP 预热和服务端实测命中率证据时，才可把该数据路径用于严格纯 D 验收。
- 没有上述证据时，该路径只用于诊断或普通共享前缀测试，不输出“100% 纯 D 已通过”的结论。

### 5.3 并发搜索算法

1. 固定 `request_rate=0`、请求数、输入/输出长度、Prefix Group、缓存目标和统计口径，只改变整数并发 `K`。
2. 从初始并发开始；未给候选序列时按 2 倍增长。每轮必须先通过缓存有效性检查，再读取 TPOT。
3. 默认按硬上界：`TPOT ≤ 目标` 即通过，`TPOT > 目标` 即失败；只有 CASE 明确要求目标中心带时才使用 ±10% 带。
4. `TPOT > 上界` 时减小 K；`TPOT ≤ 上界` 时增大 K，直到形成“低并发点 ≤ 上界、高并发点 > 上界”的包围区间。
5. 对区间内未测试整数并发取中点二分：`TPOT ≤ 上界` 则更新低并发边界并记录候选，`TPOT > 上界` 则更新高并发边界。
6. 没有剩余整数点、达到最大并发或达到最大轮次时停止。若边界在初始并发或最大并发之外，报告边界结果，不外推。
7. 在所有执行成功且缓存证据完整的点中，选择满足 `TPOT ≤ 上界` 的最大 K；若 CASE 要求中心带，再在候选中选 TPOT 最接近目标者；若仍相同，选择实测 QPS 更高者。
8. 对最终并发复核 TPOT 和实际缓存命中率，两者均通过才记录为最终有效结果。

## 6. 无效结果与停止条件

出现以下任一情况，当前试验不得参与最优点选择：

- 命令失败、进程异常中断、结果文件不完整或配置快照与试验变量不符。
- 正式请求总数与 `N` 不符，或存在未解释的失败请求。
- 选定 TTFT/TPOT 统计值缺失，或单位无法确认。
- 纯 D 的理论命中率、实测命中率、Prefix Group 或 DP rank 覆盖不满足 CASE。
- 结果混入其他并发、其他试验或无法区分的预热数据。

每轮记录：`trial_id`、模式、完整命令、并发、请求速率、请求数、输入/输出长度、目标值及单位、统计口径、实测 TTFT/TPOT/QPS、执行状态、证据状态、性能有效性、缓存理论值/实测值、结果路径和无效原因。

## 7. 最终报告

分别报告，不相互替代：

- `execution_status`：命令和服务是否正常完成。
- `evidence_status`：结果文件、配置、日志和缓存证据是否完整。
- `performance_validity`：`VALID`、`INVALID` 或 `UNVERIFIED`。
- `target_status`：目标是否达到；指标缺失时为 `UNVERIFIED`。

最终输出：

1. CASE 配置、模型服务、数据集、统计口径、单位和容差。
2. 全部试验记录及被剔除结果的原因。
3. 纯 P 的 `A/B/C`（最终 K 的实测 QPS、最终并发 K、完成请求数）、TTFT、总请求数及与目标上界的对比；如使用速率搜索，另报最终 R。同时报告 `InputTokens` 是否等于配置输入长度（无 decode 漂移）以及实际缓存命中率是否为 0.00%。
4. 纯 D 的最终并发、TPOT、QPS、总请求数、理论/实测缓存命中率、实际输入 token 数、完整块数与尾 token 数、各 DP rank 证据及目标对比；注明实测命中率是否已扣除 warmup。
5. 最终结果对应的 AIS-bench JSON、CSV、配置快照、日志和插件结果路径。
6. 搜索是否触及边界、测量波动、未验证项和限制。不得将边界内最优表述为全局最优；不得将共享前缀配置表述为实测缓存命中率；不得把 token 级 99.98% 表述为 token 级 100%，也不得把块级 100% 表述为 token 级 100%。
