# my_ai_town 里可接入 JEV 0.1B 决策头的位置（观察记录）

> 日期：2026-12-27 · 对应需求：「注意观察是否有些可以用我们自己练 JEV 头的方式使用 0.1B 模型」
> 结论先说：**有，而且不少**。最合适的是「有限标签的分类/路由」类决策（交谈操作类型、下一步工具、续办/新建、信息完整性、情绪、玩法表态、模型分流）；自由文本仍由生成模型负责。落地前要先解决一个硬约束：JEV 输入只有 512 token，不能直接喂 my_ai_town 的完整题面，必须为每个头设计短题面。

## 一、JEV 是什么（本机可复用的资产）

- **主干**：RWKV-7 0.1B（G1d/G1N）的 mean-pooled hidden，768 维，最多 512 token（`max_tokens=512`）。
- **头**：对 hidden 的纯线性分类器：`logits = weight · hidden + bias`，`softmax` 出概率；头 JSON 里带 `mean/scale/weight/bias/labels`（标准化已折进权重）。
- **训练方法**：`C:\work\ai00-x-dev\client\scripts\jev\train_route_heads.py` 的 `fit()`——特征标准化（mean/scale）、类权重、LBFGS（max_iter 150）、L2=0.01、seed 42，导出折入标准化的 `weight/bias/labels`；另有温度校准与阈值扫描（`train_multidim_heads.py` 等）。
- **现成头**：`C:\work\ai00-x-dev\CUA-RSI\jev\heads\`（清单 `jev/manifest.json`，版本 `jev-zh-01b-r41`，10 个头）：
  `island-cua-route/action/args`、`island-route`、`island-semantic`、`island-workbench`、`island-continuation`、`island-completeness`、`island-lookup`、`island-fallback-semantic`。
  运行时打分参考 `C:\work\ai00-x-dev\CUA-RSI\lib\jev.cjs`：`buildPrompt()` 模板 `System: ... User: <text> Assistant: {"label": "` + `scoreHead()`。
- **本机推理入口**（ai00-engine，已实测）：
  - `ai00-engine features --model <rwkv7-0.1b.gguf> --data data.jsonl --out out.jsonl`：批量提特征。
  - `ai00-engine hidden --model <rwkv7-0.1b.gguf> --addr 127.0.0.1:8094`：HTTP 服务 `POST /v1/hidden {prompt, max_tokens}` → `{hidden:[768], tokens:N}`。
  - 用 `%LOCALAPPDATA%\ai00_engine\models\shoumenchougou\rwkv7-g1d-0.1b-Q4_K_M.gguf` 实测：1 条文本 0.4 秒，输出 **768 维**，数值有限（2026-12-27，RTX 2080 Ti）。
  - 0.4B / 1.5B 也可当更强主干，但 hidden 维数不同，头要重训。

## 二、my_ai_town 的决策入口（可挂头的地方）

| 入口 | 位置 | 现状输出 | 适合的 JEV 头 |
|---|---|---|---|
| 生活决策 `RequestKind::Life` | `crates/agent/src/runtime/`、`tools.rs` | 完整题面（人设+规则+地图+工具定义+观察）→ thought + 工具调用（本地路径每轮 1 个） | 下一步工具路由、是否等待/继续、请求难度分流 |
| 交谈轮 `RequestKind::Chat` | 同上，工具只有 `interact` | operation ∈ `say/listen/leave/join/propose/accept/decline` + message | **交谈操作头（7 类）**、续办/新建 |
| 整理轮 `RequestKind::Reflection` | 同上，工具 `reflect/read_content/context_read` | 是否写笔记、写什么 | 是否值得反思/记忆门控 |
| 玩法 `mode_action` | `crates/kernel/src/game_mode/{werewolf,swordholder,tide,frostlight}.rs` | 发言/投票/夜里身份行动/表态/劳动/法令 | 表态立场头、情绪头、投票候选打分 |
| 前端表现 | `frontend/town-2d/src/map/hd2d/villagerCues.ts`、7 种表情 | 由事件/生理推断表情与提示 | 心声/短文本 → 情绪/表情头 |
| 模型选择 | `crates/host/src/agent_worker.rs`、`config/providers.json` | 每个居民固定 provider/model | 请求分流（简单→0.1B/0.4B，复杂→7.2B） |

训练数据来源：开 `trace_full_prompts` 后世界进程写 `logs/resident-agent-*.jsonl`（`crates/host/src/agent_trace.rs`），含每次请求的消息/工具与回复；`towns/<小镇>/recordings/` 有世界广播录像。

## 三、机会清单（按价值/成本排序）

1. **请求分流（rwkv-router 式 R0–R3 路由）**
   - 先过 0.1B 头判断这次生活决策是「常规」（`observe` / `wait_for` / 按锚点继续）还是「复杂」（社交、计划、冲突、玩法），常规请求交给 0.1B/0.4B 或「JEV 头 + 规则」直接出工具调用，复杂请求再走 RWKV-7 7.2B。
   - 数据：trace 日志里最终 tool 名与题面摘要；可先复用 rwkv-router 的 tier 头做零训练评估。
2. **生活决策「下一步工具」头（action route）**
   - 标签 = 本轮工具名：`wait_for / observe / inspect / run_actions / interact / set_goal / mode_action / memory_search / memory_read / context_read / recall`。
   - 用途：给 7.2B 题面裁剪工具子集（只留预测的前 2–3 个）、或作为草稿提议；对标现成 `cua_action` 头（read/write/control，校准 168/171）。
3. **交谈轮 operation 头（最像 JEV 的场景）**
   - 标签固定 7 类：`say / listen / leave / join / propose / accept / decline`。
   - 输入短题面：对话最近 2–4 轮 + 自己的身份/关系 + 当前场景。先定操作类型，再让模型只生成 `message` 文本；`listen/leave` 这类简单操作甚至可只靠头 + 少量生成完成。
4. **续办/新建（continuation）与信息完整性（completeness）头**
   - my_ai_town 已有 `wait_for`、`set_goal`、结伴同行与约定；可借现成头的标签定义（`new/followup`、`complete/missing`）判断这次唤醒是继续当前计划还是重新规划、题面信息够不够（缺地点/对象时先 `observe` 或提问），减少无效大模型调用。现成头可先零样本试跑。
5. **玩法里的表态/立场/投票头**
   - 执剑人之夜（选民表态、投票）、狼人杀（发言倾向、投票）、霜灯镇（法令支持/反对）：固定标签的立场/情绪头可直接用；投票目标人数可变，适合「每个候选二分类打分」或仍由大模型选择。
6. **情绪/表情头**
   - 现有 JEV 情绪头（8 类）可把居民心声/最近事件短文本映射到表情或心情标签，供 `villagerCues` 与 7 种表情使用，不额外调用大模型。
7. **记忆/反思门控**
   - 整理轮之前用二分类头判断「这段经历值不值得反思/写笔记」，省掉整理轮调用；标签来自 trace 里整理轮是否产生新笔记。
8. **居民模型自路由**
   - 「默认小模型，复杂时升级到 7.2B」：在 `agent_worker` 发请求前由 JEV 头决定 provider/model，和 rwkv-router 的本地优先思路一致。

## 四、硬约束与风险

- **512 token 上限**：完整生活题面（人设+规则+地图+19KB 工具 schema+观察）远超 512 token，直接截前 512 只会看到 system 开头。每个头必须设计「短题面」（例如：人设标签 + 时间地点 + 身体需求数值 + 最近 3 条事件 + 候选标签），用 `buildPrompt()` 风格模板，再训练/推理。
- **世界原则**：模型提议、世界确认。JEV 头是判别模型，只能作为提议/路由/先验，仍走工具协议与内核校验；模型不可用时暂停，不用脚本冒充模型决策。
- **线性头的表达力**：只适合有限标签分类；自由文本（对话、想法、发言）仍由生成模型负责。
- **数据纪律**：训练标签来自真实 trace 或人工标注，禁止用大模型预测当金标（沿用 JEV 文档纪律）；同一文本不同场景的标签要一致。
- **平台**：目前只在 Windows + RTX 2080 Ti 实测了 ai00-engine 的 `hidden`/`features`；其他平台需重验。

## 五、建议的第一步（最小验证，不改内核）

1. 链路验证：用 `rwkv7-g1d-0.1b-Q4_K_M.gguf` + 现有 `jev-zh-01b-r41` 头，对 my_ai_town 真实 trace 里的短文本（交谈轮最新 user 消息、观察摘要）跑 `/v1/hidden` → `scoreHead`，确认 Rust host 里单次推理耗时（预期几十毫秒）与概率输出正常；统计现成 `semantic / continuation / completeness` 头在城镇语料上的分布，判断哪些可直接复用。
2. 选一个头做离线训练：优先「交谈轮 operation 头」或「生活决策下一步工具头」——从 trace 抽（短题面, 标签），`ai00-engine features` 批量提特征，复用 `train_route_heads.py` 的 `fit()` 导出 head JSON，在留出集上看准确率/混淆矩阵，再决定是否接入运行时。
3. 接入时放在 `crates/host/src/agent_worker.rs` 或 agent 运行器外层，新增独立模块与开关；不通过校验就不启用，保留回退到大模型的路径。
