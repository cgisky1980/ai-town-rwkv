# Ai00-X 引擎接入 my_ai_town 实施记录

> 日期：2026-12-27
> 源仓库：https://github.com/mewamew/my_ai_town （克隆到 `c:\work\rwkv-game`，commit `666da5d`）
> 目标：把 my_ai_town 的 AI 引擎换成我们自研的 Ai00-X Engine（`ai00-x-engine`），默认模型用本机已有的 RWKV-7 7.2B Q4_K_M。

## 一、接入方式（用户选定：两者都做）

1. **作为本地模型服务接入**：前端「模型服务」预置 `Ai00-X Engine（本地）`（`http://127.0.0.1:8080/v1`，免密钥），`config/providers.json` 默认指向它，并提供启动脚本让小镇连上独立运行的 `ai00-engine serve`。
2. **替换内置模型推理进程**：`crates/host/src/builtin.rs` 里拉起的 `llama-server` 换成 `ai00-engine serve`，请求从 llama.cpp 的 `/completion`（原样题面）改为 ai00-engine 的 OpenAI 兼容 `/v1/chat/completions`；玩家仍直接选「内置模型」。

## 二、关键事实

### Ai00-X Engine

- 可执行文件：`C:\work\ai00-x-dev\engines\ai00-engine\target\release\ai00-engine.exe`（v0.1.0，2026-12-24 构建）。
- 源码与文档：`C:\work\ai00-x-dev\engines\ai00-engine`（`README.md`、`docs/zh/`）。
- OpenAI 兼容接口：`POST /v1/chat/completions`（流式/非流式）、`GET /v1/models`、`POST /v1/messages`、`POST /v1/messages/count_tokens`、`POST /tokenize`、`POST /detokenize`、`GET /health`、`GET /slots`；**没有** llama.cpp 的 `/completion` 原样补全接口。
- 工具调用：`chat_request` 解析 `tools`/`tool_choice`/`max_tokens`/`temperature`/`top_k`/`top_p`/`stop`/`reasoning_effort`/`chat_template_kwargs` 等；回复是标准 OpenAI `choices[0].message`（`content` + `tool_calls`）与 `usage`（`prompt_tokens`、`completion_tokens`、`prompt_tokens_details.cached_tokens`）。
- 聊天模板：GGUF 的 `tokenizer.chat_template` 决定家族；Qwen3.5/Qwen3.6 的 XML `<tool_call><function=...><parameter=...>` 走 `Template::Xml`，其渲染结果与 `crates/agent/src/builtin.rs` 复刻的训练模板基本逐字一致（`# Tools` 系统段、XML 规则、`<think>\n\n</think>\n\n` 生成提示、工具 JSON 用 `", "` / `": "` 分隔且保持键序）。
- 思考开关：`--think` 缺省 **true**；请求里 `reasoning_effort: "none"`（或 `chat_template_kwargs.enable_thinking: false`）可关掉。内置模型必须关思考以对齐训练模板。
- `--parallel N`：每个槽各自占一份 `--ctx` 的 KV（不是 llama.cpp 那样共用总上下文），内置模型用 `--parallel 4 --ctx 32768` 对齐原来「4 槽、单请求最多 3.2 万 token」。
- 其他可用参数：`--model`、`--alias`、`--addr`、`--no-webui`、`--gpu`、`--kv q8`、`--max-tokens`、`--usage-log`。
- 另有 `hidden` 子命令（`POST /v1/hidden`，RWKV-7 0.1B mean-hidden 768 维）与 `features` 批量特征导出，供 JEV 决策头使用，见文末「JEV 机会」。

### 本机模型与内置模型

- 本机 ai00-engine 模型目录：`%LOCALAPPDATA%\ai00_engine\models`
  - `shoumenchougou\rwkv7-g1n-7.2b-Q4_K_M.gguf`（4.51 GB，**默认模型**）
  - 同目录还有 RWKV-7 G1d 0.1B/0.4B、G1n 1.5B/2.9B/7.2B/13.3B（Q4_K_M / Q8_0）
  - `unsloth\Qwen4-35B-A3B-UD-Q3_K_XL-*.gguf`（双分片）、NemoChonk 等
- `C:\work\models\Qwen3.5-0.8B-f16.gguf`（内置模型的同源基座）。
- 内置模型发布处：`https://modelscope.cn/models/hihuazi/ai-town-villager/resolve/master`，`manifest.json` 当前只有 1 版：`2026-10-08/model.gguf`（529,297,024 字节，sha256 `a12a35be590e55b49a6c84a22ac25b03d36afc8fa6c4a3c78079cc0ffd8ea54e`）。
- 内置模型推理程序目录：`config/application.json` 的 `builtin_model_path`（仓库内 `target/builtin-model`），文件名固定为 `ai00-engine.exe` / `ai00-engine`。

### 工具链

- Rust：`rust-toolchain.toml` 固定 1.88.0；按用户规则构建/测试一律 `--release`，并做 `fmt` / `clippy -D warnings`。
- Node：v22.13.0（package.json 要求 >=22.18.0，仅提示不影响运行）；`corepack` 在本机验签失败，直接用已安装的 `pnpm` 10.34.5（与 `packageManager` 一致）。

## 三、改动清单

- `frontend/town-shared/src/providers.ts`：新增 `ai00-x` 预置（Ai00-X Engine（本地），`http://127.0.0.1:8080/v1`，免密钥，默认模型 `rwkv7-g1n-7.2b-Q4_K_M`）。
- `config/providers.json`：默认服务商改为 `ai00-x`，active 模型 `rwkv7-g1n-7.2b-Q4_K_M`；保留 DeepSeek 条目。
- `crates/host/src/agent_worker.rs`：`ai00-x` 的村民请求走本地结构化 JSON 工具回复（`agent::completion::local`，与 Ollama Qwen3.5 同一条）：RWKV-7 的聊天模板不返回 OpenAI `tool_calls`，用引擎的 `response_format` JSON Schema 约束出一次工具调用。
- `crates/agent/src/completion/local.rs`：`local_tool_request_body_with_state(request, model, with_state)`；`agent_worker.rs` 对 `ai00-x` 传 `false`，不追加每轮变化的末尾 `decision_state` 消息，让多轮题面接上引擎的前缀缓存（Ollama Qwen3.5 与内置模型仍带）。
- `crates/host/src/builtin.rs`：推理程序改为 `ai00-engine`，启动参数 `serve --model … --alias ai-town-villager --addr 127.0.0.1:<port> --ctx 32768 --kv q8 --think false --no-webui --gpu --parallel 4`（GPU 起不来时自动退回 CPU 单请求）；`complete()` 改走 `/v1/chat/completions`，保留 `interaction_id` 编号修复。
- `crates/agent/src/builtin.rs`：`whole_id` 公开给 host 复用。
- `crates/agent/src/conversation.rs`：`Usage::from_chat_completion` 支持 OpenAI 式 `prompt_tokens_details.cached_tokens`（ai00-engine 的用量格式），未命中按输入减命中；DeepSeek 字段保持不变。
- `crates/agent/tests/resident_runtime.rs`：补一条用量解析回归测试。
- `crates/manager/tests/http.rs`：内置推理程序文件名 `llama-server` → `ai00-engine`。
- `scripts/ai00-engine.mjs` + `package.json` 的 `engine` 脚本：按本机路径拉起 ai00-engine（默认 RWKV-7 7.2B Q4_K_M，`127.0.0.1:8080`）。
- `scripts/builtin-model/install-engine.mjs`：把 ai00-engine 复制进 `target/builtin-model/`，供开发时启用「内置模型」。
- `docs/README.md`：内置模型与 Ai00-X Engine 本地模型服务两节按新实现改写。

## 四、验证记录（2026-12-27，Windows + RTX 2080 Ti）

### 工具链注意

- 本机 PATH 把 `~/.rustup/toolchains/stable/bin` 放在最前，直接跑 `cargo` 会得到 1.95 而不是仓库锁定的 1.88.0；1.88.0 工具链的 cargo/clippy/rust-std 起初缺失，已用 `rustup component remove/add` 修好。验证时用 PATH 前置 `C:\Users\cgisk\.rustup\toolchains\1.88.0-x86_64-pc-windows-msvc\bin` 运行。
- `corepack pnpm` 在本机验签失败（corepack 内置公钥轮换），直接用已安装的 `pnpm` 10.34.5。
- Node 为 v22.13.0（低于 `>=22.18`），`.ts` 导入需 `NODE_OPTIONS=--experimental-strip-types`；仓库 Node 测试硬编码 `target/debug` 下的 Rust 二进制，临时把 release 产物复制到 `target/debug` 跑完即删。

### 通过的检查

- `cargo fmt --all -- --check`：通过（Rust 1.88.0）。
- `cargo clippy --locked --workspace --all-targets --release -- -D warnings`：通过（Rust 1.88.0，零警告）。
- `cargo test --locked --release --workspace`：全部通过（kernel 76、manager http 3、protocol 4、agent 35 等）。
- `pnpm --filter town-2d build`、`pnpm -r typecheck`：通过。
- Node 测试：44 通过、2 跳过、1 失败——失败的是 `android-signing.test.mjs` 在 Windows 上 `chmod 0600` 断言（得到 0o666），与本次改动无关的既有平台差异。

### 实机验证

1. **模型服务（ai00-x + RWKV-7 7.2B Q4_K_M）**
   - `node scripts/ai00-engine.mjs` 起引擎，`/health` 1 秒就绪，`/v1/models` 列出 `rwkv7-g1n-7.2b-Q4_K_M`。
   - 隔离数据目录起 `town-manager` preview：`GET /api/towns/models` 回读 `active = {provider: ai00-x, model: rwkv7-g1n-7.2b-Q4_K_M}`；`POST /api/towns/models/test` 返回 `{ok:true, message:"收到。", latency_ms:555}`。
   - 真实居民：默认小镇加入阿树（model = ai00-x / rwkv7-g1n-7.2b-Q4_K_M），引擎收到 `messages=3 tools=0`（本地结构化请求），回复被解析为合法工具调用（`offer_invitation`，thought「先和附近的人打个招呼……」）。首轮 prompt 12530 token、耗时约 40 秒（prefill 约 348 tok/s）；速度 60 时回复到达前世界已推进 1658 模拟分钟，按设计记为 outdated。正常速度下可采纳；后续请求可命中引擎的前缀缓存。
2. **内置模型（ai00-engine + 微调 model.gguf）**
   - 从 ModelScope 下载 `2026-10-08/model.gguf`（529,297,024 字节，与清单一致），`node scripts/builtin-model/install-engine.mjs` 把引擎放进 `target/builtin-model/`。
   - `GET /api/towns/builtin-model`：`supported:true`、`installed.size:529297024`。
   - 直接对引擎发 fixture 请求：`finish_reason=tool_calls`，thought「雨没停，先歇着等。」+ `wait_for`，耗时约 0.4～0.6 秒。
   - 真实居民：默认小镇加入小禾（provider = builtin / 小镇村民），host 自动拉起 ai00-engine 加载微调模型；25 秒内 11 次回复全部成功、无错误，动作含 `observe / set_goal / run_actions / reflect`；prompt 从 7987 增到 14916，缓存命中 7980→13360，延迟 0.6～2.9 秒。`usage.cache_hit_tokens / cache_miss_tokens` 正确记录。
3. **JEV 0.1B 主干探测**
   - `ai00-engine features --model rwkv7-g1d-0.1b-Q4_K_M.gguf` 对一条中文文本 0.4 秒输出 768 维 hidden（数值有限），满足 JEV 线性头输入要求。

### 已知偏差与限制

- ai00-engine 的 `Template::Xml` 渲染工具定义时，数字按 C `%g` 输出：fixture 里 `"maximum": 1440.0`、`"minimum": 1.0` 被渲染成 `1440`、`1`；fixture 原题面 `/tokenize` 为 743 token，引擎实际 prompt 为 737 token。其余（系统段、XML 规则、`<think>` 空块、工具键序、工具调用历史）与训练模板一致；未改引擎以保持其与 llama.cpp 模板的逐字对照测试。
- 引擎 `--think false` 最初只作用于主 runner、RWKV-7 路径需请求里带 `reasoning_effort:"none"` 才关思考——已在第六节修复；本仓库两处请求仍显式带上，不依赖缺省。
- ai00-engine 会 mmap 模型文件；Windows 上小镇开着时替换 `model.gguf`（内置模型自动更新）可能受文件映射影响，需实机再验；`builtin::stale / restart` 逻辑保留。
- 内置模型推理程序仅 Windows/Linux 有 ai00-engine 产物；mac/Android 打包需自行准备对应平台二进制。
- RWKV-7 7.2B 首轮 1.2 万 token 的 prefill 在 RTX 2080 Ti 上约 36 秒；多轮检查点缓存已在第六节修复（后续轮只预填充新增部分），仍可考虑较小模型或 JEV 头分流（见 JEV 文档）。

## 五、JEV 0.1B 决策头机会

已单独记录在 [JEV-0.1B决策头-接入机会.md](JEV-0.1B决策头-接入机会.md)：JEV = RWKV-7 0.1B mean-hidden（768 维，≤512 token）+ 线性头；本机 `ai00-engine features/hidden` 已实测可出 768 维 hidden（0.4s/条）。my_ai_town 里适合挂头的位置包括：交谈轮 `interact` 的 7 类 operation、生活决策下一步工具、续办/新建、信息完整性、玩法表态/情绪、记忆门控、请求分流。硬约束是 512 token 上限——不能直接喂完整题面，需要为每个头设计短题面并重新训练。

## 六、引擎侧修复（ai00-engine，2026-12-27）

验证中发现的三个引擎问题在 `C:\work\ai00-x-dev\engines\ai00-engine` 修复并重新 `cargo build --release`（该仓库其它未提交改动未触碰）：

1. **RWKV 路径忽略服务端 `--think` / `--reasoning-effort` 缺省**（`src/main.rs`）
   - 现象：`serve --think false` 对 RWKV-7 不生效，请求不带 `reasoning_effort` 时仍输出 `reasoning_content`；`--reasoning-effort none` 同理。
   - 修复：`Runner::Rwkv` 分支在请求未决定思考时按 `e.think_default && !effort_off` 写入 `req.think`；请求显式 `enable_thinking` / `reasoning_effort` 仍优先。
2. **RWKV-7 G1 模板的工具调用格式未解析**（`src/rwkv7/chat.rs`）
   - 现象：模板要求模型输出 `**Tool Call:**` + ```` ```json {"name": ..., "arguments": {...}} ``` ````，但 serve 直接把整段当 `content` 返回，`tool_calls` 永远为空。
   - 修复：新增 `markdown_calls()` 把完整调用块解析成 OpenAI `tool_calls`（`finish_reason=tool_calls`，第一个调用块之前的话作为 `content`，无内容时为 null）；流式请求带工具时先缓冲答复，结束时一次性发 `content`/`tool_calls` 增量。非流式、流式均已实测。
3. **RWKV 多轮前缀缓存从不命中**（`src/rwkv7/chat.rs`、`src/rwkv7/gpu.rs`、`src/rwkv7/mod.rs`）
   - 现象：模板的生成后缀（`<think...`）不会原样渲染回下一轮历史，缓存整段题面（含后缀与回复）后下一轮 `ids.starts_with(cached)` 恒为假，每轮都整段重算——7.2B 在城镇里每轮约 40 秒。
   - 修复：在 `<think` 之前取「历史前缀」检查点（token 边界用 `encode(前缀)` 与题面的最长公共前缀），把该时刻的槽状态存进空闲 GPU 槽（`Rwkv7Gpu::copy_slot` / `Rwkv7Model::copy_slot`），下一轮从检查点恢复只 prefill 新增部分；回答生成后把槽 0 恢复到检查点并截断 `m.toks`。缓存未命中时只清槽 0（`reset_slot` / `reset_slot0`），不再用 `reset()` 把其它会话的检查点一起清零；`lab_stream` 前后清空检查点。
   - 实测（RWKV-7 7.2B Q4_K_M，RTX 2080 Ti，greedy 对照）：
     - 首次 74 token 全量预填充 → 第二轮 `cache=69`、只预填充 5 token，输出逐字一致；
     - 中间插入另一会话（35 token，未命中）后，原会话仍命中 69 token 检查点，输出仍一致；
     - 同一会话加长到 107 token：`cache=69` + 新 38 token，再发一次 `cache=102` + 5 token，输出一致。
   - 流式/非流式、多会话切换均正常；新增单元测试 `rwkv7::chat::tests`（`markdown_tool_calls_are_parsed_and_content_stays_before_them`、`think_suffix_start_finds_the_generation_marker`）2/2 通过。

修复后回归：`target/builtin-model/ai00-engine.exe` 已用 `node scripts/builtin-model/install-engine.mjs` 更新；微调内置模型在重建后的引擎上仍正常（fixture 请求 prompt=737、`finish_reason=tool_calls`、`interact` 调用）；RWKV-7 7.2B 原生工具请求返回 `tool_calls`（`observe`/`move_to`），`--think false` 下无 `reasoning_content`。

已知仍保留：`Json::dump` 的 `%g` 浮点格式化未改（引擎与 llama.cpp 模板逐字对照所需，内置模型题面 743→737 token 的偏差仍在）；RWKV-7 7.2B 首次长题面 prefill 仍较慢（约 348 tok/s），之后靠检查点缓存增量预填充。

## 七、RWKV 多槽并发改造与微调模型评估（2026-12-27）

### 7.1 引擎改造（`ai00-engine`：`src/rwkv7/chat.rs`、`src/rwkv7/mod.rs`、`src/rwkv7/gpu.rs`、`src/main.rs`）

之前 `Runner::Rwkv` 一次只答一个请求（`RwkvChat::chat` 同步跑完 prefill + decode），`slot_step_logits` 批量解码只给 `/api/rwkv/parallel` 演示用。现在 GPU 多槽（`rk.slots() >= 4`）时 `serve` 走新的 `Serving::serve_rwkv`：

- **线程模型**：每个请求仍在自己线程里跑 `handle`（鉴权、路由、日志、统计、SSE 不变），通过 `Runner::RwkvSlot(RwkvClient)` 把 prefill 和每一步 decode 发给模型线程；步间检查连接断开，断开即释放槽并中止 prefill。
- **槽布局**：槽 0 是 prefill 工作台；槽 `1..=D` 是解码槽（`D = STRATA_RWKV_CONCURRENCY`，默认 12，clamp 1..slots-3）；槽 `D+1..slots-2` 存前缀检查点；最后一槽在 prefill 分块与解码交替时暂存槽 0 状态（`copy_slot`）。`STRATA_RWKV_SLOTS` 默认 16 → 40（clamp 2..64），40 槽约 1.38GB 状态（7.2B 每槽 32 层 × (2×4096 + 64×64×64) f32 ≈ 34.6MB）。
- **调度**：解码步骤按 2ms 收集窗口合并成一次 `slot_step_logits`（槽 0 和空槽喂哑 token）；prefill 一次一个、按 256 token 分块，块间让活跃流解码（按上一块耗时约 1:1 分享 GPU，槽 0 状态由暂存槽保护），长题面不再冻结其它居民；排队 prefill 优先选已有检查点覆盖最多、需新算 token 最少的请求（缓存命中的续轮不会排在新居民 1.1 万 token 首轮后面）。
- **检查点**：最长前缀命中恢复；历史末尾（boundary）检查点按会话原地延长（不随轮次累积）；新题面与已有检查点有 ≥256 token 公共前缀又分叉时（例如城镇 system 末尾随位置变化的 `use_prop` 工具 schema，居民一移动 system 就变），在分叉点也存一个共享检查点，之后同样的分叉直接命中；槽不够时 LRU 淘汰。
- **复用**：`chat()` 与 `generate()` 拆开共用；新增 `cached_len`、`model_mut`、`set_concurrent`、`prefill_concurrent`、`step_slots`、`RwkvClient`。CPU 回退（slots=1）或槽数不足仍走原 `chat()`；`/api/rwkv/parallel` 在无活跃聊天时照旧在模型线程独占运行。

### 7.2 实测（RTX 2080 Ti 22GB，RWKV-7 7.2B Q4_K_M，`--gpu --ctx 32768`）

- `bench-rwkv`（32 步 × 2 次）：B=1 25.2ms/步 39.7 tok/s；B=8 47.0ms/步 170.2 tok/s；B=12 50.8ms/步 236.5 tok/s——12 路批量解码聚合约为单流 6 倍。
- 并发冒烟（4 个并发的 11.4k token 续轮请求）：首个未命中 16.4s 全量 prefill（694 tok/s），其余命中 11410/11417 token、只补 7 token；4 路批量解码 27–34 tok/s/路（约 106 tok/s 聚合），总墙钟 19.9s。
- 8 居民城镇对比（同一批 8 个内置模板、默认地图与世界观、速度 1；内置模型跑 150 秒，RWKV 实际多跑了约 6 分钟）：

| 指标 | ai00-x / RWKV-7 7.2B Q4_K_M | 内置模型（微调 Qwen3.5-0.8B） |
| --- | --- | --- |
| 完成请求 | 59（约 6 分钟） | 79（150 秒） |
| 输出 / 解码 | 12470 token；单路并发下 20–33 tok/s（聚合 90–150 tok/s）；4 次 2048 token 截断（`finish=length`，8192 token 耗时 356 秒，约占总解码时间 2/3） | 7694 token；平均 262 tok/s/路；全部 `finish=tool_calls`，无截断 |
| prefill | 首轮全量 326–694 tok/s（约 16–35 秒/人）；之后 94.6% 缓存命中（稳定期 52 次），增量 250–900 token 约 1–4 秒 | 1600–8300 tok/s；91.3% 命中，增量约 0.05–0.5 秒 |
| 世界事件（history） | 94 行：action 3（只有老周 1 次到达工作坊、2 次原地重复前往），无交谈 | 248 行：action 22、interaction 8、speech 8；到达食堂/工作坊/河岸公园/市集，做饭、烘烤、取木料、邀请与对话 |
| 行为质量 | 循环 recall 同一条记忆、`memory_read` 不存在的 `people_here[].name`、`set_goal` 缺 condition、`run_actions` 把 `move_to`/`查看道具` 当动词、`reply_invitation` 编造 interaction_id、thought 出现 `✿text1✿...` 模板碎片、连续 2048 token 空转 | 动作参数合法、目标与地点一致、交谈内容贴合人设 |

### 7.3 结论：仍然需要原来的微调模型

- 内置微调模型（Qwen3.5-0.8B，用村民真实请求训练）在村民决策上仍明显不可替代：同样 8 居民 150 秒内完成 79 次回复（平均 262 tok/s/路，全部合法 `tool_calls`），居民真实走动、劳动、邀请和交谈。
- RWKV-7 7.2B 的并发和前缀缓存已经可用（12 路批量解码、稳定期 94.6% 命中、聚合 90–150 tok/s），但题面遵循差（循环、非法参数、编造编号、模板碎片），4 次 2048 token 跑飞吃掉约 2/3 解码时间，6 分钟里只有 1 次成功移动，且首轮 1.1 万 token prefill 需 16–35 秒；不适合直接承担村民日常决策。
- 引擎侧并发改造保留：它让 ai00-x 的 RWKV 真正并发、不串行排队，用户经 ai00-x 选 RWKV 或其它模型时都能受益；内置微调模型继续作为「内置模型」选项，无需用 RWKV-7 7.2B 替换。若以后要让 RWKV 承担村民决策，需要针对小镇题面微调（或蒸馏到小 RWKV + JEV 头），而不是只靠加大模型。

## 八、JEV 决策头 + RWKV 1.5B 混合村民模型（2026-12-27）

需求：「尽量用 JEV 来决策，要输出文字再用 RWKV 1.5B；JEV 需要炼决策头那就炼一下」；文字模型用 Q8_0。

### 8.1 接入方式

- 新服务商 `jev`（`crates/host/src/jev.rs`），不进 `providers.json`，和内置模型一样由应用配置决定是否出现：`config/application.json` 的 `jev_heads_path`（缺省 `config/jev/heads`）与 `jev_model_dir`（或环境变量 `AI_TOWN_JEV_MODEL_DIR`）。世界进程按需起两个 `ai00-engine`：`hidden --model rwkv7-g1d-0.1b-Q4_K_M.gguf`（决策头特征）和 `serve --model rwkv7-g1n-1.5b-Q8_0.gguf --alias rwkv-1.5b`（写文字），世界进程退出时跟着停，日志在各小镇 `logs/jev-hidden.log`、`logs/jev-text.log`。`llm::post_completion` 把 `jev` 的通用补全（连接测试、写人设等）转给 1.5B；`agent_worker::complete` 把村民请求交给 `jev::complete`。
- 生活决策：紧凑状态（人设一句话、时钟地点、当前动作、需要及档位文字、环境、目标及条件动词、上次回执、这里能做的动词、占用、随身、身边人、邀请、最近 3 条事件；开了玩法时多一栏「玩法：…」）→ 意图头（9 类 `eat/rest/work/read/social/explore/home/wait/mode`，RWKV-0.1B mean-hidden + 线性头）→ 按意图枚举候选（本地道具动作 + 能提供同类动词的地点，最多 8 个；社交给身边人和收到的邀请；回家给家；探索给查看四周和按字面重合挑的 8 个地点；等待给 5 个选项；`mode` 给玩法候选）→ 候选头（`no/yes` 二分类，题面把候选放在状态前后各一次，平均隐藏里候选权重才够）选一个 → 生成工具调用（前往/用道具落成 `run_actions`；`wait_for`；`observe`；`offer_invitation`；`reply_invitation`；`interact` 的 `join`；`mode_action`）。意图没有候选时按概率顺延到下一个有候选的意图。别人正在用（`in_use`）的道具不进候选，上一轮因「正被其他村民使用」失败的道具动词这一轮跳过。
- 玩法（`mode_action`）：观察里 `tide/werewolf/swordholder/frostlight` 一栏进入状态（目标/公告/站位/阶段/身份/可交动作/座位/最近发言/资源等，压成 130 字内），`mode_action` 工具说明进 `view.mode_tool`。`mode_candidates` 按上下文展开：狼人杀/执剑人之夜按 `actions` 和座位表给出说话/发言、留遗言、放弃、弃票、投票给某位（执剑人只投候选人，狼人杀平票重投只投平票者）、指定接任、刀/查验/守护/毒/开枪（刀人排除狼人同伴，守护排除上一夜守过的人，用药按 actions）、按/不按开关；霜灯镇按 `actions` 里的 `mode_action({...})` 给出领燃料/粮食/建材运输、保温施工、照护，建材不足 8 或保温已满不给施工、食物不足 2 不给照护。只要有玩法候选就先交玩法选择（这些都有时限），由候选头在玩法候选里选，不再走意图头；`speak` 的台词由 1.5B 按人设、身份、阶段、最近发言生成（最多试两次，坏输出过滤后回退「我先听听大家的意见。」），其余玩法动作的心声直接用动作摘要，不再等 1.5B，避免回执过期。狼人杀/执剑人之夜敲过钟的议事阶段先去广场（`gather_move`），免得轮到自己发言时不在场被跳过。
- 交谈轮：操作头（`say/leave`）选操作；1.5B 用多轮对话题面（别人的话是 user、自己的话是 assistant，加两轮示例）写台词或告辞话；写不出合格台词就改为 `listen` 把轮次让给对方。交谈达到 10 句或 20 分钟直接告辞收尾。
- 文字：心声、等待理由、打招呼、答应/婉拒、交谈台词、玩法发言、整理摘要由 1.5B 生成，`✿` 作停止词。采样统一 `temperature 0.55 / top_p 0.85 / top_k 40 / presence_penalty 0.15`（重试 0.75 / 0.45）；玩法发言不用示例轮（示例句会被照抄），只给身份、阶段和按角色/局面生成的内容方向，狼人白天在题面里伪装成平民，并拒绝照抄题面、人设、别人的发言或替其他座位自我介绍；其他模板也去掉“情境：/决定…”这类易复述的题面词，改成“决定…，你心里想：”“先不动，因为：”等口语化问法。清理阶段去掉“我会说：”“（动作描写）”等叙述前缀；过滤复述题面、“好的，以下是…”、照抄对方上一句、冒号半句、重复片段等坏输出并换温度重试，仍不合格时心声留空、等待理由/邀请用保底句、交谈改 `listen`、玩法发言用按身份轮换的保底句。防循环：上一轮刚 `observe` 就不再列“查看四周”；刚 `interact`/`offer_invitation` 不立刻再邀请；整理轮只交摘要、不写主题笔记。
- 前端：`providers.ts` 加 `JEV` 预置；模型服务表、默认模型下拉、建镇模型都过滤 `jev`；角色卡模型页对 `jev` 隐藏“去配置”，等待提示单独说明。`docs/README.md` 补了使用和重训说明。

### 8.2 训练数据与决策头

- 老师：微调内置模型（Qwen3.5-0.8B，ModelScope 2026-10-08 版，sha256 校验）。隔离数据目录跑 8 居民镇（两段）和 6 个单居民镇（阿树/小满/老周/阿岚/榛/林溪，各两段，速度 1→2，覆盖 D1 07:00 到多日白天/夜晚），取 `logs/resident-agent-*.jsonl`。
- 抽样本：`crates/host/examples/jev_dataset.rs` 复用 `host::jev` 的题面与候选函数，老师动作按规则折算成意图标签（同轮 `set_goal` 条件动词优先，回家看地点）；老师选了候选表以外的动作（把地点 id 当道具 id、`visible_props` 截断后凭记忆用的道具）只留意图样本。首版只用默认镇（两段 8 居民 + 6 个单居民镇）得 524 条意图、465 组候选、250 条交谈样本；2026-12-27 补了默认镇、大逃杀、狼人杀、执剑人、霜灯镇 5 份老师轨迹（含玩法上下文），内置微调老师不会调 `mode_action`，有玩法候选的请求改由固定策略打标签（发言优先于跳过、投票/刀人避开同伴、女巫留药、执剑人按人设按或不按、霜灯镇按人设分工并在希望低/不满高时照护；题面与候选仍取自真实请求）。合计 566 条意图（含 `mode` 77）、519 组候选（含 `mode` 77）、332 条交谈样本。
- 特征与训练：`ai00-engine features --model rwkv7-g1d-0.1b-Q4_K_M.gguf`；`scripts/jev/train_heads.py`（标准化 + LBFGS 150 + L2 0.01；意图不加重类权重，候选/交谈加）。5 折交叉验证（候选按状态分组）：
  - 意图头：49.1%（278/566），`mode` 75/77；生活类因混入 4 个玩法镇的状态更难：吃 49/94、阅读 51/94、社交 24/61、探索 14/54、回家 24/60、等待 22/66、工作 10/30、休息 9/30（旧版纯默认镇基线 54.0%，283/524）。混淆主要是吃↔阅读、探索→阅读、回家→等待。
  - 候选头：状态内 top-1 77.2%（400/518；旧版 67.3%，313/465）。
  - 交谈操作头：92.5%（307/332；say 249/271、leave 58/61；旧版 94.8%，237/250）。
  - 0.4B 特征对比：意图 55~56%，提升有限且推理慢约 3.5 倍，仍用 0.1B。
- 决策头在 `config/jev/heads/`：`life-intent-head.json`、`action-choice-head.json`、`chat-op-head.json`、`manifest.json`（旧版 8 类意图头没有 `mode` 标签也能载入，运行时已改为有玩法候选就直接交，不依赖 `mode` 标签）。

### 8.3 实测（RTX 2080 Ti 22GB，1.5B Q8_0）

- 4 居民（阿树/榛/小满/老周）JEV 镇 150–180 秒实跑：35/31 次回复全部合法执行、0 报错，平均延迟 1.4–1.5 秒（首请求含引擎启动 3.5–4 秒）；动作含前往、查看公告栏、查看成品、取用木料、看顾花摊、饮水、做饭、等待、整理摘要；另一轮 121 次回复含 10 次邀请、70 次交谈，交谈 4–10 句内收尾。
- 管理服务入口：`/api/towns/models` 列出 `jev:JEV 决策 + RWKV 1.5B（本地）:小镇决策`，打开/关闭小镇正常；`jev-text.log` 确认加载 `rwkv7-g1n-1.5b-Q8_0.gguf`。
- 回归：`cargo fmt --check`、`cargo clippy --workspace --all-targets -D warnings`、`cargo test --release -p host --test host jev`（4 项）通过；前端 `tsc --noEmit`、`vite build`、prettier 通过。Node 22.13 下 `node --test` 因仓库要求 Node 24 的 `.ts` 类型剥离失败（环境限制）。
- 玩法 JEV 实跑（9/8/6 居民，速度 6–8，无头脚本开预制镇，2026-12-27）：
  - 霜灯镇（6 居民 150 秒）：15 次 `mode_action` 全是 `work`（燃料/粮食/建材，按人设分工），全部成功交付；1 次选到来不及交付的工作被内核拒绝、2 次局终后的回执，无死循环。
  - 狼人杀（9 居民 520 秒）：14 次 `mode_action`：9 次自我介绍发言（全部座位轮到）、预言家 `check`、狼人 `kill`（多人选刀按多数决）、女巫 `poison` 均成功；敲钟后去广场，仅 2 人没到场（老师跑是 5+）；有 5 次发言因回执晚于该轮被报「没有要你交的动作」。
  - 执剑人之夜（9 居民，单跑 420 秒）：16 次 `mode_action` 全部成功：9 次发言/表态、5 张票投给 2 号程心（当选）、罗辑交接发言、程心 `press`（2.5 秒回执，结局「按下了开关：引力波广播发出」）、智子宣布。三路并跑时 1.5B 延迟 6–11 秒，曾把按开关拖到过期；单跑正常。
  - 大逃杀（8 居民 180 秒）、默认镇（8 居民 150 秒）、温泉谷、断楼城（各 8 居民 120 秒）：生活决策和交谈正常，无 `mode_action`；错误主要是请求期间来通知（outdated）和道具占用（已过滤 `in_use` 与上一轮占用失败）。

### 8.4 已知限制

- 0.1B 线性意图头准确率约 49%（混入 4 个玩法镇状态后；旧版纯默认镇 54%），接近老师标签噪声上限；意图选错时仍会做符合该意图的合法动作，但不是老师那一步。
- 1.5B 文字仍可能编造细节（公告内容、物件名）；2026-12-27 按 1.5B 实测调了采样参数和提示词模板（见 8.1）：玩法发言有效输出从旧模板 4/20 提到 44/50（5 个身份样例各 10 次，严格过滤后），不再照抄示例句；心声改成口语化问法后基本不再复述时间地点。坏输出仍靠过滤重试和保底句兜底，不保证每句贴合世界事实。
- 两人同处时邀请/交谈仍偏频繁（约 1–2 分钟一次）；已加刚聊完不立刻再邀请、交谈过长告辞的护栏。
- 玩法选择的标签来自规则策略（内置老师不会调 `mode_action`），候选头在玩法上主要学会「交合法的一步」：投票/刀人/查验的目标多样性有限（实测 5 位选民都投 2 号、狼人多次选同一目标），不是策略性推理。
- 1.5B 生命动作心声在 GPU 多进程并跑时延迟 5–11 秒，高速倍速下会把世界时间推过通知；有时限的玩法动作已跳过 1.5B 心声，发言仍最多两次生成（单跑约 2–3 秒）。内核观察不一定带 `in_use`，每人仍可能碰一次「道具正被其他村民使用」。
- 只在 Windows + RTX 2080 Ti 验证；别人发来的同行/约会提议 JEV 只会 say/leave，不处理 accept/decline。

## 九、玩法发言语音（Qwen3-TTS，2026-12-27）

需求：狼人杀等大家轮流发言的玩法接入本机 TTS 才更有意思。

- 后端：`crates/host/src/tts.rs` 管理 `ai00-engine tts --model-dir <dir> --quant q4_k_m --gpu`（起不来退回 CPU），按需启动、随管理服务退出；管理服务新增 `POST /api/towns/tts`（`{text, voice}`，需 `x-town-client: 1`），按居民编号散列从 `<tts_model_dir>/preset_speakers/` 的 `female_youth/male_youth/female_mid/male_mid/female_old/male_old` 里稳定挑一个音色，把引擎返回的 24 kHz 单声道 f32le PCM 转成 16 位 WAV，按「音色文件 + 文本」缓存最近 64 条。配置走 `AI_TOWN_TTS_MODEL_DIR` 或 `config/application.json` 的 `tts_model_dir`（`Application::tts_model_dir`）；引擎日志写到用户配置目录的 `tts.log`。
- 前端：`frontend/town-shared/src/audio/voice.ts` 监听名册里的 `game_mode`：狼人杀的 `lines` 与夜里 `night.wolf_lines`、执剑人之夜的 `lines` 与 `decision.text`，按出现顺序排队请求语音并播放（每页首次进入某玩法只记已有发言不重播；同一发言按 玩法/频道/座位/时刻/文本 去重；队列上限 8；合成失败或未配模型时冷却 60 秒并静默跳过；页面首次点击/按键后解锁播放）。开关在游戏菜单与「设定 · 声音与按键」的「语音」（localStorage `ai-town:voice-enabled`，默认开），首页设定页共用同一开关。
- 实测：本机 Qwen3-TTS-1.7B Q4_K_M（开发模型目录 `ai00-x-dev/client/.ai00-x-dev/models/tts`）启动后，首句 3.36 秒语音合成约 3 秒（含引擎就绪），第二句 1.2 秒语音约 1.3 秒；`POST /api/towns/tts` 返回 `audio/wav`（161324 / 80684 字节，RIFF/WAVE 头正确）。前端 `tsc --noEmit`、`vite build`、prettier 通过；浏览器打开首页 → 设定 → 声音与按键可见「语音」开关并能切换；host 库单测（含 WAV 头与文本截断）7 项、`host jev` 4 项、clippy 全部通过。
- 限制：浏览器自动播放策略要求页面先有一次点击；同时开多个小镇或大模型时 1.7B TTS 与 JEV 1.5B 共用 GPU，首句可能等待数秒；音色按居民编号散列，不按性别/人设指定。

## 十、软件渲染降级与 Windows 应用壳调试（2026-12-27）

- 现象：Chrome 关闭硬件加速时 WebGL 走 SwiftShader，HD-2D 的「自动」画质从「高」开始，4096 阴影贴图每帧重画加全屏后期，1280×800 窗口（896×560 画布）实测约 7 fps，操作很卡。
- 前端优化（`frontend/town-2d/src/map/hd2d/scene.ts`、`frontend/town-shared/src/quality.ts`）：启动时用 `WEBGL_debug_renderer_info` 识别软件渲染器（SwiftShader、llvmpipe、WARP、Microsoft Basic Render Driver 等）；「自动」直接进「低」画质并提示；低档关闭太阳阴影，软件低档绕过 EffectComposer 直接 `renderer.render`，像素比压到 0.55（按窗口大小限制在约 50 万像素内），并把刷新节拍压到 30 拍/秒。实测 SwiftShader 12.3 fps（704×440 画布），画面可辨认但偏软；硬件加速路径不受影响。
- Windows 应用壳：仓库桌面壳是 `windows/`（Rust + wry/WebView2，不是 Tauri）。`windows/build.rs` 增加 MSVC 分支，自动找 Windows SDK 的 `rc.exe` 编译资源，本机可直接 `cargo build --release --locked --manifest-path windows/Cargo.toml`。实测 WebView2（Edge 159）走 RTX 2080 Ti D3D11，高画质 1920×1230 画布约 45 fps。
- 桌面调试：`stageAppBundle` 补上了 `config/jev`；本地 `resources/app/builtin-model/` 还需放 `target/builtin-model/ai00-engine.exe`，否则 JEV 显示「模型还没准备好」。测试用环境变量：`AI_TOWN_HOME=%TEMP%\town-demo-shell`、`AI_TOWN_JEV_MODEL_DIR=%LOCALAPPDATA%\ai00_engine\models\shoumenchougou`、`AI_TOWN_TTS_MODEL_DIR=C:\work\ai00-x-dev\client\.ai00-x-dev\models\tts`、`LOCALAPPDATA=%TEMP%\town-demo-local`、`WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9336`。

## 十一、录像回放页与回放语音（2026-12-27）

- 需求：「做上回放」「回放没有 TTS」。原来录像只能在「世界观 → 规则 → 录像」看列表/删除，重演页 `game.html?replay=1` 只等拍摄脚本递数据。
- 管理服务新增只读录像接口（`crates/manager/src/routes.rs`）：`GET /api/towns/<id>/recordings` 列出几卷（`host::recording::list`），`GET /api/towns/<id>/recordings/<卷>/header.json`、`.../<卷>/NNN.jsonl(.gz)`、`.../recordings/maps/<摘要>` 读文件；路径逐段校验、真实路径必须在 `recordings/` 内，不读目录外或符号链接。`scripts/replay/reel.mjs` 导出 `parseHeader`，Node 与浏览器共用；`scripts/app-bundle.mjs` 带上 `config/jev`。
- 回放页：`game.html?map=<小镇>&replay=1[&reel=<卷>]` 现在是直接观看模式（不带 `shoot=1`），`replay/boot.ts` 经管理服务读卷列表、header、录像地图和段文件（浏览器 `DecompressionStream` 解压），沿用 `replay/source.ts` 和 `replay/director.ts`。`replay/viewer.ts` 提供控制条：返回、播放/暂停、进度拖动、1/2/4/8×、切换卷；镜头用 `director` 的 `manualCamera` 模式交还地图自己的拖动/缩放/跟随。拍摄脚本改用 `&shoot=1`，保持原来的 `window.__replay.provide` 流程不变。
- 入口：「世界观 → 规则 → 录像」每卷加「回放」按钮，打开对应 `reel` 的回放页；回放页隐藏世界速度、世界观面板、道具栏、开局提示等，保留事件、角色卡、玩法和菜单（选择小镇接回选镇页）。
- 回放语音：回放页初始播放不经过玩家点击，原语音控制器要等 `pointerdown/keydown` 才出声；给 `createVoiceController` 加 `startUnlocked`（回放页打开），`gameShell`/`startGame` 传 `voiceUnlocked`。浏览器仍拦自动播放时把当前句放回队首并退回等一次手势。
- 实测（桌面 WebView2，RTX 2080 Ti）：回放 14:54 的狼人杀卷，8× 下 1 秒推进约 7.9 秒录像；暂停时间不动；拖到 10:00 跳到 D1 19:20 并继续；返回回到 `/?map=prefab-werewolf`。回放到 D1 17:00 时 `POST /api/towns/tts` 返回 200，台词依次排队合成播放。回归：`cargo fmt --all`、workspace clippy `-D warnings`、`manager` http 测试 4 项（含录像接口越权/目录外读取）、`replay-reel.test.mjs` 5 项、前端 `tsc --noEmit`、prettier 通过。
- 进度条修复：拖动时暂停、松手恢复；原来只在进度条自身监听 `pointerup`，在条外松手会一直停在拖动状态、进度条不再更新。现在加 pointer capture 和 window 的 `pointerup/pointercancel/blur` 收尾，点播放也会清掉拖动状态；进度条加宽到控制条剩余宽度（约 310px），方便拖。实测在条外松手后继续播放且进度条随播放前进。
- 回放页细节：底部事件动态抬到控制条上方（原来 480px 宽的事件条被控制条盖住一截）；录像下拉里还没写时钟的正在录/空卷显示「录像中/空录像」，不再出现「— → —」；回放页标题带「· 回放」。拖动进度条或从头重播时 `speech.reset()` 清掉正在放和排队的语音，并把目标时刻已有的发言记作新起点；同时 `stopCurrent` 会叫醒正在等 `ended` 的语音等待，避免停在 `busy` 后回放再也不出声。实测回放到 17:00 请求 `/api/towns/tts` 返回 200、实际音频 `duration 3.28s` 正常播放，拖回 16:07 再拖回 16:59 后语音重新触发且没有继续念跳过的台词。
- 文字与语音同步（用户反馈「文字显示和语音播放不搭配」）：狼人杀面板只显示最新一句发言，TTS 合成+朗读慢于发言间隔，回放继续走时文字已跳到下一句、语音还在念上一句。`createVoiceController` 暴露 `active()` / `waitingUnlock()`；回放控制条 `tick` 检测到语音在合成、播放或排队时暂停推进，状态显示「朗读中…」（浏览器拦自动播放时显示「点击画面开启语音」），念完自动继续；控制条新增「语音：开/关」按钮。实测 17:00 阿树发言时录像时间冻结在 295635 约 7.5 秒，面板停在「1 阿树 我是阿树，1号…」且 TTS 请求文本一致，念完继续到 2 号小禾再停；关掉语音后 1.5 秒推进约 1.5 秒。
- 左侧座位高亮与发言对齐（用户截图：左边高亮 6 号米拉，卡片文字和语音却是 5 号石头）：原因是 `v.turn` 已经推进到下一个在想的座位，旧代码把 `turn` 当发言者高亮。`werewolf.ts` / `swordholder.ts` 抽出 `stageLine(v)` 取卡片正在显示的那句，`seats` 用 `line.seat ?? turn` 作发言者：发言者加 `speaking` 亮绿圈，下一轮在想的 `turn` 只描浅边并写「正在想」；执剑人横幅「正在说」同步改为「轮到」。实测 17:00 阿树发言时左侧 1 阿树 `speaking`、2 小禾 `turn`+「正在想」，卡片文字与 TTS 请求均为阿树那句。
- 发言卡收起与置顶（用户反馈「语音播放完应该消失」「显示文字的层应该在最上面」）：回放控制条在语音念完、从 `heldBySpeech` 恢复推进时给 `body` 加 `replay-speech-done`，CSS 隐藏 `.ww-stage` / `.sh-stage`，下一句语音开始时移除；关掉语音或拖动进度条时不加。狼人杀/执剑人的 `.ww-hud` / `.sh-hud` 去掉整体 z-index，横幅/座位/板子单独 6，发言卡 `.ww-stage` / `.sh-stage` 设 90（高于事件条 6、顶条 7、菜单 60/61、回放控制条 80，低于提示卡 95/对话框）。实测 17:00 阿树发言时 `z-index=90`、念完 `replay-speech-done` 后卡片 `display:none`，2 号小禾开口时重新显示且文字一致。

## 十二、内置 Ai00-X 引擎与多模型选择（2026-12-28）

- 背景（用户反馈「引擎不是内置的，经常跑着说引擎连不上了，把原来那套模型变成内置可选的多个模型」）：原来 `ai00-x` 是外部本地服务，要在另一个终端跑 `pnpm engine`（`ai00-engine serve --model … --addr 127.0.0.1:8080`），没起或退出后村民请求就报网络错误并触发全镇故障暂停；而且一次只能服务一个 `--model`。
- 后端新增 `crates/host/src/ai00.rs`：沿用服务编号 `ai00-x`，显示名「内置 Ai00-X 引擎」。用应用自带的 `builtin_model_path/ai00-engine(.exe)`；模型目录依次取 `AI_TOWN_AI00_MODEL_DIR`、`config/application.json` 的 `ai00_model_dir`、默认 `%LOCALAPPDATA%\ai00_engine\models\shoumenchougou`（其它平台 `~/.local/share/ai00_engine/models/shoumenchougou`）。扫描目录里单文件 `.gguf`（跳过 `mmproj*`、`-of-` 分片），按 12 个 RWKV-7 模型的偏好顺序排，缺省优先 `rwkv7-g1n-7.2b-Q4_K_M`。`ensure()` 在世界进程首次请求时起 `ai00-engine serve --router <logs/ai00-router.toml> --addr 127.0.0.1:<空闲端口> --ctx 32768 --kv q8 --think false --no-webui --gpu --parallel 4`（进程没就绪就退出时退回 CPU，不带 `--gpu/--parallel`）；router 每个模型一节，请求的 `model` 填模型名，引擎按需加载和切换（同一时间只加载一个）。Windows 用作业对象（`process::end_with_handle`）保证世界进程退出时引擎跟着停；请求传输出错时重启引擎重试一次；模型目录变化或进程退出时下次请求自动重启。日志和 router 表放在 `AI_TOWN_LOG_DIR`（小镇的 `logs/`）；管理服务做首页连通测试时没有这个环境变量，放在用户数据目录的 `logs/`，并在 `models::check` 测完调用 `ai00::shutdown()` 停掉，避免和世界进程各占一份显存。
- 接入：`crates/host/src/llm.rs` 的 `post_completion` 遇到 `ai00-x` 调 `ai00::complete`；`settings.rs` 增加 `ai00: bool`，`check_choice` / `missing_model` / `target` / `provider_name` 识别内置引擎，新增 `default_target()` 让 `active.provider = ai00-x` 的默认模型也走内置引擎，`resident_driver.rs` 与 `settings.rs` 改用它；`models.rs` 增加 `is_local()`（`builtin`、`jev`、`ai00-x`），`views()` 动态生成只读的 `ai00-x` 条目（含 `models` 清单），保存配置时过滤本地服务商并移除旧的 `ai00-x` 条目；`config/providers.json` 删掉原来指向 `127.0.0.1:8080/v1` 的条目，`active` 仍为 `{provider: "ai00-x", model: "rwkv7-g1n-7.2b-Q4_K_M"}`。`application.rs` 增加 `ai00_model_dir` 配置与默认目录解析；`crates/manager/src/storage.rs` 的 `setup_config` 把配置里的 `ai00_model_dir` 转成绝对路径。
- 协议与前端多模型选择：`crates/protocol/src/model_config.rs` 的 `ProviderView` 增加可选 `models: Vec<String>`（空时不序列化，协议样本同步）。`frontend/town-shared/src/providers.ts` 把 `ai00-x` 改名「内置 Ai00-X 引擎」、地址留空、带 12 个模型兜底清单，`providerModel` / `modelCandidates` 优先用服务端回读的 `models`；`models/session.ts` 把带 `models` 的服务商全部列进模型选项；`settings/providerList.ts` 不把 `ai00-x` 当可编辑行，改为只读行（显示「内置 · 12 个模型」、可用模型清单和说明）；`settings/model.ts` 对 `ai00-x` 隐藏「去配置此服务」，默认模型仍可选它；`info/residentModel.ts`、`modelWait.ts` 文案改为内置引擎，不再引导去配置地址或 8080 服务。
- 实测（2026-12-28，Windows + RTX 2080 Ti，桌面应用包 `target/windows-local/AI小镇`）：管理服务 `GET /api/towns/models` 返回 `ai00-x`「内置 Ai00-X 引擎」及 12 个模型（7.2b/2.9b/1.5b/0.4b/0.1b Q4_K_M 与 Q8_0、13.3b Q4_K_M/Q8_0）；`POST /api/towns/models/test` 测 `rwkv7-g1d-0.4b-Q4_K_M` 返回 `ok:true`（3217ms）、`rwkv7-g1n-1.5b-Q4_K_M` 返回 `ok:true`（956ms，回复「收到。✿」）。默认小镇 `default-town` 5 位居民绑定 `ai00-x / rwkv7-g1n-7.2b-Q4_K_M`：旧存档里由 8080 失败留下的故障暂停点一次播放（`set_speed > 0`）后清除，世界进程自动起 `ai00-engine serve --router …\towns\default-town\logs\ai00-router.toml --addr 127.0.0.1:51724 … --gpu --parallel 4`，日志显示 1 秒加载 7.2b Q4_K_M 成功（RTX 2080 Ti，sm_75），5 路请求同时发出、20 tok/s 正常返回，页面不再出现「已暂停：连不上服务」。前端实测「设定 · 默认模型」下拉有「内置 Ai00-X 引擎」、模型名 datalist 列出全部 12 个模型、当前 `rwkv7-g1n-7.2b-Q4_K_M`、显示「本地服务，无需密钥」且隐藏「去配置此服务」；「设定 · 模型服务」显示只读行「内置 Ai00-X 引擎 · 内置 · 12 个模型 · 阿岚、阿树等 5 人在用」且无编辑/填写按钮。
- 注意：旧存档里由外部 8080 故障留下的暂停原因需要玩家点一次继续/播放才会清掉（世界重启本来也停在暂停档）；模型目录为空时角色卡/等待提示会说明把 `.gguf` 放进模型目录；同一引擎同一时间只加载一个模型，多个居民用不同模型时会按请求切换（切换会重新加载模型，首字延迟增加）。

## 十三、默认模型与模型配置排序（2026-12-28）

- 需求（用户）：页面模型配置默认 `rwkv7-g1n-1.5b-Q4_K_M`，其他 RWKV 模型也排在前面，JEV 不用选、默认都有。
- 后端：`crates/host/src/ai00.rs` 的 `DEFAULT_MODEL` 改为 `rwkv7-g1n-1.5b-Q4_K_M`，`PREFERRED` 把 1.5b Q4_K_M 提到第一（其后 7.2b/2.9b/0.4b/0.1b Q4_K_M、Q8_0、13.3b），单元测试同步；`crates/host/src/models.rs` 的 `views()` 改为本地服务在前、在线服务在后，顺序为内置 Ai00-X 引擎、JEV、内置模型、配置里的在线服务，因此所有选择列表（默认模型、角色卡、开局设置）都先列 RWKV 模型。`config/providers.json` 与打包后的 `resources/app/config/providers.json` 的 `active.model` 改为 `rwkv7-g1n-1.5b-Q4_K_M`；`scripts/ai00-engine.mjs` 调试默认模型同步改为 1.5b。
- 前端：`providers.ts` 的 ai00 兜底清单与 `defaultModel` 改为 1.5b 在前，并抽出 `choiceModels()`（有 `ProviderView.models` 就全列、当前模型排最前，否则沿用 `quickModelNames`）；`models/session.ts` 与 `launcher/settings.ts` 的「建镇用的模型」都用它，首页建镇模型下拉现在会列出全部 12 个 RWKV 模型且 1.5b 排第一，其后是其他 RWKV 模型、JEV、内置模型、在线模型。`settings/providerList.ts` 的「模型服务」页改为内置 Ai00-X 引擎、内置模型、JEV 依次在前；JEV 新增只读行（有 `jev` 服务时默认显示「内置 · 默认可用」，点详情说明本地决策头 + 1.5B、不用配置也不用默认模型里选）；首页设定「模型服务」顶部也显示内置 Ai00-X 引擎（内置 · n 个模型）与 JEV（内置 · 默认可用）只读行。
- 验证：`cargo fmt`、clippy `-D warnings`、`host`/`manager`/`protocol` 测试与前端 `tsc --noEmit`、`vite build`、变更文件 prettier 检查通过；桌面应用包重新构建并复制 `town-host.exe`、`town-manager.exe`、前端 dist 与配置后，打开首页设定与小镇设定确认默认模型为 `rwkv7-g1n-1.5b-Q4_K_M`、模型下拉/服务页顺序符合上述要求，JEV 行默认出现且只读。
