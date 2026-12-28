//! JEV 混合村民模型：决策由 RWKV-0.1B 的 mean-hidden 线性决策头给出（JEV），文字（心声、交谈台词、
//! 等待理由、整理摘要）由 RWKV-1.5B 生成。两个模型都由世界进程在本机按需起 ai00-engine 服务，
//! 退出时跟着停；服务商编号 jev，不进 providers.json，和内置模型一样由应用配置决定是否可用。
//!
//! 决策头文件在 `config/jev/heads/`（由 `scripts/jev/train_heads.py` 用真实小镇轨迹训练），
//! 题面格式与训练时一致：`System: ...\nUser: <状态>[\n候选：...]\nAssistant: {"label": "`。
//! 决策头只提出工具调用草案，动作仍由运行器走协议与世界校验；模型不可用时请求失败，不用脚本冒充。
use crate::application::{self, Application};
use agent::{
    completion::ModelError,
    conversation::{ModelReply, Role, ToolCall, Usage},
    runtime::{AgentRequest, RequestKind},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

/// 村民绑定的服务编号。不写进 providers.json：应用配好 JEV 模型目录与决策头就能选。
pub const PROVIDER: &str = "jev";
/// 给玩家看的服务名。
pub const NAME: &str = "JEV 决策 + RWKV 1.5B（本地）";
/// 模型选择里的默认模型名。
pub const MODEL: &str = "小镇决策";
const SERVER: &str = if cfg!(windows) {
    "ai00-engine.exe"
} else {
    "ai00-engine"
};
/// JEV 主干（mean-hidden，768 维）与文字模型在 `jev_model_dir` 里的文件名。
const HIDDEN_MODEL: &str = "rwkv7-g1d-0.1b-Q4_K_M.gguf";
const TEXT_MODEL: &str = "rwkv7-g1n-1.5b-Q8_0.gguf";
const TEXT_ALIAS: &str = "rwkv-1.5b";
const HIDDEN_DIM: usize = 768;
const MAX_PROMPT_TOKENS: u32 = 512;
const START_TIMEOUT: Duration = Duration::from_secs(120);
/// 1.5B 文字采样参数：实测 temp 0.55 / top_p 0.85 / top_k 40 / presence_penalty 0.15
/// 时复述示例和跑偏最少；重试换稍高温度，再不行降回低温。
const TEXT_TEMPERATURE: f64 = 0.55;
const TEXT_RETRY_TEMPERATURE: f64 = 0.75;
const TEXT_TOP_P: f64 = 0.85;
const TEXT_TOP_K: u32 = 40;
const TEXT_PRESENCE_PENALTY: f64 = 0.15;

const HEAD_INTENT: &str = "life-intent-head.json";
const HEAD_CHOICE: &str = "action-choice-head.json";
const HEAD_CHAT_OP: &str = "chat-op-head.json";

/// 生活决策的意图标签（先决定想做什么，再由候选头在匹配意图的动作里选具体哪个），与训练脚本一致。
/// `mode` 是玩法里要交的选择（投票、发言、夜里的身份行动、霜灯镇的劳动……），由观察里的玩法一栏决定。
pub const LIFE_INTENTS: [&str; 9] = [
    "eat", "rest", "work", "read", "social", "explore", "home", "wait", "mode",
];
/// 交谈轮次的操作标签。
pub const CHAT_OP_LABELS: [&str; 2] = ["say", "leave"];
/// 观察里玩法上下文的键名（和 protocol 的 GameModeContext::key 一致）。
const GAME_MODE_KEYS: [&str; 4] = ["tide", "werewolf", "swordholder", "frostlight"];

/// 服务外面套一层 sh：stdin 是连着世界进程的管道，世界进程不管怎样退出（含被强杀），管道一断就停掉
/// 服务；服务自己退出时 sh 也退出，下一次请求重新起。后台命令的 stdin 会被换成 /dev/null，所以先存到 3 号。
/// Windows 上没有 sh，服务放进一个作业，作业句柄一关就结束（process::end_with_handle）。
#[cfg(not(windows))]
const WATCH: &str = r#"exec 3<&0; "$@" 3<&- & pid=$!; (read -r _ <&3; kill $pid) & reader=$!; wait $pid; kill $reader 2>/dev/null"#;
#[cfg(target_os = "android")]
const SHELL: &str = "/system/bin/sh";
#[cfg(not(any(target_os = "android", windows)))]
const SHELL: &str = "/bin/sh";

struct Paths {
    server: PathBuf,
    hidden_model: PathBuf,
    text_model: PathBuf,
    heads_dir: PathBuf,
}

static PATHS: OnceLock<Paths> = OnceLock::new();
static HEADS: OnceLock<Heads> = OnceLock::new();

/// 一个线性决策头：`logits = weight · hidden + bias`，softmax 出概率（mean/scale 已折进权重）。
struct Head {
    labels: Vec<String>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

#[derive(Deserialize)]
struct RawHead {
    kind: String,
    labels: Vec<String>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

impl Head {
    fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("读取决策头 {} 失败：{e}", path.display()))?;
        let raw: RawHead = serde_json::from_str(&text)
            .map_err(|e| format!("解析决策头 {} 失败：{e}", path.display()))?;
        if raw.kind != "linear" {
            return Err(format!("决策头 {} 不是 linear", path.display()));
        }
        if raw.labels.is_empty()
            || raw.weight.len() != raw.labels.len()
            || raw.bias.len() != raw.labels.len()
            || raw.weight.iter().any(|row| row.len() != HIDDEN_DIM)
            || raw.weight.iter().flatten().any(|v| !v.is_finite())
            || raw.bias.iter().any(|v| !v.is_finite())
        {
            return Err(format!("决策头 {} 的维度或数值无效", path.display()));
        }
        Ok(Self {
            labels: raw.labels,
            weight: raw.weight,
            bias: raw.bias,
        })
    }

    /// 每个标签的概率（softmax）。
    fn probs(&self, hidden: &[f32]) -> Vec<f32> {
        let logits: Vec<f32> = self
            .weight
            .iter()
            .zip(&self.bias)
            .map(|(row, bias)| {
                let mut total = *bias;
                for (w, h) in row.iter().zip(hidden) {
                    total += w * h;
                }
                total
            })
            .collect();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|v| v / sum).collect()
    }

    fn index(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|l| l == label)
    }
}

struct Heads {
    intent: Head,
    choice: Head,
    chat_op: Head,
}

/// 应用配好了 JEV 模型目录和推理程序时返回 true；决策头缺失或无效时也视为不可用。
pub fn supported(app: &Application) -> bool {
    load_paths(app).is_some()
}

fn load_paths(app: &Application) -> Option<Paths> {
    let server = Path::new(&app.builtin_model_path).join(SERVER);
    let model_dir = app.jev_model_dir()?;
    let heads_dir = PathBuf::from(&app.jev_heads_path);
    if !server.is_file() || !heads_dir.is_dir() {
        return None;
    }
    let paths = Paths {
        server,
        hidden_model: model_dir.join(HIDDEN_MODEL),
        text_model: model_dir.join(TEXT_MODEL),
        heads_dir,
    };
    load_heads(&paths.heads_dir)?;
    Some(paths)
}

fn load_heads(dir: &Path) -> Option<Heads> {
    let load = |name: &str| {
        let head = Head::load(&dir.join(name)).ok()?;
        Some(head)
    };
    let intent = load(HEAD_INTENT)?;
    let choice = load(HEAD_CHOICE)?;
    let chat_op = load(HEAD_CHAT_OP)?;
    // `mode` 是后加的玩法意图：旧决策头没有它也能用，运行时按固定先验给玩法动作留位置。
    if LIFE_INTENTS
        .iter()
        .filter(|l| **l != "mode")
        .any(|l| intent.index(l).is_none())
        || CHAT_OP_LABELS.iter().any(|l| chat_op.index(l).is_none())
        || choice.labels != ["no", "yes"]
    {
        return None;
    }
    Some(Heads {
        intent,
        choice,
        chat_op,
    })
}

/// 开镇时记下推理程序、模型和决策头的位置；应用没配好时返回 false，设定里不出现 JEV 模型。
pub fn configure(app: &Application) -> bool {
    let Some(paths) = load_paths(app) else {
        return false;
    };
    let Some(heads) = load_heads(&paths.heads_dir) else {
        return false;
    };
    let _ = HEADS.set(heads);
    let _ = PATHS.set(paths);
    true
}

/// 两个模型文件都在：缺文件时用它的村民等着。每拍都问，一秒内的结果直接用。
pub fn ready() -> bool {
    static SEEN: Mutex<Option<(Instant, bool)>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((at, ready)) = *seen {
        if at.elapsed() < Duration::from_secs(1) {
            return ready;
        }
    }
    let ready = PATHS
        .get()
        .is_some_and(|p| p.hidden_model.is_file() && p.text_model.is_file());
    *seen = Some((Instant::now(), ready));
    ready
}

#[cfg(not(windows))]
type Guard = std::process::ChildStdin;
#[cfg(windows)]
type Guard = std::os::windows::io::OwnedHandle;

struct Running {
    base: String,
    child: Child,
    guard: Option<Guard>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.guard.take();
        let _ = self.child.wait();
    }
}

static HIDDEN: Mutex<Option<Running>> = Mutex::new(None);
static TEXT: Mutex<Option<Running>> = Mutex::new(None);

fn paths() -> Result<&'static Paths, ModelError> {
    PATHS
        .get()
        .ok_or_else(|| ModelError::NotSent(format!("这个版本没有配置{NAME}")))
}

fn heads() -> Result<&'static Heads, ModelError> {
    HEADS
        .get()
        .ok_or_else(|| ModelError::NotSent(format!("{NAME}的决策头没有载入")))
}

/// 0.1B mean-hidden 服务：常驻，一个请求算一次平均隐藏状态。
fn ensure_hidden() -> Result<String, ModelError> {
    let paths = paths()?;
    if !paths.hidden_model.is_file() {
        return Err(ModelError::NotSent(format!("{NAME}的决策模型文件不存在")));
    }
    let mut running = HIDDEN
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(server) = running.as_mut() {
        if matches!(server.child.try_wait(), Ok(None)) {
            return Ok(server.base.clone());
        }
    }
    *running = None;
    let server = start_hidden(paths)?;
    let base = server.base.clone();
    *running = Some(server);
    Ok(base)
}

/// 1.5B 文字服务：常驻，OpenAI 兼容 /v1/chat/completions，多槽并发由引擎调度。
fn ensure_text() -> Result<String, ModelError> {
    let paths = paths()?;
    if !paths.text_model.is_file() {
        return Err(ModelError::NotSent(format!("{NAME}的文字模型文件不存在")));
    }
    let mut running = TEXT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(server) = running.as_mut() {
        if matches!(server.child.try_wait(), Ok(None)) {
            return Ok(server.base.clone());
        }
    }
    *running = None;
    let server = start_text(paths)?;
    let base = server.base.clone();
    *running = Some(server);
    Ok(base)
}

fn forget_if_stopped(lock: &Mutex<Option<Running>>) {
    let mut running = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if running
        .as_mut()
        .is_some_and(|server| !matches!(server.child.try_wait(), Ok(None)))
    {
        *running = None;
    }
}

fn free_port() -> Result<u16, ModelError> {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|e| ModelError::NotSent(format!("找不到空闲端口：{e}")))
}

fn open_log(name: &str) -> Result<(File, File), ModelError> {
    let logs = application::log_dir();
    let path = logs.join(name);
    fs::create_dir_all(&logs)
        .and_then(|()| File::options().create(true).append(true).open(&path))
        .map_err(|e| ModelError::NotSent(format!("打不开日志 {}：{e}", path.display())))
        .and_then(|file| {
            file.try_clone()
                .map(|second| (file, second))
                .map_err(|e| ModelError::NotSent(format!("打不开日志 {}：{e}", path.display())))
        })
}

/// 起服务并等 /health；`spawn` 自己填参数并返回子进程。
fn launch(
    base: String,
    log_name: &str,
    spawn: impl FnOnce(&mut Command) -> Result<(), ModelError>,
) -> Result<Running, ModelError> {
    let (out, err) = open_log(log_name)?;
    let mut command = Command::new(&paths()?.server);
    spawn(&mut command)?;
    let mut child = crate::process::no_console(&mut command)
        .stdin(Stdio::piped())
        .stdout(out)
        .stderr(err)
        .spawn()
        .map_err(|e| ModelError::NotSent(format!("{NAME}没能启动：{e}")))?;
    #[cfg(not(windows))]
    let guard = child.stdin.take();
    #[cfg(windows)]
    let guard = match crate::process::end_with_handle(&child) {
        Ok(job) => Some(job),
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ModelError::NotSent(format!("{NAME}没能启动：{e}")));
        }
    };
    let mut server = Running { base, child, guard };
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if !matches!(server.child.try_wait(), Ok(None)) {
            return Err(ModelError::NotSent(format!(
                "{NAME}的服务退出了，详情见日志目录 {}",
                application::log_dir().display()
            )));
        }
        if ureq::get(&format!("{}/health", server.base))
            .timeout(Duration::from_secs(2))
            .call()
            .is_ok()
        {
            return Ok(server);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(ModelError::NotSent(format!(
        "{NAME}的服务 {} 秒内没有就绪",
        START_TIMEOUT.as_secs()
    )))
}

fn start_hidden(paths: &Paths) -> Result<Running, ModelError> {
    let port = free_port()?;
    launch(
        format!("http://127.0.0.1:{port}"),
        "jev-hidden.log",
        |command| {
            command
                .arg("hidden")
                .arg("--model")
                .arg(&paths.hidden_model)
                .arg("--addr")
                .arg(format!("127.0.0.1:{port}"));
            Ok(())
        },
    )
}

fn start_text(paths: &Paths) -> Result<Running, ModelError> {
    let spawn = |gpu: bool| {
        let port = free_port()?;
        let base = format!("http://127.0.0.1:{port}");
        let mut command = Command::new(&paths.server);
        command
            .arg("serve")
            .arg("--model")
            .arg(&paths.text_model)
            .arg("--alias")
            .arg(TEXT_ALIAS)
            .arg("--addr")
            .arg(format!("127.0.0.1:{port}"))
            .args(["--ctx", "8192", "--kv", "q8"])
            .args(["--think", "false", "--no-webui"]);
        if gpu {
            command.args(["--gpu", "--parallel", "8"]);
        }
        launch(base, "jev-text.log", |cmd| {
            *cmd = command;
            Ok(())
        })
    };
    match spawn(true) {
        Ok(server) => Ok(server),
        // 没有可用 GPU 时引擎开不了 --gpu：退回 CPU 再起一次
        Err(gpu) => spawn(false).map_err(|cpu| {
            ModelError::NotSent(format!(
                "{NAME}的文字服务起不来：{gpu}；改用 CPU 模式也没起来：{cpu}"
            ))
        }),
    }
}

/// POST /v1/hidden，取 768 维平均隐藏状态。
fn hidden(prompt: &str) -> Result<Vec<f32>, ModelError> {
    let base = ensure_hidden()?;
    let body = json!({"prompt": prompt, "max_tokens": MAX_PROMPT_TOKENS});
    let response = match ureq::post(&format!("{base}/v1/hidden"))
        .timeout(Duration::from_secs(60))
        .send_json(body)
    {
        Ok(response) => response,
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            return Err(ModelError::Http {
                status: code,
                detail: format!("JEV 决策头推理失败（HTTP {code}）：{detail}"),
            });
        }
        Err(ureq::Error::Transport(e)) => {
            forget_if_stopped(&HIDDEN);
            return Err(ModelError::Network(format!("JEV 决策头推理没有响应：{e}")));
        }
    };
    let value: Value = response
        .into_json()
        .map_err(|e| ModelError::Reply(format!("JEV 决策头响应不是 JSON：{e}")))?;
    let hidden: Vec<f32> = value["hidden"]
        .as_array()
        .ok_or_else(|| ModelError::Reply("JEV 决策头响应缺少 hidden".into()))?
        .iter()
        .map(|v| v.as_f64().map(|v| v as f32).unwrap_or(f32::NAN))
        .collect();
    if hidden.len() != HIDDEN_DIM || hidden.iter().any(|v| !v.is_finite()) {
        return Err(ModelError::Reply(format!(
            "JEV 决策头返回了无效的隐藏状态（{} 维）",
            hidden.len()
        )));
    }
    Ok(hidden)
}

/// 走 1.5B 文字服务的 OpenAI 兼容补全：连接测试、生成人物等通用文本请求。
pub fn complete_text(body: &Value) -> Result<Value, ModelError> {
    let base = ensure_text()?;
    let mut request = body.clone();
    request["model"] = json!(TEXT_ALIAS);
    match ureq::post(&format!("{base}/v1/chat/completions"))
        .timeout(Duration::from_secs(180))
        .send_json(request)
    {
        Ok(response) => response
            .into_json()
            .map_err(|e| ModelError::Network(format!("读取{NAME}的回复失败：{e}"))),
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            Err(ModelError::Http {
                status: code,
                detail,
            })
        }
        Err(ureq::Error::Transport(e)) => {
            forget_if_stopped(&TEXT);
            Err(ModelError::Network(format!(
                "{NAME}的文字服务没有响应：{e}"
            )))
        }
    }
}

/// 1.5B 写一段文字：多轮 few-shot（system 给身份与要求，示例轮给格式），返回清理过的单行文本。
/// 1.5B 对“只给指令”的题面容易复述题面或输出“好的，以下是…”，换温度重试，仍不合格就返回空串
/// （调用方决定留空心声还是换成保底动作）。`✿` 是它的句末标记，作为停止词。
fn write_text(
    messages: &[(&str, &str)],
    max_tokens: u32,
    max_chars: usize,
    reject: &[&str],
) -> Result<String, ModelError> {
    write_text_with(
        messages,
        max_tokens,
        max_chars,
        reject,
        &[TEXT_TEMPERATURE, TEXT_RETRY_TEMPERATURE, 0.45],
    )
}

fn write_text_with(
    messages: &[(&str, &str)],
    max_tokens: u32,
    max_chars: usize,
    reject: &[&str],
    temps: &[f64],
) -> Result<String, ModelError> {
    let messages: Vec<Value> = messages
        .iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect();
    let mut last = String::new();
    for &temperature in temps {
        let body = json!({
            "model": TEXT_ALIAS,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": TEXT_TOP_P,
            "top_k": TEXT_TOP_K,
            "presence_penalty": TEXT_PRESENCE_PENALTY,
            "stop": ["✿"],
        });
        let response = complete_text(&body)?;
        let raw = response["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| ModelError::Reply("文字模型响应缺少正文".into()))?;
        let text = clean_text(raw, max_chars);
        if !text.is_empty() && !looks_meta(&text, reject) {
            return Ok(text);
        }
        last = text;
    }
    Ok(if looks_meta(&last, reject) {
        String::new()
    } else {
        last
    })
}

/// 小模型偶尔复述题面、输出“好的，以下是…”或照抄对方刚说的话；这类文字不能进心声和台词。
fn looks_meta(text: &str, reject: &[&str]) -> bool {
    const META: [&str; 76] = [
        "情境：",
        "走过去说",
        "轮到你",
        "最近聊到",
        "最近对话",
        "直接写",
        "不超过",
        "不加引号",
        "你是小镇居民",
        "每次只回一句",
        "只知道对话",
        "正在和对方",
        "说话方式：",
        "Assistant:",
        "\"label\"",
        "好的，以下",
        "好的，这是",
        "以下是一个",
        "以下是",
        "作为一个",
        "作为AI",
        "抱歉，我无法",
        "好的，我来",
        "我想想怎么回应",
        "说一句",
        "告辞的话",
        "你想告辞",
        "决定对",
        "决定去",
        "决定前往",
        "决定接受",
        "决定等待",
        "一次只回",
        "加入交谈",
        "开始任务",
        "早啊！我去前面转转",
        "我也才来不久",
        "邻居：",
        "User:",
        "user:",
        "你是一位",
        "按照你要求",
        "按你的要求",
        "【心声",
        "心声】",
        "我决定",
        "决定先",
        "系统",
        "用户",
        "模型",
        "提示词",
        "角色扮演",
        "小说",
        "剧情",
        "示例",
        "格式",
        "指令",
        "代码",
        "函数",
        "编程",
        "英文",
        "缩写",
        "多层",
        "我会说",
        "现在轮到",
        "请说",
        "刚才：",
        "刚才已经有人",
        "座位：",
        "目标：",
        "玩法：",
        "上次：",
        "你的身份是",
        "你可以表明",
        "你可以先隐藏",
        "不照抄",
    ];
    let text = text.trim();
    if text.is_empty() || META.iter().any(|m| text.contains(m)) {
        return true;
    }
    // 冒号只收正常的台词用法；“我说：”“心想：”这类提示语和以冒号结尾的半句不收。
    if text.ends_with('：')
        || text.ends_with(':')
        || text.contains("说：")
        || text.contains("说:")
        || text.contains("道：")
    {
        return true;
    }
    let starts: [&str; 14] = [
        "好的",
        "这是",
        "以下",
        "抱歉",
        "让我",
        "好，我来",
        "好，这是",
        "好，现在",
        "好，你现在",
        "现在",
        "D1 ",
        "我正在D",
        "【",
        "-",
    ];
    if starts.iter().any(|s| text.starts_with(s)) {
        return true;
    }
    // 省略号、Markdown 符号、引号和连续三个以上英文字母（整句英文、JSON、模型自言自语）都不收。
    if text.contains(|c: char| {
        matches!(
            c,
            '…' | '*' | '`' | '#' | '→' | '{' | '}' | '|' | '"' | '“' | '”' | '·'
        )
    }) {
        return true;
    }
    let mut letters = 0;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            letters += 1;
            if letters >= 3 {
                return true;
            }
        } else {
            letters = 0;
        }
    }
    // 同一段 6 字以上的话重复说两遍（小模型常把示例和答案拼在一起）。
    let chars: Vec<char> = text.chars().collect();
    if chars.len() >= 12 {
        for start in 0..chars.len().saturating_sub(5) {
            let gram: String = chars[start..start + 6].iter().collect();
            if chars[start + 6..]
                .windows(6)
                .any(|window| window.iter().collect::<String>() == gram)
            {
                return true;
            }
        }
    }
    reject.iter().any(|r| !r.is_empty() && text.contains(r))
}

/// 去掉 1.5B 输出里的结束标记、引号、换行和“我会说：”“（望向…）”这类叙述前缀，只留一句。
fn clean_text(raw: &str, max_chars: usize) -> String {
    let mut text = raw.replace('✿', "");
    if let Some(line) = text.lines().map(str::trim).find(|line| !line.is_empty()) {
        text = line.to_string();
    }
    let trim_quotes = |value: &str| {
        value
            .trim()
            .trim_matches(|c| matches!(c, '"' | '“' | '”' | '「' | '」' | '『' | '』' | '\''))
            .trim()
            .to_string()
    };
    text = trim_quotes(&text);
    for _ in 0..2 {
        // 动作描写：（望向街道）…… / (silent)...
        if let Some(rest) = text.strip_prefix('（').or_else(|| text.strip_prefix('(')) {
            if let Some((index, ch)) = rest.char_indices().find(|(_, c)| *c == '）' || *c == ')') {
                if index <= 30 {
                    text = trim_quotes(&rest[index + ch.len_utf8()..]);
                    continue;
                }
            }
        }
        // 叙述前缀：我会说：… / 现在轮到我：… / 心里想：…
        if let Some((index, ch)) = text
            .char_indices()
            .rev()
            .find(|(_, c)| *c == '：' || *c == ':')
        {
            let prefix = &text[..index];
            let rest = text[index + ch.len_utf8()..].trim();
            let narration = [
                "说", "道", "问", "答", "请", "现在", "台词", "开口", "回应", "表态", "笑", "想",
            ]
            .iter()
            .any(|key| prefix.contains(key));
            if narration && prefix.chars().count() <= 16 && !rest.is_empty() {
                text = trim_quotes(rest);
                continue;
            }
        }
        break;
    }
    if text.chars().count() > max_chars {
        text.chars().take(max_chars).collect::<String>() + "…"
    } else {
        text
    }
}

// ---------- 题面模板：训练脚本与运行时共用 ----------

const SYSTEM_INTENT: &str = "你是小镇居民的决策器。根据状态判断下一步最想做什么，只输出一个标签。";
const SYSTEM_CHOICE: &str =
    "你是小镇居民的决策器。判断候选动作是否适合当前状态，只输出 yes 或 no。";
const SYSTEM_CHAT_OP: &str =
    "你是小镇居民交谈时的决策器。根据对话判断这一轮该继续说话还是告辞，只输出一个标签。";
const LABEL_PREFIX: &str = "\nAssistant: {\"label\": \"";

pub fn intent_prompt(state: &str) -> String {
    format!("System: {SYSTEM_INTENT}\nUser: {state}{LABEL_PREFIX}")
}

/// 候选头题面：候选放在状态前后各一次，平均隐藏状态里候选的权重才够。
pub fn choice_prompt(state: &str, candidate: &str) -> String {
    format!("System: {SYSTEM_CHOICE}\nUser: 候选：{candidate}\n{state}\n候选：{candidate}{LABEL_PREFIX}")
}

pub fn chat_op_prompt(state: &str) -> String {
    format!("System: {SYSTEM_CHAT_OP}\nUser: {state}{LABEL_PREFIX}")
}

// ---------- 从请求里还原当前状态 ----------

/// 一个请求里能还原出的状态：观察字段按消息顺序合并，后面的增量观察覆盖前面的同名字段。
#[derive(Default, Clone)]
pub struct View {
    pub actor_id: String,
    pub name: String,
    pub intro: String,
    pub persona: String,
    pub speaking: String,
    pub clock: String,
    pub locale: String,
    pub location: String,
    pub current: String,
    pub needs: Vec<(String, f64, String)>,
    pub limitation: String,
    pub weather: String,
    pub exposure: String,
    pub activity: String,
    pub goals: Vec<Value>,
    pub pending: bool,
    pub props: Vec<Value>,
    pub inventory: Vec<Value>,
    pub people: Vec<Value>,
    pub nearby_chats: Vec<Value>,
    pub events: Vec<Value>,
    pub interactions: Vec<Value>,
    pub last_tool: Option<(String, Value)>,
    pub chat: Option<Value>,
    pub known_places: Vec<Value>,
    pub home: String,
    /// 开着的玩法给这个人看的上下文：键名（tide/werewolf/swordholder/frostlight）和原样内容。
    pub game_mode: Option<(String, Value)>,
    /// 请求里 mode_action 工具给这个人的说明；没有这件工具时为 None。
    pub mode_tool: Option<String>,
}

fn merge_fields(
    target: &mut serde_json::Map<String, Value>,
    fields: &serde_json::Map<String, Value>,
) {
    for key in fields.keys().filter(|key| !key.ends_with("_source")) {
        target.remove(&format!("{key}_source"));
    }
    for (key, value) in fields {
        target.insert(key.clone(), value.clone());
    }
}

fn text_of(value: Option<&Value>) -> String {
    value
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn truncate_chars(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() > max {
        text.chars().take(max).collect::<String>()
    } else {
        text.to_string()
    }
}

/// 从请求还原状态：人设与地图取自 system，观察、目标、交谈和工具回执按顺序合并。
pub fn view_of(request: &AgentRequest) -> View {
    let mut view = View {
        actor_id: request.actor_id.clone(),
        ..Default::default()
    };
    if let Some(system) = request.messages.iter().find(|m| m.role == Role::System) {
        let content = &system.content;
        if let Some((_, persona)) = content.split_once("人设与已知公共知识：\n") {
            view.persona = persona.trim().to_string();
            for line in persona.lines() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("# ") {
                    if view.name.is_empty() {
                        view.name = rest.trim().to_string();
                    }
                }
                if let Some((_, rest)) = line.split_once("姓名：") {
                    if view.name.is_empty() {
                        view.name = rest.trim().to_string();
                    }
                }
                if let Some((_, rest)) = line.split_once("一句话介绍：") {
                    view.intro = rest.trim().to_string();
                }
                if let Some((_, rest)) = line.split_once("说话方式：") {
                    view.speaking = rest.trim().to_string();
                }
            }
        }
        if let Some((_, map)) = content.rsplit_once("\n\n已知地图：\n") {
            if let Ok(map) = serde_json::from_str::<Value>(map) {
                view.home = text_of(map.get("home"));
                if let Some(places) = map["known_places"].as_array() {
                    view.known_places = places.clone();
                }
            }
        }
    }
    let mut observation = serde_json::Map::new();
    let mut state = serde_json::Map::new();
    let mut chat = serde_json::Map::new();
    let mut call_names: BTreeMap<String, String> = BTreeMap::new();
    let mut observation_stale = false;
    let mut goals_stale = false;
    let mut pending = false;
    for message in &request.messages {
        match message.role {
            Role::Assistant => {
                for call in &message.calls {
                    call_names.insert(call.id.clone(), call.name.clone());
                }
            }
            Role::User => {
                let Ok(value) = serde_json::from_str::<Value>(&message.content) else {
                    continue;
                };
                if let Some(fields) = value["observation"].as_object() {
                    merge_fields(&mut observation, fields);
                    observation_stale = false;
                    pending = false;
                }
                for key in ["goals", "goals_source"] {
                    if let Some(field) = value.get(key) {
                        if key == "goals" {
                            state.remove("goals_source");
                            goals_stale = false;
                        }
                        state.insert(key.into(), field.clone());
                    }
                }
                if let Some(field) = value.get("pending_operations") {
                    pending = field.as_array().is_some_and(|items| !items.is_empty());
                }
                for key in [
                    "identity",
                    "clock",
                    "location",
                    "needs",
                    "body",
                    "environment",
                    "people_here",
                    "nearby_chats",
                    "events",
                    "interactions",
                ] {
                    if let Some(field) = value.get(key) {
                        state.insert(key.into(), field.clone());
                    }
                }
                // 整理轮次的 user 消息用 resident_identity 标明记忆主人。
                if let Some(identity) = value.get("resident_identity") {
                    state.insert("identity".into(), identity.clone());
                }
                if let Some(fields) = value["chat"].as_object() {
                    let entries = fields.get("entries").cloned();
                    let new_entries = fields.get("new_entries").and_then(Value::as_array).cloned();
                    let selected: serde_json::Map<String, Value> = fields
                        .iter()
                        .filter(|(key, _)| {
                            matches!(
                                key.as_str(),
                                "id" | "elapsed_minutes"
                                    | "lines"
                                    | "turn"
                                    | "members"
                                    | "status"
                                    | "kind"
                                    | "partner"
                                    | "proposal"
                                    | "initiator"
                                    | "locale"
                            )
                        })
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect();
                    merge_fields(&mut chat, &selected);
                    if let Some(entries) = entries {
                        chat.insert("entries".into(), entries);
                    }
                    if let Some(new_entries) = new_entries.filter(|items| !items.is_empty()) {
                        let list = chat.entry("entries").or_insert_with(|| json!([]));
                        if let Some(list) = list.as_array_mut() {
                            list.extend(new_entries);
                        }
                    }
                }
            }
            Role::Tool => {
                let Ok(value) = serde_json::from_str::<Value>(&message.content) else {
                    continue;
                };
                let name = message
                    .call_id
                    .as_ref()
                    .and_then(|id| call_names.get(id))
                    .cloned()
                    .unwrap_or_default();
                if value["ok"] == true && name == "observe" {
                    if let Some(fields) = value["result"]
                        .as_object()
                        .filter(|fields| fields.contains_key("locale"))
                    {
                        observation = fields.clone();
                        observation_stale = false;
                    }
                } else if (matches!(name.as_str(), "run_actions" | "mode_action")
                    && value.get("group").is_some())
                    || (value["ok"] == true
                        && matches!(
                            name.as_str(),
                            "run_actions"
                                | "mode_action"
                                | "wait_for"
                                | "interact"
                                | "offer_invitation"
                                | "reply_invitation"
                        ))
                {
                    observation_stale = true;
                }
                if value["ok"] == true && name == "set_goal" {
                    goals_stale = true;
                }
                view.last_tool = Some((name, value));
            }
            Role::System => {}
        }
    }
    if observation_stale {
        observation.clear();
    }
    if goals_stale {
        state.remove("goals");
        state.remove("goals_source");
    }
    let observed = |key: &str| observation.get(key).or_else(|| state.get(key));
    if let Some(identity) = state.get("identity") {
        if let Some(name) = identity["name"].as_str() {
            view.name = name.to_string();
        }
        if let Some(id) = identity["id"].as_str() {
            view.actor_id = id.to_string();
        }
    }
    view.clock = text_of(observed("clock"));
    view.locale = text_of(observation.get("locale"));
    view.location = text_of(observed("location"));
    view.current = format_current(observation.get("current"));
    view.needs = parse_needs(observed("needs"));
    view.limitation = parse_limitation(observed("body"));
    if let Some(environment) = observed("environment") {
        view.weather = match environment["weather"]["kind"].as_str() {
            Some("clear") => "晴".into(),
            Some("rain") => "雨".into(),
            Some("snow") => "雪".into(),
            Some("storm") => "雷暴".into(),
            Some("fog") => "雾".into(),
            Some("wind") => "风".into(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        view.exposure = match environment["exposure"].as_str() {
            Some("indoor") => "室内".into(),
            Some("outdoor") => "室外".into(),
            _ => String::new(),
        };
        if environment["activity"]["allowed"] == false {
            view.activity = "不能活动".into();
        }
    }
    if let Some(goals) = state.get("goals").and_then(Value::as_array) {
        view.goals = goals.clone();
    }
    view.pending = pending;
    view.props = observation
        .get("visible_props")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    view.inventory = observation
        .get("inventory")
        .and_then(|inventory| inventory.get("slots"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    view.people = observed("people_here")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    view.nearby_chats = observed("nearby_chats")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    view.events = observed("events")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    view.interactions = observed("interactions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(places) = observation.get("known_places").and_then(Value::as_array) {
        view.known_places = places.clone();
    }
    view.game_mode = GAME_MODE_KEYS.iter().find_map(|key| {
        observation
            .get(*key)
            .filter(|value| value.is_object())
            .map(|value| (key.to_string(), value.clone()))
    });
    view.mode_tool = request
        .tools
        .iter()
        .find(|tool| tool["function"]["name"] == "mode_action")
        .and_then(|tool| tool["function"]["description"].as_str())
        .map(str::to_string);
    if let Some(exits) = observation.get("exits").and_then(Value::as_array) {
        for exit in exits {
            let Some(to) = exit["to"].as_str() else {
                continue;
            };
            if view
                .known_places
                .iter()
                .any(|place| place["id"].as_str() == Some(to))
            {
                continue;
            }
            let name = exit["name"].as_str().filter(|n| !n.is_empty());
            view.known_places.push(json!({
                "id": to,
                "name": name.unwrap_or_else(|| exit["way"].as_str().unwrap_or(to)),
                "verbs": [],
            }));
        }
    }
    if !chat.is_empty() {
        view.chat = Some(Value::Object(chat));
    }
    view
}

fn format_current(current: Option<&Value>) -> String {
    let Some(current) = current.filter(|v| v.is_object()) else {
        return String::new();
    };
    let verb = current["verb"].as_str().unwrap_or_default();
    if verb.is_empty() || verb == "停留" {
        return String::new();
    }
    match current["remaining"].as_str() {
        Some(remaining) if !remaining.is_empty() => format!("{verb}（{remaining}）"),
        _ => verb.to_string(),
    }
}

fn parse_needs(needs: Option<&Value>) -> Vec<(String, f64, String)> {
    needs
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let need = item["need"].as_str()?.to_string();
                    let value = item["value"].as_f64()?;
                    let band = item["band"].as_str().unwrap_or("steady");
                    let text = if band == "steady" {
                        String::new()
                    } else {
                        truncate_chars(item["text"].as_str().unwrap_or_default(), 8)
                    };
                    Some((need, value, text))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_limitation(body: Option<&Value>) -> String {
    let limitation = body
        .and_then(|b| b["limitation"].as_str())
        .unwrap_or_default();
    if limitation.is_empty() || limitation == "可正常活动" {
        String::new()
    } else {
        limitation.to_string()
    }
}

/// 生活决策的紧凑状态：人设、时钟地点、需要、目标、上次结果、这里能做什么、身边人、事件。
/// 意图头与候选头共用这一段；候选头在末尾追加候选动作。
pub fn life_state_text(view: &View) -> String {
    let mut parts = Vec::new();
    let mut who = view.name.clone();
    if !view.intro.is_empty() {
        who.push_str(&format!("（{}）", truncate_chars(&view.intro, 20)));
    }
    if !who.is_empty() {
        parts.push(who);
    }
    let mut where_now = view.clock.clone();
    if !view.location.is_empty() {
        where_now.push_str(&format!("在{}", view.location));
    }
    if !where_now.is_empty() {
        parts.push(where_now);
    }
    if !view.current.is_empty() {
        parts.push(format!("当前：{}", truncate_chars(&view.current, 20)));
    }
    if view.pending {
        parts.push("有未完成动作".into());
    }
    if !view.needs.is_empty() {
        let needs: Vec<String> = view
            .needs
            .iter()
            .map(|(need, value, note)| {
                if note.is_empty() {
                    format!("{need}{value:.0}")
                } else {
                    format!("{need}{value:.0}({note})")
                }
            })
            .collect();
        parts.push(needs.join(" "));
    }
    if !view.limitation.is_empty() {
        parts.push(format!("身体：{}", truncate_chars(&view.limitation, 16)));
    }
    let mut env: Vec<String> = [view.weather.as_str(), view.exposure.as_str()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    if !view.activity.is_empty() {
        env.push(view.activity.clone());
    }
    if !env.is_empty() {
        parts.push(env.join("，"));
    }
    let goals: Vec<String> = view
        .goals
        .iter()
        .filter_map(|goal| {
            let title = goal["title"].as_str()?.trim();
            if title.is_empty() {
                return None;
            }
            let mark = match goal["status"].as_str() {
                Some("completed") => "（已完成）",
                Some("paused") => "（暂停）",
                Some("failed") => "（失败）",
                Some("abandoned") => "（放弃）",
                _ => "",
            };
            let want = (goal["condition"]["kind"].as_str() == Some("action"))
                .then(|| goal["condition"]["verb"].as_str())
                .flatten()
                .filter(|verb| !verb.is_empty());
            let want = want
                .map(|verb| format!("（想做：{}）", truncate_chars(verb, 8)))
                .unwrap_or_default();
            Some(format!("{}{want}{mark}", truncate_chars(title, 28)))
        })
        .take(2)
        .collect();
    if !goals.is_empty() {
        parts.push(format!("目标：{}", goals.join("；")));
    }
    if let Some(mode) = game_mode_text(view) {
        parts.push(format!("玩法：{mode}"));
    }
    if let Some((name, value)) = &view.last_tool {
        if let Some(summary) = tool_summary(name, value) {
            parts.push(format!("上次：{}", truncate_chars(&summary, 32)));
        }
    }
    let mut verbs: Vec<&str> = Vec::new();
    for prop in &view.props {
        for verb in prop["verbs"].as_array().into_iter().flatten() {
            // 补给用完（remaining 为 0）的动作不再列出来，免得一直挑它被世界退回。
            if verb["remaining"].as_f64().is_some_and(|left| left <= 0.0) {
                continue;
            }
            if let Some(label) = verb["verb"].as_str().filter(|v| !v.is_empty()) {
                if !verbs.contains(&label) {
                    verbs.push(label);
                }
            }
        }
    }
    for slot in &view.inventory {
        for label in slot["actions"].as_array().into_iter().flatten() {
            if let Some(label) = label.as_str().filter(|v| !v.is_empty()) {
                if !verbs.contains(&label) {
                    verbs.push(label);
                }
            }
        }
    }
    parts.push(if verbs.is_empty() {
        "这里可做：无".into()
    } else {
        format!(
            "这里可做：{}",
            verbs
                .iter()
                .take(10)
                .map(|v| truncate_chars(v, 8))
                .collect::<Vec<_>>()
                .join("、")
        )
    });
    let occupied: Vec<String> = view
        .props
        .iter()
        .filter_map(|prop| prop["in_use"].as_str().filter(|s| !s.is_empty()))
        .take(2)
        .map(|s| truncate_chars(s, 14))
        .collect();
    if !occupied.is_empty() {
        parts.push(format!("占用：{}", occupied.join("；")));
    }
    let items: Vec<String> = view
        .inventory
        .iter()
        .take(4)
        .map(|slot| {
            let name = slot["name"].as_str().unwrap_or("物品");
            let quantity = slot["quantity"].as_u64().unwrap_or(1);
            format!("{name}×{quantity}")
        })
        .collect();
    if !items.is_empty() {
        parts.push(format!("随身：{}", items.join("；")));
    }
    let people: Vec<&str> = view
        .people
        .iter()
        .filter_map(|person| person["name"].as_str())
        .take(5)
        .collect();
    parts.push(if people.is_empty() {
        "身边：无".into()
    } else {
        format!("身边：{}", people.join("、"))
    });
    let invitations: Vec<String> = view
        .interactions
        .iter()
        .filter(|item| item["status"].as_str() == Some("offered"))
        .filter_map(|item| {
            let partner = item["partner"].as_str()?;
            if partner != view.actor_id {
                return None;
            }
            let initiator = item["initiator"].as_str()?;
            let name = view
                .people
                .iter()
                .find(|person| person["id"].as_str() == Some(initiator))
                .and_then(|person| person["name"].as_str())
                .unwrap_or(initiator);
            let kind = item["kind"]["kind"].as_str().unwrap_or("talk");
            Some(format!(
                "{name}的{}邀请",
                if kind == "talk" { "交谈" } else { kind }
            ))
        })
        .take(2)
        .collect();
    if !invitations.is_empty() {
        parts.push(format!("收到{}", invitations.join("、")));
    }
    if !view.nearby_chats.is_empty() {
        parts.push("附近有交谈".into());
    }
    let events: Vec<String> = view
        .events
        .iter()
        .rev()
        .filter_map(|event| event["text"].as_str())
        .filter(|text| !text.trim().is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|text| truncate_chars(text, 22))
        .collect();
    if !events.is_empty() {
        parts.push(format!("事件：{}", events.join("；")));
    }
    parts.join("。")
}

/// 玩法上下文压成一小段话放进状态（512 token 的题面要省着用）。
pub fn game_mode_text(view: &View) -> Option<String> {
    let (key, ctx) = view.game_mode.as_ref()?;
    let field = |name: &str| ctx[name].as_str().unwrap_or("").trim();
    let mut parts: Vec<String> = Vec::new();
    match key.as_str() {
        "tide" => {
            for (name, limit) in [
                ("goal", 64),
                ("notice", 30),
                ("standing", 30),
                ("flare", 24),
            ] {
                let value = field(name);
                if !value.is_empty() {
                    parts.push(truncate_chars(value, limit));
                }
            }
        }
        "werewolf" | "swordholder" => {
            for (name, limit) in [("phase", 22), ("me", 24), ("goal", 34), ("now", 44)] {
                let value = field(name);
                if !value.is_empty() {
                    parts.push(truncate_chars(value, limit));
                }
            }
            let actions: Vec<&str> = ctx["actions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            if !actions.is_empty() {
                parts.push(format!("可交：{}", actions.join("/")));
            }
            let seats = field("seats");
            if !seats.is_empty() {
                parts.push(format!("座位：{}", truncate_chars(seats, 70)));
            }
            let recent: Vec<String> = ctx["today"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .rev()
                .take(2)
                .map(|line| truncate_chars(line, 26))
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if !recent.is_empty() {
                parts.push(format!("刚才：{}", recent.join("；")));
            }
            let known: Vec<String> = ctx["known"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .rev()
                .take(2)
                .map(|line| truncate_chars(line, 26))
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if !known.is_empty() {
                parts.push(format!("已知：{}", known.join("；")));
            }
        }
        "frostlight" => {
            for (name, limit) in [("phase", 16), ("me", 22), ("now", 36), ("goal", 34)] {
                let value = field(name);
                if !value.is_empty() {
                    parts.push(truncate_chars(value, limit));
                }
            }
            let acts: Vec<String> = ctx["actions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter_map(mode_action_args)
                .map(|args| mode_args_label(&args))
                .collect();
            if !acts.is_empty() {
                parts.push(format!("可做：{}", acts.join("、")));
            }
            let resources = field("resources");
            if !resources.is_empty() {
                parts.push(format!("资源：{}", truncate_chars(resources, 48)));
            }
        }
        _ => {}
    }
    let text = parts.join("。");
    (!text.is_empty()).then(|| truncate_chars(&text, 130))
}

/// 霜灯镇玩法上下文 actions 里 `mode_action({...})` 的参数部分。
fn mode_action_args(line: &str) -> Option<Value> {
    let start = line.find("mode_action(")? + "mode_action(".len();
    let rest = &line[start..];
    let end = rest.find(')')?;
    serde_json::from_str::<Value>(&rest[..end]).ok()
}

fn mode_args_label(args: &Value) -> String {
    match (
        args["action"].as_str().unwrap_or(""),
        args["target"].as_str(),
    ) {
        ("work", Some(target)) => format!("work {target}"),
        (action, Some(target)) => format!("{action} {target}"),
        (action, None) => action.to_string(),
    }
}

/// 座位表（狼人杀/执剑人之夜上下文里的 seats 字符串）里的一行。
#[derive(Debug, Clone)]
struct SeatInfo {
    number: String,
    name: String,
    role: String,
    alive: bool,
    me: bool,
}

fn parse_seats(ctx: &Value) -> Vec<SeatInfo> {
    let Some(seats) = ctx["seats"].as_str() else {
        return Vec::new();
    };
    seats
        .split(" · ")
        .filter_map(|part| {
            let part = part.trim();
            let digits: String = part.chars().take_while(char::is_ascii_digit).collect();
            if digits.is_empty() {
                return None;
            }
            let rest = part[digits.len()..].trim();
            let (name, note) = match rest.find('（') {
                Some(index) => {
                    let note = rest[index..].trim_matches(|c| c == '（' || c == '）');
                    (&rest[..index], note)
                }
                None => (rest, ""),
            };
            let alive = !["被放逐", "夜里倒下", "倒下了", "被猎人带走", "不在了"]
                .iter()
                .any(|mark| note.contains(mark));
            let role = note
                .split(['，', ','])
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            Some(SeatInfo {
                number: digits,
                name: name.trim().to_string(),
                role,
                alive,
                me: note.contains("你"),
            })
        })
        .collect()
}

fn seat_text(seat: &SeatInfo) -> String {
    if seat.name.is_empty() {
        format!("{}号", seat.number)
    } else {
        format!("{}号 {}", seat.number, seat.name)
    }
}

/// 霜灯镇上下文 resources 里的一个数：`建材 6.0`、`保温0级` 这类。
fn frostlight_number(ctx: &Value, key: &str) -> Option<f64> {
    let text = ctx["resources"].as_str()?;
    let start = text.find(key)? + key.len();
    let digits: String = text[start..]
        .trim_start_matches([' ', '：', ':'])
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    digits.parse().ok()
}

/// 玩法动作的候选：狼人杀/执剑人之夜按上下文 actions 和座位表展开，霜灯镇按可交付的工作展开。
/// 没有 mode_action 工具、玩法不允许交选择或没有可交的动作时为空。
pub fn mode_candidates(view: &View) -> Vec<Candidate> {
    let Some((key, ctx)) = view.game_mode.as_ref() else {
        return Vec::new();
    };
    if view.mode_tool.is_none() {
        return Vec::new();
    }
    let mut list = Vec::new();
    let mut push = |text: String, action: &str, target: Option<&str>| {
        let candidate = Candidate {
            text,
            action: CandidateAction::ModeAction {
                action: action.to_string(),
                target: target.map(str::to_string),
            },
        };
        if !list
            .iter()
            .any(|existing: &Candidate| existing.action == candidate.action)
        {
            list.push(candidate);
        }
    };
    match key.as_str() {
        "werewolf" | "swordholder" => {
            let seats = parse_seats(ctx);
            let others: Vec<&SeatInfo> = seats.iter().filter(|s| s.alive && !s.me).collect();
            let candidates: Vec<&SeatInfo> = seats
                .iter()
                .filter(|s| s.alive && s.role.contains("候选人"))
                .collect();
            let actions: Vec<String> = ctx["actions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            let phase = ctx["phase"].as_str().unwrap_or("");
            let now = ctx["now"].as_str().unwrap_or("");
            for action in actions {
                match action.as_str() {
                    "speak" => {
                        let text = if phase.contains("遗言") {
                            "留遗言说话"
                        } else {
                            "发言说话"
                        };
                        push(text.into(), "speak", None);
                    }
                    "pass" => push("这一步放弃".into(), "pass", None),
                    "abstain" => push("弃票".into(), "abstain", None),
                    "vote" => {
                        // 狼人杀平票重投时 now 写着只能投哪几位。
                        let tied: Vec<&SeatInfo> = if key == "werewolf" && now.contains("只能投")
                        {
                            others
                                .iter()
                                .copied()
                                .filter(|seat| {
                                    now.contains(&format!("{} 号 {}", seat.number, seat.name))
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let targets = if key == "swordholder" && !candidates.is_empty() {
                            candidates.clone()
                        } else if !tied.is_empty() {
                            tied
                        } else {
                            others.clone()
                        };
                        for seat in targets {
                            push(
                                format!("投票给{}", seat_text(seat)),
                                "vote",
                                Some(&seat.number),
                            );
                        }
                    }
                    "appoint" => {
                        // 平票时 now 里写着只能从哪几位里指定；认不出来时退回全部候选人。
                        let tied: Vec<&SeatInfo> = candidates
                            .iter()
                            .copied()
                            .filter(|seat| {
                                now.contains(&format!("{} 号", seat.number))
                                    || now.contains(&format!("{}号", seat.number))
                            })
                            .collect();
                        let targets = if tied.is_empty() {
                            candidates.clone()
                        } else {
                            tied
                        };
                        for seat in targets {
                            push(
                                format!("指定{}接任", seat_text(seat)),
                                "appoint",
                                Some(&seat.number),
                            );
                        }
                    }
                    "kill" => {
                        // known 里「狼人同伴：…」列出的同伴不能刀。
                        let mates: Vec<&str> = ctx["known"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(Value::as_str)
                            .filter_map(|line| line.strip_prefix("狼人同伴："))
                            .collect();
                        for seat in &others {
                            let label = format!("{} 号 {}", seat.number, seat.name);
                            if mates.iter().any(|list| list.contains(&label)) {
                                continue;
                            }
                            push(format!("刀{}", seat_text(seat)), "kill", Some(&seat.number));
                        }
                    }
                    "check" => {
                        for seat in &others {
                            push(
                                format!("查验{}", seat_text(seat)),
                                "check",
                                Some(&seat.number),
                            );
                        }
                    }
                    "guard" => {
                        // 不能连着两夜守同一人：上一夜守护的人在 known 里有记录。
                        let last: Option<String> = phase
                            .strip_prefix("第 ")
                            .and_then(|rest| rest.strip_suffix(" 夜"))
                            .and_then(|n| n.trim().parse::<u32>().ok())
                            .and_then(|night| {
                                let prefix = format!("第 {} 夜守护 ", night.saturating_sub(1));
                                ctx["known"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .filter_map(Value::as_str)
                                    .find_map(|line| line.strip_prefix(&prefix))
                                    .map(str::to_string)
                            });
                        for seat in &others {
                            if last.as_deref().is_some_and(|prev| {
                                prev.starts_with(&format!("{} 号 {}", seat.number, seat.name))
                            }) {
                                continue;
                            }
                            push(
                                format!("守护{}", seat_text(seat)),
                                "guard",
                                Some(&seat.number),
                            );
                        }
                    }
                    "poison" => {
                        for seat in &others {
                            push(
                                format!("毒{}", seat_text(seat)),
                                "poison",
                                Some(&seat.number),
                            );
                        }
                    }
                    "shoot" => {
                        for seat in &others {
                            push(
                                format!("开枪带走{}", seat_text(seat)),
                                "shoot",
                                Some(&seat.number),
                            );
                        }
                    }
                    "save" => push("用解药".into(), "save", None),
                    "press" => push("按下开关".into(), "press", None),
                    "hold" => push("不按开关".into(), "hold", None),
                    _ => {}
                }
            }
        }
        "frostlight" => {
            // 建材不够 8 或保温已满时施工会被内核拒绝；食物不够 2 时照护同理。
            let materials = frostlight_number(ctx, "建材").unwrap_or(f64::INFINITY);
            let food = frostlight_number(ctx, "食物").unwrap_or(f64::INFINITY);
            let insulation = frostlight_number(ctx, "保温").unwrap_or(0.0);
            for args in ctx["actions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter_map(mode_action_args)
            {
                let action = args["action"].as_str().unwrap_or("");
                let target = args["target"].as_str();
                let text = match (action, target) {
                    ("work", Some("fuel")) => "领燃料运输工作（采集并交付燃料）".to_string(),
                    ("work", Some("food")) => "领粮食运输工作（采集并交付食物）".to_string(),
                    ("work", Some("materials")) => "领建材运输工作（采集并交付建材）".to_string(),
                    ("build", _) if materials >= 8.0 && insulation < 3.0 => {
                        "做保温施工（消耗8建材，保温+1）".to_string()
                    }
                    ("tend", _) if food >= 2.0 => "做照护（消耗2食物，缓解不满与绝望）".to_string(),
                    ("build", _) | ("tend", _) => continue,
                    ("work", Some(other)) => format!("领工作：{other}"),
                    _ => continue,
                };
                push(text, action, target);
            }
        }
        _ => {}
    }
    list
}

/// 敲过钟的议事阶段先走到广场：不要求会去，发言轮到自己却不在场会被跳过。
fn gather_move(view: &View) -> Option<Candidate> {
    let (key, ctx) = view.game_mode.as_ref()?;
    if key != "werewolf" && key != "swordholder" {
        return None;
    }
    let phase = ctx["phase"].as_str().unwrap_or("");
    if !phase.contains("敲过钟") {
        return None;
    }
    let place = view.known_places.iter().find(|place| {
        let name = place["name"].as_str().unwrap_or("");
        name.contains("广场") || name.contains("议事")
    })?;
    let id = place["id"].as_str().filter(|id| !id.is_empty())?;
    if id == view.locale {
        return None;
    }
    Some(Candidate {
        text: format!("前往{}", place["name"].as_str().unwrap_or(id)),
        action: CandidateAction::Move {
            locale: id.to_string(),
        },
    })
}

/// 上次工具回执的一句话摘要：失败给原因，成功给变化。
fn tool_summary(name: &str, value: &Value) -> Option<String> {
    if value["ok"] == false {
        if let Some(error) = value["error"].as_str().filter(|s| !s.is_empty()) {
            return Some(format!("失败，{}", truncate_chars(error, 30)));
        }
        if let Some(results) = value["group"]["results"].as_array() {
            if let Some(result) = results
                .iter()
                .find(|r| r["status"].as_str() == Some("failed"))
            {
                let verb = result["verb"].as_str().unwrap_or(name);
                let reason = result["reason"].as_str().unwrap_or("没有成功");
                return Some(format!("{}失败，{}", verb, truncate_chars(reason, 24)));
            }
        }
        return Some(format!("{name}失败"));
    }
    if let Some(results) = value["group"]["results"].as_array() {
        let changes: Vec<&str> = results
            .iter()
            .flat_map(|r| r["changes"].as_array().into_iter().flatten())
            .filter_map(Value::as_str)
            .take(2)
            .collect();
        if !changes.is_empty() {
            return Some(format!(
                "{}成功，{}",
                name,
                truncate_chars(&changes.join("；"), 26)
            ));
        }
    }
    if name == "set_goal" {
        return None;
    }
    Some(format!("{name}成功"))
}

/// 一个候选动作：给决策头看的文字，和选中后要提交的工具参数。
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub text: String,
    pub action: CandidateAction,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CandidateAction {
    Move {
        locale: String,
    },
    UseProp {
        prop_id: String,
        verb: String,
    },
    Wait {
        minutes: Option<f64>,
        event: Option<String>,
    },
    Observe,
    Invite {
        partner_id: String,
    },
    Join {
        interaction_id: String,
    },
    Reply {
        interaction_id: String,
        accept: bool,
    },
    /// 玩法里交的选择（mode_action 工具）：投票、发言、夜里的身份行动、霜灯镇的工作。
    ModeAction {
        action: String,
        target: Option<String>,
    },
}

/// 动词属于哪类意图：哪些动作是吃喝、休息、阅读、劳动，是世界知识（不是决策）。
pub fn verb_intent(verb: &str) -> &'static str {
    if ["吃", "喝", "饮", "用餐"].iter().any(|k| verb.contains(k)) {
        return "eat";
    }
    if ["睡", "歇", "坐下", "躺", "休息"]
        .iter()
        .any(|k| verb.contains(k))
    {
        return "rest";
    }
    if ["阅读", "读", "公告", "资料", "档案", "写作", "书写"]
        .iter()
        .any(|k| verb.contains(k))
    {
        return "read";
    }
    "work"
}

fn place_verbs(place: &Value) -> Vec<&str> {
    place["verbs"]
        .as_array()
        .map(|verbs| {
            verbs
                .iter()
                .filter_map(|v| v.as_str().or_else(|| v["verb"].as_str()))
                .collect()
        })
        .unwrap_or_default()
}

fn place_name<'a>(view: &'a View, id: &'a str) -> &'a str {
    view.known_places
        .iter()
        .find(|p| p["id"].as_str() == Some(id))
        .and_then(|p| p["name"].as_str())
        .unwrap_or(id)
}

fn goals_text(view: &View) -> String {
    view.goals
        .iter()
        .filter_map(|g| g["title"].as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn events_text(view: &View) -> String {
    view.events
        .iter()
        .filter_map(|e| e["text"].as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// 两段中文的字面重合（二字词交集个数）：只用来给候选排序和收窄候选范围，不做决定。
fn overlap_score(a: &str, b: &str) -> usize {
    let grams = |s: &str| -> Vec<String> {
        let chars: Vec<char> = s
            .chars()
            .filter(|c| !c.is_ascii_punctuation() && !c.is_whitespace())
            .collect();
        chars.windows(2).map(|w| w.iter().collect()).collect()
    };
    let other: std::collections::BTreeSet<String> = grams(b).into_iter().collect();
    grams(a).into_iter().filter(|g| other.contains(g)).count()
}

fn wait_candidates() -> Vec<Candidate> {
    let minutes = |value: f64| Candidate {
        text: format!("等待{value:.0}分钟"),
        action: CandidateAction::Wait {
            minutes: Some(value),
            event: None,
        },
    };
    vec![
        minutes(15.0),
        minutes(30.0),
        minutes(60.0),
        Candidate {
            text: "等到有新事件".into(),
            action: CandidateAction::Wait {
                minutes: None,
                event: Some("observation".into()),
            },
        },
        Candidate {
            text: "等到有人互动".into(),
            action: CandidateAction::Wait {
                minutes: None,
                event: Some("interaction".into()),
            },
        },
    ]
}

/// 上一轮 run_actions 里因为道具被占用而失败的道具和动词。
fn busy_failures(view: &View) -> Vec<(String, String)> {
    let Some((name, value)) = &view.last_tool else {
        return Vec::new();
    };
    if name != "run_actions" || value["ok"] != false {
        return Vec::new();
    }
    value["group"]["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|result| {
            let reason = result["reason"].as_str()?;
            if !reason.contains("正被其他村民使用") {
                return None;
            }
            Some((
                result["prop_id"].as_str()?.to_string(),
                result["verb"].as_str()?.to_string(),
            ))
        })
        .collect()
}

fn push_prop_candidates(view: &View, intent: Option<&str>, list: &mut Vec<Candidate>) {
    let limit = list.len() + 16;
    let busy = busy_failures(view);
    for prop in &view.props {
        if list.len() >= limit {
            break;
        }
        let Some(id) = prop["id"].as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        // 别人正在用的道具用了也会失败；上一轮刚因为占用失败的道具这一轮先不选。
        if prop["in_use"].as_str().is_some_and(|s| !s.is_empty()) {
            continue;
        }
        let name = prop["name"].as_str().unwrap_or(id);
        for verb in prop["verbs"].as_array().into_iter().flatten() {
            let Some(label) = verb["verb"].as_str().filter(|v| !v.is_empty()) else {
                continue;
            };
            if verb["remaining"].as_f64().is_some_and(|left| left <= 0.0) {
                continue;
            }
            if intent.is_some_and(|i| verb_intent(label) != i) {
                continue;
            }
            if busy
                .iter()
                .any(|(busy_prop, busy_verb)| busy_prop == id && busy_verb == label)
            {
                continue;
            }
            list.push(Candidate {
                text: format!("对{name}做「{label}」"),
                action: CandidateAction::UseProp {
                    prop_id: id.to_string(),
                    verb: label.to_string(),
                },
            });
        }
    }
    for slot in &view.inventory {
        if list.len() >= limit {
            break;
        }
        let Some(id) = slot["id"].as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        let name = slot["name"].as_str().unwrap_or(id);
        for label in slot["actions"].as_array().into_iter().flatten() {
            let Some(label) = label.as_str().filter(|v| !v.is_empty()) else {
                continue;
            };
            if intent.is_some_and(|i| verb_intent(label) != i) {
                continue;
            }
            list.push(Candidate {
                text: format!("对{name}做「{label}」"),
                action: CandidateAction::UseProp {
                    prop_id: id.to_string(),
                    verb: label.to_string(),
                },
            });
        }
    }
}

/// 探索：先查看四周（上一轮刚看过就不再重复），再按与人设、目标、事件的字面重合挑前 8 个地点。
fn explore_candidates(view: &View) -> Vec<Candidate> {
    let just_observed = view
        .last_tool
        .as_ref()
        .is_some_and(|(name, value)| name == "observe" && value["ok"] == true);
    let mut list = Vec::new();
    if !just_observed {
        list.push(Candidate {
            text: "查看四周".into(),
            action: CandidateAction::Observe,
        });
    }
    let context = format!(
        "{} {} {} {}",
        view.intro,
        goals_text(view),
        events_text(view),
        game_mode_text(view).unwrap_or_default()
    );
    let mut moves: Vec<(usize, Candidate)> = Vec::new();
    for place in &view.known_places {
        let Some(id) = place["id"].as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        if id == view.locale {
            continue;
        }
        let name = place["name"].as_str().unwrap_or(id);
        let verbs = place_verbs(place);
        let text = if verbs.is_empty() {
            format!("前往{name}")
        } else {
            format!(
                "前往{name}（可做：{}）",
                verbs.iter().take(4).cloned().collect::<Vec<_>>().join("、")
            )
        };
        let score = overlap_score(&context, &text);
        moves.push((
            score,
            Candidate {
                text,
                action: CandidateAction::Move {
                    locale: id.to_string(),
                },
            },
        ));
    }
    moves.sort_by(|a, b| b.0.cmp(&a.0));
    list.extend(moves.into_iter().take(8).map(|(_, candidate)| candidate));
    if list.is_empty() {
        return wait_candidates();
    }
    list
}

/// 某个意图在眼前的全部可行候选：眼前的道具动作 + 能提供同类动作的地点；
/// 社交给在场的人和收到的邀请；回家给家（已在家时给家里能做的事）；探索给查看四周和候选地点。
pub fn intent_candidates(view: &View, intent: &str) -> Vec<Candidate> {
    let mut list = Vec::new();
    match intent {
        "wait" => return wait_candidates(),
        "mode" => return mode_candidates(view),
        "social" => {
            // 刚聊完或刚发过邀请就先不马上再发，免得两个人互相邀请停不下来。
            let just_interacted = view
                .last_tool
                .as_ref()
                .is_some_and(|(name, _)| matches!(name.as_str(), "interact" | "offer_invitation"));
            if !just_interacted {
                for person in view.people.iter().take(4) {
                    let Some(id) = person["id"].as_str().filter(|id| *id != view.actor_id) else {
                        continue;
                    };
                    if person["can_talk"].as_bool() == Some(false) {
                        continue;
                    }
                    let name = person["name"].as_str().unwrap_or(id);
                    list.push(Candidate {
                        text: format!("向{name}打招呼"),
                        action: CandidateAction::Invite {
                            partner_id: id.to_string(),
                        },
                    });
                }
            }
            for chat in view.nearby_chats.iter().take(2) {
                if let Some(id) = chat["id"].as_str() {
                    list.push(Candidate {
                        text: "加入旁边的交谈".into(),
                        action: CandidateAction::Join {
                            interaction_id: id.to_string(),
                        },
                    });
                }
            }
            for item in &view.interactions {
                if item["status"].as_str() != Some("offered")
                    || item["partner"].as_str() != Some(view.actor_id.as_str())
                {
                    continue;
                }
                let Some(id) = item["id"].as_str() else {
                    continue;
                };
                let initiator = item["initiator"].as_str().unwrap_or("对方");
                let name = view
                    .people
                    .iter()
                    .find(|person| person["id"].as_str() == Some(initiator))
                    .and_then(|person| person["name"].as_str())
                    .unwrap_or(initiator);
                list.push(Candidate {
                    text: format!("接受{name}的邀请"),
                    action: CandidateAction::Reply {
                        interaction_id: id.to_string(),
                        accept: true,
                    },
                });
                list.push(Candidate {
                    text: format!("拒绝{name}的邀请"),
                    action: CandidateAction::Reply {
                        interaction_id: id.to_string(),
                        accept: false,
                    },
                });
            }
            return list;
        }
        "home" => {
            if !view.home.is_empty() && view.home != view.locale {
                let name = place_name(view, &view.home);
                return vec![Candidate {
                    text: format!("回家（{name}）"),
                    action: CandidateAction::Move {
                        locale: view.home.clone(),
                    },
                }];
            }
            push_prop_candidates(view, None, &mut list);
            if list.is_empty() {
                return explore_candidates(view);
            }
            return list;
        }
        "explore" => return explore_candidates(view),
        _ => {}
    }
    push_prop_candidates(view, Some(intent), &mut list);
    let context = format!(
        "{} {} {}",
        view.intro,
        goals_text(view),
        game_mode_text(view).unwrap_or_default()
    );
    let mut moves: Vec<(usize, Candidate)> = Vec::new();
    for place in &view.known_places {
        let Some(id) = place["id"].as_str().filter(|id| !id.is_empty()) else {
            continue;
        };
        if id == view.locale {
            continue;
        }
        let matching: Vec<&str> = place_verbs(place)
            .into_iter()
            .filter(|verb| verb_intent(verb) == intent)
            .collect();
        if matching.is_empty() {
            continue;
        }
        let name = place["name"].as_str().unwrap_or(id);
        let text = format!(
            "前往{name}（可做：{}）",
            matching
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join("、")
        );
        let score = overlap_score(&context, &text);
        moves.push((
            score,
            Candidate {
                text,
                action: CandidateAction::Move {
                    locale: id.to_string(),
                },
            },
        ));
    }
    moves.sort_by(|a, b| b.0.cmp(&a.0));
    list.extend(moves.into_iter().take(8).map(|(_, candidate)| candidate));
    list
}

/// 老师这一轮的动作属于哪个意图；`hint_verb` 是同轮 set_goal 条件里的动词（有就更准）。
pub fn intent_of_action(
    view: &View,
    action: &CandidateAction,
    hint_verb: Option<&str>,
) -> Option<&'static str> {
    match action {
        CandidateAction::Move { locale } => {
            if !view.home.is_empty() && locale == &view.home {
                return Some("home");
            }
            if let Some(verb) = hint_verb {
                return Some(verb_intent(verb));
            }
            let place = view
                .known_places
                .iter()
                .find(|p| p["id"].as_str() == Some(locale.as_str()))?;
            let verbs = place_verbs(place);
            if verbs.is_empty() {
                return Some("explore");
            }
            let goals = goals_text(view);
            if let Some(verb) = verbs
                .iter()
                .find(|v| !goals.is_empty() && goals.contains(*v))
            {
                return Some(verb_intent(verb));
            }
            Some(verb_intent(verbs[0]))
        }
        CandidateAction::UseProp { verb, .. } => Some(verb_intent(verb)),
        CandidateAction::Wait { .. } => Some("wait"),
        CandidateAction::Observe => Some("explore"),
        CandidateAction::Invite { .. }
        | CandidateAction::Join { .. }
        | CandidateAction::Reply { .. } => Some("social"),
        CandidateAction::ModeAction { .. } => Some("mode"),
    }
}

// ---------- 交谈轮次 ----------

/// 交谈轮次的紧凑状态：身份、时长、对方和最近几句台词。
pub fn chat_state_text(view: &View) -> String {
    let Some(chat) = &view.chat else {
        return String::new();
    };
    let mut parts = Vec::new();
    let mut who = view.name.clone();
    if !view.intro.is_empty() {
        who.push_str(&format!("（{}）", truncate_chars(&view.intro, 22)));
    }
    if !who.is_empty() {
        parts.push(who);
    }
    let elapsed = chat["elapsed_minutes"].as_f64().unwrap_or(0.0);
    let lines = chat["lines"].as_u64().unwrap_or(0);
    let kind = chat["kind"]["kind"].as_str().unwrap_or("talk");
    parts.push(format!(
        "{}，已聊{:.0}分钟，共{}句，{}",
        if kind == "talk" { "交谈中" } else { kind },
        elapsed,
        lines,
        if chat["turn"].as_str() == Some(view.actor_id.as_str()) {
            "轮到我"
        } else {
            "等别人"
        }
    ));
    let partner_name = chat["partner"].as_str().map(|partner| {
        if partner == view.actor_id {
            // 对方是发起者时，从 members 里找另一个人
            chat["members"]
                .as_array()
                .and_then(|members| {
                    members
                        .iter()
                        .filter_map(Value::as_str)
                        .find(|id| *id != view.actor_id)
                })
                .and_then(|id| {
                    view.people
                        .iter()
                        .find(|p| p["id"].as_str() == Some(id))
                        .and_then(|p| p["name"].as_str())
                })
                .unwrap_or("对方")
        } else {
            view.people
                .iter()
                .find(|p| p["id"].as_str() == Some(partner))
                .and_then(|p| p["name"].as_str())
                .unwrap_or(partner)
        }
    });
    let entries: Vec<String> = chat["entries"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let text = entry["text"].as_str()?.trim();
            if text.is_empty() {
                return None;
            }
            let name = entry["name"].as_str().unwrap_or("某人");
            Some(format!("{name}：{}", truncate_chars(text, 34)))
        })
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if !entries.is_empty() {
        parts.push(format!("对话：{}", entries.join(" / ")));
    }
    if let Some(partner) = partner_name {
        parts.push(format!("对方：{partner}"));
    }
    if chat.get("proposal").is_some_and(|p| !p.is_null()) {
        parts.push("有等人回答的提议".into());
    }
    parts.join("。")
}

// ---------- 决策 ----------

/// 给所有候选打分，返回概率最高的候选。
fn pick_candidate(head: &Head, state: &str, candidates: &[Candidate]) -> Result<usize, ModelError> {
    let mut best = 0;
    let mut best_p = f32::NEG_INFINITY;
    for (index, candidate) in candidates.iter().enumerate() {
        let hidden = hidden(&choice_prompt(state, &candidate.text))?;
        let probs = head.probs(&hidden);
        let p = probs.get(1).copied().unwrap_or(0.0);
        if p > best_p {
            best_p = p;
            best = index;
        }
    }
    Ok(best)
}

fn tool_call(request: &AgentRequest, index: usize, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: format!("jev_{}_{}_{}", request.stamp.epoch, request.stamp.id, index),
        name: name.to_string(),
        arguments,
    }
}

/// 生活决策：意图头先选想做什么，候选头再在匹配意图的动作里选具体哪一个；
/// 文字（心声、等待理由、打招呼的话）由 1.5B 写。
fn life_decision(request: &AgentRequest) -> Result<ModelReply, ModelError> {
    let view = view_of(request);
    let state = life_state_text(&view);
    let heads = heads()?;
    // 玩法里有要交的选择（发言、投票、夜里行动、霜灯镇劳动）时先交：这些都有时限，
    // 交哪个由候选头在玩法候选里选；没有要交的才走生活意图。
    let mode_list = mode_candidates(&view);
    if !mode_list.is_empty() {
        let index = pick_candidate(&heads.choice, &state, &mode_list)?;
        if let CandidateAction::ModeAction { action, target } = &mode_list[index].action {
            let (arguments, summary) = mode_call(&view, action, target.as_deref())?;
            let call = tool_call(request, 0, "mode_action", arguments);
            // 玩法里的选择都有时限，心声直接用摘要，不再等 1.5B 生成，免得回执过期。
            let thought = if action == "speak" {
                "轮到我说话了。".to_string()
            } else {
                format!("{summary}。")
            };
            let reply = ModelReply {
                thought,
                calls: vec![call],
                usage: Some(Usage::default()),
            };
            reply.validate()?;
            return Ok(reply);
        }
    }
    // 狼人杀/执剑人之夜敲过钟先去议事广场，别错过 17:00 的发言和投票。
    if let Some(candidate) = gather_move(&view) {
        if let CandidateAction::Move { locale } = &candidate.action {
            let summary = format!("前往{}", place_name(&view, locale));
            let call = tool_call(
                request,
                0,
                "run_actions",
                json!({"actions":[{"intent":{"verb":"前往","locale":locale}}]}),
            );
            let reply = ModelReply {
                thought: format!("{summary}。"),
                calls: vec![call],
                usage: Some(Usage::default()),
            };
            reply.validate()?;
            return Ok(reply);
        }
    }
    let hidden = hidden(&intent_prompt(&state))?;
    let probs = heads.intent.probs(&hidden);
    // 只在眼前有候选的意图里按概率抽样（温度 0.7）：同一状态的不同居民也能有不同选择，不至于完全一样。
    let mut options: Vec<(&'static str, Vec<Candidate>, f32)> = Vec::new();
    for (index, name) in heads.intent.labels.iter().enumerate() {
        let Some(intent) = LIFE_INTENTS.iter().copied().find(|i| *i == name.as_str()) else {
            continue;
        };
        let p = probs.get(index).copied().unwrap_or(0.0);
        if p <= 0.0 {
            continue;
        }
        let list = intent_candidates(&view, intent);
        if !list.is_empty() {
            options.push((intent, list, p));
        }
    }
    options.sort_by(|a, b| b.2.total_cmp(&a.2));
    let chosen = sample_option(&options, &view, request);
    let list = chosen.unwrap_or_else(|| intent_candidates(&view, "explore"));
    let action = if list.is_empty() {
        CandidateAction::Observe
    } else {
        list[pick_candidate(&heads.choice, &state, &list)?]
            .action
            .clone()
    };
    let (call, summary) = match action {
        CandidateAction::Move { locale } => {
            let name = place_name(&view, &locale).to_string();
            let summary = if !view.home.is_empty() && locale == view.home && locale != view.locale {
                format!("回家（{name}）")
            } else {
                format!("前往{name}")
            };
            (
                tool_call(
                    request,
                    0,
                    "run_actions",
                    json!({"actions":[{"intent":{"verb":"前往","locale":locale}}]}),
                ),
                summary,
            )
        }
        CandidateAction::UseProp { prop_id, verb } => {
            let name = view
                .props
                .iter()
                .find(|p| p["id"].as_str() == Some(prop_id.as_str()))
                .or_else(|| {
                    view.inventory
                        .iter()
                        .find(|p| p["id"].as_str() == Some(prop_id.as_str()))
                })
                .and_then(|p| p["name"].as_str())
                .unwrap_or(&prop_id)
                .to_string();
            (
                tool_call(
                    request,
                    0,
                    "run_actions",
                    json!({"actions":[{"intent":{"verb":verb},"prop_id":prop_id}]}),
                ),
                format!("对{name}做「{verb}」"),
            )
        }
        CandidateAction::Wait { minutes, event } => {
            let summary = action_text(minutes, event.as_deref());
            let reason = wait_reason(&view, &summary)?;
            let arguments = match (minutes, event.as_deref()) {
                (Some(minutes), _) => json!({"minutes": minutes, "reason": reason}),
                (None, Some(event)) => json!({"event": event, "reason": reason}),
                (None, None) => json!({"reason": reason}),
            };
            let call = if minutes.is_none() && event.is_none() {
                tool_call(request, 0, "observe", json!({}))
            } else {
                tool_call(request, 0, "wait_for", arguments)
            };
            (call, summary)
        }
        CandidateAction::Observe => (
            tool_call(request, 0, "observe", json!({})),
            "查看四周".to_string(),
        ),
        CandidateAction::Invite { partner_id } => {
            let name = view
                .people
                .iter()
                .find(|p| p["id"].as_str() == Some(partner_id.as_str()))
                .and_then(|p| p["name"].as_str())
                .unwrap_or(&partner_id)
                .to_string();
            let message = greet_text(&view, &name)?;
            (
                tool_call(
                    request,
                    0,
                    "offer_invitation",
                    json!({"partner_id":partner_id,"interaction":{"kind":"talk"},"message":message}),
                ),
                format!("向{name}打招呼"),
            )
        }
        CandidateAction::Join { interaction_id } => {
            let message = greet_text(&view, "大家")?;
            (
                tool_call(
                    request,
                    0,
                    "interact",
                    json!({"operation":"join","interaction_id":interaction_id,"message":message}),
                ),
                "加入旁边的交谈".to_string(),
            )
        }
        CandidateAction::Reply {
            interaction_id,
            accept,
        } => {
            let message = reply_message(&view, accept)?;
            (
                tool_call(
                    request,
                    0,
                    "reply_invitation",
                    json!({"interaction_id":interaction_id,"accept":accept,"message":message}),
                ),
                if accept {
                    "接受邀请".to_string()
                } else {
                    "婉拒邀请".to_string()
                },
            )
        }
        CandidateAction::ModeAction { action, target } => {
            let (arguments, summary) = mode_call(&view, &action, target.as_deref())?;
            (tool_call(request, 0, "mode_action", arguments), summary)
        }
    };
    let thought = thought_text(&view, &summary)?;
    let reply = ModelReply {
        thought,
        calls: vec![call],
        usage: Some(Usage::default()),
    };
    reply.validate()?;
    Ok(reply)
}

/// 按意图头的概率抽样（温度 0.7）；随机数由居民编号、请求编号和世界时刻确定，同一请求可复现，
/// 但同一状态的不同居民会得到不同结果。
fn sample_option(
    options: &[(&'static str, Vec<Candidate>, f32)],
    view: &View,
    request: &AgentRequest,
) -> Option<Vec<Candidate>> {
    if options.is_empty() {
        return None;
    }
    let temperature = 0.7_f64;
    let weights: Vec<f64> = options
        .iter()
        .map(|(_, _, p)| (*p as f64).powf(1.0 / temperature))
        .collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return Some(options[0].1.clone());
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in view
        .actor_id
        .bytes()
        .chain(request.stamp.id.to_le_bytes())
        .chain(request.stamp.sim_minutes.to_bits().to_le_bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= hash >> 31;
    let unit = (hash >> 11) as f64 / (1u64 << 53) as f64;
    let mut pick = unit * total;
    for (index, weight) in weights.iter().enumerate() {
        if pick < *weight {
            return Some(options[index].1.clone());
        }
        pick -= weight;
    }
    Some(options[options.len() - 1].1.clone())
}

fn action_text(minutes: Option<f64>, event: Option<&str>) -> String {
    match (minutes, event) {
        (Some(minutes), _) => format!("等待{minutes:.0}分钟"),
        (None, Some("interaction")) => "等到有人互动".into(),
        (None, Some(_)) => "等到有新事件".into(),
        (None, None) => "查看四周".into(),
    }
}

fn persona_system(view: &View) -> String {
    let mut system = format!("你是小镇居民{}", view.name);
    if !view.intro.is_empty() {
        system.push_str(&format!("，{}", truncate_chars(&view.intro, 30)));
    }
    if !view.speaking.is_empty() {
        system.push_str(&format!(
            "。说话方式：{}",
            truncate_chars(&view.speaking, 40)
        ));
    }
    system
}

fn thought_text(view: &View, summary: &str) -> Result<String, ModelError> {
    let system = format!(
        "{}。用第一人称写一句不超过16字的心里话，写此刻的想法或感受，不写时间和地点，不加引号。",
        persona_system(view)
    );
    let user = format!("决定{summary}，你心里想：");
    write_text(
        &[
            ("system", &system),
            ("user", "要去公共食堂吃饭，你心里想："),
            ("assistant", "正好饿了，去吃点东西。"),
            ("user", "要回家休息了，你心里想："),
            ("assistant", "天不早了，回家歇着吧。"),
            ("user", &user),
        ],
        28,
        32,
        &[summary],
    )
}

fn wait_reason(view: &View, waiting: &str) -> Result<String, ModelError> {
    let system = format!(
        "{}。用一句不超过15字的话说明为什么先不动，只写原因，不加引号，不照抄示例。",
        persona_system(view)
    );
    let goal = view
        .goals
        .first()
        .and_then(|g| g["title"].as_str())
        .map(|t| format!("，目标是{}", truncate_chars(t, 24)))
        .unwrap_or_default();
    let user = format!("你在{}{}，先不动，因为：", view.location, goal);
    let text = write_text(
        &[
            ("system", &system),
            ("user", "灶台被占着，先不动，因为："),
            ("assistant", "灶台空出来再用。"),
            ("user", "外面太吵了，先留在这儿，因为："),
            ("assistant", "等外面安静下来。"),
            ("user", &user),
        ],
        24,
        24,
        &[waiting],
    )?;
    Ok(if text.is_empty() {
        "等一会儿。".into()
    } else {
        text
    })
}

fn greet_text(view: &View, target: &str) -> Result<String, ModelError> {
    let system = format!(
        "{}。遇到邻居时用一句不超过25字的话打招呼，只写要说的话，不加引号，不照抄示例。",
        persona_system(view)
    );
    let user = format!("在{}遇到{target}，你说：", view.location);
    let text = write_text(
        &[
            ("system", &system),
            ("user", "在巷口遇到老周，你说："),
            ("assistant", "老周早啊，今天又去忙活？"),
            ("user", &user),
        ],
        32,
        40,
        &[target],
    )?;
    Ok(if text.is_empty() {
        "你好。".into()
    } else {
        text
    })
}

fn reply_message(view: &View, accept: bool) -> Result<String, ModelError> {
    let system = format!(
        "{}。有人邀请你，用一句不超过20字的话{}，只写要说的话，不加引号，不照抄示例。",
        persona_system(view),
        if accept { "答应" } else { "婉拒" }
    );
    let user = format!(
        "邻居邀请你一起走走，你想{}，说：",
        if accept { "答应" } else { "婉拒" }
    );
    let text = write_text(
        &[
            ("system", &system),
            ("user", "邻居邀请你一起吃饭，你想答应，说："),
            ("assistant", "好呀，正好我也饿了。"),
            ("user", "邻居邀请你一起散步，你想婉拒，说："),
            ("assistant", "不好意思，我手头还有点事，下次吧。"),
            ("user", &user),
        ],
        28,
        32,
        &[],
    )?;
    Ok(if text.is_empty() {
        if accept {
            "好呀。".into()
        } else {
            "下次吧。".into()
        }
    } else {
        text
    })
}

/// 玩法动作的一句短摘要（心声题面里的“决定…”）。
fn mode_summary(view: &View, action: &str, target: Option<&str>) -> String {
    let phase = view
        .game_mode
        .as_ref()
        .and_then(|(_, ctx)| ctx["phase"].as_str())
        .unwrap_or("");
    match (action, target) {
        ("speak", _) => {
            if phase.contains("遗言") {
                "留遗言".into()
            } else {
                "发言".into()
            }
        }
        ("pass", _) => "放弃这一步".into(),
        ("abstain", _) => "弃票".into(),
        ("vote", Some(target)) => format!("投票给{target}号"),
        ("appoint", Some(target)) => format!("指定{target}号接任"),
        ("kill", Some(target)) => format!("刀{target}号"),
        ("check", Some(target)) => format!("查验{target}号"),
        ("guard", Some(target)) => format!("守护{target}号"),
        ("poison", Some(target)) => format!("毒{target}号"),
        ("shoot", Some(target)) => format!("开枪带走{target}号"),
        ("save", _) => "用解药".into(),
        ("press", _) => "按下开关".into(),
        ("hold", _) => "不按开关".into(),
        ("work", Some("fuel")) => "领燃料运输工作".into(),
        ("work", Some("food")) => "领粮食运输工作".into(),
        ("work", Some("materials")) => "领建材运输工作".into(),
        ("build", _) => "做保温施工".into(),
        ("tend", _) => "做照护".into(),
        _ => action.to_string(),
    }
}

/// 把玩法动作变成 mode_action 工具调用；需要说话时由 1.5B 写台词。
fn mode_call(
    view: &View,
    action: &str,
    target: Option<&str>,
) -> Result<(Value, String), ModelError> {
    let summary = mode_summary(view, action, target);
    let mut arguments = json!({"action": action});
    if let Some(target) = target.filter(|t| !t.is_empty()) {
        arguments["target"] = json!(target);
    }
    if action == "speak" {
        let text = mode_speech_text(view)?;
        let text = if text.is_empty() {
            "我先听听大家的意见。".to_string()
        } else {
            text
        };
        arguments["text"] = json!(text);
    }
    Ok((arguments, summary))
}

/// 玩法发言的内容方向：按玩法、阶段和身份给一句提示，替代容易被照抄的示例句。
fn mode_speech_hint(key: &str, phase: &str, me: &str, seats: &[SeatInfo]) -> String {
    if phase.contains("遗言") {
        return "说一句遗言，简短。".into();
    }
    if phase.contains("交接") {
        return "对新执剑人说一句交接的话，简短。".into();
    }
    if phase.contains("结局") {
        return "对全镇说最后一段话。".into();
    }
    if key == "werewolf" {
        if me.contains("狼人阵营") {
            return "可以说说自己的身份、对局面的看法，或先听大家说。".into();
        }
        if me.contains("预言家") {
            return "你可以表明身份或先隐藏，说说你的判断或先听大家说。".into();
        }
        if me.contains("女巫") {
            return "你可以表明身份或先隐藏，说说昨晚的情况或先听大家说。".into();
        }
        return "可以说说自己的身份、对刚才发言的看法，或先听大家说。".into();
    }
    if me.contains("现任执剑人") {
        return "说一句关于交出开关的话，简短，像告别或嘱托。".into();
    }
    if me.contains("候选人") {
        return "说说你为什么要当执剑人、你会怎么守护小镇。".into();
    }
    if me.contains("选民") {
        let names: Vec<&str> = seats
            .iter()
            .filter(|seat| seat.alive && seat.role.contains("候选人"))
            .map(|seat| seat.name.as_str())
            .collect();
        let who = if names.is_empty() {
            "两位候选人".to_string()
        } else {
            names.join("或")
        };
        return format!("这一票只能投给候选人{who}；说说你更看重什么、打算投给谁。");
    }
    if me.contains("三体") {
        return "礼貌地说一句你对这场选举的看法。".into();
    }
    "说说你此刻的想法。".into()
}

/// 1.5B 写不出合格台词时的保底句：按玩法和身份选一句，轮换着用。
fn mode_speech_fallback(view: &View, key: &str, phase: &str, me: &str) -> String {
    let options: &[&str] = if key == "werewolf" {
        if phase.contains("遗言") {
            &["我没什么好说的，你们好好找狼人。"]
        } else if me.contains("狼人阵营") {
            &["我先听听大家怎么说。", "我是好人，先听大家说。"]
        } else {
            &[
                "我是好人，先听听大家怎么说。",
                "先听听大家怎么说，我不乱投。",
            ]
        }
    } else if phase.contains("交接") {
        &["这把开关，交给你了。"]
    } else if phase.contains("结局") {
        &["该说的我都说了，大家保重。"]
    } else if me.contains("现任执剑人") {
        &["该说的我都说了，接下来看你们。"]
    } else if me.contains("候选人") {
        &["我会尽力守护这座小镇。", "我会认真对待手里的责任。"]
    } else if me.contains("选民") {
        &["我先听听两位候选人怎么说。", "这一票我会慎重。"]
    } else {
        &["我尊重大家的选择。"]
    };
    let seed: usize = view
        .actor_id
        .bytes()
        .chain(phase.bytes())
        .map(usize::from)
        .sum();
    options[seed % options.len()].to_string()
}

/// 1.5B 按玩法上下文写一句发言（狼人杀议事/遗言、执剑人之夜演说/表态/交接/宣布）。
/// 不用示例轮（示例句会被照抄），只给身份、阶段和内容方向。
fn mode_speech_text(view: &View) -> Result<String, ModelError> {
    let Some((key, ctx)) = &view.game_mode else {
        return Ok(String::new());
    };
    let mode_name = match key.as_str() {
        "werewolf" => "狼人杀",
        "swordholder" => "执剑人之夜",
        _ => return Ok(String::new()),
    };
    let field = |name: &str| ctx[name].as_str().unwrap_or("").trim().to_string();
    let phase = field("phase");
    let me = field("me");
    let seats = parse_seats(ctx);
    let has_today = ctx["today"].as_array().is_some_and(|list| !list.is_empty());
    let wolf = key == "werewolf" && me.contains("狼人阵营");
    // 狼人白天要装好人：给文字模型的题面里不暴露狼人身份，免得它张口就说自己是狼。
    let shown_me = if wolf {
        format!(
            "{} · 平民（好人阵营）",
            me.split(" · ").next().unwrap_or(me.as_str())
        )
    } else {
        me.clone()
    };
    let hint = mode_speech_hint(key, &phase, &me, &seats);
    let system = format!(
        "你是小镇居民{}。你在{mode_name}里发言，你的身份是{shown_me}。{hint}用第一人称直接写一句你会说的台词，20到40字，只写台词，不加引号，不解释规则，不写“我说/我会说”，不照抄题面或别人的话。",
        view.name
    );
    let user = format!(
        "现在是{phase}。{}请说一句：",
        if has_today {
            "刚才已经有人发过言了。"
        } else {
            "广场上安静下来，大家等着你开口。"
        }
    );
    let mut reject: Vec<String> = vec![
        me.clone(),
        "你是".into(),
        "以下是".into(),
        "好的，".into(),
        "我会说".into(),
        "现在轮到".into(),
        "请说".into(),
        "刚才已经有人".into(),
    ];
    if !view.speaking.is_empty() {
        reject.push(view.speaking.clone());
    }
    if wolf {
        for phrase in ["我是狼人", "狼人阵营", "装成好人"] {
            reject.push(phrase.into());
        }
    }
    // 别让模型替别的座位自我介绍（“我是5号石头”）。
    let own = me
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    for seat in &seats {
        if seat.me || seat.number == own {
            continue;
        }
        reject.push(format!("我是{}号", seat.number));
        if !seat.name.is_empty() {
            reject.push(format!("我是{}", seat.name));
        }
    }
    let reject_refs: Vec<&str> = reject.iter().map(String::as_str).collect();
    // 发言有 15 分钟期限，最多试两次，免得重试把回执拖到过期。
    let text = write_text_with(
        &[("system", &system), ("user", &user)],
        48,
        56,
        &reject_refs,
        &[TEXT_TEMPERATURE, TEXT_RETRY_TEMPERATURE],
    )?;
    Ok(if text.chars().count() < 6 {
        mode_speech_fallback(view, key, &phase, &me)
    } else {
        text
    })
}

/// 交谈轮次：操作头选 say 或 leave（聊得太久直接告辞收尾），台词由 1.5B 按多轮对话写；
/// 写不出像样的台词时这轮改为倾听，把轮次让给对方。
fn chat_decision(request: &AgentRequest) -> Result<ModelReply, ModelError> {
    let view = view_of(request);
    let chat = view.chat.clone().unwrap_or_else(|| json!({}));
    let lines = chat["lines"].as_u64().unwrap_or(0);
    let elapsed = chat["elapsed_minutes"].as_f64().unwrap_or(0.0);
    let heads = heads()?;
    let mut label = "say";
    if lines >= 10 || elapsed >= 20.0 {
        // 对话已经够长：收尾告辞，不把交谈拖成循环。
        label = "leave";
    } else {
        let state = chat_state_text(&view);
        let hidden = hidden(&chat_op_prompt(&state))?;
        let probs = heads.chat_op.probs(&hidden);
        let mut best_p = f32::NEG_INFINITY;
        for (index, name) in heads.chat_op.labels.iter().enumerate() {
            if !CHAT_OP_LABELS.contains(&name.as_str()) {
                continue;
            }
            let p = probs.get(index).copied().unwrap_or(0.0);
            if p > best_p {
                best_p = p;
                label = CHAT_OP_LABELS
                    .iter()
                    .copied()
                    .find(|l| *l == name.as_str())
                    .unwrap_or("say");
            }
        }
    }
    let id = chat["id"].as_str().unwrap_or_default().to_string();
    let (operation, message) = if label == "leave" {
        let message = chat_line(&view, &chat, true)?;
        (
            "leave",
            if message.is_empty() {
                "我先去忙了，回头再聊。".to_string()
            } else {
                message
            },
        )
    } else {
        let message = chat_line(&view, &chat, false)?;
        if message.is_empty() {
            ("listen", String::new())
        } else {
            ("say", message)
        }
    };
    let mut arguments = json!({"operation":operation,"interaction_id":id});
    if operation == "say" {
        arguments["message"] = json!(message);
        if let Some(partner) = chat["partner"].as_str().filter(|p| *p != view.actor_id) {
            arguments["to"] = json!(partner);
        }
    } else if operation == "leave" {
        arguments["message"] = json!(message);
    }
    let reply = ModelReply {
        thought: String::new(),
        calls: vec![tool_call(request, 0, "interact", arguments)],
        usage: Some(Usage::default()),
    };
    reply.validate()?;
    Ok(reply)
}

/// 1.5B 按多轮对话写一句台词（别人的话是 user、自己的话是 assistant）；`leave` 时写告辞的话。
fn chat_line(view: &View, chat: &Value, leave: bool) -> Result<String, ModelError> {
    let entries: Vec<(String, String, bool)> = chat["entries"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            // “加入交谈 / 离开交谈”这类系统事件不是台词。
            if entry.get("kind").is_some() {
                return None;
            }
            let text = entry["text"].as_str()?.trim();
            if text.is_empty() {
                return None;
            }
            let name = entry["name"].as_str().unwrap_or("某人").to_string();
            let mine = entry["actor"]
                .as_str()
                .map_or_else(|| name == view.name, |actor| actor == view.actor_id);
            Some((name, truncate_chars(text, 60), mine))
        })
        .rev()
        .take(6)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let partner = chat["partner"]
        .as_str()
        .filter(|p| *p != view.actor_id)
        .and_then(|id| {
            view.people
                .iter()
                .find(|p| p["id"].as_str() == Some(id))
                .and_then(|p| p["name"].as_str())
        })
        .unwrap_or("对方");
    let system = format!(
        "{}。正在和{partner}聊天，每次只回一句不超过30字的话，直接写台词，不加引号；只说对话里知道的事，不知道就问，不编具体消息，不照抄示例。{}",
        persona_system(view),
        if leave {
            "现在你想告辞了，直接写一句告辞的话。"
        } else {
            ""
        }
    );
    let mut messages: Vec<(&str, String)> = vec![
        ("system", system),
        ("user", "邻居：早上好，你要去哪儿？".into()),
        ("assistant", "早啊！我去前面转转，看看有什么新鲜事。".into()),
        ("user", "邻居：听说镇上最近来了新面孔？".into()),
        ("assistant", "我也才来不久，还没认全呢，你见到谁了？".into()),
    ];
    for (name, text, mine) in &entries {
        let (role, content) = if *mine {
            ("assistant", text.clone())
        } else {
            ("user", format!("{name}：{text}"))
        };
        if let Some(last) = messages.last_mut() {
            if last.0 == role {
                last.1.push('\n');
                last.1.push_str(&content);
                continue;
            }
        }
        messages.push((role, content));
    }
    // 最后一条必须是 user（对方的话或提示），模型才接着写自己的台词。
    if messages.last().map(|(role, _)| *role) != Some("user") {
        messages.push(("user", "（轮到你说话了）".into()));
    }
    let refs: Vec<(&str, &str)> = messages
        .iter()
        .map(|(role, content)| (*role, content.as_str()))
        .collect();
    let last_other = entries
        .iter()
        .rev()
        .find(|(_, _, mine)| !mine)
        .map(|(_, text, _)| text.as_str())
        .unwrap_or("");
    let own_prefix = format!("{}：", view.name);
    let partner_prefix = format!("{partner}：");
    let mut reject: Vec<&str> = vec!["你：", own_prefix.as_str(), partner_prefix.as_str()];
    if last_other.chars().count() >= 6 {
        reject.push(last_other);
    }
    write_text(&refs, 48, 60, &reject)
}

/// 整理轮次：决策头不参与，由 1.5B 把这一批经历概括成一段摘要，不写主题笔记。
fn reflection_decision(request: &AgentRequest) -> Result<ModelReply, ModelError> {
    let view = view_of(request);
    let mut through = 0u64;
    let mut experiences = Vec::new();
    for message in request
        .messages
        .iter()
        .rev()
        .filter(|m| m.role == Role::User)
    {
        let Ok(value) = serde_json::from_str::<Value>(&message.content) else {
            continue;
        };
        if let Some(task) = value.get("reflection_task") {
            through = task["through"].as_u64().unwrap_or(0);
            experiences = value["new_experiences"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|item| {
                    let text = item["text"].as_str()?;
                    let at = item["at"].as_str().unwrap_or("");
                    Some(format!("{at} {text}"))
                })
                .collect();
            break;
        }
    }
    if through == 0 {
        return Ok(ModelReply {
            thought: String::new(),
            calls: vec![],
            usage: Some(Usage::default()),
        });
    }
    let material = truncate_chars(&experiences.join("\n"), 1200);
    let system = format!(
        "你是小镇居民{}。用第一人称概括这段时间的经历：只写发生的事实和变化，不超过100字，不写数值和道具编号，不写建议。",
        view.name
    );
    let user = if material.is_empty() {
        "这段时间没有新经历，用一句话记下此刻的状态。".to_string()
    } else {
        material
    };
    let summary = write_text(
        &[
            ("system", &system),
            ("user", "D1 07:00 阿树从南入口来到小镇，住在北岸一号。\nD1 07:10 阿树往中心广场去了。\nD1 07:25 到达中心广场。"),
            ("assistant", "D1 早上，阿树从南入口来到小镇，住进北岸一号，随后走到中心广场。"),
            ("user", &user),
        ],
        160,
        200,
        &[],
    )?;
    let summary = if summary.trim().is_empty() {
        format!("{} 这段时间的经历已整理。", view.clock)
    } else {
        summary
    };
    let reply = ModelReply {
        thought: String::new(),
        calls: vec![tool_call(
            request,
            0,
            "reflect",
            json!({"through_event":through,"summary":summary,"notes":[]}),
        )],
        usage: Some(Usage::default()),
    };
    reply.validate()?;
    Ok(reply)
}

/// 村民的一次 JEV 混合请求：决策头给出工具调用，1.5B 写文字。
pub fn complete(request: &AgentRequest) -> Result<ModelReply, ModelError> {
    if !ready() {
        return Err(ModelError::NotSent(format!("{NAME}的模型文件不存在")));
    }
    match request.stamp.kind {
        RequestKind::Life => life_decision(request),
        RequestKind::Chat => chat_decision(request),
        RequestKind::Reflection => reflection_decision(request),
    }
}

#[cfg(test)]
mod text_tests {
    use super::{clean_text, looks_meta};

    #[test]
    fn text_cleaning_strips_narration_and_filters_meta() {
        assert_eq!(clean_text("我会说：我会尽力。", 40), "我会尽力。");
        assert_eq!(
            clean_text("（望向街道，沉默片刻）这里有些安静。", 40),
            "这里有些安静。"
        );
        assert!(!looks_meta("我会尽力。", &[]));
        assert!(looks_meta("座位：1 号 阿树", &[]));
        assert!(looks_meta("我先听听大家怎么说。", &["先听听"]));
        assert!(looks_meta("我是好人，别投我。我是好人，别投我。", &[]));
        assert!(looks_meta("User: 说一句", &[]));
    }
}
