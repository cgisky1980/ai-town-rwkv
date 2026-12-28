//! 内置模型：游戏自己的小模型，选了就能用，不填地址和密钥。推理程序用 Ai00-X Engine 的 ai00-engine，
//! 随应用带；模型文件 model.gguf 第一次用到时下载到用户数据目录（下载和更新见 builtin_store.rs）；村民第一次
//! 用到时由世界进程在本机起服务，世界进程退出时服务跟着停。
//!
//! 请求交给 ai00-engine 的 OpenAI 兼容 /v1/chat/completions：引擎按 GGUF 自带的 Qwen 模板把消息和工具渲染成
//! 和训练时一致的题面（题面模板见 agent::builtin），回复是标准 OpenAI 格式，和在线模型走同一条解析。
use crate::application::{self, Application};
use agent::{
    builtin,
    completion::{self, ModelError},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime},
};

/// 村民绑定的服务编号。不写进 providers.json：应用带着内置模型就能选。
pub const PROVIDER: &str = "builtin";
/// 给玩家看的服务名。
pub const NAME: &str = "内置模型";
/// 模型和游戏对得上的格式号：训练时的题面模板（agent::builtin）、工具定义的写法、推理程序的版本，任何一处
/// 改得旧模型用不了、或者新模型离不开新游戏时加一。发布清单里每个版本都记着格式号，游戏只取自己这一号的。
pub const FORMAT: u32 = 1;
const SERVER: &str = if cfg!(windows) {
    "ai00-engine.exe"
} else {
    "ai00-engine"
};
pub(crate) const MODEL: &str = "model.gguf";
/// 引擎里的模型别名：请求里的 model 写它，/v1/models 也列它。
const ALIAS: &str = "ai-town-villager";
/// 并行槽和村民请求的并发上限一致；ai00-engine 每个槽各占一份上下文，一个请求最多 3.2 万 token。
const SLOTS: &str = "4";
const CONTEXT: &str = "32768";
/// 采样参数和训练后实跑评测时一致。
const TEMPERATURE: f64 = 0.6;
const TOP_P: f64 = 0.9;
const TOP_K: u64 = 20;
/// 模型载入（第一次还要编译 GPU 程序）最多等这么久。
const START_TIMEOUT: Duration = Duration::from_secs(120);

/// 服务外面套一层 sh：stdin 是连着世界进程的管道，世界进程不管怎样退出（含被强杀），管道一断就停掉
/// 服务；服务自己退出时 sh 也退出，下一次请求重新起。后台命令的 stdin 会被换成 /dev/null，所以先存到 3 号。
/// Windows 上没有 sh，服务放进一个作业，作业句柄一关就结束（process::end_with_handle）。
#[cfg(not(windows))]
pub(crate) const WATCH: &str = r#"exec 3<&0; "$@" 3<&- & pid=$!; (read -r _ <&3; kill $pid) & reader=$!; wait $pid; kill $reader 2>/dev/null"#;
#[cfg(target_os = "android")]
const SHELL: &str = "/system/bin/sh";
#[cfg(not(any(target_os = "android", windows)))]
const SHELL: &str = "/bin/sh";

/// 应用带没带推理程序。带着就能选内置模型，模型文件还没下载时村民先等着。
pub fn supported(app: &Application) -> bool {
    Path::new(&app.builtin_model_path).join(SERVER).is_file()
}

/// 世界进程里推理程序和模型文件的位置，开镇时设一次。
struct Paths {
    server: PathBuf,
    model: PathBuf,
}

static PATHS: OnceLock<Paths> = OnceLock::new();

/// 开镇时记下推理程序和模型文件的位置；应用没带推理程序时返回 false，设定里不出现内置模型。
pub fn configure(app: &Application) -> bool {
    if !supported(app) {
        return false;
    }
    let _ = PATHS.set(Paths {
        server: Path::new(&app.builtin_model_path).join(SERVER),
        model: Path::new(app.builtin_store()).join(MODEL),
    });
    true
}

/// 模型文件在不在：还没下载完或删掉了时，用它的村民等着。每拍都问，一秒内的结果直接用。
pub fn ready() -> bool {
    static SEEN: Mutex<Option<(Instant, bool)>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((at, ready)) = *seen {
        if at.elapsed() < Duration::from_secs(1) {
            return ready;
        }
    }
    let ready = PATHS.get().is_some_and(|paths| paths.model.is_file());
    *seen = Some((Instant::now(), ready));
    ready
}

/// 模型文件是哪一份：新版下载好时整个换掉文件，修改时间和大小跟着变。
fn stamp(model: &Path) -> Option<(SystemTime, u64)> {
    let meta = fs::metadata(model).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// 服务还在用换下来的旧模型：新版是小镇开着时下好的，要重启服务才用得上。
pub fn stale() -> bool {
    let Some(paths) = PATHS.get() else {
        return false;
    };
    let mut running = RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    running.as_mut().is_some_and(|server| {
        matches!(server.child.try_wait(), Ok(None))
            && stamp(&paths.model).is_some_and(|now| Some(now) != server.stamp)
    })
}

/// 停掉服务，下一次请求用现在的模型文件重新起。正在等回复的村民这一次算失败，稍后重试。
pub fn restart() {
    *RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
}

/// 放开就停掉服务的东西：sh 的 stdin（握着不写，见 WATCH），Windows 上是装着服务的作业。
#[cfg(not(windows))]
type Guard = std::process::ChildStdin;
#[cfg(windows)]
type Guard = std::os::windows::io::OwnedHandle;

struct Running {
    base: String,
    child: Child,
    /// 起服务时模型文件是哪一份，见 stale。
    stamp: Option<(SystemTime, u64)>,
    guard: Option<Guard>,
}

impl Drop for Running {
    fn drop(&mut self) {
        // 关掉管道（sh 停掉服务后自己退出）或作业；回收它，不留僵尸进程
        self.guard.take();
        let _ = self.child.wait();
    }
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

/// 一次补全：消息和工具原样送 /v1/chat/completions，题面由引擎按 GGUF 模板渲染，回复整理成标准格式。
pub fn complete(body: &Value) -> Result<Value, ModelError> {
    let paths = PATHS
        .get()
        .ok_or_else(|| ModelError::NotSent(format!("这个版本没有带{NAME}")))?;
    if !paths.model.is_file() {
        return Err(ModelError::NotSent(format!("{NAME}还没下载好")));
    }
    let base = ensure(paths)?;
    // 采样参数和训练后实跑评测时一致；关掉思考，和训练模板里空的 <think> 块一致
    let mut request = body.clone();
    request["model"] = json!(ALIAS);
    request["temperature"] = json!(TEMPERATURE);
    request["top_p"] = json!(TOP_P);
    request["top_k"] = json!(TOP_K);
    request["reasoning_effort"] = json!("none");
    let mut response: Value = match ureq::post(&format!("{base}/v1/chat/completions"))
        .timeout(Duration::from_secs(300))
        .send_json(request)
    {
        Ok(response) => response
            .into_json()
            .map_err(|e| ModelError::Network(format!("读取{NAME}的回复失败：{e}")))?,
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            return Err(completion::http_error(code, &detail));
        }
        Err(ureq::Error::Transport(e)) => {
            forget_if_stopped();
            return Err(ModelError::Network(format!("{NAME}没有响应：{e}")));
        }
    };
    // 交谈编号只能照抄题面：模型只抄出中间一段时按题面补全（见 agent::builtin::whole_id）
    if let Ok(prompt) = builtin::prompt(body) {
        if let Some(calls) = response["choices"][0]["message"]["tool_calls"].as_array_mut() {
            for call in calls {
                let Some(raw) = call["function"]["arguments"].as_str() else {
                    continue;
                };
                let Ok(mut arguments) = serde_json::from_str::<Value>(raw) else {
                    continue;
                };
                let Some(Value::String(id)) = arguments.get("interaction_id").cloned() else {
                    continue;
                };
                if let Some(whole) = builtin::whole_id(&id, &prompt) {
                    arguments["interaction_id"] = Value::String(whole);
                    call["function"]["arguments"] = Value::String(arguments.to_string());
                }
            }
        }
    }
    Ok(response)
}

/// 服务在跑就用它，没起或已经退出就（重新）起一个。起服务时其他请求在锁上等着。
fn ensure(paths: &Paths) -> Result<String, ModelError> {
    let mut running = RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(server) = running.as_mut() {
        if matches!(server.child.try_wait(), Ok(None)) {
            return Ok(server.base.clone());
        }
    }
    *running = None;
    let server = start(paths)?;
    let base = server.base.clone();
    *running = Some(server);
    Ok(base)
}

/// 连不上时看一眼服务还在不在；不在了就忘掉，下一次请求重新起。
fn forget_if_stopped() {
    let mut running = RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if running
        .as_mut()
        .is_some_and(|server| !matches!(server.child.try_wait(), Ok(None)))
    {
        *running = None;
    }
}

/// 起服务没成功的原因；`retry_cpu` 表示进程还没就绪就退出了，可能只是没有可用 GPU。
struct SpawnFailure {
    message: String,
    retry_cpu: bool,
}

fn start(paths: &Paths) -> Result<Running, ModelError> {
    let fail = |message: String| ModelError::NotSent(format!("内置模型没能启动：{message}"));
    match spawn(paths, true) {
        Ok(server) => Ok(server),
        // 没有可用 GPU 时引擎开不了 --gpu（--parallel 也要 --gpu）：退回 CPU 单请求再起一次
        Err(gpu) if gpu.retry_cpu => spawn(paths, false).map_err(|cpu| {
            fail(format!(
                "{}；改用 CPU 模式也没起来：{}",
                gpu.message, cpu.message
            ))
        }),
        Err(gpu) => Err(fail(gpu.message)),
    }
}

fn spawn(paths: &Paths, gpu: bool) -> Result<Running, SpawnFailure> {
    let fail = |message: String| SpawnFailure {
        message,
        retry_cpu: false,
    };
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|e| fail(format!("找不到空闲端口：{e}")))?;
    let logs = application::log_dir();
    let log_path = logs.join("builtin-model.log");
    let log = fs::create_dir_all(&logs)
        .and_then(|()| File::options().create(true).append(true).open(&log_path))
        .map_err(|e| fail(format!("打不开日志 {}：{e}", log_path.display())))?;
    let output = log
        .try_clone()
        .map_err(|e| fail(format!("打不开日志 {}：{e}", log_path.display())))?;
    #[cfg(not(windows))]
    let mut command = Command::new(SHELL);
    #[cfg(not(windows))]
    command.args(["-c", WATCH, "sh"]).arg(&paths.server);
    #[cfg(windows)]
    let mut command = Command::new(&paths.server);
    command
        .arg("serve")
        .arg("--model")
        .arg(&paths.model)
        .arg("--alias")
        .arg(ALIAS)
        .arg("--addr")
        .arg(format!("127.0.0.1:{port}"))
        .args(["--ctx", CONTEXT, "--kv", "q8"])
        // 不开思考：和训练模板里空的 <think> 块一致
        .args(["--think", "false"])
        .arg("--no-webui");
    if gpu {
        command.args(["--gpu", "--parallel", SLOTS]);
    }
    let mut child = crate::process::no_console(&mut command)
        .stdin(Stdio::piped())
        .stdout(output)
        .stderr(log)
        .spawn()
        .map_err(|e| fail(e.to_string()))?;
    #[cfg(not(windows))]
    let guard = child.stdin.take();
    #[cfg(windows)]
    let guard = match crate::process::end_with_handle(&child) {
        Ok(job) => Some(job),
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(fail(e.to_string()));
        }
    };
    let mut server = Running {
        base: format!("http://127.0.0.1:{port}"),
        child,
        stamp: stamp(&paths.model),
        guard,
    };
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if !matches!(server.child.try_wait(), Ok(None)) {
            return Err(SpawnFailure {
                message: format!("服务退出了，详情见 {}", log_path.display()),
                retry_cpu: gpu,
            });
        }
        let health = ureq::get(&format!("{}/health", server.base))
            .timeout(Duration::from_secs(2))
            .call();
        if health.is_ok() {
            return Ok(server);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(fail(format!(
        "{} 秒内没有就绪，详情见 {}",
        START_TIMEOUT.as_secs(),
        log_path.display()
    )))
}
