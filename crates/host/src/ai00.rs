//! 内置 Ai00-X 引擎：原来要玩家自己起 `ai00-engine serve` 的「Ai00-X Engine（本地）」，
//! 现在由世界进程用应用自带的 ai00-engine 按需启动，退出时跟着停；引擎自己退出时下一次请求重新起。
//!
//! 模型是模型目录里的 `.gguf` 文件（默认用 ai00-engine 的 shoumenchougou 目录，可用
//! `AI_TOWN_AI00_MODEL_DIR` 或配置 `ai00_model_dir` 换）。启动时写一份 `--router` 表，每个
//! `.gguf` 一节；请求里的 model 填节名，引擎按需加载并在不同模型间切换（同一时间只加载一个）。
use crate::application::{self, Application};
use agent::completion::{self, ModelError};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

/// 村民绑定的服务编号（沿用原来的 ai00-x，旧存档和 providers.json 不用改）。
pub const PROVIDER: &str = "ai00-x";
/// 给玩家看的服务名。
pub const NAME: &str = "内置 Ai00-X 引擎";
/// 模型目录里优先选的模型名（文件去掉 .gguf）；没有它时用目录里排在最前的。
pub const DEFAULT_MODEL: &str = "rwkv7-g1n-1.5b-Q4_K_M";
const SERVER: &str = if cfg!(windows) {
    "ai00-engine.exe"
} else {
    "ai00-engine"
};
const CONTEXT: &str = "32768";
const SLOTS: &str = "4";
const START_TIMEOUT: Duration = Duration::from_secs(120);
#[cfg(target_os = "android")]
const SHELL: &str = "/system/bin/sh";
#[cfg(not(any(target_os = "android", windows)))]
const SHELL: &str = "/bin/sh";
const PREFERRED: [&str; 12] = [
    "rwkv7-g1n-1.5b-Q4_K_M",
    "rwkv7-g1n-7.2b-Q4_K_M",
    "rwkv7-g1n-2.9b-Q4_K_M",
    "rwkv7-g1d-0.4b-Q4_K_M",
    "rwkv7-g1d-0.1b-Q4_K_M",
    "rwkv7-g1n-7.2b-Q8_0",
    "rwkv7-g1n-2.9b-Q8_0",
    "rwkv7-g1n-1.5b-Q8_0",
    "rwkv7-g1d-0.4b-Q8_0",
    "rwkv7-g1d-0.1b-Q8_0",
    "rwkv7-g1n-13.3b-Q4_K_M",
    "rwkv7-g1n-13.3b-Q8_0",
];

struct Paths {
    server: PathBuf,
    model_dir: PathBuf,
    /// 引擎日志和 router 表放在哪：世界进程用 AI_TOWN_LOG_DIR（小镇的 logs）；管理服务
    /// （首页连通测试）没有这个环境变量，放到用户数据目录的 logs，不写进安装目录。
    logs: PathBuf,
}

static PATHS: OnceLock<Paths> = OnceLock::new();
static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

/// 应用带没带推理程序。带着就能选内置 Ai00-X 引擎；模型目录里没有 .gguf 时村民等着。
pub fn supported(app: &Application) -> bool {
    Path::new(&app.builtin_model_path).join(SERVER).is_file()
}

/// 开镇时记下推理程序和模型目录；应用没带推理程序时返回 false，设定里不出现内置引擎。
pub fn configure(app: &Application) -> bool {
    if !supported(app) {
        return false;
    }
    let logs = std::env::var_os("AI_TOWN_LOG_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(&app.credentials_path)
                .parent()
                .and_then(Path::parent)
                .map(|root| root.join("logs"))
                .unwrap_or_else(application::log_dir)
        });
    let _ = PATHS.set(Paths {
        server: Path::new(&app.builtin_model_path).join(SERVER),
        model_dir: app.ai00_model_dir(),
        logs,
    });
    true
}

/// 模型目录里能选的模型名（按偏好排，文件去掉 .gguf）。管理服务（首页设定）也直接调这个。
pub fn models_for(app: &Application) -> Vec<String> {
    scan(&app.ai00_model_dir())
}

/// 本进程已配置的模型目录里能选的模型名。
pub fn models() -> Vec<String> {
    PATHS.get().map(|p| scan(&p.model_dir)).unwrap_or_default()
}

/// 服务端默认填的模型名：目录里有 DEFAULT_MODEL 用它，否则用排在最前的。
pub fn default_model(models: &[String]) -> String {
    if models.iter().any(|m| m == DEFAULT_MODEL) {
        DEFAULT_MODEL.into()
    } else {
        models.first().cloned().unwrap_or_default()
    }
}

fn rank(name: &str) -> usize {
    PREFERRED
        .iter()
        .position(|p| *p == name)
        .unwrap_or(PREFERRED.len())
}

fn scan(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            if !path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                return None;
            }
            let stem = path.file_stem()?.to_str()?.to_string();
            let lower = stem.to_ascii_lowercase();
            // 多模态投影和多分片模型的后续分片不能单独当模型选
            if lower.starts_with("mmproj") || lower.contains("-of-") {
                return None;
            }
            Some(stem)
        })
        .collect();
    names.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    names
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\']) && name != "." && name != ".."
}

fn model_path(model: &str) -> Result<PathBuf, ModelError> {
    let paths = PATHS
        .get()
        .ok_or_else(|| ModelError::NotSent(format!("这个版本没有带{NAME}")))?;
    let name = model.strip_suffix(".gguf").unwrap_or(model);
    if !valid_name(name) {
        return Err(ModelError::NotSent(format!("{NAME}的模型名无效：{model}")));
    }
    let path = paths.model_dir.join(format!("{name}.gguf"));
    if path.is_file() {
        return Ok(path);
    }
    let available = scan(&paths.model_dir);
    let detail = if available.is_empty() {
        format!("模型目录 {} 里没有 .gguf 文件", paths.model_dir.display())
    } else {
        format!("可用模型：{}", available.join("、"))
    };
    Err(ModelError::NotSent(format!(
        "{NAME}里找不到模型「{model}」；{detail}"
    )))
}

/// 放开就停掉服务的东西：sh 的 stdin（握着不写，见 builtin::WATCH），Windows 上是装着服务的作业。
#[cfg(not(windows))]
type Guard = std::process::ChildStdin;
#[cfg(windows)]
type Guard = std::os::windows::io::OwnedHandle;

struct Running {
    base: String,
    child: Child,
    guard: Option<Guard>,
    /// 起服务时写进 router 的模型表；目录里的模型变了就重启服务换新的表
    models: Vec<String>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.guard.take();
        let _ = self.child.wait();
    }
}

/// 起服务没成功的原因；`retry_cpu` 表示进程还没就绪就退出了，可能只是没有可用 GPU。
struct SpawnFailure {
    message: String,
    retry_cpu: bool,
}

fn router_text(paths: &Paths, models: &[String]) -> String {
    let mut out =
        String::from("# 内置 Ai00-X 引擎的模型表：每个 .gguf 一节，请求的 model 填节名\n");
    for name in models {
        let file = paths.model_dir.join(format!("{name}.gguf"));
        let path = file
            .to_string_lossy()
            .replace('\\', "/")
            .replace('"', "\\\"");
        let section = name.replace('"', "\\\"");
        out.push_str(&format!("\n[\"{section}\"]\nmodel = \"{path}\"\n"));
    }
    out
}

fn start(paths: &Paths, models: &[String]) -> Result<Running, ModelError> {
    let fail = |message: String| ModelError::NotSent(format!("{NAME}没能启动：{message}"));
    match spawn(paths, models, true) {
        Ok(server) => Ok(server),
        Err(gpu) if gpu.retry_cpu => spawn(paths, models, false).map_err(|cpu| {
            fail(format!(
                "{}；改用 CPU 模式也没起来：{}",
                gpu.message, cpu.message
            ))
        }),
        Err(gpu) => Err(fail(gpu.message)),
    }
}

fn spawn(paths: &Paths, models: &[String], gpu: bool) -> Result<Running, SpawnFailure> {
    let fail = |message: String| SpawnFailure {
        message,
        retry_cpu: false,
    };
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|e| fail(format!("找不到空闲端口：{e}")))?;
    let logs = &paths.logs;
    let log_path = logs.join("ai00-engine.log");
    let log = fs::create_dir_all(logs)
        .and_then(|()| File::options().create(true).append(true).open(&log_path))
        .map_err(|e| fail(format!("打不开日志 {}：{e}", log_path.display())))?;
    let output = log
        .try_clone()
        .map_err(|e| fail(format!("打不开日志 {}：{e}", log_path.display())))?;
    let router = logs.join("ai00-router.toml");
    fs::write(&router, router_text(paths, models))
        .map_err(|e| fail(format!("写不了模型表 {}：{e}", router.display())))?;
    #[cfg(not(windows))]
    let mut command = Command::new(SHELL);
    #[cfg(not(windows))]
    command
        .args(["-c", crate::builtin::WATCH, "sh"])
        .arg(&paths.server);
    #[cfg(windows)]
    let mut command = Command::new(&paths.server);
    command
        .arg("serve")
        .arg("--router")
        .arg(&router)
        .arg("--addr")
        .arg(format!("127.0.0.1:{port}"))
        .args(["--ctx", CONTEXT, "--kv", "q8"])
        .args(["--think", "false", "--no-webui"]);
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
        guard,
        models: models.to_vec(),
    };
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if !matches!(server.child.try_wait(), Ok(None)) {
            return Err(SpawnFailure {
                message: format!("服务退出了，详情见 {}", log_path.display()),
                retry_cpu: gpu,
            });
        }
        // 还没加载模型时 /health 会回 503；收到任何 HTTP 响应就说明服务已经在监听
        match ureq::get(&format!("{}/health", server.base))
            .timeout(Duration::from_secs(2))
            .call()
        {
            Ok(_) => return Ok(server),
            Err(ureq::Error::Status(_, _)) => return Ok(server),
            Err(ureq::Error::Transport(_)) => {}
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(fail(format!(
        "{} 秒内没有就绪，详情见 {}",
        START_TIMEOUT.as_secs(),
        log_path.display()
    )))
}

/// 服务在跑、router 模型表也没变就用它；没起、退出了或模型目录变了就（重新）起一个。
fn ensure() -> Result<String, ModelError> {
    let paths = PATHS
        .get()
        .ok_or_else(|| ModelError::NotSent(format!("这个版本没有带{NAME}")))?;
    let models = scan(&paths.model_dir);
    if models.is_empty() {
        return Err(ModelError::NotSent(format!(
            "{NAME}还没有模型：把 .gguf 放到 {}",
            paths.model_dir.display()
        )));
    }
    let mut running = RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(server) = running.as_mut() {
        if matches!(server.child.try_wait(), Ok(None)) && server.models == models {
            return Ok(server.base.clone());
        }
    }
    *running = None;
    let server = start(paths, &models)?;
    let base = server.base.clone();
    *running = Some(server);
    Ok(base)
}

/// 停掉本进程起的引擎。管理服务测完连通就调它，免得测试用的引擎一直占着显存；
/// 世界进程里引擎退出后的重试也走这里。
pub fn shutdown() {
    *RUNNING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
}

/// 一次补全：模型名填 router 的节名（文件名去掉 .gguf），引擎按需加载/切换模型。
pub fn complete(model: &str, body: &Value) -> Result<Value, ModelError> {
    model_path(model)?;
    let model = model.strip_suffix(".gguf").unwrap_or(model);
    let mut request = body.clone();
    request["model"] = json!(model);
    for attempt in 0..2 {
        let base = ensure()?;
        match ureq::post(&format!("{base}/v1/chat/completions"))
            .timeout(Duration::from_secs(300))
            .send_json(request.clone())
        {
            Ok(response) => {
                return response
                    .into_json()
                    .map_err(|e| ModelError::Network(format!("读取{NAME}的回复失败：{e}")));
            }
            Err(ureq::Error::Status(code, response)) => {
                let detail = response.into_string().unwrap_or_default();
                return Err(completion::http_error(code, &detail));
            }
            Err(ureq::Error::Transport(e)) => {
                // 本地引擎刚退出或连接断了：重启一次再试，仍不行才把错误交给村民
                shutdown();
                if attempt == 1 {
                    return Err(ModelError::Network(format!("{NAME}没有响应：{e}")));
                }
            }
        }
    }
    unreachable!("attempt 循环里一定已经返回")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_lists_single_gguf_models_in_preferred_order() {
        let dir = std::env::temp_dir().join(format!("ai00-scan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for name in [
            "rwkv7-g1n-1.5b-Q4_K_M.gguf",
            "rwkv7-g1n-7.2b-Q4_K_M.gguf",
            "mmproj-test.gguf",
            "split-00001-of-00002.gguf",
            "notes.txt",
        ] {
            fs::write(dir.join(name), b"x").unwrap();
        }
        assert_eq!(
            scan(&dir),
            vec!["rwkv7-g1n-1.5b-Q4_K_M", "rwkv7-g1n-7.2b-Q4_K_M"]
        );
        assert_eq!(default_model(&scan(&dir)), "rwkv7-g1n-1.5b-Q4_K_M");
        let _ = fs::remove_dir_all(&dir);
    }
}
