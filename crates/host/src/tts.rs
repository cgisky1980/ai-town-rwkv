//! 本机语音合成：用应用自带的 ai00-engine tts（Qwen3-TTS）把玩法里的发言读出来。
//! 管理服务收到前端的 /api/towns/tts 请求时调用这里，按需起引擎，按居民编号从
//! `<tts_model_dir>/preset_speakers/` 里稳定挑一个音色；合成结果转成 24 kHz 单声道 16 位 WAV 并缓存。
use crate::application::Application;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File},
    io::Read,
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

const SERVER: &str = if cfg!(windows) {
    "ai00-engine.exe"
} else {
    "ai00-engine"
};
const START_TIMEOUT: Duration = Duration::from_secs(120);
const CACHE_CAP: usize = 64;
const MAX_TEXT_CHARS: usize = 220;
/// 优先挑这些人声类别，避开方言和童声。
const PREFERRED: [&str; 6] = [
    "female_youth",
    "male_youth",
    "female_mid",
    "male_mid",
    "female_old",
    "male_old",
];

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

static ENGINE: Mutex<Option<Running>> = Mutex::new(None);
static SYNTH: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct Cache {
    map: HashMap<String, Arc<Vec<u8>>>,
    order: VecDeque<String>,
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

#[derive(Deserialize)]
struct RawVoice {
    #[serde(default)]
    ref_text: String,
    #[serde(default)]
    audio_codes: Vec<i64>,
    #[serde(default)]
    speaker_embedding: Vec<f32>,
    #[serde(default)]
    spk_emb: Vec<f32>,
}

struct Voice {
    ref_text: String,
    audio_codes: Vec<i64>,
    speaker_embedding: Vec<f32>,
}

fn voices() -> &'static Mutex<HashMap<PathBuf, Arc<Voice>>> {
    static VOICES: OnceLock<Mutex<HashMap<PathBuf, Arc<Voice>>>> = OnceLock::new();
    VOICES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 给一段发言合成 WAV。`voice_key` 是居民编号：同一个居民始终用同一个音色。
pub fn synthesize(app: &Application, text: &str, voice_key: &str) -> Result<Vec<u8>, String> {
    let text = normalize_text(text);
    if text.is_empty() {
        return Err("语音文本为空".into());
    }
    let engine = Path::new(&app.builtin_model_path).join(SERVER);
    if !engine.is_file() {
        return Err("这个版本没有带语音推理程序".into());
    }
    let model_dir = app.tts_model_dir().ok_or_else(|| {
        "没有配置语音模型目录（AI_TOWN_TTS_MODEL_DIR 或 tts_model_dir）".to_string()
    })?;
    if !model_dir.join("preset_speakers").is_dir() {
        return Err(format!(
            "语音模型目录缺少 preset_speakers：{}",
            model_dir.display()
        ));
    }
    let voice_path = pick_voice(&model_dir, voice_key)?;
    let key = format!("{}\n{text}", voice_path.display());
    if let Some(hit) = cache_get(&key) {
        return Ok(hit.as_ref().clone());
    }
    let _serial = SYNTH
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(hit) = cache_get(&key) {
        return Ok(hit.as_ref().clone());
    }
    let voice = load_voice(&voice_path)?;
    let base = ensure_engine(&engine, &model_dir, app)?;
    let body = json!({
        "text": text,
        "voice": {
            "ref_text": voice.ref_text,
            "audio_codes": voice.audio_codes,
            "speaker_embedding": voice.speaker_embedding,
        },
        "temperature": 0.7,
        "top_k": 40,
        "top_p": 0.9,
        "stream": false,
    });
    let response = match ureq::post(&format!("{base}/v1/tts"))
        .timeout(Duration::from_secs(180))
        .send_json(body)
    {
        Ok(response) => response,
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            return Err(format!("语音合成失败（HTTP {code}）：{detail}"));
        }
        Err(ureq::Error::Transport(error)) => {
            forget_if_stopped();
            return Err(format!("语音服务没有响应：{error}"));
        }
    };
    let mut pcm = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut pcm)
        .map_err(|e| format!("读取语音失败：{e}"))?;
    let wav = pcm_to_wav(&pcm)?;
    cache_put(key, wav.clone());
    Ok(wav)
}

fn cache_get(key: &str) -> Option<Arc<Vec<u8>>> {
    let cache = cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.map.get(key).cloned()
}

fn cache_put(key: String, bytes: Vec<u8>) {
    let mut cache = cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if cache.map.contains_key(&key) {
        return;
    }
    while cache.order.len() >= CACHE_CAP {
        if let Some(old) = cache.order.pop_front() {
            cache.map.remove(&old);
        }
    }
    cache.order.push_back(key.clone());
    cache.map.insert(key, Arc::new(bytes));
}

fn forget_if_stopped() {
    let mut engine = ENGINE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if engine
        .as_mut()
        .is_some_and(|running| !matches!(running.child.try_wait(), Ok(None)))
    {
        *engine = None;
    }
}

fn free_port() -> Result<u16, String> {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|e| format!("找不到空闲端口：{e}"))
}

fn log_file(app: &Application) -> Result<(File, File), String> {
    let path = Path::new(&app.credentials_path).with_file_name("tts.log");
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    File::options()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("打不开语音日志 {}：{e}", path.display()))
        .and_then(|file| {
            file.try_clone()
                .map(|second| (file, second))
                .map_err(|e| format!("打不开语音日志 {}：{e}", path.display()))
        })
}

fn start_engine(
    engine: &Path,
    model_dir: &Path,
    app: &Application,
    gpu: bool,
) -> Result<Running, String> {
    let (out, err) = log_file(app)?;
    let port = free_port()?;
    let base = format!("http://127.0.0.1:{port}");
    let mut command = Command::new(engine);
    command
        .arg("tts")
        .arg("--model-dir")
        .arg(model_dir)
        .arg("--quant")
        .arg("q4_k_m")
        .arg("--addr")
        .arg(format!("127.0.0.1:{port}"));
    if gpu {
        command.arg("--gpu");
    }
    let mut child = crate::process::no_console(&mut command)
        .stdin(Stdio::piped())
        .stdout(out)
        .stderr(err)
        .spawn()
        .map_err(|e| format!("语音服务没能启动：{e}"))?;
    #[cfg(not(windows))]
    let guard = child.stdin.take();
    #[cfg(windows)]
    let guard = match crate::process::end_with_handle(&child) {
        Ok(job) => Some(job),
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("语音服务没能启动：{e}"));
        }
    };
    let mut running = Running { base, child, guard };
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if !matches!(running.child.try_wait(), Ok(None)) {
            return Err("语音服务退出了，详情见用户配置目录的 tts.log".into());
        }
        if ureq::get(&format!("{}/health", running.base))
            .timeout(Duration::from_secs(2))
            .call()
            .is_ok()
        {
            return Ok(running);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(format!("语音服务 {} 秒内没有就绪", START_TIMEOUT.as_secs()))
}

fn ensure_engine(engine: &Path, model_dir: &Path, app: &Application) -> Result<String, String> {
    let mut running = ENGINE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(server) = running.as_mut() {
        if matches!(server.child.try_wait(), Ok(None)) {
            return Ok(server.base.clone());
        }
    }
    *running = None;
    let server = match start_engine(engine, model_dir, app, true) {
        Ok(server) => server,
        // 没有可用 GPU 时引擎开不了 --gpu：退回 CPU 再起一次
        Err(gpu) => start_engine(engine, model_dir, app, false)
            .map_err(|cpu| format!("{gpu}；改用 CPU 模式也没起来：{cpu}"))?,
    };
    let base = server.base.clone();
    *running = Some(server);
    Ok(base)
}

fn collect_voice_files(dir: &Path, base: &Path, depth: usize, out: &mut Vec<String>) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_voice_files(&path, base, depth + 1, out);
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.to_ascii_lowercase().ends_with(".json") {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if stem == "index" || stem == "voices-index" {
            continue;
        }
        if let Ok(rel) = path.strip_prefix(base) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn hash64(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn pick_voice(model_dir: &Path, voice_key: &str) -> Result<PathBuf, String> {
    let base = model_dir.join("preset_speakers");
    let mut all = Vec::new();
    collect_voice_files(&base, &base, 0, &mut all);
    if all.is_empty() {
        return Err(format!("语音音色目录是空的：{}", base.display()));
    }
    all.sort();
    let preferred: Vec<&String> = all
        .iter()
        .filter(|id| {
            id.split('/')
                .next()
                .is_some_and(|category| PREFERRED.contains(&category))
        })
        .collect();
    let pool: Vec<&String> = if preferred.is_empty() {
        all.iter().collect()
    } else {
        preferred
    };
    let key = if voice_key.trim().is_empty() {
        "default"
    } else {
        voice_key
    };
    let index = (hash64(key) % pool.len() as u64) as usize;
    Ok(base.join(pool[index]))
}

fn load_voice(path: &Path) -> Result<Arc<Voice>, String> {
    if let Some(voice) = voices()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(path)
        .cloned()
    {
        return Ok(voice);
    }
    let text =
        fs::read_to_string(path).map_err(|e| format!("读取音色 {} 失败：{e}", path.display()))?;
    let raw: RawVoice = serde_json::from_str(&text)
        .map_err(|e| format!("解析音色 {} 失败：{e}", path.display()))?;
    let speaker_embedding = if raw.speaker_embedding.is_empty() {
        raw.spk_emb
    } else {
        raw.speaker_embedding
    };
    if speaker_embedding.len() < 2048 {
        return Err(format!("音色 {} 缺少说话人向量", path.display()));
    }
    let voice = Arc::new(Voice {
        ref_text: raw.ref_text,
        audio_codes: raw.audio_codes,
        speaker_embedding,
    });
    voices()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(path.to_path_buf(), voice.clone());
    Ok(voice)
}

/// 引擎返回 24 kHz 单声道 f32le PCM，转成浏览器能直接播的 16 位 WAV。
fn pcm_to_wav(pcm: &[u8]) -> Result<Vec<u8>, String> {
    if pcm.is_empty() || pcm.len() % 4 != 0 {
        return Err(format!("语音数据长度无效：{} 字节", pcm.len()));
    }
    let samples = pcm.len() / 4;
    let data_len = samples * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24000u32.to_le_bytes());
    out.extend_from_slice(&(24000u32 * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for chunk in pcm.chunks_exact(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let sample = (value.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

/// 去掉前端可能传来的控制字符并压成一行，限制最长字数。
fn normalize_text(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(MAX_TEXT_CHARS)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{normalize_text, pcm_to_wav};

    #[test]
    fn pcm_becomes_playable_wav_header() {
        let mut pcm = Vec::new();
        for value in [0.0f32, 1.0, -1.0, 2.0] {
            pcm.extend_from_slice(&value.to_le_bytes());
        }
        let wav = pcm_to_wav(&pcm).expect("wav");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            24000
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(i16::from_le_bytes([wav[44], wav[45]]), 0);
        assert_eq!(i16::from_le_bytes([wav[46], wav[47]]), 32767);
        assert_eq!(i16::from_le_bytes([wav[48], wav[49]]), -32767);
        assert!(pcm_to_wav(&[0, 1]).is_err());
    }

    #[test]
    fn speech_text_is_trimmed_and_capped() {
        assert_eq!(normalize_text("  你好\n世界  "), "你好 世界");
        assert_eq!(
            normalize_text("啊".repeat(300).as_str()).chars().count(),
            220
        );
    }
}
