//! 模型服务的读、存与连通测试。世界进程的设定中心和管理服务（首页的「设定」）共用这一份，
//! 读写的都是 providers.json 与 credentials.json 这一对文件。
//! 回读只给密钥掩码；存密钥前先读一遍磁盘上的，别处刚存的密钥不会被旧内容盖掉。
//! 管理服务的几个请求、开着的各个小镇可能同时来存，存的时候锁着 providers.json 旁边的
//! providers.json.lock，一个存完下一个再读再存。
use crate::{ai00, application::Application, builtin, config, jev, llm, HostError};
use protocol::{ActiveModelChoice, ProviderConfigMsg, ProviderKeyMsg, ProviderView};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs::File, path::Path, time::Instant};

/// 配置回读：密钥只给掩码。应用配好的本地模型（内置 Ai00-X 引擎、JEV 决策 + 1.5B、内置模型）排在最前
/// （请人时先用本机自带的服务），它们不在配置文件里，也没有地址和密钥。
pub fn views(
    file: &config::ProvidersFile,
    credentials: &config::Credentials,
    with_builtin: bool,
    with_jev: bool,
    ai00_models: Option<Vec<String>>,
) -> Vec<ProviderView> {
    let local = [
        ai00_models.map(|models| ProviderView {
            id: ai00::PROVIDER.into(),
            name: ai00::NAME.into(),
            base_url: String::new(),
            key_mask: String::new(),
            model: ai00::default_model(&models),
            models,
        }),
        with_jev.then(|| ProviderView {
            id: jev::PROVIDER.into(),
            name: jev::NAME.into(),
            base_url: String::new(),
            key_mask: String::new(),
            model: jev::MODEL.into(),
            models: Vec::new(),
        }),
        with_builtin.then(|| ProviderView {
            id: builtin::PROVIDER.into(),
            name: builtin::NAME.into(),
            base_url: String::new(),
            key_mask: String::new(),
            model: String::new(),
            models: Vec::new(),
        }),
    ]
    .into_iter()
    .flatten();
    // 早先的安卓测试包把一条地址固定的 builtin 写进过配置；ai00-x 也以应用内置引擎为准：
    // 一律以应用自带的为准
    local
        .chain(file.providers.iter().filter(|p| !is_local(&p.id)).map(|p| {
            ProviderView {
                id: p.id.clone(),
                name: p.name.clone(),
                base_url: p.base_url.clone(),
                key_mask: credentials
                    .get(&p.id)
                    .map(|k| config::mask(k))
                    .unwrap_or_default(),
                model: p.model.clone(),
                models: Vec::new(),
            }
        }))
        .collect()
}

/// 不在 providers.json 里、由应用自带的本地服务商
pub fn is_local(id: &str) -> bool {
    id == builtin::PROVIDER || id == jev::PROVIDER || id == ai00::PROVIDER
}

/// 写入服务商表与工具模型；keys 里空密钥表示删掉那个服务商的密钥。返回写好后的密钥表。
pub fn save(
    providers_path: &str,
    credentials_path: &str,
    file: &config::ProvidersFile,
    keys: Vec<ProviderKeyMsg>,
) -> Result<config::Credentials, HostError> {
    let _lock = lock(providers_path)?;
    store(providers_path, credentials_path, file, keys)
}

/// 比较上次读取、盘上现值和本次提交。允许并发修改显示名或分别补密钥，
/// 但旧表不能把另一处改过的地址、模型或默认选择改回去，也不能误删后来新增的服务。
fn check_edit(
    previous: &config::ProvidersFile,
    existing: &config::ProvidersFile,
    next: &config::ProvidersFile,
) -> Result<(), HostError> {
    fn targets(file: &config::ProvidersFile) -> std::collections::BTreeMap<&str, (&str, &str)> {
        file.providers
            .iter()
            .filter(|p| !is_local(&p.id))
            .map(|p| (p.id.as_str(), (p.base_url.as_str(), p.model.as_str())))
            .collect()
    }
    let current = targets(existing);
    let old = targets(previous);
    let submitted = targets(next);
    let changed = old.keys().chain(current.keys()).any(|id| {
        let value = current.get(id);
        value != old.get(id) && value != submitted.get(id)
    });
    if changed || (existing.active != previous.active && existing.active != next.active) {
        return Err(HostError::Rejected(
            "其他页面改过模型服务，请重新打开设定后再保存".into(),
        ));
    }
    Ok(())
}

pub fn save_edit(
    providers_path: &str,
    credentials_path: &str,
    previous: &config::ProvidersFile,
    file: &config::ProvidersFile,
    keys: Vec<ProviderKeyMsg>,
) -> Result<config::Credentials, HostError> {
    let _lock = lock(providers_path)?;
    let existing = config::load_providers(providers_path)?;
    check_edit(previous, &existing, file)?;
    store(providers_path, credentials_path, file, keys)
}

/// 同时读两份文件，不能在两次换名之间读到新地址配旧密钥。尚未保存过的只读安装目录不建锁文件。
pub fn load(
    providers_path: &str,
    credentials_path: &str,
) -> Result<(config::ProvidersFile, config::Credentials), HostError> {
    let read = || {
        Ok((
            config::load_providers(providers_path)?,
            config::load_credentials(credentials_path)?,
        ))
    };
    let lock_path = format!("{providers_path}.lock");
    if !Path::new(&lock_path).exists() {
        let result = read()?;
        if !Path::new(&lock_path).exists() {
            return Ok(result);
        }
    }
    let _lock = lock(providers_path)?;
    read()
}

/// 等到别处存完再占住这对文件，返回的句柄关掉就放开；跨进程有效。读、改、写不锁的话，
/// 两次保存交错时会同时写同一个临时文件把配置写坏，只带改动项的密钥也会被后存的盖掉。
/// 拿着锁时不能再调 save，同一个线程再锁一次会一直等下去。
fn lock(providers_path: &str) -> Result<File, HostError> {
    let path = format!("{providers_path}.lock");
    let path = Path::new(&path);
    let locked = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => std::fs::create_dir_all(dir),
        _ => Ok(()),
    }
    .and_then(|()| crate::process::exclusive_lock(path, true));
    locked.map_err(|e| HostError::Io(format!("锁定模型配置 {} 失败：{e}", path.display())))
}

/// save 去掉锁的部分，调用方先拿着 lock。
fn store(
    providers_path: &str,
    credentials_path: &str,
    file: &config::ProvidersFile,
    keys: Vec<ProviderKeyMsg>,
) -> Result<config::Credentials, HostError> {
    let mut credentials = config::load_credentials(credentials_path)?;
    if keys.is_empty() {
        config::save_providers(providers_path, file)?;
    } else {
        for key in keys {
            if key.api_key.is_empty() {
                credentials.remove(&key.provider);
            } else {
                credentials.insert(key.provider, key.api_key);
            }
        }
        config::save_with_credentials(providers_path, file, credentials_path, &credentials)?;
    }
    Ok(credentials)
}

/// 连通测试的结果；连通时 message 是回复的开头。
pub struct TestOutcome {
    pub ok: bool,
    pub message: String,
    pub latency_ms: u64,
}

/// 和正式调用同一条 HTTP 通道发一句很短的话；没给临时密钥时用已存的。
pub fn test(
    provider: &ProviderConfigMsg,
    model: String,
    api_key: Option<String>,
    saved: &config::Credentials,
) -> TestOutcome {
    let target = llm::LlmTarget {
        provider: provider.id.clone(),
        model,
        base_url: provider.base_url.clone(),
        api_key: api_key
            .filter(|key| !key.is_empty())
            .or_else(|| saved.get(&provider.id).cloned()),
    };
    let start = Instant::now();
    let result = llm::chat_completion(&target, agent::completion::CONNECTION_TEST_PROMPT);
    let latency_ms = start.elapsed().as_millis() as u64;
    match result {
        Ok(text) => TestOutcome {
            ok: true,
            message: text.chars().take(80).collect(),
            latency_ms,
        },
        Err(error) => TestOutcome {
            ok: false,
            message: error.to_string(),
            latency_ms,
        },
    }
}

// ---------- 首页「设定」用的接口：管理服务直接调 ----------

#[derive(Deserialize)]
struct SaveRequest {
    previous: Option<config::ProvidersFile>,
    active: Option<ActiveModelChoice>,
    providers: Vec<ProviderConfigMsg>,
    #[serde(default)]
    keys: Vec<ProviderKeyMsg>,
}

#[derive(Deserialize)]
struct TestRequest {
    provider: ProviderConfigMsg,
    model: String,
    #[serde(default)]
    api_key: Option<String>,
}

fn parse<T: serde::de::DeserializeOwned>(body: &Value) -> Result<T, HostError> {
    T::deserialize(body).map_err(|e| HostError::Rejected(format!("请求格式不对：{e}")))
}

/// { active, providers }，密钥只有掩码。
pub fn read(app: &Application) -> Result<Value, HostError> {
    let (file, credentials) = load(&app.providers_path, &app.credentials_path)?;
    let views = views(
        &file,
        &credentials,
        builtin::supported(app),
        jev::supported(app),
        ai00::supported(app).then(|| ai00::models_for(app)),
    );
    Ok(json!({ "active": file.active, "providers": views }))
}

/// 保存后回读。首页只能添加或修改服务商：删掉的话，用着它的村民就找不到模型了，
/// 那要进小镇的设定里删，那里会先查哪些村民在用。
pub fn write(app: &Application, body: &Value) -> Result<Value, HostError> {
    let mut request: SaveRequest = parse(body)?;
    // 页面把回读到的整表带回来，本地模型也在里面；它们不进配置文件
    request.providers.retain(|p| !is_local(&p.id));
    if request
        .providers
        .iter()
        .any(|p| p.id.trim().is_empty() || p.base_url.trim().is_empty())
    {
        return Err(HostError::Rejected("模型服务缺少编号或地址".into()));
    }
    // 查有没有少带服务商和写入要在同一把锁里：查完之后小镇里刚添的服务商，也得算在里面
    let _guard = lock(&app.providers_path)?;
    let existing = config::load_providers(&app.providers_path)?;
    if let Some(gone) = existing
        .providers
        .iter()
        .find(|old| !is_local(&old.id) && !request.providers.iter().any(|p| p.id == old.id))
    {
        return Err(HostError::Rejected(format!(
            "这里不能删除模型服务「{}」，请进入小镇后在设定里删除",
            gone.name
        )));
    }
    let file = config::ProvidersFile {
        active: request.active,
        providers: request.providers,
    };
    if let Some(previous) = &request.previous {
        check_edit(previous, &existing, &file)?;
    }
    let credentials = store(
        &app.providers_path,
        &app.credentials_path,
        &file,
        request.keys,
    )?;
    let views = views(
        &file,
        &credentials,
        builtin::supported(app),
        jev::supported(app),
        ai00::supported(app).then(|| ai00::models_for(app)),
    );
    Ok(json!({ "active": file.active, "providers": views }))
}

/// 连通测试：{ provider, ok, message, latency_ms }。
pub fn check(app: &Application, body: &Value) -> Result<Value, HostError> {
    // 管理服务进程里的连通测试也可能测内置 Ai00-X 引擎，先把推理程序和模型目录记下来
    let _ = ai00::configure(app);
    let request: TestRequest = parse(body)?;
    let saved = config::load_credentials(&app.credentials_path)?;
    let outcome = test(&request.provider, request.model, request.api_key, &saved);
    // 管理服务只做连通测试，用完就停掉内置引擎：它和世界进程各起一份会重复占显存
    if request.provider.id == ai00::PROVIDER {
        ai00::shutdown();
    }
    Ok(json!({
        "provider": request.provider.id,
        "ok": outcome.ok,
        "message": outcome.message,
        "latency_ms": outcome.latency_ms,
    }))
}
