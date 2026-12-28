//! 从世界进程的 Agent 轨迹（logs/resident-agent-*.jsonl）抽出 JEV 决策头的训练样本。
//! 题面和候选由 host::jev 的同一套函数生成，训练与推理看到的状态一字不差。
//!
//! cargo run --release -p host --example jev_dataset -- <输出.jsonl> <轨迹.jsonl> [更多轨迹...]
//!
//! 每行 {"task": "intent"|"choice"|"chat_op", "prompt": "...", "label": "..."}；
//! 只取 builtin 微调模型（老师）成功回复的请求；老师选了候选表以外的动作时只留意图样本，不留候选样本。
use agent::runtime::{AgentRequest, RequestKind};
use host::jev::{
    chat_op_prompt, chat_state_text, choice_prompt, intent_candidates, intent_of_action,
    intent_prompt, life_state_text, mode_candidates, view_of, Candidate, CandidateAction, View,
    CHAT_OP_LABELS, LIFE_INTENTS,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let out_path = args.next().ok_or("缺少输出路径")?;
    let out_file = File::create(&out_path).map_err(|e| format!("创建 {out_path} 失败：{e}"))?;
    let mut out = BufWriter::new(out_file);
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    for path in args {
        let file = File::open(&path).map_err(|e| format!("打开 {path} 失败：{e}"))?;
        let mut requests: BTreeMap<u64, AgentRequest> = BTreeMap::new();
        let mut replies: BTreeMap<u64, Vec<agent::conversation::ToolCall>> = BTreeMap::new();
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| e.to_string())?;
            let Ok(record) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let trace = &record["trace"];
            let Some(id) = trace["request_id"].as_u64() else {
                continue;
            };
            match trace["event"].as_str() {
                Some("request") => {
                    if record["model_snapshot"]["provider"].as_str() != Some("builtin") {
                        continue;
                    }
                    if let Ok(request) =
                        serde_json::from_value::<AgentRequest>(trace["data"]["request"].clone())
                    {
                        requests.insert(id, request);
                    }
                }
                Some("response") => {
                    if let Some(calls) = trace["data"]["reply"]["Ok"]["calls"].as_array() {
                        if let Ok(calls) = serde_json::from_value::<
                            Vec<agent::conversation::ToolCall>,
                        >(Value::Array(calls.clone()))
                        {
                            replies.insert(id, calls);
                        }
                    }
                }
                _ => {}
            }
        }
        for (id, request) in requests {
            let Some(calls) = replies.get(&id) else {
                continue;
            };
            match request.stamp.kind {
                RequestKind::Life => life_samples(&request, calls, &mut out, &mut stats)?,
                RequestKind::Chat => chat_samples(&request, calls, &mut out, &mut stats)?,
                RequestKind::Reflection => {}
            }
        }
    }
    drop(out);
    eprintln!("samples: {stats:?}");
    Ok(())
}

fn emit(out: &mut impl Write, task: &str, prompt: &str, label: &str) -> Result<(), String> {
    writeln!(
        out,
        "{}",
        json!({"task": task, "prompt": prompt, "label": label})
    )
    .map_err(|e| e.to_string())
}

/// 老师这一轮选的动作和同轮 set_goal 条件里的动词；优先世界动作，忽略 set_goal、记忆和阅读查询。
fn teacher_action(
    calls: &[agent::conversation::ToolCall],
) -> Option<(CandidateAction, Option<String>)> {
    let hint = calls
        .iter()
        .find(|call| call.name == "set_goal")
        .and_then(|call| call.arguments["condition"]["verb"].as_str())
        .map(str::to_string);
    for call in calls {
        let args = &call.arguments;
        match call.name.as_str() {
            "run_actions" => {
                let Some(action) = args["actions"].as_array().and_then(|a| a.first()) else {
                    continue;
                };
                let verb = action["intent"]["verb"].as_str().unwrap_or_default();
                if verb == "前往" {
                    if let Some(locale) = action["intent"]["locale"].as_str() {
                        return Some((
                            CandidateAction::Move {
                                locale: locale.to_string(),
                            },
                            hint,
                        ));
                    }
                }
                if let Some(prop_id) = action["prop_id"].as_str() {
                    return Some((
                        CandidateAction::UseProp {
                            prop_id: prop_id.to_string(),
                            verb: verb.to_string(),
                        },
                        hint,
                    ));
                }
                return None;
            }
            "wait_for" => {
                let action = if let Some(minutes) = args["minutes"].as_f64() {
                    let nearest = [15.0, 30.0, 60.0]
                        .into_iter()
                        .min_by(|a, b| (a - minutes).abs().total_cmp(&(b - minutes).abs()))
                        .unwrap_or(30.0);
                    CandidateAction::Wait {
                        minutes: Some(nearest),
                        event: None,
                    }
                } else {
                    let event = args["event"].as_str().unwrap_or("observation");
                    CandidateAction::Wait {
                        minutes: None,
                        event: Some(if event == "interaction" {
                            "interaction".into()
                        } else {
                            "observation".into()
                        }),
                    }
                };
                return Some((action, hint));
            }
            "observe" | "inspect" => return Some((CandidateAction::Observe, hint)),
            "offer_invitation" => {
                if args["interaction"]["kind"].as_str() == Some("talk") {
                    if let Some(partner) = args["partner_id"].as_str() {
                        return Some((
                            CandidateAction::Invite {
                                partner_id: partner.to_string(),
                            },
                            hint,
                        ));
                    }
                }
                return None;
            }
            "reply_invitation" => {
                if let (Some(id), Some(accept)) =
                    (args["interaction_id"].as_str(), args["accept"].as_bool())
                {
                    return Some((
                        CandidateAction::Reply {
                            interaction_id: id.to_string(),
                            accept,
                        },
                        hint,
                    ));
                }
            }
            "mode_action" => {
                let action = args["action"].as_str()?.trim();
                if action.is_empty() {
                    return None;
                }
                // 老师的 target 可能是座号、座号加称呼或名字；候选表里用座号数字。
                let target = args["target"]
                    .as_str()
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(|raw| {
                        let digits: String = raw.chars().take_while(char::is_ascii_digit).collect();
                        if digits.is_empty() {
                            raw.to_string()
                        } else {
                            digits
                        }
                    });
                return Some((
                    CandidateAction::ModeAction {
                        action: action.to_string(),
                        target,
                    },
                    hint,
                ));
            }
            _ => {}
        }
    }
    None
}

/// 老师的参数和候选是否同一件事；老师抄了动作编号（action_id）时按道具的动作表折算。
fn same_action(view: &View, teacher: &CandidateAction, candidate: &CandidateAction) -> bool {
    match (teacher, candidate) {
        (
            CandidateAction::UseProp {
                prop_id: tp,
                verb: tv,
            },
            CandidateAction::UseProp {
                prop_id: cp,
                verb: cv,
            },
        ) => {
            if tp != cp {
                return false;
            }
            if tv == cv {
                return true;
            }
            view.props
                .iter()
                .filter(|p| p["id"].as_str() == Some(tp.as_str()))
                .flat_map(|p| p["verbs"].as_array().into_iter().flatten())
                .any(|v| {
                    v["action_id"].as_str() == Some(tv.as_str())
                        && v["verb"].as_str() == Some(cv.as_str())
                })
        }
        _ => teacher == candidate,
    }
}

fn life_samples(
    request: &AgentRequest,
    calls: &[agent::conversation::ToolCall],
    out: &mut impl Write,
    stats: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let view = view_of(request);
    let state = life_state_text(&view);
    // 玩法里有要交的选择时按规则策略标样本：微调老师不会调 mode_action，
    // 但请求里的玩法上下文、候选和真实游戏状态一样。
    let mode_list = mode_candidates(&view);
    if !mode_list.is_empty() {
        let chosen = mode_policy_pick(&view, &mode_list);
        emit(out, "intent", &intent_prompt(&state), "mode")?;
        *stats.entry("intent:mode".into()).or_default() += 1;
        for (index, candidate) in mode_list.iter().enumerate() {
            let label = if index == chosen { "yes" } else { "no" };
            emit(
                out,
                "choice",
                &choice_prompt(&state, &candidate.text),
                label,
            )?;
        }
        *stats.entry("choice_states:mode".into()).or_default() += 1;
        return Ok(());
    }
    let Some((teacher, hint)) = teacher_action(calls) else {
        *stats.entry("life_unmapped".into()).or_default() += 1;
        return Ok(());
    };
    let Some(intent) = intent_of_action(&view, &teacher, hint.as_deref()) else {
        *stats.entry("intent_unmapped".into()).or_default() += 1;
        return Ok(());
    };
    if !LIFE_INTENTS.contains(&intent) {
        *stats.entry("intent_unknown".into()).or_default() += 1;
        return Ok(());
    }
    emit(out, "intent", &intent_prompt(&state), intent)?;
    *stats.entry(format!("intent:{intent}")).or_default() += 1;
    let list = intent_candidates(&view, intent);
    let Some(chosen) = list
        .iter()
        .position(|candidate| same_action(&view, &teacher, &candidate.action))
    else {
        *stats
            .entry(format!("choice_unmatched:{intent}"))
            .or_default() += 1;
        return Ok(());
    };
    for (index, candidate) in list.iter().enumerate() {
        let label = if index == chosen { "yes" } else { "no" };
        emit(
            out,
            "choice",
            &choice_prompt(&state, &candidate.text),
            label,
        )?;
    }
    *stats.entry(format!("choice_states:{intent}")).or_default() += 1;
    Ok(())
}

fn chat_samples(
    request: &AgentRequest,
    calls: &[agent::conversation::ToolCall],
    out: &mut impl Write,
    stats: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let view = view_of(request);
    let state = chat_state_text(&view);
    if state.is_empty() {
        *stats.entry("chat_empty_state".into()).or_default() += 1;
        return Ok(());
    }
    let op = calls
        .iter()
        .find(|call| call.name == "interact")
        .and_then(|call| call.arguments["operation"].as_str())
        .unwrap_or_default();
    if !CHAT_OP_LABELS.contains(&op) {
        *stats.entry("chat_unmapped".into()).or_default() += 1;
        return Ok(());
    }
    emit(out, "chat_op", &chat_op_prompt(&state), op)?;
    *stats.entry(format!("chat_op:{op}")).or_default() += 1;
    Ok(())
}

/// 文本里 `键 数值` 或 `键数值` 的数。
fn number_after(text: &str, key: &str) -> Option<f64> {
    let start = text.find(key)? + key.len();
    let digits: String = text[start..]
        .trim_start_matches([' ', '：', ':'])
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    digits.parse().ok()
}

fn hash_unit(seed: &str) -> f64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in seed.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    (hash >> 11) as f64 / (1u64 << 53) as f64
}

/// 玩法选择的正样本策略（只用于给训练数据打标签，运行时的选择由候选头给出）：
/// 发言优先于跳过、投票/刀人/查验/守护避开同伴、女巫留药、执剑人按人设按或不按、
/// 霜灯镇按人设分工并在希望低/不满高时照护。
fn mode_policy_pick(view: &View, list: &[Candidate]) -> usize {
    let Some((key, ctx)) = view.game_mode.as_ref() else {
        return 0;
    };
    let field = |name: &str| ctx[name].as_str().unwrap_or("");
    let known: Vec<&str> = ctx["known"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mates: Vec<&str> = known
        .into_iter()
        .filter_map(|line| line.strip_prefix("狼人同伴："))
        .collect();
    let actions: Vec<&str> = ctx["actions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let resources = field("resources");
    let now = field("now");
    let fuel = number_after(resources, "公共燃料").unwrap_or(0.0);
    let food = number_after(resources, "食物").unwrap_or(0.0);
    let materials = number_after(resources, "建材").unwrap_or(0.0);
    let hope = number_after(now, "希望").unwrap_or(60.0);
    let discontent = number_after(now, "不满").unwrap_or(15.0);
    let preferred = if view.name.contains("沈烬") || view.name.contains("唐岚") {
        "fuel"
    } else if view.name.contains("余穗") || view.name.contains("陆川") {
        "food"
    } else {
        "materials"
    };
    let mut best = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (index, candidate) in list.iter().enumerate() {
        let CandidateAction::ModeAction { action, target } = &candidate.action else {
            continue;
        };
        let roll = hash_unit(&format!(
            "{}{}{}{:?}",
            view.actor_id, view.clock, action, target
        ));
        let score = match key.as_str() {
            "werewolf" | "swordholder" => match action.as_str() {
                "speak" => 100.0,
                "save" => 95.0,
                "pass" => {
                    if actions.contains(&"save") {
                        5.0
                    } else if actions.contains(&"poison") {
                        45.0
                    } else {
                        5.0
                    }
                }
                "poison" => {
                    if actions.contains(&"pass") {
                        25.0
                    } else {
                        60.0
                    }
                }
                "vote" | "kill" => {
                    let mate = target.as_deref().is_some_and(|t| {
                        mates.iter().any(|line| line.contains(&format!("{t} 号")))
                    });
                    if mate {
                        5.0
                    } else {
                        75.0 + roll * 10.0
                    }
                }
                "abstain" => 5.0,
                "appoint" | "check" | "guard" | "shoot" => 70.0 + roll * 10.0,
                "press" | "hold" => {
                    let wants_press = view.name.contains("维德");
                    if (action == "press") == wants_press {
                        90.0
                    } else {
                        20.0
                    }
                }
                _ => 50.0,
            },
            "frostlight" => match action.as_str() {
                "work" => {
                    let mut base = if target.as_deref() == Some(preferred) {
                        70.0
                    } else {
                        55.0
                    };
                    if target.as_deref() == Some("fuel") && fuel < 12.0 {
                        base += 10.0;
                    }
                    if target.as_deref() == Some("food") && food < 6.0 {
                        base += 10.0;
                    }
                    if target.as_deref() == Some("materials")
                        && materials < 8.0
                        && preferred == "materials"
                    {
                        base += 8.0;
                    }
                    base + roll * 5.0
                }
                "build" => 72.0 + roll * 5.0,
                "tend" => {
                    if view.name.contains("白棠") && (discontent >= 35.0 || hope <= 45.0) {
                        85.0
                    } else if discontent >= 45.0 || hope <= 40.0 {
                        80.0
                    } else {
                        35.0
                    }
                }
                _ => 30.0,
            },
            _ => 50.0,
        };
        if score > best_score {
            best_score = score;
            best = index;
        }
    }
    best
}
