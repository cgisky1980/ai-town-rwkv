//! JEV 混合模型的状态还原与候选生成：增量观察合并、工具回执、目标条件进入紧凑状态；
//! 意图到候选的映射（本地的道具动作、能提供同类动作的地点、身边的人、等待）。
use agent::{
    conversation::{Message, Role, ToolCall},
    runtime::{AgentRequest, RequestKind},
};
use host::jev::{
    intent_candidates, intent_of_action, intent_prompt, life_state_text, verb_intent, view_of,
    CandidateAction,
};
use serde_json::{json, Value};

fn request(messages: Vec<Message>, kind: RequestKind) -> AgentRequest {
    AgentRequest {
        actor_id: "resident_001".into(),
        session_id: 1,
        stamp: agent::session::RequestStamp {
            id: 7,
            epoch: 1,
            revision: 3,
            seen_cursor: 2,
            sim_minutes: 450.0,
            reserved_tokens: 0,
            day: 0,
            sent_bytes: 0,
            prefix_digest: 0,
            kind,
        },
        messages,
        tools: vec![],
        max_output_tokens: 512,
    }
}

fn life_view() -> AgentRequest {
    let map = json!({
        "home": "home_01",
        "known_places": [
            {"id": "outdoor_south_gate_01", "name": "南入口", "verbs": []},
            {"id": "indoor_workshop", "name": "工作坊", "verbs": ["查看成品", "制作器物"]},
            {"id": "indoor_dining_hall", "name": "公共食堂", "verbs": ["吃饭", "做饭"]},
            {"id": "home_01", "name": "北岸一号", "verbs": ["吃干粮", "睡觉"]}
        ]
    });
    let system = format!(
        "你是小镇里的一个村民。\n\n人设与已知公共知识：\n# 阿树\n一句话介绍：好奇又健谈。\n\n已知地图：\n{map}"
    );
    let first = json!({
        "goals": [{
            "id": "g1",
            "title": "去工作坊看看有没有木工活",
            "status": "active",
            "condition": {"kind": "action", "verb": "查看成品", "locale": "indoor_workshop"}
        }],
        "observation": {
            "actor_id": "resident_001",
            "clock": "D1 07:30",
            "locale": "outdoor_south_gate_01",
            "location": "南入口",
            "current": {"verb": "停留"},
            "needs": [
                {"need": "饱腹", "value": 45, "band": "mild", "text": "有些饿"},
                {"need": "精力", "value": 88, "band": "steady", "text": "精力充足"}
            ],
            "environment": {"exposure": "outdoor", "weather": {"kind": "clear"}, "activity": {"allowed": true}},
            "visible_props": [],
            "people_here": [{"id": "resident_002", "name": "阿岚", "can_talk": true}],
            "inventory": {"slots": []},
            "events": [],
            "interactions": [],
            "nearby_chats": []
        }
    });
    let call = ToolCall {
        id: "call_1".into(),
        name: "run_actions".into(),
        arguments: json!({"actions":[{"intent":{"verb":"前往","locale":"indoor_workshop"}}]}),
    };
    let mut assistant = Message::text(Role::Assistant, "");
    assistant.calls = vec![call];
    let receipt = json!({
        "ok": true,
        "group": {"status": "succeeded", "results": [{"status": "succeeded", "verb": "前往", "changes": ["到达 工作坊"]}]}
    });
    let update = json!({
        "observation": {
            "clock": "D1 07:35",
            "locale": "indoor_workshop",
            "location": "工作坊",
            "visible_props": [
                {"id": "stove_x", "name": "灶台", "verbs": [{"verb": "做饭"}, {"verb": "烘烤面包"}]},
                {"id": "shelf_y", "name": "成品架", "verbs": [{"verb": "查看成品"}]}
            ]
        }
    });
    request(
        vec![
            Message::text(Role::System, system),
            Message::text(Role::User, first.to_string()),
            assistant,
            Message::result("call_1", receipt),
            Message::text(Role::User, update.to_string()),
        ],
        RequestKind::Life,
    )
}

#[test]
fn incremental_observation_and_receipt_build_the_compact_state() {
    let view = view_of(&life_view());
    assert_eq!(view.clock, "D1 07:35");
    assert_eq!(view.location, "工作坊");
    // 增量观察省略的字段沿用前一条观察，新道具表覆盖旧表。
    assert_eq!(view.needs[0], ("饱腹".into(), 45.0, "有些饿".into()));
    assert_eq!(view.people.len(), 1);
    assert_eq!(view.props.len(), 2);
    assert_eq!(view.goals.len(), 1);
    let (tool, receipt) = view.last_tool.as_ref().expect("工具回执");
    assert_eq!(tool.as_str(), "run_actions");
    assert_eq!(receipt["ok"], true);

    let state = life_state_text(&view);
    assert!(state.contains("饱腹45(有些饿)"), "{state}");
    assert!(state.contains("（想做：查看成品）"), "{state}");
    assert!(
        state.contains("这里可做：做饭、烘烤面包、查看成品"),
        "{state}"
    );
    assert!(
        state.contains("上次：run_actions成功，到达 工作坊"),
        "{state}"
    );
    assert!(state.contains("身边：阿岚"), "{state}");
    // 题面模板与训练时一致，末尾留给标签。
    let prompt = intent_prompt(&state);
    assert!(prompt.starts_with("System: "));
    assert!(prompt.ends_with("\nAssistant: {\"label\": \""));
}

#[test]
fn intents_map_to_local_actions_places_people_and_wait() {
    let view = view_of(&life_view());
    assert_eq!(verb_intent("吃饭"), "eat");
    assert_eq!(verb_intent("睡觉"), "rest");
    assert_eq!(verb_intent("查看公告栏"), "read");
    assert_eq!(verb_intent("制作器物"), "work");

    let work = intent_candidates(&view, "work");
    assert!(work.iter().any(|c| c.action
        == CandidateAction::UseProp {
            prop_id: "stove_x".into(),
            verb: "烘烤面包".into()
        }));
    assert!(work.iter().any(
        |c| matches!(&c.action, CandidateAction::Move { locale } if locale == "indoor_dining_hall")
    ));
    // 当前地点不再作为前往候选。
    assert!(!work.iter().any(
        |c| matches!(&c.action, CandidateAction::Move { locale } if locale == "indoor_workshop")
    ));

    let eat = intent_candidates(&view, "eat");
    assert!(eat.iter().any(
        |c| matches!(&c.action, CandidateAction::Move { locale } if locale == "indoor_dining_hall")
    ));
    let social = intent_candidates(&view, "social");
    assert_eq!(social.len(), 1);
    assert!(
        matches!(&social[0].action, CandidateAction::Invite { partner_id } if partner_id == "resident_002")
    );
    assert_eq!(intent_candidates(&view, "wait").len(), 5);
    let home = intent_candidates(&view, "home");
    assert!(matches!(&home[0].action, CandidateAction::Move { locale } if locale == "home_01"));
    let explore = intent_candidates(&view, "explore");
    assert!(explore.iter().any(|c| c.action == CandidateAction::Observe));

    // 老师动作到意图的折算：同轮目标条件动词优先，回家看地点。
    let use_prop = CandidateAction::UseProp {
        prop_id: "stove_x".into(),
        verb: "烘烤面包".into(),
    };
    assert_eq!(intent_of_action(&view, &use_prop, None), Some("work"));
    let home_move = CandidateAction::Move {
        locale: "home_01".into(),
    };
    assert_eq!(
        intent_of_action(&view, &home_move, Some("吃饭")),
        Some("home")
    );
    let workshop_move = CandidateAction::Move {
        locale: "indoor_workshop".into(),
    };
    assert_eq!(
        intent_of_action(&view, &workshop_move, Some("查看成品")),
        Some("work")
    );
    assert_eq!(
        intent_of_action(&view, &CandidateAction::Observe, None),
        Some("explore")
    );
}

#[test]
fn chat_view_merges_incremental_entries_and_names_the_partner() {
    let first = json!({
        "identity": {"id": "resident_001", "name": "阿树"},
        "clock": "D1 07:31",
        "chat": {
            "id": "c24",
            "elapsed_minutes": 0,
            "lines": 1,
            "turn": "resident_001",
            "members": ["resident_001", "resident_003"],
            "partner": "resident_003",
            "status": "running",
            "kind": {"kind": "talk"},
            "entries": [{"actor": "resident_003", "name": "芬恩", "text": "早上好，你要去哪儿？"}]
        },
        "people_here": [{"id": "resident_003", "name": "芬恩"}]
    });
    let next = json!({
        "clock": "D1 07:33",
        "chat": {"elapsed_minutes": 2, "lines": 2, "turn": "resident_001", "new_entries": [{"actor": "resident_003", "name": "芬恩", "text": "公告栏有什么消息？"}]}
    });
    let request = request(
        vec![
            Message::text(Role::System, "交谈规则"),
            Message::text(Role::User, first.to_string()),
            Message::text(Role::User, next.to_string()),
        ],
        RequestKind::Chat,
    );
    let view = view_of(&request);
    assert_eq!(view.name, "阿树");
    let chat: &Value = view.chat.as_ref().expect("chat");
    assert_eq!(chat["elapsed_minutes"], 2);
    assert_eq!(chat["entries"].as_array().map(Vec::len), Some(2));
    assert_eq!(chat["partner"], "resident_003");
    // 状态文本里出现对方名字和最近两句台词。
    let state = host::jev::chat_state_text(&view);
    assert!(state.contains("对方：芬恩"), "{state}");
    assert!(state.contains("公告栏有什么消息？"), "{state}");
}

#[test]
fn game_mode_context_and_mode_action_candidates_follow_the_observation() {
    let mode_tool = json!({"type":"function","function":{
        "name":"mode_action",
        "description":"狼人杀里交选择……action：speak、vote、abstain……",
        "parameters":{"type":"object","properties":{"action":{"type":"string"}}}
    }});
    let werewolf = json!({
        "observation": {
            "clock": "D1 17:05",
            "locale": "outdoor_plaza_01",
            "location": "议事广场",
            "visible_props": [],
            "werewolf": {
                "phase": "第 1 天 · 投票",
                "me": "2 号 阿岚 · 预言家（好人阵营）",
                "goal": "好人阵营：找出狼人，在议事上把他们全部投票放逐就赢。",
                "known": ["第 1 夜查验 3 号：不是狼人"],
                "seats": "1 阿树 · 2 阿岚（你） · 3 芬恩 · 4 榛（被放逐） · 5 老周",
                "history": [],
                "today": ["1 阿树：我是好人"],
                "now": "投票：交 vote 或 abstain。",
                "actions": ["vote", "abstain"]
            }
        }
    });
    let mut req = request(
        vec![
            Message::text(Role::System, "规则"),
            Message::text(Role::User, werewolf.to_string()),
        ],
        RequestKind::Life,
    );
    req.tools = vec![mode_tool.clone()];
    let view = view_of(&req);
    assert_eq!(
        view.game_mode.as_ref().map(|(key, _)| key.as_str()),
        Some("werewolf")
    );
    assert!(view.mode_tool.is_some());
    let state = life_state_text(&view);
    assert!(state.contains("玩法：第 1 天 · 投票"), "{state}");
    assert!(state.contains("可交：vote/abstain"), "{state}");
    let candidates = intent_candidates(&view, "mode");
    // 只给活着且不是自己的座位，外加弃票。
    let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        texts,
        vec!["投票给1号 阿树", "投票给3号 芬恩", "投票给5号 老周", "弃票"]
    );
    assert_eq!(
        intent_of_action(
            &view,
            &CandidateAction::ModeAction {
                action: "vote".into(),
                target: Some("3".into())
            },
            None
        ),
        Some("mode")
    );
    // 没有 mode_action 工具时不给玩法候选。
    req.tools.clear();
    let without_tool = view_of(&req);
    assert!(intent_candidates(&without_tool, "mode").is_empty());

    // 霜灯镇：只把带 mode_action({...}) 且来得及交付的工作变成候选。
    let frostlight = json!({
        "observation": {
            "locale": "indoor_shelter",
            "frostlight": {
                "phase": "筹备",
                "me": "阿树，矿工，已完成0项贡献",
                "goal": "和其他居民一起熬过风暴",
                "now": "室外 -12°C，避难所 8°C；距黎明 300 分钟。",
                "resources": "公共燃料 4、食物 6、建材 9；供热1档、保温0级、压力0%",
                "stations": [],
                "actions": [
                    "mode_action({\"action\":\"work\",\"target\":\"fuel\"})：采集并交付燃料，含路程预计25分钟。",
                    "mode_action({\"action\":\"build\"})：消耗8建材，保温+1，最多3级",
                    "粮食运输路线不可达，不要开始。",
                    "没有合适工作时留在热源等待或交谈。"
                ],
                "news": []
            }
        }
    });
    let mut frost_req = request(
        vec![
            Message::text(Role::System, "规则"),
            Message::text(Role::User, frostlight.to_string()),
        ],
        RequestKind::Life,
    );
    frost_req.tools = vec![mode_tool];
    let frost_view = view_of(&frost_req);
    let frost_state = life_state_text(&frost_view);
    assert!(
        frost_state.contains("可做：work fuel、build"),
        "{frost_state}"
    );
    let frost_candidates = intent_candidates(&frost_view, "mode");
    assert_eq!(frost_candidates.len(), 2);
    assert_eq!(
        frost_candidates[0].action,
        CandidateAction::ModeAction {
            action: "work".into(),
            target: Some("fuel".into())
        }
    );
    assert!(frost_candidates[0].text.contains("燃料运输"));
}
