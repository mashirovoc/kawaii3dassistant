//! 承認ダイアログ。裏の Claude Code が危険なツールを呼ぶ直前に、PreToolUse フック経由で
//! このアプリに問い合わせが来て、ユーザーが画面で承認するまで待たせる(拒否・無応答・未起動はすべて拒否)。
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bevy::prelude::*;

/// 承認を待つ最長時間。過ぎたら拒否する。
const WAIT: Duration = Duration::from_secs(120);
const FIRST_PORT: u16 = 18765;
const GMAIL_PREFIX: &str = "mcp__claude_ai_Gmail__";
/// 承認なしで実行してよい Gmail ツール(読み取りと、下書きの作成・更新のみ)
const GMAIL_SAFE: [&str; 8] = ["search_threads", "get_message", "get_thread", "list_drafts", "get_draft", "list_labels", "create_draft", "update_draft"];

struct Req {
    id: u64,
    /// 「メールを送る」のような動詞句
    label: String,
    /// ダイアログに出す内容
    lines: Vec<String>,
    announced: bool,
    tx: Sender<bool>,
}

#[derive(Clone)]
pub struct Pending {
    pub id: u64,
    pub label: String,
    pub lines: Vec<String>,
}

#[derive(Resource, Clone)]
pub struct Approvals {
    pending: Arc<Mutex<Vec<Req>>>,
    pub port: u16,
}

fn label_for(tool: &str) -> &'static str {
    match tool.strip_prefix(GMAIL_PREFIX).unwrap_or(tool) {
        "send_message" => "メールを送る",
        "reply" => "メールに返信する",
        "forward" => "メールを転送する",
        "trash_message" | "trash_thread" => "メールをゴミ箱に移す",
        "delete_draft" => "下書きを削除する",
        "delete_label" => "ラベルを削除する",
        "mark_message_spam" | "mark_thread_spam" => "迷惑メールにする",
        "create_label" | "update_label" | "apply_sensitive_message_label" | "apply_sensitive_thread_label" | "label_message" | "label_thread" | "unlabel_message" | "unlabel_thread" | "update_message_labels" => "メールのラベルを変える",
        _ => "この操作をする",
    }
}

/// ツールの入力を「項目: 値」の行にする(長すぎる値は切り詰める)
fn describe(input: &serde_json::Value) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(obj) = input.as_object() {
        for (k, v) in obj {
            let text = match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Array(a) => a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string())).collect::<Vec<_>>().join(", "),
                serde_json::Value::Null => continue,
                other => other.to_string(),
            };
            if text.trim().is_empty() {
                continue;
            }
            let t: String = text.chars().take(400).collect();
            lines.push(format!("{k}: {}{}", t, if text.chars().count() > 400 { "…" } else { "" }));
        }
    }
    lines
}

impl Approvals {
    pub fn start() -> Self {
        let pending: Arc<Mutex<Vec<Req>>> = Arc::new(Mutex::new(Vec::new()));
        let (server, port) = (FIRST_PORT..FIRST_PORT + 20)
            .find_map(|p| tiny_http::Server::http(("127.0.0.1", p)).ok().map(|s| (s, p)))
            .map(|(s, p)| (Some(s), p))
            .unwrap_or((None, FIRST_PORT));
        if let Some(server) = server {
            let pending = pending.clone();
            std::thread::spawn(move || {
                let next_id = AtomicU64::new(1);
                for mut request in server.incoming_requests() {
                    let pending = pending.clone();
                    let id = next_id.fetch_add(1, Ordering::Relaxed);
                    // 承認待ちは長く止まるので、リクエストごとにスレッドを分ける
                    std::thread::spawn(move || {
                        let mut body = String::new();
                        let _ = request.as_reader().read_to_string(&mut body);
                        let v: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
                        let tool = v["tool"].as_str().unwrap_or("");
                        let (tx, rx) = channel::<bool>();
                        pending.lock().unwrap().push(Req { id, label: label_for(tool).to_string(), lines: describe(&v["input"]), announced: false, tx });
                        // テスト用: AUTO_APPROVE=allow|deny で、ダイアログを待たずに自動応答する
                        let allow = match std::env::var("AUTO_APPROVE").as_deref() {
                            Ok("allow") => true,
                            Ok("deny") => false,
                            _ => rx.recv_timeout(WAIT).unwrap_or(false),
                        };
                        pending.lock().unwrap().retain(|r| r.id != id);
                        let resp = serde_json::json!({ "allow": allow }).to_string();
                        let _ = request.respond(tiny_http::Response::from_string(resp).with_header("Content-Type: application/json".parse::<tiny_http::Header>().unwrap()));
                    });
                }
            });
        } else {
            warn!("承認サーバーを起動できませんでした(ポートが使用中)。Gmail の操作は拒否されます。");
        }
        Self { pending, port }
    }

    pub fn pending(&self) -> Vec<Pending> {
        self.pending.lock().unwrap().iter().map(|r| Pending { id: r.id, label: r.label.clone(), lines: r.lines.clone() }).collect()
    }

    pub fn decide(&self, id: u64, allow: bool) {
        if let Some(r) = self.pending.lock().unwrap().iter().find(|r| r.id == id) {
            let _ = r.tx.send(allow);
        }
    }

    /// まだ声で知らせていない承認待ちの、動詞句を返す(知らせ済みにする)
    pub fn take_unannounced(&self) -> Vec<String> {
        self.pending.lock().unwrap().iter_mut().filter(|r| !r.announced).map(|r| {
            r.announced = true;
            r.label.clone()
        }).collect()
    }
}

/// `kawaii3d.exe --approve-hook --port N`: Claude Code の PreToolUse フックとして動く。
/// 標準入力のフック JSON を読み、承認が必要なツールならアプリに問い合わせて、結果をフックの形式で標準出力に返す。
pub fn run_hook(port: u16) {
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let v: serde_json::Value = serde_json::from_str(&input).unwrap_or_default();
    let tool = v["tool_name"].as_str().unwrap_or("");

    let (decision, reason) = if tool.strip_prefix(GMAIL_PREFIX).is_some_and(|t| GMAIL_SAFE.contains(&t)) {
        ("allow", "読み取り・下書きのみなので承認不要".to_string())
    } else {
        let body = serde_json::json!({ "tool": tool, "input": v["tool_input"] });
        let res = ureq::post(format!("http://127.0.0.1:{port}/approve"))
            .config()
            .timeout_global(Some(WAIT + Duration::from_secs(10)))
            .build()
            .send_json(body)
            .ok()
            .and_then(|r| r.into_body().read_json::<serde_json::Value>().ok());
        match res.and_then(|j| j["allow"].as_bool()) {
            Some(true) => ("allow", "ユーザーが承認した".to_string()),
            Some(false) => ("deny", "ユーザーが拒否した(または応答がなかった)ので、実行しない".to_string()),
            None => ("deny", "承認ダイアログに接続できなかったので、実行しない".to_string()),
        }
    };
    log_decision(tool, decision);
    println!(
        "{}",
        serde_json::json!({ "hookSpecificOutput": { "hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason } })
    );
}

/// フックの判定を、実行ファイルの隣の hook.log に追記する(動作確認・後から経緯を見るため)
fn log_decision(tool: &str, decision: &str) {
    use std::io::Write;
    let path = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("hook.log"))).unwrap_or_else(|| "hook.log".into());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{} {tool} -> {decision}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    }
}
