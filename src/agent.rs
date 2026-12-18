//! 重い操作(調べもの・ブラウザ操作・Gmail)を、裏の Claude Code(`claude -p`)に任せるジョブ管理。
//! ゆずこ(ローカルLLM)は会話に専念し、結果は完了時に会話の切れ目で伝える。
use std::io::{BufRead, BufReader};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::prelude::*;

use crate::approval::Approvals;
use crate::llm::Message as ChatMessage;
use crate::motion::{DoGesture, GestureKind};
use crate::ui::{Chat, SpeakSentence};
use crate::voice::{self, MicState, Voice};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// 1ジョブの最長時間
const TIMEOUT: Duration = Duration::from_secs(300);
/// claude の作業フォルダ(ここにはプロジェクト設定を置かない=ユーザーのフック等を読ませない)
const WORKDIR: &str = "agent_work";
/// 同じ会話を続ける時間と件数の上限(超えたら新しい会話にして、文脈の肥大化とコストを抑える)
const SESSION_KEEP: Duration = Duration::from_secs(30 * 60);
const SESSION_MAX_JOBS: u32 = 8;

const AGENT_PROMPT: &str = "\
あなたはデスクトップアシスタント「ゆずこ」の裏方の助手です。ユーザーの依頼を、少ない手数で素早く実行してください。\n\
- Webの調べものは WebSearch / WebFetch、ブラウザ操作は Chrome の MCP ツール、メールの操作は、まず Gmail のツールを使う。ローカルのファイルやコマンドは操作しない。\n\
- Gmail のツールが使えない(つながっていない)ときだけ、Chrome で Gmail を開いて作業する。その場合は、宛先・件名・本文を入力し終えて、送信ボタンを押す直前で必ず手を止め、「NEED_CONFIRM: 」に続けて、宛先・件名・本文をそのまま書いた確認の質問を返す。承認された後(再開された会話)でのみ送信ボタンを押す。\n\
- Gmail で送信・返信・転送・削除・ラベル変更などをするときは、ツールを呼ぶだけでよい。システムが画面に承認ダイアログを出して、ユーザーの承認を取る。拒否されたら実行せずに「やめておいたよ」と短く伝える。\n\
- メールの本文などは、依頼から決められる範囲で自分で作ってツールに渡す。宛先が分からないなど、足りない情報があるときだけ、「NEED_INFO: 」で始まる短い質問を返して止まる。\n\
- ブラウザで開いたタブは、用事が済んだら閉じる。ただし、ユーザーに見てもらうために開いたもの(動画など)は、閉じずに残してよい。\n\
- 以前の依頼で開いたタブも、同じ会話なので閉じたり操作したりできる。「さっきのタブ」「YouTube閉じて」などと言われたら、まずタブの一覧を確認して対応する。\n\
- ブラウザ操作で、外部に影響が出る、または取り消せない操作(フォームの送信、購入・支払い・予約の確定、アカウントや設定の変更、削除、ログイン情報や個人情報の入力、利用規約への同意)の直前では、必ず手を止めて、「NEED_CONFIRM: 」で始まる確認の質問だけを返す。ユーザーが承認した後(再開された会話)でのみ実行する。\n\
- 最終回答は、友達に話すタメ口の短い要約(2〜3文)にする。敬語や、です・ます調は使わない。確認の質問もタメ口にする。記号・Markdown・URL・絵文字は使わない。数字や固有名詞は正確に。\n\
- 詳しい内容(リストや手順など)がある場合だけ、要約のあとに「---詳細---」の行を置き、その後ろに画面表示用の詳細を書く。";

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum JobStatus {
    Queued,
    Running,
    /// ユーザーの返事待ち(承認の確認、または足りない情報の質問)
    NeedConfirm,
    Done,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Notice {
    Done,
    Confirm,
    Failed,
}

#[derive(Clone)]
pub struct Job {
    pub id: u32,
    pub title: String,
    pub status: JobStatus,
    /// 最新の進捗(「ページを読んでいる」など)
    pub phrase: String,
    pub started: Instant,
    pub finished: Option<Instant>,
    session: Option<String>,
    /// 読み上げ用の要約、または確認の質問
    pub summary: String,
    /// 画面表示用の詳細
    pub detail: String,
    /// NeedConfirm のとき、はい/いいえではなく自由な答え(宛先など)を求めているか
    pub needs_info: bool,
    /// まだ伝えていない通知
    notice: Option<Notice>,
}

enum Cmd {
    Start { id: u32, prompt: String },
    Resume { id: u32, session: String, text: String },
}

type Jobs = Arc<Mutex<Vec<Job>>>;
type Slot = Arc<Mutex<Option<(u32, Child)>>>;

#[derive(Resource)]
pub struct Agent {
    jobs: Jobs,
    tx: Sender<Cmd>,
    current: Slot,
    next_id: Mutex<u32>,
}

impl Agent {
    pub fn start(approval_port: u16) -> Self {
        let jobs: Jobs = Arc::new(Mutex::new(Vec::new()));
        let current: Slot = Arc::new(Mutex::new(None));
        let (tx, rx) = channel::<Cmd>();
        let (j, c) = (jobs.clone(), current.clone());
        std::thread::spawn(move || {
            let _ = std::fs::create_dir_all(WORKDIR);
            // 直前の作業の会話(セッション)と、その続きで実行した件数
            let mut last: Option<(String, Instant, u32)> = None;
            while let Ok(cmd) = rx.recv() {
                let (id, prompt, session) = match cmd {
                    // 新しい依頼は、直前の作業と同じ会話を続ける。前の作業で開いたタブに触れる
                    // (Chrome のタブはセッションごとのグループに入る)ほか、「さっきの続き」も通じる。
                    Cmd::Start { id, prompt } => {
                        let s = last.as_ref().filter(|(_, t, n)| t.elapsed() < SESSION_KEEP && *n < SESSION_MAX_JOBS).map(|(s, _, _)| s.clone());
                        (id, prompt, s)
                    }
                    Cmd::Resume { id, session, text } => (id, text, Some(session)),
                };
                let reused = session.is_some();
                // 待っている間に取り消されたジョブは実行しない
                {
                    let mut jobs = j.lock().unwrap();
                    let Some(job) = jobs.iter_mut().find(|x| x.id == id) else { continue };
                    if job.status == JobStatus::Cancelled {
                        continue;
                    }
                    job.status = JobStatus::Running;
                    job.started = Instant::now();
                }
                run_claude(&j, &c, id, &prompt, session, approval_port);
                if let Some(s) = j.lock().unwrap().iter().find(|x| x.id == id).and_then(|x| x.session.clone()) {
                    let n = match &last {
                        Some((_, _, n)) if reused => n + 1,
                        _ => 1,
                    };
                    last = Some((s, Instant::now(), n));
                }
            }
        });
        Self { jobs, tx, current, next_id: Mutex::new(1) }
    }

    /// 依頼を新しいジョブとして積む。`context` は直前の会話の抜粋。
    pub fn submit_task(&self, request: &str, context: &str) -> u32 {
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n - 1
        };
        let title: String = request.chars().take(22).collect();
        info!("[agent] ジョブ#{id} 開始: {request}");
        self.jobs.lock().unwrap().push(Job {
            id,
            title,
            status: JobStatus::Queued,
            phrase: String::new(),
            started: Instant::now(),
            finished: None,
            session: None,
            summary: String::new(),
            detail: String::new(),
            needs_info: false,
            notice: None,
        });
        let prompt = format!("【ユーザーの依頼】\n{request}\n\n【直前の会話(参考)】\n{context}");
        let _ = self.tx.send(Cmd::Start { id, prompt });
        id
    }

    /// 返事待ちのジョブを、ユーザーの返事つきで再開する
    pub fn resume(&self, id: u32, text: &str) {
        let session = {
            let mut jobs = self.jobs.lock().unwrap();
            let Some(job) = jobs.iter_mut().find(|j| j.id == id) else { return };
            job.status = JobStatus::Queued;
            job.notice = None;
            job.phrase.clear();
            job.session.clone()
        };
        if let Some(session) = session {
            let _ = self.tx.send(Cmd::Resume { id, session, text: text.to_string() });
        }
    }

    pub fn cancel(&self, id: u32) {
        {
            let mut jobs = self.jobs.lock().unwrap();
            if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                if matches!(job.status, JobStatus::Queued | JobStatus::Running | JobStatus::NeedConfirm) {
                    job.status = JobStatus::Cancelled;
                    job.finished = Some(Instant::now());
                    job.notice = None;
                }
            }
        }
        if let Some((cur, child)) = self.current.lock().unwrap().as_mut() {
            if *cur == id {
                let _ = child.kill();
            }
        }
    }

    pub fn cancel_all_active(&self) {
        let ids: Vec<u32> = self.jobs().iter().filter(|j| matches!(j.status, JobStatus::Queued | JobStatus::Running)).map(|j| j.id).collect();
        for id in ids {
            self.cancel(id);
        }
    }

    pub fn jobs(&self) -> Vec<Job> {
        self.jobs.lock().unwrap().clone()
    }

    pub fn any_running(&self) -> bool {
        self.jobs.lock().unwrap().iter().any(|j| matches!(j.status, JobStatus::Queued | JobStatus::Running))
    }

    /// 返事待ちのジョブ(id, 自由な答えを求めているか)
    pub fn pending_reply(&self) -> Option<(u32, bool)> {
        self.jobs.lock().unwrap().iter().rev().find(|j| j.status == JobStatus::NeedConfirm).map(|j| (j.id, j.needs_info))
    }

    /// ゆずこ(ローカルLLM)に渡す「いま裏で進めている作業」の掲示板。進捗を聞かれたらこれだけを根拠に答える。
    pub fn board(&self) -> String {
        let jobs = self.jobs.lock().unwrap();
        let lines: Vec<String> = jobs
            .iter()
            .rev()
            .filter(|j| j.status != JobStatus::Cancelled)
            .take(3)
            .map(|j| match j.status {
                JobStatus::Queued => format!("- 「{}」: 順番待ち", j.title),
                JobStatus::Running => {
                    let p = if j.phrase.is_empty() { "準備中".to_string() } else { j.phrase.clone() };
                    format!("- 「{}」: 実行中({}秒経過・いま{})", j.title, j.started.elapsed().as_secs(), p)
                }
                JobStatus::NeedConfirm => format!("- 「{}」: ユーザーの返事待ち({})", j.title, j.summary),
                JobStatus::Done => format!("- 「{}」: 完了(結果: {})", j.title, j.summary),
                JobStatus::Failed => format!("- 「{}」: 失敗", j.title),
                JobStatus::Cancelled => String::new(),
            })
            .collect();
        if lines.is_empty() {
            String::new()
        } else {
            format!("\n\n【いま裏で進めている作業】\n{}", lines.join("\n"))
        }
    }

    fn take_notice(&self) -> Option<(Job, Notice)> {
        let mut jobs = self.jobs.lock().unwrap();
        let job = jobs.iter_mut().find(|j| j.notice.is_some())?;
        let n = job.notice.take()?;
        Some((job.clone(), n))
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        if let Some((_, child)) = self.current.lock().unwrap().as_mut() {
            let _ = child.kill();
        }
    }
}

/// ツール名 → 進捗の言い回し(画面のジョブカードと、LLM への掲示板に使う)
fn phrase_for(tool: &str) -> Option<&'static str> {
    Some(match tool {
        "WebSearch" => "ネットで検索している",
        "WebFetch" => "ページを読んでいる",
        t if t.starts_with("mcp__claude_ai_Gmail__") => "メールを操作している",
        t if t.ends_with("navigate") => "ブラウザでページを開いている",
        t if t.ends_with("tabs_create_mcp") => "新しいタブを開いている",
        t if t.ends_with("tabs_close_mcp") => "タブを閉じている",
        t if t.ends_with("read_page") || t.ends_with("get_page_text") || t.ends_with("find") => "ページの内容を読んでいる",
        t if t.starts_with("mcp__claude-in-chrome__") && !t.ends_with("tabs_context_mcp") => "ブラウザを操作している",
        _ => return None,
    })
}

fn set_job(jobs: &Jobs, id: u32, f: impl FnOnce(&mut Job)) {
    if let Some(j) = jobs.lock().unwrap().iter_mut().find(|j| j.id == id) {
        f(j);
    }
}

/// Gmail の危険なツール呼び出しの直前に、承認ダイアログへ問い合わせるフックの設定(JSON)
fn hook_settings(port: u16) -> String {
    let exe = std::env::current_exe().map(|p| p.to_string_lossy().replace('\\', "/")).unwrap_or_default();
    serde_json::json!({
        "hooks": { "PreToolUse": [{
            "matcher": "mcp__claude_ai_Gmail__.*",
            "hooks": [{ "type": "command", "command": format!("\"{exe}\" --approve-hook --port {port}"), "timeout": 140 }]
        }]}
    })
    .to_string()
}

/// `claude -p` を1回実行し、進捗を読み取りながら完了を待つ
fn run_claude(jobs: &Jobs, slot: &Slot, id: u32, prompt: &str, resume: Option<String>, approval_port: u16) {
    let mut cmd = Command::new("claude");
    cmd.current_dir(WORKDIR)
        .creation_flags(CREATE_NO_WINDOW)
        .arg("-p")
        .arg(prompt)
        .args(["--output-format", "stream-json", "--verbose", "--setting-sources", "project", "--permission-mode", "dontAsk", "--chrome"])
        .args(["--allowedTools", "mcp__claude-in-chrome__*", "mcp__claude_ai_Gmail__*", "WebSearch", "WebFetch"])
        .args(["--disallowedTools", "Agent", "Bash", "PowerShell", "Write", "Edit", "NotebookEdit"])
        .args(["--settings", &hook_settings(approval_port)])
        .args(["--append-system-prompt", AGENT_PROMPT])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if let Ok(model) = std::env::var("KAWAII_CLAUDE_MODEL") {
        cmd.args(["--model", &model]);
    }
    if let Some(s) = &resume {
        cmd.args(["--resume", s]);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            fail(jobs, id, format!("裏の助手を起動できなかったよ: {e}"));
            return;
        }
    };
    let stdout = child.stdout.take();
    *slot.lock().unwrap() = Some((id, child));

    // 時間切れの見張り
    let finished = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    {
        let (slot, finished, timed_out) = (slot.clone(), finished.clone(), timed_out.clone());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while !finished.load(Ordering::Relaxed) {
                if t0.elapsed() > TIMEOUT {
                    timed_out.store(true, Ordering::Relaxed);
                    if let Some((cur, child)) = slot.lock().unwrap().as_mut() {
                        if *cur == id {
                            let _ = child.kill();
                        }
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });
    }

    let mut result: Option<(String, bool)> = None;
    if let Some(out) = stdout {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
            match v["type"].as_str() {
                Some("system") if v["subtype"] == "init" => {
                    if let Some(s) = v["session_id"].as_str() {
                        let s = s.to_string();
                        set_job(jobs, id, |j| j.session = Some(s));
                    }
                }
                Some("assistant") => {
                    for b in v["message"]["content"].as_array().into_iter().flatten() {
                        if b["type"] == "tool_use" {
                            if let Some(p) = b["name"].as_str().and_then(phrase_for) {
                                set_job(jobs, id, |j| j.phrase = p.to_string());
                            }
                        }
                    }
                }
                Some("result") => {
                    let text = v["result"].as_str().unwrap_or("").to_string();
                    let is_err = v["is_error"].as_bool().unwrap_or(false);
                    if let Some(s) = v["session_id"].as_str() {
                        let s = s.to_string();
                        set_job(jobs, id, |j| j.session = Some(s));
                    }
                    result = Some((text, is_err));
                }
                _ => {}
            }
        }
    }
    finished.store(true, Ordering::Relaxed);
    if let Some((_, mut child)) = slot.lock().unwrap().take() {
        let _ = child.wait();
    }

    // 取り消されたジョブは結果を捨てる
    if jobs.lock().unwrap().iter().any(|j| j.id == id && j.status == JobStatus::Cancelled) {
        return;
    }
    if timed_out.load(Ordering::Relaxed) {
        fail(jobs, id, "時間がかかりすぎたから、途中でやめたよ。".into());
        return;
    }
    match result {
        Some((text, false)) if !text.trim().is_empty() => finish(jobs, id, text.trim()),
        Some((text, _)) => fail(jobs, id, if text.trim().is_empty() { "結果を受け取れなかったよ。".into() } else { text }),
        None => fail(jobs, id, "結果を受け取れなかったよ。".into()),
    }
}

fn strip_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    text.strip_prefix(&format!("{tag}:")).or_else(|| text.strip_prefix(&format!("{tag}：")))
}

fn finish(jobs: &Jobs, id: u32, text: &str) {
    info!("[agent] ジョブ#{id} 結果: {}", text.chars().take(80).collect::<String>());
    // 返事待ち: 承認(はい/いいえ)か、足りない情報(自由な答え)
    for (tag, needs_info) in [("NEED_CONFIRM", false), ("NEED_INFO", true)] {
        if let Some(q) = strip_tag(text, tag) {
            let q = q.trim().to_string();
            set_job(jobs, id, |j| {
                j.status = JobStatus::NeedConfirm;
                j.needs_info = needs_info;
                j.summary = q;
                j.notice = Some(Notice::Confirm);
            });
            return;
        }
    }
    let (summary, detail) = match text.split_once("---詳細---") {
        Some((a, b)) => (a.trim().to_string(), b.trim().to_string()),
        None => (text.to_string(), String::new()),
    };
    set_job(jobs, id, |j| {
        j.status = JobStatus::Done;
        j.finished = Some(Instant::now());
        j.summary = summary;
        j.detail = detail;
        j.notice = Some(Notice::Done);
    });
}

fn fail(jobs: &Jobs, id: u32, reason: String) {
    warn!("[agent] ジョブ#{id} 失敗: {reason}");
    set_job(jobs, id, |j| {
        j.status = JobStatus::Failed;
        j.finished = Some(Instant::now());
        j.summary = reason.chars().take(120).collect();
        j.detail = reason;
        j.notice = Some(Notice::Failed);
    });
}

/// 文末(。！？)で区切る
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        cur.push(c);
        if matches!(c, '。' | '！' | '？' | '!' | '?' | '\n') {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

pub struct AgentPlugin;

impl Plugin for AgentPlugin {
    fn build(&self, app: &mut App) {
        let approvals = Approvals::start();
        let agent = Agent::start(approvals.port);
        app.insert_resource(approvals).insert_resource(agent).add_systems(Update, agent_tick);
    }
}

/// 完了・確認・失敗の通知は、会話の切れ目(誰も喋っていない)でだけ伝える。
/// 承認ダイアログが出たときは、状況に関係なく声で知らせる。
fn agent_tick(
    agent: Res<Agent>,
    approvals: Res<Approvals>,
    voice: Res<Voice>,
    mut chat: ResMut<Chat>,
    mut speak: MessageWriter<SpeakSentence>,
    mut gestures: MessageWriter<DoGesture>,
    mut idle_since: Local<Option<Instant>>,
) {
    // 承認ダイアログが出たら、すぐ声で知らせる(画面で押してもらうため)
    for label in approvals.take_unannounced() {
        speak.write(SpeakSentence(format!("{label}けど、いいか画面で確認してね。")));
    }

    let user_busy = matches!(voice.mic_state(), MicState::Hearing) || voice.recognizing();
    let idle = chat.streaming.is_none() && !voice::is_speaking() && !user_busy;
    if !idle {
        *idle_since = None;
        return;
    }
    let since = *idle_since.get_or_insert_with(Instant::now);
    if since.elapsed() < Duration::from_millis(1200) {
        return;
    }

    let Some((job, notice)) = agent.take_notice() else { return };
    let text = match notice {
        Notice::Done => {
            gestures.write(DoGesture(GestureKind::Happy));
            format!("おまたせ、終わったよ。{}", job.summary)
        }
        Notice::Confirm => job.summary.clone(),
        Notice::Failed => {
            gestures.write(DoGesture(GestureKind::Sad));
            format!("ごめんね、うまくいかなかったよ。{}", job.summary)
        }
    };
    for s in split_sentences(&text) {
        speak.write(SpeakSentence(s));
    }
    chat.history.push(ChatMessage { role: "assistant", content: text });
    *idle_since = None;
}

impl Agent {
    /// 画面確認用: 返事待ちのダミージョブを作る(Claude は呼ばない)。環境変数 AUTO_DIALOG から使う。
    pub fn debug_preview(&self, needs_info: bool) {
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n - 1
        };
        self.jobs.lock().unwrap().push(Job {
            id,
            title: "プレビュー".into(),
            status: JobStatus::NeedConfirm,
            phrase: String::new(),
            started: Instant::now(),
            finished: None,
            session: None,
            summary: if needs_info {
                "ごめん、宛先のアドレスがうまく聞き取れなかった。アドレスを一文字ずつ教えてくれる？あと、どんな内容を書けばいいかも教えて。".into()
            } else {
                "山田さんに「明日の会議は10時です」ってメールを送るけど、いい？".into()
            },
            detail: String::new(),
            needs_info,
            notice: None,
        });
    }
}
