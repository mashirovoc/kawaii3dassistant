//! egui のチャットパネル(kawaiiplayer2 風のデザイン)と、会話の流れ(入力 → LLM → 読み上げ / 裏の助手への依頼)の制御。
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};

use crate::agent::{Agent, JobStatus, split_sentences};
use crate::approval::Approvals;
use crate::llm::{Llm, LlmEvent, Message};
use crate::motion::{DoGesture, GestureKind};
use crate::theme;
use crate::tts::Tts;
use crate::voice::{self, MicState, Voice};
use std::sync::atomic::Ordering;

pub struct ChatUiPlugin;

impl Plugin for ChatUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Chat>()
            .add_systems(Update, (handle_barge_in, pump_llm, pump_voice, auto_test).chain())
            .add_systems(EguiPrimaryContextPass, (setup_theme, chat_window).chain());
    }
}

#[derive(Resource, Default)]
pub struct Chat {
    pub history: Vec<Message>,
    pub input: String,
    pub streaming: Option<String>,
    /// 「確認したいことがあるよ」ダイアログの入力欄(宛先・本文など、綴りを間違えたくない答え用)
    reply_input: String,
    /// 入力欄に最後にフォーカスを入れたジョブ(ダイアログが出た直後に1回だけ入れる)
    reply_focus: u32,
    /// チャットパネルを隠している(▽ で隠し、△ で出す)
    hidden: bool,
    /// この発言は裏の助手への依頼らしい(キーワード判定)。LLM が [task] を付け忘れたときの保険。
    expect_task: bool,
    task_started: bool,
    /// 「できたよ」のような、実際には何もしていない完了報告を声に出さずに捨てた
    suppressed: bool,
    /// 捨てなかった文(履歴に残す返事)
    kept: String,
}

/// 文が確定したときに TTS 側へ渡すイベント
#[derive(Message)]
pub struct SpeakSentence(pub String);

/// 読み上げ・モーションの出力先
#[derive(SystemParam)]
pub struct Out<'w> {
    speak: MessageWriter<'w, SpeakSentence>,
    gestures: MessageWriter<'w, DoGesture>,
}

fn setup_theme(mut contexts: EguiContexts, mut done: Local<bool>) -> Result {
    if *done {
        return Ok(());
    }
    *done = true;
    theme::setup(contexts.ctx_mut()?);
    Ok(())
}

/// 依頼らしさを示す言葉(LLM が [task] を付け忘れたときの保険)
/// 雑談でも出やすい言葉(「天気」「ニュース」など)は入れず、操作の依頼だと分かる言い方だけにする。
/// それ以外の依頼は、LLM が [task] を付けて判断する。
const TASK_WORDS: &[&str] = &[
    "調べて", "検索して", "ググ", "開いて", "閉じて", "タブ", "クリックして", "スクロールして", "予約して", "注文して", "買って", "購入して", "メールを送", "メール送", "投稿して", "ダウンロード", "保存して", "消して",
    "削除して", "起動して",
];

/// 時刻・日付・曜日のように、コードだけで確実に答えられる質問は、LLM も裏の助手も通さずにその場で答える。
fn local_answer(text: &str) -> Option<String> {
    use chrono::{Datelike, Timelike};
    let t: String = text.chars().filter(|c| !c.is_whitespace() && !"。、！？!?.,".contains(*c)).collect();
    // 長い文は、別の話の一部かもしれないので対象外(「明日は何時に起きる？」など)
    if t.chars().count() > 14 {
        return None;
    }
    let ask_time = (t.contains("何時") && !["何時間", "何時に", "何時から", "何時まで", "何時頃", "何時ごろ"].iter().any(|w| t.contains(w)))
        || ["今の時間", "いまの時間", "今の時刻", "いまの時刻", "時間教えて", "時刻教えて"].iter().any(|w| t.contains(w));
    let ask_date = ["何曜日", "何月何日", "今日の日付", "今日は何日", "日付教えて", "きょうは何日"].iter().any(|w| t.contains(w)) || (t.contains("何日") && !t.contains("何日間") && !t.contains("何日に"));
    if !ask_time && !ask_date {
        return None;
    }
    let now = chrono::Local::now();
    let mut parts = Vec::new();
    if ask_date {
        let wd = ["月", "火", "水", "木", "金", "土", "日"][now.weekday().num_days_from_monday() as usize];
        parts.push(format!("今日は{}月{}日、{}曜日だよ。", now.month(), now.day(), wd));
    }
    if ask_time {
        let (h, m) = (now.hour(), now.minute());
        let (ampm, h12) = (if h < 12 { "午前" } else { "午後" }, if h % 12 == 0 { 12 } else { h % 12 });
        parts.push(if m == 0 { format!("今はちょうど{ampm}{h12}時だよ。") } else { format!("今は{ampm}{h12}時{m}分だよ。") });
    }
    Some(parts.join(""))
}

/// 操作の依頼を裏の助手に渡したときの、ゆずこの一言(LLM には作らせない。オウム返しやうその完了報告を防ぐ)
fn ack(n: usize) -> &'static str {
    const ACKS: [&str; 4] = ["やってみるね。", "わかった、やってみるね。", "うん、ちょっと待っててね。", "まかせて、やってみる。"];
    ACKS[n % ACKS.len()]
}

/// 実際には何もしていないのに、完了を名乗る言い方(ゆずこ自身は何も実行できない)
fn claims_done(s: &str) -> bool {
    ["できたよ", "できました", "やったよ", "閉じたよ", "開いたよ", "送ったよ", "終わったよ", "完了したよ", "済んだよ", "しておいたよ", "消したよ", "保存したよ", "起動したよ", "調べたよ"].iter().any(|w| s.contains(w))
}

/// 短くても意味のある返事(これ以外の2文字以下の認識は、雑音として無視する)
const SHORT_OK: &[&str] = &["はい", "うん", "いや", "いえ", "ええ", "違う", "ちがう", "だめ", "ダメ"];

#[derive(PartialEq)]
enum Reply {
    Yes,
    No,
    Other,
}

/// 確認の質問への返事を判定する
fn classify(text: &str) -> Reply {
    let t: String = text.chars().filter(|c| !c.is_whitespace() && !"。、！？!?.,".contains(*c)).collect();
    if ["いいえ", "いや", "だめ", "ダメ", "やめ", "キャンセル", "しない", "いらない", "やっぱり", "待って"].iter().any(|w| t.contains(w)) {
        Reply::No
    } else if ["はい", "うん", "いいよ", "いいです", "お願い", "おねがい", "オッケー", "OK", "ok", "やって", "大丈夫", "どうぞ", "承認", "実行"].iter().any(|w| t.contains(w)) {
        Reply::Yes
    } else {
        Reply::Other
    }
}

fn is_cancel_phrase(text: &str) -> bool {
    let t: String = text.chars().filter(|c| !c.is_whitespace() && !"。、！？!?.,".contains(*c)).collect();
    ["やめて", "やめてください", "キャンセル", "中止", "ストップ", "もういい", "もういいよ", "やっぱりやめる"].contains(&t.as_str())
        || t.contains("作業をやめ")
        || t.contains("作業を中止")
        || t.contains("調べるのやめ")
}

/// ユーザーの発言と、ゆずこの返事を履歴に積んで、返事を読み上げる(LLM は通さない)
fn quick_reply(chat: &mut Chat, out: &mut Out, user: String, reply: &str) {
    chat.history.push(Message { role: "user", content: user });
    say(chat, out, reply);
}

/// ゆずこの一言を履歴に積んで読み上げる(ユーザーの発言は伴わない)
fn say(chat: &mut Chat, out: &mut Out, reply: &str) {
    chat.history.push(Message { role: "assistant", content: reply.to_string() });
    for s in split_sentences(reply) {
        out.speak.write(SpeakSentence(s));
    }
}

/// 確認待ちの操作を承認して再開する / やめる(ダイアログのボタンと、声の返事 共通)
fn answer_confirm(chat: &mut Chat, agent: &Agent, out: &mut Out, id: u32, approve: bool) {
    if approve {
        agent.resume(id, "ユーザーは承認しました。確認した操作を実行して、結果を要約してください。");
        say(chat, out, "うん、やってみるね。");
        out.gestures.write(DoGesture(GestureKind::Nod));
    } else {
        agent.cancel(id);
        say(chat, out, "わかった、やめておくね。");
    }
}

/// 裏の助手に、いまの依頼を渡す
fn start_task(chat: &mut Chat, agent: &Agent) {
    if chat.task_started {
        return;
    }
    chat.task_started = true;
    chat.expect_task = false;
    let Some(request) = chat.history.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()) else { return };
    let context: Vec<String> = chat
        .history
        .iter()
        .rev()
        .take(6)
        .rev()
        .map(|m| format!("{}: {}", if m.role == "user" { "ユーザー" } else { "ゆずこ" }, m.content))
        .collect();
    agent.submit_task(&request, &context.join("\n"));
}

fn pump_llm(llm: Res<Llm>, agent: Res<Agent>, mut chat: ResMut<Chat>, mut out: Out) {
    for ev in llm.poll() {
        match ev {
            LlmEvent::Partial(t) => chat.streaming = Some(t),
            LlmEvent::Emotion(tag) => {
                if tag == "task" {
                    // 依頼は裏の助手に渡し、LLM の返事は打ち切って、決まった一言で引き受ける
                    start_task(&mut chat, &agent);
                    llm.cancel();
                    chat.streaming = None;
                    chat.kept.clear();
                    chat.suppressed = false;
                    let a = ack(chat.history.len());
                    say(&mut chat, &mut out, a);
                    out.gestures.write(DoGesture(GestureKind::Nod));
                    break; // 打ち切った LLM の残りのイベントは読まない
                } else if let Some(k) = GestureKind::from_tag(&tag) {
                    out.gestures.write(DoGesture(k));
                }
            }
            LlmEvent::Sentence(s) => {
                // 何も実行していないのに「できたよ」と言いかけたら、声に出さずに捨てる。
                // 完了を名乗るのは、操作を頼まれたということなので、裏の助手に渡す。
                if claims_done(&s) {
                    chat.suppressed = true;
                    start_task(&mut chat, &agent);
                    continue;
                }
                chat.kept.push_str(&s);
                // 相づちの言葉には、タグが無くてもうなずく
                if ["そうですね", "なるほど", "うん", "はい"].iter().any(|w| s.starts_with(w)) {
                    out.gestures.write(DoGesture(GestureKind::Nod));
                }
                out.speak.write(SpeakSentence(s));
            }
            LlmEvent::Done => {
                let streamed = chat.streaming.take();
                if chat.suppressed {
                    // 捨てた文は履歴にも残さず、代わりに「やってみるね」と引き受ける
                    chat.suppressed = false;
                    let kept = std::mem::take(&mut chat.kept);
                    if kept.trim().is_empty() {
                        say(&mut chat, &mut out, "やってみるね。");
                    } else {
                        chat.history.push(Message { role: "assistant", content: kept });
                    }
                } else if let Some(t) = streamed {
                    chat.history.push(Message { role: "assistant", content: t });
                }
                chat.kept.clear();
                // [task] の付け忘れでも、依頼らしい言葉があれば裏の助手に渡す
                if chat.expect_task && !chat.task_started {
                    start_task(&mut chat, &agent);
                }
            }
            LlmEvent::Error(e) => {
                chat.streaming = None;
                chat.history.push(Message { role: "assistant", content: format!("[エラー] {e}") });
            }
        }
    }
}

/// ユーザーの発言を処理する(キーボード入力・音声入力 共通)
fn submit(chat: &mut Chat, llm: &Llm, agent: &Agent, out: &mut Out, text: String) {
    // 返事待ちの作業への返事
    if let Some((id, needs_info)) = agent.pending_reply() {
        let reply = classify(&text);
        if needs_info {
            // 足りない情報への答え: やめる以外は、そのまま作業に渡す
            if reply == Reply::No || is_cancel_phrase(&text) {
                chat.history.push(Message { role: "user", content: text });
                answer_confirm(chat, agent, out, id, false);
            } else {
                agent.resume(id, &format!("ユーザーの返事: {text}\nこの情報で続けてください。"));
                quick_reply(chat, out, text, "うん、わかった。やってみるね。");
            }
            return;
        }
        match reply {
            Reply::Yes => {
                // 承認は、声やキーボードの「はい」ではできない。画面のボタンだけ。
                chat.history.push(Message { role: "user", content: text });
                say(chat, out, "承認は、画面のボタンで押してね。");
                return;
            }
            Reply::No => {
                chat.history.push(Message { role: "user", content: text });
                answer_confirm(chat, agent, out, id, false);
                return;
            }
            Reply::Other => {}
        }
    }
    // 作業の取り消し
    if agent.any_running() && is_cancel_phrase(&text) {
        agent.cancel_all_active();
        quick_reply(chat, out, text, "わかった、作業はやめておくね。");
        return;
    }
    // 時刻・日付などは、その場でコードが答える(LLM も裏の助手も通さない)
    if let Some(answer) = local_answer(&text) {
        quick_reply(chat, out, text, &answer);
        return;
    }
    // 褒められたら、返事を待たずに照れる
    if ["かわいい", "可愛い", "きれい", "綺麗", "素敵", "すてき", "好き", "えらい"].iter().any(|w| text.contains(w)) {
        out.gestures.write(DoGesture(GestureKind::Shy));
    }
    chat.expect_task = TASK_WORDS.iter().any(|w| text.contains(w));
    chat.task_started = false;
    chat.suppressed = false;
    chat.kept.clear();
    chat.history.push(Message { role: "user", content: text });
    // 操作らしい言葉があれば、LLM の返事を待たずに、先に裏の助手へ渡す
    // (LLM は「やってみるね」と引き受けるだけ。進行中の作業は掲示板で LLM にも伝わる)
    if chat.expect_task {
        start_task(chat, agent);
        // 返事も決まった一言にして、LLM は通さない(うその完了報告やオウム返しを防ぐ)
        let a = ack(chat.history.len());
        say(chat, out, a);
        out.gestures.write(DoGesture(GestureKind::Nod));
        return;
    }
    chat.streaming = Some(String::new());
    llm.send(chat.history.clone(), agent.board());
}

/// 割り込み: 生成中の返事と再生中の声を止める。ゆずこが言いかけた分は履歴に残す。
fn interrupt(chat: &mut Chat, llm: &Llm, tts: &Tts) {
    llm.cancel();
    tts.interrupt();
    if let Some(t) = chat.streaming.take() {
        if !t.trim().is_empty() {
            chat.history.push(Message { role: "assistant", content: format!("{t}…") });
        }
    }
}

/// 話し中にあなたの声が続いたら、その場で割り込みを受け付ける。
fn handle_barge_in(llm: Res<Llm>, tts: Res<Tts>, mut chat: ResMut<Chat>) {
    if voice::take_interrupt() {
        interrupt(&mut chat, &llm, &tts);
    }
}

/// 音声認識の結果をチャットに流す。返事を生成中・読み上げ中でも、あなたの発言を優先して受け付ける。
fn pump_voice(voice: Res<Voice>, llm: Res<Llm>, tts: Res<Tts>, agent: Res<Agent>, mut chat: ResMut<Chat>, mut out: Out) {
    for text in voice.poll() {
        // 短すぎる認識(「もね」のような雑音)は無視する。返事待ちのときと、短くても意味のある返事は通す。
        let n = text.chars().filter(|c| c.is_alphanumeric()).count();
        let trimmed: String = text.chars().filter(|c| c.is_alphanumeric()).collect();
        let meaningful = n >= 3 || (n >= 1 && agent.pending_reply().is_some()) || SHORT_OK.contains(&trimmed.as_str());
        if !meaningful {
            info!("[voice] 短すぎるので無視: 「{text}」");
            continue;
        }
        if chat.streaming.is_some() {
            interrupt(&mut chat, &llm, &tts);
        }
        submit(&mut chat, &llm, &agent, &mut out, text);
    }
}

fn job_line(j: &crate::agent::Job) -> (String, egui::Color32) {
    let short = |s: &str| -> String {
        let t: String = s.chars().take(36).collect();
        if s.chars().count() > 36 { format!("{t}…") } else { t }
    };
    match j.status {
        JobStatus::Queued => (format!("待機中  {}", j.title), theme::MUTED),
        JobStatus::Running => {
            let p = if j.phrase.is_empty() { "準備中" } else { &j.phrase };
            (format!("実行中  {} — {}({}秒)", j.title, p, j.started.elapsed().as_secs()), theme::WARN)
        }
        JobStatus::NeedConfirm => (format!("確認待ち  {}", short(&j.summary)), theme::ACCENT_TEXT),
        JobStatus::Done => (format!("完了  {} — {}", j.title, short(&j.summary)), theme::OK),
        JobStatus::Failed => (format!("失敗  {} — {}", j.title, short(&j.summary)), theme::ERR),
        JobStatus::Cancelled => (format!("中止  {}", j.title), theme::MUTED),
    }
}

/// 承認ダイアログなどの共通の枠(画面中央・ピンクの縁取り)
fn dialog(title: &str) -> egui::Window<'static> {
    egui::Window::new(title.to_string())
        .id(egui::Id::new("approval_dialog"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, -140.0])
        .fixed_size([540.0, 0.0])
        // 半透明(後ろのキャラクターがうっすら見える)
        .frame(
            egui::Frame::window(&egui::Style::default())
                .fill(egui::Color32::from_rgba_unmultiplied(24, 13, 24, 205))
                .stroke(egui::Stroke::new(1.5, theme::ACCENT))
                .corner_radius(egui::CornerRadius::same(20))
                .inner_margin(18.0),
        )
}

#[allow(clippy::too_many_arguments)]
fn chat_window(mut contexts: EguiContexts, mut chat: ResMut<Chat>, llm: Res<Llm>, voice: Res<Voice>, agent: Res<Agent>, approvals: Res<Approvals>, mut out: Out) -> Result {
    let ctx = contexts.ctx_mut()?;

    if chat.hidden {
        // 隠している間は、小さな △ だけ出す
        egui::Area::new(egui::Id::new("chat_show")).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -10.0]).show(ctx, |ui| {
            if theme::triangle_button(ui, false).on_hover_text("チャットを出す").clicked() {
                chat.hidden = false;
            }
        });
    } else {
        let panel = egui::Frame::new().fill(egui::Color32::from_rgba_unmultiplied(24, 13, 24, 242)).stroke(egui::Stroke::new(1.0, theme::BORDER)).corner_radius(egui::CornerRadius::same(20)).inner_margin(14.0);
        egui::Window::new("chat").title_bar(false).resizable(false).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -10.0]).default_width(680.0).frame(panel).show(ctx, |ui| {
            ui.set_width(680.0);
            // 上段: マイクの状態(左)と、隠す ▽(右)
            ui.horizontal(|ui| {
                let (label, color) = if voice.recognizing() {
                    ("認識中…", theme::WARN)
                } else {
                    match voice.mic_state() {
                        MicState::Off => ("音声入力オフ", theme::MUTED),
                        MicState::Listening => ("聞いています", theme::OK),
                        MicState::Hearing => ("聞き取り中…", theme::ACCENT_TEXT),
                        MicState::Muted => ("話し中(マイク停止)", theme::MUTED),
                        MicState::NoDevice => ("マイクが見つかりません", theme::ERR),
                    }
                };
                ui.label(egui::RichText::new(format!("● {label}")).color(color).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::triangle_button(ui, true).on_hover_text("チャットを隠す").clicked() {
                        chat.hidden = true;
                    }
                });
            });

            // 裏の助手の作業(直近2件)
            let jobs = agent.jobs();
            for j in jobs.iter().rev().filter(|j| j.status != JobStatus::Cancelled).take(2) {
                let (text, color) = job_line(j);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(text).color(color).small());
                    if matches!(j.status, JobStatus::Queued | JobStatus::Running | JobStatus::NeedConfirm) && ui.small_button("中止").clicked() {
                        agent.cancel(j.id);
                    }
                });
                if !j.detail.is_empty() && j.status == JobStatus::Done {
                    egui::CollapsingHeader::new("詳細").id_salt(j.id).show(ui, |ui| {
                        ui.label(&j.detail);
                    });
                }
            }

            // 会話ログ
            egui::ScrollArea::vertical().stick_to_bottom(true).max_height(120.0).auto_shrink([false, true]).show(ui, |ui| {
                for m in &chat.history {
                    if m.role == "user" {
                        ui.label(egui::RichText::new(format!("あなた  {}", m.content)).color(theme::MUTED));
                    } else {
                        ui.label(egui::RichText::new(format!("ゆずこ  {}", m.content)).color(theme::TEXT));
                    }
                }
                if let Some(t) = &chat.streaming {
                    ui.label(egui::RichText::new(format!("ゆずこ  {t}")).color(theme::TEXT));
                }
            });

            // 下段: 左にボタン(音声入力・割り込み)、右に入力ボックス
            ui.horizontal(|ui| {
                let on = voice.enabled.load(Ordering::Relaxed);
                if theme::icon_button(ui, theme::Icon::Mic, on, true).on_hover_text(if on { "音声入力: オン(クリックでオフ)" } else { "音声入力: オフ(クリックでオン)" }).clicked() {
                    voice.enabled.store(!on, Ordering::Relaxed);
                }
                let barge = voice.barge_in.load(Ordering::Relaxed);
                if theme::icon_button(ui, theme::Icon::Barge, barge, true).on_hover_text(if barge { "割り込み: オン(ゆずこが話している最中でも、声をかけて止められる。クリックでオフ)" } else { "割り込み: オフ(クリックでオン。ヘッドホン推奨)" }).clicked() {
                    voice.barge_in.store(!barge, Ordering::Relaxed);
                }
                let busy = chat.streaming.is_some();
                let send_w = 38.0;
                let resp = ui.add_enabled(
                    !busy,
                    egui::TextEdit::singleline(&mut chat.input)
                        .desired_width((ui.available_width() - send_w - 16.0).max(80.0))
                        .margin(egui::vec2(12.0, 8.0))
                        .hint_text(egui::RichText::new("メッセージを入力").color(theme::MUTED)),
                );
                let clicked = theme::icon_button(ui, theme::Icon::Send, true, !busy).on_hover_text("送信(Enter)").clicked();
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (enter || clicked) && !chat.input.trim().is_empty() {
                    let text = std::mem::take(&mut chat.input);
                    submit(&mut chat, &llm, &agent, &mut out, text);
                    resp.request_focus();
                }
            });
        });
    }

    // 承認ダイアログ。Gmail など危険なツールの実行前(裏の助手が待っている)と、操作前の確認の質問で出る。
    let tool_req = approvals.pending().into_iter().next();
    if let Some(req) = tool_req {
        dialog("承認が必要です").show(ctx, |ui| {
            ui.label(egui::RichText::new("承認が必要です").color(theme::ACCENT_TEXT).small());
            ui.heading(format!("{}けど、いい？", req.label));
            ui.separator();
            egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                for l in &req.lines {
                    ui.label(l);
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                if theme::primary(ui, "承認する").clicked() {
                    approvals.decide(req.id, true);
                }
                if theme::pill(ui, "拒否する", false).clicked() {
                    approvals.decide(req.id, false);
                }
            });
        });
    } else if let Some((id, needs_info)) = agent.pending_reply() {
        let question = agent.jobs().into_iter().find(|j| j.id == id).map(|j| j.summary).unwrap_or_default();
        let title = if needs_info { "確認したいことがあるよ" } else { "承認が必要です" };
        dialog(title).show(ctx, |ui| {
            ui.label(egui::RichText::new(title).color(theme::ACCENT_TEXT).small());
            ui.label(egui::RichText::new(&question).size(16.0));
            let mut typed: Option<String> = None;
            if needs_info {
                ui.label(egui::RichText::new("声かキーボードで答えてね").color(egui::Color32::from_rgb(214, 196, 210)).small());
                // 綴りを間違えたくない答え(メールアドレスなど)は、ここに打ち込める
                let resp = ui.add(
                    egui::TextEdit::multiline(&mut chat.reply_input)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .margin(egui::vec2(12.0, 8.0))
                        .background_color(egui::Color32::from_rgba_unmultiplied(40, 19, 36, 130))
                        .hint_text(egui::RichText::new("内容を入力(Ctrl+Enter で送信)").color(theme::MUTED)),
                );
                if chat.reply_focus != id {
                    chat.reply_focus = id;
                    resp.request_focus();
                }
                if resp.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter)) {
                    typed = Some(std::mem::take(&mut chat.reply_input));
                }
            }
            ui.separator();
            ui.horizontal(|ui| {
                if needs_info && theme::primary(ui, "送信").clicked() {
                    typed = Some(std::mem::take(&mut chat.reply_input));
                }
                if !needs_info && theme::primary(ui, "承認する").clicked() {
                    answer_confirm(&mut chat, &agent, &mut out, id, true);
                }
                if theme::pill(ui, if needs_info { "やめる" } else { "拒否する" }, false).clicked() {
                    answer_confirm(&mut chat, &agent, &mut out, id, false);
                }
            });
            if let Some(text) = typed.filter(|t| !t.trim().is_empty()) {
                submit(&mut chat, &llm, &agent, &mut out, text.trim().to_string());
            }
        });
    }
    Ok(())
}

/// 動作確認用: 環境変数 AUTO_CHAT があれば、起動16秒後に送信する。
/// AUTO_INTERRUPT があれば、その2.5秒後に割り込んで別の発言を送る。
fn auto_test(time: Res<Time>, llm: Res<Llm>, tts: Res<Tts>, agent: Res<Agent>, mut chat: ResMut<Chat>, mut out: Out, mut stage: Local<u8>) {
    // 画面確認用: AUTO_DIALOG=info|confirm で、ダミーの返事待ちダイアログを出す(Claude は呼ばない)
    if let Ok(kind) = std::env::var("AUTO_DIALOG") {
        if *stage == 0 && time.elapsed_secs() > 6.0 {
            agent.debug_preview(kind == "info");
            *stage = 9;
        }
        return;
    }
    let Ok(msg) = std::env::var("AUTO_CHAT") else { return };
    let t = time.elapsed_secs();
    if *stage == 0 && t > 16.0 {
        info!("[test] 発言: {msg}");
        submit(&mut chat, &llm, &agent, &mut out, msg);
        *stage = 1;
    } else if *stage == 1 && std::env::var("AUTO_INTERRUPT").is_ok() && t > 18.5 {
        info!("[test] 割り込み");
        interrupt(&mut chat, &llm, &tts);
        submit(&mut chat, &llm, &agent, &mut out, "ありがとう、もう大丈夫です。".to_string());
        *stage = 2;
    }
}

#[cfg(test)]
mod tests {
    use super::local_answer;

    #[test]
    fn time_and_date_questions_are_answered_locally() {
        for q in ["今何時？", "いま何時？", "今の時間教えて", "何時かな", "今何時か教えてくれる？", "時刻教えて"] {
            let a = local_answer(q).unwrap_or_else(|| panic!("答えられるはず: {q}"));
            assert!(a.contains("今は") && a.contains("時"), "{q} → {a}");
        }
        for q in ["今日は何曜日？", "今日は何日？", "何月何日？", "今日の日付教えて"] {
            let a = local_answer(q).unwrap_or_else(|| panic!("答えられるはず: {q}"));
            assert!(a.contains("今日は") && a.contains("曜日"), "{q} → {a}");
        }
    }

    #[test]
    fn other_sentences_are_not_intercepted() {
        for q in ["明日は何時に起きる？", "何時間かかる？", "何日間の旅行がいい？", "疲れたなあ", "今日の天気を調べて", "明日の会議は何時からだっけ", "その映画は何時間あるの"] {
            assert!(local_answer(q).is_none(), "対象外のはず: {q}");
        }
    }
}
