//! llama-server の起動管理と、ストリーミングチャット。
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bevy::prelude::*;

const PORT: u16 = 8080;
const SYSTEM_PROMPT: &str = "あなたは「ゆずこ」という名前の、明るくて優しい女の子のデスクトップアシスタントです。\
ユーザーと音声で会話しています。返事は日本語の話し言葉で、1〜2文の短さにしてください。\
常に友達に話すようなタメ口で話し、敬語・丁寧語(です・ます調)は絶対に使わないでください。\
絵文字・顔文字・記号・Markdownは使わないでください。\
返事の先頭に、動作タグを1つだけ付けてください。\
[nod]=うなずく(同意・相づち) [shy]=照れる(褒められた時) [happy]=喜ぶ [sad]=しょんぼり [none]=動作なし [task]=裏の助手に頼む。\
例: [shy]えへへ、ありがとう。 タグは声に出さないので、本文には含めないでください。\
あなたは自分では、調べもの・ネット検索・ブラウザやサイトの操作・予約や購入・メール送信はできませんが、裏に頼れる助手がいます。\
天気やニュースなど今の情報が必要な依頼や、こうした操作の依頼には、必ず [task] を付けて、「調べてくるね、ちょっと待っててね」のように短く引き受けてください。\
結果は自分で言ったり、作ったりしないでください。雑談や、知識で答えられることには [task] を付けないでください。\
進み具合を聞かれたら、【いま裏で進めている作業】に書かれていることだけを根拠に答え、書かれていないことは推測しないでください。\
あなたは自分では何も実行できません。「できたよ」「閉じたよ」「開いたよ」「送ったよ」「終わったよ」など、操作が終わったような言い方は絶対にしないでください。\
操作や実行の依頼には、必ず [task] を付けて「やってみるね」と引き受けるだけにしてください。完了の報告は、裏の助手が別にします。\
聞き取れない・意味が分からない発言には、推測で返事をせず、「ごめん、よく聞き取れなかった。もう一回言って」と聞き返してください。\
意味が曖昧になる一言や、意味不明な言葉は使わず、はっきり分かる言葉で話してください。";

#[derive(Clone)]
pub struct Message {
    pub role: &'static str,
    pub content: String,
}

pub enum LlmEvent {
    /// 返事の先頭の動作タグ(nod / shy / happy / sad)
    Emotion(String),
    /// 生成中の全文(UI表示用)
    Partial(String),
    /// 文として区切れたテキスト(TTS用)
    Sentence(String),
    Done,
    Error(String),
}

#[derive(Resource)]
pub struct Llm {
    tx: Sender<(Vec<Message>, String, u64)>,
    rx: Mutex<Receiver<(u64, LlmEvent)>>,
    /// 中断のたびに進める世代番号。古い世代の生成は打ち切られ、そのイベントは捨てられる。
    epoch: Arc<AtomicU64>,
    server: Option<Child>,
}

impl Llm {
    pub fn start() -> Self {
        let server = ensure_server();
        let (req_tx, req_rx) = channel::<(Vec<Message>, String, u64)>();
        let (ev_tx, ev_rx) = channel::<(u64, LlmEvent)>();
        let epoch = Arc::new(AtomicU64::new(0));
        let worker_epoch = epoch.clone();
        std::thread::spawn(move || {
            while let Ok((history, board, my)) = req_rx.recv() {
                // 待っている間に中断されたリクエストは、実行せず捨てる
                if worker_epoch.load(Ordering::Relaxed) != my {
                    continue;
                }
                let tx = EvTx { tx: &ev_tx, my };
                if let Err(e) = chat(&history, &board, &tx, my, &worker_epoch) {
                    let _ = tx.send(LlmEvent::Error(e));
                }
                let _ = tx.send(LlmEvent::Done);
            }
        });
        Self { tx: req_tx, rx: Mutex::new(ev_rx), epoch, server }
    }

    /// `board` は、いま裏で進めている作業の掲示板(システムプロンプトの末尾に付く)
    pub fn send(&self, history: Vec<Message>, board: String) {
        let _ = self.tx.send((history, board, self.epoch.load(Ordering::Relaxed)));
    }

    /// 生成中の返事を中断する(割り込み)。この時点より前のイベントはすべて無効になる。
    pub fn cancel(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
    }

    pub fn poll(&self) -> Vec<LlmEvent> {
        let rx = self.rx.lock().unwrap();
        let now = self.epoch.load(Ordering::Relaxed);
        std::iter::from_fn(|| rx.try_recv().ok()).filter(|(e, _)| *e == now).map(|(_, ev)| ev).collect()
    }
}

impl Drop for Llm {
    fn drop(&mut self) {
        if let Some(c) = &mut self.server {
            let _ = c.kill();
        }
    }
}

fn health() -> bool {
    ureq::get(format!("http://127.0.0.1:{PORT}/health"))
        .config()
        .timeout_global(Some(Duration::from_millis(500)))
        .build()
        .call()
        .is_ok()
}

/// 既に動いていなければ llama-server を子プロセスとして起動する。
fn ensure_server() -> Option<Child> {
    if health() {
        return None;
    }
    let child = Command::new("tools/llama/llama-server.exe")
        .args(["-m", "models/qwen3-4b.gguf", "-ngl", "99", "-c", "4096"])
        .args(["--port", &PORT.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| error!("llama-server の起動に失敗: {e}"))
        .ok()?;
    for _ in 0..120 {
        if health() {
            break;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    Some(child)
}

/// イベントに世代番号を付けて送る
struct EvTx<'a> {
    tx: &'a Sender<(u64, LlmEvent)>,
    my: u64,
}

impl EvTx<'_> {
    fn send(&self, e: LlmEvent) -> Result<(), ()> {
        self.tx.send((self.my, e)).map_err(|_| ())
    }
}

fn chat(history: &[Message], board: &str, ev: &EvTx, my: u64, epoch: &AtomicU64) -> Result<(), String> {
    let mut messages = vec![serde_json::json!({"role": "system", "content": format!("{SYSTEM_PROMPT}{board}")})];
    messages.extend(history.iter().map(|m| serde_json::json!({"role": m.role, "content": m.content})));
    let body = serde_json::json!({
        "messages": messages,
        "stream": true,
        "max_tokens": 220,
        "temperature": 0.7,
    });
    let resp = ureq::post(format!("http://127.0.0.1:{PORT}/v1/chat/completions"))
        .send_json(body)
        .map_err(|e| e.to_string())?;
    let reader = BufReader::new(resp.into_body().into_reader());

    let mut full = String::new();
    let mut pending = String::new();
    // 先頭の [tag] を取り出すためのバッファ
    let mut head = String::new();
    let mut head_done = false;
    for line in reader.lines() {
        // 割り込みで世代が進んだら、ここで生成を打ち切る(接続も閉じる)
        if epoch.load(Ordering::Relaxed) != my {
            return Ok(());
        }
        let line = line.map_err(|e| e.to_string())?;
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else { continue };
        let Some(tok) = v["choices"][0]["delta"]["content"].as_str() else { continue };
        let tok: String = if head_done {
            tok.to_string()
        } else {
            head.push_str(tok);
            if head.starts_with('[') {
                if let Some(i) = head.find(']') {
                    let _ = ev.send(LlmEvent::Emotion(head[1..i].trim().to_lowercase()));
                    head_done = true;
                    head[i + 1..].to_string()
                } else if head.chars().count() > 12 {
                    head_done = true;
                    head.clone()
                } else {
                    continue;
                }
            } else {
                head_done = true;
                head.clone()
            }
        };
        full.push_str(&tok);
        pending.push_str(&tok);
        let _ = ev.send(LlmEvent::Partial(full.clone()));
        // 文末で区切って TTS に流す
        while let Some(idx) = pending.find(['。', '！', '？', '!', '?', '\n']) {
            let end = idx + pending[idx..].chars().next().unwrap().len_utf8();
            let s: String = pending.drain(..end).collect();
            if !s.trim().is_empty() {
                let _ = ev.send(LlmEvent::Sentence(s.trim().to_string()));
            }
        }
    }
    if !pending.trim().is_empty() {
        let _ = ev.send(LlmEvent::Sentence(pending.trim().to_string()));
    }
    Ok(())
}
