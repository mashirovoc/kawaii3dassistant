//! Kokoro TTS の再生スレッドと、音声の包絡線ベースのリップシンク。
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use bevy::prelude::*;

use crate::kokoro::{Kokoro, SAMPLE_RATE};
use crate::face::FaceState;
use crate::motion::MouthLevel;
use crate::ui::SpeakSentence;

const SPEED: f32 = 1.0;
const VOICE: &str = "jf_alpha";
/// 包絡線の1フレーム長
const FRAME: Duration = Duration::from_millis(20);

#[derive(Clone, Copy, PartialEq)]
enum Vowel {
    A,
    I,
    U,
    E,
    O,
}


/// 割り込みのたびに進める世代番号。古い世代の読み上げ・口パクは捨てる。
static EPOCH: AtomicU64 = AtomicU64::new(0);

enum Msg {
    Speak(String, u64),
    /// 再生中の音声を止めて、待ち行列を空にする
    Interrupt,
}

/// 1文ぶんのリップシンク情報
struct Clip {
    epoch: u64,
    start: Instant,
    /// 20msごとの口の開き(0..1)
    env: Vec<f32>,
    /// 音素列から取り出した母音(時間方向に等分して割り当てる)
    vowels: Vec<Vowel>,
}

#[derive(Resource)]
pub struct Tts {
    tx: Sender<Msg>,
    rx: Mutex<Receiver<Clip>>,
}

impl Tts {
    /// 割り込み: 再生を即座に止め、読み上げ待ちの文もすべて捨てる。
    pub fn interrupt(&self) {
        EPOCH.fetch_add(1, Ordering::Relaxed);
        crate::voice::clear_mute();
        let _ = self.tx.send(Msg::Interrupt);
    }
}

fn vowels_of(phonemes: &str) -> Vec<Vowel> {
    phonemes
        .chars()
        .filter_map(|c| match c {
            'a' => Some(Vowel::A),
            'i' => Some(Vowel::I),
            'u' => Some(Vowel::U),
            'e' => Some(Vowel::E),
            'o' => Some(Vowel::O),
            _ => None,
        })
        .collect()
}

fn envelope(wav: &[f32]) -> Vec<f32> {
    let n = (SAMPLE_RATE as f32 * FRAME.as_secs_f32()) as usize;
    let rms: Vec<f32> = wav.chunks(n).map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let peak = rms.iter().cloned().fold(1e-4, f32::max);
    rms.iter().map(|r| (r / peak * 1.3).min(1.0).powf(0.8)).collect()
}

fn worker(rx: Receiver<Msg>, clip_tx: Sender<Clip>) {
    let mut kokoro = match Kokoro::new("models/kokoro", VOICE) {
        Ok(k) => k,
        Err(e) => {
            error!("Kokoro の初期化に失敗: {e}");
            return;
        }
    };
    let sink = match rodio::DeviceSinkBuilder::open_default_sink() {
        Ok(s) => s,
        Err(e) => {
            error!("オーディオ出力を開けません: {e}");
            return;
        }
    };
    let player = rodio::Player::connect_new(sink.mixer());
    // 再生キューの終端時刻(連続する文のタイムラインをつなぐ)
    let mut queue_end = Instant::now();

    while let Ok(msg) = rx.recv() {
        let (text, epoch) = match msg {
            Msg::Interrupt => {
                player.clear();
                player.play();
                queue_end = Instant::now();
                continue;
            }
            Msg::Speak(text, epoch) => (text, epoch),
        };
        // 割り込み前に積まれた文は、合成せずに捨てる
        if epoch != EPOCH.load(Ordering::Relaxed) {
            continue;
        }
        let t0 = Instant::now();
        match kokoro.synth(&text, SPEED) {
            // 合成中に割り込まれた場合も、再生せずに捨てる
            Ok(_) if epoch != EPOCH.load(Ordering::Relaxed) => {}
            Ok((wav, phonemes)) if !wav.is_empty() => {
                let dur = Duration::from_secs_f32(wav.len() as f32 / SAMPLE_RATE as f32);
                let start = queue_end.max(Instant::now());
                queue_end = start + dur;
                crate::voice::mute_until(queue_end);
                info!("TTS {:?}: 「{text}」 → {:.2}s", t0.elapsed(), dur.as_secs_f32());
                let _ = clip_tx.send(Clip { epoch, start, env: envelope(&wav), vowels: vowels_of(&phonemes) });
                player.append(rodio::buffer::SamplesBuffer::new(std::num::NonZero::new(1).unwrap(), std::num::NonZero::new(SAMPLE_RATE).unwrap(), wav));
            }
            Ok(_) => {}
            Err(e) => error!("TTS失敗: {e}"),
        }
    }
}

pub struct TtsPlugin;

impl Plugin for TtsPlugin {
    fn build(&self, app: &mut App) {
        let (tx, rx) = channel::<Msg>();
        let (clip_tx, clip_rx) = channel::<Clip>();
        std::thread::spawn(move || worker(rx, clip_tx));
        app.insert_resource(Tts { tx, rx: Mutex::new(clip_rx) })
            .add_systems(Update, (forward_speak, lipsync));
    }
}

fn forward_speak(mut ev: MessageReader<SpeakSentence>, tts: Res<Tts>) {
    for SpeakSentence(s) in ev.read() {
        let _ = tts.tx.send(Msg::Speak(s.clone(), EPOCH.load(Ordering::Relaxed)));
    }
}

fn lipsync(
    time: Res<Time>,
    tts: Res<Tts>,
    mut clips: Local<Vec<Clip>>,
    mut weight: Local<f32>,
    mut vowel: Local<Option<Vowel>>,
    mut level: ResMut<MouthLevel>,
    mut face: ResMut<FaceState>,
) {
    clips.extend(tts.rx.lock().unwrap().try_iter());
    let now = Instant::now();
    let epoch = EPOCH.load(Ordering::Relaxed);
    clips.retain(|c| c.epoch == epoch && now < c.start + FRAME * c.env.len() as u32);

    let mut target = 0.0;
    if let Some(c) = clips.iter().find(|c| c.start <= now) {
        let i = ((now - c.start).as_secs_f32() / FRAME.as_secs_f32()) as usize;
        target = c.env.get(i).copied().unwrap_or(0.0);
        if !c.vowels.is_empty() {
            let vi = (i * c.vowels.len() / c.env.len().max(1)).min(c.vowels.len() - 1);
            *vowel = Some(c.vowels[vi]);
        }
    }
    *weight += (target - *weight) * (time.delta_secs() * 30.0).min(1.0);
    level.0 = *weight;

    face.vowels = [0.0; 5];
    if let Some(v) = *vowel {
        face.vowels[v as usize] = *weight * 0.9;
    }
    if target == 0.0 && *weight < 0.01 {
        *weight = 0.0;
        *vowel = None;
    }
}
