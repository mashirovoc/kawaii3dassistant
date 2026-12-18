//! マイク入力 → 発話区間の検出(音量ベースの VAD) → SenseVoice で認識 → チャットへ。
//! ゆずこが喋っている間とその直後はマイクを無視して、自分の声を拾うループを防ぐ。
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bevy::prelude::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat};

use crate::asr::{Recognizer, SAMPLE_RATE};

static START: OnceLock<Instant> = OnceLock::new();
/// この時刻(起動からのms)までは TTS 再生中なのでマイクを無視する
static MUTE_UNTIL: AtomicU64 = AtomicU64::new(0);
/// 話し中にユーザーの声が続いたときに立つ。メイン側が take_interrupt() で受け取る。
static INTERRUPT: AtomicBool = AtomicBool::new(false);
/// 再生終了後も、残響を拾わないよう無視する余韻
const MUTE_TAIL_MS: u64 = 700;

fn now_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// TTS が `t` まで再生し続けることを伝える
pub fn mute_until(t: Instant) {
    let ms = t.saturating_duration_since(*START.get_or_init(Instant::now)).as_millis() as u64;
    MUTE_UNTIL.fetch_max(ms, Ordering::Relaxed);
}

#[derive(Clone, Copy, PartialEq)]
pub enum MicState {
    Off,
    Listening,
    Hearing,
    Muted,
    NoDevice,
}

#[derive(Resource)]
pub struct Voice {
    rx: Mutex<Receiver<String>>,
    pub enabled: Arc<AtomicBool>,
    /// 話し中の割り込みを許可するか(ヘッドホン前提。スピーカーだとエコーで誤作動しうる)
    pub barge_in: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
    busy: Arc<AtomicBool>,
}

impl Voice {
    pub fn start() -> Self {
        let enabled = Arc::new(AtomicBool::new(true));
        let barge_in = Arc::new(AtomicBool::new(true));
        let state = Arc::new(AtomicU8::new(MicState::Off as u8));
        let busy = Arc::new(AtomicBool::new(false));
        let (text_tx, text_rx) = channel::<String>();
        let (utt_tx, utt_rx) = channel::<Vec<f32>>();

        // 認識スレッド
        {
            let busy = busy.clone();
            std::thread::spawn(move || {
                let mut rec = match Recognizer::new("models/sensevoice") {
                    Ok(r) => r,
                    Err(e) => {
                        error!("音声認識モデルを読み込めません: {e}");
                        return;
                    }
                };
                while let Ok(utt) = utt_rx.recv() {
                    busy.store(true, Ordering::Relaxed);
                    match rec.recognize(&utt) {
                        Ok(text) => {
                            info!("[voice] 認識: 「{text}」");
                            let _ = text_tx.send(text);
                        }
                        Err(e) => error!("音声認識に失敗: {e}"),
                    }
                    busy.store(false, Ordering::Relaxed);
                }
            });
        }
        // マイクスレッド(cpal の Stream はこのスレッド内で生成・保持する)
        {
            let (enabled, state, barge) = (enabled.clone(), state.clone(), barge_in.clone());
            std::thread::spawn(move || {
                if let Err(e) = run_mic(enabled, barge, state.clone(), utt_tx) {
                    error!("マイクを開始できません: {e}");
                    state.store(MicState::NoDevice as u8, Ordering::Relaxed);
                }
            });
        }
        Self { rx: Mutex::new(text_rx), enabled, barge_in, state, busy }
    }

    pub fn poll(&self) -> Vec<String> {
        self.rx.lock().unwrap().try_iter().collect()
    }

    pub fn mic_state(&self) -> MicState {
        match self.state.load(Ordering::Relaxed) {
            1 => MicState::Listening,
            2 => MicState::Hearing,
            3 => MicState::Muted,
            4 => MicState::NoDevice,
            _ => MicState::Off,
        }
    }

    pub fn recognizing(&self) -> bool {
        self.busy.load(Ordering::Relaxed)
    }
}

fn run_mic(enabled: Arc<AtomicBool>, barge: Arc<AtomicBool>, state: Arc<AtomicU8>, utt_tx: Sender<Vec<f32>>) -> Result<(), Box<dyn std::error::Error>> {
    let host = cpal::default_host();
    let device = host.default_input_device().ok_or("入力デバイス(マイク)が見つかりません")?;
    let config = device.default_input_config()?;
    let (rate, channels) = (config.sample_rate(), config.channels() as usize);
    info!("[voice] マイク: {} ({rate}Hz, {channels}ch)", device.description().map(|d| d.name().to_string()).unwrap_or_default());

    let vad = Arc::new(Mutex::new(Vad::new(rate as f32, enabled, barge, state, utt_tx)));
    let err_fn = |e| eprintln!("[voice] マイクのエラー: {e}");
    macro_rules! build {
        ($t:ty) => {{
            let vad = vad.clone();
            device.build_input_stream(
                config.clone().into(),
                move |data: &[$t], _: &_| vad.lock().unwrap().feed(data.chunks(channels).map(|f| f.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32)),
                err_fn,
                None,
            )?
        }};
    }
    let stream = match config.sample_format() {
        SampleFormat::F32 => build!(f32),
        SampleFormat::I16 => build!(i16),
        SampleFormat::I32 => build!(i32),
        SampleFormat::U16 => build!(u16),
        f => return Err(format!("未対応のサンプル形式: {f:?}").into()),
    };
    stream.play()?;
    loop {
        std::thread::park();
    }
}

const CHUNK: usize = 320; // 20ms @16kHz

/// 16kHz へのリサンプルと、音量ベースの発話区間検出
struct Vad {
    ratio: f32,
    pos: f32,
    inbuf: Vec<f32>,
    chunk: Vec<f32>,
    pre: VecDeque<Vec<f32>>,
    utter: Vec<f32>,
    in_speech: bool,
    speech_run: u32,
    silence_run: u32,
    voiced: u32,
    floor: f32,
    enabled: Arc<AtomicBool>,
    barge: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
    tx: Sender<Vec<f32>>,
}

impl Vad {
    fn new(rate: f32, enabled: Arc<AtomicBool>, barge: Arc<AtomicBool>, state: Arc<AtomicU8>, tx: Sender<Vec<f32>>) -> Self {
        Self {
            ratio: rate / SAMPLE_RATE as f32,
            pos: 0.0,
            inbuf: Vec::new(),
            chunk: Vec::with_capacity(CHUNK),
            pre: VecDeque::new(),
            utter: Vec::new(),
            in_speech: false,
            speech_run: 0,
            silence_run: 0,
            voiced: 0,
            floor: 0.01,
            enabled,
            barge,
            state,
            tx,
        }
    }

    fn feed(&mut self, mono: impl Iterator<Item = f32>) {
        self.inbuf.extend(mono);
        // 箱型フィルタ(区間平均)でダウンサンプル
        while self.pos + self.ratio <= self.inbuf.len() as f32 {
            let (a, b) = (self.pos as usize, ((self.pos + self.ratio).ceil() as usize).min(self.inbuf.len()));
            let s = self.inbuf[a..b].iter().sum::<f32>() / (b - a).max(1) as f32;
            self.pos += self.ratio;
            self.chunk.push(s);
            if self.chunk.len() == CHUNK {
                let c = std::mem::replace(&mut self.chunk, Vec::with_capacity(CHUNK));
                self.process(c);
            }
        }
        let used = self.pos as usize;
        self.inbuf.drain(..used.min(self.inbuf.len()));
        self.pos -= used as f32;
    }

    fn set_state(&self, s: MicState) {
        self.state.store(s as u8, Ordering::Relaxed);
    }

    fn reset(&mut self) {
        self.in_speech = false;
        self.speech_run = 0;
        self.silence_run = 0;
        self.voiced = 0;
        self.utter.clear();
        self.pre.clear();
    }

    fn process(&mut self, chunk: Vec<f32>) {
        if !self.enabled.load(Ordering::Relaxed) {
            self.reset();
            self.set_state(MicState::Off);
            return;
        }
        let now = now_ms();
        let until = MUTE_UNTIL.load(Ordering::Relaxed);
        let speaking = now < until;
        let barge = self.barge.load(Ordering::Relaxed);
        // 割り込みオフなら話し中+余韻はマイクを無視。オンなら余韻だけ短く無視する。
        let tail = if barge { 250 } else { MUTE_TAIL_MS };
        if (speaking && !barge) || (!speaking && now < until + tail) {
            self.reset();
            self.set_state(MicState::Muted);
            return;
        }
        let rms = (chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len() as f32).sqrt();
        if !self.in_speech && !speaking {
            // 環境ノイズの目安(下がるときは即座に、上がるときはゆっくり追従)。再生中はエコーで汚れるので更新しない。
            self.floor = if rms < self.floor { rms } else { self.floor + (rms - self.floor) * 0.002 };
            self.floor = self.floor.clamp(0.001, 0.05);
        }
        // 再生中(割り込み判定)は、エコーや物音で誤作動しないよう閾値を高く、継続時間を長くする
        let (threshold, need_run) = if speaking { ((self.floor * 5.0).max(0.03), 10) } else { ((self.floor * 3.5).max(0.01), 3) };
        let voiced_now = rms > threshold;

        if !self.in_speech {
            self.pre.push_back(chunk);
            if self.pre.len() > 25 {
                self.pre.pop_front();
            }
            self.speech_run = if voiced_now { self.speech_run + 1 } else { 0 };
            if self.speech_run >= need_run {
                if speaking {
                    // 話し中に声が続いた = 割り込み。再生・生成の停止はメイン側が行う。
                    INTERRUPT.store(true, Ordering::Relaxed);
                    MUTE_UNTIL.store(0, Ordering::Relaxed);
                }
                self.in_speech = true;
                self.silence_run = 0;
                self.voiced = self.speech_run;
                self.utter = self.pre.drain(..).flatten().collect();
            }
            self.set_state(if self.in_speech { MicState::Hearing } else { MicState::Listening });
            return;
        }

        self.utter.extend_from_slice(&chunk);
        if voiced_now {
            self.silence_run = 0;
            self.voiced += 1;
        } else {
            self.silence_run += 1;
        }
        self.set_state(MicState::Hearing);
        // 0.7秒の無音、または15秒で発話終了
        if self.silence_run >= 35 || self.utter.len() > SAMPLE_RATE as usize * 15 {
            if self.voiced >= 12 {
                let mut utt = std::mem::take(&mut self.utter);
                // 音量が小さいときは持ち上げる(上限8倍)
                let peak = utt.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                if peak > 1e-4 && peak < 0.3 {
                    let g = (0.6 / peak).min(8.0);
                    utt.iter_mut().for_each(|v| *v *= g);
                }
                let _ = self.tx.send(utt);
            }
            self.reset();
        }
    }
}

/// 割り込みが検出されていれば true を返して、フラグを下ろす
pub fn take_interrupt() -> bool {
    INTERRUPT.swap(false, Ordering::Relaxed)
}

/// 再生が止まった(割り込みで止めた)ので、マイクの無視設定を解除する
pub fn clear_mute() {
    MUTE_UNTIL.store(0, Ordering::Relaxed);
}

/// ゆずこが声を出している(または出す予定)の間は true
pub fn is_speaking() -> bool {
    now_ms() < MUTE_UNTIL.load(Ordering::Relaxed)
}
