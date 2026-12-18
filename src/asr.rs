//! SenseVoice (ONNX, CTC) による音声認識。特徴量(Kaldi互換fbank → LFR → CMVN)は自前実装。
use std::error::Error;
use std::f32::consts::PI;
use std::sync::Arc;

use ort::session::Session;
use ort::value::Tensor;
use realfft::{RealFftPlanner, RealToComplex};

type Res<T> = Result<T, Box<dyn Error>>;

pub const SAMPLE_RATE: u32 = 16000;
const FRAME_LEN: usize = 400; // 25ms
const FRAME_SHIFT: usize = 160; // 10ms
const NFFT: usize = 512;
const NUM_MEL: usize = 80;
const LFR_M: usize = 7;
const LFR_N: usize = 6;

pub struct Recognizer {
    session: Session,
    _env: ort::environment::Environment,
    tokens: Vec<String>,
    neg_mean: Vec<f32>,
    inv_std: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    mel: Vec<Vec<(usize, f32)>>,
}

impl Recognizer {
    pub fn new(dir: &str) -> Res<Self> {
        let env = crate::onnx::shared_env();
        let session = Session::builder(&env)?.with_intra_threads(4)?.commit_from_file(format!("{dir}/model.onnx"))?;

        let (neg_mean, inv_std) = {
            let meta = session.metadata()?;
            let parse = |key: &str| -> Res<Vec<f32>> {
                let s = meta.custom(key).ok_or_else(|| format!("モデルのメタデータに {key} がありません"))?;
                Ok(s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            };
            (parse("neg_mean")?, parse("inv_stddev")?)
        };

        let tokens = std::fs::read_to_string(format!("{dir}/tokens.txt"))?
            .lines()
            .map(|l| l.rsplit_once(' ').map(|(t, _)| t.to_string()).unwrap_or_default())
            .collect();

        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(NFFT);
        let window = (0..FRAME_LEN).map(|i| 0.54 - 0.46 * (2.0 * PI * i as f32 / (FRAME_LEN - 1) as f32).cos()).collect();
        Ok(Self { session, _env: env, tokens, neg_mean, inv_std, fft, window, mel: mel_banks() })
    }

    /// 16kHz mono (-1..1) → テキスト
    pub fn recognize(&mut self, samples: &[f32]) -> Res<String> {
        let feats = self.features(samples);
        if feats.is_empty() {
            return Ok(String::new());
        }
        let t = feats.len() / (NUM_MEL * LFR_M);
        let outputs = self.session.run(ort::inputs![
            "x" => Tensor::from_array(([1usize, t, NUM_MEL * LFR_M], feats))?,
            "x_length" => Tensor::from_array(([1usize], vec![t as i32]))?,
            "language" => Tensor::from_array(([1usize], vec![11i32]))?, // 11 = 日本語(雑音の誤認識を減らすため固定)
            "text_norm" => Tensor::from_array(([1usize], vec![14i32]))?, // 14 = 句読点・数字の正規化あり
        ])?;
        let (shape, logits) = outputs[0].try_extract_tensor::<f32>()?;
        let vocab = *shape.last().ok_or("logits の形が不正です")? as usize;
        // CTC greedy: argmax → 連続の重複除去 → blank(0) 除去
        let mut text = String::new();
        let mut prev = usize::MAX;
        for frame in logits.chunks_exact(vocab) {
            let id = frame.iter().enumerate().fold((0, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
            if id != prev && id != 0 {
                if let Some(tok) = self.tokens.get(id) {
                    if !tok.starts_with("<|") {
                        text.push_str(&tok.replace('▁', " "));
                    }
                }
            }
            prev = id;
        }
        Ok(squeeze_cjk_spaces(text.trim()))
    }

    /// fbank → LFR(7,6) → CMVN。出力は [T', 560] を平坦化したもの。
    fn features(&self, samples: &[f32]) -> Vec<f32> {
        if samples.len() < FRAME_LEN {
            return vec![];
        }
        let n_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
        let mut fb: Vec<[f32; NUM_MEL]> = Vec::with_capacity(n_frames);
        let mut input = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        for f in 0..n_frames {
            let s = &samples[f * FRAME_SHIFT..f * FRAME_SHIFT + FRAME_LEN];
            // Kaldi は 16bit 整数スケールで計算する
            let mut x: Vec<f32> = s.iter().map(|v| v * 32768.0).collect();
            let mean = x.iter().sum::<f32>() / FRAME_LEN as f32;
            x.iter_mut().for_each(|v| *v -= mean);
            for i in (1..FRAME_LEN).rev() {
                x[i] -= 0.97 * x[i - 1];
            }
            x[0] -= 0.97 * x[0];
            input.iter_mut().for_each(|v| *v = 0.0);
            for i in 0..FRAME_LEN {
                input[i] = x[i] * self.window[i];
            }
            self.fft.process(&mut input, &mut spec).unwrap();
            let power: Vec<f32> = spec.iter().take(NFFT / 2).map(|c| c.re * c.re + c.im * c.im).collect();
            let mut row = [0.0f32; NUM_MEL];
            for (m, bins) in self.mel.iter().enumerate() {
                let e: f32 = bins.iter().map(|&(j, w)| w * power[j]).sum();
                row[m] = e.max(1.192_092_9e-7).ln();
            }
            fb.push(row);
        }

        // LFR: 先頭を (m-1)/2 フレーム複製して、m フレームを n 刻みで連結
        let pad = (LFR_M - 1) / 2;
        let mut padded: Vec<[f32; NUM_MEL]> = vec![fb[0]; pad];
        padded.extend_from_slice(&fb);
        let t_lfr = fb.len().div_ceil(LFR_N);
        let mut out = Vec::with_capacity(t_lfr * NUM_MEL * LFR_M);
        for i in 0..t_lfr {
            let start = i * LFR_N;
            for k in 0..LFR_M {
                let idx = (start + k).min(padded.len() - 1);
                out.extend_from_slice(&padded[idx]);
            }
        }
        for (i, v) in out.iter_mut().enumerate() {
            let d = i % (NUM_MEL * LFR_M);
            *v = (*v + self.neg_mean[d]) * self.inv_std[d];
        }
        out
    }
}

/// Kaldi 互換のメルフィルタバンク(20Hz〜ナイキスト、80本)。各バンクの (FFTビン, 重み) 一覧。
fn mel_banks() -> Vec<Vec<(usize, f32)>> {
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (20.0f32, SAMPLE_RATE as f32 / 2.0);
    let (mel_low, mel_high) = (mel(low), mel(high));
    let delta = (mel_high - mel_low) / (NUM_MEL + 1) as f32;
    let bin_width = SAMPLE_RATE as f32 / NFFT as f32;
    (0..NUM_MEL)
        .map(|i| {
            let left = mel_low + i as f32 * delta;
            let center = left + delta;
            let right = center + delta;
            (0..NFFT / 2)
                .filter_map(|j| {
                    let m = mel(bin_width * j as f32);
                    if m > left && m < right {
                        let w = if m <= center { (m - left) / (center - left) } else { (right - m) / (right - center) };
                        Some((j, w))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect()
}

/// 日本語の文字どうしの間の空白(トークン境界の名残)を詰める。英単語どうしの空白は残す。
fn squeeze_cjk_spaces(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::new();
    for (i, &c) in cs.iter().enumerate() {
        if c == ' ' {
            let prev = i.checked_sub(1).map(|j| cs[j]);
            let next = cs.get(i + 1).copied();
            if prev.is_some_and(|p| !p.is_ascii()) || next.is_some_and(|n| !n.is_ascii()) {
                continue;
            }
        }
        out.push(c);
    }
    out
}
