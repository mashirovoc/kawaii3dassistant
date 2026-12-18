#[path = "../onnx.rs"]
mod onnx;
#[path = "../asr.rs"]
mod asr;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "scratch/out.wav".into());
    let bytes = std::fs::read(&path).expect("wav を読めません");
    // 44byte ヘッダの 16bit mono PCM を想定
    let rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let pcm: Vec<f32> = bytes[44..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
    // 線形補間で 16kHz に変換
    let ratio = rate as f32 / asr::SAMPLE_RATE as f32;
    let n = (pcm.len() as f32 / ratio) as usize;
    let wav: Vec<f32> = (0..n)
        .map(|i| {
            let p = i as f32 * ratio;
            let (a, f) = (p as usize, p.fract());
            pcm[a] * (1.0 - f) + pcm[(a + 1).min(pcm.len() - 1)] * f
        })
        .collect();
    let mut r = asr::Recognizer::new("models/sensevoice").expect("init");
    let t = std::time::Instant::now();
    let text = r.recognize(&wav).expect("recognize");
    println!("認識結果: 「{text}」 ({:.2}s の音声を {:?} で認識)", n as f32 / 16000.0, t.elapsed());
}
