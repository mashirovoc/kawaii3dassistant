#[path = "../onnx.rs"]
mod onnx;
#[path = "../kokoro.rs"]
mod kokoro;

fn main() {
    let text = std::env::args().nth(1).unwrap_or_else(|| "こんにちは、今日はいい天気ですね。".into());
    let mut k = kokoro::Kokoro::new("models/kokoro", "jf_alpha").expect("init");
    for i in 0..2 {
        let t = std::time::Instant::now();
        let (wav, ph) = k.synth(&text, 1.0).expect("synth");
        let secs = wav.len() as f32 / kokoro::SAMPLE_RATE as f32;
        println!("[{i}] phonemes: {ph}\n    audio {secs:.2}s, took {:?}", t.elapsed());
        if i == 1 {
            let mut out = Vec::new();
            let data: Vec<u8> = wav.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
            out.extend(b"RIFF");
            out.extend((36 + data.len() as u32).to_le_bytes());
            out.extend(b"WAVEfmt ");
            out.extend(16u32.to_le_bytes());
            out.extend(1u16.to_le_bytes());
            out.extend(1u16.to_le_bytes());
            out.extend(kokoro::SAMPLE_RATE.to_le_bytes());
            out.extend((kokoro::SAMPLE_RATE * 2).to_le_bytes());
            out.extend(2u16.to_le_bytes());
            out.extend(16u16.to_le_bytes());
            out.extend(b"data");
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(data);
            std::fs::write("scratch/out.wav", out).unwrap();
        }
    }
}
