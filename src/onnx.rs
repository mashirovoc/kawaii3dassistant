//! ort の Environment はプロセスで1つしか作れないので、TTS と音声認識で共有する。
use std::sync::OnceLock;

use ort::environment::Environment;

static ENV: OnceLock<Environment> = OnceLock::new();

pub fn shared_env() -> Environment {
    ENV.get_or_init(|| ort::environment::init().build().expect("ONNX Runtime を初期化できません")).clone()
}
