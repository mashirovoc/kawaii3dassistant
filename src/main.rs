use bevy::prelude::*;
use bevy::window::WindowResolution;
use bevy_egui::EguiPlugin;
use bevy_vrm1::prelude::*;

mod face;
mod agent;
mod approval;
mod asr;
mod kokoro;
mod llm;
mod look;
mod motion;
mod onnx;
mod theme;
mod tts;
mod ui;
mod voice;

const VRM_PATH: &str = "assets/vrm/character.vrm";

/// VRM 1.0 は拡張 VRMC_vrm を持つ。0.x は -Z 向きなので 180° 回して正面をカメラに向ける。
fn is_vrm1(path: &str) -> bool {
    std::fs::read(path).map(|b| b.windows(8).any(|w| w == b"VRMC_vrm")).unwrap_or(false)
}

fn main() {
    // Claude Code の PreToolUse フックとして呼ばれたときは、アプリを起動せずに承認の問い合わせだけ行う
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--approve-hook") {
        let port = args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1)).and_then(|p| p.parse().ok()).unwrap_or(18765);
        approval::run_hook(port);
        return;
    }
    let vrm1 = is_vrm1(VRM_PATH);
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "kawaii3d".into(),
                    resolution: WindowResolution::new(720, 960),
                    ..default()
                }),
                ..default()
            }),
            VrmPlugin,
            EguiPlugin::default(),
            ui::ChatUiPlugin,
            tts::TtsPlugin,
            motion::MotionPlugin,
            face::FacePlugin { vrm1, path: VRM_PATH },
            look::LookPlugin,
            agent::AgentPlugin,
        ))
        .insert_resource(ClearColor(Color::WHITE))
        .insert_resource(motion::Forward(if vrm1 { 1.0 } else { -1.0 }))
        .insert_resource(llm::Llm::start())
        .insert_resource(voice::Voice::start())
        .add_message::<ui::SpeakSentence>()
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands, asset_server: Res<AssetServer>, fwd: Res<motion::Forward>) {
    commands.spawn((
        VrmHandle(asset_server.load("vrm/character.vrm")),
        Transform::from_rotation(Quat::from_rotation_y(if fwd.0 > 0.0 { 0.0 } else { std::f32::consts::PI })),
    ));
}
