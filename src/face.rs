//! 表情(口パク・まばたき・微笑み)。VRM 1.0 は bevy_vrm1 の Expression、
//! VRM 0.x は blendShapeMaster の bind を読んで glTF のモーフターゲットを直接動かす。
use std::collections::HashMap;

use bevy::prelude::*;
use bevy_vrm1::prelude::*;

/// 目標とする表情の状態(各 0..1)。他のシステムはここに書き込むだけ。
#[derive(Resource, Default)]
pub struct FaceState {
    /// あ・い・う・え・お
    pub vowels: [f32; 5],
    pub blink: f32,
    pub joy: f32,
    pub sorrow: f32,
}

/// VRM 0.x: プリセット名 → [(ノード名, モーフ番号, 重み 0..1)]
#[derive(Resource, Default)]
struct Vrm0Binds(HashMap<String, Vec<(String, usize, f32)>>);

impl Vrm0Binds {
    fn load(path: &str) -> Self {
        let mut me = Self::default();
        let Ok(bytes) = std::fs::read(path) else { return me };
        if bytes.len() < 20 {
            return me;
        }
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let Some(json) = bytes.get(20..20 + len).and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok()) else { return me };
        let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
        let groups = json["extensions"]["VRM"]["blendShapeMaster"]["blendShapeGroups"].as_array().cloned().unwrap_or_default();
        for g in groups {
            let Some(preset) = g["presetName"].as_str() else { continue };
            for b in g["binds"].as_array().into_iter().flatten() {
                let (Some(mesh), Some(index), Some(weight)) = (b["mesh"].as_u64(), b["index"].as_u64(), b["weight"].as_f64()) else { continue };
                for n in nodes.iter().filter(|n| n["mesh"].as_u64() == Some(mesh)) {
                    if let Some(name) = n["name"].as_str() {
                        me.0.entry(preset.to_lowercase()).or_default().push((name.to_string(), index as usize, weight as f32 / 100.0));
                    }
                }
            }
        }
        info!("[face] VRM0 の表情プリセット: {:?}", me.0.keys().collect::<Vec<_>>());
        me
    }
}

pub struct FacePlugin {
    pub vrm1: bool,
    pub path: &'static str,
}

impl Plugin for FacePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FaceState>().add_systems(Update, face_test.before(apply_vrm1).before(apply_vrm0));
        if self.vrm1 {
            app.add_systems(Update, apply_vrm1);
        } else {
            app.insert_resource(Vrm0Binds::load(self.path)).add_systems(Update, apply_vrm0);
        }
    }
}

fn apply_vrm1(mut commands: Commands, face: Res<FaceState>, vrms: Query<Entity, With<Vrm>>) {
    const NAMES: [&str; 5] = ["aa", "ih", "ou", "ee", "oh"];
    let (i, w) = face.vowels.iter().copied().enumerate().fold((0, 0.0), |a, (i, w)| if w > a.1 { (i, w) } else { a });
    for vrm in &vrms {
        commands.trigger(ModifyExpressions::mouth(vrm, NAMES[i], w));
        commands.trigger(ModifyExpressions::single(vrm, "blink", face.blink));
        commands.trigger(ModifyExpressions::single(vrm, "happy", face.joy));
        commands.trigger(ModifyExpressions::single(vrm, "sad", face.sorrow));
    }
}

fn apply_vrm0(face: Res<FaceState>, binds: Res<Vrm0Binds>, mut meshes: Query<(&Name, &mut MorphWeights)>) {
    let values = [
        ("a", face.vowels[0]),
        ("i", face.vowels[1]),
        ("u", face.vowels[2]),
        ("e", face.vowels[3]),
        ("o", face.vowels[4]),
        ("blink", face.blink),
        ("joy", face.joy),
        ("sorrow", face.sorrow),
    ];
    let mut target: HashMap<(&str, usize), f32> = HashMap::new();
    for (preset, val) in values {
        for (node, idx, w) in binds.0.get(preset).into_iter().flatten() {
            let e = target.entry((node.as_str(), *idx)).or_insert(0.0);
            *e = e.max(val * w);
        }
    }
    for (name, mut mw) in &mut meshes {
        for ((node, idx), v) in &target {
            if name.as_str() == *node {
                if let Some(slot) = mw.weights_mut().get_mut(*idx) {
                    *slot = *v;
                }
            }
        }
    }
}

/// 動作確認用: 環境変数 FACE_TEST=1 のとき、起動8秒後に「あ」の口で固定する。
pub fn face_test(time: Res<Time>, mut face: ResMut<FaceState>) {
    if std::env::var("FACE_TEST").is_ok() && time.elapsed_secs() > 8.0 {
        face.vowels = [1.0, 0.0, 0.0, 0.0, 0.0];
    }
}
