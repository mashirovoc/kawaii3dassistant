//! 手続き的なモーション(Tポーズ解消・呼吸・首振り・まばたき・発話うなずき)と、バストアップのカメラ自動調整。
//! ボーンは VRoid 系のノード名(J_Bip_*)で特定するので、VRM 0.x / 1.0 どちらでも動く。
use bevy::prelude::*;
use crate::face::FaceState;

/// 現在の口の開き(0..1)。リップシンクが更新し、うなずきに使う。
#[derive(Resource, Default)]
pub struct MouthLevel(pub f32);

/// モデルの正面方向(ローカルZ軸の符号)。VRM 1.0 は +1、VRM 0.x は -1。
#[derive(Resource)]
pub struct Forward(pub f32);

#[derive(Component)]
pub struct MainCamera;

/// 反応モーションの種類
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum GestureKind {
    Nod,
    Shy,
    Happy,
    Sad,
}

impl GestureKind {
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "nod" => Some(Self::Nod),
            "shy" => Some(Self::Shy),
            "happy" => Some(Self::Happy),
            "sad" => Some(Self::Sad),
            _ => None,
        }
    }

    fn duration(self) -> f32 {
        match self {
            Self::Nod => 1.3,
            Self::Shy => 3.2,
            Self::Happy => 2.2,
            Self::Sad => 3.0,
        }
    }
}

/// 反応モーションの発火要求
#[derive(Message)]
pub struct DoGesture(pub GestureKind);

/// 再生中の反応モーション
#[derive(Resource, Default)]
struct Gesture(Option<(GestureKind, f32)>);

/// 反応モーションによる、その時点のオフセット
#[derive(Resource, Default)]
struct GestureFx {
    head_pitch: f32,
    head_roll: f32,
    spine_pitch: f32,
}

#[derive(Component, Clone, Copy, PartialEq)]
enum BoneKind {
    UpperArmL,
    UpperArmR,
    LowerArmL,
    LowerArmR,
    Spine,
    Chest,
    Neck,
    Head,
}

/// 静止姿勢の回転と、腕が伸びている向き(ローカルX軸の符号)
#[derive(Component)]
struct BoneRest {
    rot: Quat,
    dir: f32,
}

fn kind_of(name: &str) -> Option<BoneKind> {
    Some(match name {
        "J_Bip_L_UpperArm" => BoneKind::UpperArmL,
        "J_Bip_R_UpperArm" => BoneKind::UpperArmR,
        "J_Bip_L_LowerArm" => BoneKind::LowerArmL,
        "J_Bip_R_LowerArm" => BoneKind::LowerArmR,
        "J_Bip_C_Spine" => BoneKind::Spine,
        "J_Bip_C_Chest" => BoneKind::Chest,
        "J_Bip_C_Neck" => BoneKind::Neck,
        "J_Bip_C_Head" => BoneKind::Head,
        _ => return None,
    })
}

pub struct MotionPlugin;

impl Plugin for MotionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MouthLevel>()
            .init_resource::<Gesture>()
            .init_resource::<GestureFx>()
            .add_message::<DoGesture>()
            .add_systems(Update, (record_rest, blink_and_smile, update_gesture, animate_bones, frame_camera).chain());
    }
}

/// 初回に各ボーンの静止姿勢(Tポーズ)を記録する
fn record_rest(mut commands: Commands, bones: Query<(Entity, &Name, &Transform), Without<BoneRest>>) {
    for (e, name, t) in &bones {
        if let Some(kind) = kind_of(name.as_str()) {
            let dir = if t.translation.x >= 0.0 { 1.0 } else { -1.0 };
            commands.entity(e).insert((kind, BoneRest { rot: t.rotation, dir }));
        }
    }
}

fn animate_bones(
    time: Res<Time>,
    mouth: Res<MouthLevel>,
    fwd: Res<Forward>,
    fx: Res<GestureFx>,
    mut talk: Local<f32>,
    mut bones: Query<(&mut Transform, &BoneRest, &BoneKind)>,
) {
    let t = time.elapsed_secs();
    *talk += (mouth.0 - *talk) * (time.delta_secs() * 6.0).min(1.0);
    let breath = (t * 1.5).sin();
    let f = fwd.0;
    let (x, y, z) = (Quat::from_rotation_x, Quat::from_rotation_y, Quat::from_rotation_z);
    /// 腕を下ろす角度(Tポーズからの回転)
    const ARM_DOWN: f32 = 1.15;
    /// 肘を前に曲げる角度
    const ELBOW: f32 = 0.28;

    for (mut tr, rest, kind) in &mut bones {
        let d = rest.dir;
        let offset = match kind {
            // 腕が +X に伸びていれば -Z 回転、-X なら +Z 回転で下に下ろす
            BoneKind::UpperArmL | BoneKind::UpperArmR => {
                let side = if *kind == BoneKind::UpperArmL { 1.0 } else { -1.0 };
                z(-d * (ARM_DOWN + 0.025 * breath * side))
            }
            BoneKind::LowerArmL | BoneKind::LowerArmR => y(-d * f * ELBOW),
            BoneKind::Spine => x(f * (0.012 * breath + 0.02 * *talk + fx.spine_pitch)) * z(0.015 * (t * 0.6).sin()),
            BoneKind::Chest => x(f * 0.01 * (t * 1.5 + 0.6).sin()),
            BoneKind::Neck => y(0.04 * (t * 0.5).sin()) * x(f * 0.02 * (t * 0.7).sin()),
            BoneKind::Head => {
                y(0.05 * (t * 0.43 + 1.0).sin()) * x(f * (0.02 * (t * 0.9).sin() + 0.05 * *talk * (t * 8.0).sin() + fx.head_pitch)) * z(0.02 * (t * 0.37).sin() + fx.head_roll)
            }
        };
        tr.rotation = offset * rest.rot;
    }
}

/// まばたきと、ほんのり微笑み(表情は VRM 1.0 モデルでのみ有効)
fn blink_and_smile(
    time: Res<Time>,
    mut face: ResMut<FaceState>,
    mut next: Local<f32>,
    mut start: Local<Option<f32>>,
    mut seed: Local<u32>,
) {
    let t = time.elapsed_secs();
    if *seed == 0 {
        *seed = 0x9E37_79B9;
    }
    let mut rnd = || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed % 10_000) as f32 / 10_000.0
    };
    if start.is_none() && t > *next {
        *start = Some(t);
        *next = t + 2.0 + rnd() * 3.5;
    }
    let mut w = 0.0;
    if let Some(s) = *start {
        let p = (t - s) / 0.18;
        if p >= 1.0 {
            *start = None;
        } else {
            w = (p * std::f32::consts::PI).sin();
        }
    }
    face.blink = w;
    face.joy = 0.25;
}

/// 頭の位置からバストアップ(腰〜頭の少し上)になるようカメラを合わせる。モデルが読み込まれたら1回だけ実行。
fn frame_camera(
    bones: Query<(&GlobalTransform, &BoneKind)>,
    mut cam: Query<(&mut Transform, &Projection), With<MainCamera>>,
    mut done: Local<bool>,
    mut waited: Local<u32>,
) {
    if *done {
        return;
    }
    let Some((h, _)) = bones.iter().find(|(_, k)| **k == BoneKind::Head) else { return };
    let head_y = h.translation().y;
    *waited += 1;
    if head_y < 0.3 || *waited < 30 {
        return;
    }
    let Ok((mut tr, proj)) = cam.single_mut() else { return };
    let fov = match proj {
        Projection::Perspective(p) => p.fov,
        _ => 0.785,
    };
    let bottom = head_y - 0.31;
    let top = head_y + 0.23;
    let center = (bottom + top) / 2.0;
    let height = top - bottom;
    let dist = (height / 2.0) / (fov / 2.0).tan() * 1.10;
    // 少し高い位置から、やや見下ろす(約7度)
    *tr = Transform::from_xyz(0.0, center + 0.07, dist).looking_at(Vec3::new(0.0, center - 0.01, 0.0), Vec3::Y);
    info!("[motion] カメラをバストアップに調整: head_y={head_y:.2} dist={dist:.2}");
    *done = true;
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 反応モーション(うなずく・照れる・喜ぶ・しょんぼり)の進行を計算し、表情とボーンのオフセットに反映する。
fn update_gesture(
    time: Res<Time>,
    mut requests: MessageReader<DoGesture>,
    mut gesture: ResMut<Gesture>,
    mut fx: ResMut<GestureFx>,
    mut face: ResMut<FaceState>,
) {
    let now = time.elapsed_secs();
    for DoGesture(kind) in requests.read() {
        gesture.0 = Some((*kind, now));
    }
    *fx = GestureFx::default();
    let Some((kind, start)) = gesture.0 else { return };
    let t = now - start;
    let dur = kind.duration();
    if t > dur {
        gesture.0 = None;
        return;
    }
    // 入りは素早く、終わりはゆっくり戻る
    let e = smoothstep(0.0, 0.25, t) * (1.0 - smoothstep(dur - 0.8, dur, t));
    match kind {
        GestureKind::Nod => {
            // 2回うなずく
            let w = smoothstep(0.0, 0.1, t) * (1.0 - smoothstep(dur - 0.3, dur, t));
            fx.head_pitch = 0.2 * w * (t * std::f32::consts::TAU / 0.6).sin().max(-0.2);
            fx.spine_pitch = 0.5 * fx.head_pitch;
        }
        GestureKind::Shy => {
            // うつむいて首をかしげ、はにかむ
            fx.head_pitch = 0.18 * e;
            fx.head_roll = 0.12 * e + 0.02 * e * (t * 6.0).sin();
            fx.spine_pitch = 0.03 * e;
            face.joy = face.joy.max(0.9 * e);
        }
        GestureKind::Happy => {
            fx.spine_pitch = -0.03 * e + 0.03 * e * (t * 12.0).sin().abs();
            fx.head_roll = 0.05 * e * (t * 5.0).sin();
            face.joy = face.joy.max(1.0 * e);
        }
        GestureKind::Sad => {
            fx.head_pitch = 0.14 * e;
            fx.spine_pitch = 0.03 * e;
            face.sorrow = 0.8 * e;
        }
    }
}
