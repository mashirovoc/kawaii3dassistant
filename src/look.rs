//! 立体的に見せるための照明(キー/フィル/リムの3灯 + 手続き生成のスタジオ環境マップによる反射光)。
use std::collections::HashSet;

use bevy::asset::RenderAssetUsages;
use bevy::gltf::GltfMaterialName;
use bevy::light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, GeneratedEnvironmentMapLight, ShadowFilteringMethod};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension};

use crate::motion::MainCamera;

pub struct LookPlugin;

impl Plugin for LookPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DirectionalLightShadowMap { size: 4096 })
            .add_systems(Startup, setup_stage)
            .add_systems(Update, make_lit);
    }
}

fn setup_stage(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    // キーライト: 暖色・やや左上の正面から。影あり。
    commands.spawn((
        DirectionalLight {
            illuminance: 1_300.0,
            color: Color::srgb(1.0, 0.92, 0.86),
            shadow_maps_enabled: true,
            shadow_depth_bias: 0.01,
            shadow_normal_bias: 0.6,
            ..default()
        },
        CascadeShadowConfigBuilder { num_cascades: 1, minimum_distance: 0.1, maximum_distance: 3.5, first_cascade_far_bound: 3.5, overlap_proportion: 0.2 }.build(),
        Transform::from_xyz(-1.0, 2.2, 1.8).looking_at(Vec3::new(0.0, 1.2, 0.0), Vec3::Y),
    ));
    // フィル: 寒色・右から弱く。影を柔らかく起こす。
    commands.spawn((
        DirectionalLight {
            illuminance: 600.0,
            color: Color::srgb(1.0, 0.88, 0.92),
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(2.0, 0.6, 1.8).looking_at(Vec3::new(0.0, 1.2, 0.0), Vec3::Y),
    ));
    // リム: 背後の斜め上から。輪郭にハイライトを入れて背景から浮かせる。
    commands.spawn((
        DirectionalLight {
            illuminance: 1_400.0,
            color: Color::srgb(1.0, 0.98, 0.96),
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(1.6, 1.8, -2.2).looking_at(Vec3::new(0.0, 1.2, 0.0), Vec3::Y),
    ));

    commands.spawn((
        Camera3d::default(),
        MainCamera,
        Tonemapping::None,
        DebandDither::Disabled,
        ShadowFilteringMethod::Gaussian,
        GeneratedEnvironmentMapLight {
            environment_map: images.add(studio_cubemap()),
            intensity: 150.0,
            rotation: Quat::IDENTITY,
            affects_lightmapped_mesh_diffuse: true,
        },
        // 仮の位置。モデル読み込み後に motion::frame_camera が顔のアップに調整する
        Transform::from_xyz(0.0, 1.3, 0.9).looking_at(Vec3::new(0.0, 1.3, 0.0), Vec3::Y),
    ));
}

/// 白い撮影スタジオ風の環境マップ: 上と斜めにソフトボックス、足元は白い床の照り返し。
fn studio_cubemap() -> Image {
    const N: u32 = 32;
    let boxes: [(Vec3, f32, f32); 3] = [
        (Vec3::new(-0.5, 0.7, 0.8), 5.0, 6.0),  // キー側ソフトボックス
        (Vec3::new(0.0, 1.0, 0.0), 2.5, 2.0),   // 天井
        (Vec3::new(0.7, 0.5, -0.7), 8.0, 10.0), // 背後のリム
    ];
    let mut data: Vec<u8> = Vec::with_capacity((N * N * 6 * 8) as usize);
    for face in 0..6 {
        for y in 0..N {
            for x in 0..N {
                let u = 2.0 * (x as f32 + 0.5) / N as f32 - 1.0;
                let v = 2.0 * (y as f32 + 0.5) / N as f32 - 1.0;
                let dir = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                }
                .normalize();
                // ベース: 地平線は明るい白、下は白い床の反射、上はやや明るい
                let base = 0.9 + 0.5 * dir.y.max(0.0) - 0.25 * (-dir.y).max(0.0);
                let mut c = Vec3::splat(base);
                for (d, power, sharp) in boxes {
                    let k = dir.dot(d.normalize()).max(0.0).powf(sharp * 3.0);
                    c += Vec3::splat(power * k);
                }
                // ほんのり暖色
                let rgb = c * Vec3::new(1.0, 0.985, 0.97);
                for ch in [rgb.x, rgb.y, rgb.z, 1.0] {
                    data.extend_from_slice(&f32_to_f16(ch).to_le_bytes());
                }
            }
        }
    }
    let mut img = Image::new(
        Extent3d { width: N, height: N, depth_or_array_layers: 6 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.texture_view_descriptor = Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..default() });
    img
}

/// f32 → IEEE754 half(正の有限値のみ想定の簡易版)
fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = (b >> 13) & 0x3FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | man as u16
    }
}

/// VRM 0.x のマテリアルは KHR_materials_unlit(MToon のフォールバック)で、ライトが効かない。
/// 肌・髪・服を物理ベース(PBR)に切り替えて立体的にする。目・眉・まつ毛・口は崩れないよう unlit のまま。
fn make_lit(
    mut materials: ResMut<Assets<StandardMaterial>>,
    q: Query<(&GltfMaterialName, &MeshMaterial3d<StandardMaterial>)>,
    mut done: Local<HashSet<AssetId<StandardMaterial>>>,
) {
    for (name, handle) in &q {
        let id = handle.0.id();
        if !done.insert(id) {
            continue;
        }
        let n = name.0.as_str();
        // (粗さ, 反射率, 自己発光で暗部を持ち上げる量)
        let (rough, refl, glow) = if n.contains("_SKIN") {
            (0.8, 0.12, SKIN_GLOW)
        } else if n.contains("_HAIR") {
            (0.5, 0.25, HAIR_GLOW)
        } else if n.contains("_CLOTH") {
            (0.75, 0.2, CLOTH_GLOW)
        } else {
            continue;
        };
        if let Some(mut m) = materials.get_mut(id) {
            m.unlit = false;
            m.perceptual_roughness = rough;
            m.metallic = 0.0;
            m.reflectance = refl;
            m.emissive_texture = m.base_color_texture.clone();
            m.emissive = LinearRgba::gray(glow);
        }
    }
}

const SKIN_GLOW: f32 = 0.55;
const HAIR_GLOW: f32 = 0.30;
const CLOTH_GLOW: f32 = 0.20;
