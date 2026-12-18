//! アプリのデザイン(kawaiiplayer2 に合わせたダークプラム + ピンクのアクセント)と、フォント。
use bevy_egui::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Stroke, TextStyle};

pub const SURFACE: Color32 = Color32::from_rgb(24, 13, 24);
pub const SURFACE2: Color32 = Color32::from_rgb(40, 19, 36);
pub const BORDER: Color32 = Color32::from_rgb(54, 28, 50);
pub const ACCENT: Color32 = Color32::from_rgb(212, 46, 142);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(188, 43, 110);
/// 暗い面の上で読めるピンク(文字・枠用)
pub const ACCENT_TEXT: Color32 = Color32::from_rgb(244, 100, 176);
pub const TEXT: Color32 = Color32::from_rgb(244, 234, 241);
pub const MUTED: Color32 = Color32::from_rgb(165, 139, 160);
pub const OK: Color32 = Color32::from_rgb(120, 214, 150);
pub const WARN: Color32 = Color32::from_rgb(240, 180, 90);
pub const ERR: Color32 = Color32::from_rgb(255, 110, 110);

/// 起動後に1回: フォント(LINE Seed JP)と配色を設定する
pub fn setup(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert("lineseed".into(), FontData::from_static(include_bytes!("../assets/fonts/LINESeedJP_OTF_Rg.otf")).into());
    fonts.font_data.insert("lineseed-bold".into(), FontData::from_static(include_bytes!("../assets/fonts/LINESeedJP_OTF_Bd.otf")).into());
    // LINE Seed JP を最優先に。無い字は、Windows 標準の日本語フォントで補う
    let prop = fonts.families.entry(FontFamily::Proportional).or_default();
    prop.insert(0, "lineseed".into());
    if let Ok(data) = std::fs::read("C:/Windows/Fonts/meiryo.ttc") {
        fonts.font_data.insert("meiryo".into(), FontData::from_owned(data).into());
        fonts.families.entry(FontFamily::Proportional).or_default().push("meiryo".into());
        fonts.families.entry(FontFamily::Monospace).or_default().push("meiryo".into());
    }
    fonts.families.entry(FontFamily::Name("bold".into())).or_default().extend(["lineseed-bold".into(), "lineseed".into()]);
    ctx.set_fonts(fonts);

    let mut v = egui::Visuals::dark();
    v.panel_fill = SURFACE;
    v.window_fill = SURFACE;
    v.extreme_bg_color = SURFACE2; // 入力欄の背景
    v.faint_bg_color = SURFACE2;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(18);
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = ACCENT.linear_multiply(0.45);
    v.selection.stroke = Stroke::new(1.0, ACCENT_TEXT);
    v.hyperlink_color = ACCENT_TEXT;
    let pill = CornerRadius::same(18);
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = pill;
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.bg_fill = SURFACE2;
    v.widgets.inactive.weak_bg_fill = SURFACE2;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.hovered.bg_fill = Color32::from_rgb(60, 26, 52);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(60, 26, 52);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT.linear_multiply(0.7));
    v.widgets.active.bg_fill = ACCENT_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    ctx.set_visuals(v);

    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(14.0, 6.0);
        s.spacing.interact_size.y = 32.0;
        s.text_styles.insert(TextStyle::Body, FontId::proportional(15.0));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(14.0));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
        s.text_styles.insert(TextStyle::Heading, FontId::new(18.0, FontFamily::Name("bold".into())));
    });
}

/// ピル型のトグルボタン。ON はピンクの枠と文字、OFF は控えめな枠。
pub fn pill(ui: &mut egui::Ui, label: &str, on: bool) -> egui::Response {
    let (fill, stroke, text) = if on { (SURFACE2, Stroke::new(1.5, ACCENT), ACCENT_TEXT) } else { (SURFACE, Stroke::new(1.0, BORDER), MUTED) };
    ui.add(
        egui::Button::new(egui::RichText::new(label).color(text))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(18))
            .min_size(egui::vec2(0.0, 34.0)),
    )
}

/// ピンクで塗りつぶした主ボタン(送信など)
pub fn primary(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(egui::RichText::new(label).color(Color32::WHITE))
            .fill(ACCENT_DIM)
            .stroke(Stroke::new(1.0, ACCENT))
            .corner_radius(CornerRadius::same(18))
            .min_size(egui::vec2(0.0, 34.0)),
    )
}

/// 隠す(▽) / 出す(△) 用の小さな三角ボタン
pub fn triangle_button(ui: &mut egui::Ui, down: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(40.0, 28.0), egui::Sense::click());
    let fill = if resp.hovered() { Color32::from_rgb(60, 26, 52) } else { SURFACE2 };
    ui.painter().rect_filled(rect, CornerRadius::same(14), fill);
    ui.painter().rect_stroke(rect, CornerRadius::same(14), Stroke::new(1.0, if resp.hovered() { ACCENT } else { BORDER }), egui::StrokeKind::Inside);
    let c = rect.center();
    let (w, h) = (7.0, 4.5);
    let pts = if down {
        vec![c + egui::vec2(-w, -h), c + egui::vec2(w, -h), c + egui::vec2(0.0, h)]
    } else {
        vec![c + egui::vec2(-w, h), c + egui::vec2(w, h), c + egui::vec2(0.0, -h)]
    };
    ui.painter().add(egui::Shape::convex_polygon(pts, ACCENT_TEXT, Stroke::NONE));
    resp
}

/// アイコンボタンの絵柄
#[derive(Clone, Copy, PartialEq)]
pub enum Icon {
    /// 音声入力(マイク)
    Mic,
    /// 割り込み(「！」つきの吹き出し)
    Barge,
    /// 送信(紙飛行機)
    Send,
}

const ICON_SIZE: f32 = 38.0;

/// 丸いアイコンボタン。`on` は ON/OFF の見た目(OFF は控えめな色+斜線)、`enabled` が false なら押せない。
/// Send は常にピンクで塗りつぶす。
pub fn icon_button(ui: &mut egui::Ui, icon: Icon, on: bool, enabled: bool) -> egui::Response {
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ICON_SIZE, ICON_SIZE), sense);
    let hovered = resp.hovered() && enabled;
    let c = rect.center();
    let s = ICON_SIZE / 38.0;

    let (fill, ring, col) = match (icon, enabled) {
        (Icon::Send, true) => (if hovered { ACCENT } else { ACCENT_DIM }, ACCENT, Color32::WHITE),
        (Icon::Send, false) => (SURFACE2, BORDER, MUTED),
        (_, _) if on => (if hovered { Color32::from_rgb(60, 26, 52) } else { SURFACE2 }, ACCENT, ACCENT_TEXT),
        _ => (if hovered { Color32::from_rgb(40, 19, 36) } else { SURFACE }, BORDER, MUTED),
    };
    let p = ui.painter();
    p.circle(c, ICON_SIZE / 2.0 - 1.0, fill, Stroke::new(if on || icon == Icon::Send { 1.5 } else { 1.0 }, ring));

    let st = Stroke::new(2.0 * s, col);
    let pt = |x: f32, y: f32| c + egui::vec2(x * s, y * s);
    match icon {
        Icon::Mic => {
            // カプセル(マイク本体)
            p.rect_stroke(egui::Rect::from_center_size(pt(0.0, -4.0), egui::vec2(8.0 * s, 14.0 * s)), CornerRadius::same((4.0 * s) as u8), st, egui::StrokeKind::Middle);
            // 受け(下半円)・支柱・台
            let arc: Vec<egui::Pos2> = (0..=16).map(|i| {
                let a = std::f32::consts::PI * i as f32 / 16.0;
                pt(7.5 * a.cos(), -0.5 + 7.5 * a.sin())
            }).collect();
            p.add(egui::Shape::line(arc, st));
            p.line_segment([pt(0.0, 7.0), pt(0.0, 10.0)], st);
            p.line_segment([pt(-4.0, 10.0), pt(4.0, 10.0)], st);
        }
        Icon::Barge => {
            // 吹き出し + 「！」
            p.rect_stroke(egui::Rect::from_center_size(pt(0.0, -2.0), egui::vec2(22.0 * s, 15.0 * s)), CornerRadius::same((5.0 * s) as u8), st, egui::StrokeKind::Middle);
            p.add(egui::Shape::convex_polygon(vec![pt(-5.0, 5.5), pt(-9.0, 11.0), pt(1.0, 5.5)], fill, st));
            p.line_segment([pt(0.0, -7.0), pt(0.0, -2.0)], st);
            p.circle_filled(pt(0.0, 1.5), 1.3 * s, col);
        }
        Icon::Send => {
            // 紙飛行機(右向きの矢じり)
            p.add(egui::Shape::convex_polygon(vec![pt(10.0, 0.0), pt(-8.0, -9.0), pt(-4.0, 0.0), pt(-8.0, 9.0)], col, Stroke::NONE));
        }
    }
    // OFF のときは斜線
    if !on && icon != Icon::Send {
        p.line_segment([pt(-10.0, -10.0), pt(10.0, 10.0)], Stroke::new(2.0 * s, ERR));
    }
    resp
}
