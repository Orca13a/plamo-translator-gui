#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // リリースビルド時に黒いコンソール窓を消す

use anyhow::{Context, Result};
use arboard::Clipboard;
use eframe::egui;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant};

// UIと推論スレッド間のメッセージ
#[derive(Clone, Copy, PartialEq, Eq)]
struct TranslationLanguage {
    code: &'static str,
    name: &'static str,
}

impl TranslationLanguage {
    const fn new(code: &'static str, name: &'static str) -> Self {
        Self { code, name }
    }
}

const AUTO_LANGUAGE: TranslationLanguage = TranslationLanguage::new("auto", "自動判定");
const LANGUAGES: &[TranslationLanguage] = &[
    TranslationLanguage::new("ja", "日本語"),
    TranslationLanguage::new("en", "英語"),
    TranslationLanguage::new("zh-hans", "中国語（簡体）"),
    TranslationLanguage::new("zh-hant", "中国語（繁体）"),
    TranslationLanguage::new("ko", "韓国語"),
    TranslationLanguage::new("ar", "アラビア語"),
    TranslationLanguage::new("az", "アゼルバイジャン語"),
    TranslationLanguage::new("be", "ベラルーシ語"),
    TranslationLanguage::new("bg", "ブルガリア語"),
    TranslationLanguage::new("bn", "ベンガル語"),
    TranslationLanguage::new("ca", "カタルーニャ語"),
    TranslationLanguage::new("ceb", "セブアノ語"),
    TranslationLanguage::new("de", "ドイツ語"),
    TranslationLanguage::new("es", "スペイン語"),
    TranslationLanguage::new("et", "エストニア語"),
    TranslationLanguage::new("eu", "バスク語"),
    TranslationLanguage::new("fa", "ペルシア語"),
    TranslationLanguage::new("fr", "フランス語"),
    TranslationLanguage::new("gu", "グジャラート語"),
    TranslationLanguage::new("he", "ヘブライ語"),
    TranslationLanguage::new("hi", "ヒンディー語"),
    TranslationLanguage::new("hr", "クロアチア語"),
    TranslationLanguage::new("hu", "ハンガリー語"),
    TranslationLanguage::new("hy", "アルメニア語"),
    TranslationLanguage::new("id", "インドネシア語"),
    TranslationLanguage::new("it", "イタリア語"),
    TranslationLanguage::new("jv", "ジャワ語"),
    TranslationLanguage::new("ka", "ジョージア語"),
    TranslationLanguage::new("kk", "カザク語"),
    TranslationLanguage::new("km", "クメール語"),
    TranslationLanguage::new("lt", "リトアニア語"),
    TranslationLanguage::new("lv", "ラトビア語"),
    TranslationLanguage::new("ml", "マラヤーラム語"),
    TranslationLanguage::new("mr", "マラーティー語"),
    TranslationLanguage::new("ms", "マレー語"),
    TranslationLanguage::new("my", "ミャンマー語"),
    TranslationLanguage::new("ne", "ネパール語"),
    TranslationLanguage::new("nl", "オランダ語"),
    TranslationLanguage::new("pa", "パンジャブ語"),
    TranslationLanguage::new("pl", "ポーランド語"),
    TranslationLanguage::new("ru", "ロシア語"),
    TranslationLanguage::new("si", "シンハラ語"),
    TranslationLanguage::new("sk", "スロバキア語"),
    TranslationLanguage::new("sl", "スロベニア語"),
    TranslationLanguage::new("sr", "セルビア語"),
    TranslationLanguage::new("sw", "スワヒリ語"),
    TranslationLanguage::new("ta", "タミル語"),
    TranslationLanguage::new("te", "テルグ語"),
    TranslationLanguage::new("th", "タイ語"),
    TranslationLanguage::new("tl", "タガログ語"),
    TranslationLanguage::new("ur", "ウルドゥー語"),
    TranslationLanguage::new("uz", "ウズベク語"),
    TranslationLanguage::new("vi", "ベトナム語"),
];

enum WorkerRequest {
    LoadModel(PathBuf),
    Translate {
        text: String,
        is_polite: bool,
        target_language: TranslationLanguage,
    },
}

enum WorkerResponse {
    ModelLoaded(PathBuf),
    ModelLoadError(PathBuf, String),
    TranslationChunk { text: String, generated_tokens: u64 },
    TranslationChunkStarted(usize),
    TranslationProgress(usize),
    Translated(String),
    TranslationCancelled,
    Error(String),
}

fn main() -> eframe::Result<()> {
    let settings_path = settings_path();
    let (settings, settings_error) =
        load_settings(settings_path.as_ref().ok().map(|path| path.as_path()));
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size(settings.window_size())
        .with_min_inner_size([560.0, 300.0])
        .with_title("PLaMo 3 Translate - GUI");
    if let Some(position) = settings.window_position() {
        viewport = viewport.with_position(position);
    }
    if settings.always_on_top {
        viewport = viewport.with_always_on_top();
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "PLaMo 3 Translate",
        options,
        Box::new(move |cc| {
            setup_language_fonts(&cc.egui_ctx);
            Ok(Box::new(TranslatorApp::new(
                settings,
                settings_path.ok(),
                settings_error,
            )))
        }),
    )
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default)]
struct AppSettings {
    model: Option<String>,
    source_language: String,
    target_language: String,
    is_polite: bool,
    always_on_top: bool,
    window_width: f32,
    window_height: f32,
    window_x: Option<f32>,
    window_y: Option<f32>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            model: None,
            source_language: AUTO_LANGUAGE.code.to_owned(),
            target_language: LANGUAGES[0].code.to_owned(),
            is_polite: true,
            always_on_top: false,
            window_width: 800.0,
            window_height: 520.0,
            window_x: None,
            window_y: None,
        }
    }
}

impl AppSettings {
    fn window_size(&self) -> [f32; 2] {
        [
            valid_window_dimension(self.window_width, 560.0, 800.0),
            valid_window_dimension(self.window_height, 300.0, 520.0),
        ]
    }

    fn window_position(&self) -> Option<[f32; 2]> {
        match (self.window_x, self.window_y) {
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() => Some([x, y]),
            _ => None,
        }
    }
}

fn valid_window_dimension(dimension: f32, minimum: f32, default: f32) -> f32 {
    if dimension.is_finite() && dimension >= minimum {
        dimension
    } else {
        default
    }
}

fn settings_path() -> Result<PathBuf> {
    Ok(std::env::current_dir()
        .context("カレントフォルダーを取得できません")?
        .join("setting.json"))
}

fn load_settings(path: Option<&Path>) -> (AppSettings, Option<String>) {
    let Some(path) = path else {
        return (
            AppSettings::default(),
            Some("設定保存先を特定できません".to_owned()),
        );
    };
    match std::fs::read_to_string(path) {
        Ok(contents) => match serde_json::from_str(&contents) {
            Ok(settings) => (settings, None),
            Err(error) => (
                AppSettings::default(),
                Some(format!("設定ファイルを読み込めません: {error}")),
            ),
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            (AppSettings::default(), None)
        }
        Err(error) => (
            AppSettings::default(),
            Some(format!("設定ファイルを読み込めません: {error}")),
        ),
    }
}

// 翻訳ウィンドウ専用に使うフォントを登録する
fn setup_language_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let all_candidates = [
        "meiryo.ttc",
        "YuGothM.ttc",
        "msgothic.ttc",
        "msyh.ttc",
        "msjh.ttc",
        "msjhbd.ttc",
        "simsun.ttc",
        "malgun.ttf",
        "gulim.ttc",
        "batang.ttc",
        "segoeui.ttf",
        "arial.ttf",
        "tahoma.ttf",
        "Nirmala.ttf",
        "NirmalaB.ttf",
        "NirmalaS.ttf",
        "LeelawUI.ttf",
        "LeelawadeeUI.ttf",
    ];

    let mut loaded_font_names = Vec::new();
    for (index, file_name) in all_candidates.iter().enumerate() {
        let path = format!("C:\\Windows\\Fonts\\{file_name}");
        if let Ok(font_data) = std::fs::read(path) {
            let font_name = format!("language-font-{index}");
            fonts.font_data.insert(
                font_name.clone(),
                egui::FontData::from_owned(font_data).into(),
            );
            loaded_font_names.push(((*file_name).to_owned(), font_name));
        }
    }

    if loaded_font_names.is_empty() {
        return;
    }

    let default_fonts = ["meiryo.ttc", "segoeui.ttf", "arial.ttf"]
        .iter()
        .filter_map(|file_name| {
            loaded_font_names
                .iter()
                .find(|(loaded_name, _)| loaded_name == file_name)
                .map(|(_, font_name)| font_name.clone())
        })
        .collect::<Vec<_>>();
    if let Some(font_name) = default_fonts.first() {
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, font_name.clone());
        }
    }

    let families = [
        (
            "language-ja",
            &["meiryo.ttc", "YuGothM.ttc", "msgothic.ttc", "segoeui.ttf"][..],
        ),
        (
            "language-zh",
            &[
                "msyh.ttc",
                "msjh.ttc",
                "msjhbd.ttc",
                "simsun.ttc",
                "meiryo.ttc",
            ][..],
        ),
        (
            "language-ko",
            &["malgun.ttf", "gulim.ttc", "batang.ttc", "meiryo.ttc"][..],
        ),
        (
            "language-arabic",
            &["segoeui.ttf", "arial.ttf", "tahoma.ttf", "meiryo.ttc"][..],
        ),
        (
            "language-indic",
            &["Nirmala.ttf", "NirmalaB.ttf", "NirmalaS.ttf", "segoeui.ttf"][..],
        ),
        (
            "language-thai",
            &[
                "LeelawUI.ttf",
                "LeelawadeeUI.ttf",
                "segoeui.ttf",
                "tahoma.ttf",
            ][..],
        ),
        (
            "language-cyrillic",
            &["segoeui.ttf", "arial.ttf", "meiryo.ttc"][..],
        ),
        (
            "language-default",
            &["segoeui.ttf", "arial.ttf", "meiryo.ttc", "YuGothM.ttc"][..],
        ),
    ];

    for (family_name, candidates) in families {
        let font_names = candidates
            .iter()
            .filter_map(|file_name| {
                loaded_font_names
                    .iter()
                    .find(|(loaded_name, _)| loaded_name == file_name)
                    .map(|(_, font_name)| font_name.clone())
            })
            .collect::<Vec<_>>();
        if !font_names.is_empty() {
            fonts
                .families
                .insert(egui::FontFamily::Name(family_name.into()), font_names);
        }
    }
    ctx.set_fonts(fonts);
}

/// 原文・訳文ウインドウの枠線と内容（文字・スクロールバー）の間の余白
const FRAME_MARGIN: i8 = 4;

/// スクロールバーの空白部分クリックを「1画面分スクロール」にし、
/// スクロール後の上端を行の先頭に揃えるための状態
#[derive(Default)]
struct PageScrollState {
    /// 次フレームで適用するオフセット
    pending: Option<f32>,
}

impl PageScrollState {
    /// ScrollArea表示前に呼ぶ。Some なら vertical_scroll_offset に指定する
    fn begin(&mut self) -> Option<f32> {
        self.pending.take()
    }

    /// target 付近の行頭を返す。direction: -1=target以上で最小, 1=target以下で最大, 0=最も近い
    fn snap_to_row(row_tops: &[f32], target: f32, max_offset: f32, direction: i8) -> f32 {
        if row_tops.is_empty() {
            return target.clamp(0.0, max_offset);
        }
        let candidates = row_tops.iter().copied().filter(|&y| y <= max_offset + 0.5);
        let snapped = match direction {
            1 => candidates
                .filter(|&y| y <= target + 0.5)
                .fold(0.0_f32, f32::max),
            -1 => candidates
                .filter(|&y| y >= target - 0.5)
                .fold(f32::INFINITY, f32::min),
            _ => candidates.fold(f32::INFINITY, |best, y| {
                if (y - target).abs() < (best - target).abs() {
                    y
                } else {
                    best
                }
            }),
        };
        if snapped.is_finite() {
            snapped.clamp(0.0, max_offset)
        } else {
            target.clamp(0.0, max_offset)
        }
    }

    /// ScrollArea表示後に呼ぶ。スクロールバーの空白部分に透明な領域を重ねて
    /// ページ送りし、スクロールが止まったら上端を行頭に揃える。
    /// row_tops: 各行の上端（コンテンツ座標）
    fn end<R>(
        &mut self,
        ui: &egui::Ui,
        outer_rect: egui::Rect,
        output: &egui::scroll_area::ScrollAreaOutput<R>,
        row_tops: &[f32],
    ) {
        let viewport = output.inner_rect;
        let height = viewport.height();
        let content_height = output.content_size.y;
        if content_height <= height || height <= 0.0 {
            return;
        }

        let scroll = &ui.spacing().scroll;
        let x_max = outer_rect.right() - scroll.bar_outer_margin;
        let x_min = x_max - scroll.bar_width - scroll.bar_inner_margin;

        let offset = output.state.offset.y;
        let max_offset = content_height - height;
        let handle_len = (height / content_height * height)
            .max(scroll.handle_min_length)
            .min(height);
        let fraction = (offset / max_offset).clamp(0.0, 1.0);
        let handle_top = viewport.top() + fraction * (height - handle_len);
        let handle_bottom = handle_top + handle_len;

        let above = egui::Rect::from_min_max(
            egui::pos2(x_min, viewport.top()),
            egui::pos2(x_max, handle_top),
        );
        let below = egui::Rect::from_min_max(
            egui::pos2(x_min, handle_bottom),
            egui::pos2(x_max, viewport.bottom()),
        );

        let pressed = ui.input(|i| i.pointer.primary_pressed());
        for (rect, direction, salt) in [(above, -1_i8, "page_up"), (below, 1_i8, "page_down")] {
            if rect.height() <= 0.0 {
                continue;
            }
            let response = ui.interact(rect, output.id.with(salt), egui::Sense::click_and_drag());
            if pressed && response.is_pointer_button_down_on() {
                let target = offset + f32::from(direction) * height;
                self.pending = Some(Self::snap_to_row(row_tops, target, max_offset, direction));
                ui.ctx().request_repaint();
            }
        }

        // スクロール操作が止まっていて、上端が行の途中なら行頭に揃える
        if self.pending.is_none() && offset < max_offset - 0.5 {
            let idle = ui.input(|i| {
                !i.pointer.primary_down()
                    && i.smooth_scroll_delta == egui::Vec2::ZERO
                    && i.raw_scroll_delta == egui::Vec2::ZERO
            });
            if idle {
                let snapped = Self::snap_to_row(row_tops, offset, max_offset, 0);
                if (snapped - offset).abs() > 0.5 {
                    self.pending = Some(snapped);
                    ui.ctx().request_repaint();
                }
            }
        }
    }
}

struct TranslatorApp {
    input_text: String,
    output_text: String,
    is_polite: bool,
    source_language: TranslationLanguage,
    target_language: TranslationLanguage,
    models: Vec<PathBuf>,
    selected_model: Option<usize>,
    status: String,
    is_busy: bool,
    is_translating: bool,
    tx_req: Sender<WorkerRequest>,
    rx_res: Receiver<WorkerResponse>,
    model_loaded: bool,
    cancel_translation: Arc<AtomicBool>,
    always_on_top: bool,
    clipboard_monitoring: bool,
    clipboard: Option<Clipboard>,
    last_clipboard_text: Option<String>,
    ignored_clipboard_text: Option<String>,
    pending_clipboard_translation: bool,
    translation_started_at: Option<Instant>,
    generated_tokens: u64,
    processed_chars: usize,
    total_chars: usize,
    source_scroll_chars: usize,
    source_scroll_pending: bool,
    input_page_scroll: PageScrollState,
    output_page_scroll: PageScrollState,
    settings: AppSettings,
    settings_path: Option<PathBuf>,
    settings_error: Option<String>,
    settings_dirty_since: Option<Instant>,
}

impl TranslatorApp {
    fn new(
        settings: AppSettings,
        settings_path: Option<PathBuf>,
        settings_error: Option<String>,
    ) -> Self {
        let (models, discovery_error) = match discover_models() {
            Ok(models) => (models, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
        let selected_model = settings
            .model
            .as_deref()
            .and_then(|saved_model| {
                models.iter().position(|path| {
                    path.file_name().and_then(|name| name.to_str()) == Some(saved_model)
                })
            })
            .or_else(|| {
                models.iter().position(|path| {
                    path.file_name().and_then(|name| name.to_str())
                        == Some("plamo-3-translate-0.8b-Q4_K_M.gguf")
                })
            })
            .or_else(|| (!models.is_empty()).then_some(0));
        let source_language = if settings.source_language == AUTO_LANGUAGE.code {
            AUTO_LANGUAGE
        } else {
            language_from_code(&settings.source_language).unwrap_or(AUTO_LANGUAGE)
        };
        let target_language = language_from_code(&settings.target_language).unwrap_or(LANGUAGES[0]);
        let (tx_req, rx_req) = mpsc::channel::<WorkerRequest>();
        let (tx_res, rx_res) = mpsc::channel::<WorkerResponse>();
        let cancel_translation = Arc::new(AtomicBool::new(false));
        let worker_cancel_translation = Arc::clone(&cancel_translation);

        // 推論用のバックグラウンドスレッドを起動
        thread::spawn(move || {
            let backend = match LlamaBackend::init() {
                Ok(b) => b,
                Err(e) => {
                    let _ = tx_res.send(WorkerResponse::Error(format!("Backend初期化失敗: {e}")));
                    return;
                }
            };

            let model_params = LlamaModelParams::default();
            let mut model = None;
            let mut context: Option<LlamaContext<'static>> = None;
            while let Ok(request) = rx_req.recv() {
                match request {
                    WorkerRequest::LoadModel(model_path) => {
                        context = None;
                        model = None;
                        match LlamaModel::load_from_file(&backend, &model_path, &model_params) {
                            Ok(loaded_model) => {
                                model = Some(loaded_model);
                                let ctx_params = LlamaContextParams::default()
                                    .with_n_ctx(NonZeroU32::new(8192))
                                    .with_n_threads(4);
                                let context_result = model
                                    .as_ref()
                                    .expect("loaded model must exist")
                                    .new_context(&backend, ctx_params);
                                match context_result {
                                    Ok(loaded_context) => {
                                        // This context is dropped before the model is dropped or replaced.
                                        let loaded_context = unsafe {
                                            std::mem::transmute::<
                                                LlamaContext<'_>,
                                                LlamaContext<'static>,
                                            >(
                                                loaded_context
                                            )
                                        };
                                        context = Some(loaded_context);
                                        let _ =
                                            tx_res.send(WorkerResponse::ModelLoaded(model_path));
                                    }
                                    Err(error) => {
                                        let _ = tx_res.send(WorkerResponse::ModelLoadError(
                                            model_path,
                                            format!("Context作成失敗: {error}"),
                                        ));
                                    }
                                };
                            }
                            Err(e) => {
                                let _ = tx_res.send(WorkerResponse::ModelLoadError(
                                    model_path,
                                    e.to_string(),
                                ));
                            }
                        }
                    }
                    WorkerRequest::Translate {
                        text,
                        is_polite,
                        target_language,
                    } => {
                        let (Some(model), Some(context)) = (model.as_ref(), context.as_mut())
                        else {
                            let _ = tx_res.send(WorkerResponse::Error(
                                "翻訳モデルが読み込まれていません".to_owned(),
                            ));
                            continue;
                        };
                        match run_translation(
                            model,
                            context,
                            &text,
                            is_polite,
                            target_language,
                            &tx_res,
                            &worker_cancel_translation,
                        ) {
                            Ok(Some(result)) => {
                                let _ = tx_res.send(WorkerResponse::Translated(result));
                            }
                            Ok(None) => {
                                let _ = tx_res.send(WorkerResponse::TranslationCancelled);
                            }
                            Err(e) => {
                                let _ =
                                    tx_res.send(WorkerResponse::Error(format!("推論エラー: {e}")));
                            }
                        }
                    }
                }
            }
        });

        let (status, is_busy) = if let Some(index) = selected_model {
            let _ = tx_req.send(WorkerRequest::LoadModel(models[index].clone()));
            ("モデルを読み込み中...".to_owned(), true)
        } else if let Some(error) = discovery_error {
            (format!("モデル一覧の取得に失敗しました: {error}"), false)
        } else {
            ("modelsフォルダーにGGUFモデルがありません".to_owned(), false)
        };
        let status = settings_error
            .as_ref()
            .map(|error| format!("{status} / {error}"))
            .unwrap_or(status);

        Self {
            input_text: String::new(),
            output_text: String::new(),
            is_polite: settings.is_polite,
            source_language,
            target_language,
            models,
            selected_model,
            status,
            is_busy,
            is_translating: false,
            tx_req,
            rx_res,
            model_loaded: false,
            cancel_translation,
            always_on_top: settings.always_on_top,
            clipboard_monitoring: false,
            clipboard: None,
            last_clipboard_text: None,
            ignored_clipboard_text: None,
            pending_clipboard_translation: false,
            translation_started_at: None,
            generated_tokens: 0,
            processed_chars: 0,
            total_chars: 0,
            source_scroll_chars: 0,
            source_scroll_pending: false,
            input_page_scroll: PageScrollState::default(),
            output_page_scroll: PageScrollState::default(),
            settings,
            settings_path,
            settings_error,
            settings_dirty_since: None,
        }
    }

    fn persist_settings(&self) -> Result<()> {
        let path = self
            .settings_path
            .as_ref()
            .context("設定保存先を特定できません")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("設定フォルダーを作成できません: {}", parent.display()))?;
        }
        let contents =
            serde_json::to_string_pretty(&self.settings).context("設定をJSONに変換できません")?;
        std::fs::write(path, contents)
            .with_context(|| format!("設定ファイルを書き込めません: {}", path.display()))
    }

    fn update_settings(&mut self, ctx: &egui::Context) {
        let mut settings = self.settings.clone();
        settings.model = self
            .selected_model
            .and_then(|index| self.models.get(index))
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned());
        settings.source_language = self.source_language.code.to_owned();
        settings.target_language = self.target_language.code.to_owned();
        settings.is_polite = self.is_polite;
        settings.always_on_top = self.always_on_top;
        if let Some(size) = ctx.input(|input| input.viewport().inner_rect.map(|rect| rect.size())) {
            if size.x.is_finite() && size.y.is_finite() && size.x >= 100.0 && size.y >= 100.0 {
                settings.window_width = size.x;
                settings.window_height = size.y;
            }
        }
        if let Some(position) = ctx.input(|input| input.viewport().outer_rect.map(|rect| rect.min))
        {
            if position.x.is_finite() && position.y.is_finite() {
                settings.window_x = Some(position.x);
                settings.window_y = Some(position.y);
            }
        }

        if settings != self.settings {
            self.settings = settings;
            self.settings_dirty_since = Some(Instant::now());
        }

        if self
            .settings_dirty_since
            .map(|dirty_since| dirty_since.elapsed() >= Duration::from_millis(750))
            .unwrap_or(false)
        {
            match self.persist_settings() {
                Ok(()) => {
                    self.settings_dirty_since = None;
                    self.settings_error = None;
                }
                Err(error) => {
                    let message = format!("設定を保存できません: {error:#}");
                    self.status = message.clone();
                    self.settings_error = Some(message);
                    self.settings_dirty_since = Some(Instant::now());
                }
            }
        }
    }

    fn load_dropped_files(&mut self, files: &[egui::DroppedFile]) {
        if files.len() != 1 {
            self.status = "ファイルは1つずつドロップしてください".to_owned();
            return;
        }
        let Some(path) = files[0].path.as_deref() else {
            self.status = "ドロップしたファイルのパスを取得できません".to_owned();
            return;
        };

        match read_text_file(path) {
            Ok(text) => {
                self.input_text = text;
                self.output_text.clear();
                self.pending_clipboard_translation = false;
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                self.status = format!("原文をファイルから読み込みました: {name}");
            }
            Err(error) => {
                self.status = format!("ファイルを原文として読み込めません: {error:#}");
            }
        }
    }

    fn set_clipboard_monitoring(&mut self, enabled: bool) {
        if !enabled {
            self.clipboard_monitoring = false;
            self.clipboard = None;
            self.last_clipboard_text = None;
            self.ignored_clipboard_text = None;
            self.pending_clipboard_translation = false;
            return;
        }

        self.clipboard_monitoring = false;
        self.ignored_clipboard_text = None;
        let mut clipboard = match Clipboard::new() {
            Ok(clipboard) => clipboard,
            Err(error) => {
                self.status = format!("クリップボードを利用できません: {error}");
                return;
            }
        };
        match clipboard.get_text() {
            Ok(text) => {
                self.last_clipboard_text = Some(text);
                self.clipboard = Some(clipboard);
                self.clipboard_monitoring = true;
                self.status = "クリップボードを監視中".to_owned();
            }
            Err(error) => {
                self.status = format!("クリップボードを読み取れません: {error}");
            }
        }
    }

    fn poll_clipboard(&mut self) {
        if !self.clipboard_monitoring {
            return;
        }

        let result = self
            .clipboard
            .as_mut()
            .expect("clipboard must exist while monitoring")
            .get_text();
        match result {
            Ok(text) => {
                if self.ignored_clipboard_text.as_deref() == Some(text.as_str()) {
                    self.ignored_clipboard_text = None;
                    self.last_clipboard_text = Some(text);
                } else if self.last_clipboard_text.as_deref() != Some(text.as_str()) {
                    self.ignored_clipboard_text = None;
                    self.last_clipboard_text = Some(text.clone());
                    if !text.trim().is_empty() {
                        self.input_text = text;
                        self.pending_clipboard_translation = true;
                    }
                }
            }
            Err(error) => {
                self.set_clipboard_monitoring(false);
                self.status = format!("クリップボードを読み取れません: {error}");
            }
        }
    }

    fn start_translation(&mut self) {
        if self.is_busy || !self.model_loaded || self.input_text.trim().is_empty() {
            return;
        }

        self.is_busy = true;
        self.is_translating = true;
        self.cancel_translation.store(false, Ordering::SeqCst);
        self.output_text.clear();
        self.translation_started_at = Some(Instant::now());
        self.generated_tokens = 0;
        self.processed_chars = 0;
        self.total_chars = self.input_text.chars().count();
        self.source_scroll_chars = 0;
        self.source_scroll_pending = true;
        self.status = "翻訳中...".to_owned();
        if self
            .tx_req
            .send(WorkerRequest::Translate {
                text: self.input_text.clone(),
                is_polite: self.is_polite,
                target_language: self.target_language,
            })
            .is_err()
        {
            self.is_busy = false;
            self.is_translating = false;
            self.translation_started_at = None;
            self.status = "推論スレッドとの通信に失敗しました".to_owned();
        }
    }

    fn stop_translation(&mut self) {
        if !self.is_translating {
            return;
        }

        self.cancel_translation.store(true, Ordering::SeqCst);
        self.is_busy = true;
        self.is_translating = false;
        self.status = "翻訳を停止しました".to_owned();
    }

    fn select_model(&mut self, index: usize) {
        if self.is_busy || self.selected_model == Some(index) {
            return;
        }

        self.selected_model = Some(index);
        self.is_busy = true;
        self.model_loaded = false;
        self.status = "モデルを読み込み中...".to_owned();
        if self
            .tx_req
            .send(WorkerRequest::LoadModel(self.models[index].clone()))
            .is_err()
        {
            self.is_busy = false;
            self.status = "推論スレッドとの通信に失敗しました".to_owned();
        }
    }
}

impl Drop for TranslatorApp {
    fn drop(&mut self) {
        if let Err(error) = self.persist_settings() {
            eprintln!("設定を保存できません: {error:#}");
        }
    }
}

impl eframe::App for TranslatorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let ime_commit_enter = ctx.input(|input| {
            let has_ime_commit = input
                .events
                .iter()
                .any(|event| matches!(event, egui::Event::Ime(egui::ImeEvent::Commit(_))));
            let has_plain_enter = input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Enter,
                        pressed: true,
                        modifiers,
                        ..
                    } if modifiers.is_none()
                )
            });
            has_ime_commit && has_plain_enter
        });
        if ime_commit_enter {
            ctx.input_mut(|input| {
                input.consume_key(egui::Modifiers::NONE, egui::Key::Enter);
            });
        }

        let ctrl_enter =
            ctx.input_mut(|input| input.consume_key(egui::Modifiers::CTRL, egui::Key::Enter));
        if ctrl_enter {
            self.start_translation();
        }

        // ワーカースレッドからの応答を確認
        while let Ok(res) = self.rx_res.try_recv() {
            match res {
                WorkerResponse::ModelLoaded(path) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.model_loaded = true;
                    self.status = format!("準備完了: {}", model_display_name(&path));
                    if let Some(error) = &self.settings_error {
                        self.status.push_str(&format!(" / {error}"));
                    }
                }
                WorkerResponse::ModelLoadError(path, err) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.model_loaded = false;
                    self.status = format!("モデル読込失敗 ({}): {err}", model_display_name(&path));
                }
                WorkerResponse::TranslationChunk {
                    text,
                    generated_tokens,
                } => {
                    if self.is_translating {
                        self.output_text.push_str(&text);
                        self.generated_tokens += generated_tokens;
                    }
                }
                WorkerResponse::TranslationChunkStarted(source_chars) => {
                    if self.is_translating {
                        self.source_scroll_chars = source_chars.min(self.total_chars);
                        self.source_scroll_pending = true;
                    }
                }
                WorkerResponse::TranslationProgress(processed_chars) => {
                    if self.is_translating {
                        self.processed_chars = processed_chars.min(self.total_chars);
                    }
                }
                WorkerResponse::Translated(text) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.output_text = text;
                    self.processed_chars = self.total_chars;
                    self.status = "翻訳完了".to_owned();
                }
                WorkerResponse::TranslationCancelled => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.status = "翻訳を停止しました".to_owned();
                }
                WorkerResponse::Error(err) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.status = err;
                }
            }
        }

        let dropped_files = ctx.input(|input| input.raw.dropped_files.clone());
        if !dropped_files.is_empty() {
            self.load_dropped_files(&dropped_files);
        }

        egui::TopBottomPanel::bottom("status_panel")
            .exact_height(28.0)
            .show_separator_line(false)
            .show(ctx, |ui| {
                let status = if self.is_translating {
                    let elapsed_seconds = self
                        .translation_started_at
                        .map(|started_at| started_at.elapsed().as_secs_f64())
                        .unwrap_or_default()
                        .max(0.001);
                    format!(
                        "翻訳中... 生成速度: {:.1} tok/s 文字数: {}文字/{}文字",
                        self.generated_tokens as f64 / elapsed_seconds,
                        self.processed_chars,
                        self.total_chars
                    )
                } else {
                    self.status.clone()
                };
                ui.horizontal(|ui| {
                    ui.label(format!("ステータス: {status}"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let selected_text = self
                            .selected_model
                            .and_then(|index| self.models.get(index))
                            .map(|path| model_display_name(path))
                            .unwrap_or_else(|| "モデルがありません".to_owned());
                        let mut selected_model = self.selected_model;
                        ui.add_enabled_ui(!self.is_busy, |ui| {
                            egui::ComboBox::from_id_salt("model_selector")
                                .selected_text(selected_text)
                                .show_ui(ui, |ui| {
                                    for (index, path) in self.models.iter().enumerate() {
                                        let name = model_display_name(path);
                                        ui.selectable_value(&mut selected_model, Some(index), name);
                                    }
                                });
                        });
                        ui.label("翻訳モデル:");
                        if let Some(index) = selected_model {
                            self.select_model(index);
                        }
                    });
                });
            });

        egui::TopBottomPanel::bottom("action_panel")
            .exact_height(44.0)
            .show_separator_line(false)
            .show(ctx, |ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.is_translating {
                        if ui
                            .add_enabled(self.is_translating, egui::Button::new("  停止  "))
                            .clicked()
                        {
                            self.stop_translation();
                        }
                    } else {
                        let translate_btn = ui.add_enabled(
                            !self.is_busy && self.model_loaded,
                            egui::Button::new("  翻訳する  "),
                        );
                        if translate_btn.clicked() {
                            self.start_translation();
                        }
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            // 翻訳オプション
            ui.horizontal(|ui| {
                ui.label("入力:");
                ui.add_enabled_ui(!self.is_busy, |ui| {
                    egui::ComboBox::from_id_salt("source_language")
                        .selected_text(self.source_language.name)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.source_language,
                                AUTO_LANGUAGE,
                                AUTO_LANGUAGE.name,
                            );
                            for language in LANGUAGES {
                                ui.selectable_value(
                                    &mut self.source_language,
                                    *language,
                                    language.name,
                                );
                            }
                        });
                });

                if ui
                    .add_enabled(!self.is_busy, egui::Button::new("⇄"))
                    .clicked()
                {
                    let old_source = if self.source_language == AUTO_LANGUAGE {
                        detect_language(&self.input_text)
                    } else {
                        self.source_language
                    };
                    std::mem::swap(&mut self.input_text, &mut self.output_text);
                    self.source_language = self.target_language;
                    self.target_language = old_source;
                    self.status = "原文と訳文を入れ替えました".to_owned();
                }

                ui.label("出力:");
                ui.add_enabled_ui(!self.is_busy, |ui| {
                    egui::ComboBox::from_id_salt("target_language")
                        .selected_text(self.target_language.name)
                        .show_ui(ui, |ui| {
                            for language in LANGUAGES {
                                ui.selectable_value(
                                    &mut self.target_language,
                                    *language,
                                    language.name,
                                );
                            }
                        });
                });

                if self.target_language.code == "ja" {
                    ui.label("文体:");
                    ui.radio_value(&mut self.is_polite, true, "敬体");
                    ui.radio_value(&mut self.is_polite, false, "常体");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let response =
                        ui.checkbox(&mut self.clipboard_monitoring, "クリップボード監視");
                    if response.changed() {
                        self.set_clipboard_monitoring(self.clipboard_monitoring);
                    }
                    let response = ui.checkbox(&mut self.always_on_top, "前面表示");
                    if response.changed() {
                        let level = if self.always_on_top {
                            egui::WindowLevel::AlwaysOnTop
                        } else {
                            egui::WindowLevel::Normal
                        };
                        ui.ctx()
                            .send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
                    }
                });
            });

            ui.add_space(8.0);

            // 入力・出力エリア（左右2分割）
            ui.columns(2, |columns| {
                let input_label = format!("{} (原文):", self.source_language.name);
                let output_label = format!("{} (訳文):", self.target_language.name);
                let hint = "原文を入力...（アプリウィンドウにテキストファイルをドロップ可）";

                columns[0].horizontal(|ui| {
                    ui.label(input_label);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(!self.is_busy, egui::Button::new("クリア"))
                            .clicked()
                        {
                            self.input_text.clear();
                            self.output_text.clear();
                            self.status = "入力と訳文をクリアしました".to_owned();
                        }
                    });
                });
                let mut input_focused = false;
                let source_scroll_chars = self.source_scroll_chars;
                let source_scroll_pending = self.source_scroll_pending;
                // 枠の内側に余白を取り、その中にScrollAreaを配置する
                let input_frame = egui::Frame::NONE
                    .inner_margin(egui::Margin::same(FRAME_MARGIN))
                    .show(&mut columns[0], |ui| {
                        let input_height = ui.available_height().max(120.0);
                        let input_outer_rect = ui.available_rect_before_wrap();
                        let input_page_target = self.input_page_scroll.begin();
                        let mut input_scroll_area = egui::ScrollArea::vertical()
                            .id_salt("input_scroll")
                            .auto_shrink([false, false]);
                        if source_scroll_pending && self.is_translating {
                            let source_code = if self.source_language == AUTO_LANGUAGE {
                                detect_language(&self.input_text).code
                            } else {
                                self.source_language.code
                            };
                            let prefix_byte =
                                char_boundary_at(&self.input_text, source_scroll_chars);
                            let prefix = self.input_text[..prefix_byte].to_owned();
                            let galley = ui.painter().layout(
                                prefix,
                                egui::FontId::new(14.0, translation_font_family(source_code)),
                                egui::Color32::WHITE,
                                ui.available_width(),
                            );
                            let desired_offset = (galley.size().y - input_height * 0.25).max(0.0);
                            input_scroll_area =
                                input_scroll_area.vertical_scroll_offset(desired_offset);
                        }
                        if let Some(target) = input_page_target {
                            input_scroll_area = input_scroll_area.vertical_scroll_offset(target);
                        }
                        let mut input_row_tops: Vec<f32> = Vec::new();
                        let input_output = input_scroll_area.show(ui, |ui| {
                            let content_top = ui.max_rect().top();
                            let source_code = if self.source_language == AUTO_LANGUAGE {
                                detect_language(&self.input_text).code
                            } else {
                                self.source_language.code
                            };
                            ui.scope(|ui| {
                                ui.style_mut().override_font_id = Some(egui::FontId::new(
                                    14.0,
                                    translation_font_family(source_code),
                                ));
                                let edit = egui::TextEdit::multiline(&mut self.input_text)
                                    .hint_text(hint)
                                    .frame(false)
                                    .desired_width(f32::INFINITY)
                                    .min_size(egui::vec2(ui.available_width(), input_height))
                                    .show(ui);
                                input_focused = edit.response.has_focus();
                                input_row_tops = edit
                                    .galley
                                    .rows
                                    .iter()
                                    .map(|row| edit.galley_pos.y + row.rect.top() - content_top)
                                    .collect();
                            });
                        });
                        self.input_page_scroll.end(
                            ui,
                            input_outer_rect,
                            &input_output,
                            &input_row_tops,
                        );
                    });
                if source_scroll_pending {
                    self.source_scroll_pending = false;
                }
                let input_stroke_color = if input_focused {
                    egui::Color32::WHITE
                } else {
                    egui::Color32::from_gray(150)
                };
                columns[0].painter().rect_stroke(
                    input_frame.response.rect,
                    0.0,
                    egui::Stroke::new(1.0_f32, input_stroke_color),
                    egui::StrokeKind::Inside,
                );

                columns[1].horizontal(|ui| {
                    ui.label(output_label);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("コピー").clicked() && !self.output_text.is_empty() {
                            ui.ctx().copy_text(self.output_text.clone());
                            self.status = "クリップボードにコピーしました".to_owned();
                        }
                    });
                });
                let mut output_focused = false;
                let output_frame = egui::Frame::NONE
                    .inner_margin(egui::Margin::same(FRAME_MARGIN))
                    .show(&mut columns[1], |ui| {
                        let output_height = ui.available_height().max(120.0);
                        let output_outer_rect = ui.available_rect_before_wrap();
                        let output_page_target = self.output_page_scroll.begin();
                        let mut output_scroll_area = egui::ScrollArea::vertical()
                            .id_salt("output_scroll")
                            .auto_shrink([false, false])
                            .stick_to_bottom(self.is_translating && output_page_target.is_none());
                        if let Some(target) = output_page_target {
                            output_scroll_area = output_scroll_area.vertical_scroll_offset(target);
                        }
                        let mut output_row_tops: Vec<f32> = Vec::new();
                        let output_scroll_output = output_scroll_area.show(ui, |ui| {
                            let content_top = ui.max_rect().top();
                            let mut output_text = self.output_text.as_str();
                            ui.scope(|ui| {
                                ui.style_mut().override_font_id = Some(egui::FontId::new(
                                    14.0,
                                    translation_font_family(self.target_language.code),
                                ));
                                let edit = egui::TextEdit::multiline(&mut output_text)
                                    .frame(false)
                                    .desired_width(f32::INFINITY)
                                    .min_size(egui::vec2(ui.available_width(), output_height))
                                    .show(ui);
                                output_focused = edit.response.has_focus();
                                output_row_tops = edit
                                    .galley
                                    .rows
                                    .iter()
                                    .map(|row| edit.galley_pos.y + row.rect.top() - content_top)
                                    .collect();
                            });
                        });
                        self.output_page_scroll.end(
                            ui,
                            output_outer_rect,
                            &output_scroll_output,
                            &output_row_tops,
                        );
                    });
                let output_stroke_color = if output_focused {
                    egui::Color32::WHITE
                } else {
                    egui::Color32::from_gray(150)
                };
                columns[1].painter().rect_stroke(
                    output_frame.response.rect,
                    0.0,
                    egui::Stroke::new(1.0_f32, output_stroke_color),
                    egui::StrokeKind::Inside,
                );
            });
        });

        let copied_text = ctx.output(|output| {
            output
                .commands
                .iter()
                .rev()
                .find_map(|command| match command {
                    egui::OutputCommand::CopyText(text) => Some(text.clone()),
                    _ => None,
                })
        });
        if let Some(text) = copied_text {
            self.ignored_clipboard_text = Some(text);
        }

        self.poll_clipboard();
        if self.pending_clipboard_translation && !self.is_busy && self.model_loaded {
            self.pending_clipboard_translation = false;
            self.start_translation();
        }
        self.update_settings(ctx);

        // 処理中はUIを継続的に再描画して結果を即座に反映
        if self.is_busy {
            ctx.request_repaint();
        } else if let Some(dirty_since) = self.settings_dirty_since {
            let remaining = Duration::from_millis(750).saturating_sub(dirty_since.elapsed());
            ctx.request_repaint_after(remaining);
        } else if self.clipboard_monitoring {
            ctx.request_repaint_after(std::time::Duration::from_millis(300));
        }
    }
}

fn translation_font_family(language_code: &str) -> egui::FontFamily {
    let family_name = match language_code {
        "ja" => "language-ja",
        "zh-hans" | "zh-hant" => "language-zh",
        "ko" => "language-ko",
        "ar" | "fa" | "he" | "ur" => "language-arabic",
        "hi" | "gu" | "pa" | "bn" | "mr" | "ne" | "si" | "ta" | "te" | "ml" => "language-indic",
        "th" => "language-thai",
        "ru" | "be" | "bg" | "sr" | "hr" | "sl" | "sk" | "pl" => "language-cyrillic",
        _ => "language-default",
    };
    egui::FontFamily::Name(family_name.into())
}

fn detect_language(text: &str) -> TranslationLanguage {
    let code = match whatlang::detect(text).map(|info| info.lang()) {
        Some(whatlang::Lang::Jpn) => "ja",
        Some(whatlang::Lang::Eng) => "en",
        Some(whatlang::Lang::Cmn) => "zh-hans",
        Some(whatlang::Lang::Kor) => "ko",
        Some(whatlang::Lang::Ara) => "ar",
        Some(whatlang::Lang::Aze) => "az",
        Some(whatlang::Lang::Bel) => "be",
        Some(whatlang::Lang::Bul) => "bg",
        Some(whatlang::Lang::Ben) => "bn",
        Some(whatlang::Lang::Cat) => "ca",
        Some(whatlang::Lang::Deu) => "de",
        Some(whatlang::Lang::Spa) => "es",
        Some(whatlang::Lang::Est) => "et",
        Some(whatlang::Lang::Pes) => "fa",
        Some(whatlang::Lang::Fra) => "fr",
        Some(whatlang::Lang::Guj) => "gu",
        Some(whatlang::Lang::Heb) => "he",
        Some(whatlang::Lang::Hin) => "hi",
        Some(whatlang::Lang::Hrv) => "hr",
        Some(whatlang::Lang::Hun) => "hu",
        Some(whatlang::Lang::Hye) => "hy",
        Some(whatlang::Lang::Ind) => "id",
        Some(whatlang::Lang::Ita) => "it",
        Some(whatlang::Lang::Jav) => "jv",
        Some(whatlang::Lang::Kat) => "ka",
        Some(whatlang::Lang::Khm) => "km",
        Some(whatlang::Lang::Lit) => "lt",
        Some(whatlang::Lang::Lav) => "lv",
        Some(whatlang::Lang::Mal) => "ml",
        Some(whatlang::Lang::Mar) => "mr",
        Some(whatlang::Lang::Mya) => "my",
        Some(whatlang::Lang::Nep) => "ne",
        Some(whatlang::Lang::Nld) => "nl",
        Some(whatlang::Lang::Pan) => "pa",
        Some(whatlang::Lang::Pol) => "pl",
        Some(whatlang::Lang::Rus) => "ru",
        Some(whatlang::Lang::Sin) => "si",
        Some(whatlang::Lang::Slk) => "sk",
        Some(whatlang::Lang::Slv) => "sl",
        Some(whatlang::Lang::Srp) => "sr",
        Some(whatlang::Lang::Tam) => "ta",
        Some(whatlang::Lang::Tel) => "te",
        Some(whatlang::Lang::Tha) => "th",
        Some(whatlang::Lang::Tgl) => "tl",
        Some(whatlang::Lang::Urd) => "ur",
        Some(whatlang::Lang::Uzb) => "uz",
        Some(whatlang::Lang::Vie) => "vi",
        _ => "en",
    };
    find_language(code)
}

fn find_language(code: &'static str) -> TranslationLanguage {
    LANGUAGES
        .iter()
        .find(|language| language.code == code)
        .copied()
        .unwrap_or(LANGUAGES[1])
}

fn language_from_code(code: &str) -> Option<TranslationLanguage> {
    LANGUAGES
        .iter()
        .find(|language| language.code == code)
        .copied()
}

const MAX_TEXT_FILE_SIZE: u64 = 10 * 1024 * 1024;

fn read_text_file(path: &Path) -> Result<String> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("ファイル情報を取得できません: {}", path.display()))?;
    anyhow::ensure!(metadata.is_file(), "通常のファイルではありません");
    anyhow::ensure!(
        metadata.len() <= MAX_TEXT_FILE_SIZE,
        "ファイルサイズが10 MiBを超えています"
    );
    let bytes = std::fs::read(path)
        .with_context(|| format!("ファイルを読み込めません: {}", path.display()))?;
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_TEXT_FILE_SIZE,
        "ファイルサイズが10 MiBを超えています"
    );
    decode_text_bytes(&bytes)
}

fn decode_text_bytes(bytes: &[u8]) -> Result<String> {
    let text = if let Some(content) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8(content.to_vec()).context("UTF-8として読み取れません")?
    } else if bytes.starts_with(&[0x00, 0x00, 0xFE, 0xFF]) {
        decode_utf32(&bytes[4..], false)?
    } else if bytes.starts_with(&[0xFF, 0xFE, 0x00, 0x00]) {
        decode_utf32(&bytes[4..], true)?
    } else if bytes.starts_with(&[0xFF, 0xFE]) {
        decode_utf16(&bytes[2..], true)?
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        decode_utf16(&bytes[2..], false)?
    } else if let Ok(text) = std::str::from_utf8(bytes) {
        text.to_owned()
    } else {
        let mut detector = chardetng::EncodingDetector::new();
        detector.feed(bytes, true);
        let encoding = detector.guess(None, true);
        let (text, had_errors) = encoding.decode_without_bom_handling(bytes);
        anyhow::ensure!(
            !had_errors,
            "文字コードを判別できません（推定: {}）",
            encoding.name()
        );
        text.into_owned()
    };

    anyhow::ensure!(
        !text
            .chars()
            .any(|ch| ch == '\0' || (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))),
        "テキストではない制御文字が含まれています"
    );
    Ok(text)
}

fn decode_utf16(bytes: &[u8], little_endian: bool) -> Result<String> {
    anyhow::ensure!(bytes.len() % 2 == 0, "UTF-16データの長さが不正です");
    let code_units = bytes
        .chunks_exact(2)
        .map(|pair| {
            let pair = [pair[0], pair[1]];
            if little_endian {
                u16::from_le_bytes(pair)
            } else {
                u16::from_be_bytes(pair)
            }
        })
        .collect::<Vec<_>>();
    String::from_utf16(&code_units).context("UTF-16として読み取れません")
}

fn decode_utf32(bytes: &[u8], little_endian: bool) -> Result<String> {
    anyhow::ensure!(bytes.len() % 4 == 0, "UTF-32データの長さが不正です");
    let mut text = String::new();
    for chunk in bytes.chunks_exact(4) {
        let chunk = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let codepoint = if little_endian {
            u32::from_le_bytes(chunk)
        } else {
            u32::from_be_bytes(chunk)
        };
        let character =
            char::from_u32(codepoint).context("UTF-32として読み取れない文字が含まれています")?;
        text.push(character);
    }
    Ok(text)
}

fn discover_models() -> Result<Vec<PathBuf>> {
    let models_dir = Path::new("models");
    let entries = std::fs::read_dir(models_dir)
        .with_context(|| format!("モデルフォルダーを読み込めません: {}", models_dir.display()))?
        .collect::<std::io::Result<Vec<_>>>()
        .context("モデルフォルダー内の項目を読み込めません")?;
    let mut models = Vec::new();
    for entry in entries {
        if entry
            .file_type()
            .context("モデルファイルの種類を確認できません")?
            .is_file()
        {
            let path = entry.path();
            if model_parts(&path).is_some() {
                models.push(path);
            }
        }
    }
    models.sort();
    Ok(models)
}

fn model_parts(path: &Path) -> Option<(&str, &str)> {
    let file_name = path.file_name()?.to_str()?;
    let stem = file_name.get(..file_name.len().checked_sub(5)?)?;
    if !file_name[file_name.len().checked_sub(5)?..].eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let rest = stem.strip_prefix("plamo-3-translate-")?;
    let (size, quantization) = rest.split_once('-')?;
    let numeric_size = &size[..size.len().checked_sub(1)?];
    if !size.ends_with('b')
        || numeric_size.is_empty()
        || !numeric_size
            .chars()
            .all(|character| character.is_ascii_digit() || character == '.')
        || numeric_size.parse::<f32>().is_err()
        || quantization.is_empty()
    {
        return None;
    }
    Some((size, quantization))
}

fn model_display_name(path: &Path) -> String {
    model_parts(path)
        .map(|(size, quantization)| format!("{size}:{quantization}"))
        .unwrap_or_else(|| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
}

// PFML3プロンプトによる翻訳実行処理
fn run_translation(
    model: &LlamaModel,
    context: &mut LlamaContext<'_>,
    text: &str,
    is_polite: bool,
    target_language: TranslationLanguage,
    tx_res: &Sender<WorkerResponse>,
    cancel_translation: &AtomicBool,
) -> Result<Option<String>> {
    let chunks = split_translation_text(text);
    if chunks.len() > 1 {
        let mut translated_chunks = Vec::with_capacity(chunks.len());
        let total_chars = text.chars().count();
        let mut processed_chars: usize = 0;
        let mut search_offset: usize = text.len().saturating_sub(text.trim_start().len());
        for chunk in chunks {
            if cancel_translation.load(Ordering::SeqCst) {
                return Ok(None);
            }

            let leading_chars = if let Some(relative_offset) = text[search_offset..].find(&chunk) {
                let chunk_byte_offset = search_offset + relative_offset;
                search_offset = chunk_byte_offset + chunk.len();
                text[..chunk_byte_offset].chars().count()
            } else {
                processed_chars
            };
            let leading_chars = leading_chars.min(total_chars);
            let _ = tx_res.send(WorkerResponse::TranslationChunkStarted(leading_chars));

            match run_translation_chunk(
                model,
                context,
                &chunk,
                is_polite,
                target_language,
                tx_res,
                cancel_translation,
            )? {
                Some(result) => {
                    translated_chunks.push(result);
                    processed_chars = processed_chars
                        .saturating_add(chunk.chars().count())
                        .min(total_chars);
                    let _ = tx_res.send(WorkerResponse::TranslationProgress(processed_chars));
                }
                None => return Ok(None),
            }
        }

        return Ok(Some(translated_chunks.join("\n")));
    }

    run_translation_chunk(
        model,
        context,
        text,
        is_polite,
        target_language,
        tx_res,
        cancel_translation,
    )
}

fn split_translation_text(text: &str) -> Vec<String> {
    const MAX_CHARS: usize = 3000;

    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }

    let char_count = text.chars().count();
    if char_count <= MAX_CHARS {
        return vec![text.to_owned()];
    }

    let mut chunks = Vec::new();
    let mut remaining = text;
    while remaining.chars().count() > MAX_CHARS {
        let max_pos = char_boundary_at(remaining, MAX_CHARS);
        let search_start = char_boundary_at(
            remaining,
            MAX_CHARS.saturating_sub(500).min(remaining.chars().count()),
        );
        let mut split_pos = max_pos;

        for (pos, ch) in remaining.char_indices() {
            if pos < search_start {
                continue;
            }
            if pos >= max_pos {
                break;
            }
            if matches!(ch, '\n' | '.' | '!' | '?' | '。' | '！' | '？') {
                split_pos = pos + ch.len_utf8();
            }
        }

        let (chunk, rest) = remaining.split_at(split_pos);
        let chunk = chunk.trim();
        if !chunk.is_empty() {
            chunks.push(chunk.to_owned());
        }
        remaining = rest.trim_start();
    }

    if !remaining.is_empty() {
        chunks.push(remaining.trim().to_owned());
    }
    chunks
}

fn char_boundary_at(text: &str, char_index: usize) -> usize {
    if char_index == 0 {
        return 0;
    }
    text.char_indices()
        .nth(char_index)
        .map(|(pos, _)| pos)
        .unwrap_or(text.len())
}

fn run_translation_chunk(
    model: &LlamaModel,
    context: &mut LlamaContext<'_>,
    text: &str,
    is_polite: bool,
    target_language: TranslationLanguage,
    tx_res: &Sender<WorkerResponse>,
    cancel_translation: &AtomicBool,
) -> Result<Option<String>> {
    const CONTEXT_SIZE: u32 = 8192;
    const BATCH_SIZE: usize = 8192;

    context.clear_kv_cache();

    let prompt = if target_language.code == "ja" {
        let form_tag = if is_polite { "polite" } else { "plain" };
        format!(
            "<|plamo:tag|>dataset<|plamo:msg|>translation\
             <|plamo:tag|>input<|plamo:msg|>{}\
             <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{}\
             <|plamo:key|>form<|plamo:val|>{}<|plamo:msg|>",
            text.trim(),
            target_language.code,
            form_tag
        )
    } else {
        format!(
            "<|plamo:tag|>dataset<|plamo:msg|>translation\
             <|plamo:tag|>input<|plamo:msg|>{}\
             <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{}<|plamo:msg|>",
            text.trim(),
            target_language.code
        )
    };

    let vocab = model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    if tokens.len().saturating_add(1024) >= CONTEXT_SIZE as usize {
        anyhow::bail!(
            "入力が長すぎます。入力と翻訳分を含めて約{}トークン未満にしてください",
            CONTEXT_SIZE
        );
    }
    let mut batch = LlamaBatch::new(BATCH_SIZE, 1);

    let last_index = tokens.len() - 1;
    for (i, token) in tokens.into_iter().enumerate() {
        batch.add(token, i as i32, &[0], i == last_index)?;
    }

    context.decode(&mut batch)?;
    if cancel_translation.load(Ordering::SeqCst) {
        return Ok(None);
    }

    let mut sampler = LlamaSampler::greedy(); // temperature=0 相当
    let mut output_bytes = Vec::new();
    let mut streamed_len = 0;
    let mut cur_pos = batch.n_tokens();

    for _ in 0..1024 {
        if cancel_translation.load(Ordering::SeqCst) {
            return Ok(None);
        }

        let token = sampler.sample(context, batch.n_tokens() - 1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        let piece = vocab.detokenize(&[token], true, true);
        output_bytes.extend_from_slice(&piece);

        let mut visible_chunk = String::new();
        let mut stop_after_current_token = false;
        if let Ok(current_str) = std::str::from_utf8(&output_bytes) {
            let visible = current_str.split("<|plamo:tag|>").next().unwrap_or("");
            if visible.len() > streamed_len {
                visible_chunk = visible[streamed_len..].to_owned();
                streamed_len = visible.len();
            }

            stop_after_current_token = current_str.contains("<|plamo:tag|>");
        }
        let _ = tx_res.send(WorkerResponse::TranslationChunk {
            text: visible_chunk,
            generated_tokens: 1,
        });
        if stop_after_current_token {
            break;
        }

        batch.clear();
        batch.add(token, cur_pos, &[0], true)?;
        cur_pos += 1;
        context.decode(&mut batch)?;
    }

    let decoded = String::from_utf8_lossy(&output_bytes);
    let result = decoded
        .split("<|plamo:tag|>")
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();

    if cancel_translation.load(Ordering::SeqCst) {
        Ok(None)
    } else {
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn loads_saved_preferences() {
        let unique_id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "plamo-translator-settings-{}-{unique_id}.json",
            std::process::id()
        ));
        let expected = AppSettings {
            model: Some("custom-model.gguf".to_owned()),
            source_language: "en".to_owned(),
            target_language: "ja".to_owned(),
            is_polite: false,
            always_on_top: true,
            window_width: 1024.0,
            window_height: 768.0,
            window_x: Some(-1800.0),
            window_y: Some(120.0),
        };
        std::fs::write(&path, serde_json::to_vec(&expected).unwrap()).unwrap();

        let (actual, error) = load_settings(Some(&path));
        std::fs::remove_file(path).unwrap();

        assert!(error.is_none(), "{error:?}");
        assert_eq!(actual, expected);
        assert_eq!(actual.window_size(), [1024.0, 768.0]);
        assert_eq!(actual.window_position(), Some([-1800.0, 120.0]));
    }

    #[test]
    fn missing_always_on_top_setting_defaults_to_disabled() {
        let settings: AppSettings = serde_json::from_str(r#"{"is_polite":false}"#).unwrap();

        assert!(!settings.always_on_top);
    }

    #[test]
    fn invalid_saved_window_size_uses_defaults() {
        let settings = AppSettings {
            window_width: f32::NAN,
            window_height: 0.0,
            ..AppSettings::default()
        };

        assert_eq!(settings.window_size(), [800.0, 520.0]);
    }

    #[test]
    fn invalid_saved_window_position_is_ignored() {
        let settings = AppSettings {
            window_x: Some(f32::NAN),
            window_y: Some(0.0),
            ..AppSettings::default()
        };

        assert_eq!(settings.window_position(), None);
    }

    #[test]
    fn detects_source_language_with_whatlang() {
        assert_eq!(detect_language("これは日本語の文章です。").code, "ja");
        assert_eq!(detect_language("This is an English sentence.").code, "en");
        assert_eq!(detect_language("这是一个中文句子。").code, "zh-hans");
        assert_eq!(detect_language("이것은 한국어 문장입니다.").code, "ko");
        assert_eq!(detect_language("Это русское предложение.").code, "ru");
        assert_eq!(detect_language("").code, "en");
    }

    #[test]
    fn detects_and_decodes_text_encodings() {
        assert_eq!(decode_text_bytes(b"\xEF\xBB\xBFhello").unwrap(), "hello");
        assert_eq!(
            decode_text_bytes(b"This text contains caf\xe9, encoded as Windows-1252.").unwrap(),
            "This text contains café, encoded as Windows-1252."
        );

        let japanese = "これは文字コードの自動判別を確認するための日本語テキストです。".repeat(4);
        let (shift_jis, _, had_errors) = encoding_rs::SHIFT_JIS.encode(&japanese);
        assert!(!had_errors);
        assert_eq!(decode_text_bytes(&shift_jis).unwrap(), japanese);

        let mut utf16_le = vec![0xFF, 0xFE];
        let mut utf16_be = vec![0xFE, 0xFF];
        for code_unit in "日本語".encode_utf16() {
            utf16_le.extend_from_slice(&code_unit.to_le_bytes());
            utf16_be.extend_from_slice(&code_unit.to_be_bytes());
        }
        assert_eq!(decode_text_bytes(&utf16_le).unwrap(), "日本語");
        assert_eq!(decode_text_bytes(&utf16_be).unwrap(), "日本語");

        let mut utf32_le = vec![0xFF, 0xFE, 0x00, 0x00];
        let mut utf32_be = vec![0x00, 0x00, 0xFE, 0xFF];
        for character in "日本語".chars() {
            utf32_le.extend_from_slice(&(character as u32).to_le_bytes());
            utf32_be.extend_from_slice(&(character as u32).to_be_bytes());
        }
        assert_eq!(decode_text_bytes(&utf32_le).unwrap(), "日本語");
        assert_eq!(decode_text_bytes(&utf32_be).unwrap(), "日本語");
    }

    #[test]
    fn rejects_binary_control_characters() {
        assert!(decode_text_bytes(b"hello\0world").is_err());
    }

    #[test]
    fn accepts_only_plamo_translation_model_names() {
        assert_eq!(
            model_display_name(Path::new("models/plamo-3-translate-0.8b-Q4_K_M.gguf")),
            "0.8b:Q4_K_M"
        );
        assert_eq!(
            model_display_name(Path::new("models/plamo-3-translate-3b-F16.gguf")),
            "3b:F16"
        );
        assert!(model_parts(Path::new("models/dummy.gguf")).is_none());
        assert!(model_parts(Path::new("models/plamo-3-chat-0.8b-Q4_K_M.gguf")).is_none());
        assert!(model_parts(Path::new("models/plamo-3-translate-large-Q4_K_M.gguf")).is_none());
    }
}
