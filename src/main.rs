#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // リリースビルド時に黒いコンソール窓を消す

use anyhow::{Context, Result};
use eframe::egui;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread;

// UIと推論スレッド間のメッセージ
#[derive(Clone, Copy, PartialEq, Eq)]
enum TranslationDirection {
    EnglishToJapanese,
    JapaneseToEnglish,
}

enum WorkerRequest {
    LoadModel(PathBuf),
    Translate {
        text: String,
        is_polite: bool,
        direction: TranslationDirection,
    },
}

enum WorkerResponse {
    ModelLoaded(PathBuf),
    ModelLoadError(PathBuf, String),
    TranslationChunk(String),
    Translated(String),
    TranslationCancelled,
    Error(String),
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([800.0, 520.0])
            .with_min_inner_size([560.0, 300.0])
            .with_title("PLaMo 3 Translate - CPU Local"),
        ..Default::default()
    };

    eframe::run_native(
        "PLaMo 3 Translate",
        options,
        Box::new(|cc| {
            setup_japanese_font(&cc.egui_ctx);
            Ok(Box::new(TranslatorApp::new()))
        }),
    )
}

// Windows標準の「メイリオ」を読み込んで日本語表示に対応
fn setup_japanese_font(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Ok(font_data) = std::fs::read("C:\\Windows\\Fonts\\meiryo.ttc") {
        fonts.font_data.insert(
            "meiryo".to_owned(),
            egui::FontData::from_owned(font_data).into(),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "meiryo".to_owned());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "meiryo".to_owned());
        ctx.set_fonts(fonts);
    }
}

struct TranslatorApp {
    input_text: String,
    output_text: String,
    is_polite: bool,
    direction: TranslationDirection,
    models: Vec<PathBuf>,
    selected_model: Option<usize>,
    status: String,
    is_busy: bool,
    is_translating: bool,
    tx_req: Sender<WorkerRequest>,
    rx_res: Receiver<WorkerResponse>,
    model_loaded: bool,
    cancel_translation: Arc<AtomicBool>,
}

impl TranslatorApp {
    fn new() -> Self {
        let (models, discovery_error) = match discover_models() {
            Ok(models) => (models, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
        let selected_model = models
            .iter()
            .position(|path| {
                path.file_name().and_then(|name| name.to_str())
                    == Some("plamo-3-translate-0.8b-Q4_K_M.gguf")
            })
            .or_else(|| (!models.is_empty()).then_some(0));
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
            while let Ok(request) = rx_req.recv() {
                match request {
                    WorkerRequest::LoadModel(model_path) => {
                        model = None;
                        match LlamaModel::load_from_file(&backend, &model_path, &model_params) {
                            Ok(loaded_model) => {
                                model = Some(loaded_model);
                                let _ = tx_res.send(WorkerResponse::ModelLoaded(model_path));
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
                        direction,
                    } => {
                        let Some(model) = model.as_ref() else {
                            let _ = tx_res.send(WorkerResponse::Error(
                                "翻訳モデルが読み込まれていません".to_owned(),
                            ));
                            continue;
                        };
                        match run_translation(
                            &backend,
                            model,
                            &text,
                            is_polite,
                            direction,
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

        Self {
            input_text: String::new(),
            output_text: String::new(),
            is_polite: true,
            direction: TranslationDirection::EnglishToJapanese,
            models,
            selected_model,
            status,
            is_busy,
            is_translating: false,
            tx_req,
            rx_res,
            model_loaded: false,
            cancel_translation,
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
        self.status = "翻訳中...".to_owned();
        if self
            .tx_req
            .send(WorkerRequest::Translate {
                text: self.input_text.clone(),
                is_polite: self.is_polite,
                direction: self.direction,
            })
            .is_err()
        {
            self.is_busy = false;
            self.is_translating = false;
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
                    self.status = format!(
                        "準備完了: {} (CPUモード)",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                WorkerResponse::ModelLoadError(path, err) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.model_loaded = false;
                    self.status = format!(
                        "モデル読込失敗 ({}): {err}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                WorkerResponse::TranslationChunk(chunk) => {
                    if self.is_translating {
                        self.output_text.push_str(&chunk);
                    }
                }
                WorkerResponse::Translated(text) => {
                    self.is_busy = false;
                    self.is_translating = false;
                    self.output_text = text;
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

        egui::TopBottomPanel::bottom("status_panel")
            .exact_height(28.0)
            .show(ctx, |ui| {
                ui.label(format!("ステータス: {}", self.status));
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("翻訳モデル:");
                let selected_text = self
                    .selected_model
                    .and_then(|index| self.models.get(index))
                    .and_then(|path| path.file_name())
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "モデルがありません".to_owned());
                let mut selected_model = self.selected_model;
                ui.add_enabled_ui(!self.is_busy, |ui| {
                    egui::ComboBox::from_id_salt("model_selector")
                        .selected_text(selected_text)
                        .show_ui(ui, |ui| {
                            for (index, path) in self.models.iter().enumerate() {
                                let name = path.file_name().unwrap_or_default().to_string_lossy();
                                ui.selectable_value(&mut selected_model, Some(index), name);
                            }
                        });
                });
                if let Some(index) = selected_model {
                    self.select_model(index);
                }
            });

            // 翻訳オプション
            ui.horizontal(|ui| {
                ui.label("翻訳方向:");
                ui.radio_value(
                    &mut self.direction,
                    TranslationDirection::EnglishToJapanese,
                    "英語 → 日本語",
                );
                ui.radio_value(
                    &mut self.direction,
                    TranslationDirection::JapaneseToEnglish,
                    "日本語 → 英語",
                );

                if ui
                    .add_enabled(!self.is_busy, egui::Button::new("⇄"))
                    .clicked()
                {
                    std::mem::swap(&mut self.input_text, &mut self.output_text);
                    self.direction = match self.direction {
                        TranslationDirection::EnglishToJapanese => {
                            TranslationDirection::JapaneseToEnglish
                        }
                        TranslationDirection::JapaneseToEnglish => {
                            TranslationDirection::EnglishToJapanese
                        }
                    };
                    self.status = "原文と訳文を入れ替えました".to_owned();
                }

                if self.direction == TranslationDirection::EnglishToJapanese {
                    ui.label("文体:");
                    ui.radio_value(&mut self.is_polite, true, "です・ます調（敬体）");
                    ui.radio_value(&mut self.is_polite, false, "だ・である調（常体）");
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(self.is_translating, egui::Button::new("  停止  "))
                        .clicked()
                    {
                        self.stop_translation();
                    }
                    let translate_btn = ui.add_enabled(
                        !self.is_busy && self.model_loaded,
                        egui::Button::new("  翻訳する  "),
                    );
                    if translate_btn.clicked() {
                        self.start_translation();
                    }
                });
            });

            ui.add_space(8.0);

            // 入力・出力エリア（左右2分割）
            ui.columns(2, |columns| {
                let (input_label, output_label, hint) =
                    if self.direction == TranslationDirection::EnglishToJapanese {
                        (
                            "英語 (原文):",
                            "日本語 (訳文):",
                            "Enter English text here...",
                        )
                    } else {
                        ("日本語 (原文):", "英語 (訳文):", "日本語の文章を入力...")
                    };

                columns[0].label(input_label);
                let input_height = (columns[0].available_height()).max(120.0);
                egui::ScrollArea::vertical()
                    .id_salt("input_scroll")
                    .show(&mut columns[0], |ui| {
                        ui.add_sized(
                            [ui.available_width(), input_height],
                            egui::TextEdit::multiline(&mut self.input_text).hint_text(hint),
                        );
                    });

                columns[1].horizontal(|ui| {
                    ui.label(output_label);
                    if ui.small_button("コピー").clicked() && !self.output_text.is_empty() {
                        ui.ctx().copy_text(self.output_text.clone());
                        self.status = "クリップボードにコピーしました".to_owned();
                    }
                });
                let output_height = (columns[1].available_height()).max(120.0);
                egui::ScrollArea::vertical()
                    .id_salt("output_scroll")
                    .stick_to_bottom(self.is_translating)
                    .show(&mut columns[1], |ui| {
                        let mut output_text = self.output_text.as_str();
                        ui.add_sized(
                            [ui.available_width(), output_height],
                            egui::TextEdit::multiline(&mut output_text),
                        );
                    });
            });
        });

        // 処理中はUIを継続的に再描画して結果を即座に反映
        if self.is_busy {
            ctx.request_repaint();
        }
    }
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
            if path
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| extension.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                models.push(path);
            }
        }
    }
    models.sort();
    Ok(models)
}

// PFML3プロンプトによる翻訳実行処理
fn run_translation(
    backend: &LlamaBackend,
    model: &LlamaModel,
    text: &str,
    is_polite: bool,
    direction: TranslationDirection,
    tx_res: &Sender<WorkerResponse>,
    cancel_translation: &AtomicBool,
) -> Result<Option<String>> {
    let chunks = split_translation_text(text);
    if chunks.len() > 1 {
        let mut translated_chunks = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if cancel_translation.load(Ordering::SeqCst) {
                return Ok(None);
            }

            match run_translation_chunk(
                backend,
                model,
                &chunk,
                is_polite,
                direction,
                tx_res,
                cancel_translation,
            )? {
                Some(result) => translated_chunks.push(result),
                None => return Ok(None),
            }
        }

        return Ok(Some(translated_chunks.join("\n")));
    }

    run_translation_chunk(
        backend,
        model,
        text,
        is_polite,
        direction,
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
    backend: &LlamaBackend,
    model: &LlamaModel,
    text: &str,
    is_polite: bool,
    direction: TranslationDirection,
    tx_res: &Sender<WorkerResponse>,
    cancel_translation: &AtomicBool,
) -> Result<Option<String>> {
    const CONTEXT_SIZE: u32 = 8192;
    const BATCH_SIZE: usize = 8192;

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(CONTEXT_SIZE))
        .with_n_threads(4); // CPUの物理コア数に合わせて調整可能

    let mut ctx = model
        .new_context(backend, ctx_params)
        .context("Context作成失敗")?;

    let prompt = match direction {
        TranslationDirection::EnglishToJapanese => {
            let form_tag = if is_polite { "polite" } else { "plain" };
            format!(
                "<|plamo:tag|>dataset<|plamo:msg|>translation\
                 <|plamo:tag|>input<|plamo:msg|>{}\
                 <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja\
                 <|plamo:key|>form<|plamo:val|>{}<|plamo:msg|>",
                text.trim(),
                form_tag
            )
        }
        TranslationDirection::JapaneseToEnglish => format!(
            "<|plamo:tag|>dataset<|plamo:msg|>translation\
             <|plamo:tag|>input<|plamo:msg|>{}\
             <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>",
            text.trim()
        ),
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

    ctx.decode(&mut batch)?;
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

        let token = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        let piece = vocab.detokenize(&[token], true, true);
        output_bytes.extend_from_slice(&piece);

        // 次のPFMLタグが出力されたら停止
        if let Ok(current_str) = std::str::from_utf8(&output_bytes) {
            let visible = current_str.split("<|plamo:tag|>").next().unwrap_or("");
            if visible.len() > streamed_len {
                let chunk = visible[streamed_len..].to_owned();
                streamed_len = visible.len();
                if !chunk.is_empty() {
                    let _ = tx_res.send(WorkerResponse::TranslationChunk(chunk));
                }
            }

            if current_str.contains("<|plamo:tag|>") {
                break;
            }
        }

        batch.clear();
        batch.add(token, cur_pos, &[0], true)?;
        cur_pos += 1;
        ctx.decode(&mut batch)?;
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
