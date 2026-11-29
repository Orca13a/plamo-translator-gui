# PLaMo 3 Translate GUI

[PLaMo 3 Translate](https://www.preferred.jp/ja/blog/tech/plamo-3-translate-weight-release)を使用した、Windows向けのローカル翻訳アプリです。
最大53言語への翻訳に対応し、翻訳処理はCPU上で実行されます。

## 主な機能

- 入力言語の自動判定
- 入力・出力言語をComboBoxで選択（最大53言語）
- 原文欄へのテキストファイルのドラッグ＆ドロップ読み込み（文字コード自動判別、10 MiB以下）
- 出力言語に合わせてWindows標準フォントを自動選択
- 原文と訳文を入れ替える⇄ボタン
- 日本語への翻訳では敬体・常体を選択可能
- `models/`内のGGUFファイルから翻訳モデルを選択可能（0.8B/2B/8B/31B、各量子化タイプ）
- 選択中のモデル・入出力言語・文体・ウィンドウの位置とサイズを保存し、次回起動時に復元
- 翻訳するボタンまたは `Ctrl + Enter` で翻訳を実行
- 翻訳結果を生成中にリアルタイムで表示
- 翻訳結果をクリップボードへコピー
- モデルデータをローカルで使用するため、翻訳処理に外部APIを使用しません

## 必要環境

- Windows
- Visual Studio 2022のC++ビルドツール
- Rust（stable）
- CMake

## モデルの準備

`models/`ディレクトリに、使用するPLaMo 3 TranslateのGGUFモデルを配置してください。
アプリ起動時にディレクトリ内の`.gguf`ファイルを検出し、画面上部の「翻訳モデル」から選択できます。
[0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)/[2B](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF)/[8B](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF)/[31B](https://huggingface.co/pfnet/plamo-3-translate-31b-GGUF)や量子化タイプごとにファイル名を変えて複数配置すると、一覧から切り替えられます。

```text
models/plamo-3-translate-0.8b-<quantization>.gguf
models/plamo-3-translate-2b-<quantization>.gguf
models/plamo-3-translate-8b-<quantization>.gguf
models/plamo-3-translate-31b-<quantization>.gguf
```

モデルファイルはサイズが大きく、リポジトリには含めません。各自でPLaMo 3 Translateのモデルを入手し、
入手したファイル名のまま配置してください。`<quantization>`はプレースホルダーで、たとえば配布ファイルの量子化タイプが
`Q4_K_M`、`Q4_0`、`Q2_K`などから、そのタイプを含む実際のファイル名が一覧に表示されます。

## ビルドと実行

リポジトリのルートで次のコマンドを実行します。

```powershell
cargo run --release
```

デバッグビルドで実行する場合は次のコマンドを使用します。

```powershell
cargo run
```

ビルド済みの実行ファイルは`target/release/plamo-translator-gui.exe`に作成されます。
実行時はリポジトリ直下の`models/`ディレクトリを参照するため、
配布時には実行ファイルと`models/`ディレクトリを同じフォルダー構成で配置してください。

設定は実行時のカレントフォルダーにある`setting.json`に保存されます。

## ライセンス

このアプリケーションのソースコードは[MIT License](LICENSE)のもとで公開しています。

PLaMo 3 Translateのモデルファイルは本リポジトリのライセンスではなく、
[PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-ja)の対象です。
個人・趣味・非商用利用は無償ですが、商用利用には利用者または関係会社の直近事業年度の収入・売上の制限や事前登録などの条件があります。
モデルの配布・利用時はPLaMo Community Licenseの最新の条項を確認してください。
