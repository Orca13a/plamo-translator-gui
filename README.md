# PLaMo 3 Translate GUI

PLaMo 3 Translate 0.8Bを使用した、Windows向けのローカル翻訳アプリです。
英語→日本語と日本語→英語の翻訳に対応し、翻訳処理はCPU上で実行されます。

## 主な機能

- 英語→日本語翻訳
- 日本語→英語翻訳
- 日本語への翻訳では敬体・常体を選択可能
- 翻訳するボタンまたは `Ctrl + Enter` で翻訳を実行
- 翻訳結果をクリップボードへコピー
- モデルデータをローカルで使用するため、翻訳処理に外部APIを使用しません

## 必要環境

- Windows
- Visual Studio 2022のC++ビルドツール
- Rust（stable）
- CMake

## モデルの準備

`models/`ディレクトリに、次のGGUFモデルを配置してください。

```text
models/plamo-3-translate-0.8b-Q4_K_M.gguf
```

モデルファイルはサイズが大きく、リポジトリには含めません。
各自でPLaMo 3 Translateのモデルを入手し、上記のファイル名で配置してください。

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
