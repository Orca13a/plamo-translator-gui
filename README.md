# PLaMo 3 Translate GUI

PLaMo 3 Translateを使用した、Windows向けのローカル翻訳アプリケーションです。

翻訳処理は端末内で実行されるため、翻訳テキストを外部APIへ送信しません。

![PLaMo 3 Translate GUIの画面](assets/gui-screenshot.png)

## 主な機能

- 入力言語の自動判定、または53言語からの選択
- 原文・訳文の入れ替え
- 日本語への翻訳時の敬体・常体選択
- テキストファイルのドラッグ＆ドロップ
  - 最大10 MiB
  - 文字コードを自動判別
- 翻訳中のリアルタイム表示と停止
- クリップボードへの翻訳結果コピー
- クリップボード監視と変更時の自動翻訳
- 入力・出力言語に応じたフォントの自動選択
- `models/`に配置した複数のGGUFモデルを切り替え
- モデル、入出力言語、文体、ウィンドウ位置・サイズを保存

## 必要環境

ソースコードからビルドする場合は、以下が必要です。

- Windows
- Rust（stable）
- CMake
- Visual Studio 2022のC++ビルドツール

## モデルの準備

PLaMo 3 TranslateのGGUFモデルをリポジトリ直下の`models/`ディレクトリに配置します。

```text
models/
├─ plamo-3-translate-0.8b-Q4_K_M.gguf
├─ plamo-3-translate-2b-Q4_K_M.gguf
└─ ...
```

公式配布のモデルは以下のサイズと量子化タイプから利用できます。

| モデル | Hugging Face |
| --- | --- |
| 0.8B | https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF |
| 2B | https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF |
| 8B | https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF |
| 31B | https://huggingface.co/pfnet/plamo-3-translate-31b-GGUF |

`models/`にある`.gguf`ファイルは起動時に検出されます。
画面上部のモデル選択欄から利用するモデルを切り替えられます。
モデルファイルはサイズが大きいため、本リポジトリには含めていません。

## ビルドと起動

リリースビルドを実行する場合:

```powershell
cargo run --release
```

デバッグビルドを実行する場合:

```powershell
cargo run
```

リリース版の実行ファイルは次の場所に作成されます。

```text
target/release/plamo-translator-gui.exe
```

配布する場合は、実行ファイルと`models/`ディレクトリを同じフォルダー構成で配置してください。
アプリケーションは起動時のカレントディレクトリから`models/`を検索します。

## 使用方法

1. モデルを選択して読み込みを待ちます。
2. 「入力」欄に翻訳するテキストを入力するか、テキストファイルをウィンドウへドロップします。
3. 入力・出力言語を選択します。
4. 「翻訳する」ボタンまたは`Ctrl + Enter`で翻訳します。
5. 翻訳中は「停止」ボタンで処理を中断できます。
6. 訳文欄の「コピー」で翻訳結果をクリップボードへコピーできます。

「クリップボード監視」を有効にすると、クリップボードの内容が変更されたときに原文へ設定し、自動で翻訳を開始します。

## 設定ファイル

設定は起動時のカレントディレクトリにある`setting.json`へ保存されます。
変更は一定時間後に自動保存されます。

保存対象は次の項目です。

- 選択中のモデル
- 入力言語
- 出力言語
- 日本語の文体
- ウィンドウの位置とサイズ

設定ファイルを削除すると、初期設定から起動します。

## ライセンス

このアプリケーションのソースコードは[MIT License](LICENSE)で公開されています。

PLaMo 3 Translateのモデルファイルはこのリポジトリのライセンスではなく、
[PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-ja)の対象です。
個人・趣味・非商用利用は無償ですが、商用利用には利用者または関係会社の直近事業年度の収入・売上に関する制限や事前登録などの条件があります。
モデルの取得、配布、利用の前に、最新のライセンス条項を確認してください。
