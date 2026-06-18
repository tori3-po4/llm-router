# routing-llm

## リポジトリの概要
このリポジトリではローカルLLMをVRAM13gbに抑えながら複数のモデルを使い分けることを可能にするためのプログラムを実装しています。

## 構想
Qwen3.5 9b UD Q6 が通常のfunc call やtool useなどを担い
one shotでのコード生成として gpt oss 20b UD Q4 や gemma 4 26b UD q3などを使うようにしたいです。
このモデルの切り替えの際にメモリ節約のためモデルのアンロードなどを動的にできるようにしたいです。
想定するワークフロウとしては、Qwenがgpt oss 20bなどを呼び出す、ルーターがQwenのKVキャッシュを保存,Qwnenのアンロード,gptをロード,gpt の回答,qwenの再ロード、kvキャッシュの復帰です。
外部の環境としてはpi coding agentやhermes agent , openclawなどを想定しています。

## 使用ツール
- nix : flake.nixで環境やビルド手順を定義
- uv : flake.nixを使いnix経由で入れてください。fast apiなどの必要なライブラリやpythonのライブラリの指定
- llama.cpp : llmを動かすランタイム,attn-rotを有効にしてkvキャッシュのサイズを圧縮

## 開発手順
1. flake.nixの定義
2. pyproject.tomlの定義
3. ルーターの実装