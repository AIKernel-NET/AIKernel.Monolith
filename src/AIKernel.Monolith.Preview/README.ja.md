# AIKernel.Monolith 1.0.0-preview.1

Windows x64の.NET 10ホストとして、公開されたDenseModels 0.3.1でBonsaiを実行し、Embedding 0.3.0.1でローカルE5を実行します。初期のHTTP待受はループバックです。

## 起動

外部の設定、モデル、VFS、Capability用の4ディレクトリを運用者が指定します。設定ルートに `sample.appsettings.json` を `appsettings.json` としてコピーし、ローカルに搬入したモデルに合わせます。BonsaiのGGUFは `--model-root` 内の専用ディレクトリに置き、登録プロファイルは設定ルートに置きます。E5の `model.onnx` と `tokenizer.json` はモデルルート内の `Embedding.ModelDirectory` に置きます。 [Bonsai登録プロファイル](https://github.com/AIKernel-NET/AIKernel.Core/blob/5464e935461e8cd5fe597a4b383e567d9723917c/samples/ConfiguredInference/profiles/bonsai-1.7b.json)

`Inference.ModelFile` と `Embedding.ModelDirectory` はモデルルート、`RegistrationFile` と `SwapDirectory` の相対パスは設定ルートを基準にします。起動前に運用者の環境で `AIKERNEL_API_KEY` を設定します。次の例はリポジトリのルートで実行します。

```powershell
dotnet restore src/AIKernel.Monolith.Preview --locked-mode --source https://api.nuget.org/v3/index.json
dotnet run --project src/AIKernel.Monolith.Preview -c Release --no-restore -- --config-root=D:/monolith/config --model-root=D:/monolith/models --vfs-root=D:/monolith/vfs --capability-root=D:/monolith/capabilities
```

## APIと監査

- `GET /health` と `GET /v1/models` で起動とモデルの登録を確認できます。
- `POST /v1/chat/completions` は登録済みBonsaiの1件のユーザーテキストを受け付けます。システム指示と生成上限は運用設定で指定します。
- `POST /v1/embeddings` はローカルE5の384次元ベクトルを返します。
- `/mcp` は同じサービスをStreamable HTTPで公開します。接続手順は同梱の [SKILL.md](skills/monolith-local-inference/SKILL.md) を参照してください。
- `Monolith.DebugChatEnabled` を有効にすると `/debug/chat` が使えます。推論には同じBearer認証が必要です。

起動時にKernelの `AIKernel-DensePlacement` の `Selected` を購読し、設定ルートの `inference-audit.jsonl` に実際のバックエンド、選択理由、モデルID、資源予算を追記します。追記に成功してからAPIの受付を始めます。チャットの要求IDは応答ヘッダーの `X-Request-Id` にあり、監査の `placement_event_id` で起動時の配置記録にたどれます。監査に記録するのは実行のメタデータです。

## Windowsでの確認

Release ビルド後、PowerShell 7.4以降から受け入れスクリプトを実行できます。実モデルを使い、APIとMCPの応答、要求IDと配置記録の対応を確かめます。作業データは指定した出力ディレクトリに置きます。

```powershell
./tests/preview-smoke.ps1 -BonsaiCheckpoint D:/test-models/Bonsai-1.7B-Q1_0.gguf -RegistrationProfile D:/test-models/bonsai-1.7b.json -EmbeddingDirectory D:/test-models/e5 -OutputDirectory D:/monolith-checks
```
