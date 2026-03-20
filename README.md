# moonshine-transcriber

Moonshine Voice を使って音声・動画ファイルを書き起こすための wrapper です。

目的は 2 つです。

- 単体の CLI / Python module として使えること
- 外部アプリケーションから transcription backend adapter として読み込めること

## 前提

- Windows 64-bit
- Python 3.12 付近
- `ffmpeg` が PATH にあること
- `webrtcvad` と `pydub` を含む Python 依存関係を入れること
- 非英語モデルは Moonshine Community License の条件に従うこと

日本語モデルは再配布ではなく利用条件の確認が必要です。

モデルキャッシュを repo 配下に寄せたい場合は、`.env` に次のように置けます。

```powershell
MOONSHINE_VOICE_CACHE=C:\path\to\moonshine-transcriber\cache
```

## インストール

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## 使い方

```powershell
python -m moonshine_transcriber input.mp4
python -m moonshine_transcriber input.wav --language ja --model-arch base
python -m moonshine_transcriber input.flv --output output.txt --header "title: sample\nstarted_at: 2026-03-19 20:00"
python -m moonshine_transcriber input.flv --vad-profile accurate
```

複数ファイルも処理できます。

```powershell
python -m moonshine_transcriber a.mp4 b.flv
```

## Adapter 連携

外部アプリケーションからはトップレベルの `transcriber_adapter.py` を参照します。

例:

```json
{
    "transcription": {
      "backend": "python_module",
      "adapter_path": "C:\\path\\to\\moonshine-transcriber\\transcriber_adapter.py",
      "options": {
        "language": "ja",
        "model_arch": "base",
        "ffmpeg_path": "ffmpeg"
    }
  }
}
```

adapter 契約は次の関数です。

- `transcribe_file(audio_file, output_path, prompt=None, header=None, vad_profile=None, **kwargs)`
- `offload_model()`
- `restore_model()`
- `set_logger(logger)`

## 実装方針

- Moonshine Voice の file transcription API を使う
- `.wav` 以外は `ffmpeg` で 16kHz mono PCM WAV に変換する
- Whisper wrapper と同じ思想で、前処理として VAD 分割と RMS 正規化を入れる
- `vad_profile` は `fast` / `accurate` / `auto` を受ける
- `prompt` は互換性維持のため受けるが、Moonshine 側へは渡さない
- transcriber はプロセス内でキャッシュし、`offload_model()` で解放できる

## テスト

```powershell
pytest
```

テストでは本物の Moonshine Voice は使わず、fake module で adapter 契約を検証します。
