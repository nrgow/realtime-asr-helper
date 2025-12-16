Realtime ASR helper built around NeMo streaming models with pluggable VAD (Silero or Ten VAD).

Microphone streaming:

```bash
python main.py [--vad-free] [--vad-backend {silero,ten}]
```

- `--vad-backend ten` switches to Ten VAD; Silero remains the default.
- Use `--vad-free` to bypass VAD gating and stream all audio; ASR caches reset when the model emits `<EOU>`.

Simulate wavs (for WER prep, etc.):

```bash
python main.py --simulate-wavs path/to/a.wav path/to/b.wav \
  [--vad-free] [--vad-backend {silero,ten}] [--chunk-ms 160] [--pad-silence-ms 800]
```

- Emits two lists per file: `utterances` (cleaned, per-EOU transcriptions) and `raw stream` (every chunk-level text).
- `--chunk-ms` defaults to the model lookahead + encoder step (160 ms); set this if you want finer/coarser streaming.
- `--pad-silence-ms` feeds optional trailing silence to help VAD close the stream after the file ends.
- `--vad-threshold` overrides the backend default threshold if you need to tune sensitivity.
