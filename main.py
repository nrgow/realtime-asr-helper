import argparse
import copy
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import nemo.collections.asr as nemo_asr
import numpy as np
import pyaudio as pa
import torch
from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from omegaconf import OmegaConf
from scipy.io import wavfile
from scipy.signal import resample_poly
from silero_vad import VADIterator, load_silero_vad
from ten_vad import TenVad


@dataclass
class VadDecision:
    should_transcribe: bool
    detected_end: bool
    contains_speech: bool | None


class BaseVad(ABC):
    @abstractmethod
    def process(self, audio_data: np.ndarray) -> VadDecision: ...

    def reset(self) -> None:
        """Optional reset hook for stateful VAD backends."""
        return None


class PassthroughVAD(BaseVad):
    def process(self, audio_data: np.ndarray) -> VadDecision:
        return VadDecision(True, False, None)


class SileroVAD(BaseVad):
    def __init__(
        self,
        threshold: float,
        target_sample_rate: int,
        min_silence_duration_ms: int,
    ) -> None:
        self.threshold = threshold
        self.target_sample_rate = target_sample_rate
        self.min_silence_duration_ms = min_silence_duration_ms
        self.window_size = 512 if target_sample_rate == 16000 else 256
        self.device = torch.device("cpu")

        self.model = load_silero_vad()
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)
        try:
            first_param = next(self.model.parameters())
            self.device = first_param.device
        except Exception:
            self.device = torch.device("cpu")

        self.iterator = VADIterator(
            self.model,
            threshold=self.threshold,
            sampling_rate=self.target_sample_rate,
            min_silence_duration_ms=self.min_silence_duration_ms,
        )

    def process(self, audio_data: np.ndarray) -> VadDecision:
        if audio_data.size == 0:
            return VadDecision(True, False, None)

        was_active = self.iterator.triggered
        saw_start = False
        saw_end = False

        total = audio_data.shape[0]
        num_windows = (total + self.window_size - 1) // self.window_size
        for i in range(num_windows):
            start = i * self.window_size
            end = min(start + self.window_size, total)
            window = audio_data[start:end]
            if window.shape[0] < self.window_size:
                window = np.pad(window, (0, self.window_size - window.shape[0]))

            tensor = torch.from_numpy(window).to(self.device)
            with torch.no_grad():
                event = self.iterator(tensor)

            if isinstance(event, dict):
                if "start" in event:
                    saw_start = True
                if "end" in event:
                    saw_end = True

        should_transcribe = was_active or saw_start or self.iterator.triggered
        if saw_end and not should_transcribe:
            should_transcribe = was_active

        chunk_has_speech = was_active or saw_start or self.iterator.triggered

        return VadDecision(should_transcribe, saw_end, chunk_has_speech)

    def reset(self) -> None:
        self.iterator.reset_states()


class TenVadBackend(BaseVad):
    def __init__(
        self,
        threshold: float,
        target_sample_rate: int,
        min_silence_duration_ms: int,
        hop_size: int = 256,
    ) -> None:
        self.threshold = threshold
        self.target_sample_rate = target_sample_rate
        self.min_silence_samples = int(
            min_silence_duration_ms * target_sample_rate / 1000
        )
        self.hop_size = hop_size
        self.detector = TenVad(hop_size=self.hop_size, threshold=self.threshold)
        self.reset()

    def reset(self) -> None:
        self.triggered = False
        self.silence_samples = 0

    def process(self, audio_data: np.ndarray) -> VadDecision:
        if audio_data.size == 0:
            return VadDecision(True, False, None)

        scaled_audio = np.clip(np.round(audio_data * 32768.0), -32768, 32767).astype(
            np.int16
        )
        total = scaled_audio.shape[0]
        num_windows = (total + self.hop_size - 1) // self.hop_size
        if num_windows == 0:
            return VadDecision(self.triggered, False, self.triggered)

        if total % self.hop_size:
            scaled_audio = np.pad(
                scaled_audio,
                (0, num_windows * self.hop_size - total),
                mode="constant",
            )

        saw_start = False
        saw_end = False

        for i in range(num_windows):
            start = i * self.hop_size
            end = start + self.hop_size
            window = scaled_audio[start:end]
            probability, flags = self.detector.process(window)
            is_speech = flags != 0 or probability >= self.threshold

            if is_speech:
                if not self.triggered:
                    saw_start = True
                self.triggered = True
                self.silence_samples = 0
            else:
                if self.triggered:
                    self.silence_samples += self.hop_size
                    if self.silence_samples >= self.min_silence_samples:
                        saw_end = True
                        self.triggered = False
                        self.silence_samples = 0

        should_transcribe = self.triggered or saw_start or saw_end
        chunk_has_speech = self.triggered or saw_start
        return VadDecision(should_transcribe, saw_end, chunk_has_speech)


class RealtimeASR:
    lookahead_size = 80  # in milliseconds
    ENCODER_STEP_LENGTH = 80  # ms
    TARGET_SAMPLE_RATE = 16000  # Hz expected by the model
    VAD_SILENCE_DURATION_MS = 800  # how long of silence before resetting the stream
    VAD_THRESHOLD = 0.3

    def __init__(
        self,
        model_name="nvidia/parakeet_realtime_eou_120m-v1",
        input_sample_rate=TARGET_SAMPLE_RATE,
        vad_free: bool = False,
        vad_backend: str = "silero",
        vad_threshold: float | None = None,
    ) -> None:
        self.asr_model: EncDecRNNTBPEModel = nemo_asr.models.ASRModel.from_pretrained(
            model_name=model_name
        )
        # Disable timestamp computation to keep streaming hypotheses mergeable.
        # When timestamps are dicts, NeMo's merge_ fails because it expects a list.
        self.asr_model.decoding.compute_timestamps = False
        if hasattr(self.asr_model.decoding, "cfg"):
            self.asr_model.decoding.cfg.compute_timestamps = False
        # specify ENCODER_STEP_LENGTH (which is 80 ms for FastConformer models)

        # set model to eval mode
        self.asr_model.eval()

        self.pre_encode_cache_size = (
            self.asr_model.encoder.streaming_cfg.pre_encode_cache_size[1]
        )
        self.preprocessor = self.init_preprocessor(self.asr_model)
        self.cache_last_channel, self.cache_last_time, self.cache_last_channel_len = (
            self.asr_model.encoder.get_initial_cache_state(batch_size=1)
        )
        self.num_channels = self.asr_model.cfg.preprocessor.features
        self.cache_pre_encode = torch.zeros(
            (1, self.num_channels, self.pre_encode_cache_size),
            device=self.asr_model.device,
        )
        # init params we will use for streaming
        self.previous_hypotheses = None
        self.pred_out_stream = None
        self.step_num = 0
        self.input_sample_rate = input_sample_rate
        self.chunk_ms = self.lookahead_size + self.ENCODER_STEP_LENGTH
        self.vad_free = vad_free
        # rolling SNR tracking
        self.noise_rms = 1e-4
        self.speech_rms = 1e-4
        self.snr_alpha = 0.95
        self.last_snr_db: float | None = None
        self.vad = self.init_vad(
            backend=vad_backend,
            vad_threshold=vad_threshold,
        )

    def reset(self):
        # cache-aware models require some small section of the previous processed_signal to
        # be fed in at each timestep - we initialize this to a tensor filled with zeros
        # so that we will do zero-padding for the very first chunk(s)
        self.cache_last_channel, self.cache_last_time, self.cache_last_channel_len = (
            self.asr_model.encoder.get_initial_cache_state(batch_size=1)
        )
        self.num_channels = self.asr_model.cfg.preprocessor.features
        self.cache_pre_encode = torch.zeros(
            (1, self.num_channels, self.pre_encode_cache_size),
            device=self.asr_model.device,
        )
        # init params we will use for streaming
        self.previous_hypotheses = None
        self.pred_out_stream = None
        self.step_num = 0
        self.reset_vad_state()

    def init_vad(self, backend: str, vad_threshold: float | None) -> BaseVad:
        if self.vad_free:
            return PassthroughVAD()

        backend_lower = backend.lower()
        effective_threshold = (
            vad_threshold
            if vad_threshold is not None
            else (0.5 if backend_lower == "ten" else self.VAD_THRESHOLD)
        )
        if backend_lower == "silero":
            return SileroVAD(
                threshold=effective_threshold,
                target_sample_rate=self.TARGET_SAMPLE_RATE,
                min_silence_duration_ms=self.VAD_SILENCE_DURATION_MS,
            )
        if backend_lower == "ten":
            return TenVadBackend(
                threshold=effective_threshold,
                target_sample_rate=self.TARGET_SAMPLE_RATE,
                min_silence_duration_ms=self.VAD_SILENCE_DURATION_MS,
            )

        raise ValueError(f"Unknown VAD backend: {backend}")

    def reset_vad_state(self):
        if hasattr(self, "vad") and self.vad:
            self.vad.reset()

    def resample_audio(self, audio: np.ndarray) -> np.ndarray:
        """Resample audio from the input sample rate to the target sample rate."""
        if self.input_sample_rate == self.TARGET_SAMPLE_RATE or audio.size == 0:
            return audio

        # Use polyphase filtering for higher-quality resampling than linear interpolation.
        common_factor = gcd(int(self.TARGET_SAMPLE_RATE), int(self.input_sample_rate))
        up = self.TARGET_SAMPLE_RATE // common_factor
        down = self.input_sample_rate // common_factor

        resampled = resample_poly(audio, up=up, down=down, padtype="line")
        return resampled.astype(np.float32, copy=False)

    # helper function for extracting transcriptions
    @staticmethod
    def extract_transcriptions(hyps):
        """
        The transcribed_texts returned by CTC and RNNT models are different.
        This method would extract and return the text section of the hypothesis.
        """
        if isinstance(hyps[0], Hypothesis):
            transcriptions = []
            for hyp in hyps:
                transcriptions.append(hyp.text)
        else:
            transcriptions = hyps
        return transcriptions

    # define functions to init audio preprocessor and to
    # preprocess the audio (ie obtain the mel-spectrogram)
    @staticmethod
    def init_preprocessor(asr_model):
        cfg = copy.deepcopy(asr_model._cfg)
        OmegaConf.set_struct(cfg.preprocessor, False)

        # some changes for streaming scenario
        cfg.preprocessor.dither = 0.0
        cfg.preprocessor.pad_to = 0
        cfg.preprocessor.normalize = "None"

        preprocessor = EncDecRNNTBPEModel.from_config_dict(cfg.preprocessor)
        preprocessor.to(asr_model.device)

        return asr_model.preprocessor

    def preprocess_audio(self, audio):
        device = self.asr_model.device

        # doing audio preprocessing
        audio_signal = torch.from_numpy(audio).unsqueeze_(0).to(device)
        audio_signal_len = torch.Tensor([audio.shape[0]]).to(device)
        processed_signal, processed_signal_length = self.preprocessor(
            input_signal=audio_signal, length=audio_signal_len
        )
        return processed_signal, processed_signal_length

    def transcribe_chunk(self, new_chunk):
        # new_chunk is provided as np.int16, so we convert it to np.float32
        # as that is what our ASR models expect
        audio_data = new_chunk.astype(np.float32)
        audio_data = audio_data / 32768.0
        audio_data = self.resample_audio(audio_data)

        decision = self.should_transcribe(audio_data)
        self.update_snr(audio_data, decision.contains_speech)
        if not decision.should_transcribe:
            self.reset()
            return None

        # get mel-spectrogram signal & length
        processed_signal, processed_signal_length = self.preprocess_audio(audio_data)

        # prepend with cache_pre_encode
        processed_signal = torch.cat([self.cache_pre_encode, processed_signal], dim=-1)
        processed_signal_length += self.cache_pre_encode.shape[1]

        # save cache for next time
        self.cache_pre_encode = processed_signal[:, :, -self.pre_encode_cache_size :]

        with torch.no_grad():
            tr = self.asr_model.conformer_stream_step(
                processed_signal=processed_signal,
                processed_signal_length=processed_signal_length,
                cache_last_channel=self.cache_last_channel,
                cache_last_time=self.cache_last_time,
                cache_last_channel_len=self.cache_last_channel_len,
                keep_all_outputs=False,
                previous_hypotheses=self.previous_hypotheses,
                previous_pred_out=self.pred_out_stream,
                drop_extra_pre_encoded=None,
                return_transcription=True,
            )
            (
                self.pred_out_stream,
                transcribed_texts,
                self.cache_last_channel,
                self.cache_last_time,
                self.cache_last_channel_len,
                self.previous_hypotheses,
            ) = tr

        final_streaming_tran = self.extract_transcriptions(transcribed_texts)
        self.step_num += 1

        final_text = final_streaming_tran[0]

        # Reset caches when ASR marks the end of an utterance or when VAD ends.
        if "<EOU>" in final_text or decision.detected_end:
            self.reset()

        return final_text

    def should_transcribe(self, audio_data: np.ndarray):
        """Use the configured VAD backend to decide whether to feed audio to the ASR.

        Returns a VadDecision so callers can run inference on chunks that contain
        the VAD end marker before resetting caches for the next utterance.
        """
        return self.vad.process(audio_data)

    def update_snr(self, audio_data: np.ndarray, is_speech: bool | None):
        """Update rolling speech/noise RMS estimates and store latest SNR dB."""
        if is_speech is None or audio_data.size == 0:
            return None

        rms = float(np.sqrt(np.mean(np.square(audio_data)) + 1e-12))
        if is_speech:
            self.speech_rms = (
                self.snr_alpha * self.speech_rms + (1 - self.snr_alpha) * rms
            )
        else:
            self.noise_rms = (
                self.snr_alpha * self.noise_rms + (1 - self.snr_alpha) * rms
            )

        self.last_snr_db = 20 * np.log10(
            max(self.speech_rms, 1e-6) / max(self.noise_rms, 1e-6)
        )
        return self.last_snr_db

    def pyaudio_callback(self, in_data, frame_count, time_info, status):
        signal = np.frombuffer(in_data, dtype=np.int16)
        text = self.transcribe_chunk(signal)
        if self.last_snr_db is not None:
            print(f"SNR: {self.last_snr_db:5.1f} dB", end="\r")
        if text:
            prefix = (
                f"SNR: {self.last_snr_db:5.1f} dB | "
                if self.last_snr_db is not None
                else ""
            )
            print(f"{prefix}{text}", end="\r")
            if "<EOU>" in text:
                print("\r\n", end="")
        return (in_data, pa.paContinue)


def _normalize_audio_to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert mono audio to int16 range, scaling floats or wider ints safely."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if np.issubdtype(audio.dtype, np.floating):
        audio = np.clip(audio, -1.0, 1.0)
        return (audio * 32767.0).astype(np.int16, copy=False)

    if audio.dtype == np.int16:
        return audio

    info = np.iinfo(audio.dtype)
    max_abs = float(max(abs(info.min), info.max))
    scaled = np.clip(audio.astype(np.float32), info.min, info.max) / max_abs
    return (scaled * 32767.0).astype(np.int16, copy=False)


def stream_wav_file(
    wav_path: Path,
    asr: RealtimeASR,
    chunk_ms: int | None = None,
    pad_silence_ms: int = 500,
) -> tuple[list[str], list[str]]:
    """Stream a wav file through the realtime ASR and collect transcripts."""
    sample_rate, audio = wavfile.read(wav_path)
    audio_int16 = _normalize_audio_to_int16(audio)

    chunk_ms = chunk_ms or (
        RealtimeASR.lookahead_size + RealtimeASR.ENCODER_STEP_LENGTH
    )
    chunk_samples = max(1, int(sample_rate * chunk_ms / 1000))
    asr.input_sample_rate = sample_rate
    asr.reset()
    asr.reset_vad_state()

    raw_texts: list[str] = []
    utterances: list[str] = []
    current_utterance: str | None = None

    def process_text(text: str | None):
        nonlocal current_utterance
        if not text:
            return
        raw_texts.append(text)
        cleaned = text.replace("<EOU>", "").strip()
        if cleaned:
            current_utterance = cleaned
        if "<EOU>" in text and current_utterance:
            utterances.append(current_utterance)
            current_utterance = None

    for start in range(0, audio_int16.shape[0], chunk_samples):
        chunk = audio_int16[start : start + chunk_samples]
        process_text(asr.transcribe_chunk(chunk))

    if pad_silence_ms > 0:
        silence_samples = int(sample_rate * pad_silence_ms / 1000)
        if silence_samples:
            silence = np.zeros(silence_samples, dtype=np.int16)
            process_text(asr.transcribe_chunk(silence))

    if current_utterance and (not utterances or utterances[-1] != current_utterance):
        utterances.append(current_utterance)

    asr.reset()
    asr.reset_vad_state()
    return raw_texts, utterances


def simulate_wav_files(
    wav_paths: list[Path],
    *,
    vad_free: bool = False,
    vad_backend: str = "silero",
    vad_threshold: float | None = None,
    chunk_ms: int | None = None,
    pad_silence_ms: int = 500,
) -> dict[Path, dict[str, list[str]]]:
    """Stream multiple wavs through a single ASR instance and collect outputs."""
    asr = RealtimeASR(
        input_sample_rate=RealtimeASR.TARGET_SAMPLE_RATE,
        vad_free=vad_free,
        vad_backend=vad_backend,
        vad_threshold=vad_threshold,
    )

    results: dict[Path, dict[str, list[str]]] = {}
    for wav_path in wav_paths:
        raw_texts, utterances = stream_wav_file(
            wav_path,
            asr,
            chunk_ms=chunk_ms,
            pad_silence_ms=pad_silence_ms,
        )
        results[wav_path] = {"raw": raw_texts, "utterances": utterances}
    return results


def main():
    parser = argparse.ArgumentParser(description="Realtime ASR")
    parser.add_argument(
        "--vad-free",
        action="store_true",
        help="Disable VAD gating so audio always streams to the ASR model.",
    )
    parser.add_argument(
        "--vad-backend",
        choices=["silero", "ten"],
        default="silero",
        help="Choose a VAD backend (ignored when --vad-free is set).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=None,
        help="Override the VAD speech probability threshold (backend-specific default otherwise).",
    )
    parser.add_argument(
        "--simulate-wavs",
        nargs="+",
        type=Path,
        help="Stream one or more wav files instead of microphone input.",
    )
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=None,
        help="Chunk size (ms) for wav simulation; defaults to model lookahead+encoder step.",
    )
    parser.add_argument(
        "--pad-silence-ms",
        type=int,
        default=800,
        help="Trailing silence fed after each wav to coax VAD/<EOU> to close the stream.",
    )
    args = parser.parse_args()

    if args.simulate_wavs:
        results = simulate_wav_files(
            wav_paths=[Path(p) for p in args.simulate_wavs],
            vad_free=args.vad_free,
            vad_backend=args.vad_backend,
            vad_threshold=args.vad_threshold,
            chunk_ms=args.chunk_ms,
            pad_silence_ms=args.pad_silence_ms,
        )
        for wav_path, data in results.items():
            print(wav_path)
            if data["utterances"]:
                print("  utterances:")
                for idx, text in enumerate(data["utterances"], start=1):
                    print(f"    {idx:02d}: {text}")
            else:
                print("  utterances: <none>")

            if data["raw"]:
                print("  raw stream:")
                for idx, text in enumerate(data["raw"], start=1):
                    print(f"    {idx:02d}: {text}")
            else:
                print("  raw stream: <none>")
        return

    SAMPLE_RATE = 48000  # Hz read from microphone
    chunk_size = RealtimeASR.lookahead_size + RealtimeASR.ENCODER_STEP_LENGTH

    p = pa.PyAudio()
    print("Available audio input devices:")
    input_devices = []
    for i in range(p.get_device_count()):
        dev = p.get_device_info_by_index(i)
        if dev.get("maxInputChannels"):
            input_devices.append(i)
            print(i, dev.get("name"))

    if len(input_devices):
        dev_idx = -2
        while dev_idx not in input_devices:
            print("Please type input device ID:")
            dev_idx = int(input())

            stream = p.open(
                format=pa.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=dev_idx,
                stream_callback=RealtimeASR(
                    input_sample_rate=SAMPLE_RATE,
                    vad_free=args.vad_free,
                    vad_backend=args.vad_backend,
                    vad_threshold=args.vad_threshold,
                ).pyaudio_callback,
                frames_per_buffer=int(SAMPLE_RATE * chunk_size / 1000) - 1,
            )

        print("Listening...")

        stream.start_stream()

        # Interrupt kernel and then speak for a few more words to exit the pyaudio loop !
        try:
            while stream.is_active():
                time.sleep(0.1)
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

            print()
            print("PyAudio stopped")

    else:
        print("ERROR: No audio input device found.")


if __name__ == "__main__":
    main()
