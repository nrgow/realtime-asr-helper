import copy
import time

import nemo.collections.asr as nemo_asr
import numpy as np
import pyaudio as pa
import torch
from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from omegaconf import OmegaConf, open_dict


class RealtimeASR:
    lookahead_size = 80 # in milliseconds
    ENCODER_STEP_LENGTH = 80  # ms
    TARGET_SAMPLE_RATE = 16000  # Hz expected by the model

    def __init__(self, model_name="nvidia/parakeet_realtime_eou_120m-v1", input_sample_rate=TARGET_SAMPLE_RATE) -> None:
        self.asr_model: EncDecRNNTBPEModel = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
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

    def resample_audio(self, audio: np.ndarray) -> np.ndarray:
        """Resample audio from the input sample rate to the target sample rate."""
        if self.input_sample_rate == self.TARGET_SAMPLE_RATE or audio.size == 0:
            return audio

        target_length = int(audio.shape[0] * self.TARGET_SAMPLE_RATE / self.input_sample_rate)
        if target_length <= 0:
            return np.zeros(0, dtype=np.float32)

        original_indices = np.arange(audio.shape[0])
        target_indices = np.linspace(0, audio.shape[0] - 1, num=target_length, endpoint=True)
        resampled = np.interp(target_indices, original_indices, audio)
        return resampled.astype(np.float32)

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

        # get mel-spectrogram signal & length
        processed_signal, processed_signal_length = self.preprocess_audio(
            audio_data
        )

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

        return final_streaming_tran[0]

    def pyaudio_callback(self, in_data, frame_count, time_info, status):
        signal = np.frombuffer(in_data, dtype=np.int16)
        text = self.transcribe_chunk(signal)
        print(text) #, end="\r")
        if text.endswith("<EOU>"):
            print("RESET")
            self.reset()
        return (in_data, pa.paContinue)


def main():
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
            stream_callback=RealtimeASR(input_sample_rate=SAMPLE_RATE).pyaudio_callback,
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
