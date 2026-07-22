# Inti VoiceGate v3 — RNNoise (denoise 48k) + sherpa-onnx CAM++ + Silero VAD.
#
# Audio I/O jalan penuh di 48 kHz (kualitas asli mic); salinan 16 kHz yang
# sudah di-decimate hanya dipakai untuk model. Blok 160 ms dipilih karena
# pas kelipatan frame RNNoise (480 @48k) DAN chunk VAD (512 @16k).

import importlib.util
import os

import numpy as np

SR_IO = 48000               # sample rate capture/output (kualitas penuh)
SR_MODEL = 16000            # sample rate untuk VAD + speaker embedding
DECIM = 3                   # 48k -> 16k
BLOCK_MS = 160
BLOCK_IO = SR_IO * BLOCK_MS // 1000     # 7680 sampel @48k = 16 frame RNNoise
BLOCK_MODEL = BLOCK_IO // DECIM         # 2560 sampel @16k = 5 chunk VAD
EMB_WINDOW = 24000          # jendela 1.5 s @16k untuk speaker embedding
VAD_CHUNK = 512             # Silero streaming butuh chunk persis 512 @16k

EMB_MODEL = "models/speaker_campplus_voxceleb.onnx"


def _load_rnnoise_lib():
    """Muat binding ctypes rnnoise dari paket pyrnnoise TANPA mengimpor
    paketnya — __init__.py pyrnnoise menarik audiolab yang rusak dengan
    av>=18, sementara modul rnnoise.py-nya sendiri hanya butuh ctypes+numpy."""
    spec = importlib.util.find_spec("pyrnnoise")
    path = os.path.join(os.path.dirname(spec.origin), "rnnoise.py")
    mod_spec = importlib.util.spec_from_file_location("_rnnoise_ll", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


class Denoiser:
    """RNNoise streaming di 48 kHz: frame 480 sampel (10 ms), stateful.
    Input/output float32 [-1, 1]; RNNoise bekerja di skala int16 sebagai
    float, jadi cukup dikali/dibagi 32767 tanpa kuantisasi."""

    def __init__(self):
        import ctypes
        self._ll = _load_rnnoise_lib()
        self._ctypes = ctypes
        self.frame_size = self._ll.FRAME_SIZE  # 480
        self.state = self._ll.create()

    def __call__(self, block48: np.ndarray) -> np.ndarray:
        lib, ct = self._ll.lib, self._ctypes
        buf = np.ascontiguousarray(block48 * 32767.0, dtype=np.float32)
        fs = self.frame_size
        for i in range(0, len(buf) - fs + 1, fs):
            ptr = buf[i:i + fs].ctypes.data_as(ct.POINTER(ct.c_float))
            lib.rnnoise_process_frame(self.state, ptr, ptr)
        return np.clip(buf / 32767.0, -1.0, 1.0)

    def __del__(self):
        try:
            self._ll.destroy(self.state)
        except Exception:
            pass


class Decimator:
    """Downsample 48k -> 16k dengan FIR anti-alias, stateful antar blok
    supaya tidak ada artefak di sambungan blok."""

    def __init__(self):
        from scipy.signal import firwin
        self.taps = firwin(48, 0.85 / DECIM).astype(np.float64)
        self.zi = np.zeros(len(self.taps) - 1)

    def __call__(self, x48: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        y, self.zi = lfilter(self.taps, 1.0, x48.astype(np.float64), zi=self.zi)
        return y[::DECIM].astype(np.float32)


class VoiceEngine:
    def __init__(self, model_path: str = EMB_MODEL, num_threads: int = 2):
        import torch
        torch.set_num_threads(2)
        import sherpa_onnx
        from silero_vad import load_silero_vad

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=model_path, num_threads=num_threads)
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dim = self.extractor.dim
        self.vad = load_silero_vad()
        self._torch = torch

    def embed(self, audio16k: np.ndarray) -> np.ndarray:
        """Embedding ter-normalisasi (unit vector) dari audio float32 mono 16k."""
        s = self.extractor.create_stream()
        s.accept_waveform(SR_MODEL, audio16k)
        s.input_finished()
        emb = np.array(self.extractor.compute(s), dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-9)

    def speech_prob(self, block16k: np.ndarray) -> float:
        """Probabilitas tertinggi 'ada ucapan' di antara chunk 512 sampel."""
        best = 0.0
        with self._torch.no_grad():
            for i in range(0, len(block16k) - VAD_CHUNK + 1, VAD_CHUNK):
                chunk = self._torch.from_numpy(
                    np.ascontiguousarray(block16k[i:i + VAD_CHUNK])).float()
                p = self.vad(chunk, SR_MODEL).item()
                if p > best:
                    best = p
        return best

    def speech_ratio(self, audio16k: np.ndarray) -> float:
        """Porsi chunk 512-sampel yang terdeteksi ucapan (0..1)."""
        self.vad.reset_states()
        hits = 0
        total = 0
        with self._torch.no_grad():
            for i in range(0, len(audio16k) - VAD_CHUNK + 1, VAD_CHUNK):
                chunk = self._torch.from_numpy(
                    np.ascontiguousarray(audio16k[i:i + VAD_CHUNK])).float()
                hits += self.vad(chunk, SR_MODEL).item() >= 0.5
                total += 1
        self.vad.reset_states()
        return hits / total if total else 0.0

    def reset_vad(self) -> None:
        self.vad.reset_states()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
