"""Розпізнавання мови: локальний Parakeet UK (sherpa-onnx) або Google Web Speech."""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR = 16_000
"""Частота, яку очікує локальна модель (16 кГц моно)."""

MODEL_REPO = "mapinin/parakeet-tdt-0.6b-v3-uk-fp32-onnx"
"""HF-репозиторій з ONNX-експортом ihnatov-yuri/parakeet-tdt-0.6b-v3-uk."""

MODEL_FILES = (
    "encoder.onnx",
    "encoder.weights",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
)


class Transcriber(Protocol):
    """Спільний інтерфейс рушіїв розпізнавання."""

    def load(self) -> None:
        """Підготувати рушій до роботи (для локального — завантажити модель)."""
        ...

    def transcribe(self, samples: np.ndarray, samplerate: int) -> str:
        """Розпізнати аудіосемпли. Кидає ValueError, якщо мову не розпізнано."""
        ...


def default_model_dir() -> Path:
    """Типовий шлях до локальної моделі: models/ у корені проєкту."""
    return Path(__file__).resolve().parents[2] / "models" / "parakeet-tdt-0.6b-v3-uk-fp32-onnx"


_CUDA_DLL_PACKAGES = (
    "nvidia.cuda_runtime",
    "nvidia.cublas",
    "nvidia.cudnn",
    "nvidia.cuda_nvrtc",
    "nvidia.cufft",
    "nvidia.curand",
    "nvidia.nvjitlink",
)


def _register_cuda_dll_dirs() -> None:
    """Додати bin-директорії pip-пакетів nvidia-*/ (cuBLAS, cuDNN, cuFFT...) у пошук DLL.

    CUDA-колесо sherpa-onnx не бандлить CUDA-runtime DLL, а системний CUDA toolkit
    не потрібен: DLL приїжджають із pip-пакетами nvidia-*-cu12. Нативний код
    onnxruntime шукає залежні DLL провайдера через PATH, тому додаємо і туди,
    і через os.add_dll_directory.
    """
    dirs: list[str] = []
    for pkg in _CUDA_DLL_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        bin_dir = Path(list(spec.submodule_search_locations)[0]) / "bin"
        if bin_dir.is_dir():
            dirs.append(str(bin_dir))
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                logger.debug("Не вдалося зареєструвати DLL-директорію %s", bin_dir)
    if dirs:
        os.environ["PATH"] = ";".join(dirs) + ";" + os.environ.get("PATH", "")


def ensure_model_downloaded(model_dir: Path) -> Path:
    """Скачати відсутні файли моделі з Hugging Face у model_dir."""
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if not missing:
        return model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    show_progress = sys.stdout.isatty()
    for name in missing:
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{name}"
        dest = model_dir / name
        tmp = model_dir / (name + ".part")
        if show_progress:
            print(f"\r  завантаження {name}…", end="", flush=True)
        with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:  # noqa: S310 - фіксований HF URL
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            reported = 0
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
                done += len(chunk)
                if total and show_progress:
                    pct = done * 100 // total
                    if pct >= reported + 10:
                        reported = pct
                        print(f"\r  завантаження {name}: {pct}%", end="", flush=True)
        tmp.replace(dest)
        if show_progress:
            print()
    logger.debug("Модель завантажена у %s", model_dir)
    return model_dir


def samples_to_wav(samples: np.ndarray, samplerate: int) -> io.BytesIO:
    """Конвертувати float32/float64 семпли [-1, 1] у 16-бітний WAV у пам'яті."""
    mono_or_stereo = np.asarray(samples)
    if mono_or_stereo.ndim == 1:
        mono_or_stereo = mono_or_stereo[:, np.newaxis]
    clipped = np.clip(mono_or_stereo, -1.0, 1.0)
    pcm16 = (clipped * 32767).astype(np.int16)

    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav:
        wav.setnchannels(pcm16.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(pcm16.tobytes())
    wav_io.seek(0)
    return wav_io


def transcribe_wav(wav_io: io.BytesIO, language: str = "uk-UA") -> str:
    """Розпізнати мову з WAV-потоку через Google Web Speech. Кидає ValueError/ConnectionError."""
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.AudioFile(wav_io) as source:
        audio_data = recognizer.record(source)
    try:
        return recognizer.recognize_google(  # pyright: ignore[reportAttributeAccessIssue] - стабів у SpeechRecognition нема
            audio_data, language=language
        )
    except sr.UnknownValueError as exc:
        raise ValueError("Не вдалося розпізнати мову") from exc
    except sr.RequestError as exc:
        raise ConnectionError(f"Помилка сервісу Google Speech Recognition: {exc}") from exc


class GoogleWebSpeechTranscriber:
    """Фолбек через безкоштовний Google endpoint (SpeechRecognition)."""

    def __init__(self, language: str = "uk-UA") -> None:
        self._language = language

    def load(self) -> None:
        pass

    def transcribe(self, samples: np.ndarray, samplerate: int) -> str:
        return transcribe_wav(samples_to_wav(samples, samplerate), language=self._language)


def _to_mono_16k(samples: np.ndarray, samplerate: int) -> np.ndarray:
    """Звести аудіо до моно float32 [-1, 1] і пересемплювати в 16 кГц."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = np.clip(arr, -1.0, 1.0)
    if samplerate == TARGET_SR or len(arr) == 0:
        return arr
    n_new = max(1, round(len(arr) * TARGET_SR / samplerate))
    new_pos = np.linspace(0, len(arr) - 1, n_new)
    return np.interp(new_pos, np.arange(len(arr)), arr).astype(np.float32)


def _split_chunks(samples: np.ndarray, *, max_seconds: float = 60.0) -> list[np.ndarray]:
    """Розбити довге аудіо на шматки ≤ max_seconds, ріжучи в найтихішому місці (±10 с від межі).

    Енкодер Parakeet використовує full attention: пам'ять росте з довжиною аудіо,
    тож довгі записи декодуємо частинами.
    """
    max_len = int(max_seconds * TARGET_SR)
    if len(samples) <= max_len:
        return [samples]
    frame = TARGET_SR // 2
    search = 10 * TARGET_SR
    step = TARGET_SR // 10
    chunks: list[np.ndarray] = []
    start = 0
    while len(samples) - start > max_len:
        nominal = start + max_len
        lo = max(start + frame, nominal - search)
        hi = min(len(samples) - frame, nominal + search)
        best_at, best_energy = nominal, None
        pos = lo
        while pos <= hi:
            energy = float(np.mean(np.abs(samples[pos : pos + frame])))
            if best_energy is None or energy < best_energy:
                best_at, best_energy = pos, energy
            pos += step
        chunks.append(samples[start:best_at])
        start = best_at
    chunks.append(samples[start:])
    return chunks


class ParakeetTranscriber:
    """Локальне розпізнавання української через sherpa-onnx (Parakeet TDT 0.6B v3 UK)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        num_threads: int = 8,
        provider: str = "cuda",
    ) -> None:
        self._model_dir = Path(model_dir)
        self._num_threads = num_threads
        self._provider = provider
        self._recognizer = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Завантажити модель один раз і прогріти її коротким сінгоном тиші."""
        with self._lock:
            if self._recognizer is not None:
                return
            started = time.monotonic()
            ensure_model_downloaded(self._model_dir)
            if self._provider != "cpu":
                _register_cuda_dll_dirs()
            import sherpa_onnx

            if self._provider != "cpu" and "cuda" not in sherpa_onnx.__version__:
                logger.warning(
                    "Запрошено provider=%s, але зібрано sherpa-onnx %s без CUDA: буде CPU",
                    self._provider,
                    sherpa_onnx.__version__,
                )

            def create(provider: str):
                return sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(self._model_dir / "encoder.onnx"),
                    decoder=str(self._model_dir / "decoder.onnx"),
                    joiner=str(self._model_dir / "joiner.onnx"),
                    tokens=str(self._model_dir / "tokens.txt"),
                    model_type="nemo_transducer",
                    decoding_method="greedy_search",
                    num_threads=self._num_threads,
                    provider=provider,
                )

            try:
                self._recognizer = create(self._provider)
            except Exception as exc:  # noqa: BLE001 - фолбек на CPU, якщо CUDA-білду нема
                if self._provider == "cpu":
                    raise
                logger.warning(
                    "Не вдалося створити recognizer з provider=%r (%s), пробую cpu",
                    self._provider,
                    exc,
                )
                self._provider = "cpu"
                self._recognizer = create("cpu")
            # Прогрів: перший decode ініціалізує всі шляхи графу.
            self._decode_chunk(np.zeros(TARGET_SR // 2, dtype=np.float32))
            logger.debug(
                "Локальну модель завантажено за %.1f с (provider=%s, sherpa-onnx %s)",
                time.monotonic() - started,
                self._provider,
                sherpa_onnx.__version__,
            )

    def transcribe(self, samples: np.ndarray, samplerate: int) -> str:
        self.load()
        mono = _to_mono_16k(samples, samplerate)
        if len(mono) == 0:
            raise ValueError("Не вдалося розпізнати мову")
        texts: list[str] = []
        with self._lock:
            for chunk in _split_chunks(mono):
                text = self._decode_chunk(chunk)
                if text:
                    texts.append(text)
        result = " ".join(texts).strip()
        if not result:
            raise ValueError("Не вдалося розпізнати мову")
        return result

    def _decode_chunk(self, chunk: np.ndarray) -> str:
        recognizer = self._recognizer
        if recognizer is None:
            raise RuntimeError("Локальну модель не завантажено")
        stream = recognizer.create_stream()
        stream.accept_waveform(
            sample_rate=TARGET_SR,
            waveform=np.ascontiguousarray(chunk, dtype=np.float32).tolist(),
        )
        recognizer.decode_stream(stream)
        return stream.result.text.strip()


def build_transcriber(
    engine: str,
    *,
    language: str = "uk-UA",
    model_dir: str | Path | None = None,
    num_threads: int = 8,
    provider: str = "cuda",
) -> Transcriber:
    """Створити рушій розпізнавання за назвою ('parakeet' або 'google')."""
    if engine == "parakeet":
        return ParakeetTranscriber(
            Path(model_dir) if model_dir else default_model_dir(),
            num_threads=num_threads,
            provider=provider,
        )
    if engine == "google":
        return GoogleWebSpeechTranscriber(language=language)
    raise ValueError(f"Невідомий рушій розпізнавання: {engine!r} (доступні: parakeet, google)")
