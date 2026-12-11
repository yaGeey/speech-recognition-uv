"""Loopback-захоплення системного аудіо в окремому потоці."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)


def list_loopback_devices() -> list[str]:
    """Повернути назви доступних loopback-пристроїв."""
    import soundcard as sc

    names: list[str] = []
    for speaker in sc.all_speakers():
        try:
            mic = sc.get_microphone(speaker.name, include_loopback=True)
        except Exception:  # noqa: BLE001 - назва пристрою може не мапитись
            continue
        names.append(mic.name)
    return names


def resolve_loopback_device(device_name: str | None):
    """Знайти loopback-пристрій за назвою або взяти типовий."""
    import soundcard as sc

    if device_name:
        return sc.get_microphone(device_name, include_loopback=True)
    try:
        speaker = sc.default_speaker()
        return sc.get_microphone(speaker.name, include_loopback=True)
    except Exception as exc:
        raise LookupError(
            "Не знайдено типовий loopback-пристрій. "
            "Передайте точну назву через --device. "
            "Список: --list-devices."
        ) from exc


class LoopbackRecorder:
    """Запис аудіо чанками. Один цикл старт/стоп = один потік."""

    def __init__(
        self,
        device,
        samplerate: int = 48_000,
        blocksize: int = 4_800,
    ) -> None:
        self._device = device
        self._samplerate = samplerate
        self._blocksize = blocksize
        self._chunks: list[np.ndarray] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.is_recording:
                logger.warning("Запис уже триває")
                return
            self._chunks = []
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._record_loop,
                name="loopback-recorder",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> np.ndarray | None:
        thread = self._thread
        self._stop_event.set()
        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Потік запису не зупинився за %.1f c", timeout)
        self._thread = None
        if not self._chunks:
            return None
        data = np.concatenate(self._chunks, axis=0)
        self._chunks = []
        return data

    def _record_loop(self) -> None:
        try:
            with self._device.recorder(samplerate=self._samplerate) as rec:
                while not self._stop_event.is_set():
                    chunk = rec.record(numframes=self._blocksize)
                    self._chunks.append(chunk)
        except Exception:
            logger.exception("Помилка під час запису аудіо")
            self._stop_event.set()
        # Невелика пауза, щоб потік встиг коректно вийти з recorder
        time.sleep(0)
