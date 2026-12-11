"""Оркестрація: хоткей старт/стоп, запис, розпізнавання, буфер обміну."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .config import AppConfig
from .console import bold, cyan, dim, finish_line, notify_sound, overwrite, red, yellow
from .recorder import LoopbackRecorder, resolve_loopback_device
from .transcriber import Transcriber, build_transcriber

logger = logging.getLogger(__name__)


class VoiceToTextApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._recorder: LoopbackRecorder | None = None
        self._transcriber: Transcriber | None = None
        self._lock = threading.Lock()
        self._running = True

    def run(self) -> None:
        import keyboard

        try:
            device = resolve_loopback_device(self._config.device_name)
        except Exception as exc:  # noqa: BLE001 - soundcard кидає різні винятки
            logger.error("Не вдалося знайти пристрій: %s", exc)
            print(f"{red('✗')} не знайдено пристрій: {exc}")
            print(dim("  список пристроїв: --list-devices"))
            return

        self._transcriber = build_transcriber(
            self._config.engine,
            language=self._config.language,
            model_dir=self._config.model_dir,
            num_threads=self._config.num_threads,
            provider=self._config.provider,
        )
        transcriber = self._transcriber

        def _preload() -> None:
            try:
                transcriber.load()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Не вдалося завантажити рушій розпізнавання")
                finish_line(f"{red('✗')} не вдалося завантажити рушій: {exc}")
                print(dim("  перший запуск качає модель (~2.5 ГБ) або --engine google"))

        self._recorder = LoopbackRecorder(
            device,
            samplerate=self._config.samplerate,
            blocksize=self._config.blocksize,
        )
        print(bold(cyan("speech-recognition-uv")))
        print(dim(f"  {device.name}"))
        print(dim(f"  {self._config.hotkey} — запис/стоп · Ctrl+C — вихід"))
        print()

        threading.Thread(target=_preload, name="model-preload", daemon=True).start()

        keyboard.add_hotkey(self._config.hotkey, self.toggle)
        try:
            while self._running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            finish_line(dim("зупинено"))
        finally:
            self._running = False
            try:
                if self._recorder is not None and self._recorder.is_recording:
                    self._recorder.stop(timeout=1.0)
            finally:
                keyboard.unhook_all()

    def toggle(self) -> None:
        """Колбек гарячої клавіші: старт або стоп+розпізнавання."""
        with self._lock:
            if self._recorder is None:
                logger.error("Recorder не ініціалізовано")
                return
            if not self._recorder.is_recording:
                self._recorder.start()
                overwrite(f"{red('●')} {bold('Запис')} {dim(f'· {self._config.hotkey} — стоп')}")
            else:
                overwrite(f"{yellow('■')} {bold('Обробка…')}")
                samples = self._recorder.stop()
                # Обробка поза замком, щоб хоткей не блокувався надовго
                threading.Thread(
                    target=self._process_samples,
                    args=(samples,),
                    name="transcribe-worker",
                    daemon=True,
                ).start()

    def _process_samples(self, samples: np.ndarray | None) -> None:
        if samples is None or len(samples) == 0:
            finish_line(f"{yellow('∅')} {dim('порожній запис')}")
            print()
            return
        transcriber = self._transcriber
        try:
            if transcriber is None:
                raise RuntimeError("Рушій розпізнавання не ініціалізовано")
            text = transcriber.transcribe(samples, self._config.samplerate)
        except ValueError:
            finish_line(f"{red('✗')} {dim('не вдалося розпізнати мову')}")
            print()
            return
        except ConnectionError as exc:
            finish_line(f"{red('✗')} {dim(str(exc))}")
            print()
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Загальна помилка розпізнавання")
            finish_line(f"{red('✗')} {dim(str(exc))}")
            print()
            return

        copied = False
        if self._config.copy_to_clipboard:
            try:
                import pyperclip

                pyperclip.copy(text)
                copied = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Не вдалося скопіювати в буфер обміну: %s", exc)
        finish_line(bold(text))
        print()
        if copied and self._config.sound:
            notify_sound()
