"""Конфігурація застосунку."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Налаштування запису та розпізнавання."""

    device_name: str | None = None
    """Точна назва пристрою для loopback. None = пристрій за замовчуванням."""
    samplerate: int = 48_000
    """Частота дискретизації запису."""
    hotkey: str = "alt+q"
    """Гаряча клавіша старт/стоп (формат бібліотеки keyboard)."""
    language: str = "uk-UA"
    """Мова для рушія Google. Для локального Parakeet мова фіксована моделлю (українська)."""
    engine: str = "parakeet"
    """Рушій розпізнавання: 'parakeet' (локально, офлайн) або 'google' (Web Speech)."""
    model_dir: str | None = None
    """Шлях до ONNX-моделі Parakeet UK. None = models/ у корені проєкту."""
    provider: str = "cuda"
    """Виконання sherpa-onnx: 'cuda' з автоматичним фолбеком на 'cpu', або одразу 'cpu'."""
    num_threads: int = 8
    """Кількість потоків ONNX (насамперед для CPU-режиму)."""
    block_seconds: float = 0.1
    """Розмір одного чанка запису в секундах."""
    copy_to_clipboard: bool = True
    """Копіювати розпізнаний текст у буфер обміну."""
    sound: bool = True
    """Системний звук після копіювання тексту в буфер обміну."""

    @property
    def blocksize(self) -> int:
        return max(1, int(self.samplerate * self.block_seconds))
