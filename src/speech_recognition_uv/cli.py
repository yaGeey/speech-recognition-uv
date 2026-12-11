"""CLI-точка входу."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from .app import VoiceToTextApp
from .config import AppConfig
from .console import dim, red


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speech-recognition-uv",
        description="Захоплення системного аудіо (loopback) - розпізнавання - буфер обміну.",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("LOOPBACK_DEVICE"),
        help="Точна назва пристрою (змінна LOOPBACK_DEVICE). Без значення — типовий.",
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="Показати loopback-пристрої та вийти."
    )
    parser.add_argument(
        "--samplerate", type=int, default=48_000, help="Частота дискретизації (за замовч. 48000)."
    )
    parser.add_argument(
        "--hotkey", default="alt+q", help="Гаряча клавіша старт/стоп (за замовч. alt+q)."
    )
    parser.add_argument(
        "--lang",
        default="uk-UA",
        help="Мова для --engine google (за замовч. uk-UA). Parakeet — українська фіксована.",
    )
    parser.add_argument(
        "--engine",
        choices=["parakeet", "google"],
        default=os.environ.get("LOCAL_ASR_ENGINE", "parakeet"),
        help="Рушій розпізнавання (за замовч. parakeet — локально, офлайн; env LOCAL_ASR_ENGINE).",
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("LOCAL_ASR_MODEL_DIR"),
        help="Шлях до ONNX-моделі Parakeet UK (за замовч. models/; env LOCAL_ASR_MODEL_DIR).",
    )
    parser.add_argument(
        "--provider",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Виконання локальної моделі (за замовч. cuda з фолбеком на cpu).",
    )
    parser.add_argument(
        "--no-clipboard", action="store_true", help="Не копіювати текст у буфер обміну."
    )
    parser.add_argument(
        "--no-sound", action="store_true", help="Без системного звуку після копіювання."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Детальні логи.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.list_devices:
        from .recorder import list_loopback_devices

        try:
            devices = list_loopback_devices()
        except Exception as exc:  # noqa: BLE001
            print(f"{red('✗')} не вдалося перелічити пристрої: {exc}", file=sys.stderr)
            return 1
        if not devices:
            print(dim("loopback-пристрої не знайдено"))
        for name in devices:
            print(f"{dim('-')} {name}")
        return 0

    config = AppConfig(
        device_name=args.device,
        samplerate=args.samplerate,
        hotkey=args.hotkey,
        language=args.lang,
        engine=args.engine,
        model_dir=args.model_dir,
        provider=args.provider,
        copy_to_clipboard=not args.no_clipboard,
        sound=not args.no_sound,
    )
    VoiceToTextApp(config).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
