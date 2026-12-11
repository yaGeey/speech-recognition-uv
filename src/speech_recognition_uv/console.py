"""Мінімальний ANSI-вивід для Windows Terminal (без сторонніх залежностей)."""

from __future__ import annotations

import os
import sys

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"


def colors_enabled() -> bool:
    """ANSI-кольори тільки для інтерактивного терміналу й без NO_COLOR."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


def style(text: str, *codes: str) -> str:
    if not codes or not colors_enabled():
        return text
    return f"{''.join(codes)}{text}{_RESET}"


def bold(text: str) -> str:
    return style(text, _BOLD)


def dim(text: str) -> str:
    return style(text, _DIM)


def red(text: str) -> str:
    return style(text, _BOLD, _RED)


def green(text: str) -> str:
    return style(text, _BOLD, _GREEN)


def yellow(text: str) -> str:
    return style(text, _BOLD, _YELLOW)


def cyan(text: str) -> str:
    return style(text, _BOLD, _CYAN)


def overwrite(text: str) -> None:
    """Переписати поточний рядок терміналу, не переводячи курсор на новий."""
    if colors_enabled():
        sys.stdout.write(f"\r\033[2K{text}")
    else:
        sys.stdout.write(text + "\n")
    sys.stdout.flush()


def finish_line(text: str = "") -> None:
    """Замінити поточний рядок тексту на text і завершити рядок."""
    if colors_enabled():
        sys.stdout.write(f"\r\033[2K{text}\n")
    else:
        sys.stdout.write(text + "\n")
    sys.stdout.flush()


def notify_sound() -> None:
    """Короткий системний звук: текст скопійовано в буфер обміну. Best-effort, без падінь."""
    try:
        if sys.platform == "win32":
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        else:
            sys.stdout.write("\a")
            sys.stdout.flush()
    except Exception:  # noqa: BLE001 - звук не повинен ламати роботу
        pass


def _enable_windows_vt() -> None:
    """Увімкнути ANSI у старому консолі Windows (для Terminal і так працює)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except (OSError, AttributeError):
        pass


_enable_windows_vt()
