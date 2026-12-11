# speech-recognition-uv

Переписаний під [uv](https://docs.astral.sh/uv/) варіант `astolfo/speech recognition.py`:
захоплення **системного аудіо** (WASAPI loopback) по хоткею → локальне розпізнавання
**Parakeet UK** (sherpa-onnx, офлайн) → копіювання тексту в буфер обміну.
Як фолбек доступний хмарний Google Speech Recognition (`--engine google`).

Що змінено порівняно з оригіналом:

- ❌ прибрано глобальні змінні, нескінченний фоновий потік і `scipy` (WAV пишеться через stdlib `wave`);
- ✅ `LoopbackRecorder` — один цикл старт/стоп = один потік, зупинка через `threading.Event`;
- ✅ транскрибація у фоновому воркері, хоткей не блокується;
- ✅ `AppConfig` + CLI-аргументи замість захардкоджених `DEVICE_NAME` / `alt+q` / `uk-UA`;
- ✅ `--list-devices`, `--device`, `--samplerate`, `--hotkey`, `--lang`, `--no-clipboard`;
- ✅ локальний рушій `--engine parakeet` (типовий): ONNX-модель Parakeet TDT 0.6B v3 із
  українським файнтюном ihnatov-yuri, прогрів у фоні при старті, сегментація довгого аудіо;
- ✅ `--engine google` — старий хмарний шлях як фолбек, `--model-dir`, `--provider`;
- ✅ логування замість голих `print` для помилок, типізація, `ruff`.

## Вимоги

- Windows + Python 3.13 (`.python-version`)
- `uv` встановлений
- Для `keyboard` на Windows: запуск терміналу з правами, що дозволяють глобальні хоткеї

## Швидкий старт

```powershell
cd C:\Users\LEGION\PycharmProjects\speech-recognition-uv
uv sync
uv run start --list-devices
uv run start --device "Динамики (HyperX Cloud Revolver)"
```

`start` — короткий аліас (повна назва: `uv run speech-recognition-uv`).

Або через модуль:

```powershell
uv run python -m speech_recognition_uv --help
```

> ⚠️ Поки застосунок запущений, не виконуй в іншому терміналі `uv run` / `uv sync`
> для цього проєкту — перевстановлення поверх живого процесу ламає numpy
> (Windows тримає `.pyd`-файли). Спочатку `Ctrl+C`, потім sync.

## Змінні оточення

| Змінна | Призначення |
|---|---|
| `LOOPBACK_DEVICE` | Назва пристрою за замовчуванням (те саме, що `--device`) |
| `LOCAL_ASR_ENGINE` | Рушій розпізнавання: `parakeet` (типовий) або `google` |
| `LOCAL_ASR_MODEL_DIR` | Шлях до ONNX-моделі Parakeet UK (типово `models/` у проєкті) |

## Використання

Перший запуск із локальним рушієм один раз скачає ONNX-модель (~2.5 ГБ) із Hugging Face
у `models/parakeet-tdt-0.6b-v3-uk-fp32-onnx` і завантажить її у фоні при старті застосунку.
За замовчуванням використовується **готове CUDA-колесо sherpa-onnx** `2.0.4+cuda12.cudnn9`
(зібране k2-fsa, Windows CPython 3.13; закріплене прямим URL у `[tool.uv.sources]`),
a CUDA-runtime DLL (cuBLAS, cuDNN 9, cuFFT...) приїжджають pip-пакетами `nvidia-*-cu12`
і реєструються в коді (`_register_cuda_dll_dirs`) — системний CUDA toolkit не потрібен,
достатньо драйвера NVIDIA. Заміри на RTX 3060 Laptop: 10 с аудіо ≈ 0.3 с, 58 с ≈ 0.9 с
(на CPU було ≈ 2 с і ≈ 15 с відповідно). Якщо CUDA недоступна — автоматичний фолбек на CPU,
примусово CPU: `--provider cpu`. Для хмарного фолбеку: `--engine google`.
Після копіювання тексту в буфер обміну грає системний звук (вимкнення: `--no-sound`).

1. Запустіть команду вище.
2. Натисніть `Alt+Q` — почнеться запис системного аудіо.
3. Натисніть `Alt+Q` ще раз — запис зупиниться, текст розпізнається і скопіюється в буфер обміну.
4. `Ctrl+C` — вихід.

## Структура

```text
src/speech_recognition_uv/
  __init__.py      # публічний API (main)
  __main__.py      # python -m speech_recognition_uv
  cli.py           # argparse + точка входу
  config.py        # AppConfig (dataclass)
  recorder.py      # LoopbackRecorder, resolve/list devices
  transcriber.py   # ParakeetTranscriber (sherpa-onnx) / GoogleTranscriber, завантаження моделі
  app.py           # VoiceToTextApp: хоткей + оркестрація
```

## Оригінал

`../astolfo/speech recognition.py` — залишено без змін як референс.
