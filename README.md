# Лабораторная работа № 3 — Разработка генеративной модели (Transformer)

Репозиторий содержит самостоятельную реализацию авторегрессионной языковой модели архитектуры **Decoder-only Transformer (`MiniGPT`)** на PyTorch с нуля, сравнительный эксперимент с **Transfer Learning (`distilgpt2`)** на датасете `roneneldan/TinyStories`, а также инструменты оценки стратегий декодирования и визуализации.

## Структура проекта

- `src/config.py` — конфигурации датасета, архитектуры, обучения и стратегий декодирования.
- `src/data.py` — загрузка `roneneldan/TinyStories` (разделение по документам `train`/`validation`), BPE-токенизация (`distilgpt2`), формирование окон контекста `T = 256` и сбор статистики корпуса.
- `src/model.py` — реализация `MiniGPT` с нуля на базовых слоях PyTorch (`MultiHeadCausalSelfAttention` с явной маской причинности, Pre-LN `TransformerBlock`, `FeedForward`, weight tying).
- `src/generate.py` — стратегии декодирования (`greedy`, `temperature`, `top-k`, `top-p`), расчёт `distinct-1/2/3` и проверка 6-граммного копирования из обучающего корпуса.
- `src/train_scratch.py` — обучение `MiniGPT` (AdamW, warmup + cosine LR, gradient clipping, AMP fp16, чекпоинты) + диагностический прогон при завышенном LR.
- `src/train_transfer.py` — zero-shot оценка и fine-tuning `distilgpt2` на идентичном разбиении и протоколе валидации.
- `src/evaluate_and_plot.py` — оценка стратегий декодирования, построение графиков (`results/plots/`) и экспорт сводки (`results/report_summary.json`, `results/report_summary.md`).
- `run_all.py` — единая точка запуска этапов (`--stage all|scratch|transfer|eval`, `--smoke-test`).
- `AI_lab3_colab.ipynb` — готовый ноутбук для запуска в Google Colab (GPU Tesla T4).

## Запуск в Google Colab (T4 GPU)

1. Загрузите папку `AI_lab3` в репозиторий GitHub (например, `AI_lab3`) или откройте `AI_lab3_colab.ipynb` в Google Colab.
2. Выберите среду выполнения **T4 GPU**.
3. Выполните ячейки ноутбука по порядку (~10–12 минут суммарно).
4. Скачайте сформированный архив `results_for_report.zip` (графики + логи + сводка для отчёта).

## Быстрый запуск из терминала

```bash
pip install -r requirements.txt
python run_all.py --stage all
```

Для проверки пайплайна за ~1 минуту:

```bash
python run_all.py --smoke-test
```
