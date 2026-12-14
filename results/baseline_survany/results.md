# Пилотная оценка replay

Reference: `survany`. Общий threshold **0.45**, K/N **3/5**; 2 Hz, re-arm 10.
Config SHA-256: `12f1575716e83f8973c0b9251c57a3afe8eabd4d7032e0d6516e4fdb26eb15f5`.

**Задержка: не измерено. Event recall: не измерено без интервалов событий/onset.**
В таблице recall proxy = доля положительных клипов хотя бы с одной тревогой. Тревога до появления дыма может дать ложный успех этого proxy. Misses также относятся к клипам.

Calibration target proxy recall ≥0.90: достигнут.
При равенстве числа ложных событий выбран меньший threshold; tie-break по задержке пропущен.
Настройка общая для всех моделей, выбрана только по calibration reference.

Alarms/hour рассчитаны только на полностью просмотренных realtime-негативах с полным логом. Число допустимых клипов и часов приведено рядом; это может быть подмножество строки.

## survany — test

| Срез | Клипы / группы сцен | Ложные события | Негативы с тревогой | Positive hits / n | Recall proxy | Misses proxy | Alarms/hour | Допущено негативов / часы |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Все | 24 / 19 | 7 | 6/15 | 9/9 | 1.000 | 0 | не измерено | 0 / 0.00000 |
| пар (proxy) | 3 / 3 | 3 | 3/3 | 0/0 | — | 0 | не измерено | 0 / 0.00000 |
| облака | 4 / 4 | 0 | 0/4 | 0/0 | — | 0 | не измерено | 0 / 0.00000 |
| общие негативы | 5 / 3 | 1 | 1/5 | 0/0 | — | 0 | не измерено | 0 / 0.00000 |
| дым | 8 / 6 | 0 | 0/0 | 8/8 | 1.000 | 0 | не измерено | 0 / 0.00000 |
| белый дым (описательно) | 1 / 1 | 0 | 0/0 | 1/1 | 1.000 | 0 | не измерено | 0 / 0.00000 |
| туман | 3 / 3 | 3 | 2/3 | 0/0 | — | 0 | не измерено | 0 / 0.00000 |
| выхлоп (описательно) | 0 / 0 | 0 | 0/0 | 0/0 | — | 0 | не измерено | 0 / 0.00000 |

Фиксированное сравнение временного фильтра при общем threshold (test, без выбора по test):

| K/N | Ложные события | Positive hits / n | Misses proxy |
|---|---:|---:|---:|
| 1/1 | 10 | 9/9 | 0 |
| 3/5 | 7 | 9/9 | 0 |

Описательная кривая M подряд при общем threshold; пропуск/отрицательный кадр прерывает серию.
M/2 — номинальное окно; (M−1)/2 — интервал между первым и последним отсчётом. Это не задержка обнаружения.
Алгоритм Bosch не воспроизводится: Smoke Verification time в AVIOTEC 8000i IR User manual (F.01U.414.168, 2023.10), стр. 44 — 4–30 с, по умолчанию 10 с. Короткие ролики (<10 с) при M=20 тревогу дать не могут.

| M | Окно, с | Интервал отсчётов, с | Ложные события | Негативы с тревогой | Positive hits / n | Misses proxy | Alarms/hour |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 | 0.0 | 10 | 8/15 | 9/9 | 0 | не измерено |
| 3 | 1.5 | 1.0 | 7 | 6/15 | 9/9 | 0 | не измерено |
| 5 | 2.5 | 2.0 | 5 | 5/15 | 8/9 | 1 | не измерено |
| 8 | 4.0 | 3.5 | 3 | 3/15 | 8/9 | 1 | не измерено |
| 20 | 10.0 | 9.5 | 2 | 2/15 | 7/9 | 2 | не измерено |

## Вторичный отчёт: индивидуальная calibration

Для каждой модели та же calibration, сетка и правило выбора. Настройки зафиксированы до test. Основное сравнение выше сохраняет общие threshold и K/N. Здесь могут изменяться оба параметра; этот отчёт сам по себе не доказывает улучшение различающей способности.

| Модель | Threshold | K/N | Cal target ≥0.90 | Test FA | Negative x/n | Positive x/n | Misses proxy | Alarms/hour |
|---|---:|---|---|---:|---:|---:|---:|---:|
| survany | 0.45 | 3/5 | True | 7 | 6/15 | 9/9 | 0 | не измерено |

Индивидуальная calibration — test по срезам (малые группы описательные):

| Модель | Срез | Клипы / сцены | FA | Negative x/n | Positive x/n | Misses proxy | Alarms/hour |
|---|---|---:|---:|---:|---:|---:|---:|
| survany | пар (proxy) | 3 / 3 | 3 | 3/3 | 0/0 | 0 | не измерено |
| survany | облака | 4 / 4 | 0 | 0/4 | 0/0 | 0 | не измерено |
| survany | общие негативы | 5 / 3 | 1 | 1/5 | 0/0 | 0 | не измерено |
| survany | дым | 8 / 6 | 0 | 0/0 | 8/8 | 0 | не измерено |
| survany | белый дым | 1 / 1 | 0 | 0/0 | 1/1 | 0 | не измерено |
| survany | туман | 3 / 3 | 3 | 2/3 | 0/0 | 0 | не измерено |
| survany | выхлоп | 0 / 0 | 0 | 0/0 | 0/0 | 0 | не измерено |

## Ограничения

- Exploratory pilot: clip labels do not establish event intervals or onset.
- event_recall is null; event_recall_clip_proxy is descriptive only and drives provisional calibration.
- Unknown/unreviewed timebases excluded from formal alarms/hour; delay is not measured.
- Single model-reference calibration shared by all models; no model-specific tuning on test.
- Secondary individual calibration uses the same calibration rows/rule; both threshold and K/N may differ.
- Consecutive-positive curves are descriptive only, not a reconstruction of Bosch verification logic.
- M/2 is nominal sample-window duration; first-to-last positive sample span is (M-1)/2, not detection delay.
- Cross-category scenes use joint strata to avoid leakage; singleton strata are test-only.
- Fewer than three scene groups in a slice is descriptive, not generalisable.
- NMS cannot be undone from filtered detections; presence-of-smoke uses strongest retained score.
- Times are taken from the log; actual source PTS/acquisition speed cannot be independently verified here.
