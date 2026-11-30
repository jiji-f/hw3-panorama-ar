# ДЗ 3 — панорама и дополненная реальность

Я собрала панорамы из двух серий фотографий и наложила текстуру на обложку в видео. Алгоритмы, параметры, замеры и команды для воспроизведения описаны в [отчёте](REPORT.md).

## Результаты

- [Основная панорама](out/main/panorama.png) и [плоская версия для сравнения](out/main/panorama-planar.png)
- [Панорама с параллаксом](out/parallax/panorama.png) и [результат OpenCV Stitcher](out/parallax/stitcher-1280.png)
- [AR со сглаживанием](out/ar/ar-0.4.mp4) и [AR без сглаживания](out/ar/ar-1.mp4)

Мои исходники лежат в [data/](data/), контрольные примеры курса — в [sample_data/](sample_data/).

## Запуск

Из корня репозитория:

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q
python panorama.py dlt-check sample_data/case1/correspondences.json
```
