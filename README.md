# Voice conversion with factorized optimal transport

В `mkl-vc` находится исходный код MKL-VC, в `analysis` — исследования свойств
эмбеддингов и способов группировки координат.

Дополнительный эксперимент **hybrid_w16**: подбор корреляционных пар внутри
групп соседних координат по стандартному отклонению. Завершённое сравнение на
100 парах LibriSpeech test-clean, таблицы и ограничения:
[результаты hybrid_w16](analysis/results/hybrid_w16/README.md).

Готовый Colab-ноутбук с сохранёнными результатами:
[hybrid_pairing_experiment.ipynb](analysis/notebooks/hybrid_pairing_experiment.ipynb).

Новый способ группировки совместим с существующим `analysis/mkl.py`.
Численные проверки без GPU и весов моделей, в окружении с NumPy:

```bash
python -m unittest discover -s tests -v
```
