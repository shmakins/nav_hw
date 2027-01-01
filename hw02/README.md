# NAVIGATION-SYSTEM-ENGINEERING
# Домашнє завдання: IMU, фільтр Калмана, монокулярна VO

Два базові скрипти для ДЗ з лекцій 6–8 (фільтрація, sensor fusion, візуальна навігація).
Скрипти є стартовою точкою. Фільтр Калмана та аналіз студенти пишуть самостійно.

## Вимоги

Python 3.9+ та пакети:

    pip install numpy pandas matplotlib opencv-python pyyaml

## Дані

Використовуємо послідовності EuRoC MAV з ETH Zürich:
https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f

Потрібні послідовності `V1_01_easy` і `V2_01_easy`. Для монокулярної частини використовуємо
лише `cam0`. Датасет не входить до репозиторію, завантажте його самостійно.

Очікувана структура:

    data/
      V1_01_easy/mav0/
        imu0/data.csv
        state_groundtruth_estimate0/data.csv
        cam0/data.csv, cam0/data/, cam0/sensor.yaml
      V2_01_easy/mav0/
        ...

## Запуск

    python imu_fusion.py --mav0 data/V1_01_easy/mav0
    python mono_vo.py --mav0 data/V1_01_easy/mav0
    python kalman_filter.py --mav0 data/V1_01_easy/mav0

Додаткові параметри: `--max-time` (за замовчуванням 25 с), `--out-dir` (де зберігати графіки).

## Що виводять скрипти

`imu_fusion.py` друкує ATE і RPE для чистого IMU та для IMU з корекцією.
`mono_vo.py` друкує масштабний коефіцієнт Sim(3) вирівнювання, ATE після вирівнювання
та середню кількість RANSAC-інлаєрів.
`kalman_filter.py` друкує ATE і RPE із застосуванням фільтра Калмана

## Важливо

- Вимірювання "GNSS" у `imu_fusion.py` та `kalman_filter.py` є симуляцією: ground truth плюс гаусів шум 0.10 м
  раз на 0.5 с.
- Монокулярна траєкторія визначена з точністю до масштабу, тому порівняння з GT робиться після
  Sim(3) вирівнювання. Масштабний коефіцієнт не має бути точно 1.
- Скрипти спрощені. Частина, що потребує уваги, описана в ТЗ.
- Дерево файлів не є фіксованим, а тільки демонстративним варіантом.

