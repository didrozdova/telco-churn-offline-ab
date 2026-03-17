# Telco Customer Churn — production-style ML + offline A/B testing

Production-style ML-проект на датасете **Telco Customer Churn**: воспроизводимый пайплайн данных и моделей, отсутствие data leakage, статистически корректное сравнение моделей (bootstrap + permutation), а также интерпретация результатов в бизнес-терминах.

Дополнительная цель проекта — **освоить библиотеку `optbinning`** и реализовать WOE-энкодинг для категориальных признаков в production-пайплайне.

---

## Цели проекта

- Построить полный цикл:
  **data pipeline → EDA → feature engineering → baseline vs candidate models → offline A/B (bootstrap + permutation) → business interpretation**
- Инженерная дисциплина: модульность (`src/`), `Pipeline/ColumnTransformer`, артефакты в `artifacts/`
- Исключить leakage:
  - split фиксируется один раз
  - обучение/подбор делается на train, решение принимается на val
  - test используется **один раз** в конце (final check)
- Обязательная интерпретируемость (логистическая регрессия + прозрачные признаки)

---

## Данные

- Source: Telco Customer Churn (`telco.csv`)
- Preprocessing:
  - `Churn` → 0/1
  - `TotalCharges` → numeric
  - `customerID` удалён
- Split: stratified **70/15/15** (train/val/test)
- Обработанные файлы: `data/processed/{train,val,test}.csv`

---

## Feature Engineering (в пайплайне)

Реализовано как sklearn-трансформер `FeatureEngineering`:

- `monthly_per_tenure = MonthlyCharges / (tenure + 1)`
- `total_residual = TotalCharges - tenure * MonthlyCharges`
- `tenure_bucket` (0–3, 4–6, 7–12, 13–24, 25–48, 49+)
- “No internet service” в сервисных колонках → `NaN` (иерархическая категория)

---

## Модели

### Model A (baseline)
**FeatureEngineering → Preprocessor (OHE) → LogisticRegression**

- Categorical: `OneHotEncoder(handle_unknown="ignore", drop="if_binary")`
- Metrics (validation):
  - ROC-AUC = **0.84773**
  - LogLoss = **0.49768**

Отчёт интерпретации: `reports/model_a_interpretation.md`

### Model B (candidate: WOE + optbinning)
**FeatureEngineering → Preprocessor (WOE top-5 + OHE rest) → LogisticRegression**

- Top-5 категориальных по IV кодируются через WOE (`optbinning`):
  - `Contract`, `OnlineSecurity`, `TechSupport`, `tenure_bucket`, `InternetService`
- Остальные категориальные — OHE (`drop="if_binary"`)
- Metrics (validation):
  - ROC-AUC = **0.84772**
  - LogLoss = **0.49904**

Отчёт интерпретации: `reports/model_b_interpretation.md`

---

## Offline A/B тест (Model B vs Model A) — validation only

Используется paired bootstrap + paired permutation test по двум метрикам: **ROC-AUC** и **LogLoss**.

Результаты (B − A) на validation:

- ΔAUC = **−0.000009**
  - Bootstrap 95% CI: **[−0.00228; 0.00222]**
  - Permutation p-value: **0.992**
- ΔLogLoss = **+0.001353** (хуже)
  - Bootstrap 95% CI: **[−0.00140; 0.00417]**
  - Permutation p-value: **0.342**

**Вывод:** статистически значимого улучшения нет → baseline остаётся Model A.  
Артефакт сравнения: `artifacts/ab_offline/compare_a_vs_b.json`

---

## Финальная оценка (test, one-shot)

Test используется **один раз** после выбора финальной модели (Model A).

- Model A (test):
  - ROC-AUC = **0.84389**
  - LogLoss = **0.47761**
  - n_test = 1057

Артефакт: `artifacts/final/test_metrics.json`

---

## Почему Model B не улучшила baseline (Model A)

Model B (WOE для top-5 категориальных) дала практически нулевую разницу по ROC-AUC и хуже LogLoss на валидации.  
Bootstrap 95% CI для ΔAUC/ΔLogLoss пересекают 0, а permutation p-values высокие — статистически значимого улучшения нет.  
Вероятно, baseline OHE + регуляризованная логистическая регрессия уже хорошо захватывает категориальные эффекты, а WOE-сжатие не добавляет нового сигнала (и частично теряет детализацию).

---

## Структура проекта
data/
processed/ (train/val/test)
src/
features/ (feature_engineering.py, woe.py)
preprocessing/ (pipeline.py, pipeline_b.py)
models/ (model_a.py, model_b.py)
evaluation/
compare_models.py
interpret_model_a.py
interpret_model_b.py
evaluate_on_test.py
artifacts/
model_a/
model_b/
ab_offline/
final/
reports/
model_a_interpretation.md
model_b_interpretation.md


---

## Как воспроизвести

### 1) Окружение
Рекомендуется Python 3.12 + venv.

```bash
py -3.12 -m venv .venv
# Windows:
.\.venv\Scripts\activate
python -m pip install -r requirements-lock.txt
```

### 2) Обучение и артефакты
python -m src.train_a
python -m src.train_b
python -m evaluation.compare_models
python -m evaluation.evaluate_on_test

**Артефакты**

- `pipeline.joblib` — production-ready sklearn pipeline
- `val_proba.npy`, val_y.npy — предсказания и таргет для offline A/B
- `compare_a_vs_b.json` — bootstrap CI + permutation p-values
- `test_metrics.json` — one-shot финальная оценка на test

**Tech stack**
- Python, NumPy, Pandas
- scikit-learn (Pipeline, ColumnTransformer, LogisticRegression)
- optbinning (WOE / binning)
- joblib (artifact serialization)
