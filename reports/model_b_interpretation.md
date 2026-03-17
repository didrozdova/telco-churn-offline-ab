# Интерпретация Model B (LogReg + WOE(top-5) + OHE(остальные))

**Модель:** FeatureEngineering → ColumnTransformer  
- Numeric: imputer(median) + scaler  
- WOE: `WOEEncoder` для top-5 категориальных признаков по IV  
- OHE: imputer(most_frequent) + OneHotEncoder(drop="if_binary") для остальных  
→ LogisticRegression (class_weight="balanced")

---

## Качество на валидации
Из `artifacts/model_b/metrics.json`:
- ROC-AUC = **0.84772**
- LogLoss = **0.49904**

---

## Сравнение с бейзлайном Model A (offline A/B на валидации)
Из `artifacts/ab_offline/compare_a_vs_b.json`:

- ΔAUC (B − A) = **−0.000009**
  - Bootstrap 95% CI: **[−0.00228; 0.00222]**
  - Permutation p-value: **0.992**
- ΔLogLoss (B − A) = **+0.001353** (хуже)
  - Bootstrap 95% CI: **[−0.00140; 0.00417]**
  - Permutation p-value: **0.342**

**Вывод:** Model B **не даёт статистически значимого улучшения** по сравнению с Model A на валидации. Бейзлайн остаётся Model A.

---

## Как устроено кодирование признаков

### WOE-признаки (top-5 по IV на train)
Из `artifacts/model_b/columns.json` и `iv_summary.csv`:

1) `Contract` (IV = 1.2319)  
2) `OnlineSecurity` (IV = 0.7480)  
3) `TechSupport` (IV = 0.7277)  
4) `tenure_bucket` (IV = 0.6946)  
5) `InternetService` (IV = 0.6375)

### OHE-признаки (остальные категориальные)
`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
`OnlineBackup`, `DeviceProtection`, `StreamingTV`, `StreamingMovies`, `PaperlessBilling`,
`PaymentMethod`.

---

## Топ коэффициентов (по |coef|)
Из `artifacts/model_b/interpret_model_b.csv` (top-20):

### WOE-фичи (компактные скоринговые признаки)
- `woe__InternetService` coef **−0.639**, OR 0.528  
- `woe__tenure_bucket` coef **−0.599**, OR 0.550  
- `woe__Contract` coef **−0.503**, OR 0.605  
- `woe__OnlineSecurity` coef **−0.249**, OR 0.780  
- `woe__TechSupport` coef **−0.202**, OR 0.817  

### OHE-фичи (примеры)
- `PaperlessBilling_Yes` coef **+0.387**, OR 1.472  
- `StreamingMovies_Yes` coef **+0.355**, OR 1.426  
- `MultipleLines_No` coef **−0.270**, OR 0.764  
- `Dependents_Yes` coef **−0.248**, OR 0.780  
- `PaymentMethod_Electronic check` coef **+0.175**, OR 1.192  

### Числовой engineered признак
- `monthly_per_tenure` coef **+0.257**, OR 1.293  
  (рост на 1σ → примерно +29% к odds churn)

> Примечание: WOE сам по себе отражает связь бин/категории с churn в терминах log-odds. Знак коэффициента логрегрессии показывает, усиливает ли модель вклад WOE (при данной конвенции знаков).

---

## WOE: разбор биннинг-таблиц (train)

Ниже — ключевые паттерны по таблицам WOE для top-5 признаков.

### 1) Contract
Из `woe_tables/Contract.csv`:

- **Two year**: churn rate 0.030, WOE **+2.451** (защищает)
- **One year**: churn rate 0.109, WOE **+1.080** (защищает)
- **Month-to-month**: churn rate 0.429, WOE **−0.731** (высокий риск)

**Интерпретация:** долгосрочные контракты резко снижают риск; помесячный контракт — самый рискованный.

### 2) InternetService
Из `woe_tables/InternetService.csv`:

- **No**: churn rate 0.069, WOE **+1.579** (низкий риск)
- **DSL**: churn rate 0.192, WOE **+0.421** (умеренный риск)
- **Fiber optic**: churn rate 0.418, WOE **−0.689** (высокий риск)

**Интерпретация:** сегмент Fiber optic связан с заметно более высоким churn.

### 3) OnlineSecurity
Из `woe_tables/OnlineSecurity.csv`:

- **Yes**: churn rate 0.147, WOE **+0.741** (защищает)
- **No**: churn rate 0.420, WOE **−0.697** (высокий риск)
- **Missing** (в основном “No internet service”): churn rate 0.069, WOE **+1.579** (низкий риск)

**Интерпретация:** наличие OnlineSecurity снижает churn, отсутствие — повышает. Missing ведёт себя как “нет интернета” (низкий риск).

### 4) TechSupport
Из `woe_tables/TechSupport.csv`:

- **Yes**: churn rate 0.154, WOE **+0.687** (защищает)
- **No**: churn rate 0.419, WOE **−0.693** (высокий риск)
- **Missing** (нет интернета): churn rate 0.069, WOE **+1.579** (низкий риск)

**Интерпретация:** TechSupport — удерживающий фактор; отсутствие поддержки — сильный сигнал риска.

### 5) tenure_bucket
Из `woe_tables/tenure_bucket.csv`:

- **49+**: churn rate 0.101, WOE **+1.163** (низкий риск)
- **0–3**: churn rate 0.560, WOE **−1.261** (очень высокий риск)
- В целом риск уменьшается с ростом tenure.

**Интерпретация:** churn концентрируется среди новых клиентов, “длинные” клиенты более стабильны.

---

## Ключевые выводы
- WOE подтверждает основные драйверы churn из EDA: **контракт, стадия жизни клиента (tenure), тип интернета**.
- **OnlineSecurity/TechSupport** — сильные удерживающие факторы; их отсутствие связано с высоким churn.
- Сегмент “No internet” (как Missing в сервисных колонках) стабильно показывает **низкий churn**.
- Несмотря на более “скоринговую” компактность WOE (top-5), Model B **не превосходит** OHE-бейзлайн (Model A) по AUC/LogLoss на валидации.
- Вероятная причина: OHE + регуляризованная логрегрессия уже хорошо “снимает” категориальные эффекты; WOE-сжатие не даёт доп. выигрыша на этом датасете.

---

## Actionable ideas (гипотезы для удержания)
1) **Удержание на раннем сроке (0–3 месяца):** усиленный онбординг, контроль качества сервиса, быстрый саппорт — самый рискованный сегмент.
2) **Конверсия Month-to-month → долгосрочный контракт:** скидки/бандлы/фиксирование цены для снижения churn.
3) **Fiber optic retention:** сфокусироваться на качестве/цене/поддержке и таргетировать клиентов без TechSupport/OnlineSecurity.