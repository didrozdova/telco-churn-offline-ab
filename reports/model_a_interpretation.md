# Интерпретация Model A (LogReg + OHE)

**Модель:** FeatureEngineering → (Numeric: Imputer+Scaler, Categorical: Imputer+OHE с `drop="if_binary"`) → LogisticRegression  
**Таргет:** `Churn` (1 = churn)  
**Метрики на валидации:** ROC-AUC = **0.84773**, LogLoss = **0.49768**

## Как читать коэффициенты
- `coef > 0` → повышает риск churn (увеличивает log-odds churn)
- `coef < 0` → снижает риск churn
- `odds_ratio = exp(coef)` — во сколько раз меняются **шансы** (odds) churn, когда признак “включён” (для OHE).
  - OR > 1 → odds увеличиваются
  - OR < 1 → odds уменьшаются  
  Пример: OR = 0.338 → odds уменьшаются на (1 − 0.338) = **66.2%**.

---

## Топ-20 коэффициентов (по |coef|)
| Rank | Feature | Coef | |Coef| | Odds Ratio |
|---:|---|---:|---:|---:|
| 1 | cat__InternetService_No | -1.085955 | 1.085955 | 0.337579 |
| 2 | cat__Contract_Two year | -1.028986 | 1.028986 | 0.357369 |
| 3 | cat__tenure_bucket_0-3 | 0.819492 | 0.819492 | 2.269346 |
| 4 | cat__tenure_bucket_49+ | -0.815230 | 0.815230 | 0.442538 |
| 5 | cat__InternetService_Fiber optic | 0.736918 | 0.736918 | 2.089486 |
| 6 | cat__Contract_Month-to-month | 0.730434 | 0.730434 | 2.075982 |
| 7 | cat__tenure_bucket_25-48 | -0.573951 | 0.573951 | 0.563296 |
| 8 | cat__PaperlessBilling_Yes | 0.393190 | 0.393190 | 1.481700 |
| 9 | cat__StreamingMovies_Yes | 0.361448 | 0.361448 | 1.435406 |
| 10 | cat__OnlineSecurity_Yes | -0.360733 | 0.360733 | 0.697165 |
| 11 | cat__MultipleLines_No | -0.282953 | 0.282953 | 0.753556 |
| 12 | cat__tenure_bucket_4-6 | 0.268874 | 0.268874 | 1.308490 |
| 13 | cat__TechSupport_Yes | -0.264933 | 0.264933 | 0.767257 |
| 14 | cat__tenure_bucket_13-24 | -0.251969 | 0.251969 | 0.777269 |
| 15 | cat__PhoneService_Yes | -0.237374 | 0.237374 | 0.788697 |
| 16 | cat__Dependents_Yes | -0.230698 | 0.230698 | 0.793979 |
| 17 | cat__StreamingTV_Yes | 0.212593 | 0.212593 | 1.236882 |
| 18 | cat__PaymentMethod_Credit card (automatic) | -0.191592 | 0.191592 | 0.825644 |
| 19 | cat__PaymentMethod_Bank transfer (automatic) | -0.184931 | 0.184931 | 0.831162 |
| 20 | cat__PaymentMethod_Mailed check | -0.174787 | 0.174787 | 0.839636 |

---

## Ключевые инсайты (бизнес-интерпретация)
- **Контракт — самый сильный рычаг удержания:** `Month-to-month` увеличивает odds churn примерно в **2.08 раза**, а **2-летний контракт** снижает odds churn примерно до **0.36×**.
- **Сильный эффект жизненного цикла:** первые **0–3 месяца** — самый рискованный период (odds churn ≈ **2.27×**), а **49+ месяцев** — сильно защищает (≈ **0.44×**).
- **Тип интернета важен:** `Fiber optic` связан с заметно более высоким churn (≈ **2.09×**), тогда как `InternetService=No` — гораздо более низкий риск (≈ **0.34×**).
- **Сервисы ценности удерживают:** `OnlineSecurity=Yes` и `TechSupport=Yes` снижают odds churn (≈ **0.70×** и **0.77×**).
- **Платёжная дисциплина / биллинг информативны:** `PaperlessBilling=Yes` повышает odds churn (≈ **1.48×**). Автоматические способы оплаты (карта/банковский перевод) связаны с меньшим churn (≈ **0.83×**).
- **Стриминговые сервисы коррелируют с повышенным churn:** `StreamingMovies=Yes` и `StreamingTV=Yes` повышают odds (возможный прокси более требовательного/high-usage сегмента).
- **Признаки “стабильности домохозяйства” помогают:** `Dependents=Yes` защищает (≈ **0.79×**).

---

## Actionable ideas (гипотезы для удержания)
1) **Программа удержания на раннем сроке (0–3 месяца):** активный онбординг + контроль качества сервиса + быстрый саппорт для новых клиентов.
2) **Стимулировать переход в долгий контракт:** таргетировать `Month-to-month` офферами на 1–2 года (скидка/бенефиты), чтобы снизить churn.
3) **Разбор сегмента Fiber optic:** проверить драйверы (цена/качество/проблемы поддержки) и предложить целевые бандлы (TechSupport/OnlineSecurity) тем, у кого их нет.

---

## Notes / caveats
- Коэффициенты интерпретируются “при прочих равных” и зависят от регуляризации; важны направление и относительная величина эффектов.
- Для бинарных категориальных переменных `drop="if_binary"` делает коэффициенты интерпретируемыми относительно опущенного базового уровня.

---

## Топ фич по группам (из top-20)

> OR (odds ratio) = exp(coef). OR>1 повышает churn-odds, OR<1 снижает.

| Группа | Повышает churn (топ) | OR | Снижает churn (топ) | OR |
|---|---|---:|---|---:|
| **Контракт** | `Contract_Month-to-month` | 2.076 | `Contract_Two year` | 0.357 |
| **Tenure (жизненный цикл)** | `tenure_bucket_0-3` | 2.269 | `tenure_bucket_49+` | 0.443 |
|  | `tenure_bucket_4-6` | 1.308 | `tenure_bucket_25-48` | 0.563 |
|  | `tenure_bucket_13-24` *(слегка защищает)* | 0.777 |  |  |
| **Интернет** | `InternetService_Fiber optic` | 2.089 | `InternetService_No` | 0.338 |
| **Сервисы (value-add)** | `StreamingMovies_Yes` | 1.435 | `OnlineSecurity_Yes` | 0.697 |
|  | `StreamingTV_Yes` | 1.237 | `TechSupport_Yes` | 0.767 |
| **Биллинг и оплата** | `PaperlessBilling_Yes` | 1.482 | `PaymentMethod_Credit card (automatic)` | 0.826 |
|  |  |  | `PaymentMethod_Bank transfer (automatic)` | 0.831 |
|  |  |  | `PaymentMethod_Mailed check` | 0.840 |
| **Домохозяйство / линии** | *(нет сильного позитивного сигнала в top-20)* | — | `Dependents_Yes` | 0.794 |
|  |  |  | `MultipleLines_No` | 0.754 |
|  |  |  | `PhoneService_Yes` | 0.789 |