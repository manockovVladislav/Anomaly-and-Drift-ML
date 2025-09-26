# Anomaly & Drift API (FastAPI, single-file)

Небольшой универсальный сервис на **FastAPI** для:
- онлайновой **детекции аномалий** (IsolationForest или Z-score),
- оценки **дрейфа распределения** (PSI, KS),
- быстрых **статистик** (n, mean, median, квартили).

Подходит для любой прод-интеграции: логи, телеметрия, качество данных.

---

## Быстрый старт

### Вариант A. Локально
```bash
python -m venv .venv && source .venv/bin/activate
pip install fastapi==0.115.0 "uvicorn[standard]==0.30.6" numpy==1.26.4 scikit-learn==1.4.2

# (опционально) включить API-ключ
export APP_API_KEY="my-secret-key"

# если файл называется app.py
uvicorn app:app --reload
# Открыть: http://127.0.0.1:8000/docs
