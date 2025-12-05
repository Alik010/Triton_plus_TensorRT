# 🚀 Triton + TensorRT: Production-Ready ML Inference Pipeline

<div align="center">

![Triton](https://img.shields.io/badge/NVIDIA-Triton-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=for-the-badge&logo=grafana&logoColor=white)

**Масштабируемый пайплайн для production-инференса ML моделей с мониторингом метрик**

[Архитектура](#-архитектура) • [Быстрый старт](#-быстрый-старт) • [Документация](#-документация) •

</div>

---

## 📋 О проекте

Этот проект демонстрирует полноценный production-ready пайплайн для развертывания и обслуживания ML моделей с использованием:

- **NVIDIA Triton Inference Server** — высокопроизводительный сервер для инференса с поддержкой множества фреймворков
- **TensorRT** — оптимизация моделей для максимальной производительности на GPU
- **ONNX** — универсальный формат моделей для межфреймворкового взаимодействия
- **FastAPI** — современный REST API для взаимодействия с моделями
- **Grafana + Prometheus** — мониторинг метрик производительности и здоровья системы

### 🎯 Основные возможности

- ✅ Конвертация PyTorch моделей в ONNX с автоматическим добавлением Softmax слоя
- ✅ Оптимизация ONNX моделей в TensorRT для ускорения инференса
- ✅ Асинхронный gRPC клиент для взаимодействия с Triton
- ✅ REST API для классификации изображений ImageNet
- ✅ Мониторинг метрик производительности в реальном времени
- ✅ Поддержка динамических размеров батча
- ✅ Docker Compose для простого развертывания

---

## 🏗️ Архитектура

```
┌─────────────┐
│   FastAPI   │  REST API для классификации изображений
│   (api.py)  │
└──────┬──────┘
       │ gRPC
       ▼
┌─────────────────────────────────────┐
│   NVIDIA Triton Inference Server    │
│  ┌──────────────┐  ┌──────────────┐ │
│  │ ONNX Model   │  │ TensorRT     │ │
│  │ (ResNet152)  │  │ Optimized    │ │
│  └──────────────┘  └──────────────┘ │
└──────────┬──────────────────────────┘
           │ Metrics (Prometheus)
           ▼
┌─────────────────────────────────────┐
│         Prometheus                  │  Сбор метрик
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│         Grafana                     │  Визуализация дашбордов
└─────────────────────────────────────┘
```

### Компоненты системы

1. **Triton Inference Server** — сервер для инференса моделей
   - Поддержка ONNX и TensorRT бэкендов
   - Автоматическое батчирование запросов
   - Метрики производительности через Prometheus

2. **TensorRT Container** — контейнер для конвертации ONNX → TensorRT
   - Оптимизация моделей для конкретного GPU
   - Поддержка FP16 для ускорения

3. **FastAPI Application** — REST API сервис
   - Асинхронная обработка запросов
   - Интеграция с Triton через gRPC

4. **Prometheus** — система сбора метрик
   - Сбор метрик с Triton Server
   - Хранение временных рядов

5. **Grafana** — визуализация метрик
   - Дашборды для мониторинга производительности
   - Графики latency, throughput, GPU utilization

---

## 🚀 Быстрый старт

### Предварительные требования

- Docker и Docker Compose
- NVIDIA GPU с поддержкой CUDA
- NVIDIA Container Toolkit

### Установка и запуск

1. **Клонируйте репозиторий и перейдите в директорию проекта**


2. **Установите зависимости Python**

```bash
pip install -r requirements.txt
```

3. **Подготовьте модель ONNX**

```bash
python pt2onnx.py
```

Этот скрипт:
- Загружает предобученную ResNet152
- Добавляет слой Softmax для получения вероятностей классов
- Экспортирует модель в ONNX формат в `triton/models/classifier_onnx/1/model.onnx`

4. **Запустите все сервисы через Docker Compose**

```bash
docker compose up -d
```

Это запустит:
- Triton Inference Server (порты 8000, 8001, 8002)
- TensorRT контейнер для конвертации моделей
- Prometheus (порт 9090)
- Grafana (порт 3000)

5. **Запустите FastAPI приложение**

```bash
uvicorn api:app --reload --port 5000
```

6. **Проверьте работу системы**

- API документация: http://127.0.0.1:5000/docs
- Grafana: http://localhost:3000 (admin/admin)
- Prometheus: http://localhost:9090

---

## 📖 Документация

### Конвертация PyTorch → ONNX

Скрипт `pt2onnx.py` автоматически:
- Загружает предобученную ResNet152
- Добавляет Softmax слой для нормализации выходов
- Экспортирует модель с поддержкой динамических размеров батча

```python
python pt2onnx.py
```

### Конвертация ONNX → TensorRT

Для оптимизации модели с помощью TensorRT:

1. **Войдите в контейнер TensorRT**

```bash
docker exec -it trtexec_container bash
```

2. **Выполните конвертацию**

```bash
trtexec \
  --onnx=/workspace/model.onnx \
  --saveEngine=/workspace/model.plan \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:8x3x224x224 \
  --maxShapes=input:16x3x224x224 \
  --fp16 \
  --useSpinWait \
  --outputIOFormats=fp16:chw \
  --inputIOFormats=fp16:chw
```

Параметры:
- `--minShapes/optShapes/maxShapes` — диапазоны размеров батча для оптимизации
- `--fp16` — использование половинной точности для ускорения
- `--useSpinWait` — оптимизация для низкой latency

### Использование API

#### Классификация изображения

```bash
curl -X POST "http://127.0.0.1:5000/predict/?model_name=classifier_onnx" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_images/1.jpg"
```

Ответ:
```json
{
  "class_name": "golden retriever",
  "logit": 0.987
}
```

#### Доступные модели

- `classifier_onnx` — ONNX версия модели
- `classifier_trt` — TensorRT оптимизированная версия (после конвертации)

---

## 📊 Мониторинг

### Prometheus

Prometheus автоматически собирает метрики с Triton Server:
- **Latency** — время обработки запросов
- **Throughput** — количество запросов в секунду
- **GPU Utilization** — использование GPU
- **Queue Time** — время ожидания в очереди
- **Inference Count** — количество выполненных инференсов

Доступ: http://localhost:9090

### Grafana

Grafana предоставляет визуальные дашборды для анализа метрик:

1. **Войдите в Grafana**: http://localhost:3000
   - Логин: `admin`
   - Пароль: `admin`

2. **Настройте источник данных Prometheus**
   - URL: `http://prometheus:9090`

3. **Импортируйте дашборды**
   - Используйте файлы `dash-grafana-triton.json` или `dash-grafana-triton-new.json`

### Ключевые метрики для мониторинга

- **nv_inference_request_success** — успешные запросы
- **nv_inference_request_failure** — неудачные запросы
- **nv_inference_request_duration_us** — длительность инференса (микросекунды)
- **nv_inference_queue_duration_us** — время в очереди
- **nv_gpu_utilization** — использование GPU (%)

---

## 🧪 Тестирование производительности

### Locust (нагрузочное тестирование)

```bash
locust -f test_locust.py --host=http://127.0.0.1:5000
```

Откройте http://localhost:8089 для веб-интерфейса Locust.

### Асинхронное тестирование

```bash
python test_async.py
```

### Синхронное тестирование

```bash
python test_usual.py
```

---

## 📁 Структура проекта

```
Triton_plus_TensorRT/
├── api.py                      # FastAPI приложение
├── infer_triton.py             # Модуль для работы с Triton (gRPC клиент)
├── pt2onnx.py                  # Конвертация PyTorch → ONNX
├── requirements.txt             # Python зависимости
├── docker-compose.yaml         # Docker Compose конфигурация
├── imagenet_classes.txt        # Классы ImageNet
│
├── triton/
│   └── models/
│       ├── classifier_onnx/    # ONNX модель
│       │   └── 1/
│       │       ├── model.onnx
│       │       └── config.pbtxt
│       └── classifier_trt/     # TensorRT модель
│           └── 1/
│               ├── model.plan
│               └── config.pbtxt
│
├── prometheus/
│   └── prometheus.yml          # Конфигурация Prometheus
│
├── test_images/                # Тестовые изображения
│   ├── 1.jpg
│   ├── 2.jpg
│   └── 3.jpg
│
├── test_locust.py              # Нагрузочное тестирование
├── test_async.py               # Асинхронные тесты
├── test_usual.py               # Синхронные тесты
│
└── dash-grafana-triton*.json   # Дашборды Grafana
```

---

## 🔧 Конфигурация

### Triton Model Config

Конфигурация моделей находится в `triton/models/*/config.pbtxt`. Пример:

```protobuf
name: "classifier_onnx"
platform: "onnxruntime_onnx"
max_batch_size: 16
input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [ 3, 224, 224 ]
  }
]
output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [ 1000 ]
  }
]
```

### Prometheus Config

Конфигурация Prometheus в `prometheus/prometheus.yml`:

```yaml
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: 'triton'
    static_configs:
      - targets: ['triton:8002']
```


