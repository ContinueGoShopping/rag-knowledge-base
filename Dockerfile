FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=FALSE \
    RAG_DATA_DIR=/app/data

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 rag \
    && mkdir /app/data && chown rag:rag /app/data
COPY requirements.txt requirements-ui.txt ./
RUN python -m pip install --no-cache-dir -r requirements-ui.txt && python -m pip check

COPY app/ app/
COPY evaluation/ evaluation/
COPY ui/ ui/
COPY .streamlit/config.toml .streamlit/config.toml
COPY main.py streamlit_app.py ./
USER rag
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
