FROM python:3.12-slim
WORKDIR /app
COPY requirements-phase5.txt .
RUN pip install --no-cache-dir -r requirements-phase5.txt
COPY src/ src/
COPY data/ data/
COPY docs/knowledge/ docs/knowledge/
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
