FROM python:3.10-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY evalkit ./evalkit
COPY data ./data
EXPOSE 8000
CMD ["uvicorn", "evalkit.api:app", "--host", "0.0.0.0", "--port", "8000"]