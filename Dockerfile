FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --default-timeout=600 torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=600 -r requirements.txt

COPY predict.py .

CMD ["python", "predict.py"]
