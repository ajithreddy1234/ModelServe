FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && pip install --no-cache-dir -r requirements.txt
COPY api.py database.py model.py train.py register.py ./
COPY bundles ./bundles
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
