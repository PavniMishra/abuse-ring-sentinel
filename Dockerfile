FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m data.generate_synthetic_data && python -m model.train_model \
    && useradd -m sentinel && chown -R sentinel:sentinel /app/artifacts
USER sentinel
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8000/api/health', timeout=2)"
CMD ["gunicorn","--bind","0.0.0.0:8000","--workers","2","--threads","2","demo.app:create_app()"]
