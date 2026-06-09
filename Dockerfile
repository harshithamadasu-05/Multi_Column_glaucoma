FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
ENV MODEL_PATH=/app/multi_column_glaucoma_best.h5
EXPOSE 5000
CMD ["python", "app.py"]
