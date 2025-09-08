# Dockerfile
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

# install build deps to avoid pip build issues (kept minimal)
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

# copy requirements and install
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# copy app code + model (make sure model.pickle exists before building)
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit (bind to 0.0.0.0 so external containers can reach it)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]