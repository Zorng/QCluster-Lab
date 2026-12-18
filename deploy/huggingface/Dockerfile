# QCluster Lab on a Hugging Face Docker Space (assembled by deploy/huggingface/assemble.sh).

# ---- frontend: the React app in live mode, calling /api/v1 on the same origin ----
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend-src/package.json frontend-src/package-lock.json ./
RUN npm ci
COPY frontend-src/ ./
RUN npm run build:live

# ---- API: the FastAPI backend and the quantum_clustering package ----
FROM python:3.12-slim
# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user src ./src
COPY --chown=user configs ./configs
COPY --chown=user app ./app
COPY --chown=user data ./data
COPY --chown=user studies ./studies
COPY --chown=user serve.py ./
COPY --from=frontend --chown=user /build/dist ./frontend
RUN mkdir -p results/app_runs
EXPOSE 7860
# Render and similar hosts pass the port in $PORT; Hugging Face uses 7860.
CMD ["sh", "-c", "exec uvicorn serve:app --host 0.0.0.0 --port ${PORT:-7860}"]
