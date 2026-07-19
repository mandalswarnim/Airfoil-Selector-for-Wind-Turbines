# Hugging Face Spaces (Docker SDK) image for the VAWT Airfoil Selector.
# Runs the Flask app behind gunicorn with a SINGLE worker so the in-memory
# job registry (JOBS) and background run threads stay in one process.
FROM python:3.13-slim

# HF Spaces run the container as a non-root user; give it a writable /app so
# the app can create runs/ and runs/uploads/ at startup.
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# HF Spaces expose port 7860 by default (see app_port in README front matter).
EXPOSE 7860

# One worker, several threads: requests are short (status polling); the actual
# 10-minute run happens in a daemon thread inside this same process.
CMD gunicorn -w 1 -k gthread --threads 8 -t 120 -b 0.0.0.0:${PORT:-7860} webapp:app
