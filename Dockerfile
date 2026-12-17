FROM python:3.13-slim

# git is needed to ingest repositories by URL.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Both answer providers, so ANTHROPIC_API_KEY or GEMINI_API_KEY works in the container.
RUN pip install --no-cache-dir ".[llm,gemini]"

# Run as an unprivileged user; the index and cloned repositories live on a volume.
RUN useradd --create-home devrag && mkdir /data && chown devrag:devrag /data
USER devrag
ENV DEVRAG_DB=/data/index.db \
    DEVRAG_CACHE_DIR=/data/repos
VOLUME /data
EXPOSE 8000

ENTRYPOINT ["devrag"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
