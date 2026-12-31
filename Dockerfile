FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable && mkdir outputs && chown 10001:10001 outputs
USER 10001:10001
ENTRYPOINT ["/app/.venv/bin/crossword"]
CMD ["demo"]
