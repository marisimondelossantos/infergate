FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --no-dev --frozen

EXPOSE 8080
CMD ["uv", "run", "--no-dev", "infergate", "serve", "--host", "0.0.0.0", "--port", "8080"]
