# Image for the two example agents (examples/create_agent_app and examples/langgraph_app).
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md PYPI.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[agent]" fastapi uvicorn python-multipart langchain-openai langchain-anthropic
COPY examples ./examples
EXPOSE 8080 8081
