FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache
RUN pip install --no-cache-dir faster-whisper numpy
COPY service.py worker.py /app/
COPY site /app/site
RUN useradd -u 10001 -m wrist01 && mkdir /cache && chown wrist01 /cache
ARG WRIST01_BUILD=dev
ARG WRIST01_COMMIT=
ENV WRIST01_BUILD=$WRIST01_BUILD WRIST01_COMMIT=$WRIST01_COMMIT
USER 10001
WORKDIR /app
EXPOSE 8100
ENTRYPOINT ["python3", "-I", "/app/service.py", "--host", "0.0.0.0"]
