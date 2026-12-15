FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache
RUN pip install --no-cache-dir faster-whisper numpy
COPY service.py worker.py /app/
COPY site /app/site
RUN useradd -u 10001 -m arm01 && mkdir /cache && chown arm01 /cache
ARG ARM01_BUILD=dev
ARG ARM01_COMMIT=
ENV ARM01_BUILD=$ARM01_BUILD ARM01_COMMIT=$ARM01_COMMIT
USER 10001
WORKDIR /app
EXPOSE 8100
ENTRYPOINT ["python3", "-I", "/app/service.py", "--host", "0.0.0.0"]
