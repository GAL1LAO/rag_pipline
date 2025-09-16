FROM python:3.11.4
RUN pip install --upgrade pip

WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install -r requirements.txt

# Required for huggingface
RUN mkdir -p /nonexistent/
RUN mkdir -p /transformerscache/

RUN chown -R 1000:1000 /nonexistent
RUN chown -R 1000:1000 /transformerscache

RUN chmod -R 777 /nonexistent
RUN chmod -R 777 /transformerscache

ENV TRANSFORMERS_CACHE=/transformerscache

COPY /app /app

ENV MODEL_CLASS="PIPELINE"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]

