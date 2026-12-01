# Reference build for a machine with Docker and ~70 GB free. CI uses crane append instead (.github/workflows/image.yml).
# Mandated base image (League rules): checked by layer identity. Do not change, do not squash.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
WORKDIR /app
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --target /app/vendor -r /app/requirements.txt && rm -rf /app/vendor/torch*
ARG MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
RUN python3 -m pip install --no-cache-dir huggingface_hub && \
    python3 -c "from huggingface_hub import snapshot_download as s; s('${MODEL_ID}', local_dir='/models/llm', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
ENV SWEEP_MODEL_DIR=/models/llm HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
COPY app/ /app/
RUN mkdir -p /app/input /app/output && chmod -R a+rwX /app/input /app/output
# No service and no port: the harness execs /app/app.py once per question. The model server starts with the container.
CMD ["/bin/bash", "-c", "python3 /app/sweep/server.py >>/tmp/sweep-server.out 2>&1 & exec sleep infinity"]
