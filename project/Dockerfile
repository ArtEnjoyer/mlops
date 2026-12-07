FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

ENV TRITON_ROOT=/usr/local/lib/python3.11/site-packages/pytriton/tritonserver \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia_pytriton.libs \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
RUN python -m pip install --no-cache-dir --no-deps \
        nvidia-pytriton==0.7.0 faiss-cpu==1.12.0 numpy==1.26.4 packaging==25.0 \
    && ln -s "$TRITON_ROOT/python_backend_stubs/3.11/triton_python_backend_stub" \
             "$TRITON_ROOT/backends/python/triton_python_backend_stub" \
    && ln -s "$TRITON_ROOT/bin/tritonserver" /usr/local/bin/tritonserver
COPY model_repository /models
ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models", "--backend-directory=/usr/local/lib/python3.11/site-packages/pytriton/tritonserver/backends", "--disable-auto-complete-config", "--allow-grpc=false", "--allow-metrics=false"]
