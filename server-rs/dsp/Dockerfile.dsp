FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libfftw3-double3 \
    libfftw3-single3 \
    libsamplerate0 \
    libtag1v5 \
    libyaml-0-2 \
    libavcodec59 \
    libavformat59 \
    libavutil57 \
    libswresample4 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    asyncpg \
    essentia \
    mutagen \
    numpy

RUN useradd --create-home --uid 10001 kwhale
WORKDIR /app
COPY kwhale_dsp.py /app/kwhale_dsp.py
RUN chown -R kwhale:kwhale /app
USER kwhale

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python3 -c "import os, time, sys; p='/tmp/kwhale-dsp.alive'; sys.exit(0 if os.path.exists(p) and time.time()-os.path.getmtime(p)<120 else 1)"

CMD ["python3", "/app/kwhale_dsp.py"]
