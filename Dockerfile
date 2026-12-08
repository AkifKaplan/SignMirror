FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QT_X11_NO_MITSHM=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Install OpenCV, MediaPipe, V4L2, PyQt6 (xcb/EGL), and UTF-8 Turkish font dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libegl1 \
    libdbus-1-3 \
    libfontconfig1 \
    libx11-xcb1 \
    libxi6 \
    libxrandr2 \
    libxkbcommon-x11-0 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xfixes0 \
    libxcb-xinerama0 \
    libv4l-0 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy project source, references, and MediaPipe hand landmarker model
COPY . .

# Ensure persistent runtime directories exist
RUN mkdir -p /app/dataset/references /app/dataset/correct /app/dataset/incorrect /app/dataset/videos /app/results

# Default entrypoint runs SignMirror (override with --demo, --evaluate, or pytest)
ENTRYPOINT ["python", "main.py"]
CMD ["--demo"]
