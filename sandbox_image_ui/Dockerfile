FROM ubuntu:22.04

LABEL maintainer="I.S.A.A.C. Project"
LABEL description="Virtual desktop sandbox with Xvfb + VNC + xdotool for Computer-Use tasks"

ENV DEBIAN_FRONTEND=noninteractive \
    DISPLAY=:99 \
    SCREEN_WIDTH=1280 \
    SCREEN_HEIGHT=720 \
    SCREEN_DEPTH=24 \
    VNC_PORT=5900 \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8

RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    xvfb \
    openbox \
    x11-utils \
    x11-xserver-utils \
    xdotool \
    scrot \
    imagemagick \
    x11vnc \
    at-spi2-core \
    chromium-browser \
    python3 \
    python3-pip \
    python3-dev \
    gcc \
    libffi-dev \
    libgomp1 \
    locales \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/sandbox_requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/sandbox_requirements.txt

RUN playwright install chromium --with-deps 2>/dev/null || true

RUN useradd --uid 1000 --create-home --shell /bin/bash sandboxuser
USER 1000
WORKDIR /workspace

COPY entrypoint_ui.sh /entrypoint_ui.sh
ENTRYPOINT ["/entrypoint_ui.sh"]
