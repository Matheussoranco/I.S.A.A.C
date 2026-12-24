FROM python:3.12-slim AS base

# Docker CLI is needed for the Docker SDK to spawn sandboxes.
RUN apt-get update     && apt-get install -y --no-install-recommends         curl         ca-certificates         gnupg     && install -m 0755 -d /etc/apt/keyrings     && curl -fsSL https://download.docker.com/linux/debian/gpg        | gpg --dearmor -o /etc/apt/keyrings/docker.gpg     && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg]        https://download.docker.com/linux/debian bookworm stable"        > /etc/apt/sources.list.d/docker.list     && apt-get update     && apt-get install -y --no-install-recommends docker-ce-cli     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
# Select an lxml wheel even when its newest release only has a source archive
# for this platform. The slim image has no XML development toolchain.
RUN pip install --no-cache-dir --only-binary=lxml -r /app/requirements.txt

COPY pyproject.toml README.md SOFTWARE-LICENSE NOTICE /app/
COPY LICENSES/ /app/LICENSES/
COPY src/ /app/src/
COPY skills/ /app/skills/

RUN pip install --no-cache-dir -e .

RUN groupadd --gid 10001 isaac \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/isaac --shell /bin/sh isaac \
    && mkdir -p /home/isaac/.isaac/workspace \
    && chown -R isaac:isaac /app /home/isaac

ENV HOME=/home/isaac
ENV ISAAC_HOME=/home/isaac/.isaac
USER isaac

# Expose nothing by default — all comms go through Telegram or CLI.
ENTRYPOINT ["python", "-m", "isaac"]
CMD ["run"]
