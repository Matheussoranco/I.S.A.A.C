# Managed by isaac.sandbox.manager — never run manually.

FROM python:3.12-slim AS base

RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get purge -y --auto-remove -o APT::AutoRemove::RecommendsImportant=false \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

RUN useradd --uid 65534 --no-create-home --shell /usr/sbin/nologin sandbox \
    || true

WORKDIR /workspace

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

USER 65534:65534

ENTRYPOINT ["/entrypoint.sh"]
