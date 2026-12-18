#!/bin/sh

set -e

if [ ! -f /input/task.py ]; then
    echo "ERROR: /input/task.py not found." >&2
    exit 1
fi

exec python /input/task.py
