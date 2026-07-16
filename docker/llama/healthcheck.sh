#!/bin/bash
set -euo pipefail

curl -sf "http://127.0.0.1:8080/v1/models" || exit 1
exit 0
