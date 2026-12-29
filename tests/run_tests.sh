#!/usr/bin/env bash
# Chạy toàn bộ unit test và ghi log kết quả vào tests/test_report.log
# Cách dùng (từ thư mục gốc repo):  bash tests/run_tests.sh
set -u
cd "$(dirname "$0")/.."
python -m pytest tests -v -rxX --tb=short 2>&1 | tee tests/test_report.log
