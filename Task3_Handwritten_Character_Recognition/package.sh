#!/usr/bin/env bash
# Build the submission zip:  ./package.sh
set -euo pipefail
NAME="Handwritten Character Recognition"
rm -f "../$NAME.zip"
cd "$(dirname "$0")"
zip -qr "../$NAME.zip" README.md requirements.txt run_all.sh package.sh src tests artifacts \
    -x "*__pycache__*" "*.pyc"
cd ..
echo "built: $NAME.zip ($(du -h "$NAME.zip" | cut -f1))"
unzip -l "$NAME.zip" | tail -3
