#!/bin/bash
# Download the TMDB metadata snapshot ("The Movies Dataset", 45k films, CC0)
# used by run_analysis.py. The file is already committed at data/raw/; this
# script re-fetches it from a public GitHub mirror and verifies the checksum.

set -e
mkdir -p data/raw
URL="https://media.githubusercontent.com/media/RunestoneInteractive/httlads/HEAD/Data/movies_metadata.csv"
EXPECTED="e6868b04b294e3bc38240859c13430f2ca54866238acc6000e8344b018488ac5"

echo "=========================================="
echo "Downloading TMDB movies_metadata.csv (~34 MB)"
echo "=========================================="
curl -L "$URL" -o data/raw/movies_metadata.csv --progress-bar

echo ""
echo "Verifying checksum..."
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL=$(sha256sum data/raw/movies_metadata.csv | cut -d' ' -f1)
else
  ACTUAL=$(shasum -a 256 data/raw/movies_metadata.csv | cut -d' ' -f1)
fi
if [ "$ACTUAL" = "$EXPECTED" ]; then
  echo "  OK ($ACTUAL)"
else
  echo "  WARNING: checksum differs ($ACTUAL). Results may not match the paper exactly."
fi

echo ""
echo "Original source: https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset (CC0)"
echo "Ready: python run_analysis.py"
