#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

echo "1/5 Training 3-seed Tabular Q-Learning agent & evaluating 5 policies..."
"$PYTHON_BIN" -m src.train

echo "2/5 Running production monitoring & drift-injection demo..."
"$PYTHON_BIN" -m src.monitor

echo "3/5 Generating learning curves, baseline comparison, heatmap & architecture..."
"$PYTHON_BIN" -m src.visualize

echo "4/5 Building formatted Technical Report (.docx)..."
"$PYTHON_BIN" -m src.build_report

echo "5/5 Building 12-slide 10-minute presentation (.pptx)..."
"$PYTHON_BIN" -m src.build_presentation

echo "All deliverables built successfully!"
