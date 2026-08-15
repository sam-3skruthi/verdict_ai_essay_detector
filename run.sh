#!/usr/bin/env bash
# Start both halves. Ctrl-C stops them together.
set -e

if [ ! -f backend/artifacts/detector.joblib ]; then
  echo "No trained detector found. Run: python backend/train.py"
  exit 1
fi

echo "backend  -> http://localhost:8000"
(cd backend && python -m uvicorn app.main:app --port 8000 --reload) &
BACKEND=$!
trap "kill $BACKEND 2>/dev/null" EXIT

echo "frontend -> http://localhost:5173"
cd frontend && npm run dev
