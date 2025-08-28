#!/usr/bin/env bash
set -e
source ~/venvs/alpha311/bin/activate
cd ~/Desktop/projects/alpha

echo "[run] 1/5 download_data.py"
python download_data.py

echo "[run] 2/5 backtest.py"
python backtest.py

echo "[run] 3/5 report.py"
python report.py

echo "[run] 4/5 daily_actions.py"
python daily_actions.py

echo "[run] 5/5 portfolio_now.py"
python portfolio_now.py
