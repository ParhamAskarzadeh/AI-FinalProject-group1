"""Download the Titanic dataset into data/raw/titanic.csv"""
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.utils.data import download_titanic_dataset


if __name__ == "__main__":
    path = download_titanic_dataset()
    print(f"Downloaded to: {path}")
