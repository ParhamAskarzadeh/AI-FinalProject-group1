import requests
import pandas as pd
from pathlib import Path

from .config import RAW_DATA_DIR, RAW_TITANIC_PATH, TITANIC_URL


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_titanic_dataset(url: str = TITANIC_URL, dest_path: Path = RAW_TITANIC_PATH) -> Path:
    """Download Titanic dataset from a public URL if it doesn't exist."""
    ensure_dir(dest_path.parent)
    if dest_path.exists():
        return dest_path

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    dest_path.write_bytes(response.content)
    return dest_path


def load_raw_titanic(path: Path = RAW_TITANIC_PATH) -> pd.DataFrame:
    """Load the raw Titanic CSV. Downloads it if missing."""
    if not path.exists():
        download_titanic_dataset(dest_path=path)
    return pd.read_csv(path)
