"""Baixa e extrai o dataset MovieLens (ml-latest-small) do GroupLens."""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_and_extract() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    print(f"Baixando {DATASET_URL} ...")
    with urlopen(DATASET_URL) as response:
        content = response.read()

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        archive.extractall(DATA_DIR)

    print(f"Dados extraídos em {DATA_DIR / 'ml-latest-small'}")


if __name__ == "__main__":
    download_and_extract()
