import json
import os
from concurrent.futures import ProcessPoolExecutor

from huggingface_hub import hf_hub_download
from tqdm import tqdm

from pricer.parser import parse

CHUNK_SIZE = 1000
WORKERS = max((os.cpu_count() or 2) - 1, 1)


def load_rows(category):
    path = hf_hub_download(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw/meta_categories/meta_{category}.jsonl",
        repo_type="dataset",
        token=False,
    )
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append({
                "title": row.get("title") or "",
                "price": str(row.get("price")),
                "description": row.get("description") or [],
                "features": row.get("features") or [],
                "details": json.dumps(row.get("details") or {}),
            })
    return rows


class ItemLoader:
    def __init__(self, category):
        self.category = category

    def from_chunk(self, chunk):
        batch = [parse(datapoint, self.category) for datapoint in chunk]
        return [item for item in batch if item is not None]

    def load(self, workers=WORKERS):
        print(f"Loading {self.category}")
        rows = load_rows(self.category)
        chunks = [rows[i:i + CHUNK_SIZE] for i in range(0, len(rows), CHUNK_SIZE)]
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in tqdm(pool.map(self.from_chunk, chunks), total=len(chunks)):
                results.extend(batch)
        print(f"{self.category}: {len(results):,} items")
        return results
