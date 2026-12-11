import json
import pickle
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from store import PREPROCESS_MODEL, azure_openai, week_dir

JSONL_FOLDER = week_dir / "jsonl"
STATE = week_dir / "batches.pkl"
BATCH_SIZE = 1_000
WORKERS = 8

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""

openai = azure_openai()


def make_jsonl(item):
    body = {
        "model": PREPROCESS_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item.full},
        ],
    }
    return json.dumps({"custom_id": str(item.id), "method": "POST", "url": "/v1/chat/completions", "body": body})


def make_file(items, start, end, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items[start:end]:
            f.write(make_jsonl(item) + "\n")
    return path


def call(line):
    request = json.loads(line)
    response = openai.chat.completions.create(**request["body"])
    return {"custom_id": request["custom_id"], "content": response.choices[0].message.content}


def process_file(path, output):
    done = set()
    if output.exists():
        with output.open(encoding="utf-8") as f:
            done = {json.loads(line)["custom_id"] for line in f}

    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["custom_id"] not in done
    ]

    with output.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result in tqdm(pool.map(call, lines), total=len(lines)):
            f.write(json.dumps(result) + "\n")
            f.flush()
    return output


def apply_file(output, items):
    with output.open(encoding="utf-8") as f:
        for line in f:
            result = json.loads(line)
            items[int(result["custom_id"])].summary = result["content"]
    print(f"Applied {output.name}")


class Batch:
    batches = []

    def __init__(self, start, end, lite):
        self.start = start
        self.end = end
        self.name = f"{'lite' if lite else 'full'}_{start}_{end}"
        self.items = None
        self.done = False

    def input_path(self):
        return JSONL_FOLDER / f"{self.name}.jsonl"

    def output_path(self):
        return JSONL_FOLDER / f"{self.name}_out.jsonl"

    def __getstate__(self):
        state = self.__dict__.copy()
        state["items"] = None
        return state

    def make_file(self):
        make_file(self.items, self.start, self.end, self.input_path())

    def process(self):
        process_file(self.input_path(), self.output_path())

    def is_complete(self):
        path = self.output_path()
        if not path.exists():
            return False
        with path.open(encoding="utf-8") as f:
            return sum(1 for _ in f) == self.end - self.start

    def apply(self):
        apply_file(self.output_path(), self.items)
        self.done = True

    @classmethod
    def create(cls, items, lite):
        cls.batches = []
        for start in range(0, len(items), BATCH_SIZE):
            batch = cls(start, min(start + BATCH_SIZE, len(items)), lite)
            batch.items = items
            cls.batches.append(batch)
        print(f"Created {len(cls.batches)} batches")

    @classmethod
    def run(cls):
        for batch in tqdm(cls.batches):
            if not batch.is_complete():
                batch.make_file()
                batch.process()
        print(f"Processed {len(cls.batches)} batches")

    @classmethod
    def fetch(cls):
        for batch in cls.batches:
            if not batch.done and batch.is_complete():
                batch.apply()
        finished = sum(batch.done for batch in cls.batches)
        print(f"Finished {finished} of {len(cls.batches)} batches")

    @classmethod
    def save(cls):
        with STATE.open("wb") as f:
            pickle.dump(cls.batches, f)
        print(f"Saved {len(cls.batches)} batches")

    @classmethod
    def load(cls, items):
        with STATE.open("rb") as f:
            cls.batches = pickle.load(f)
        for batch in cls.batches:
            batch.items = items
        print(f"Loaded {len(cls.batches)} batches")
