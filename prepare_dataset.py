"""Build the seed-42 MuSiQue-Ans evaluation set with Python 3.11.

Run python prepare_dataset.py from the repository root. The first run downloads
the authors' archive (https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh).
Only the labeled Ans development member is read. Later runs use the local copy.
Join inputs and labels by instance id. Give methods only question and passages.
"""
import hashlib
import json
import random
import re
import shutil
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
ARCHIVE = DATA / "raw/musique_v1.0.zip"
URL = ("https://drive.usercontent.google.com/download?"
       "id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t")
MEMBER = "data/musique_ans_v1.0_dev.jsonl"
SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
OUT = DATA / "generated"
SEED = 42
HOPS = (2, 3, 4)
PER_HOP = 50
COUNTS = (5, 25, 50, 100)
Passage = tuple[str, str]  # original title and paragraph text


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_dev() -> list[dict]:
    """Pin the actual development bytes even if the archive is repackaged."""
    archive = ARCHIVE
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive = archive.with_suffix(".part")
        with urlopen(URL, timeout=120) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
    with ZipFile(archive) as bundle:
        raw = bundle.read(MEMBER)
    require(hashlib.sha256(raw).hexdigest() == SHA256, "Unexpected MuSiQue dev checksum")
    if archive != ARCHIVE:
        archive.replace(ARCHIVE)
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == len({r["id"] for r in rows}) == 2417, "Unexpected source IDs")
    for r in rows:
        steps = r["question_decomposition"]
        gold = {p["idx"] for p in r["paragraphs"] if p["is_supporting"]}
        require(r["answerable"] is True and r["question"] and r["answer"]
                and isinstance(r["answer_aliases"], list)
                and len(steps) in HOPS and len(gold) == len(steps)
                and gold == {s["paragraph_support_idx"] for s in steps},
                f"Invalid source labels for {r['id']}")
    return rows


@lru_cache(maxsize=100_000)
def normalize(text: str) -> str:
    """Fold case, accents, punctuation and whitespace for filtering only."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text))


def passages(row: dict, supporting: bool) -> list[Passage]:
    return [(p["title"], p["paragraph_text"]) for p in row["paragraphs"]
            if p["is_supporting"] == supporting]


def sample(rows: list[dict], rng: random.Random, per_hop: int = PER_HOP) -> list[dict]:
    chosen = []
    seen = set()
    for hops in HOPS:
        group = [r for r in rows if len(r["question_decomposition"]) == hops]
        rng.shuffle(group)
        count = 0
        for row in group:
            key = normalize(row["question"])
            if key in seen:
                continue
            seen.add(key)
            chosen.append(row)
            count += 1
            if count == per_hop:
                break
        require(count == per_hop, f"Too few distinct {hops}-hop questions")
    rng.shuffle(chosen)
    return chosen


def forbidden(row: dict) -> tuple[set[str], set[str]]:
    titles = {normalize(t) for t, _ in passages(row, True)}
    answers = [row["answer"], *row["answer_aliases"],
               *(s["answer"] for s in row["question_decomposition"])]
    phrases = {f" {normalize(a)} " for a in answers if normalize(a)}
    return titles, phrases


def safe(p: Passage, titles: set[str], phrases: set[str]) -> bool:
    title, text = map(normalize, p)
    return bool(text) and title not in titles and not any(
        phrase in f" {title} {text} " for phrase in phrases
    )


def distractors(row: dict, bank: list[Passage], rng: random.Random) -> list[Passage]:
    """Keep eligible local negatives, supplement uniformly from unique dev negatives."""
    titles, phrases = forbidden(row)
    seen = {normalize(text) for _, text in passages(row, True)}
    pool = []

    def add(p: Passage) -> None:
        key = normalize(p[1])
        if key not in seen and safe(p, titles, phrases):
            seen.add(key)
            pool.append(p)

    for p in passages(row, False):
        add(p)
    # A shuffled sequence of indices avoids copying passage contents.
    order = list(range(len(bank)))
    rng.shuffle(order)
    for i in order:
        add(bank[i])
        if len(pool) == max(COUNTS):
            break
    require(len(pool) == max(COUNTS), "Insufficient eligible distractors")
    rng.shuffle(pool)
    return pool


def opaque(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def build(rows: list[dict], *, exclude: set[str] | None = None,
          per_hop: int = PER_HOP, seed: int = SEED) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    bank = {}
    for row in rows:
        for p in passages(row, False):
            bank.setdefault(normalize(p[1]), p)
    negatives = list(bank.values())
    inputs, labels = [], {}
    eligible = [r for r in rows if not exclude or normalize(r["question"]) not in exclude]
    for row in sample(eligible, rng, per_hop):
        gold = passages(row, True)
        pool = distractors(row, negatives, rng)
        ids = {p: "p" + opaque(row["id"], *p) for p in gold + pool}
        # Preserve the seed-42 pool memberships from the original sampling stream.
        # Advance past legacy smaller-condition RNG draws without ordering those sets.
        for size in COUNTS[:-1]:
            for bound in range(len(gold) + size, 1, -1):
                rng.randrange(bound)
        master = gold + pool
        rng.shuffle(master)
        for count in COUNTS:
            instance = opaque(row["id"], str(count))
            keep = set(gold + pool[:count])
            candidates = [p for p in master if p in keep]
            inputs.append({
                "id": instance, "question": row["question"],
                "passages": [{"id": ids[p], "title": p[0], "text": p[1]} for p in candidates],
            })
            labels[instance] = {
                "question_id": row["id"], "hops": len(row["question_decomposition"]),
                "distractor_count": count, "answer": row["answer"],
                "answer_aliases": row["answer_aliases"], "supporting_ids": [ids[p] for p in gold],
            }
    return inputs, labels


def validate(rows: list[dict], inputs: list[dict], labels: dict,
             per_hop: int = PER_HOP) -> None:
    """Compare serialized conditions to source annotations and to one another."""
    source = {r["id"]: r for r in rows}
    n = per_hop * len(HOPS)
    require(len(inputs) == len(labels) == n * len(COUNTS)
            and {x["id"] for x in inputs} == set(labels), "Invalid instance IDs/count")
    groups = {}
    for x in inputs:
        key = x["id"]
        label = labels[key]
        qid, count = label["question_id"], label["distractor_count"]
        row = source[qid]
        gold = passages(row, True)
        require(set(x) == {"id", "question", "passages"} and x["question"] == row["question"]
                and key == opaque(qid, str(count)), f"Unexpected input fields/content: {key}")
        require(label["answer"] == row["answer"] and label["answer_aliases"] == row["answer_aliases"]
                and label["hops"] == len(row["question_decomposition"]), f"Bad labels: {key}")
        candidates = {}
        for p in x["passages"]:
            require(set(p) == {"id", "title", "text"}
                    and p["id"] == "p" + opaque(qid, p["title"], p["text"]), f"Bad passage: {key}")
            candidates[p["id"]] = (p["title"], p["text"])
        require(len(candidates) == len(x["passages"]) == len(gold) + count
                == len({normalize(text) for _, text in candidates.values()}),
                f"Duplicate or wrong passage count: {key}")
        supports = label["supporting_ids"]
        require([candidates[i] for i in supports] == gold, f"Gold mismatch: {key}")
        blocked = forbidden(row)
        require(all(safe(p, *blocked) for i, p in candidates.items() if i not in supports),
                f"Unsafe distractor: {key}")
        groups.setdefault(qid, {})[count] = list(candidates.items())
    require(len(groups) == len({normalize(source[q]["question"]) for q in groups}) == n,
            "Repeated question")
    require(Counter(len(source[q]["question_decomposition"]) for q in groups)
            == {h: per_hop for h in HOPS}, "Wrong hop distribution")
    for qid, conditions in groups.items():
        require(set(conditions) == set(COUNTS), f"Missing conditions: {qid}")
        for a, b in zip(COUNTS, COUNTS[1:]):
            keep = set(conditions[a])
            require(conditions[a] == [p for p in conditions[b] if p in keep],
                    f"Passages not nested in master order: {qid}, {a} vs {b}")


def main() -> None:
    rows = load_dev()
    inputs, labels = build(rows)
    validate(rows, inputs, labels)
    require((inputs, labels) == build(rows), "Generation was not reproducible")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("inputs.json", inputs), ("labels.json", labels)]:
        path = OUT / name
        path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())
    validate(rows, json.loads((OUT / "inputs.json").read_bytes()),
             json.loads((OUT / "labels.json").read_bytes()))
    print(f"Validated {len(inputs)} instances, {len(inputs) // len(COUNTS)} questions, seed {SEED}")
    print("Instances by hop:", Counter(l["hops"] for l in labels.values()))
    print("Instances by distractor count:", Counter(l["distractor_count"] for l in labels.values()))


if __name__ == "__main__":
    main()
