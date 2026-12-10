"""Fixed, nonoverlapping calibration and held-out text streams."""

import json
from pathlib import Path

EVALUATION = {"wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1", "test"),
              "c4": ("allenai/c4", "en", "validation")}
CALIBRATION = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train")


def cached_windows(path, corpus, revision, length, limit):
    cache = json.loads(Path(path).read_text(encoding="utf-8"))
    settings = cache["settings"]
    if settings["corpus"] != corpus or settings["revision"] != revision:
        raise ValueError(f"token window configuration does not match {path}")
    rows = cache["windows"]
    if length > settings["length"]:
        # Cached windows advance by `length` and retain the next target token.
        # Join only complete, overlapping runs of the original contiguous stream.
        import math

        stride = math.ceil(length / settings["length"])
        combined = []
        for start in range(0, len(rows) - stride + 1, stride):
            group = rows[start:start + stride]
            if any(a[-1] != b[0] for a, b in zip(group, group[1:])):
                raise ValueError(f"cached token windows are not contiguous in {path}")
            combined.append([token for window in group[:-1] for token in window[:-1]] + group[-1])
        rows = combined
    if limit is not None and len(rows) < limit:
        raise ValueError(f"{path} has {len(rows)} windows, expected {limit}")
    return [tokens[:length + 1] for tokens in rows[:limit]]


def text_windows(tokenizer, dataset, length, *, limit=None, tail=False, seed=None):
    from datasets import load_dataset

    path, config, split = dataset
    rows = load_dataset(path, config, split=split, streaming=True)
    if seed is not None:
        rows = rows.shuffle(seed=seed, buffer_size=256)
    pending = []
    emitted = 0
    for row in rows:
        text = row["text"].strip()
        if not text:
            continue
        pending.extend(tokenizer.encode(text, add_special_tokens=False, verbose=False))
        if tokenizer.eos_token_id is not None:
            pending.append(tokenizer.eos_token_id)
        while len(pending) > length:
            yield pending[:length + 1]
            emitted += 1
            if limit is not None and emitted >= limit:
                return
            pending = pending[length:]
    if tail and len(pending) > 1:
        yield pending
