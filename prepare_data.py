"""Convert the MIDSim CSV snapshot into chronological, platform-local MOIGuide input."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path


PLATFORMS = ("weibo", "rednote", "twitter")
EMBEDDING_DIM = 32
NULL_IDS = {"", "0", "-1", "null", "none", "nan"}
LINK = re.compile(r"(?:https?://|www\.)\S+", re.I)
HANDLE = re.compile(r"@[\w\-·]+")
TEXTLESS = {"转发微博", "轉發微博", "转发", "轉發", "[图片]", "[圖片]"}
TWITTER_REFS = (
    ("reply", "replyedTweet_id"),
    ("quote", "quotedTweet_id"),
    ("repost", "retweetedTweet_id"),
)


def source_id(value):
    value = (value or "").strip()
    return "" if value.lower() in NULL_IDS else value


def clean_text(value, weibo_repost=False):
    """Retain the author's newly expressed text, removing common forwarding boilerplate."""
    value = html.unescape(unicodedata.normalize("NFKC", value or ""))
    if weibo_repost:
        value = re.split(r"//\s*@", value, maxsplit=1)[0]
    value = re.sub(r"<[^>\n]{1,200}>", " ", value)
    value = HANDLE.sub(" ", LINK.sub(" ", value))
    value = " ".join(value.split())
    return "" if value.strip(" :：。.!！") in TEXTLESS else value


def text_features(value):
    """Deterministic signed character bigram/trigram counts, without corpus fitting."""
    value = re.sub(r"\d+", "0", value.casefold())
    padded = "^" + value + "$"
    buckets = [0] * EMBEDDING_DIM
    for width in (2, 3):
        for start in range(len(padded) - width + 1):
            gram = padded[start:start + width].encode("utf-8")
            digest = hashlib.blake2b(gram, digest_size=4, person=b"moi-text").digest()
            index = int.from_bytes(digest[:3], "big") % EMBEDDING_DIM
            buckets[index] += 1 if digest[3] & 1 else -1
    norm = math.sqrt(sum(count * count for count in buckets)) or 1.0
    return [round(count / norm, 5) for count in buckets]


class Source:
    def __init__(self, archive, platform):
        self.archive = archive
        choices = [
            name.rsplit("/", 1)[0]
            for name in archive.namelist()
            if name.endswith(f"{platform}/notes.csv")
            and "__MACOSX/" not in name
            and name.split("/")[-2] == platform
        ]
        if len(choices) != 1:
            raise ValueError(f"{platform}: expected one platform directory containing notes.csv")
        self.folder = choices[0]

    def rows(self, name):
        with self.archive.open(f"{self.folder}/{name}.csv") as stream:
            with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
                yield from csv.DictReader(text)


@dataclass
class Record:
    identifier: str
    user: str
    thread: str
    timestamp: int
    text: str
    refs: dict = field(default_factory=dict)


def read_events(source, platform, counts):
    records = {}
    files = ("notes", "comments" if platform == "rednote" else "reposts")
    for table in files:
        for row in source.rows(table):
            counts[f"{table}_rows"] += 1
            is_note = table == "notes"
            if platform == "weibo":
                identifier = source_id(row["note_id" if is_note else "repost_id"])
                parent = source_id(row.get("retweeted_note_id"))
                thread = parent or identifier
                refs = {"repost": parent} if parent else {}
                text = clean_text(row["content"], weibo_repost=bool(parent))
                timestamp = row["create_time"]
            elif platform == "rednote":
                identifier = source_id(row["note_id" if is_note else "comment_id"])
                thread = source_id(row["note_id"])
                if is_note:
                    refs = {}
                    text = clean_text(" ".join((row["title"], row["desc"])))
                else:
                    parent = source_id(row["parent_comment_id"])
                    refs = {"reply": parent} if parent else {"comment": thread}
                    text = clean_text(row["content"])
                timestamp = row["time" if is_note else "create_time"]
            else:
                identifier = source_id(row["tweet_id"])
                thread = source_id(row["conversation_id"]) or identifier
                refs = {kind: source_id(row[field]) for kind, field in TWITTER_REFS
                        if source_id(row[field])}
                text = "" if "repost" in refs else clean_text(row["content"])
                timestamp = row["create_time"]

            # RedNote stores milliseconds. Other platforms store Unix seconds.
            if not timestamp.strip():
                counts["missing_time"] += 1
                continue
            user = source_id(row["user_id"])
            if not all((identifier, thread, user)):
                counts["missing_id"] += 1
                continue
            millis = int(timestamp) * (1 if platform == "rednote" else 1000)
            if identifier in records:
                counts["merged_duplicates"] += 1
                current = records[identifier]
                if (current.user, current.thread, current.timestamp, current.text) != (
                        user, thread, millis, text):
                    raise ValueError(f"{platform}: duplicate event has conflicting authorship, time or text")
                for kind, parent in refs.items():
                    if kind in current.refs and current.refs[kind] != parent:
                        raise ValueError(f"{platform}: duplicate event has contradictory {kind} parents")
                current.refs.update(refs)
            else:
                records[identifier] = Record(identifier, user, thread, millis, text, refs)
    return records


def read_mentions(source, platform):
    key = {"weibo": "repost_id", "rednote": "comment_id", "twitter": "tweet_id"}[platform]
    mentions = defaultdict(set)
    for row in source.rows("at_relations"):
        event, target = source_id(row[key]), source_id(row["at_user_id"])
        if event and target:
            mentions[event].add(target)
    return mentions


class LocalIds:
    """Allocate platform-local numbers in first-observed order on the fixed input snapshot."""
    def __init__(self, prefix, mapping):
        self.prefix = prefix
        self.mapping = mapping
        aliases = list(mapping.values())
        if any(not isinstance(v, str) or not re.fullmatch(prefix + r"\d{4,}", v) for v in aliases):
            raise ValueError("invalid aliases in the private ID map")
        if len(aliases) != len(set(aliases)):
            raise ValueError("duplicate aliases in the private ID map")
        self.next_index = 1 + max((int(v[1:]) for v in aliases), default=0)

    def __call__(self, raw):
        if raw not in self.mapping:
            self.mapping[raw] = f"{self.prefix}{self.next_index:04d}"
            self.next_index += 1
        return self.mapping[raw]


def convert(archive, platform, max_threads=0, max_events=0, include_text=False, mappings=None):
    counts = Counter()
    source = Source(archive, platform)
    records = read_events(source, platform, counts)
    mentions = read_mentions(source, platform)
    if not records:
        raise ValueError(f"{platform}: no timestamped events")

    # Tie breaks use the raw identifier only to make equal timestamps deterministic.
    ordered = sorted(records.values(), key=lambda r: (r.timestamp, bool(r.refs), r.identifier))
    if mappings is None:
        mappings = {}
    event_ids, user_ids, thread_ids = (LocalIds(x, mappings.setdefault(x, {})) for x in ("e", "u", "t"))
    selected = []
    chosen_threads = set()
    for rec in ordered:
        event_ids(rec.identifier)
        user_ids(rec.user)
        thread_ids(rec.thread)
        for target in sorted(mentions[rec.identifier]):
            user_ids(target)
        if not max_threads or rec.thread in chosen_threads or len(chosen_threads) < max_threads:
            if not max_events or len(selected) < max_events:
                selected.append(rec)
                chosen_threads.add(rec.thread)

    included = {rec.identifier for rec in selected}
    users = set()
    threads = {}
    result = []
    order = {"reply": 0, "quote": 1, "repost": 2, "comment": 3}
    start = ordered[0].timestamp
    for rec in selected:
        user = user_ids(rec.user)
        users.add(user)
        thread = thread_ids(rec.thread)
        threads.setdefault(thread, {"id": thread})
        edges = []
        for kind in sorted(rec.refs, key=order.__getitem__):
            target = rec.refs[kind]
            observable = target in included and records[target].timestamp <= rec.timestamp
            edges.append({"kind": kind, "event": event_ids(target) if observable else None})
        event = {
            "id": event_ids(rec.identifier), "user": user, "thread": thread,
            "time": round((rec.timestamp - start) / 3600000, 9),
            "kind": edges[0]["kind"] if edges else "post",
            "parent": edges[0]["event"] if edges else None,
            "has_text": bool(rec.text),
        }
        if edges:
            event["references"] = edges
        if rec.text:
            if include_text:
                event["text"] = rec.text
            else:
                event["embedding"] = text_features(rec.text)
        targets = sorted(user_ids(target) for target in mentions[rec.identifier])
        if targets:
            users.update(targets)
            event["mentions"] = targets
        result.append(event)

    counts["events_written"] = len(result)
    counts["unresolved_parent"] = sum(e["parent"] is None and e["kind"] != "post" for e in result)
    data = {
        "schema_version": 1, "platform": platform,
        "embedding_source": "local_text" if include_text else "hashed_char_ngram",
        "users": [{"id": uid} for uid in sorted(users)], "threads": list(threads.values()),
        "events": result,
    }
    if not include_text:
        data["embedding_dim"] = EMBEDDING_DIM
    return data, counts


def write_json(path, data):
    # An interrupted write must leave the previously valid dataset intact.
    pending = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    temporary = Path(pending.name)
    try:
        with pending:
            json.dump(data, pending, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            pending.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def convert_with_map(path, archive, platform, args):
    """Reserve aliases transactionally when multiple snapshots use one private map."""
    path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS aliases (kind TEXT, raw_id TEXT, local_id TEXT UNIQUE, "
                   "PRIMARY KEY (kind, raw_id))")
        mappings = defaultdict(dict)
        for kind, raw, local in db.execute("SELECT kind, raw_id, local_id FROM aliases"):
            mappings[kind][raw] = local
        data, counts = convert(archive, platform, args.max_threads, args.max_events,
                               args.local_text, mappings)
        db.executemany("INSERT OR IGNORE INTO aliases VALUES (?, ?, ?)",
                       ((k, raw, local) for k, group in mappings.items() for raw, local in group.items()))
        return data, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local MIDSim datasets.zip")
    parser.add_argument("--output", type=Path, required=True, help="Directory for platform JSON files")
    parser.add_argument("--platform", choices=PLATFORMS, action="append", help="Repeat to select platforms")
    parser.add_argument("--max-threads", type=int, default=0, help="First N observed threads; 0 = all")
    parser.add_argument("--max-events", type=int, default=0, help="First N retained events; 0 = all")
    parser.add_argument("--local-text", action="store_true",
                        help="Include cleaned text for private local encoding; never use for shared examples")
    parser.add_argument("--id-map-dir", type=Path,
                        help="Private directory outside this project; load/update stable ID maps across snapshots")
    args = parser.parse_args()
    if args.max_events < 0 or args.max_threads < 0:
        parser.error("sample limits must be nonnegative")
    project = Path(__file__).resolve().parent
    output = args.output.resolve()
    if args.local_text and (output == project or project in output.parents):
        parser.error("choose an output outside the project for private text")
    map_dir = args.id_map_dir.resolve() if args.id_map_dir else None
    if map_dir:
        if map_dir == project or project in map_dir.parents or map_dir == output or output in map_dir.parents:
            parser.error("choose a separate private ID map directory outside the project and output")
        map_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        for platform in dict.fromkeys(args.platform or PLATFORMS):
            if map_dir:
                data, counts = convert_with_map(map_dir / f"{platform}.sqlite3", archive, platform, args)
            else:
                data, counts = convert(archive, platform, args.max_threads, args.max_events, args.local_text)
            write_json(output / f"{platform}.json", data)
            print(f"{platform}: " + ", ".join(f"{k}={n}" for k, n in sorted(counts.items())), file=sys.stderr)


if __name__ == "__main__":
    main()
