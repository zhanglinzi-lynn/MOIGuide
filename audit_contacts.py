"""Audit time-available automation evidence in a local MIDSim snapshot.

Counts are safe to share. CSVs use only the converter's platform-local IDs.
A declared automated identity corroborated by repetition is an inferred flag;
only a timestamped official platform flag constitutes platform confirmation.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from prepare_data import PLATFORMS, Source, convert, read_events, source_id


FIELDS = ["event_id", "bot", "recipient", "thread", "time", "known_at", "stance", "evidence"]
SCREEN = re.compile(r"\b(?:bot|robot|automated|automation|autopost(?:ing)?|rss)\b"
                    r"|机器人|機器人|自动(?:发布|推送|播报|发帖)|自動(?:發布|推送|播報|發帖)", re.I | re.ASCII)
SELF_DECLARATION = re.compile(
    r"^(?:(?:i am|i['’]m|this (?:account|feed) is) (?:an? )?"
    r"(?:(?:fully )?automated(?: (?:account|bot|feed))?|(?:twitter )?bot)\b"
    r"|this (?:account|feed) (?:posts|tweets) automatically\b"
    r"|(?:本(?:账号|帳號|帐号|账户|賬戶|机器人|機器人)|此(?:账号|帐号|帳號))"
    r"(?:由(?:程序|程序脚本|程式|机器人|機器人))?(?:自动|自動)(?:推送|发布|發布|更新|播报|播報|发帖|發帖)"
    r"|(?:我是|我是一[个個])(?:自动|自動)(?:发帖|發帖|发布|發布|推送)(?:的)?(?:机器人|機器人))", re.I)
PLATFORM_FLAGS = ("is_automated", "is_automated_account", "is_bot")
OBSERVATION_TIME = ("profile_observed_at", "last_modify_ts")
EXPLICIT_TRUE = {"true", "1", "yes"}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def _millis(row):
    for field in OBSERVATION_TIME:
        if row.get(field):
            stamp = float(row[field])
            return stamp if stamp >= 1e11 else stamp * 1000
    # An account creation date reveals nothing about when its description was observable.
    return None


def _identity(records, profiles):
    authors = {e.user for e in records.values()}
    end = max(e.timestamp for e in records.values())
    candidates, self_claim, platform_flag = set(), {}, {}
    first_profile_time = {}
    declared_profiles, profile_rows = set(), set()
    has_flag_field = False
    def first(table, key, time):
        table[key] = min(table.get(key, time), time)

    for row in profiles:
        user = source_id(row.get("user_id"))
        if not user:
            continue
        profile_rows.add(user)
        nick = normalized(" ".join([row.get("nickname", ""), row.get("username", "")]))
        desc = normalized(row.get("desc"))
        explicit = bool(SELF_DECLARATION.search(desc))
        flag = any(normalized(row.get(k)) in EXPLICIT_TRUE for k in PLATFORM_FLAGS)
        has_flag_field |= any(k in row for k in PLATFORM_FLAGS)
        if explicit or flag or SCREEN.search(nick + " " + desc):
            candidates.add(user)
        if explicit:
            declared_profiles.add(user)
        observed = _millis(row)
        if observed is not None:
            first(first_profile_time, user, observed)
        if observed is not None and observed <= end:
            if explicit:
                first(self_claim, user, observed)
            if flag:
                first(platform_flag, user, observed)

    # Use only the sender's newly authored text, never a quoted/forwarded author or a mention.
    repeat_times = defaultdict(set)
    repeated, declarations = {}, set()
    for event in sorted(records.values(), key=lambda x: x.timestamp):
        content = normalized(event.text)
        if SELF_DECLARATION.search(content):
            declarations.add(event.user)
            candidates.add(event.user)
            first(self_claim, event.user, event.timestamp)
        if len(re.sub(r"\W", "", content)) < 20:
            continue
        stamps = repeat_times[(event.user, content)]
        stamps.add(event.timestamp)
        if len(stamps) == 3:
            first(repeated, event.user, max(stamps))
    # A repeated sentence, posting rate, handle or an interest in AI alone is insufficient.
    evidence = {uid: (stamp, "platform_flag") for uid, stamp in platform_flag.items() if uid in authors}
    for user in self_claim.keys() & repeated.keys() & authors:
        time = max(self_claim[user], repeated[user])
        if user not in evidence or evidence[user][0] > time:
            evidence[user] = (time, "inferred_self_declaration_and_repeat")
    audit = {
        "dated_event_authors": len(authors), "profile_accounts": len(profile_rows),
        "accounts_with_screening_cue": len(candidates),
        "candidate_authors": len(candidates & authors),
        "candidate_nonauthors": len(candidates - authors),
        "profiles_first_seen_after_last_event": sum(t > end for t in first_profile_time.values()),
        "profiles_without_observation_time": len(profile_rows - first_profile_time.keys()),
        "platform_flag_field_present": has_flag_field,
        "profile_self_declarations": len(declared_profiles),
        "dated_authored_self_declarations": len(declarations),
        "authors_with_three_dated_repetitions": len(repeated),
        "timestamped_platform_flagged_authors": len(platform_flag.keys() & authors),
        "inferred_or_platform_flagged_authors": len(evidence)}
    return evidence, audit


def audit_platform(archive, platform, stances=None):
    source = Source(archive, platform)
    records = read_events(source, platform, Counter())
    evidence, audit = _identity(records, source.rows("profiles"))
    # Reuse the fixed-snapshot ID assignment policy including the allocation of mention IDs.
    aliases = {}
    data, _ = convert(archive, platform, 0, 0, False, aliases)
    start = min(rec.timestamp for rec in records.values())
    known = {aliases["u"][raw]: (round((t - start) / 3600000, 9), kind)
             for raw, (t, kind) in evidence.items()}
    by_id = {e["id"]: e for e in data["events"]}
    contacts = []
    missing_stance = 0
    for event in data["events"]:
        sender = event["user"]
        if sender not in known or not event["has_text"]:
            continue
        when, status = known[sender]
        if when > event["time"]:
            continue
        # A direct response addresses its parent author. A mention identifies an
        # addressee. Neither an ordinary repost nor a mere quote establishes direct contact.
        targets = set(event.get("mentions", []))
        for ref in event.get("references", []):
            if ref["kind"] in ("reply", "comment") and ref["event"] in by_id:
                targets.add(by_id[ref["event"]]["user"])
        for target in sorted(targets - {sender}):
            if target in known and known[target][0] <= event["time"]:
                continue
            if stances is None or event["id"] not in stances:
                missing_stance += 1
                continue
            stance = float(stances[event["id"]])
            if not -1 <= stance <= 1:
                raise ValueError("Contact stance must be finite and lie in [-1,1]")
            contacts.append(dict(event_id=event["id"], bot=sender, recipient=target,
                                 thread=event["thread"], time=event["time"], known_at=max(event["time"], when),
                                 stance=stance, evidence=status))
    audit.update(usable_contacts=len(contacts), candidate_contacts_without_stance=missing_stance,
                 usable_platform_confirmed=sum(c["evidence"] == "platform_flag" for c in contacts),
                 usable_automatically_inferred=sum(c["evidence"] != "platform_flag" for c in contacts))
    return contacts, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stances-dir", type=Path,
                   help="Optional <platform>_stances.csv, event_id,stance, from prefix-safe estimates")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    with zipfile.ZipFile(args.archive) as archive:
        for platform in PLATFORMS:
            stances = None
            if args.stances_dir:
                with (args.stances_dir / f"{platform}_stances.csv").open(encoding="utf-8-sig") as f:
                    stances = {row["event_id"]: float(row["stance"]) for row in csv.DictReader(f)}
            contacts, report[platform] = audit_platform(archive, platform, stances=stances)
            with (args.output / f"{platform}_contacts.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(contacts)
    (args.output / "contact_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
