#!/usr/bin/env python3
# MIT License
#
# Copyright (c) the sonde-llm authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Score a sonde-llm kl-export/v1 bundle with the Python standard library.

Two commands, following `kl compare`'s arithmetic line for line:

    record --bundle B --base-url U --model M --out R
        Verify B, teacher-force each item's token_ids on U, and write a sonde-llm/kl/v1 candidate record at R.

    compare --bundle B R --json-out J
        Verify B, score R against B's reference positions, and write sonde-llm/kl-score/v1 at J. The `estimator`
        block names the number: forward KL over the reference's top-k plus one bucket for each side's tail mass.

A bundle's text_tier goes into both outputs; on the raw tier they go only into a directory holding .sonde-private,
and the console and errors name no path, corpus hash or token text.

Exit 2 on invalid input (a bundle that does not verify, another corpus, tier or tokenization, a raw-tier output
outside a marked directory); exit 1 when the server cannot produce the positions. Python 3.9+, no dependencies outside
the standard library.
"""

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.request

EXPORT_SCHEMA = "sonde-llm/kl-export/v1"
RECORD_SCHEMA = "sonde-llm/kl/v1"
LEGACY_RECORD_SCHEMA = "serve-kit/kl/v1"
SCORE_SCHEMA = "sonde-llm/kl-score/v1"
FLOOR = 1e-10
HASH_FROZEN = "frozen"
HASH_SAMPLED_V1 = "sampled/v1"
HASH_SAMPLED_V2 = "sampled/v2"
TOOL = {"name": "kl_score.py", "version": "1"}
TIMEOUT_S = 120


class Refused(Exception):
    """Invalid input: exit 2."""


class Failed(Exception):
    """The server could not produce the positions: exit 1."""


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(value):
    """The bytes `kl export` hashes: Python's json.dumps with sorted keys and compact separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def load_json(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise Refused(f"{path}: {e}")
    if raw.startswith(b"\x1f\x8b"):
        try:
            raw = gzip.decompress(raw)
        except OSError as e:
            raise Refused(f"{path}: corrupt gzip: {e}")
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise Refused(f"{path}: not JSON: {e}")


def write_json(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if path.endswith(".gz"):
        with open(path, "wb") as f:
            f.write(gzip.compress(text.encode("utf-8")))
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def corpus_category(item):
    return item.get("corpus_category") or item["category"]


def corpus_hash(bundle):
    """Recompute the bundle's corpus hash from its items and tier, as `Bundle::verify` does."""
    items = items_hash(bundle)
    tier = bundle.get("text_tier")
    return sha256_hex(json.dumps([items, tier], separators=(",", ":")).encode("utf-8")) if tier else items


def items_hash(bundle):
    kind = bundle.get("corpus_hash")
    items = bundle["items"]
    if kind == HASH_FROZEN:
        h = hashlib.sha256()
        for item in items:
            text = item["prompt"].get("text")
            if text is None:
                raise Refused(f"{item['id']}: a frozen-corpus prompt carries its `text`")
            h.update(f"{item['id']}\0{corpus_category(item)}\0{text}\0".encode("utf-8"))
        return "sha256:" + h.hexdigest()
    if kind in (HASH_SAMPLED_V1, HASH_SAMPLED_V2):
        rows = []
        for item in items:
            scored_from = item["scored_from"]
            ids = item["token_ids"]
            prompt_ids = ids[:scored_from]
            completion_ids = ids[scored_from:]
            if kind == HASH_SAMPLED_V2:
                rows.append([item["id"], corpus_category(item), item["prompt_sha256"], prompt_ids, completion_ids])
            else:
                rows.append([item["id"], corpus_category(item), prompt_ids, completion_ids])
        return sha256_hex(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    raise Refused(f"corpus_hash {kind!r} is none of {HASH_FROZEN}, {HASH_SAMPLED_V1}, {HASH_SAMPLED_V2}")


def verify_bundle(bundle):
    """Check the schema, bundle_sha256 first, then every prompt hash, position and the corpus hash."""
    if bundle.get("schema") != EXPORT_SCHEMA:
        raise Refused(f"schema {bundle.get('schema')!r}, expected {EXPORT_SCHEMA!r}")
    content = dict(bundle)
    claimed = content.pop("bundle_sha256", None)
    hashed = sha256_hex(canonical_json(content))
    if claimed != hashed:
        raise Refused(f"bundle_sha256 {claimed} but the bundle hashes to {hashed}")
    for item in bundle["items"]:
        prompt_hash = sha256_hex(canonical_json(item["prompt"]))
        if prompt_hash != item.get("prompt_sha256"):
            raise Refused(f"{item['id']}: prompt_sha256 {item.get('prompt_sha256')} but the prompt hashes to {prompt_hash}")
        scored_from = item["scored_from"]
        token_ids = item["token_ids"]
        positions = item["positions"]
        if scored_from + len(positions) != len(token_ids):
            raise Refused(
                f"{item['id']}: {len(positions)} positions from token {scored_from} do not cover {len(token_ids)} token IDs"
            )
        for at, (position, token_id) in enumerate(zip(positions, token_ids[scored_from:])):
            if position.get("id") != token_id:
                raise Refused(f"{item['id']}: position {at} names another token than token_ids, or none")
    hashed = corpus_hash(bundle)
    if hashed != bundle.get("corpus_sha256"):
        raise Refused(f"corpus_sha256 {bundle.get('corpus_sha256')} but the items hash to {hashed}")


def completions_url(base_url):
    base = base_url.rstrip("/")
    return base + "/completions" if base.endswith("/v1") else base + "/v1/completions"


def post_json(url, body):
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            raw = response.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise Failed(f"{url}: HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise Failed(f"{url}: {e.reason}")
    try:
        return json.loads(raw)
    except ValueError:
        raise Failed(f"{url}: the response is not JSON")


def parse_prompt_logprobs(body, k, token_ids):
    """vLLM's choices[0].prompt_logprobs, read as `kl::parse_prompt_logprobs` reads it."""
    try:
        listing = body["choices"][0]["prompt_logprobs"]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(listing, list) or len(listing) < 2:
        return None
    ids = token_ids if len(token_ids) == len(listing) else None
    out = []
    for at, entry in enumerate(listing):
        known = ids[at] if ids is not None else None
        if not isinstance(entry, dict):
            position = {}
            if known is not None:
                position["id"] = known
            out.append(position)
            continue
        entries = []
        for key, value in entry.items():
            try:
                token_id = int(key)
                logprob = float(value["logprob"])
            except (ValueError, KeyError, TypeError):
                return None
            rank = value.get("rank")
            rank = rank if isinstance(rank, int) and not isinstance(rank, bool) else None
            entries.append({"id": token_id, "logprob": logprob, "rank": rank, "text": value.get("decoded_token")})
        entries.sort(key=lambda e: -e["logprob"])
        in_top = [
            entry["rank"] is None and rank_at < k or entry["rank"] is not None and entry["rank"] <= k
            for rank_at, entry in enumerate(entries)
        ]
        top = []
        for entry_at, entry in enumerate(entries):
            if in_top[entry_at] and len(top) < k:
                alt = {"id": entry["id"], "logprob": entry["logprob"]}
                if entry["text"] is not None:
                    alt["text"] = entry["text"]
                top.append(alt)
        below = [entry for entry_at, entry in enumerate(entries) if not in_top[entry_at]]
        actual = known if known is not None else (below[0]["id"] if len(below) == 1 else None)
        own = next((entry for entry in entries if entry["id"] == actual), None)
        position = {}
        if actual is not None:
            position["id"] = actual
        if own is not None:
            if own["text"] is not None:
                position["text"] = own["text"]
            position["logprob"] = own["logprob"]
        if top:
            position["top"] = top
        out.append(position)
    return out


def distribution(alts, k, by_id):
    """One side's top-k as (key, probability), merged by key and most likely first."""
    merged = {}
    for alt in alts[:k]:
        key = alt.get("id") if by_id else alt.get("text")
        logprob = alt.get("logprob")
        if key is None or logprob is None:
            return None
        merged[key] = merged.get(key, 0.0) + math.exp(float(logprob))
    return sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))


def kl_parts(p, q):
    """Forward KL(P || Q) over P's top-k and one tail bucket each, with both tail masses; `kl_divergence`'s maths."""
    p_sum = sum(prob for _, prob in p)
    scale = 1.0 / p_sum if p_sum > 1.0 else 1.0
    p_tail = max(1.0 - p_sum * scale, 0.0)
    q_raw_sum = sum(prob for _, prob in q)
    q_scale = 1.0 / q_raw_sum if q_raw_sum > 1.0 else 1.0
    qs = {k: v * q_scale for k, v in q}
    q_sum = min(q_raw_sum * q_scale, 1.0)
    q_kth = q[-1][1] * q_scale if q else 0.0
    missing = sum(1 for key, _ in p if key not in qs)
    unseen = min((1.0 - q_sum) / (missing + 1.0), q_kth)
    covered = 0.0
    kl = 0.0
    for key, prob in p:
        pi = prob * scale
        qi = max(qs.get(key, unseen), FLOOR)
        covered += qi
        if pi > 0.0:
            kl += pi * math.log(pi / qi)
    if p_tail > 0.0:
        kl += p_tail * math.log(p_tail / max(1.0 - covered, FLOOR))
    return max(kl, 0.0), p_tail, 1.0 - q_sum


def mean0(values):
    return sum(values) / len(values) if values else 0.0


def percentile(values, q):
    """Nearest rank, as `stats::percentile`: half away from zero, not Python's banker's round."""
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return None
    index = int(math.floor(q * (len(finite) - 1) + 0.5))
    return finite[index]


def same_token(a, b):
    if a.get("id") is not None and b.get("id") is not None:
        return a["id"] == b["id"]
    if a.get("text") is not None and b.get("text") is not None:
        return a["text"] == b["text"]
    return None


def shown(position, raw):
    if position.get("id") is not None:
        return str(position["id"])
    return "a token without an ID" if raw else json.dumps(position.get("text"))


def tier_of(bundle, *outputs):
    """The bundle's text tier (None: public). A raw-tier output is private: it goes only into a directory holding a
    .sonde-private marker, checked before any request."""
    tier = bundle.get("text_tier")
    for path in outputs:
        if tier == "raw":
            if os.path.islink(path):
                raise Refused("a raw-tier output refuses a symlink destination")
            marker = os.path.join(os.path.dirname(os.path.abspath(path)), ".sonde-private")
            if not os.path.isfile(marker):
                raise Refused("a raw-tier output goes only into a directory holding .sonde-private")
    return tier


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score a sonde-llm kl-export/v1 bundle with the Python standard library."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record", help="teacher-force the bundle's token IDs on a server and write a candidate record")
    record.add_argument("--bundle", required=True, help="kl-export/v1 bundle")
    record.add_argument("--base-url", required=True, help="server base URL (with or without /v1)")
    record.add_argument("--model", required=True, help="model id to send")
    record.add_argument("--out", required=True, help="candidate record path (gzip when it ends in .gz)")
    compare = sub.add_parser("compare", help="score a candidate record against the bundle's reference")
    compare.add_argument("--bundle", required=True, help="kl-export/v1 bundle")
    compare.add_argument("record", help="candidate record written by `record`")
    compare.add_argument("--json-out", required=True, help="score path (gzip when it ends in .gz)")
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            bundle = load_json(args.bundle)
            verify_bundle(bundle)
            tier = tier_of(bundle, args.out)
            k = int(bundle["reference"]["top_logprobs"])
            url = completions_url(args.base_url)
            items = []
            for source in bundle["items"]:
                token_ids = source["token_ids"]
                body = {
                    "model": args.model,
                    "prompt": token_ids,
                    "max_tokens": 1,
                    "temperature": 0,
                    "stream": False,
                    "prompt_logprobs": k,
                }
                positions = parse_prompt_logprobs(post_json(url, body), k, token_ids)
                if positions is None:
                    raise Failed(f"{source['id']}: no usable prompt_logprobs (does the server offer them?)")
                if len(positions) != len(token_ids):
                    raise Failed(f"{source['id']}: prompt_logprobs cover {len(positions)} of {len(token_ids)} tokens")
                scored = positions[source["scored_from"] :]
                if len(scored) != len(source["positions"]):
                    raise Failed(
                        f"{source['id']}: {len(scored)} scored positions, the bundle has {len(source['positions'])}"
                    )
                items.append({"id": source["id"], "category": source["category"], "positions": scored})
            write_json(
                args.out,
                {
                    "schema": RECORD_SCHEMA,
                    "tool": TOOL,
                    "created_utc": now_utc(),
                    "model": args.model,
                    "method": "prompt_logprobs",
                    "corpus_sha256": bundle["corpus_sha256"],
                    "top_logprobs": k,
                    "items": items,
                    **({"text_tier": tier} if tier else {}),
                },
            )
            where = f"{args.out} (corpus {bundle['corpus_sha256']})"
            if tier == "raw":
                where = "the --out file (corpus not shown: raw tier)"
            print(f"record: {where}, {len(items)} items")
        else:
            bundle = load_json(args.bundle)
            verify_bundle(bundle)
            tier = tier_of(bundle, args.json_out)
            candidate = load_json(args.record)
            if candidate.get("text_tier") != tier:
                theirs = candidate.get("text_tier") or "public"
                raise Refused(f"text tiers differ: the bundle {tier or 'public'}, the candidate {theirs}")
            if candidate.get("schema") not in (RECORD_SCHEMA, LEGACY_RECORD_SCHEMA):
                raise Refused(
                    f"the candidate is not a {RECORD_SCHEMA} record (schema {candidate.get('schema')!r})"
                )
            raw = tier == "raw"
            if candidate.get("corpus_sha256") != bundle.get("corpus_sha256"):
                raise Refused(
                    "not comparable: the candidate scored another corpus"
                    if raw
                    else f"not comparable: corpus {candidate.get('corpus_sha256')} vs {bundle.get('corpus_sha256')}"
                )
            k = min(int(bundle["reference"]["top_logprobs"]), int(candidate["top_logprobs"]))
            reference_by_id = {item["id"]: item for item in bundle["items"]}
            candidate_by_id = {item["id"]: item for item in candidate["items"]}

            def all_alts(items):
                for item in items:
                    for position in item.get("positions", []):
                        yield from position.get("top", [])

            by_id = all(alt.get("id") is not None for alt in all_alts(bundle["items"])) and all(
                alt.get("id") is not None for alt in all_alts(candidate["items"])
            )
            kls, top1, top5, deltas, tails_p, tails_q = [], [], [], [], [], []
            categories = {}
            uncovered = 0
            for reference in bundle["items"]:
                match = candidate_by_id.get(reference["id"])
                if match is None:
                    raise Refused(f"the candidate has no item {reference['id']}")
                reference_positions = reference["positions"]
                candidate_positions = match.get("positions", [])
                if len(reference_positions) != len(candidate_positions):
                    raise Refused(
                        f"tokenized differently: {reference['id']} is {len(reference_positions)} tokens in the "
                        f"reference and {len(candidate_positions)} in the candidate"
                    )
                for at, (base, cand) in enumerate(zip(reference_positions, candidate_positions)):
                    same = same_token(base, cand)
                    if same is False:
                        raise Refused(
                            f"tokenized differently: {reference['id']} token {at} is {shown(base, raw)} in the reference "
                            f"and {shown(cand, raw)} in the candidate"
                        )
                    if base.get("logprob") is not None and cand.get("logprob") is not None:
                        deltas.append(abs(float(base["logprob"]) - float(cand["logprob"])))
                    base_top = base.get("top") or []
                    cand_top = cand.get("top") or []
                    if not base_top or not cand_top:
                        if at > 0 or (not base_top) != (not cand_top):
                            uncovered += 1
                        continue
                    p = distribution(base_top, k, by_id)
                    q = distribution(cand_top, k, by_id)
                    if p is None or q is None:
                        uncovered += 1
                        continue
                    divergence, p_tail, q_tail = kl_parts(p, q)
                    agree = (p[0][0] if p else None) == (q[0][0] if q else None)
                    n5 = max(1, min(min(len(p), len(q)), 5))
                    shared5 = sum(1 for key, _ in p[:5] if any(key == other for other, _ in q[:5]))
                    kls.append(divergence)
                    top1.append(1.0 if agree else 0.0)
                    top5.append(min(shared5 / n5, 1.0))
                    tails_p.append(p_tail)
                    tails_q.append(q_tail)
                    group = categories.setdefault(reference["category"], ([], []))
                    group[0].append(divergence)
                    group[1].append(1.0 if agree else 0.0)
            score = {
                "schema": SCORE_SCHEMA,
                "tool": TOOL,
                "created_utc": now_utc(),
                "corpus_sha256": bundle["corpus_sha256"],
                "top_logprobs": k,
                "matched_by": "token_id" if by_id else "token_text",
                "positions": len(kls),
                "uncovered": uncovered,
                "mean_kl": mean0(kls),
                "p95_kl": percentile(kls, 0.95) or 0.0,
                "max_kl": max(kls) if kls else 0.0,
                "top1_agreement": mean0(top1),
                "top5_agreement": mean0(top5),
                "mean_abs_delta_logprob": mean0(deltas) if deltas else None,
                "delta_positions": len(deltas),
                "categories": [
                    {
                        "category": category,
                        "positions": len(values[0]),
                        "mean_kl": mean0(values[0]),
                        "top1_agreement": mean0(values[1]),
                    }
                    for category, values in sorted(categories.items())
                ],
                "estimator": {
                    "name": "topk-tail-bucket",
                    "k": k,
                    "floor": FLOOR,
                    "reference_tail_mass_mean": mean0(tails_p) if tails_p else None,
                    "candidate_tail_mass_mean": mean0(tails_q) if tails_q else None,
                    "uncovered_positions": uncovered,
                },
                **({"text_tier": tier} if tier else {}),
            }
            write_json(args.json_out, score)
            print(
                f"score: {'the --json-out file' if raw else args.json_out} (positions {score['positions']}, "
                f"mean KL {score['mean_kl']:.4f} nats, "
                f"top-1 {score['top1_agreement'] * 100.0:.2f} %, top-5 {score['top5_agreement'] * 100.0:.2f} %)"
            )
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Failed as e:
        print(f"failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
