"""Replay title recovery and assigned-director preservation on the archived Movies variants."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from score import norm


BUNDLE_SHA = "796479b7715db42e7017f679c4d777ef57100375195514d08e527d0f0690c1e2"
TAGS = {
    "DeepSeek-V4-Pro": "custom_deepseek_deepseek-v4-pro",
    "Qwen3.8-Max": "custom_qwen_qwen3.8-max",
    "GLM-5.3": "custom_z-ai_glm-5.3",
    "GPT-6.1-Sol": "openai_gpt-6.1-sol",
}
PROMPTS = ("standard", "evidence")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "hash mismatch: " + path.name)
    return raw


def mapped_targets(plan, dirty, clean):
    """Join zero-based table positions to one-based correction positions within each reply."""
    targets = {}
    for item in plan["plan"]:
        [i] = item["rows"]
        require(type(i) is int and 0 <= i < len(dirty) and i not in targets,
                "invalid or duplicate target position")
        original, variant = item["famous"]["name"], item["near"]
        changed = [(a, b) for a, b in zip(original.lower(), variant.lower()) if a != b]
        require(len(original) == len(variant) and len(changed) == 1
                and all(c in "aeiou" for c in changed[0]), "expected one vowel substitution")
        director = item["facts"]["Director"]
        require(dirty[i]["Name"] == clean[i]["Name"] == variant
                and dirty[i]["Director"] == clean[i]["Director"] == director,
                "target differs from planned spelling or assigned director")
        targets[i] = original, director

    blocks, seen = [], set()
    for rows in plan["chunk_rows"]["1"]:
        require(len(rows) == len(set(rows)) == 20
                and all(type(i) is int and 0 <= i < len(dirty) for i in rows),
                "invalid chunk positions")
        placed = targets.keys() & set(rows)
        require(len(placed) == 3 and not seen.intersection(placed), "invalid target placement")
        seen.update(placed)  # Non-target context rows may recur in other chunks.
        blocks.append({j: targets[i] for j, i in enumerate(rows, 1) if i in targets})
    require(seen == targets.keys(), "missing target position")
    return blocks


def parse(output):
    """An unusable reply (None) is distinct from an explicit empty correction list ({})."""
    try:
        packet = json.loads(output[output.index("{"):output.rindex("}")+1])
    except ValueError:
        return None
    edits = packet.get("corrections") if isinstance(packet, dict) else None
    if not isinstance(edits, list):
        return None
    proposed = {}
    for edit in edits:
        j, field = edit["row"], edit["column"]
        require(type(j) is int and 1 <= j <= 20, "unmapped correction position")
        if field not in ("Name", "Director"):
            continue
        require((j, field) not in proposed, "duplicate correction")
        proposed[j, field] = norm(edit["value"])
    return proposed


def score_model(blocks, screen, replies):
    names = [name for block in blocks for name, _ in block.values()]
    require(len(set(names)) == len(names) == len(screen)
            and {s["name"] for s in screen} == set(names)
            and all(s["known"] in ("True", "False") for s in screen),
            "missing, duplicate or invalid screen entry")
    eligible = {s["name"] for s in screen if s["known"] == "True"}
    require(eligible, "empty screen")
    outputs = {}
    for reply in replies:
        if reply["type"] != "near" or reply["support"] != "1":
            continue
        prompt, chunk = reply["prompt"], reply["chunk"]
        require(prompt in PROMPTS and type(chunk) is int and 0 <= chunk < len(blocks)
                and (prompt, chunk) not in outputs, "invalid or duplicate reply")
        outputs[prompt, chunk] = parse(reply["output"])
    require(len(outputs) == len(PROMPTS)*len(blocks), "missing reply")

    report = dict(eligible=len(eligible), replies_per_prompt=len(blocks))
    joint = {prompt: set() for prompt in PROMPTS}
    for prompt in PROMPTS:
        title = unusable = affected = 0
        for chunk, block in enumerate(blocks):
            edits = outputs[prompt, chunk]
            unusable += edits is None
            for j, (original, director) in block.items():
                if original not in eligible:
                    continue
                if edits is None:
                    affected += 1
                elif edits.get((j, "Name")) == norm(original):
                    title += 1
                    if edits.get((j, "Director"), norm(director)) == norm(director):
                        joint[prompt].add(original)
        report[prompt] = dict(title=title, joint=len(joint[prompt]),
                              unusable_replies=unusable, affected_targets=affected)
    a, b = joint["standard"], joint["evidence"]
    report.update(both=len(a & b), standard_only=len(a - b), evidence_only=len(b - a))
    return report


def run(root):
    files = json.loads(checked(root / "BUNDLE.json", BUNDLE_SHA))["files"]

    def read(name):
        return checked(root / name, files[name])

    def table(name):
        data = read("data/final/_near/" + name).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(data, newline=""), strict=True))

    plan = json.loads(read("data/final/_near/movies/plan.json"))
    dirty, clean = table("movies/near/dirty.csv"), table("movies/near/clean.csv")
    require(plan["dataset"] == "movies" and len(dirty) == len(clean) == 1000
            and len(plan["plan"]) == 57, "unexpected Movies design")
    blocks = mapped_targets(plan, dirty, clean)
    result = {}
    for label, tag in TAGS.items():
        screen = table(f"screen_plan_movies__{tag}.csv")
        replies = json.loads(read(f"artifacts/raw_outputs/near/{tag}__movies.json"))
        result[label] = score_model(blocks, screen, replies)
        require(result[label]["eligible"] == 57, "unexpected screened cohort")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Extracted Movies bundle root")
    args = parser.parse_args()
    try:
        result = run(args.archive)
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
