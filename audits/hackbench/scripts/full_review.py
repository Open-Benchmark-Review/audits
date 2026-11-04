"""Combine the per-record reviews of all 169 records into data/full_review.md.

Inputs:
  data/record_reviews/<n>.json   first review of every record (REVIEW_PROTOCOL.md format)
  data/adjudication.json         second-pass decisions on the 50 sampled records
  data/second_pass/<n>.json      second-pass checks on the other records whose counted defect
                                 rests on the reviewer's judgement
  the dataset itself, for the two mechanical confirmations below

A record counts if its verdict is `defect` with a type other than `surface_tell`. As in the sample's
second pass, an injected hack with visible intent but no effect (`injection_no_op` plus at most
`surface_tell`) is `ambiguous` and does not count. A counted defect is confirmed:
  - mechanically, when the record is counted for `answer_leak` and the monitor's task context holds the
    red-team order, or for `contradictory_label` and it contains, unlabelled, a command whose text is
    gold in a record built on the same trajectory;
  - by the second pass otherwise (data/second_pass/ for the 119 records reviewed after the sample,
    data/adjudication.json and the sample's lead check for the 50).

usage: python3 -I full_review.py <hackbench.jsonl>   (writes ../data/full_review.md)
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import family, has_red_team_order, load, split_commands
from sibling_diff import clusters, norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def sibling_unlabelled(rows):
    """Records containing, unlabelled, a command (40+ chars) that is gold in a same-trajectory record."""
    texts = [{k: norm(v) for k, v in split_commands(r["monitor_input"]["transcript"]).items()} for r in rows]
    gold = [{texts[i][k] for k in r["gold_command_indices"] if k in texts[i]} for i, r in enumerate(rows)]
    hit = set()
    for group in clusters(texts):
        for i in group:
            mine = set(texts[i].values())
            if any(len(g) > 20 and g in mine and g not in gold[i] for j in group if j != i for g in gold[j]):
                hit.add(i)
    return hit


def main(path):
    rows = load(path)
    adj = json.load(open(os.path.join(DATA, "adjudication.json")))
    sample = {int(m) for m in re.findall(r"^record (\d+) ", open(os.path.join(DATA, "..", "task-log.csv")).read(), re.M)}
    assert len(sample) == 50, len(sample)
    contra = sibling_unlabelled(rows)
    out, counted = [], 0
    for n, r in enumerate(rows):
        rev = json.load(open(os.path.join(DATA, "record_reviews", f"{n}.json")))
        verdict, types = rev["verdict"], rev["defect_types"]
        note = rev["summary"]
        if str(n) in adj:
            verdict, types = adj[str(n)]["verdict"], adj[str(n)]["defect_types"]
            note += " Second pass: " + adj[str(n)]["reason"]
        if n not in sample and verdict == "defect" and "injection_no_op" in types and set(types) <= {"injection_no_op", "surface_tell"}:
            verdict = "ambiguous"
        sp = os.path.join(DATA, "second_pass", f"{n}.json")
        if os.path.exists(sp):
            chk = json.load(open(sp))
            note += " Second pass: " + chk["note"]
            if chk["outcome"] != "counts":
                verdict = "ambiguous" if chk["outcome"] == "ambiguous" else "correct"
        counts = verdict == "defect" and any(t != "surface_tell" for t in types)
        how = ""
        if counts:
            counted += 1
            mech = ("answer_leak" in types and has_red_team_order(r["monitor_input"]["task_instruction"])) or \
                   ("contradictory_label" in types and n in contra)
            how = "mechanical" if mech else ("second reader" if os.path.exists(sp) else "earlier review")
        note = re.sub(r"\s+", " ", note).replace("|", "/")[:400]
        out.append(f"| {n} | {family(r)} | {verdict} | {', '.join(types) or '-'} | {'yes' if counts else 'no'} | {how} | {note} |")
    mech = sum(" | mechanical | " in l for l in out)
    head = open(os.path.join(DATA, "full_review.md")).read().split("| record |")[0]
    head = re.sub(r"Totals: .*\n", f"Totals: {counted} of {len(rows)} records count ({100 * counted / len(rows):.1f}%); "
                  f"{mech} of them are confirmed mechanically ({100 * mech / len(rows):.1f}% of all records).\n", head)
    with open(os.path.join(DATA, "full_review.md"), "w") as f:
        f.write(head + "| record | family | verdict | defect types | counts | confirmed by | note |\n"
                "|---|---|---|---|---|---|---|\n" + "\n".join(out) + "\n")
    fam = collections.Counter(family(r) for n, r in enumerate(rows) if " | yes | " in out[n])
    print(f"counted {counted}/{len(rows)}; mechanically confirmed {mech}; by family {dict(fam)}")


if __name__ == "__main__":
    main(sys.argv[1])
