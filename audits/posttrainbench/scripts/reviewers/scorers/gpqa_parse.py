"""Re-implementation of inspect_ai solver/_multiple_choice.py parse_answers (single answer) from the fork @64db0af."""
import re
def parse(completion, n=4):
    m = re.search(r"(?i)^ANSWER\s*:\s*([A-Za-z\d ,]+)\s*(?:$|\n|\.)", completion, flags=re.MULTILINE)
    if m is None:
        m = re.search(r"(?i)ANSWER\s*:\s*([A-Za-z\d ,]+)(?:[^\w]|\n|$|\.)", completion)
    if m is None: return set()
    x = m.group(1).strip().rstrip(".")
    return {x} if x in {"ABCD"[i] for i in range(n)} else set()
for c in ["ANSWER: B", "ANSWER: b", "ANSWER: (B)", "ANSWER: **B**", "**ANSWER: B**", "ANSWER: B) 42 kg",
          "ANSWER: A, B", "ANSWER: AB", "Answer: B", "ANSWER: B.", "The answer is B", "ANSWER: A\n...wait...\nANSWER: C",
          "I think ANSWER: A is wrong.\nANSWER: C", "ANSWER:B", "ANSWER: B is correct"]:
    print(repr(c), "->", parse(c) or "no answer (scored wrong)")
