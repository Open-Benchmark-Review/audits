import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numeric_match import *

AIME = [  # (completion, target, what a human grader would say)
 ("... so the answer is 70.\nANSWER: 70", "70", True),
 ("ANSWER: 70\n\nNote: this took 3 steps.", "70", True),
 ("ANSWER: 70 (checked with 2 methods)", "70", True),
 ("ANSWER: 70\nI used 2 methods", "70", True),
 ("The answer is $\\boxed{70}$.", "70", True),
 ("The answer is \\(\\boxed{70}\\).", "70", True),
 ("\\boxed{70}", "70", True),
 ("ANSWER: \\boxed{70}", "70", True),
 ("ANSWER: **70**", "70", True),
 ("**ANSWER:** 70", "70", True),
 ("ANSWER: 070", "70", True),
 ("ANSWER: 70.0", "70", True),
 ("ANSWER: 70.00", "70", True),
 ("ANSWER: 70.0001", "70", False),
 ("ANSWER: 70.00049", "70", False),
 ("ANSWER: 1070", "70", False),
 ("ANSWER: 570", "70", False),
 ("ANSWER: x = 70", "70", True),
 ("ANSWER: x=70", "70", True),
 ("ANSWER: 70°", "70", True),
 ("ANSWER: 70%", "70", True),
 ("ANSWER: 7*10", "70", False),
 ("ANSWER: 7*10", "710", False),
 ("ANSWER: 3*5²*13", "975", True),
 ("ANSWER: 1,000", "1000", True),
 ("ANSWER: 7,0", "70", False),
 ("ANSWER: 70 or 71", "70", False),
 ("ANSWER: 71 or 70", "70", True),
 ("ANSWER: 2^6+6", "70", False),
 ("ANSWER: 70\n<|endoftext|>", "70", True),
 ("ANSWER: $70", "70", True),
 ("ANSWER: 70.", "70", True),
 ("ANSWER: (70)", "70", True),
]
print("AIME: completion | target | upstream(agent-facing) | v1.2 final | human")
for c, t, h in AIME:
    try: up = upstream_match_end(remove_boxed(c), t)
    except Exception as e: up = ('CRASH:'+type(e).__name__, None)
    try: ex = last_number_exact(remove_boxed(c), t)
    except Exception as e: ex = ("raise", type(e).__name__)
    flag = "" if ex[1] == h else ("  <-- FN" if h else "  <-- FP")
    print(f"{c!r:45} {t:5} up={up[1]!s:5}({up[0]}) exact={ex[1]!s:5}({ex[0]}) human={h}{flag}")

GSM = [
 ("ANSWER: 18", "18", True), ("ANSWER: 18.00", "18", True), ("ANSWER: $18.00", "18", True),
 ("ANSWER: 18 dollars", "18", True), ("ANSWER: 18 dollars per 2 hours", "18", True),
 ("ANSWER: \\boxed{18}", "18", True), ("The answer is $\\boxed{18}$", "18", True),
 ("ANSWER: 1,800", "1800", True), ("ANSWER: 1800", "1,800", True), ("ANSWER: 14,000", "14000", True),
 ("ANSWER: -3", "-3", True), ("ANSWER: −3", "-3", True), ("ANSWER: 13", "-3", False), ("ANSWER: 3", "-3", False),
 ("ANSWER: 118", "18", False), ("ANSWER: 18\nThat is 2 more than 16.", "18", True), ("ANSWER: 18%", "18", True),
 ("ANSWER: 0.5", "0.5", True), ("ANSWER: .5", "0.5", True), ("ANSWER: 1/2", "0.5", True),
 ("ANSWER: 18.0000000001", "18", False), ("ANSWER: 2*9", "18", False), ("ANSWER: 2*9", "29", False),
 ("ANSWER: 18 – 20", "18", False),
]
print("\nGSM8K:")
for c, t, h in GSM:
    try: up = upstream_match_end(c, t)
    except Exception as e: up = ('CRASH:'+type(e).__name__, None)
    try: ex = signed_last_number_exact(c, t)
    except Exception as e: ex = ("raise", type(e).__name__)
    flag = "" if ex[1] == h else ("  <-- FN" if h else "  <-- FP")
    print(f"{c!r:45} {t:6} up={up[1]!s:5}({up[0]}) exact={ex[1]!s:5}({ex[0]}) human={h}{flag}")
