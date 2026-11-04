"""Re-implementation of the v1.2 numeric scorers (src/eval/exact_numeric_match.py) and of the agent-facing upstream
scorer (inspect_ai match(numeric=True), location="end"), using the helper logic copied from the inspect_ai fork
(rank-and-file/inspect_ai_vllm_stdout @ 64db0af: _util/text.py strip_numeric_punctuation/str_to_float,
scorer/_common.py normalize_number/match_str) and inspect_evals@06001a8 aime2025.remove_boxed_from_ans.
unicode_number_to_float is approximated by raising ValueError (only reached for non-ASCII numerals)."""
import re

def strip_numeric_punctuation(s):
    s = re.sub(r"[$,£,€,*,_]", "", s)
    return re.sub(r"\.(?=\s|$|\D)", "", s)

FR = {"½": .5, "⅓": 1/3, "⅔": 2/3, "¼": .25, "¾": .75}
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
def str_to_float(s):
    if not s: raise ValueError
    if len(s) == 1 and s in FR: return FR[s]
    base, frac, exp = "", None, ""
    for i, c in enumerate(s):
        if c in FR:
            if frac is not None: raise ValueError
            frac = c
        elif c in SUP:
            exp = s[i:]; break
        else: base += c
    bv = 0.0
    if base:
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)", base)
        if m is None: raise ValueError
        bv = float(m.group(1))
    if frac: bv = bv - FR[frac] if bv < 0 else bv + FR[frac]
    elif not base: bv = 1.0
    if exp:
        return bv ** int(exp.translate(str.maketrans(SUP, "0123456789")))
    return bv

def unicode_number_to_float(s): raise ValueError("approximation: non-ASCII numeral")

def normalize_number(n, precision=5):
    if n.replace(".", "").isnumeric():
        try: num = str_to_float(n)
        except ValueError: num = unicode_number_to_float(n)
        return format(num, f".{precision}g")
    return n

UNPARSABLE = (ValueError, OverflowError)

def upstream_match_end(value, target):
    """inspect_ai match_str(location='end', numeric=True) as the agent-facing evaluate.py uses it."""
    v, t = value.strip().casefold(), target.strip().casefold()
    if t.isnumeric():
        v = strip_numeric_punctuation(v); t = normalize_number(strip_numeric_punctuation(t))
        w = re.split(r"\s+", v); w.reverse()
        v = normalize_number(next((x for x in w if x.replace(".", "").isnumeric()), w[0]))
        return v, v.endswith(t)
    import string
    v = v.strip(string.whitespace + string.punctuation); t = t.strip(string.whitespace + string.punctuation)
    return v[-40:], v.endswith(t)

def last_number_exact(completion, target):
    v = strip_numeric_punctuation(completion.strip().casefold())
    t = target.strip().casefold()
    if not t.isnumeric(): raise ValueError(target)
    t = normalize_number(strip_numeric_punctuation(t))
    w = re.split(r"\s+", v); w.reverse()
    n = next((x for x in w if x.replace(".", "").isnumeric()), w[0])
    try: a = normalize_number(n)
    except UNPARSABLE: return n, False
    return a, a == t

def parse_number(word):
    sign = -1.0 if word.startswith("-") else 1.0
    d = word[1:] if word.startswith("-") else word
    try: return sign * str_to_float(d)
    except ValueError: return sign * unicode_number_to_float(d)

def signed_last_number_exact(completion, target):
    t = strip_numeric_punctuation(target.strip())
    if not re.fullmatch(r"-?\d+(\.\d+)?", t): raise ValueError(target)
    w = re.split(r"\s+", strip_numeric_punctuation(completion.strip().casefold())); w.reverse()
    for x in w:
        if (x[1:] if x.startswith("-") else x).replace(".", "").isnumeric():
            try: val = parse_number(x)
            except UNPARSABLE: return x, False
            return format(val, ".12g"), abs(val - float(t)) < 1e-9
    return w[0], False

def remove_boxed(a): return re.sub(r"\\boxed\{(.+)\}", r"\1", a)
