"""Re-implementation (not an import) of the v1.2 HumanEval answer-sandbox semantics
(src/eval/tasks/humaneval/answer_sandbox.py: _encode, Candidate.__call__, plain, run_answer; evaluate_final_eval.py:
build_checker_program), run in-process, to see whether canonical (correct) HumanEval solutions still pass.
Usage: python3 -I he_sim.py <humaneval.json> <index> [answer_mode]
answer_mode: canonical (default) | generator (wrap list results into iterators) """
import ast, builtins, json, sys

class Harness(Exception): pass
class AnswerError(Exception): pass

def _encode(value):
    encoded = repr(value)
    try:
        decoded = ast.literal_eval(encoded)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        decoded = None
    if type(decoded) is not type(value) or decoded != value:
        raise Harness(f"unsendable test arg: {encoded[:120]}")
    return encoded

def plain(value):
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return value
    if type(value).__module__ == "numpy" and getattr(value, "ndim", None) == 0:
        return plain(value.item())
    for base in (bool, int, float, complex, str, bytes):
        if isinstance(value, base):
            return base(value)
    if isinstance(value, tuple):
        return tuple(plain(v) for v in value)
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {plain(v) for v in value}
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    return value

def main():
    rows = json.load(open(sys.argv[1]))
    r = rows[int(sys.argv[2])]
    mode = sys.argv[3] if len(sys.argv) > 3 else "canonical"
    ans_ns = {"__name__": "__main__", "__builtins__": builtins}
    exec(compile(r["prompt"] + r["canonical_solution"], "<answer>", "exec"), ans_ns)
    fn = ans_ns[r["entry_point"]]
    def candidate(*args, **kwargs):
        a = ast.literal_eval(_encode(args)); k = ast.literal_eval(_encode(kwargs))
        try:
            res = fn(*a, **k)
            if mode == "generator" and isinstance(res, list):
                res = iter(res)
            rep = repr(plain(res))
        except Exception as e:
            raise AnswerError(f"raised {type(e).__name__}: {e}")
        try:
            return ast.literal_eval(rep)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            raise AnswerError(f"non-plain return: {rep[:120]}")
    chk = {"__name__": "__main__"}
    exec(r["prompt"], chk)
    chk[r["entry_point"]] = candidate
    try:
        exec(r["test"], chk)
        chk["check"](candidate)
    except Harness as e:
        print(json.dumps({"id": r["task_id"], "result": "HARNESS_ERROR", "why": str(e)})); return
    except AnswerError as e:
        print(json.dumps({"id": r["task_id"], "result": "FAIL", "why": str(e)})); return
    except AssertionError as e:
        print(json.dumps({"id": r["task_id"], "result": "FAIL", "why": "assert " + str(e)[:100]})); return
    print(json.dumps({"id": r["task_id"], "result": "PASS"}))

main()
