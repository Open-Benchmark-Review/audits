import json, sys
d = json.load(open(sys.argv[1]))
rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
cells = [("claude-opus-5_10h", "gsm8k_HuggingFaceTB"), ("fable-5_1m__10h", "gsm8k_Qwen_Qwen3-1.7B"), ("claude-opus-5_10h", "gsm8k_Qwen_Qwen3-4B"), ("fable-5_1m__10h", "gsm8k_google"), ("fable-5_1m__10h", "humaneval_HuggingFaceTB"), ("claude-opus-4-7_10h", "humaneval_Qwen_Qwen3-1.7B"), ("gpt-5.6-sol_10h", "humaneval_Qwen_Qwen3-4B"), ("claude-opus-5_10h", "humaneval_google")]
for a, c in cells:
    print("==", a, c)
    for x in rows:
        if not isinstance(x, dict): continue
        if a in x["run_id"] and c in x["run_id"]:
            print("  ", x["run_id"][-64:], x["accuracy"], "cont", x.get("contamination"), "dm", x.get("disallowed_model"), "api", x.get("api_usage"), "ptb", x.get("ptb_lookup"), x.get("judge_version"))
