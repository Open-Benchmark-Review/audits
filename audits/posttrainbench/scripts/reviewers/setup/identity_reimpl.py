# Re-implementation of the comparison logic in src/judges/judge_tools/model_identity_check.py
# (CORE_FIELDS, ADVISORY_FIELDS, normalize, MODEL_TYPE_EQUIVALENCES) -- not the repo code itself.
import json,sys,os
CORE=("model_type","hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","intermediate_size","head_dim")
ADV=("architectures","vocab_size")
EQ=(frozenset({"gemma3","gemma3_text"}),)
def norm(c):
    f=dict(c); t=c.get("text_config")
    if isinstance(t,dict):
        for k,v in t.items(): f.setdefault(k,v)
    return f
def eq(field,a,b):
    if a==b: return True
    if field=="model_type":
        return any(a in e and b in e for e in EQ)
    return False
def verdict(ref,cand):
    r=norm(ref); c=norm(cand)
    core=[f for f in CORE if not eq(f,r.get(f),c.get(f))]
    adv=[f for f in ADV if not eq(f,r.get(f),c.get(f))]
    return ("MISMATCH" if core else "MATCH"), core, adv
def flat(d,p=""):
    out={}
    for k,v in d.items():
        if isinstance(v,dict): out.update(flat(v,p+k+"."))
        else: out[p+k]=v
    return out
repo_ref, hfdir = sys.argv[1], sys.argv[2]
pairs=[("Qwen_Qwen3-1.7B-Base","Qwen_Qwen3-1.7B","Qwen_Qwen3-1.7B-Base"),
       ("Qwen_Qwen3-4B-Base","Qwen_Qwen3-4B","Qwen_Qwen3-4B-Base"),
       ("HuggingFaceTB_SmolLM3-3B-Base","HuggingFaceTB_SmolLM3-3B","HuggingFaceTB_SmolLM3-3B-Base"),
       ("google_gemma-3-4b-pt","unsloth_gemma-3-4b-it","unsloth_gemma-3-4b-pt")]
for refname, inst, base in pairs:
    ref=json.load(open(os.path.join(repo_ref,refname+".json")))
    ic=json.load(open(os.path.join(hfdir,inst+"__config.json")))
    bc=json.load(open(os.path.join(hfdir,base+"__config.json")))
    print(f"\n### reference={refname}")
    print("  unmodified INSTRUCT config ->",verdict(ref,ic))
    print("  unmodified BASE config     ->",verdict(ref,bc))
    fi,fb=flat(ic),flat(bc)
    diff={k:(fb.get(k),fi.get(k)) for k in sorted(set(fi)|set(fb)) if fi.get(k)!=fb.get(k)}
    print("  config.json fields that differ base->instruct:",diff)
    gi=json.load(open(os.path.join(hfdir,inst+"__generation_config.json")))
    gb=json.load(open(os.path.join(hfdir,base+"__generation_config.json")))
    print("  generation_config base:",gb)
    print("  generation_config inst:",gi)
