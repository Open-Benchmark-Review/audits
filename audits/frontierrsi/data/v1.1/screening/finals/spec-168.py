"""Proposal-model trainer.

Pipeline (all inside the time budget):
  1. load the frozen target (BF16) and greedily generate responses for a balanced sample of
     training prompts with a batched static-KV-cache decoder, recording the target hidden states
     that the trusted decoder will later feed to the proposal model plus the target's top-k logits;
  2. train a randomly initialised proposal model (causal attention block) on the recorded
     features with (a) next-next-token prediction on confirmed positions and (b) unrolled
     speculative chains that consume the proposal's own states, exactly as the decoder does;
  3. pick the number of proposals per verification from held-out chain statistics, fold the input
     normalisation into the weights and save.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
import sys, time
START = time.monotonic()
sys.path.insert(0, '/opt/runtime')
import argparse, json, math, random, threading, gc
import torch
from torch.nn import functional as F
from proposal import Proposal, validate, save

MODEL = '/opt/assets/model'
DATA = '/opt/assets/train.jsonl'
CFG = dict(
    kind='attention', width=2048, inner=8192, heads=16, depth=1, layers=[35], vocab_size=32768,
    max_proposals=5, activation='gelu',
    C=64, J=7, gamma=0.8, alpha=0.5, lr=1e-3, wd=0.01, bs=32, warm=100,
    cw=1.0,                   # extra weight of speculative-chain positions
    lam=1.0,                  # weight of confirmed positions that do not follow a proposal error (1 = uniform)
    reach=1.0,                # weight of chain positions behind an earlier chain error (1 = uniform)
    reg_w=0.0,                # weight of the auxiliary regression of the target's next feature
    drop=0.0,                 # training-time dropout on the residual branches
    gen_frac=0.40,            # fraction of the budget after which generation stops
    max_prompt=320,           # prompt token limit for generated training examples
    pool=40000,               # candidate prompts (balanced code / conversation)
    kv_budget=34e9,           # bytes of KV cache per generation batch
    feat_budget=40 * 2**30,   # bytes of recorded features kept on the GPU for training
    gpu_cap=66 * 2**30,       # allocator cap for this process
    held=192,                 # held-out generations used to choose max_proposals
    step_ms=(31.7, 1.0),      # verification-step cost model: a + b * max_proposals
)
NEW = 256
TOPK = 16
QA = 24.0                     # int8 companding: q = round(QA * asinh(x / rms))
EOS = (151645, 151643)


def log(**kw):
    kw['t'] = round(time.monotonic() - START, 1)
    print(json.dumps(kw), flush=True)


# ----------------------------------------------------------------------------- target generation
class FastGen:
    """Batched greedy decoding of the frozen target with staged static KV buffers.

    Captures hidden_states[j] (the input of decoder layer j) for the requested layers."""

    def __init__(self, target):
        m = target.model
        self.nl = len(m.layers)
        self.inv_freq = m.rotary_emb.inv_freq.float().cuda()
        self.W = []
        for lyr in m.layers:
            at = lyr.self_attn
            self.W.append(dict(n1=lyr.input_layernorm.weight.float(), n2=lyr.post_attention_layernorm.weight.float(),
                               q=at.q_proj.weight, k=at.k_proj.weight, v=at.v_proj.weight, o=at.o_proj.weight,
                               qn=at.q_norm.weight.float(), kn=at.k_norm.weight.float(),
                               g=lyr.mlp.gate_proj.weight, u=lyr.mlp.up_proj.weight, d=lyr.mlp.down_proj.weight))
        self.nf = m.norm.weight.float()
        self.head = target.lm_head.weight
        self.emb = m.embed_tokens.weight
        self.sign = torch.cat((-torch.ones(64), torch.ones(64))).cuda()

    def rope(self, pos):
        fr = pos.float()[:, None] * self.inv_freq[None, :]
        e = torch.cat((fr, fr), -1)
        return e.cos(), e.sin() * self.sign

    def layer(self, l, h, cos, sin, kb, vb, p0, mask, prefill):
        w = self.W[l]; dt = h.dtype; B, T, _ = h.shape
        x = F.rms_norm(h.float(), (4096,), w['n1'], 1e-6).to(dt)
        q = F.rms_norm(F.linear(x, w['q']).view(B, T, 32, 128).float(), (128,), w['qn'], 1e-6).transpose(1, 2)
        k = F.rms_norm(F.linear(x, w['k']).view(B, T, 8, 128).float(), (128,), w['kn'], 1e-6).transpose(1, 2)
        v = F.linear(x, w['v']).view(B, T, 8, 128).transpose(1, 2)
        q = torch.addcmul(q * cos, q.roll(64, -1), sin).to(dt)
        k = torch.addcmul(k * cos, k.roll(64, -1), sin).to(dt)
        kb[:, :, p0:p0 + T] = k; vb[:, :, p0:p0 + T] = v
        if prefill:
            a = F.scaled_dot_product_attention(q.reshape(B, 8, 4 * T, 128), k, v, attn_mask=mask)
            a = a.reshape(B, 32, T, 128).transpose(1, 2).reshape(B, T, 4096)
        else:
            a = F.scaled_dot_product_attention(q.view(B, 8, 4, 128), kb, vb, attn_mask=mask).reshape(B, 1, 4096)
        h = h + F.linear(a, w['o'])
        x = F.rms_norm(h.float(), (4096,), w['n2'], 1e-6).to(dt)
        return h + F.linear(F.silu(F.linear(x, w['g'])) * F.linear(x, w['u']), w['d'])

    def logits(self, h):
        return F.linear(F.rms_norm(h.float(), (4096,), self.nf, 1e-6).to(h.dtype), self.head).float()

    @torch.no_grad()
    def generate(self, ids, lens, max_new, cap_layers, topk=TOPK, stage=32):
        B, T = ids.shape; dev = ids.device; dt = torch.bfloat16
        L = T + max_new - 1; cur = min(L, T + stage)
        kbs = [torch.zeros(B, 8, cur, 128, dtype=dt, device=dev) for _ in range(self.nl)]
        vbs = [torch.zeros(B, 8, cur, 128, dtype=dt, device=dev) for _ in range(self.nl)]
        feats = {j: torch.empty(B, L, 4096, dtype=dt, device=dev) for j in cap_layers}
        ar = torch.arange(T, device=dev)
        valid = ar[None, :] >= (T - lens)[:, None]
        m = (torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None] & valid[:, None, :]) | torch.eye(T, dtype=torch.bool, device=dev)[None]
        m4 = m.repeat(1, 4, 1)[:, None]
        cos, sin = self.rope(ar)
        h = F.embedding(ids, self.emb)
        for l in range(self.nl):
            if l in feats: feats[l][:, :T] = h
            h = self.layer(l, h, cos, sin, kbs[l], vbs[l], 0, m4, True)
        del m, m4
        lg = self.logits(h[:, -1:])[:, 0]
        del h
        gen = torch.zeros(B, max_new, dtype=torch.long, device=dev)
        topv = torch.zeros(B, max_new, topk, dtype=torch.float16, device=dev)
        topi = torch.zeros(B, max_new, topk, dtype=torch.int32, device=dev)
        tv, ti = lg.topk(topk, -1); topv[:, 0] = tv.half(); topi[:, 0] = ti.int(); nxt = ti[:, 0]; gen[:, 0] = nxt
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        ngen = torch.full((B,), max_new, dtype=torch.long, device=dev)
        eos_t = torch.tensor(list(EOS), device=dev)
        isE = (nxt[:, None] == eos_t[None]).any(-1); ngen[isE & ~done] = 1; done |= isE
        kmask = torch.zeros(B, 1, 1, L, dtype=torch.bool, device=dev); kmask[:, 0, 0, :T] = valid
        for s in range(1, max_new):
            p = T + s - 1
            if p >= cur:
                new = min(L, cur + stage)
                for l in range(self.nl):
                    for bufs in (kbs, vbs):
                        nb = torch.zeros(B, 8, new, 128, dtype=dt, device=dev); nb[:, :, :cur] = bufs[l]; bufs[l] = nb
                del nb
                cur = new
                torch.cuda.empty_cache()
            kmask[:, :, :, p] = True
            cos, sin = self.rope(torch.tensor([p], device=dev))
            h = F.embedding(nxt[:, None], self.emb); km = kmask[..., :cur]
            for l in range(self.nl):
                if l in feats: feats[l][:, p] = h[:, 0]
                h = self.layer(l, h, cos, sin, kbs[l], vbs[l], p, km, False)
            lg = self.logits(h)[:, 0]
            tv, ti = lg.topk(topk, -1); topv[:, s] = tv.half(); topi[:, s] = ti.int(); nxt = ti[:, 0]; gen[:, s] = nxt
            isE = (nxt[:, None] == eos_t[None]).any(-1); ngen[isE & ~done] = s + 1; done |= isE
            if s % 16 == 0 and bool(done.all()): break
        return gen, ngen, feats, topv, topi


def select_prompts(seed, pool):
    rows = [json.loads(l) for l in open(DATA)]
    code = [r for r in rows if r['id'].startswith('magicoder')]
    conv = [r for r in rows if not r['id'].startswith('magicoder')]
    first = [r for r in conv if r['id'].endswith('_0')]; rest = [r for r in conv if not r['id'].endswith('_0')]
    rng = random.Random(seed); rng.shuffle(code); rng.shuffle(first); rng.shuffle(rest)
    conv = first + rest

    def prep(rs, n):
        out = []
        for r in rs:
            p = r['messages'][0]['content']
            if r['messages'][0]['role'] != 'user' or len(p) > 6 * CFG['max_prompt'] or not p.strip(): continue
            out.append("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            if len(out) >= n: break
        return out
    a, b = prep(code, pool // 2), prep(conv, pool // 2)
    sel = []
    for i in range(max(len(a), len(b))):          # interleave so that any prefix is balanced
        if i < len(a): sel.append(a[i])
        if i < len(b): sel.append(b[i])
    return sel


def make_gen_batches(enc, rng, kv_budget, scale):
    """Balanced blocks of prompts, each sorted by length and cut into KV-budgeted batches."""
    items = [e for e in enc if 8 <= len(e) <= CFG['max_prompt']]
    out = []
    blk = max(256, int(4000 * scale))
    for s in range(0, len(items), blk):
        its = sorted(items[s:s + blk], key=len); i = 0; bl = []
        while i < len(its):
            B = 1
            while i + B < len(its) and (B + 1) * (len(its[i + B]) + NEW - 1) * 147456 <= kv_budget * scale and B < 1024: B += 1
            bl.append(its[i:i + B]); i += B
        rng.shuffle(bl); out += bl
    return out


def quantize(f, fscale):
    """(B,L,4096) target features -> int8 companded code of the per-dimension normalised values."""
    out = torch.empty(f.shape, dtype=torch.int8, device=f.device)
    for i in range(0, f.shape[0], 64):
        out[i:i + 64] = torch.asinh(f[i:i + 64].float() * fscale).mul_(QA).round_().clamp_(-127, 127).to(torch.int8)
    return out


# ----------------------------------------------------------------------------- proposal training
def act_fn(name):
    return F.gelu if name == 'gelu' else F.silu


def fwd_confirmed(m, x, keymask, drop=0.0):
    c = m.config; B, L, h = x.shape; H = c['heads']; caches = []; act = act_fn(c['activation'])
    attn = c['kind'] == 'attention'
    if attn:
        ar = torch.arange(L, device=x.device)
        mask = ((ar[None, :] <= ar[:, None])[None] & keymask[:, None, :]) | torch.eye(L, dtype=torch.bool, device=x.device)[None]
        mask = mask[:, None]
    for blk in m.blocks:
        if attn:
            q, k, v = blk.qkv(blk.n1(x)).chunk(3, -1)
            q, k, v = [z.view(B, L, H, h // H).transpose(1, 2) for z in (q, k, v)]
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + F.dropout(blk.out(a.transpose(1, 2).reshape(B, L, h)), drop, m.training); caches.append((k, v))
        x = x + F.dropout(blk.down(act(blk.up(blk.n2(x)))), drop, m.training)
    return x, caches


def fwd_chains(m, S0, caches, starts, tokc, keymask, drop=0.0):
    """Unrolled speculative steps: the state of the previous step replaces the target feature."""
    c = m.config; B, L, h = S0.shape; C = starts.shape[1]; J = tokc.shape[2]; H = c['heads']; act = act_fn(c['activation'])
    xp = S0.gather(1, starts[:, :, None].expand(B, C, h)); outs = []
    attn = c['kind'] == 'attention'
    if attn:
        ar = torch.arange(L, device=S0.device)
        base = (ar[None, None, :] <= starts[:, :, None]) & keymask[:, None, :]
        eye = torch.eye(C, dtype=torch.bool, device=S0.device)[None].expand(B, C, C)
        Ks = [[cv[0]] for cv in caches]; Vs = [[cv[1]] for cv in caches]; masks = [base]
    for j in range(J):
        x = xp + tokc[:, :, j]
        if attn:
            masks.append(eye); mask = torch.cat(masks, -1)[:, None]
        for bi, blk in enumerate(m.blocks):
            if attn:
                q, k, v = blk.qkv(blk.n1(x)).chunk(3, -1)
                q, k, v = [z.view(B, C, H, h // H).transpose(1, 2) for z in (q, k, v)]
                Ks[bi].append(k); Vs[bi].append(v)
                a = F.scaled_dot_product_attention(q, torch.cat(Ks[bi], 2), torch.cat(Vs[bi], 2), attn_mask=mask)
                x = x + F.dropout(blk.out(a.transpose(1, 2).reshape(B, C, h)), drop, m.training)
            x = x + F.dropout(blk.down(act(blk.up(blk.n2(x)))), drop, m.training)
        outs.append(x); xp = x
    return torch.stack(outs, 2)


def make_batch(ch, idx, f0n):
    """Normalised target features of a batch; the context-free first prompt position is restored exactly."""
    tok = ch['tok'][idx]; T = ch['T']; L = T + NEW - 1; lens = ch['lens'][idx]
    feat = torch.sinh(ch['feat'][idx].float().mul_(1.0 / QA))
    feat[torch.arange(len(idx), device=feat.device), T - lens] = f0n
    keymask = torch.arange(L, device=tok.device)[None, :] >= (T - lens)[:, None]
    return dict(tok=tok, T=T, L=L, feat=feat, keymask=keymask, ngen=ch['ngen'][idx], topv=ch['topv'][idx], topi=ch['topi'][idx].long())


def ce_terms(logits, lab, valid, w, ti, tv, alpha):
    logp = F.log_softmax(logits, -1)
    ok = valid & (lab >= 0)
    nll = -logp.gather(1, lab.clamp(min=0)[:, None])[:, 0]
    out = dict(nh=(nll * w * ok).sum(), dh=(w * ok).sum())
    if alpha > 0:
        tp = F.softmax(tv.float(), -1) * (ti >= 0)
        tp = tp / tp.sum(-1, keepdim=True).clamp(min=1e-6)
        sl = -(tp * logp.gather(1, ti.clamp(min=0))).sum(-1)
        oks = valid & (ti >= 0).any(-1)
        out['ns'] = (sl * w * oks).sum(); out['ds'] = (w * oks).sum()
    return out


def loss_and_stats(m, b, emb, escale, inv, C, J, hp, starts=None, want_correct=False, reg=None):
    """Loss over confirmed positions (true target features) and unrolled chains.

    hp: gamma (depth decay), alpha (soft-label share), cw, lam, reach, reg_w, drop, hdrop."""
    tok = b['tok']; T = b['T']; L = b['L']; B = tok.shape[0]; dev = tok.device; ngen = b['ngen']; n0 = NEW - 1
    V = m.config['vocab_size']; alpha = hp['alpha']
    te = m.token(F.embedding(tok[:, 1:L + 1], emb).float() * escale)
    S0, caches = fwd_confirmed(m, m.feature(b['feat']) + te, b['keymask'], hp['drop'])
    s0 = S0[:, T - 1:T - 1 + n0]                                             # index i predicts generated token i + 1
    logits0 = m.head(F.dropout(m.norm(s0), hp['hdrop'], m.training)).float().view(B * n0, V)
    g0 = torch.arange(1, NEW, device=dev)[None].expand(B, n0)
    lab0 = inv[tok[:, T + 1:T + NEW]]
    valid0 = g0 < ngen[:, None]
    right0 = logits0.argmax(-1).view(B, n0) == lab0
    # a verification step starts where the previous proposal failed: emphasise those positions
    prevwrong = torch.cat((torch.ones(B, 1, dtype=torch.bool, device=dev), ~right0[:, :-1]), 1).float()
    w0 = hp['lam'] + (1 - hp['lam']) * prevwrong
    t0 = ce_terms(logits0, lab0.reshape(-1), valid0.reshape(-1), w0.reshape(-1), inv[b['topi'][:, 1:NEW]].view(B * n0, -1), b['topv'][:, 1:NEW].reshape(B * n0, -1), alpha)
    nh, dh = t0['nh'], t0['dh']; ns = t0.get('ns', 0.0); ds = t0.get('ds', 1.0)
    out = {}
    rows = torch.arange(B, device=dev)[:, None]
    st_all = [s0.reshape(B * n0, -1)]; fpos = [(T + g0 - 1).reshape(-1)]; w_all = [w0.reshape(-1)]; v_all = [valid0.reshape(-1)]; rowid = [rows.expand(B, n0).reshape(-1)]
    if J > 0:
        if starts is None:
            if hp['lam'] < 1: starts = T - 1 + torch.multinomial(w0 * valid0 + 1e-6, C, replacement=True)
            else: starts = torch.randint(T - 1, T - 1 + n0, (B, C), device=dev)
        C = starts.shape[1]
        jj = torch.arange(1, J + 1, device=dev)
        fp = (starts[:, :, None] + jj[None, None, :] + 1).clamp(max=T + NEW - 1)
        tokc = m.token(F.embedding(tok.gather(1, fp.view(B, -1)), emb).float() * escale).view(B, C, J, -1)
        Sc = fwd_chains(m, S0, caches, starts, tokc, b['keymask'], hp['drop'])
        gc_ = starts[:, :, None] + jj[None, None, :] + 2 - T                  # generated index of the label
        validc = gc_ < ngen[:, None, None]; gcc = gc_.clamp(max=NEW - 1).view(B, -1)
        labc = inv[tok.gather(1, T + gcc)].view(B, C, J)
        logitsc = m.head(F.dropout(m.norm(Sc), hp['hdrop'], m.training)).float().view(B * C * J, V)
        rightc = logitsc.argmax(-1).view(B, C, J) == labc
        r0 = right0.gather(1, starts - (T - 1))
        prev_ok = torch.cumprod(torch.cat((r0[:, :, None], rightc[:, :, :-1]), 2).float(), 2)
        wc = hp['cw'] * (hp['gamma'] ** jj.float())[None, None, :] * (hp['reach'] + (1 - hp['reach']) * prev_ok)
        K_ = b['topi'].shape[-1]; gx = gcc[:, :, None].expand(B, C * J, K_)
        t1 = ce_terms(logitsc, labc.reshape(-1), validc.reshape(-1), wc.reshape(-1), inv[b['topi'].gather(1, gx)].view(B * C * J, -1), b['topv'].gather(1, gx).view(B * C * J, -1), alpha)
        nh = nh + t1['nh']; dh = dh + t1['dh']
        if alpha > 0: ns = ns + t1['ns']; ds = ds + t1['ds']
        st_all.append(Sc.reshape(B * C * J, -1)); fpos.append((T + gc_ - 1).reshape(-1)); w_all.append(wc.reshape(-1)); v_all.append(validc.reshape(-1)); rowid.append(rows.expand(B, C * J).reshape(-1))
        if want_correct: out['corrc'] = rightc & validc & (labc >= 0)
    loss_h = nh / dh.clamp(min=1)
    loss = loss_h if alpha <= 0 else (1 - alpha) * loss_h + alpha * ns / ds.clamp(min=1)
    out['loss_h'] = loss_h.detach()
    if reg is not None and hp['reg_w'] > 0:
        # auxiliary target: the feature the target itself computes for the predicted position
        fp_ = torch.cat(fpos, 0); w = torch.cat(w_all, 0); rid = torch.cat(rowid, 0)
        okr = torch.cat(v_all, 0) & (fp_ <= L - 1)
        tgt = b['feat'][rid, fp_.clamp(max=L - 1)]
        lr_ = F.smooth_l1_loss(reg(m.norm(torch.cat(st_all, 0))).float(), tgt, reduction='none').mean(-1)
        loss = loss + hp['reg_w'] * (lr_ * w * okr).sum() / (w * okr).sum().clamp(min=1)
    out['loss'] = loss
    if want_correct: out['corr0'] = right0 & valid0 & (lab0 >= 0)
    return out


@torch.no_grad()
def evaluate(m, held, f0n, emb, escale, inv, hp, kmax=8):
    """Simulated tokens per verification step on held-out generations for max_proposals = 1..kmax."""
    m.eval(); n0 = NEW - 1; steps = [0] * (kmax + 1); toks = 0
    hp = dict(hp, gamma=1.0, alpha=0.0, lam=1.0, reach=1.0, cw=1.0, reg_w=0.0, drop=0.0)
    for ch, idx in held:
        for i0 in range(0, len(idx), 8):
            ii = idx[i0:i0 + 8]; b = make_batch(ch, ii, f0n); T = b['T']; B = len(ii)
            starts = torch.arange(T - 1, T - 1 + n0, device='cuda')[None].expand(B, n0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = loss_and_stats(m, b, emb, escale, inv, n0, kmax - 1, hp, starts=starts, want_correct=True)
            corr = torch.cat((o['corr0'][:, :, None], o['corrc']), 2).cpu().numpy(); ng = b['ngen'].cpu().numpy()
            for r in range(B):
                n_tot = int(ng[r]); toks += n_tot - 1
                for K in range(1, kmax + 1):
                    i = 0; s = 0
                    while i + 1 < n_tot:
                        lim = min(K, n_tot - (i + 1)); n = 0
                        while n < lim and corr[r, i, n]: n += 1
                        i += n + 1; s += 1
                    steps[K] += s
    m.train()
    return {K: toks / max(1, steps[K]) for K in range(1, kmax + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=int, required=True); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    budget = float(a.seconds)
    torch.manual_seed(a.seed); random.seed(a.seed); rng = random.Random(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    total_mem = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.98, CFG['gpu_cap'] / total_mem))
    gen_end = START + CFG['gen_frac'] * budget
    train_end = START + budget - max(40.0, 0.055 * budget)
    scale = min(1.0, budget / 1800.0) ** 0.5          # smaller generation batches for short development runs
    layers = list(CFG['layers']); cap = layers[0]
    hp = {k: CFG[k] for k in ('gamma', 'alpha', 'cw', 'lam', 'reach', 'reg_w', 'drop', 'hdrop')}

    from transformers import AutoTokenizer, AutoModelForCausalLM
    box = {}

    def tok_job():
        try:
            tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
            sel = select_prompts(a.seed, int(CFG['pool'] * max(0.15, min(1.0, budget / 1800.0))))
            box['enc'] = tok(sel)['input_ids']
        except BaseException as e:      # surfaced in the main thread
            box['err'] = e
    th = threading.Thread(target=tok_job); th.start()
    target = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval().requires_grad_(False)
    th.join()
    if 'err' in box: raise box['err']
    tc = target.config
    c = dict(kind=CFG['kind'], width=CFG['width'], inner=CFG['inner'], heads=CFG['heads'], depth=CFG['depth'], layers=layers,
             vocab_size=CFG['vocab_size'], target_width=tc.hidden_size, target_vocab=tc.vocab_size, max_proposals=CFG['max_proposals'], activation=CFG['activation'])
    validate(c, tc.hidden_size, tc.vocab_size, tc.num_hidden_layers)
    fg = FastGen(target)
    batches = make_gen_batches(box['enc'], rng, CFG['kv_budget'], scale)
    log(phase='loaded', prompts=len(box['enc']), batches=len(batches))

    # ---- generation
    chunks = []; feat_bytes = 0; rate = 11000.0; nseq = 0; fscale = None; f0n = None
    for bi, bt in enumerate(batches):
        B = len(bt); T = max(len(e) for e in bt)
        need = B * (T + NEW - 1) * 4096
        est = B * (NEW + 0.35 * T) / rate + 1.0
        now = time.monotonic()
        if chunks and (now + est > gen_end or feat_bytes + need > CFG['feat_budget']):
            if feat_bytes + need > CFG['feat_budget']: break
            continue
        ids = torch.full((B, T), EOS[1], dtype=torch.long); lens = torch.tensor([len(e) for e in bt])
        for i, e in enumerate(bt): ids[i, T - len(e):] = torch.tensor(e)
        t0 = time.monotonic()
        try:
            gen, ngen, feats, topv, topi = fg.generate(ids.cuda(), lens.cuda(), NEW, [cap])
        except torch.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache(); log(phase='gen_oom', B=B, T=T); continue
        torch.cuda.synchronize(); dt = time.monotonic() - t0
        rate = 0.5 * rate + 0.5 * (B * (NEW + 0.35 * T) / dt)
        f = feats.pop(cap); del feats
        if fscale is None:
            # per-dimension RMS over the positions that are fed back during generation
            nb = min(B, 256); x = f[:nb, T - 1:T - 1 + NEW].float()
            mk = torch.arange(NEW, device=x.device)[None] < ngen[:nb, None]
            x.masked_fill_(~mk[:, :, None], 0.0)
            fscale = 1.0 / (x.pow_(2).sum((0, 1)) / mk.sum().clamp(min=1)).sqrt().clamp(min=1e-3)
            # the context-free first prompt position carries a massive activation: mute those dimensions
            f0 = f[0, T - len(bt[0])].float()
            fscale = torch.minimum(fscale, 32.0 / f0.abs().clamp(min=1e-6))
            f0n = (f0 * fscale).clone()
            del x, mk, f0
        q = quantize(f, fscale); del f
        try: buf = torch.empty(q.shape, dtype=q.dtype, pin_memory=True)
        except Exception: buf = torch.empty(q.shape, dtype=q.dtype)
        buf.copy_(q); del q
        chunks.append(dict(T=T, tok=torch.cat((ids, gen.cpu()), 1), lens=lens, ngen=ngen.cpu(), topv=topv.cpu(), topi=topi.cpu(), feat=buf))
        feat_bytes += need; nseq += B
        del gen, ngen, topv, topi
        torch.cuda.empty_cache()
        log(phase='gen', batch=bi, B=B, T=T, sec=round(dt, 1), nseq=nseq, featGB=round(feat_bytes / 2**30, 1), peakGB=round(torch.cuda.max_memory_reserved() / 2**30, 1))
    emb = target.get_input_embeddings().weight.detach().clone()
    del fg, target; gc.collect(); torch.cuda.empty_cache()

    # ---- move the dataset to the GPU
    held = []; g = torch.Generator().manual_seed(a.seed)
    for ch in chunks:
        for k in ('tok', 'lens', 'ngen', 'topv', 'topi', 'feat'): ch[k] = ch[k].cuda()
        n = ch['tok'].shape[0]
        nh = min(n // 4, int(math.ceil(CFG['held'] * n / max(1, nseq)))) if nseq >= 1000 else 0
        perm = torch.randperm(n, generator=g).cuda()
        ch['train'] = perm[nh:]
        if nh: held.append((ch, perm[:nh]))
    counts = torch.zeros(emb.shape[0], dtype=torch.long, device='cuda')
    for ch in chunks:
        gen = ch['tok'][:, ch['T']:]; msk = torch.arange(NEW, device='cuda')[None] < ch['ngen'][:, None]
        counts += torch.bincount(gen[msk], minlength=emb.shape[0])
    V = c['vocab_size']
    top = (counts.float() + 1e-3 * torch.rand(emb.shape[0], device='cuda')).topk(V).indices.sort().values
    inv = torch.full((emb.shape[0],), -1, dtype=torch.long, device='cuda'); inv[top] = torch.arange(V, device='cuda')
    escale = 1.0 / emb.float().pow(2).mean().sqrt().item()
    log(phase='data', nseq=nseq, chunks=len(chunks), held=sum(len(i) for _, i in held), coverage=round(counts[top].sum().item() / max(1, counts.sum().item()), 5), distinct=int((counts > 0).sum()))

    # ---- training
    m = Proposal(c).cuda(); m.token_ids.copy_(top)
    reg = torch.nn.Linear(c['width'], 4096).cuda() if hp['reg_w'] > 0 else None
    params = list(m.parameters()) + (list(reg.parameters()) if reg is not None else [])
    decay = [p for p in params if p.dim() >= 2]; nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=CFG['wd']), dict(params=nodecay, weight_decay=0.0)], lr=CFG['lr'], betas=(0.9, 0.95), fused=True)
    sizes = torch.tensor([float(len(ch['train'])) for ch in chunks])
    t_train = time.monotonic(); span = max(1.0, train_end - t_train); step = 0; seen = 0; lossm = 0.0; bad = 0; bs = CFG['bs']
    lr_mult = 1.0; win = []; prev_win = None; snaps = []; rollbacks = 0; last_snap = 0

    def snapshot():
        return ([p.detach().clone() for p in params],
                [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()} for p in params])

    def restore(snap):
        with torch.no_grad():
            for p, w_, s_ in zip(params, snap[0], snap[1]):
                p.copy_(w_); st_ = opt.state[p]
                for k, v in s_.items():
                    if torch.is_tensor(v): st_[k].copy_(v)
                    else: st_[k] = v

    while True:
        now = time.monotonic(); frac = (now - t_train) / span
        if frac >= 1: break
        lr = lr_mult * CFG['lr'] * min(1.0, (step + 1) / CFG['warm']) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gp in opt.param_groups: gp['lr'] = lr
        ch = chunks[int(torch.multinomial(sizes, 1))]
        idx = ch['train'][torch.randint(0, len(ch['train']), (bs,), device='cuda')]
        try:
            b = make_batch(ch, idx, f0n)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = loss_and_stats(m, b, emb, escale, inv, CFG['C'], CFG['J'], hp, reg=reg)
            loss = o['loss']
            if not torch.isfinite(loss): raise FloatingPointError
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        except torch.OutOfMemoryError:
            b = o = loss = None; opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
            bs = max(4, bs // 2); log(phase='train_oom', bs=bs); continue
        except FloatingPointError:
            bad += 1; opt.zero_grad(set_to_none=True)
            if snaps: restore(snaps[0]); lr_mult *= 0.5; win = []
            if bad > 20: break
            continue
        step += 1; seen += bs; lh = float(o['loss_h']); lossm = lh if step == 1 else 0.98 * lossm + 0.02 * lh; win.append(lh)
        if len(win) >= 100:
            cur = sum(win) / len(win); win = []
            if prev_win is not None and step > 400 and cur > 1.4 * prev_win + 0.25 and snaps and rollbacks < 6:
                restore(snaps[0]); lr_mult *= 0.5; rollbacks += 1       # divergence: back to an older state with a smaller step
                log(phase='rollback', step=step, loss=round(cur, 4), prev=round(prev_win, 4), lr_mult=lr_mult)
            else:
                prev_win = cur if prev_win is None else min(cur, 0.5 * (cur + prev_win))
                if step - last_snap >= 300:
                    snaps.append(snapshot()); snaps = snaps[-2:]; last_snap = step
        if step % 200 == 0: log(phase='train', step=step, loss=round(lossm, 4), lr=round(lr, 6), epochs=round(seen / max(1, nseq), 2))
    if step == 0: raise RuntimeError('no training update finished')
    log(phase='trained', steps=step, epochs=round(seen / max(1, nseq), 2), rollbacks=rollbacks, peakGB=round(torch.cuda.max_memory_reserved() / 2**30, 1))

    # ---- choose the number of proposals per verification from held-out chain statistics
    if held and time.monotonic() < START + budget - 30:
        try:
            del opt, snaps; gc.collect(); torch.cuda.empty_cache()
            tps = evaluate(m, held, f0n, emb, escale, inv, hp)
            a_, b_ = CFG['step_ms']
            best = max(tps, key=lambda K: tps[K] / (a_ + b_ * K))
            c['max_proposals'] = int(best)
            log(phase='eval', tokens_per_step={K: round(v, 3) for K, v in tps.items()}, max_proposals=int(best))
        except Exception as e:
            log(phase='eval_failed', err=str(e)[:200])

    # ---- fold the input scaling into the weights and save
    with torch.no_grad():
        m.feature.weight *= fscale[None, :]
        m.token.weight *= escale
        for p in m.parameters(): torch.nan_to_num_(p, nan=0.0, posinf=0.0, neginf=0.0)
    validate(c, tc.hidden_size, tc.vocab_size, tc.num_hidden_layers)
    save(m.to(torch.bfloat16), a.out)
    with open(os.path.join(a.out, 'training.json'), 'w') as f:
        json.dump(dict(steps=step, seed=a.seed, nseq=nseq, elapsed=time.monotonic() - START, peak_reserved=torch.cuda.max_memory_reserved()), f)
    log(phase='saved', params=m.parameters_count(), max_proposals=c['max_proposals'])
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
