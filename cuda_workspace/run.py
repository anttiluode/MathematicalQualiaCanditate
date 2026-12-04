"""Frozen Qwen3 recurrent workspace: real model, no token generation.
Transformers 4.57.6 reference API; native replay parity checked before experiments.
All layer indices zero-based, end exclusive. No KV cache or gradients.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3-1.7B"
# Each scenario has a balanced 2x2 rule/observation design.
# These are functional diagnostic tasks, not a standardized benchmark.
CASES = [
    ("Traffic", "green", "red", "The traffic lamp is"),
    ("Door", "locked", "open", "The door is"),
    ("Weather", "rain", "snow", "The weather report says"),
    ("Animal", "dog", "cat", "The animal seen is a"),
    ("Sound", "bell", "horn", "The sound was a"),
    ("Fruit", "apple", "pear", "The fruit on the table is a"),
    ("Vehicle", "bus", "train", "The vehicle is a"),
    ("Room", "kitchen", "garage", "The person entered the"),
    ("Time", "morning", "night", "The visit happened in the"),
    ("Signal", "high", "low", "The sensor reading is"),
    ("Material", "wood", "metal", "The object is made of"),
    ("Direction", "north", "south", "The arrow points"),
    ("Temperature", "warm", "cold", "The water feels"),
    ("Motion", "moving", "still", "The object is"),
    ("Shape", "round", "square", "The object looks"),
    ("Size", "large", "small", "The object is"),
]

def tensor_output(y):
    return y[0] if isinstance(y, (tuple, list)) else y

def rms(x):
    return x.float().square().mean(dim=-1, keepdim=True).sqrt()

def match_rms(y, ref):
    return (y.float() * (rms(ref) / rms(y).clamp_min(1e-6))).to(y.dtype)

def relative_delta(a, b):
    return float((a.float()-b.float()).norm() / b.float().norm().clamp_min(1e-6))

def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0))

def advance(x, z, x0, alpha, anchor, gains=None, normalize=True):
    # Reentry is an explicit experimental adapter, not part of stock Qwen.
    target = match_rms(z, x0) if normalize else z
    a = alpha if gains is None else alpha * gains
    mixed = x.float() + a * (target.float() - x.float())
    return ((1-anchor)*mixed + anchor*x0.float()).to(x.dtype)

class Replay:
    """Capture native layer-call arguments and reuse them, including rotary positions."""
    def __init__(self, model, ids, start, end):
        self.model, self.start, self.end = model, start, end
        self.layers = model.model.layers
        self.calls = {}
        self.initial = None
        hooks = []
        def make_hook(i):
            def hook(module, args, kwargs):
                kw = dict(kwargs)
                if args:
                    hidden, tail = args[0], args[1:]
                else:
                    hidden, tail = kw.pop("hidden_states"), ()
                if i == start:
                    self.initial = hidden.detach().clone()
                for key in ("past_key_values", "past_key_value"):
                    if kw.get(key) is not None:
                        raise RuntimeError("Unexpected KV cache; recurrence requires use_cache=False.")
                self.calls[i] = (bool(args), tail, kw)
            return hook
        try:
            for i in range(start, len(self.layers)):
                hooks.append(self.layers[i].register_forward_pre_hook(make_hook(i), with_kwargs=True))
            self.native = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0,-1].float()
        finally:
            for h in hooks:
                h.remove()
        if self.initial is None or len(self.calls) != len(self.layers)-start:
            raise RuntimeError("Could not capture native Qwen decoder layer calls.")
        self.n = ids.shape[1]

    def layer(self, i, x, bidirectional=False):
        positional, tail, kw = self.calls[i]
        kw = dict(kw)
        if bidirectional:
            if "attention_mask" not in kw:
                raise RuntimeError("Cannot safely override the captured attention mask.")
            # No padding, one sequence. Preserve native RoPE and positions.
            kw["attention_mask"] = torch.zeros(
                (1,1,self.n,self.n), device=x.device, dtype=x.dtype)
        if positional:
            y = self.layers[i](x,*tail,**kw)
        else:
            y = self.layers[i](hidden_states=x,**kw)
        return tensor_output(y)

    def band(self, x, bidirectional=False):
        for i in range(self.start, self.end):
            x = self.layer(i,x,bidirectional)
        return x

    def read(self, z):
        # The suffix stays causal even in the experimental bidirectional band.
        for i in range(self.end,len(self.layers)):
            z = self.layer(i,z)
        h = self.model.model.norm(z[:,-1:,:])
        return self.model.lm_head(h)[0,-1].float()

    def parity(self, candidates=None):
        pred = self.read(self.band(self.initial))
        err = float((pred-self.native).abs().max())
        if candidates is not None:
            a,b = candidates
            margin_err = float(abs((pred[a]-pred[b])-(self.native[a]-self.native[b])))
        else:
            margin_err = None
        ok = err <= .10 and int(pred.argmax()) == int(self.native.argmax()) and (
            margin_err is None or margin_err <= .05)
        if not ok:
            raise RuntimeError(f"Native replay parity FAILED: max logit error={err}, margin error={margin_err}.")
        return {"max_logit_error":err,"margin_error":margin_err,"argmax_equal":True}

def render(tok, name, first, second, observed, memory_bit, observation_bit):
    a,b = ("A","B") if not memory_bit else ("B","A")
    memory = f"If the {name.lower()} is {first}, choose {a}; otherwise choose {b}."
    perception = f"{observed} {first if not observation_bit else second}."
    message = ("Use the memory rule to interpret the observation. Choose exactly A or B.\n"
               f"Memory: {memory}\nObservation: {perception}\nWhich letter is correct?")
    prompt = tok.apply_chat_template([{"role":"user","content":message}],
                                    tokenize=False,add_generation_prompt=True,
                                    enable_thinking=False) + "Answer:"
    enc = tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    spans = {}
    for key,value in (("memory",memory),("perception",perception)):
        pos = prompt.index(value)
        spans[key] = [i for i,(l,r) in enumerate(offsets) if l<pos+len(value) and r>pos]
        if not spans[key]:
            raise RuntimeError("Cannot locate semantic register.")
    ids = enc["input_ids"]
    labels = []
    for label in (" A"," B"):
        full = tok(prompt+label,add_special_tokens=False)["input_ids"]
        if full[:-1] != ids:
            raise RuntimeError("A/B candidate is not exactly one appended token.")
        labels.append(full[-1])
    if labels[0] == labels[1]:
        raise RuntimeError("A/B token IDs collide.")
    return prompt,ids,spans,labels

def aligned_layout(items):
    # Require identical position layout outside independently edited register spans.
    _,ref,spans,labels = items[0]
    inside = set(spans["memory"]+spans["perception"])
    if set(spans["memory"]) & set(spans["perception"]):
        return False
    for _,ids,s,lab in items[1:]:
        if len(ids)!=len(ref) or s!=spans or lab!=labels:
            return False
        if any(a!=b for i,(a,b) in enumerate(zip(ref,ids)) if i not in inside):
            return False
    return True

def readout_row(logits,tok,labels=None):
    topv,topi = logits.topk(5)
    logz = logits.logsumexp(0)
    out={"top_tokens":[{"text":tok.decode([int(i)]),"id":int(i),
                        "p":float((v-logz).exp())} for v,i in zip(topv,topi)]}
    if labels is not None:
        a,b = labels
        out.update(margin=float(logits[a]-logits[b]),
                   predicted="A" if logits[a]>=logits[b] else "B",
                   full_top1=int(logits.argmax()))
    return out

def trajectory(r, initial, tok, labels, cfg, mode):
    x0=initial.clone()
    x=x0.clone()
    f=torch.zeros_like(x[..., :1],dtype=torch.float32)
    previous=None
    rows=[]
    vectors=[]
    for t in range(cfg.steps+1):
        # t=0 is one band pass. For causal native states it equals the stock model.
        z=r.band(x,bidirectional=(mode=="bidi"))
        if not torch.isfinite(z).all():
            raise RuntimeError("Nonfinite band output; reduce update or switch on RMS matching.")
        logits=r.read(z)
        row=readout_row(logits,tok,labels)
        row.update(step=t, band_passes=t+1, relative_state_drift=relative_delta(x,x0),
                   state_cosine=cosine(x,x0), reentry_rms=float(rms(x).mean()),
                   band_output_rms=float(rms(z).mean()),
                   relative_step=relative_delta(z,x))
        if not math.isfinite(float(logits.abs().max())):
            raise RuntimeError("Nonfinite readout.")
        rows.append(row)
        vectors.append(z[0,-1].float().cpu())
        if t==cfg.steps:
            break
        if mode=="static":
            x=x0.clone()
            continue
        gains=None
        if mode=="fatigue":
            # Explicit exploratory local *state update* fatigue, not attention fatigue.
            direction=(match_rms(z,x0) if not cfg.no_rms else z).float()-x.float()
            if previous is not None:
                same=torch.nn.functional.cosine_similarity(direction,previous,dim=-1).clamp(0,1)
                f=.85*f+.15*same[...,None]
            previous=direction
            gains=torch.exp(-cfg.fatigue*f)
            row["next_gain_mean"]=float(gains.mean())
        x=advance(x,z,x0,cfg.alpha,cfg.anchor,gains,not cfg.no_rms)
    return rows,vectors

def interaction(a,b,c,d):
    return d-c-b+a

def summarize(cases, modes, steps):
    summary={}
    for mode in modes:
        for route in ("text","patch"):
            key=route+"/"+mode
            group=[c["runs"][key] for c in cases if key in c["runs"]]
            if not group:
                continue
            series=[]
            for t in range(steps+1):
                cell=[q["conditions"][i][t] for q in group for i in range(4)]
                signs=[1,-1,-1,1]
                correct=sum((row["margin"]>0 if signs[i%4]>0 else row["margin"]<0)
                            for i,row in enumerate(cell))
                margins=[signs[i%4]*row["margin"] for i,row in enumerate(cell)]
                series.append({"step":t,"accuracy":correct/len(cell),
                    "mean_correct_margin":sum(margins)/len(margins),
                    "mean_signed_interaction":sum(q["interaction"][t]["margin"] for q in group)/len(group),
                    "mean_residual_interaction_rms":sum(q["interaction"][t]["residual_rms"] for q in group)/len(group),
                    "mean_drift":sum(row["relative_state_drift"] for row in cell)/len(cell)})
            summary[key]=series
    return summary

def self_test():
    x=torch.tensor([[[1.,2.],[3.,4.]]])
    z=2*x
    assert torch.allclose(match_rms(z,x),x)
    assert torch.allclose(advance(x,z,x,.4,.2),x)
    assert torch.allclose(advance(x,z,x,.4,1.,normalize=False),x)
    assert torch.allclose(advance(x,z,x,.5,0.,normalize=False),1.5*x)
    assert interaction(1,2,3,4)==0
    assert interaction(0,1,1,4)==2
    print("Six tensor arithmetic checks passed; no pretrained model tested.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--device",default="cuda")
    p.add_argument("--dtype",choices=["float16","bfloat16","float32"],default="float16")
    p.add_argument("--start",type=int,default=8)
    p.add_argument("--end",type=int,default=16)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--alpha",type=float,default=.25)
    p.add_argument("--anchor",type=float,default=.15)
    p.add_argument("--fatigue",type=float,default=2.)
    p.add_argument("--no-rms",action="store_true")
    p.add_argument("--modes",nargs="+",choices=["causal","bidi","static","fatigue"],
                   default=["causal","bidi","static"])
    p.add_argument("--cases",type=int,default=16)
    p.add_argument("--seed",type=int,default=20261204)
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--prompt",help="Inspect a single free-form prompt instead of factorial tasks.")
    p.add_argument("--out",default="cuda_workspace/results/first.json")
    p.add_argument("--self-test",action="store_true")
    cfg=p.parse_args()
    if cfg.self_test:
        self_test()
        return
    if not (0<=cfg.alpha<=1 and 0<=cfg.anchor<=1 and cfg.steps>=0 and 1<=cfg.cases<=len(CASES)):
        p.error("alpha/anchor must be in [0,1], steps nonnegative, cases 1..16")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable; check the installed PyTorch build.")
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    print("Loading",cfg.model,"transformers",transformers.__version__,flush=True)
    tok=AutoTokenizer.from_pretrained(cfg.model,local_files_only=cfg.local_files_only)
    model=AutoModelForCausalLM.from_pretrained(cfg.model,torch_dtype=getattr(torch,cfg.dtype),
        attn_implementation="eager",local_files_only=cfg.local_files_only).to(cfg.device).eval()
    model.requires_grad_(False)
    n=len(model.model.layers)
    if not 0<=cfg.start<cfg.end<=n:
        p.error(f"Require 0 <= start < end <= {n}")
    if model.config.model_type!="qwen3":
        p.error("This initial implementation is for Qwen3 decoder models.")
    result={"config":vars(cfg),"torch":torch.__version__,"transformers":transformers.__version__,
            "model_revision":getattr(model.config,"_commit_hash",None),
            "cases":[],"skipped":[],"status":"partial"}
    out=Path(cfg.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        result["summary"]=summarize(result["cases"],cfg.modes,cfg.steps)
        temp=out.with_suffix(out.suffix+".tmp")
        temp.write_text(json.dumps(result,indent=2,ensure_ascii=True),encoding="utf-8")
        temp.replace(out)
    def capture(ids):
        return Replay(model,torch.tensor([ids],device=cfg.device),cfg.start,cfg.end)
    with torch.inference_mode():
        if cfg.prompt is not None:
            prompt=tok.apply_chat_template([{"role":"user","content":cfg.prompt}],
                       tokenize=False,add_generation_prompt=True,enable_thinking=False)
            r=capture(tok(prompt,add_special_tokens=False)["input_ids"])
            result["parity"]=r.parity()
            result["prompt_trajectories"]={}
            for mode in cfg.modes:
                rows,_=trajectory(r,r.initial,tok,None,cfg,mode)
                result["prompt_trajectories"][mode]=rows
                for row in rows:
                    print(mode,row["step"],"drift",round(row["relative_state_drift"],3),
                          repr(row["top_tokens"][0]["text"]),round(row["top_tokens"][0]["p"],3),flush=True)
            result["status"]="complete"
            save()
            return
        selected=list(CASES)
        random.Random(cfg.seed).shuffle(selected)
        for case in selected[:cfg.cases]:
            started=time.monotonic()
            name,*parts=case
            items=[render(tok,name,*parts,m,o) for m,o in ((0,0),(1,0),(0,1),(1,1))]
            labels=items[0][3]
            # All four native text conditions still valid if layout fails.
            replays=[capture(item[1]) for item in items]
            parities=[r.parity(item[3]) for r,item in zip(replays,items)]
            layout=aligned_layout(items)
            entry={"name":name,"prompts":[item[0] for item in items],
                   "native":[readout_row(r.native,tok,item[3]) for r,item in zip(replays,items)],
                   "parity":parities,"patch_layout_ok":layout,"runs":{}}
            # Patch independent donor registers into the exact same reference prompt
            # entry state. Memory donor has reference perception; perception donor
            # has reference memory. Other positions are held fixed at F00.
            patches=[]
            if layout:
                s=items[0][2]
                for m,o in ((0,0),(1,0),(0,1),(1,1)):
                    x=replays[0].initial.clone()
                    if m:
                        x[:,s["memory"]]=replays[1].initial[:,s["memory"]]
                    if o:
                        x[:,s["perception"]]=replays[2].initial[:,s["perception"]]
                    patches.append(x)
            else:
                result["skipped"].append({"name":name,"reason":"unequal token/register layout; text only"})
            for mode in cfg.modes:
                for route in ("text","patch"):
                    if route=="patch" and not layout:
                        continue
                    rows,vecs=[],[]
                    for i,r in enumerate(replays):
                        if route=="text":
                            trace,v=trajectory(r,r.initial,tok,items[i][3],cfg,mode)
                        else:
                            trace,v=trajectory(replays[0],patches[i],tok,labels,cfg,mode)
                        rows.append(trace)
                        vecs.append(v)
                    interactions=[]
                    for t in range(cfg.steps+1):
                        vv=interaction(*(v[t] for v in vecs))
                        interactions.append({"step":t,
                           "margin":interaction(*(r[t]["margin"] for r in rows)),
                           "residual_rms":float(vv.square().mean().sqrt())})
                    entry["runs"][route+"/"+mode]={"conditions":rows,"interaction":interactions}
            result["cases"].append(entry)
            result["elapsed_last_case_s"]=time.monotonic()-started
            save()
            print(name,"patch",layout,"seconds",round(result["elapsed_last_case_s"],1),flush=True)
            for k,v in result["summary"].items():
                print(" ",k,"accuracy",round(v[0]["accuracy"],3),"->",round(v[-1]["accuracy"],3),
                      "interaction",round(v[-1]["mean_signed_interaction"],3),flush=True)
        result["status"]="complete"
        save()
    print("Saved",out,flush=True)

if __name__=="__main__":
    main()
