"""One offline target reference and three positionwise suffix branches from immutable captures."""
from pathlib import Path
import sys,ctypes as C, mmap, os, math, time, inspect, json, hashlib, gc, resource
sys.path[:0]=[str(Path.cwd()),str(Path("../c2-format").resolve())]
from util import *
from native import Native,FORMATS,FP,U8
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl

new_files()
assert read("admission.json")["status"]=="PASS" and not Path("counter.json").exists()
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.manual_seed(20261202);torch.use_deterministic_algorithms(True)
toks=read("tokens.json")
ids,mask,pos=(torch.tensor(toks[k],dtype=torch.long,device="cpu") for k in ("ids","mask","positions"))
config=AutoConfig.from_pretrained(snap,local_files_only=True,trust_remote_code=False).text_config
config._attn_implementation="eager";assert not config.tie_word_embeddings
head=headers(); mapped={}
for k,v in head.items():
    if k.startswith("model.language_model."):mapped["model."+k.removeprefix("model.language_model.")]=v
    elif k=="lm_head.weight":mapped[k]=v
with torch.device("meta"):
    model=impl.Qwen3_5ForCausalLM(config)
model.eval()
model.model.rotary_emb=impl.Qwen3_5TextRotaryEmbedding(config).eval()
assert all(buf.device.type=="cpu" for buf in model.buffers())
original=dict(model.named_parameters())
assert set(original)==set(mapped),("text key bijection",sorted(set(original)^set(mapped))[:12])
dtype={"BF16":torch.bfloat16,"F32":torch.float32}
assert all(list(val.shape)==mapped[k]["shape"] and mapped[k]["dtype"] in dtype for k,val in original.items())
groups={"emb":model.model.embed_tokens,"norm":model.model.norm,"head":model.lm_head,**{f"L{i}":layer for i,layer in enumerate(model.model.layers)}}
member={}
for k,param in original.items():
    name,_,field=k.rpartition(".");owner=model.get_submodule(name)
    group="emb" if k.startswith("model.embed_tokens.") else "norm" if k.startswith("model.norm.") else "head" if k.startswith("lm_head.") else "L"+k.split(".")[2]
    member.setdefault(group,[]).append((k,owner,field))
live=set()
def mapped_tensor(spec):
    a,b=spec["data_offsets"];begin=spec["origin"]+a; aligned=begin//mmap.ALLOCATIONGRANULARITY*mmap.ALLOCATIONGRANULARITY
    with (snap/spec["file"]).open("rb") as f:
        view=mmap.mmap(f.fileno(),begin-aligned+b-a,access=mmap.ACCESS_READ,offset=aligned)
    # torch retains the memoryview exporter until this parameter is detached.
    t=torch.frombuffer(view,dtype=dtype[spec["dtype"]],count=math.prod(spec["shape"]),offset=begin-aligned)
    assert t.numel()*t.element_size()==b-a
    return t.reshape(spec["shape"])
def activate(g):
    if g in live:return
    for k,owner,field in member[g]:
        setattr(owner,field,nn.Parameter(mapped_tensor(mapped[k]),requires_grad=False))
    live.add(g)
def retire(g):
    for k,owner,field in member[g]:setattr(owner,field,original[k])
    live.remove(g)
def check_time():
    if time.time()>=read("config.json")["deadline_epoch"]:raise TimeoutError("C3 wall-time cap")
    if memory()["process_RSS"]>=cap:raise MemoryError("C3 RSS ceiling")
def hooks(g):
    def pre(module,args):
        check_time();activate(g)
    def post(module,args,out):
        if g not in ("L63","norm","head"):retire(g)
    return groups[g].register_forward_pre_hook(pre),groups[g].register_forward_hook(post)
hooks_kept=[h for g in groups for h in hooks(g)]
target="model.layers.63.self_attn.o_proj.weight"
o=model.model.layers[63].self_attn.o_proj
assert o.bias is None and mapped[target]["shape"]==[5120,6144] and mapped[target]["dtype"]=="BF16"
refW=mapped_tensor(mapped[target])
assert refW.is_contiguous()
engine=Native();files={};sizes=read("../c3-sizing/metrics.json")["native_bytes"]
with torch.inference_mode():
    # Encode the same row-aligned FP32 block stream once per format.
    hs=hashlib.sha256()
    with Path("Q4_K.native").open("xb") as four, Path("Q5_K.native").open("xb") as five:
        for start in range(0,refW.shape[0],16):
            x=refW[start:start+16].float().contiguous();n=x.numel()
            hs.update(C.string_at(x.data_ptr(),4*n))
            for q,dest in (("Q4_K",four),("Q5_K",five)):
                length=n//256*FORMATS[q][1];buf=(C.c_ubyte*(length+32))()
                C.memset(C.addressof(buf),165,length+32)
                engine.enc[q](C.cast(x.data_ptr(),FP),C.cast(C.byref(buf,16),U8),n)
                assert bytes(buf[:16])+bytes(buf[-16:])==b"\xa5"*32
                dest.write(C.string_at(C.addressof(buf)+16,length))
    for q,size in sizes.items():
        path=Path(q+".native");assert path.stat().st_size==size
        files[q]={"bytes":size,"sha256":sha(path)}
    del x

def decode(q):
    mat=torch.empty(refW.shape,dtype=torch.float32)
    with Path(q+".native").open("rb") as inp:
        for i in range(0,mat.shape[0],16):
            dst=mat[i:i+16];n=dst.numel();amount=n//256*FORMATS[q][1]
            raw=inp.read(amount);assert len(raw)==amount
            inpbuf=(C.c_ubyte*amount).from_buffer_copy(raw)
            engine.dec[q](inpbuf,C.cast(dst.data_ptr(),FP),n)
        assert not inp.read(1) and torch.isfinite(mat).all()
    return mat
layer=model.model.layers[63]
assert layer.block_type=="full_attention" and len(model.model.layers)==64
# Check the installed operations after the cut, including LM logit slicing. No downstream token mixing.
def ordered(source,pieces):
    cursor=0
    for s in pieces: cursor=source.index(s,cursor)+len(s)
ordered(inspect.getsource(impl.Qwen3_5Attention.forward),["torch.sigmoid(gate)","self.o_proj(attn_output)","return attn_output, attn_weights"])
ordered(inspect.getsource(impl.Qwen3_5DecoderLayer.forward),["residual = hidden_states","self.self_attn(","hidden_states = residual + hidden_states","residual = hidden_states","self.post_attention_layernorm(hidden_states)","self.mlp(hidden_states)","hidden_states = residual + hidden_states","return hidden_states"])
ordered(inspect.getsource(impl.Qwen3_5TextModel.forward),["for i, decoder_layer","self.norm(hidden_states)","last_hidden_state=hidden_states"])
ordered(inspect.getsource(impl.Qwen3_5ForCausalLM.forward),["outputs.last_hidden_state","slice(-logits_to_keep, None)","self.lm_head(hidden_states[:, slice_indices, :])","logits=logits"])
src=inspect.getsource(impl.torch_chunk_gated_delta_rule)
assert "torch.float32" in src and "initial_state is None" in src
implpath=Path(inspect.getfile(impl));old=read("../c3-preflight/runtime-probe.json")
assert sha(implpath)==old["implementation_sha256"]["transformers/models/qwen3_5/modeling_qwen3_5.py"]
counter={"reference":0,"suffix":[]}
captures={}
def residual_hook(mod,args): captures["residual"]=args[0].detach().clone()
layer.register_forward_pre_hook(residual_hook)
def projected(x,w):
    assert x.dtype==torch.bfloat16 and w.dtype==torch.float32
    return F.linear(x.float(),w).to(x.dtype)
def reference_linear(x):
    captures["x"]=x.detach().clone()
    out=projected(x,o.weight.float())
    captures["projection"]=out[:,-1:,:].detach().clone()
    return out
o.forward=reference_linear
save("runtime.json",{"seed":20261202,"tokens_sha256":sha("tokens.json"),"plan_sha256":sha("../c3-sizing/config.json"),"source_sha256":sha(implpath),"cut":"after gated attention input, before o_proj; same residual, norm/FFN/residual, final norm and LM head. Last layer. No omitted attention or cache update downstream.","arithmetic":"reference and variants share float32 F.linear then cast to observed BF16; eager attention, no cache, explicit left padding masks/positions; torch chunk gated delta CPU fallback internal FP32, initial state None","activation_shape":"same real batch geometry for each suffix to preserve reduction shapes; score final real position only","modules":"official Qwen3_5ForCausalLM/Qwen3_5TextModel with exact native parameters; only language keys and untied head used","backbone_types":sorted({v["dtype"] for v in mapped.values()}),"engine_files":files,"source_ordered_fp32_sha256":hs.hexdigest(),"torch":torch.__version__,"num_threads":torch.get_num_threads(),"launches":counter})
def kl(p,other):
    logp=F.log_softmax(p.double(),dim=-1)
    logq=F.log_softmax(other.double(),dim=-1)
    val=(logp.exp()*(logp-logq)).sum(-1).flatten()
    assert torch.isfinite(val).all() and (val>=-1e-12).all()
    return val.clamp_min(0).tolist()
def freeze_caps():
    for name in ("x","residual","projection","logits"): torch.save(captures[name],name+".pt")
    save("capture-hashes.json",{name:sha(name+".pt") for name in ("x","residual","projection","logits")})
with torch.inference_mode():
    assert read("admission.json")["active_set_budget_bytes"]<min(cap-memory()["process_RSS"],memory()["MemAvailable"])
    counter["reference"]=1;save("counter.json",counter)
    net=model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=None,use_cache=False,logits_to_keep=1,return_dict=True)
    captures["logits"]=net.logits.float().clone();del net
    assert live=={"head","norm","L63"}
    assert captures["logits"].shape==(6,1,config.vocab_size)
    freeze_caps()
    hooks=[h.remove() for h in hooks_kept]
    measures={}
    for q in ("reference","Q4_K","Q5_K"):
        check_time()
        W=refW.float() if q=="reference" else decode(q)
        counter["suffix"].append(q);save("counter.json",counter)
        y=projected(captures["x"],W);del W
        u=captures["residual"]+y
        v=layer.mlp(layer.post_attention_layernorm(u))+u
        logits=model.lm_head(model.model.norm(v)[:,-1:,:]).float()
        truth=captures["projection"].double();e=((y[:,-1:,:].double()-truth)**2).sum((1,2));energy=(truth**2).sum((1,2))
        scores=kl(captures["logits"],logits)
        torch.save(logits,q+"-logits.pt")
        measures[q]={"KL":scores,"projection_sse":e.tolist(),"projection_energy":energy.tolist(),"projection_relative_squared_error":e.sum().item()/energy.sum().item() if energy.sum().item() else None,"max_logit_difference":(logits-captures["logits"]).abs().max().item()}
        save("branches.json",measures)
        if q=="reference" and max(scores)>plan["decision"]["reference_replay_max_KL_nats"]:raise ValueError("original-weight replay control failed")
        del y,u,v,logits
engine.close()
g=plan["decision"];floor=max(measures["reference"]["KL"]);a=measures["Q4_K"]["KL"];b=measures["Q5_K"]["KL"]
da,db=math.fsum(a)/6,math.fsum(b)/6;diff=[x-y for x,y in zip(a,b)];gain=math.fsum(diff)/6
near=da<=max(1e-12,10*floor);wins=sum(v>0 for v in diff);rel=gain/da if da else None
passed=not near and rel>=g["min_relative_mean_KL_reduction"] and wins>=g["min_strict_positive_pairs"] and gain>g["min_gain_multiple_of_max_reference_replay_KL"]*floor
outcome="POSITIVE" if passed else "NEGATIVE" if not near and gain < -10*floor and gain<0 else "INCONCLUSIVE"
save("metrics.json",{"work_status":"DONE","research_outcome":outcome,"prompts":plan["development_inputs"],"counter":counter,"outcomes":measures,"Q4_mean":da,"Q5_mean":db,"gain_nats":gain,"paired_gains":diff,"relative_reduction":rel,"positive_pairs":wins,"control_floor":floor,"near_zero":near,"advance":passed,"peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"native_bytes":files,"additional_bytes":sizes["Q5_K"]-sizes["Q4_K"]})
print(outcome,da,db,gain,wins,flush=True)
