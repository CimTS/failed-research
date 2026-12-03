from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from util import *
new_files()
import torch
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(snap,local_files_only=True,trust_remote_code=False,padding_side="left")
spec=plan["development_inputs"]
prompts=[tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p in spec]
comparison=tok.apply_chat_template([{"role":"user","content":spec[0]}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
assert comparison!=prompts[0] and tok.chat_template.strip()==(snap/"chat_template.jinja").read_text().strip()
inputs=tok(prompts,add_special_tokens=False,padding=True,truncation=False,return_tensors="pt")
ids=inputs.input_ids;mask=inputs.attention_mask
assert ids.shape[0]==6 and ids.shape[1]<=96 and (mask[:,-1]==1).all()
pos=(mask.cumsum(-1)-1).clamp_min(0)
save("tokens.json",{"inputs":spec,"rendered":prompts,"ids":ids.tolist(),"mask":mask.tolist(),"positions":pos.tolist(),"T":ids.shape[1],"token_lengths":mask.sum(-1).tolist(),"thinking_option_changes_render":True})
h=headers()
text={k:v for k,v in h.items() if k=="lm_head.weight" or k.startswith("model.language_model.")}
sz=lambda v:v["data_offsets"][1]-v["data_offsets"][0]
all_text=sum(map(sz,text.values()))
layers={i:sum(sz(v) for k,v in text.items() if k.startswith(f"model.language_model.layers.{i}.")) for i in range(64)}
vocab=sz(text["lm_head.weight"])
assert text["lm_head.weight"]["dtype"]=="BF16" and all(v>0 for v in layers.values())
# Bound the reference working set for a meta-init, direct read-only mapping of the exact text parameters.
# Retire consumed decoder-layer mappings in this process after each layer, retaining the last layer for replay.
# Releasing a mapping leaves the checkpoint/file cache untouched. Full head plus one pack per active operand.
mem=memory()
limit=min(cap-mem["process_RSS"],mem["MemAvailable"],read("config.json")["cgroup_remaining_bytes"])
parts={"largest_decoder_layer":max(layers.values()),"final_layer_retained":layers[63],"full_LM_head":vocab,"LM_head_pack_allowance":vocab,"embedding_lookup_conservative_full_matrix":sz(text["model.language_model.embed_tokens.weight"]),"serial_projection_FP32_and_conversion":4*5120*6144+(64<<20),"eager_activations_and_recurrent_workspace":2<<30,"backend_allocator_and_io_slack":2<<30}
need=sum(parts.values())
save("admission.json",{"status":"PASS" if limit>=need else "BLOCKED","loader":"Meta-init official Qwen3_5 text modules. Direct file-backed safetensors parameter views, exact name/dtype/shape bijection, no model-sized copy. Map only inputs for the active module; release processed layers after forward, retain last layer for suffix replays. mmap bound checked again at runtime. Full precision overrides only at frozen target.","mem":mem,"new_memory_available":limit,"active_set_budget_bytes":need,"parts":parts,"text_weight_bytes":all_text,"peak_single_layer":max(layers.values()),"actual_prompt_shape":list(ids.shape),"verified_files":len(state["verified"]),"read_only":True,"model_forwards":0})
print(read("admission.json"))
