"""Offline integer arithmetic on prior evidence. No model weights are read."""
import datetime, hashlib, json, math
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
c=read("config.json")
p=read("../c2-gates/input-pins.json")[c["projection"]]
sh=p["shard_pin"]
assert sh["revision"]==c["revision"]
f=read("../c2-format/metrics.json")["results"]
o,i=p["shape"];n=o*i
assert p["dtype"]=="BF16" and i%256==0 and p["offsets"][1]-p["offsets"][0]==2*n
b=n//256
sizes={q:b*f[q]["block_size"] for q in c["candidates"]}
assert all(f[q]["values_per_block"]==256 for q in sizes)
delta=sizes["Q5_K"]-sizes["Q4_K"]
a=read("../c1b-directory/metrics.json")["directory"]["alignment"]
model=read("../c2-gates/model-config.json")["text_config"]
assert model["num_hidden_layers"]==64 and model["layer_types"][-1]=="full_attention"
measured=read("../c2-decision/metrics.json")["decisions"]["Q4_K to Q5_K"]
assert measured["eligible_for_later_sensitivity_measurement"]==c["projection"]
pub=read("../c2-gates/publisher.json");assert pub["sha"]==c["revision"]
shards=[v for v in pub["siblings"] if v["rfilename"].startswith("model-") and v["rfilename"].endswith(".safetensors")]
cache=read("../c2-sizing/windows.json")[c["projection"]]
cached=sum(w["weights"]*2 for w in cache)
full_shard_bytes=sum(v["size"] for v in shards)
m={"kind":"calculated planning quantities","tensor_key":p["tensor"],"pytorch_out_in":[o,i],"ggml_ne0_ne1":[i,o],"weights":n,"native_blocks":b,"native_bytes":sizes,"additional_bytes":delta,"additional_MiB":delta/2**20,"additional_bits_per_weight":delta*8/n,"same_32_byte_aligned_GGUF_delta":(math.ceil(sizes["Q5_K"]/a)-math.ceil(sizes["Q4_K"]/a))*a,"original_BF16_bytes":2*n,"C2_existing_original_bytes_for_this_tensor":cached,"original_bytes_outside_saved_windows":2*n-cached,"source_shard":p["shard"],"source_half_open_absolute_range":[p["origin"]+x for x in p["offsets"]],"full_official_shard_set_bytes":full_shard_bytes,"full_official_shard_set_GiB":full_shard_bytes/2**30,"reference_capture_selected_position_bytes":{"projection_input_BF16":2*i*c["batch_items"],"pre_attention_residual_BF16":2*o*c["batch_items"],"reference_logits_FP32":4*model["vocab_size"]*c["batch_items"]},"max_input_tokens_including_padding":c["batch_items"]*c["tokens_per_item_including_template_max"],"projection_formats_S5_only":list(sizes)}
Path("metrics.json").write_text(json.dumps(m,indent=2)+"\n")
inp=["config.json","size.py","../c2-gates/input-pins.json","../c2-format/metrics.json","../c1b-directory/metrics.json","../c2-gates/model-config.json","../c2-decision/metrics.json","../c2-gates/publisher.json","../c2-sizing/windows.json"]
Path("manifest.json").write_text(json.dumps({"run_id":"c3-sizing","card_id":"C3 planning","work_status":"DONE","research_outcome":"NOT_APPLICABLE","kind":"calculated","tier":"format-only","command":"python3 -I -B size.py","inputs_sha256":{x:sha(x) for x in inp},"cwd":"runs/c3-sizing","metrics":"metrics.json","precision":"integer byte accounting","start":start,"end":datetime.datetime.now(datetime.timezone.utc).isoformat(),"exit":0,"seed":None,"network_bytes":0,"model_executions":0,"weight_payload_bytes_read":0,"actual_experiment_cost":None},indent=2)+"\n")
print(json.dumps(m))
