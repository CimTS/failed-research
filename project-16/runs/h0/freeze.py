"""H0 metadata-only audit. Run under the read-only, offline namespace in commands.sh."""
import ctypes as C
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "rdna4_feasibility" / "runs"
def read(p):
    return json.loads(p.read_bytes())
def digest(data):
    return hashlib.sha256(data).hexdigest()
def save(name, data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def signs():
    sign = [1 if hashlib.sha256(f"Project16-v1|sign|{i}".encode("ascii")).digest()[0]&1 == 0
            else -1 for i in range(64)]
    packed = sum((s < 0) << i for i,s in enumerate(sign)).to_bytes(8, "little")
    return dict(values=sign,wire_hex=packed.hex(),sha256=digest(packed),
                generator="freeze.py:signs",generator_file_sha256=digest(Path(__file__).read_bytes()))

def inputs():
    expected = read(OLD/"c3-preflight/expected.json")
    state = read(OLD/"c3-staging/state.json")
    req = read(OLD/"c3-resume/checkpoint.json")["staging_request"]
    snap = Path(req["destination"])
    assert os.statvfs(snap).f_flag & os.ST_RDONLY and state["status"] == "DONE"
    assert expected["revision"] == req["revision"] == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    for name,spec in expected["assets"].items():
        st=(snap/name).stat()
        rec=state["verified"][name]
        assert (st.st_size,st.st_dev,st.st_ino,st.st_mtime_ns)==tuple(rec[k] for k in ("bytes","device","inode","mtime_ns"))
        assert spec["bytes"]==st.st_size and spec["publisher_identity"]==rec["identity_verified"] and not st.st_mode & 0o222
    meta={}
    for name in ["config.json","model.safetensors.index.json"]:
        data=(snap/name).read_bytes()
        spec=expected["assets"][name]
        identity=digest(data) if spec["kind"]=="LFS SHA256" else hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        assert identity==spec["publisher_identity"]
        meta[name]=json.loads(data)
    cfg=meta["config.json"]["text_config"]
    index=meta["model.safetensors.index.json"]["weight_map"]
    lp=read(OLD/"pair-apparatus/plan.json")
    role=lp["role"]
    old_c2={w["row"] for w in read(OLD/"c2-gates/input-pins.json")[role]["windows"]}
    old_w2={w["row"] for w in read(OLD/"w0-wavelet/sizing.json")["sample"] if w["role"]==role}
    excluded=old_c2|old_w2|set(lp["cal"]+lp["eval"])
    assert cfg["num_hidden_layers"]==64 and cfg["layer_types"][63]=="full_attention"
    specs=[(role,"model.language_model.layers.63.self_attn.o_proj.weight",63,cfg["num_attention_heads"]*cfg["head_dim"],excluded),
           ("blk.32.ffn_down.weight","model.language_model.layers.32.mlp.down_proj.weight",32,cfg["intermediate_size"],set())]
    records=[]
    for name,key,layer,channels,old in specs:
        shard=index[key]
        with (snap/shard).open("rb",buffering=0) as f:
            length=struct.unpack("<Q",f.read(8))[0]
            assert 0<length<16*1024*1024
            header=f.read(length)
            assert len(header)==length
        spec=json.loads(header)[key]
        nr,nc=spec["shape"];lo,hi=spec["data_offsets"];origin=8+length
        assert spec["dtype"]=="BF16" and [nr,nc]==[cfg["hidden_size"],channels] and hi-lo==2*nr*nc
        assert hi+origin<=state["verified"][shard]["bytes"]
        pool=[r for r in range(nr) if r not in old]
        rows=[pool[(2*j+1)*len(pool)//512] for j in range(256)]
        starts=[0,nc-512]
        assert len(set(rows))==256 and old.isdisjoint(rows) and starts[1]>=512 and starts[1]%512==0
        if name==role: assert all(x+512<=y or y+512<=x for x in starts for y in lp["starts"])
        records.append(dict(role=name,key=key,layer=layer,layer_type=cfg["layer_types"][layer],shape=[nr,nc],
                            dtype=spec["dtype"],layout="row-major [out,in], little-endian BF16",
                            shard=shard,shard_sha256=expected["assets"][shard]["publisher_identity"],
                            shard_bytes=expected["assets"][shard]["bytes"],header_json_bytes=length,
                            header_sha256=digest(header),data_origin=origin,tensor_relative_offsets=[lo,hi],
                            absolute_start=origin+lo,tile_starts=starts,excluded_row_count=len(old),
                            rows=rows,rows_u16le_sha256=digest(struct.pack("<256H",*rows))))
    return dict(repository=expected["repo"],revision=expected["revision"],architecture=meta["config.json"]["architectures"],
                text_model=cfg["model_type"],assets_verified_by_stat_and_prior_identity=len(expected["assets"]),
                readonly_namespace=True,weight_payload_bytes_read=0,records=records)

def instrument():
    rec=read(OLD/"c2-provenance/metrics.json")
    path=Path(read(OLD/"c2-sizing/config.json")["local_library"])
    blob=path.read_bytes()
    assert digest(blob)==rec["binary_sha256"] and rec["build_id"] in subprocess.check_output(["readelf","-n",path],text=True)
    lib=C.CDLL(str(path))
    def bind(name,return_type,*arguments):
        f=getattr(lib,name);f.restype=return_type;f.argtypes=list(arguments);return f
    assert bind("ggml_version",C.c_char_p)().decode()==rec["embedded_version"]
    assert bind("ggml_commit",C.c_char_p)().decode()==rec["embedded_commit"]
    get_size=bind("ggml_type_size",C.c_size_t,C.c_int)
    get_width=bind("ggml_blck_size",C.c_int64,C.c_int)
    requires=bind("ggml_quantize_requires_imatrix",C.c_bool,C.c_int)
    result={}
    codebook=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
    assert struct.pack("<16b",*codebook) in blob
    for name,i,w,b in [("Q4_0",2,32,18),("Q4_K",12,256,144),("IQ4_NL",20,32,18),("IQ4_XS",23,256,136),("Q5_K",13,256,176)]:
        suffix=name.lower() if name.startswith("IQ") else 'q'+name[1:]
        ref="quantize_row_"+suffix+"_ref";bulk="quantize_"+suffix;dec="dequantize_row_"+suffix
        assert all(getattr(lib,n) for n in [ref,dec,bulk])
        assert (get_width(i),get_size(i),requires(i))==(w,b,False)
        result[name]=dict(id=i,values=w,bytes=b,bpw=8*b/w,encoder=bulk if name.startswith("IQ") else ref,
                          decoder=dec,requires_external_imatrix=bool(requires(i)))
    return dict(provenance=rec,license_sha256=digest((OLD/"c2-provenance/LICENSE").read_bytes()),
                formats=result,iq_codebook=codebook,metadata_queries_only=True)

def sizing(inputs, instrument):
    num_tiles=sum(len(r["tile_starts"]) for r in inputs["records"])
    nrows=256
    count=num_tiles*nrows*512
    assert (count,count*2)==(524288,1048576)
    common=struct.calcsize("<4sBBBBHHI")+len(inputs["records"])*(struct.calcsize("<6H")+2*nrows)
    arms={}
    for name,fmt in instrument["formats"].items():
        payload=count//fmt["values"]*fmt["bytes"]
        for mode in (["N"] if name=="Q5_K" else ["N","H32","H64"]):
            overhead=common+(0 if mode=="N" else 8)
            arms[name+"/"+mode]=dict(blocks=count//fmt["values"],payload_bytes=payload,
                                     metadata_bytes=overhead,serialized_bytes=payload+overhead)
    return dict(input_weights=count,input_bytes=count*2,arms=arms,total_encoded_bytes=sum(a["serialized_bytes"] for a in arms.values()),
                pilot_rows_per_tile=1,pilot_original_bytes=num_tiles*512*2,
                max_group_diagnostic_records_per_arm=count//32,
                estimated_live_numeric_bytes=(count*2+4*256*512*8+2*(count//32)*16*8),
                proposed_worker_AS_bytes=512<<20,proposed_peak_disk_bytes=32<<20,proposed_retention_bytes=16<<20)

if __name__=="__main__":
    i=inputs();q=instrument();save("freeze.json",dict(inputs=i,signs=signs(),instrument=q,sizing=sizing(i,q)))
