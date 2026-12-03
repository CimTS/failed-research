import json,struct,sys
from pathlib import Path
sys.path.insert(0,str(Path("../../scripts").resolve()))
from c1a_gguf import parse

def s(t):
    return struct.pack("<Q",len(t))+t
def tensor(name,width,kind,offset):
    return s(name)+struct.pack("<Iq iQ",1,width,kind,offset)

def case(custom, expected):
    align=64 if custom else 32
    kv=s(b"general.alignment")+struct.pack("<iI",4,align) if custom else b""
    end,base,second,absolute=expected
    raw=b"GGUF"+struct.pack("<Iqq",3,2,int(custom))+kv+tensor(b"a",17,0,0)+tensor(b"b",256,12,second)
    # Literal independent addresses fixed in config; contiguous first tensor has 17 float32 values.
    pattern=bytes(range(144))
    payload=raw.ljust(base,b"\0")+bytes(68)+bytes(second-68)+pattern
    def read(offset,n,floor):
        assert floor<=end
        return payload[offset:offset+n]
    answer=parse(read,len(payload),["b"])
    actual=[answer["directory_end"],answer["data_base"],answer["targets"]["b"]["offset"],answer["targets"]["b"]["absolute"]]
    passed=actual==expected and payload[absolute:absolute+144]==pattern and answer["targets"]["b"]["type"]==12
    return {"expected":expected,"observed":actual,"pass":passed}
cfg=json.loads(Path("config.json").read_text())
cases=[case(c,e) for c,e in zip([False,True],cfg["expected"],strict=True)]
Path("metrics.json").write_text(json.dumps({"cases":cases,"valid":all(c["pass"] for c in cases)},indent=2)+"\n")
assert all(c["pass"] for c in cases)
