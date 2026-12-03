"""Read a little-endian v3 directory. The input's read_exact never supplies implicit zeroes."""
import math
import struct

WIDTH={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def parse(read_exact, file_size, targets):
    cursor=0
    floor=0  # exclusive lower bound on directory end, for safe remote read-ahead
    def take(n):
        nonlocal cursor
        if n<0 or cursor+n>file_size:
            raise ValueError("field outside file")
        data=read_exact(cursor,n,max(floor,cursor+n))
        if len(data)!=n:
            raise ValueError("incomplete field")
        cursor+=n
        return data
    def number(fmt):
        return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))[0]
    def string():
        return take(number("Q"))
    def identifier():
        raw=string()
        if not raw or b"\0" in raw:
            raise ValueError("empty or NUL identifier")
        return raw.decode("utf-8")
    if take(4)!=b"GGUF" or number("I")!=3:
        raise ValueError("expected little-endian GGUF v3")
    tensors,kvs=number("q"),number("q")
    if tensors<1 or kvs<0:
        raise ValueError("invalid counts")
    # Even a zero-dimension entry consumes a string length, rank, type and offset.
    floor=cursor+24*tensors+12*kvs
    if floor>file_size:
        raise ValueError("impossible counts")
    alignment=32
    keys=set()
    for idx in range(kvs):
        key=identifier()
        if key in keys:
            raise ValueError("duplicate key")
        keys.add(key)
        kind=number("i")
        if key=="general.alignment":
            if kind!=4:
                raise ValueError("invalid alignment type")
            alignment=number("I")
            if not alignment or alignment&(alignment-1):
                raise ValueError("invalid alignment")
        else:
            count=1
            if kind==9:
                kind,count=number("i"),number("Q")
            if kind==8:
                for left in range(count,0,-1):
                    floor=cursor+8*left+24*tensors+12*(kvs-idx-1)
                    string()
            elif kind in WIDTH:
                take(count*WIDTH[kind])
            else:
                raise ValueError("unknown metadata type")
        floor=cursor+24*tensors+12*(kvs-idx-1)
    entries={}
    last=-1
    for idx in range(tensors):
        name=identifier()
        rank=number("I")
        if rank>4 or name in entries:
            raise ValueError("tensor name or rank invalid")
        shape=[number("q") for _ in range(rank)]
        typ,offset=number("i"),number("Q")
        if any(n<=0 for n in shape) or offset%alignment or offset<=last or (idx==0 and offset!=0):
            raise ValueError("unsupported empty, overlapping or misaligned directory entry")
        entries[name]={"shape":shape,"type":typ,"offset":offset}
        last=offset
        floor=cursor+24*(tensors-idx-1)
    base=((cursor+alignment-1)//alignment)*alignment
    if base+last>=file_size:
        raise ValueError("data start outside file")
    found={}
    ordered=list(entries)
    for name in (targets(entries) if callable(targets) else targets):
        item=entries[name]
        shape=item["shape"]
        if item["type"]!=12 or not shape or shape[0]%256:
            raise ValueError("target is not native whole-row Q4_K: "+name)
        blocks=math.prod(shape)//256
        size=144*blocks
        index=ordered.index(name)
        end=file_size if index+1==tensors else base+entries[ordered[index+1]]["offset"]
        begin=base+item["offset"]
        if begin+size>end or (index+1<tensors and ((size+alignment-1)//alignment)*alignment!=end-begin):
            raise ValueError("target extent inconsistent")
        found[name]={**item,"blocks":blocks,"absolute":begin,"bytes":size}
    return {"directory_end":cursor,"data_base":base,"alignment":alignment,"tensor_count":tensors,"kv_count":kvs,"targets":found}
