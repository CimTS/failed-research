"""HC01, as frozen in runs/s2c-gate/representation.json."""
import heapq
import random
import struct
from pathlib import Path

def train(blocks):
    counts=[1]*16
    for off in range(0,len(blocks),144):
        for byte in blocks[off+16:off+144]:
            counts[byte&15]+=1
            counts[byte>>4]+=1
    heap=[(n,s,(s,)) for s,n in enumerate(counts)]
    heapq.heapify(heap)
    widths=[0]*16
    while len(heap)>1:
        a,lo,x=heapq.heappop(heap)
        b,hi,y=heapq.heappop(heap)
        for sym in x+y: widths[sym]+=1
        heapq.heappush(heap,(a+b,min(lo,hi),x+y))
    return widths

def canonical(widths):
    assert len(widths)==16 and all(1<=w<=15 for w in widths)
    code=previous=0
    table={}
    for width,symbol in sorted((w,s) for s,w in enumerate(widths)):
        code<<=width-previous
        assert code<1<<width
        table[symbol]=(code,width)
        code+=1
        previous=width
    assert code==1<<previous
    return table

def encode(stock,widths,path):
    table=canonical(widths)
    offsets=[0]
    records=bytearray()
    padding=0
    for off in range(0,len(stock),144):
        records.extend(stock[off:off+16])
        bits=used=0
        for byte in stock[off+16:off+144]:
            for symbol in (byte&15,byte>>4):
                code,width=table[symbol]
                bits=(bits<<width)|code
                used+=width
                while used>=8:
                    used-=8
                    records.append(bits>>used)
                    bits&=(1<<used)-1
        if used:
            records.append(bits<<(8-used))
            padding+=8-used
        offsets.append(len(records))
    count=len(offsets)-1
    with path.open("xb") as f:
        f.write(struct.pack("<4sI",b"HC01",count))
        f.write(bytes(widths))
        f.write(struct.pack(f"<{count+1}I",*offsets))
        f.write(records)
    return padding

def read_stream(data,lookup):
    # Read only this block's indexed record. Codebook comes from the file on disk.
    value=length=0
    symbols=bytearray()
    for offset,byte in enumerate(data):
        for shift in range(7,-1,-1):
            value=(value<<1)|((byte>>shift)&1)
            length+=1
            symbol=lookup.get((value,length))
            if symbol is None:
                if length>=15: raise ValueError("invalid Huffman prefix")
                continue
            symbols.append(symbol)
            value=length=0
            if len(symbols)==256:
                if offset+1!=len(data) or byte&((1<<shift)-1):
                    raise ValueError("bad record extent or padding")
                return bytes(symbols[i]|(symbols[i+1]<<4) for i in range(0,256,2)),shift
    raise ValueError("incomplete code stream")

def measure(stock_path,coded_path,widths,seed):
    stock=stock_path.read_bytes()
    assert len(stock)>0 and len(stock)%144==0
    pad=encode(stock,widths,coded_path)
    raw=coded_path.read_bytes()
    magic,n=struct.unpack_from("<4sI",raw)
    assert magic==b"HC01" and n==len(stock)//144
    lookup={pair:sym for sym,pair in canonical(raw[8:24]).items()}
    offsets=struct.unpack_from(f"<{n+1}I",raw,24)
    start=24+4*(n+1)
    assert offsets[0]==0 and offsets[-1]==len(raw)-start
    indices=list(range(n))
    random.Random(seed).shuffle(indices)
    bits_padded=index_bytes=0
    negatives=[]
    def exact(expected,actual):
        return len(actual)==144 and expected==actual
    for i in indices:
        lo,hi=offsets[i:i+2]
        assert 16<hi-lo and hi<=len(raw)-start
        rec=raw[start+lo:start+hi]
        payload,extra=read_stream(rec[16:],lookup)
        reconstructed=rec[:16]+payload
        expected=stock[144*i:144*(i+1)]
        if not exact(expected,reconstructed): raise ValueError(f"incorrect reconstruction at block {i}")
        if i==indices[0]:
            for pos in (2,143):
                mutated=bytearray(reconstructed)
                mutated[pos]^=1
                accepted=exact(expected,mutated)
                negatives.append({"block":i,"offset":pos,"xor":1,"accepted":accepted})
                assert not accepted
        bits_padded+=extra
        index_bytes+=len(rec)-16
    stock_bytes=stock_path.stat().st_size
    coded_bytes=coded_path.stat().st_size
    assert pad==bits_padded and coded_bytes==8+16+4*(n+1)+16*n+index_bytes
    return {"blocks":n,"verified":n,"header_bytes":8,"table_bytes":16,"offset_bytes":4*(n+1),"metadata_bytes":16*n,
            "coded_index_bytes":index_bytes,"baseline_index_bytes":128*n,"zero_pad_bits_in_index_bytes":pad,
            "baseline_bytes":stock_bytes,"coded_bytes":coded_bytes,"total_saving":1-coded_bytes/stock_bytes,
            "index_saving":1-index_bytes/(128*n),"negative_controls":negatives}
