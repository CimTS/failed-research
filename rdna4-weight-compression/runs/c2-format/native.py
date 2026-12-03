import ctypes as C
import hashlib,json,struct,sys,math
from pathlib import Path
FP=C.POINTER(C.c_float)
U8=C.POINTER(C.c_ubyte)
FORMATS={"Q4_K":(12,144),"Q5_K":(13,176),"Q6_K":(14,210)}
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def bf16(raw):
    assert len(raw)%2==0 and sys.byteorder=="little"
    fp32=b"".join(b"\0\0"+raw[i:i+2] for i in range(0,len(raw),2))
    return (C.c_float*(len(raw)//2)).from_buffer_copy(fp32)
class Params(C.Structure):
    _fields_=[("mem_size",C.c_size_t),("mem_buffer",C.c_void_p),("no_alloc",C.c_bool)]
class Native:
    def __init__(self):
        g=read("../c2-sizing/config.json"); p=read("../c2-provenance/metrics.json")
        assert sha(Path(g["local_library"]).read_bytes())==p["binary_sha256"]==g["library_sha256"]
        self.lib=lib=C.CDLL(g["local_library"])
        def bind(name,args,res):
            fun=getattr(lib,name);fun.argtypes=args;fun.restype=res;return fun
        for name,expected in [("ggml_version",p["embedded_version"]),("ggml_commit",p["embedded_commit"])]:
            assert bind(name,[],C.c_char_p)().decode()==expected
        self.free=bind("ggml_free",[C.c_void_p],None)
        self.ctx=bind("ggml_init",[Params],C.c_void_p)(Params(2<<20,None,True))
        assert self.ctx
        size=bind("ggml_type_size",[C.c_int],C.c_size_t)
        block=bind("ggml_blck_size",[C.c_int],C.c_int64)
        self.enc={};self.dec={}
        for q,(typ,n) in FORMATS.items():
            assert size(typ)==n and block(typ)==256
            suffix=q[0].lower()+q[1:]
            self.enc[q]=bind("quantize_row_"+suffix+"_ref",[FP,U8,C.c_int64],None)
            self.dec[q]=bind("dequantize_row_"+suffix,[U8,FP,C.c_int64],None)
    def encode(self,q,values):
        length=len(values);assert length and length%256==0
        n=length//256*FORMATS[q][1]
        out=(C.c_ubyte*(n+32))(*([165]*(n+32)))
        self.enc[q](values,C.cast(C.byref(out,16),U8),length)
        assert bytes(out[:16])+bytes(out[-16:])==b"\xa5"*32
        return bytes(out[16:-16])
    def decode(self,q,packed):
        width=FORMATS[q][1];assert len(packed)%width==0
        n=len(packed)//width*256
        data=(C.c_ubyte*len(packed)).from_buffer_copy(packed)
        out=(C.c_float*(n+8))(*([float("nan")]*(n+8)))
        self.dec[q](data,C.cast(C.byref(out,16),FP),n)
        assert all(math.isnan(i) for i in list(out[:4])+list(out[-4:])) and all(math.isfinite(i) for i in out[4:-4])
        return out[4:-4]
    def close(self): self.free(self.ctx)
def independent(q,b):
    if q=="Q6_K":
        d=struct.unpack_from("<e",b,208)[0]; scales=struct.unpack_from("<16b",b,192)
        vals=[]
        for i in range(256):
            part,l=divmod(i,128); g,k=divmod(l,32)
            nib=(b[part*64+(g%2)*32+k]>>(4*(g//2)))&15
            high=(b[128+part*32+k]>>(2*g))&3
            vals.append(d*scales[i//16]*(nib+16*high-32))
        return vals
    d,m=struct.unpack_from("<ee",b);s=b[4:16]
    vals=[]
    for i in range(256):
        g,k=divmod(i,32)
        scale=s[g]&63 if g<4 else (s[g+4]&15)+16*(s[g-4]>>6)
        mn=s[4+g]&63 if g<4 else (s[g+4]>>4)+16*(s[g]>>6)
        nib=(b[(48 if q=="Q5_K" else 16)+(g//2)*32+k]>>(4*(g%2)))&15
        if q=="Q5_K":nib+=16*((b[16+k]>>g)&1)
        vals.append(d*scale*nib-m*mn)
    return vals
