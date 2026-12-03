"""One level, adjacent column pairs. Stored band order is lows, odd tail, details."""
import math
import struct

K = 1/math.sqrt(2)
FORMATS = {'BF16':1024, 'HF32':2048, 'GRID':1026, 'LIFT':1058}
HEADER = struct.Struct('<4sIII')
def haar(x):
    low = [(a+b)*K for a,b in zip(x[::2],x[1::2])]
    return low + (x[-1:] if len(x)%2 else []) + [(a-b)*K for a,b in zip(x[::2],x[1::2])]

def unhaar(c):
    mid=(len(c)+1)//2
    out=[]
    for l,h in zip(c[:mid],c[mid:]):
        out.extend(((l+h)*K,(l-h)*K))
    return out + ([c[mid-1]] if len(c)%2 else [])

def checked(v, lo, hi):
    if not lo <= v <= hi:
        raise OverflowError((v,lo,hi))
    return v

def i32(x):
    return checked(x,-(1<<31),(1<<31)-1)

def lift(x):
    for a in x:
        checked(a,-32768,32767)
    d=[i32(b-a) for a,b in zip(x[::2],x[1::2])]
    low=[i32(a + h//2) for a,h in zip(x[::2],d)]
    return low + (x[-1:] if len(x)%2 else []) + d

def unlift(c):
    mid=(len(c)+1)//2
    out=[]
    for l,h in zip(c[:mid],c[mid:]):
        a=i32(l-h//2)
        out.extend((a,i32(a+h)))
    return out + ([c[mid-1]] if len(c)%2 else [])

def unpackbf(words):
    return list(struct.unpack('<%df'%len(words),struct.pack('<%dI'%len(words),*(v<<16 for v in words))))

def finite(values):
    if not all(map(math.isfinite,values)):
        raise ValueError('nonfinite input or decoded coefficients')

def fp32(values):
    finite(values)
    # struct packing rejects overflow. Refuse all out-of-range values, including
    # the short rounding interval immediately above the largest finite FP32.
    if any(abs(v)>float.fromhex('0x1.fffffep127') for v in values):
        raise OverflowError('coefficient outside finite FP32 range')
    return struct.pack('<%df'%len(values),*values)

def grid(x):
    finite(x)
    peak=max(map(abs,x))
    if peak:
        e=math.frexp(peak)[1]-15
        if peak>math.ldexp(32767.,e):
            e+=1
    else:
        e=0
    return checked(e,-32768,32767),[checked(round(math.ldexp(v,-e)),-32767,32767) for v in x]

def sign17_pack(details):
    acc=0
    for v in reversed(details):
        checked(v,-65535,65535)
        acc=(acc<<17)|(v&0x1ffff)
    return acc.to_bytes((len(details)*17+7)//8,'little')

def tile_encode(words):
    x=unpackbf(words)
    assert len(x)==512
    finite(x)
    c=haar(x)
    e,q=grid(x)
    z=lift(q)
    payload={'BF16':struct.pack('<512H',*words), 'HF32':fp32(c),
             'GRID':struct.pack('<h512h',e,*q),
             'LIFT':struct.pack('<h256h',e,*z[:256])+sign17_pack(z[256:])}
    assert {key:len(v) for key,v in payload.items()}==FORMATS
    return payload

def tile_decode(payload):
    if {k:len(v) for k,v in payload.items()}!=FORMATS:
        raise ValueError('bad tile extent')
    words=struct.unpack('<512H',payload['BF16'])
    c=list(struct.unpack('<512f',payload['HF32']))
    finite(c)
    e,*q=struct.unpack('<h512h',payload['GRID'])
    eh,*z=struct.unpack_from('<h256h',payload['LIFT'])
    acc=int.from_bytes(payload['LIFT'][514:],'little')
    for _ in range(256):
        v=acc&0x1ffff
        z.append(checked(v-0x20000 if v&0x10000 else v,-65535,65535))
        acc>>=17
    assert not acc
    return words,c,e,q,eh,z
