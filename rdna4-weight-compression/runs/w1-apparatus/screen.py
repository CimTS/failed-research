import sys, json, hashlib, math, struct, shutil, time, resource
from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from mathio import *

runs=here.parent
read=lambda path:json.loads(path.read_text())
def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def digest(data):
    return hashlib.sha256(data).hexdigest()

def shuffle(role,j,t):
    prefix=f'W2|{role}|{j}|{t}|'
    return sorted(range(512),key=lambda i:(hashlib.sha256((prefix+str(i)).encode('ascii')).digest(),i))

def restored(v,order):
    out=[None]*512
    for i,k in enumerate(order):
        out[k]=v[i]
    return out

def sumsq(v):
    return math.fsum(x*x for x in v)
def sse(x,y):
    return math.fsum((a-b)**2 for a,b in zip(x,y,strict=True))
def stats(values):
    signed=sorted(values);absolute=sorted(map(abs,values));n=len(values)
    def quant(v):
        return [v[(n*q+99)//100-1] for q in (50,95,99)]
    energy=sumsq(values);rms=math.sqrt(energy/n)
    return dict(n=n,zeros=values.count(0),signed_p50_p95_p99=quant(signed),abs_p50_p95_p99=quant(absolute),
                minimum=signed[0],maximum=signed[-1],rms=rms,peak_over_rms=absolute[-1]/rms if rms else None,energy=energy)

def names(role_number,order):
    return {k:Path(f'r{role_number}-{order}.{k.lower()}') for k in FORMATS}

def process(row,words,ids,order,role_number):
    # The pilot retains its two-tile streams. Expansion starts from a byte-for-byte
    # copy of those payloads, then appends each remaining row exactly once.
    paths=names(role_number,order)
    starts={}
    for k,path in paths.items():
        if not path.exists():
            if pilot:
                path.write_bytes(HEADER.pack(k.encode(),2,512,1))
            else:
                shutil.copyfile(pilot_dir/path,path)
                with path.open('r+b') as h:
                    assert h.read(16)==HEADER.pack(k.encode(),2,512,1)
                    h.seek(0);h.write(HEADER.pack(k.encode(),8,512,1))
        starts[k]=path.stat().st_size
    for t,perm in enumerate(ids):
        wire=tile_encode([words[t*512+k] for k in perm])
        for k,blob in wire.items():
            with paths[k].open('ab') as h:h.write(blob)
    energy=[]
    band=defaultdict(list); errors=defaultdict(list); exponents=[]
    for t,perm in enumerate(ids):
        # All writers are closed. Decode bytes retrieved from the on-disk row extents.
        wire={}
        for k,path in paths.items():
            with path.open('rb') as h:
                assert h.read(16)==HEADER.pack(k.encode(),2 if pilot else 8,512,1)
                h.seek(starts[k]+FORMATS[k]*t)
                wire[k]=h.read(FORMATS[k])
        received,cf,e,q,eh,z=tile_decode(wire)
        native_words=words[t*512:t*512+512]
        assert restored(received,perm)==list(native_words)
        native=unpackbf(native_words)
        x=unpackbf(received)
        c=haar(x);finite(c)
        assert list(cf)==list(struct.unpack('<512f',fp32(c)))
        assert (e,q)==grid(x) and eh==e and z==lift(q)
        decoded_q=unlift(z);assert decoded_q==q
        local_grid=[math.ldexp(v,e) for v in q]
        local_lift=[math.ldexp(v,eh) for v in decoded_q]
        energy.append(sumsq(native));exponents.append(e)
        def err(v):return sse(native,restored(v,perm))
        exact=err(unhaar(c))
        assert math.sqrt(exact)<=1e-12*math.sqrt(energy[-1])
        assert abs(sumsq(c)-energy[-1])<=1e-12*energy[-1]
        errors['FP64_inverse'].append(exact)
        errors['FP32_inverse'].append(err(unhaar(cf)))
        errors['grid_conversion'].append(err(local_grid))
        errors['integer_coefficient_path_vs_grid'].append(sse(restored(local_grid,perm),restored(local_lift,perm)))
        errors['integer_total'].append(err(local_lift))
        for ix,label in enumerate(('low','detail')):
            sl=slice(256*ix,256*(ix+1))
            band['linear_'+label].extend(c[sl])
            band['integer_grid_units_'+label].extend(z[sl])
            mixed=c.copy();mixed[sl]=cf[sl]
            errors['only_FP32_'+label].append(err(unhaar(mixed)))
            # Replacing either exact packed integer band gives the identical grid.
            mixed_z=lift(q);mixed_z[sl]=z[sl]
            errors['only_integer_'+label+'_vs_grid'].append(sse(local_grid,[math.ldexp(v,e) for v in unlift(mixed_z)]))
    bands={k:stats(v) for k,v in band.items()}
    a=bands['linear_low']['energy'];b=bands['linear_detail']['energy']
    total_energy=math.fsum(energy)
    totals={k:math.fsum(v) for k,v in errors.items()}
    return dict(order=order,linear_low_fraction=a/(a+b) if a+b else None,
                exponent_per_tile=exponents,reference_energy=total_energy,bands=bands,
                original_coordinate_sse=totals,normalized={k:v/total_energy if total_energy else None for k,v in totals.items()})

def gate(rows):
    out={}
    for role in roles:
        subset=sorted([r for r in rows if r['role']==role],key=lambda r:r['stratum'])
        assert [r['stratum'] for r in subset]==[0,2,5,7]
        n=[r['native']['linear_low_fraction'] for r in subset]
        s=[r['shuffled']['linear_low_fraction'] for r in subset]
        valid=all(v is not None for v in n+s)
        mean=math.fsum(n)/4 if valid else None
        direction=1 if valid and mean>0.5 else -1 if valid and mean<0.5 else 0
        differences=[a-b if a is not None and b is not None else None for a,b in zip(n,s)]
        votes=sum(v is not None and direction*v>=0.05 for v in differences)
        out[role]=dict(native_f=n,shuffled_f=s,native_minus_shuffled=differences,
            mean_native=mean,mean_shuffled=math.fsum(s)/4 if valid else None,
            dominant='low' if direction==1 else 'detail' if direction==-1 else None,
            qualifying_rows=votes,passed=bool(valid and direction and abs(mean-.5)>=.05 and votes>=3))
    return out

began=time.monotonic()
pilot=Path.cwd().name=='w2-pilot'
pilot_dir=runs/'w2-pilot'
assert read(here/'metrics.json')['fixture_status']=='PASS'
for name,pin in read(here/'freeze.json')['sha256'].items():
    assert digest((runs/name).read_bytes())==pin,name
sizing=read(runs/'w0-wavelet/sizing.json')
roles=sorted({s['role'] for s in sizing['sample']})
if not pilot:
    old=read(pilot_dir/'metrics.json')
    assert old['expand'] and old['input_bytes']==6144
    assert all(digest((pilot_dir/file).read_bytes())==v['sha256'] for file,v in old['files'].items())
assert not list(Path.cwd().glob('*.bf16')) and not Path('started.json').exists()
save(Path('started.json'),dict(phase='pilot' if pilot else 'expansion',freeze_sha256=digest((here/'freeze.json').read_bytes())))
rows=[];input_bytes=0
for item in sizing['sample']:
    j=item['stratum'];role=item['role']
    if (j==0)!=pilot:continue
    blob=(runs/item['path']).read_bytes()
    assert digest(blob)==item['expected_sha256'] and len(blob)==item['bytes']==2048
    words=struct.unpack('<1024H',blob);input_bytes+=len(blob)
    r=dict(role=role,stratum=j,row=item['row'],column=item['column'],source_sha256=digest(blob))
    for order in ('native','shuffled'):
        ids=[list(range(512)) if order=='native' else shuffle(role,j,t) for t in range(2)]
        assert all(sorted(perm)==list(range(512)) for perm in ids)
        r[order]=process(item,words,ids,order,roles.index(role))
    rows.append(r)
files={};payload_by_order={}
for order in ('native','shuffled'):
    totals=defaultdict(int)
    for ri in range(3):
        for k,path in names(ri,order).items():
            raw=path.read_bytes()
            expected=16+(2 if pilot else 8)*FORMATS[k]
            assert len(raw)==path.stat().st_size==expected
            totals[k]+=len(raw)
            files[path.name]=dict(bytes=len(raw),sha256=digest(raw))
    if not pilot:
        assert list(totals.values())==list(sizing['W2_diagnostic_format_bytes'].values())
    payload_by_order[order]=dict(totals)
assert input_bytes==(6144 if pilot else 18432)
save(Path('rows.json'),rows)
seconds=time.monotonic()-began
usage=resource.getrusage(resource.RUSAGE_SELF)
summary=dict(work_status='DONE',phase='pilot' if pilot else 'expansion',input_bytes=input_bytes,
             rows_this_launch=len(rows),work_seconds=seconds,peak_RSS_KiB=usage.ru_maxrss,files=files,bytes_per_order=payload_by_order)
if pilot:
    grant=read(here/'grant.json')
    left=grant['start_epoch']+grant['minutes']*60-time.time()
    projected=5*seconds+30
    # Conservative estimate for complete new records, including copying pilot payload,
    # expansion rows and closure. Compare against the tighter retention limit.
    used=sum(max(p.stat().st_blocks*512,p.stat().st_size) for d in (here,pilot_dir,runs/'w2-screen') for p in d.iterdir() if p.is_file())
    projected_disk=used+sum(sizing['W2_diagnostic_format_bytes'].values())*2+5*Path('rows.json').stat().st_size+256*1024
    summary.update(projected_more_seconds=projected,remaining_grant_seconds=left,projected_retained_bytes=projected_disk,
        expand=bool(projected<left and projected_disk<2<<20 and usage.ru_maxrss*1024<128<<20))
else:
    all_rows=read(pilot_dir/'rows.json')+rows
    decisions=gate(all_rows);passed=sum(role['passed'] for role in decisions.values())
    summary.update(roles=decisions,passing_roles=passed,W3_proposal_eligible=passed>=2,
                   scientific_outcome='POSITIVE' if passed>=2 else 'NEGATIVE',total_rows=len(all_rows))
    summary['pooled_reconstruction']={}
    for order in ('native','shuffled'):
        energy=math.fsum(row[order]['reference_energy'] for row in all_rows)
        err={k:math.fsum(row[order]['original_coordinate_sse'][k] for row in all_rows) for k in all_rows[0][order]['original_coordinate_sse']}
        summary['pooled_reconstruction'][order]=dict(energy=energy,sse=err,normalized={k:v/energy if energy else None for k,v in err.items()})
save(Path('metrics.json'),summary)
print(json.dumps({k:v for k,v in summary.items() if k not in ('files','roles','pooled_reconstruction')}))
