"""Trace pinned CPU binary branches and account for compact numeric records; no encoder calls."""
import hashlib,json,os,re,struct,subprocess,time
from pathlib import Path
import resource
here=Path(__file__).resolve().parent
old=here.parents[2]/"rdna4_feasibility/runs"
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name, obj): (here/name).write_text(json.dumps(obj,indent=2)+"\n")
def system():
    mem=dict((k,int(v.split()[0])*1024) for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','MemTotal','SwapFree','SwapTotal'))
    swap={x.split()[0]:int(x.split()[1]) for x in Path('/proc/vmstat').read_text().splitlines() if x.startswith(('pswpin ','pswpout '))}
    return dict(epoch=time.time(),mem_bytes=mem,system_pages=swap)
before=system()
d=read(here/'freeze.json')
lib=Path(read(old/'c2-sizing/config.json')['local_library'])
assert sha(lib)==d['instrument']['provenance']['binary_sha256']
# The addresses refer only to this ELF identity. Extract selected actual instructions.
spans=[('NL bulk passes search argument 7 and NULL',0x84704,0x84732),
       ('NL row-ref differs, -1 and NULL',0x84806,0x8482a),
       ('NL shared helper null jump',0x68570,0x6857c),('NL null weights x*x',0x68d10,0x68d73),
       ('XS row ref forwards one row and NULL',0x853a0,0x853b0),
       ('XS propagates optional fifth argument',0x8494a,0x8497a),
       ('XS null jump',0x84a26,0x84a2f),('XS null weights x*x',0x85081,0x850e5),
       ('quantization init dispatch',0x2c780,0x2c7df),
       ('required imatrix enum predicate',0x2c840,0x2c852)]
asm={}
for note,a,b in spans:
    txt=subprocess.check_output(['objdump','-d','--no-show-raw-insn','-M','intel',f'--start-address={a}',f'--stop-address={b}',str(lib)],text=True)
    asm[note]=[ln.strip().split(' <')[0] for ln in txt.splitlines() if re.match(r'^\s*[0-9a-f]+:\s',ln)]
assert '0x0' in ' '.join(asm[spans[0][0]]) and '68d10' in ' '.join(asm[spans[2][0]])
assert '85081' in ' '.join(asm[spans[6][0]]) and all('mulps' in ' '.join(asm[spans[k][0]]) for k in (3,7))
hdr=old/'c2-provenance/ggml-quants.h'
wanted=[v[key] for v in d['instrument']['formats'].values() for key in ('encoder','decoder')]
sigs={sym:next(l.strip() for l in hdr.read_text().splitlines() if re.search(r'\b'+sym+r'\s*\(',l)) for sym in wanted}
pins={str(p.relative_to(old)):sha(p) for p in [hdr,old/'c2-provenance/ggml-prefix.h',old/'c2-provenance/ggml-common-prefix.h',old/'c2-provenance/LICENSE',old/'c2-format/native.py',old/'c2-format/check.py',old/'c2-format/metrics.json',old/'w1-apparatus/mathio.py',old/'pair-apparatus/runner.py',old/'pair-apparatus/launch.sh',old/'pair-apparatus/plan.json',old/'c2-gates/input-pins.json',old/'w0-wavelet/sizing.json',old/'c3-preflight/expected.json',old/'c3-staging/state.json']}
out=d['sizing']; n=out['input_weights'];arms=len(out['arms'])
costs=dict(arm_files=out['total_encoded_bytes'],compact_original_BF16=n*2,
           operand_group_min_max_energy=3*(n//32)*3*8,
           original_and_operand_coordinate_group_SSE=arms*(n//32)*2*8,
           protected_allowance_for_rows_controls_code_logs_and_summaries=3*(1<<20))
g=d['instrument']['formats']
assert all((1<<f['id'])&0x204b0000==0 and f['id'] not in (18,21) for f in g.values())
assert sum(costs.values())<16<<20
save('static-audit.json',dict(abi=sigs,binary_x86_64=asm,source_and_reuse_sha256=pins,
     retention_plan_bytes=costs,retention_plan_total=sum(costs.values()),pilot_fraction=1/256,
     sample_file_extent_check={k:struct.calcsize('<4sBBBBHHI')+2*(struct.calcsize('<6H')+512)+(0 if k.endswith('/N') else 8)+v['payload_bytes'] for k,v in out['arms'].items()}))
after=system()
use=resource.getrusage(resource.RUSAGE_SELF)
save('metadata-worker.json',dict(scope='static audit process only, child and orchestrator costs separate',before=before,after=after,
     cpu_seconds=use.ru_utime+use.ru_stime,peak_RSS_KiB=use.ru_maxrss,minor_faults=use.ru_minflt,major_faults=use.ru_majflt,
     proc_status=[l.strip() for l in Path('/proc/self/status').read_text().splitlines() if l.startswith(('VmSwap:','VmPeak:','Threads:'))]))
