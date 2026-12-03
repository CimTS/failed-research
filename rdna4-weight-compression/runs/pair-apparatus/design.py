"""Metadata-only study design and accounting."""
import hashlib,json,datetime
from pathlib import Path
here=Path(__file__).resolve().parent
runs=here.parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
role='blk.63.attn_output.weight'
pin=read(runs/'c2-gates/input-pins.json')[role]
R,C=pin['shape']
old=sorted({w['row'] for w in pin['windows']} | {w['row'] for w in read(runs/'w0-wavelet/sizing.json')['sample'] if w['role']==role})
ranked=sorted((i for i in range(R) if i not in old),key=lambda i:(hashlib.sha256(f'pair-v1|{role}|{i}'.encode('ascii')).digest(),i))
cal,ev=sorted(ranked[:128]),sorted(ranked[128:640])
T=C//512
starts=[512*(T//4),512*(3*T//4)]
assert C==512*T and len(set(starts))==2 and set(cal).isdisjoint(ev) and set(old).isdisjoint(cal+ev)
rowbytes={p:sum((176,176) if p=='U' else (144,210)) for p in 'US'}
def sizes(n,t):
    return {a+p:16+2*n+t*(2+(p=='S')+(1056 if a in 'BD' else 0)+n*rowbytes[p]) for a in 'ABCD' for p in 'US'}
plan=dict(host='study-host',ram_MiB=256,start_epoch=1796281245,seconds=1500,peak_MiB=16,retain_MiB=8,role=role,shape=[R,C],starts=starts,old_rows=old,cal=cal,eval=ev,
    cal_BF16_bytes=2*512*len(cal)*2,eval_BF16_bytes=2*512*len(ev)*2,total_weights=2*512*(len(cal)+len(ev)),row_bytes=rowbytes,
    expected_sample_sizes=sizes(len(ev),2),calculated_full_sizes=sizes(R,T),
    selection="Aligned quarter and three-quarter tile indices. Exclude all C2/W2 rows of this tensor. Rank remaining row IDs by SHA256 of ASCII pair-v1|role|decimal-row then ID. First 128 calibrate, next 512 evaluate, ascending within each split, same rows for both tiles.",
    design="Within each calibration tile rank all i<j by descending absolute uncentered FP64 column dot, ties increasing i,j. Accept an edge if both endpoints unused, store in acceptance order, first endpoint i. Sign + on nonnegative dot. A splits native halves. B first endpoints then signed second endpoints. C adjacent Haar; D Haar on the B pair endpoints. FP64 structured transforms; cast coefficients once to native FP32. Inverse after native decode, FP64 SSE vs original BF16. Each calibration orientation is evaluated in original coordinates; exact tie gives group 0 Q6. No importance matrix.",
    layout="One standalone file per arm. LE <4sBBHII> header (LP01, ASCII A-D, ASCII U/S, width 512, rows, tiles), then shared LE uint16 row IDs, then per tile LE uint16 column start, uint8 Q6 group only for S, learned map only for B/D (256 interleaved ordered endpoint pairs LE uint16 and 256 sign bits little bit order, 1 means negative), then fixed-stride row blocks in group order. No padding, trailer or separate offsets. Fixed extents enable random access. Full tensor sizing uses identical layout including explicit row IDs.",
    scoring="Control pool AU,AS,BU,BS,CU,CS. Each DU/DS must pass controls, cost <=1.015 times AU, pooled D <=0.90 times minimum pooled control D, and strictly beat A and B same policy on each tile. Both pass: choose DS only if D_DS <=0.90 D_DU. Primary statistic sums row SSE and reference energy before division. No holdout claim.")
save(here/'plan.json',plan)
for folder,script in [('pair-apparatus','fixtures.py'),('pair-cal','calibrate.py'),('pair-eval','evaluate.py')]:
    refs=['common.py','plan.json','design.py',script]
    if folder!='pair-apparatus':refs+=['freeze.json']
    inputs=['../pair-apparatus/'+k for k in refs]
    if folder=='pair-eval':inputs+=['../pair-cal/lock.json']
    cfg=dict(card_id='LP1',kind=folder,tier='format-only' if folder=='pair-apparatus' else '27B-weights-only',precision='BF16, FP64 transforms and SSE, FP32 native quantizer operands',deadline=datetime.datetime.fromtimestamp(plan['start_epoch']+1500,datetime.timezone.utc).isoformat(),argv=['python3','-IB','../pair-apparatus/'+script],inputs=inputs)
    save(runs/folder/'config.json',cfg)
print(starts,old,plan['total_weights'],plan['cal_BF16_bytes']+plan['eval_BF16_bytes'],plan['expected_sample_sizes'])
