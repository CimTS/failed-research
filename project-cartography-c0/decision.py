"""Predeclared evaluation aggregations. No checkpoint access."""
from sample import save,read
from statistics import median
import csv
def calc(tiles,cand):
    def med(f,m):
        return median(t['families'][f]['methods'][m]['primary_D'] for t in tiles)
    native=med('native',cand)
    refs={m:med('native',m) for m in 'BCD'}
    strongest=min(refs,key=refs.get)
    vs={'one_d':refs[strongest],'axes':med('axes',cand),'elements':med('elements',cand)}
    return dict(n=len(tiles),native_D=native,best_1d=strongest,reference_D=vs,
                gain={k:1-native/d for k,d in vs.items()},absolute_D_reduction={k:d-native for k,d in vs.items()})
def main():
    c=read('selection.json')['candidate']
    dev=read('dev.json')['tiles']; ev=read('eval.json')['tiles']
    pooled=calc(ev,c); roles={}; qualified=[]
    for r in sorted({t['role'] for t in ev}):
        group=[t for t in ev if t['role']==r]
        strata={i:calc([t for t in group if t['layer']==i],c) for i in sorted({t['layer'] for t in group})}
        role=calc(group,c)
        ok=min(role['gain'].values())>=.10 and all(min(layer['gain'].values())>0 for layer in strata.values())
        roles[r]=dict(summary=role,layers=strata,qualifies=ok)
        if ok: qualified.append(r)
    save('gate.json',dict(candidate=c,pooled=pooled,roles=roles,qualified_roles=qualified,
                          passed=min(pooled['gain'].values())>=.10 and len(qualified)>=2))
    rows=[]
    for t in dev+ev:
        m=t['families']['native']['methods']
        one=calc([t],c)
        row=dict(tile=t['tile'],phase='dev' if t in dev else 'eval',candidate=c,**{x:m[x]['primary_D'] for x in 'ABCDEF'},
                 candidate_SSE=m[c]['primary_SSE'],native_energy=t['families']['native']['geometry']['energy'],
                 **{'gain_'+k:v for k,v in one['gain'].items()},axes_D=one['reference_D']['axes'],elements_D=one['reference_D']['elements'],
                 best_1d=one['best_1d'],native_q4_D=t['q4']['D'],native_q4_SSE=t['q4']['SSE'],
                 **{'oracle18432_'+x:m[x]['oracle_D'][4] for x in 'ABCDEF'},
                 best_oracle_to_q4=min(m[x]['oracle_D'][4] for x in 'ABCDEF')/t['q4']['D'])
        rows.append(row)
    with open('per-tile.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
if __name__=='__main__':
    main()
