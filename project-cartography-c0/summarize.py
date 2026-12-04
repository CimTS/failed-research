"""Produce figures, machine-readable summaries and independent numerical checks without model access."""
import csv
from pathlib import Path
from statistics import median
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sample import save,read,filehash
from geometry import cosine,haar,transform,COUNTS,ORDERS,METHODS
from run import pins
from decision import calc
roles=('attn_out','ffn_up','ffn_down')
labels=('Attention output','FFN expansion','FFN contraction')
names=['Identity','Input DCT','Output DCT','Flat DCT','2D DCT','2D Haar']
families=('native','axes','elements','noise','surface')
def main():
    sel=read('selection.json'); c=sel['candidate']
    assert sel['inputs']==pins() and sel['dev_sha256']==filehash('dev.json')
    ev=read('eval.json')['tiles']; dev=read('dev.json')['tiles']; tiles=dev+ev
    assert len(set(x['tile'] for x in tiles))==48 and len(set(x['source_sha256'] for x in tiles))==48
    assert {t['layer'] for t in dev}.isdisjoint(t['layer'] for t in ev)
    gate=read('gate.json')
    assert calc(ev,c)==gate['pooled']
    q={}; geo={}
    for phase,group in [('all',tiles),('dev',dev),('eval',ev)]:
        lower=[min(t['families']['native']['methods'][m]['oracle_D'][4] for m in METHODS) for t in group]
        chosen=[t['families']['native']['methods'][c]['oracle_D'][4] for t in group]
        baseline=[t['q4']['D'] for t in group]
        ratios=np.divide(lower,baseline)
        q[phase]=dict(median_q4=median(baseline),median_selected_oracle=median(chosen),median_best_oracle=median(lower),
                      best_ratio_range=[min(ratios),max(ratios)],median_best_ratio=median(ratios),
                      median_selected_ratio=median(np.divide(chosen,baseline)),any_transform_beats_q4=int((ratios<1).sum()))
    for r in ('all',*roles):
        group=ev if r=='all' else [t for t in ev if t['role']==r]
        geo[r]={}
        for f in families:
            gs=[t['families'][f]['geometry'] for t in group]
            record={k:median(g[k] for g in gs) for k in ('row_mean_energy','col_mean_energy','row_var_cv','col_var_cv','max_entry_energy','top_1pct_energy')}
            record['lag1']={k:median(g['lag'][k+'1']['pearson'] for g in gs) for k in ('h','v','diag','anti')}
            record['adjusted']={adj:{k:median(g['adjusted'][adj][k] for g in gs) for k in ('h','v','diag','anti')}
                                for adj in ('clipped','standardized')}
            record['svd_retained']={k:median(1-g['svd_D'][str(k)] for g in gs) for k in (1,4,16,64)}
            record['median_fixed_D']={m:median(t['families'][f]['methods'][m]['primary_D'] for t in group) for m in METHODS}
            geo[r][f]=record
    allchecks=[v for t in tiles for f in families for v in t['families'][f]['checks'].values()]
    noise=[t['families']['noise']['methods'][m]['primary_D'] for t in tiles for m in 'BCDEF']
    corrupt=[v['corrupt_relative_L2'] for v in allchecks if 'corrupt_relative_L2' in v]
    controls=dict(tested_transforms=len(allchecks),max_roundtrip_relative_L2=max(x['roundtrip_relative_L2'] for x in allchecks),
                  max_parseval_relative=max(x['parseval_relative'] for x in allchecks),
                  max_direct_D_discrepancy=max(x['direct_D_discrepancy'] for x in allchecks),
                  corrupted_tests=len(corrupt),corrupted_L2_range=[min(corrupt),max(corrupt)],
                  noise_D_range=[min(noise),max(noise)],surface_max_top3_D=max(t['families']['surface']['checks']['E']['top3_D'] for t in tiles),
                  surface_max_fixed_D=max(t['families']['surface']['methods']['E']['primary_D'] for t in tiles),
                  permutation_tests=sum(len(t['permutation_multisets_verified']) for t in tiles),
                  axis_spectrum_max_relative=max(t['axis_singular_max_error_relative_to_s1'] for t in tiles))
    # Direct analytic cosine reference and first-level Haar block-average reference.
    rng=np.random.default_rng(42)
    v=rng.normal(size=37); j=np.arange(37); k=j[:,None]
    mat=np.sqrt(2/37)*np.cos(np.pi*k*(j+.5)/37); mat[0]/=np.sqrt(2)
    ref=float(np.max(abs(cosine(v,0)-mat@v)))
    a=rng.normal(size=(256,256))
    coeff=haar(a,False)
    mask=np.zeros_like(a); mask[:128,:128]=coeff[:128,:128]
    avg=a.reshape(128,2,128,2).mean(axis=(1,3)).repeat(2,axis=0).repeat(2,axis=1)
    href=float(np.max(abs(avg-haar(mask,True))))
    assert max(ref,href)<1e-12
    save('summary.json',dict(q4=q,geometry=geo,controls=controls,independent_reference_max_abs_error=dict(dct=ref,haar_25pct=href)))
    with open('curves.csv','w') as fp:
        wr=csv.writer(fp); wr.writerow(('tile','family','method','count','fixed_D','oracle_D','fixed_SSE','oracle_SSE'))
        for t in tiles:
            for f,d in t['families'].items():
                for m,a in d['methods'].items():
                    for n,fixed,oracle in zip(COUNTS,a['D'],a['oracle_D']):
                        wr.writerow((t['tile'],f,m,n,fixed,oracle,fixed*d['geometry']['energy'],oracle*d['geometry']['energy']))
    with open('correlations.csv','w') as fp:
        wr=csv.writer(fp); wr.writerow(('tile','family','direction_lag','pearson','mean_abs_diff','mean_sq_diff'))
        for t in tiles:
            for f,d in t['families'].items():
                for k,v in d['geometry']['lag'].items():
                    wr.writerow((t['tile'],f,k,v['pearson'],v['mean_abs_diff'],v['mean_sq_diff']))
    fig,axs=plt.subplots(3,3,figsize=(9,8),layout='constrained')
    for i,r in enumerate(roles):
        t=next(t for t in ev if t['role']==r)
        im=np.asarray(Image.open(Path('maps')/(t['tile']+'.png')))
        for j,ax in enumerate(axs[i]):
            ax.imshow(im[:96,j*256:j*256+96],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if i==0: ax.set_title(['Native','Rows and columns shuffled','All values shuffled'][j],fontsize=11)
            if j==0: ax.set_ylabel(labels[i]+'\n±'+format(t['heatmap_abs_limit'],'.3f'))
    fig.suptitle('Signed BF16 weights · first evaluation tile per role\nLayer 27, quadrant 0 · same 96 × 96 crop and intensity scale within each row')
    fig.savefig('heatmaps.png',dpi=120); plt.close(fig)
    with np.load('eval-geometry.npz') as ar:
        fig,axs=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
        for ax,f in zip(axs,families):
            bins=np.mean([ar[t['tile']+'.'+f+'.spectral_bins'] for t in ev],axis=0)*256
            im=ax.imshow(bins,origin='lower',vmin=.90,vmax=1.10,cmap='coolwarm',extent=[0,256,0,256])
            ax.set_title({'native':'Native','axes':'Row/column shuffle','elements':'Full shuffle'}[f])
            ax.set_xlabel('Input frequency index')
        axs[0].set_ylabel('Output frequency index')
        fig.colorbar(im,ax=axs,label='Energy / uniform share',shrink=.75,extend='both')
        fig.suptitle('Mean normalized DCT energy · 24 evaluation tiles · 16 × 16 frequency bins')
        fig.savefig('spectra.png',dpi=130); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,typ in zip(axs,('D','oracle_D')):
        for m,label in zip(METHODS,names):
            vals=np.median([t['families']['native']['methods'][m][typ] for t in ev],axis=0)
            ax.plot(np.array(COUNTS)/655.36,vals,'o-',markersize=3,linewidth=1.1,label=label)
        ax.axvline(25,color='#777777',ls=':',lw=1)
        ax.set_xlabel('Coefficients retained (%)'); ax.set_ylim(-.025,1.025); ax.grid(alpha=.18)
    axs[0].set_title('Fixed masks'); axs[1].set_title('Largest-magnitude bound')
    axs[0].set_ylabel('Median normalized squared error')
    axs[0].legend(fontsize=8)
    axs[1].scatter([28.125],[q['eval']['median_q4']],marker='D',color='black',s=22)
    axs[1].annotate('Native Q4_K at equal payload',(28.125,q['eval']['median_q4']),xytext=(32,.075),arrowprops=dict(arrowstyle='-',lw=.7),fontsize=8)
    fig.suptitle('Reconstruction error on 24 held-out native tiles')
    fig.savefig('curves.png',dpi=130); plt.close(fig)
if __name__=='__main__':
    main()
