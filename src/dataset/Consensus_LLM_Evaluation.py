#!/usr/bin/env python3
"""English-German code-switch annotation evaluation: 3 humans vs a fixed T4 LLM file.

Process: independent T4 input -> strict unanimous human consensus -> compare -> stats/figures.
Reproducibility: input Hien.xlsx Tuan.xlsx Trinh.xlsx and t4_llm_labels.csv.
No model API is called; this script evaluates a previously generated T4 file.
This program reads XLSX via standard OOXML (zipfile/xml), never modifies source workbooks.
Requires: numpy, matplotlib; scipy optional. artifact_tool optional for output workbook.

Example:
python Consensus_LLM_Evaluation.py --hien Hien.xlsx --tuan Tuan.xlsx --trinh Trinh.xlsx --t4 t4_llm_labels.csv --out results
"""
from __future__ import annotations
import argparse, collections, csv, json, math, re, zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIELDS=['Alignment','Meaning','Naturalness','Same info need']
RATERS=['Hien','Tuan','Trinh']
CATS={'Alignment':['No','Yes','Uncertain'],'Meaning':['No','Yes','Uncertain'],
      'Naturalness':['1','2','3','Uncertain'],'Same info need':['No','Yes','Uncertain']}
PALETTE={'navy':'#193C47','blue':'#5D8398','clay':'#B88165','pale':'#CBDCE3',
         'gray':'#8E999E','black':'#29343A','grid':'#E6E9EA','white':'#FFFFFF'}


def read_xlsx_rows(path,sheet_name,min_row,ncols):
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
        'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
        'p':'http://schemas.openxmlformats.org/package/2006/relationships'}
    with zipfile.ZipFile(path) as z:
        wb=ET.fromstring(z.read('xl/workbook.xml'))
        sheet=next((x for x in wb.findall('.//m:sheet',ns) if x.get('name')==sheet_name),None)
        if sheet is None: raise ValueError(f'{path}: missing sheet {sheet_name}')
        rid=sheet.get('{'+ns['r']+'}id')
        rel=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target=next(x.get('Target') for x in rel.findall('p:Relationship',ns) if x.get('Id')==rid).lstrip('/')
        if not target.startswith('xl/'):target='xl/'+target
        root=ET.fromstring(z.read(target))
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns):
                strings.append(''.join(x.text or '' for x in si.findall('.//m:t',ns)))
        output=[]
        for row in root.findall('.//m:sheetData/m:row',ns):
            if int(row.get('r','0'))<min_row:continue
            data=[None]*ncols
            for cell in row.findall('m:c',ns):
                mt=re.match('[A-Z]+',cell.get('r',''))
                if not mt: continue
                idx=0
                for ch in mt.group():idx=idx*26+ord(ch)-64
                idx-=1
                if idx>=ncols:continue
                typ=cell.get('t')
                if typ=='inlineStr':
                    node=cell.find('m:is',ns)
                    val=''.join(x.text or '' for x in node.findall('.//m:t',ns)) if node is not None else ''
                else:
                    vv=cell.find('m:v',ns)
                    if vv is None or vv.text is None: continue
                    val=strings[int(vv.text)] if typ=='s' else vv.text
                data[idx]=val
            output.append(data)
    return output


def norm(v,f):
    s=str(v if v is not None else '').strip()
    if f=='Naturalness' and s in ('1.0','2.0','3.0'):s=s[:1]
    if f!='Naturalness' and s.lower() in ('yes','no','uncertain'):s=s.capitalize()
    if s not in CATS[f]:raise ValueError(f'Invalid label {f}={v!r}')
    return s


def load_human(path,name):
    lab=read_xlsx_rows(path,'Labeling',6,14)
    meta={str(x[0]):x for x in read_xlsx_rows(path,'Metadata',2,18) if x[0]}
    d={}
    for row in lab:
        if not row[0]:continue
        cid=str(row[0])
        if cid in d:raise ValueError(f'{name}: duplicate candidate {cid}')
        d[cid]={'candidate_id':cid,'phase':str(row[1]),'original_query':str(row[2] or ''),
            'parallel_query':str(row[3] or ''),'source_span':str(row[4] or ''),
            'target_span':str(row[5] or ''),'cs_query':str(row[6] or ''),
            'labels':{f:norm(row[i],f) for f,i in [('Alignment',7),('Meaning',8),('Naturalness',9),('Same info need',10)]},
            'span_type':str(meta.get(cid,[None]*6)[5] or ''),'meta':meta.get(cid,[])}
    return d


def load_t4(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        data=list(csv.DictReader(f))
    d={}
    for r in data:
        cid=r['candidate_id']
        if cid in d:raise ValueError(f'T4 duplicate candidate {cid}')
        d[cid]={**r,'labels':{f:norm(r[f],f) for f in FIELDS}}
    return d


def csv_write(path, rows, cols=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if cols is None:cols=list(rows[0]) if rows else []
    if not cols:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def kk(a,b,cats,weighted=False):
    a=np.asarray(a);b=np.asarray(b);n=len(a);K=len(cats)
    if n==0:return np.nan
    W=np.asarray([[(i-j)**2/(K-1)**2 if weighted and K>1 else int(i!=j)
                   for j in range(K)] for i in range(K)],dtype=float)
    pa=np.array([np.mean(a==c) for c in cats]);pb=np.array([np.mean(b==c) for c in cats])
    observed=sum(W[i,j]*np.mean((a==ca)&(b==cb)) for i,ca in enumerate(cats) for j,cb in enumerate(cats))
    expected=float(np.sum(W*np.outer(pa,pb)))
    return float(1-observed/expected) if expected>1e-12 else np.nan


def fleiss(arr,cats):
    a=np.asarray(arr);n,k=a.shape
    counts=np.asarray([(a==c).sum(axis=1) for c in cats],float).T
    oi=(counts*(counts-1)).sum(axis=1)/(k*(k-1))
    freq=counts.sum(axis=0)/(n*k)
    exp=float(np.sum(freq**2))
    return float((np.mean(oi)-exp)/(1-exp)) if exp<1-1e-12 else np.nan


def kripp(arr,cats,ordinal=False):
    a=np.asarray(arr);n,k=a.shape
    freq=np.array([(a==c).sum() for c in cats],float)
    W=np.zeros((len(cats),len(cats)))
    for i in range(len(cats)):
        for j in range(len(cats)):
            if i!=j:
                W[i,j]=(freq[min(i,j):max(i,j)+1].sum() - .5*(freq[i]+freq[j]))**2 if ordinal else 1.
    idx=np.asarray([[cats.index(str(x)) for x in row] for row in a],int)
    Do=sum(W[idx[:,i],idx[:,j]].sum() for i in range(k) for j in range(k) if i!=j)/(n*k*(k-1))
    N=freq.sum();De=np.sum(W*np.outer(freq,freq))/(N*(N-1))
    return float(1-Do/De) if De>1e-12 else np.nan


def wilson(success,total,z=1.9599639845):
    if total<=0:return (np.nan,np.nan)
    p=success/total;z2=z*z;den=1+z2/total
    mid=(p+z2/(2*total))/den
    margin=z*math.sqrt((p*(1-p)+z2/(4*total))/total)/den
    return (mid-margin,mid+margin)


def macro_f1(gold,pred,cats):
    # Average over reference (gold) classes only. Any other prediction is an error.
    vals=[]
    for c in cats:
        tp=sum(g==c and a==c for g,a in zip(gold,pred))
        fp=sum(g!=c and a==c for g,a in zip(gold,pred))
        fn=sum(g==c and a!=c for g,a in zip(gold,pred))
        vals.append((2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0)
    return float(np.mean(vals)) if vals else np.nan


def compare(g,p,field,subset):
    n=len(g)
    labels=[x for x in CATS[field] if x in set(g)]
    acc=sum(a==b for a,b in zip(g,p))/n
    lo,hi=wilson(int(round(acc*n)),n)
    # Cohen's kappa on union of gold and prediction labels.
    kappa=kk(g,p,[c for c in CATS[field] if c in (set(g)|set(p))])
    return {'subset':subset,'criterion':field,'n':n,'accuracy':acc,
        'accuracy_ci_low':lo,'accuracy_ci_high':hi,'macro_f1_gold_classes':macro_f1(g,p,labels),
        'cohen_kappa':kappa,'gold_categories':','.join(labels),
        't4_uncertain_count':sum(v=='Uncertain' for v in p)}


def accepted(lab):
    return lab['Alignment']=='Yes' and lab['Meaning']=='Yes' and lab['Same info need']=='Yes' and lab['Naturalness'] in ('2','3')


def style_fig(ax):
    ax.set_facecolor('white')
    for spine in ('top','right'):ax.spines[spine].set_visible(False)
    for spine in ('left','bottom'):ax.spines[spine].set_color('#B6C0C4')
    ax.tick_params(colors=PALETTE['black'],length=3,width=.65)
    ax.yaxis.grid(True,color=PALETTE['grid'],linewidth=.75)
    ax.set_axisbelow(True)


def annotate(ax,bars,fmt=lambda x:f'{x:.2f}',dy=.02):
    for b in bars:
        y=b.get_height();ax.text(b.get_x()+b.get_width()/2,y+dy,fmt(y),ha='center',va='bottom',fontsize=8,color=PALETTE['black'])


def figures(out, ids,human,t4,cons,hum_summary,comp,group_rows):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,
        'axes.labelsize':9,'figure.facecolor':'white','savefig.facecolor':'white',
        'axes.edgecolor':'#A7B4BB','text.color':PALETTE['black'],'axes.labelcolor':PALETTE['black']})
    def save(fig,name):
        fig.savefig(out/name,dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    # fig 01: dataset split
    fig,ax=plt.subplots(figsize=(7.4,3.5));style_fig(ax)
    vals=[len(cons),len(ids)-len(cons)]
    bars=ax.bar(['Strict consensus','Needs adjudication'],vals,color=[PALETTE['navy'],PALETTE['clay']],width=.48)
    ax.set_ylabel('Number of candidates');ax.set_title('(a) Consensus subset coverage',pad=14)
    ax.set_ylim(0,max(vals)*1.20)
    annotate(ax,bars,lambda x:f'{int(x)} ({100*x/len(ids):.1f}%)',dy=9)
    save(fig,'fig_01_gold_subset_coverage.png')
    # fig 02 two-panel
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,3.8),gridspec_kw={'wspace':.34})
    hmap={r['criterion']:r for r in hum_summary}; labels=['Alignment','Meaning','Naturalness','Same need']
    pct=[hmap[f]['exact_agreement']*100 for f in FIELDS]
    kap=[hmap[f]['fleiss_kappa'] for f in FIELDS]
    style_fig(a);style_fig(b)
    bb=a.bar(range(4),pct,color=PALETTE['navy'],width=.58)
    a.set_xticks(range(4),labels,rotation=18,ha='right');a.set_ylim(0,108);a.set_ylabel('Unanimous agreement (%)');a.set_title('(a) Exact agreement',pad=13)
    annotate(a,bb,lambda x:f'{x:.1f}%',dy=1.5)
    cc=b.bar(range(4),kap,color=PALETTE['blue'],width=.58)
    b.set_xticks(range(4),labels,rotation=18,ha='right');b.set_ylim(0,.75);b.set_ylabel("Fleiss' κ");b.set_title('(b) Chance-adjusted agreement',pad=13)
    annotate(b,cc,dy=.018)
    save(fig,'fig_02_human_interannotator_agreement.png')
    # fig03 pairwise heatmap (4 criteria x 3 pairs)
    pairs=[('Hien','Tuan'),('Hien','Trinh'),('Tuan','Trinh')]
    v=np.asarray([[kk([human[p[0]][cid]['labels'][f] for cid in ids],
                     [human[p[1]][cid]['labels'][f] for cid in ids],CATS[f]) for p in pairs] for f in FIELDS])
    fig,ax=plt.subplots(figsize=(7,4.2))
    cmap=LinearSegmentedColormap.from_list('minimal_blues',['#F6F8F9','#BED3DE','#5686A5','#173843'])
    im=ax.imshow(v,cmap=cmap,vmin=0,vmax=.85,aspect='auto')
    ax.set_yticks(range(4),['Alignment','Meaning','Naturalness','Same info need'])
    ax.set_xticks(range(3),['Hiền–Tuấn','Hiền–Trinh','Tuấn–Trinh'])
    ax.tick_params(length=0)
    for i in range(4):
        for j in range(3):ax.text(j,i,f'{v[i,j]:.2f}',ha='center',va='center',fontsize=10,color='white' if v[i,j]>.53 else PALETTE['navy'])
    ax.set_title('Pairwise Cohen’s κ among human annotators',pad=14)
    fig.colorbar(im,ax=ax,fraction=.033,pad=.028,label='Cohen’s κ')
    save(fig,'fig_03_pairwise_kappa_heatmap.png')
    # fig04 T4 accuracy and f1 strict
    strict={r['criterion']:r for r in comp if r['subset']=='strict_consensus_all_4'}
    xx=np.arange(4);fig,ax=plt.subplots(figsize=(9,4.0));style_fig(ax)
    bars1=ax.bar(xx-.18,[strict[f]['accuracy'] for f in FIELDS],.35,color=PALETTE['navy'],label='Accuracy')
    bars2=ax.bar(xx+.18,[strict[f]['macro_f1_gold_classes'] for f in FIELDS],.35,color=PALETTE['clay'],label='Macro-F1')
    ax.set_xticks(xx,labels);ax.set_ylim(0,1.14);ax.set_ylabel('Score');ax.set_title('T4 vs strict consensus subset (n=112)',pad=13)
    annotate(ax,bars1,dy=.012);annotate(ax,bars2,dy=.012)
    ax.legend(frameon=False,ncol=2,loc='upper center')
    save(fig,'fig_04_t4_vs_gold_metrics.png')
    # fig05 Confusion matrices 2x2
    fig,axs=plt.subplots(2,2,figsize=(9,7),gridspec_kw={'hspace':.5,'wspace':.3})
    for k,f in enumerate(FIELDS):
        ax=axs.flat[k];cats=['1','2','3'] if f=='Naturalness' else ['No','Yes','Uncertain']
        mat=np.array([[sum(human['Hien'][cid]['labels'][f]==g and t4[cid]['labels'][f]==p for cid in cons)
                         for p in cats] for g in cats],int)
        im=ax.imshow(mat,cmap=cmap,vmin=0,vmax=max(mat.max(),1))
        ax.set_xticks(range(len(cats)),cats);ax.set_yticks(range(len(cats)),cats)
        ax.set_xlabel('T4 prediction');ax.set_ylabel('Gold consensus');ax.set_title('('+'abcd'[k]+') '+f,pad=9)
        for i in range(len(cats)):
            for j in range(len(cats)):
                n=mat[i,j];ax.text(j,i,str(n),ha='center',va='center',color='white' if n>mat.max()*.53 else PALETTE['navy'])
        ax.tick_params(length=0)
    save(fig,'fig_05_t4_vs_gold_confusion.png')
    # fig06 Naturalness distributions all500
    fig,ax=plt.subplots(figsize=(8.6,4.0));style_fig(ax)
    x=np.arange(3);W=.18
    colors=[PALETTE['navy'],PALETTE['blue'],PALETTE['clay'],PALETTE['gray']]
    for j,who in enumerate(RATERS+['T4_LLM']):
        data=[(human[who][cid]['labels']['Naturalness'] if who!='T4_LLM' else t4[cid]['labels']['Naturalness']) for cid in ids]
        counts=[sum(v==str(i) for v in data) for i in (1,2,3)]
        ax.bar(x+(j-1.5)*W,counts,W,color=colors[j],label=who)
    ax.set_xticks(x,['1 – Unnatural','2 – Awkward','3 – Acceptable'])
    ax.set_title('Naturalness scale usage: humans and T4 (n=500)',pad=13)
    ax.set_ylabel('Number of candidates');ax.legend(ncol=4,frameon=False,loc='upper center')
    save(fig,'fig_06_naturalness_scale_usage.png')
    # fig07 acceptance confusion
    fig,ax=plt.subplots(figsize=(5.4,4.3))
    flags_g=[accepted(human['Hien'][cid]['labels']) for cid in cons]
    flags_a=[accepted(t4[cid]['labels']) for cid in cons]
    mm=np.array([[sum(g==q and p==r for g,p in zip(flags_g,flags_a)) for r in (False,True)] for q in (False,True)])
    ax.imshow(mm,cmap=cmap,vmin=0,vmax=max(mm.max(),1))
    ax.set_xticks([0,1],['Reject','Accept']);ax.set_yticks([0,1],['Reject','Accept'])
    ax.set_xlabel('T4 decision');ax.set_ylabel('Gold consensus decision')
    ax.set_title('Candidate acceptance vs consensus',pad=12)
    ax.tick_params(length=0)
    for i in range(2):
        for j in range(2):ax.text(j,i,str(mm[i,j]),ha='center',va='center',color='white' if mm[i,j]>mm.max()*.52 else PALETTE['navy'],fontsize=12)
    save(fig,'fig_07_acceptance_confusion.png')
    # fig08 disagreement by span type
    group=sorted([r for r in group_rows if r['count']>=10],key=lambda x:x['disagreement_rate'],reverse=True)
    fig,ax=plt.subplots(figsize=(8,4.2));style_fig(ax)
    bars=ax.barh([r['span_type'] for r in group],[100*r['disagreement_rate'] for r in group],color=PALETTE['blue'],height=.57)
    ax.invert_yaxis();ax.set_xlim(0,115);ax.set_xlabel('Any human disagreement (%)')
    ax.set_title('Disagreement frequency by switch span type',pad=13)
    for b,r in zip(bars,group):ax.text(b.get_width()+1.5,b.get_y()+b.get_height()/2,f"{b.get_width():.1f}%  (n={r['count']})",va='center',fontsize=8)
    save(fig,'fig_08_disagreement_by_span_type.png')
    # fig09 exact coverage per criterion
    n=len(ids)
    ratios=[sum(all(human[who][cid]['labels'][f]==human[RATERS[0]][cid]['labels'][f] for who in RATERS) for cid in ids)/n*100 for f in FIELDS]
    fig,ax=plt.subplots(figsize=(8.4,3.8));style_fig(ax)
    b=ax.bar(range(4),ratios,color=PALETTE['navy'],width=.57)
    ax.set_xticks(range(4),labels);ax.set_ylim(0,110);ax.set_ylabel('Consensus coverage (%)')
    ax.set_title('Per-criterion human consensus coverage',pad=14);annotate(ax,b,lambda x:f'{x:.1f}%',dy=1.5)
    save(fig,'fig_09_criterion_consensus_coverage.png')


def main():
    p=argparse.ArgumentParser();p.add_argument('--hien',required=True);p.add_argument('--tuan',required=True)
    p.add_argument('--trinh',required=True);p.add_argument('--t4',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();out=Path(a.out);data=out/'01_Data';tab=out/'02_Tables';fig=out/'03_Figures';report=out/'04_Reports'
    for d in (data,tab,fig,report):d.mkdir(parents=True,exist_ok=True)
    human={who:load_human(getattr(a,who.lower()),who) for who in RATERS}
    t4=load_t4(a.t4)
    ids=list(human['Hien']);base=set(ids)
    assert all(set(human[who])==base for who in RATERS) and set(t4)==base, 'Candidate ID mismatch'
    for cid in ids:
        for who in RATERS:
            x=human[who][cid];ref=human['Hien'][cid]
            for k in ('original_query','parallel_query','source_span','target_span','cs_query'):
                if x[k]!=ref[k]:raise ValueError(f'{cid}: {who} content mismatch {k}')
        if t4[cid]['cs_query']!=human['Hien'][cid]['cs_query']:raise ValueError(f'{cid}: T4 query mismatch')
    cons=[cid for cid in ids if all(len({human[who][cid]['labels'][f] for who in RATERS})==1 for f in FIELDS)]
    field_cons={f:[cid for cid in ids if len({human[who][cid]['labels'][f] for who in RATERS})==1] for f in FIELDS}
    comparison=[];strict_rows=[];review=[];per_field=[]
    all_t4=[]
    cols=['candidate_id','phase','span_type','original_query','parallel_query','source_span','target_span','cs_query']
    for cid in ids:
        x=human['Hien'][cid];l={k:x[k] for k in cols};l['strict_consensus']=cid in cons
        l['human_accept_all_3']=all(accepted(human[who][cid]['labels']) for who in RATERS)
        l['T4_accept']=accepted(t4[cid]['labels'])
        for f in FIELDS:
            for who in RATERS:l[f'{who}_{f}']=human[who][cid]['labels'][f]
            l[f'T4_{f}']=t4[cid]['labels'][f]
            l[f'consensus_{f}']=x['labels'][f] if cid in field_cons[f] else ''
            l[f'T4_matches_consensus_{f}']=int(t4[cid]['labels'][f]==x['labels'][f]) if cid in field_cons[f] else ''
        comparison.append(l)
        if cid in cons:
            z={k:l[k] for k in cols}
            for f in FIELDS:
                z[f]=x['labels'][f];z[f'T4_{f}']=t4[cid]['labels'][f]
            z['consensus_decision']='Accept' if accepted(x['labels']) else 'Reject'
            z['T4_decision']='Accept' if accepted(t4[cid]['labels']) else 'Reject'
            z['T4_matches_all_4']=all(x['labels'][f]==t4[cid]['labels'][f] for f in FIELDS)
            strict_rows.append(z)
        else:
            z={k:l[k] for k in cols}
            z['disagreed_criteria']='; '.join(f for f in FIELDS if cid not in field_cons[f])
            review.append(z)
    gold_cols=cols+FIELDS+['consensus_decision']
    gold_only=[{k:r[k] for k in gold_cols} for r in strict_rows]
    csv_write(data/'gold_subset_consensus.csv',gold_only,gold_cols)
    csv_write(data/'gold_valid_subset.csv',[r for r in gold_only if r['consensus_decision']=='Accept'],gold_cols)
    csv_write(data/'gold_t4_comparison_strict.csv',strict_rows)
    csv_write(data/'annotation_comparison_all_500.csv',comparison)
    csv_write(data/'adjudication_queue.csv',review)
    csv_write(data/'t4_error_cases.csv',[r for r in strict_rows if not r['T4_matches_all_4']],list(strict_rows[0]))
    # copy t4 file unchanged for standalone evaluation package
    import shutil
    if Path(a.t4).resolve()!=(data/'t4_llm_labels.csv').resolve():shutil.copy2(a.t4,data/'t4_llm_labels.csv')
    human_summary=[];paired=[];group=[]
    rng=np.random.default_rng(2026)
    for f in FIELDS:
        arr=np.asarray([[human[who][cid]['labels'][f] for who in RATERS] for cid in ids],object)
        ex=int(sum(len(set(row))==1 for row in arr))
        score=fleiss(arr,CATS[f])
        ci=[]
        for _ in range(350):
            boot=arr[rng.integers(0,len(arr),len(arr))];val=fleiss(boot,CATS[f])
            if np.isfinite(val):ci.append(val)
        lo,hi=np.percentile(ci,[2.5,97.5]) if ci else (np.nan,np.nan)
        human_summary.append({'criterion':f,'n':len(ids),'unanimous_n':ex,
            'exact_agreement':ex/len(ids),'fleiss_kappa':score,
            'fleiss_ci_low':lo,'fleiss_ci_high':hi,'kripp_alpha_nominal':kripp(arr,CATS[f]),
            'kripp_alpha_ordinal':kripp(arr[:,:],['1','2','3'],True) if f=='Naturalness' and not np.any(arr=='Uncertain') else ''})
        for i in range(3):
            for j in range(i+1,3):
                who1,who2=RATERS[i],RATERS[j]
                va=arr[:,i];vb=arr[:,j]
                pairs={"criterion":f,'annotator_1':who1,'annotator_2':who2,
                    'exact_agreement':float(np.mean(va==vb)),
                    'cohen_kappa':kk(va,vb,CATS[f])}
                if f=='Naturalness':
                    mask=(va!='Uncertain')&(vb!='Uncertain')
                    pairs['weighted_kappa']=kk(va[mask],vb[mask],['1','2','3'],True)
                paired.append(pairs)
    cs=[]
    for subset,reference in [('strict_consensus_all_4', {f:cons for f in FIELDS}),
                             ('criterion_specific_consensus',field_cons)]:
        for f in FIELDS:
            gids=reference[f]
            g=[human['Hien'][cid]['labels'][f] for cid in gids]
            t=[t4[cid]['labels'][f] for cid in gids]
            cs.append(compare(g,t,f,subset))
    groups=collections.defaultdict(list)
    for cid in ids:groups[human['Hien'][cid]['span_type']].append(cid)
    for k,cids in groups.items():
        disagree=sum(cid not in cons for cid in cids)
        group.append({'span_type':k,'count':len(cids),'any_disagreement':disagree,'disagreement_rate':disagree/len(cids)})
    dist=[]
    for f in FIELDS:
        for who in RATERS+['T4']:
            labels=[human[who][cid]['labels'][f] if who!='T4' else t4[cid]['labels'][f] for cid in ids]
            for category in CATS[f]:
                dist.append({'criterion':f,'annotator':who,'label':category,'count':sum(x==category for x in labels)})
    confusion=[]
    for f in FIELDS:
        gids=cons
        for g in CATS[f]:
            for t in CATS[f]:
                confusion.append({'criterion':f,'gold':g,'T4':t,
                    'count':sum(human['Hien'][cid]['labels'][f]==g and t4[cid]['labels'][f]==t for cid in gids)})
    for filename,records in [
        ('human_agreement.csv',human_summary),('human_pairwise_kappa.csv',paired),
        ('t4_vs_gold_metrics.csv',cs),('gold_t4_confusion.csv',confusion),
        ('label_distributions.csv',dist),('human_disagreement_by_span_type.csv',group)]:csv_write(tab/filename,records)
    # Focused tests: human acceptance tendencies and T4 acceptance bias on consensus.
    human_matrix=np.asarray([[int(accepted(human[who][cid]['labels'])) for who in RATERS] for cid in ids],int)
    k=3;colsum=human_matrix.sum(axis=0);total=int(human_matrix.sum());rowsum=human_matrix.sum(axis=1)
    q_numer=(k-1)*(k*float(np.sum(colsum**2))-total**2)
    q_denom=k*total-float(np.sum(rowsum**2))
    cochran_q=q_numer/q_denom if q_denom else float('nan')
    cochran_p=math.exp(-cochran_q/2) if np.isfinite(cochran_q) else float('nan')  # chi² df=2
    gold_flags=[accepted(human['Hien'][cid]['labels']) for cid in cons]
    pred_flags=[accepted(t4[cid]['labels']) for cid in cons]
    b=sum(g and not t for g,t in zip(gold_flags,pred_flags))
    c=sum(not g and t for g,t in zip(gold_flags,pred_flags))
    m=b+c
    mcnemar_p=min(1., 2*sum(math.comb(m,j) for j in range(min(b,c)+1))/2**m) if m else 1.
    tests=[{'test':'Cochran_Q','dataset':'human_all_500','statistic':cochran_q,'p_value':cochran_p,
            'df':2,'notes':'Tests difference in binary acceptance rates across three human raters; not correctness'},
           {'test':'McNemar_exact','dataset':'T4_vs_strict_consensus_112','statistic':m,
            'p_value':mcnemar_p,'df':'','notes':f'Gold accept/T4 reject={b}; gold reject/T4 accept={c}; tests asymmetric binary decisions'}]
    csv_write(tab/'hypothesis_tests.csv',tests)
    figures(fig,ids,human,t4,cons,human_summary,cs,group)
    n_all=len(ids);n_gold=len(cons);n_valid=sum(accepted(human['Hien'][cid]['labels']) for cid in cons)
    gold_a=[accepted(human['Hien'][cid]['labels']) for cid in cons]
    t4_a=[accepted(t4[cid]['labels']) for cid in cons]
    acc_dec=sum(x==y for x,y in zip(gold_a,t4_a))/n_gold
    acc_all4=sum(r['T4_matches_all_4'] for r in strict_rows)/n_gold
    stats={'n_total':n_all,'n_strict_consensus':n_gold,'n_strict_consensus_accepted':n_valid,
        'n_needs_adjudication':n_all-n_gold,'t4_all_4_exact_fraction':acc_all4,
        't4_acceptance_accuracy':acc_dec,'per_criterion_consensus_counts':{k:len(v) for k,v in field_cons.items()},
        'T4_provenance':'GPT-6 ChatGPT judgment in conversation; same candidate text, human labels not seen per item during annotation',
        'important_limits':['Strict consensus is not adjudicated expert gold',
            'Naturalness=3 absent from strict consensus because one annotator never assigned label 3',
            'Consensus selection makes accuracy conditional and may overestimate generalization',
            'Uncertain AI prediction is counted as incorrect against a resolved consensus']}
    (out/'analysis_metadata.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    md=['# Agreement Analysis — Human Consensus vs T4 (LLM)',
        '',f'**Input:** {n_all} câu chuyển mã, 3 annotator (Hiền, Tuấn, Trinh) và một bộ T4 (GPT-6).',
        '', '## 1. Thiết kế đánh giá',
        '',f'- **Strict consensus subset:** {n_gold}/{n_all} ứng viên trùng cả bốn nhãn (Alignment, Meaning, Naturalness, Same information need).',
        f'- **Accept trong strict consensus:** {n_valid}; Reject: {n_gold-n_valid}.',
        f'- **Còn cần adjudication:** {n_all-n_gold} ứng viên; không thay thế bằng majority vote.',
        '- T4 gán độc lập từ các cột truy vấn/cụm, không dựa trên nhãn theo từng dòng của ba annotator.',
        '- So sánh chính trên strict consensus (n=112); so sánh bổ sung trên tập đồng thuận riêng từng tiêu chí.',
        '- Nhãn Uncertain của T4 tính là dự đoán sai khi gold đã có nhãn xác định.',
        '', '## 2. Độ đồng thuận giữa ba người (toàn bộ 500 câu)',
        '', '| Tiêu chí | Exact agreement | Fleiss κ | 95% CI bootstrap | Krippendorff α nominal |',
        '|---|---:|---:|---|---:|']
    for r in human_summary:
        md.append(f"| {r['criterion']} | {r['exact_agreement']:.1%} | {r['fleiss_kappa']:.3f} | [{r['fleiss_ci_low']:.3f}, {r['fleiss_ci_high']:.3f}] | {r['kripp_alpha_nominal']:.3f} |")
    md+=['','Naturalness là tiêu chí khó thống nhất nhất. Fleiss κ và α nominal xem nhãn là phân loại; thêm α ordinal để xét mức độ thứ bậc (xem CSV).',
        '', '## 3. T4 so với consensus',
        '', '| Tập đánh giá | Tiêu chí | n | Accuracy | Wilson 95% CI | Macro-F1 | Cohen κ |',
        '|---|---|---:|---:|---|---:|---:|']
    for r in cs:
        md.append(f"| {r['subset']} | {r['criterion']} | {r['n']} | {r['accuracy']:.3f} | [{r['accuracy_ci_low']:.3f}, {r['accuracy_ci_high']:.3f}] | {r['macro_f1_gold_classes']:.3f} | {r['cohen_kappa']:.3f} |")
    md +=['',f'- T4 khớp cả 4 nhãn với consensus: **{acc_all4:.1%}** ({round(acc_all4*n_gold)}/{n_gold}).',
        f'- T4 khớp quyết định Accept/Reject: **{acc_dec:.1%}** ({round(acc_dec*n_gold)}/{n_gold}).',
        f'- Cochran Q (human acceptance): **{cochran_q:.2f}**, p={cochran_p:.3g}; mô tả khác biệt xu hướng chấp nhận, không kết luận ai đúng.',
        f'- McNemar exact (T4 vs strict consensus accept/reject): gold accept/T4 reject = {b}; chiều ngược lại = {c}, p={mcnemar_p:.3g}. Chỉ diễn giải trong subset dễ đồng thuận.',
        '', '**Quy ước Macro-F1:** trung bình trên các lớp xuất hiện trong gold; nếu T4 dự đoán Uncertain khi gold không có lớp đó, dự đoán vẫn bị tính sai. Không đánh giá được lớp Naturalness=3 trong strict consensus.',
        '', '## 4. Diễn giải và giới hạn',
        '', '- Dữ liệu là mẫu có chủ đích, không phải mẫu xác suất từ toàn bộ kho 15.386 ứng viên.',
        '- Strict consensus chủ yếu chứa các câu dễ đồng thuận; **độ chính xác T4 trên tập này không phản ánh trực tiếp độ chính xác trên toàn bộ 500 hoặc kho 15.386**.',
        '- Việc ba người đồng thuận không tự chứng minh đúng nghĩa, đặc biệt với tên riêng, từ chức năng, và những cấu trúc trộn ngôn ngữ.',
        '- Không có Naturalness=3 trong strict consensus; nên dùng nhãn sau adjudication trên mẫu phân tầng đầy đủ 1–3 trước khi kết luận độ tin cậy của T4.',
        '- T4 là một lần gán nhãn trong cuộc hội thoại ChatGPT, không phải batch API lặp nhiều lần; không có khả năng đánh giá độ ổn định qua nhiều lần sinh.',
        '- Không lấy các nhãn T4 thay thế bất đồng giữa ba người để tạo gold.',
        '', '## 5. Các biểu đồ',
        '', '1. `fig_01_gold_subset_coverage.png` — số mẫu strict consensus và chờ chốt.',
        '2. `fig_02_human_interannotator_agreement.png` — agreement và Fleiss κ.',
        '3. `fig_03_pairwise_kappa_heatmap.png` — Cohen κ giữa từng cặp người.',
        '4. `fig_04_t4_vs_gold_metrics.png` — accuracy và Macro-F1 T4 trên strict consensus.',
        '5. `fig_05_t4_vs_gold_confusion.png` — confusion matrices theo tiêu chí.',
        '6. `fig_06_naturalness_scale_usage.png` — phân phối thang Naturalness.',
        '7. `fig_07_acceptance_confusion.png` — so sánh quyết định chấp nhận.',
        '8. `fig_08_disagreement_by_span_type.png` — bất đồng theo loại cụm.',
        '9. `fig_09_criterion_consensus_coverage.png` — độ phủ của đồng thuận từng tiêu chí.',
        '', '## 6. Quy trình tiếp theo',
        '', '1. Dùng `gold_subset_consensus.csv` như **consensus reference** tạm thời, không phải gold đã adjudicate.',
        '2. Rà soát ngẫu nhiên mẫu đồng thuận, đặc biệt các case T4 bất đồng trong `t4_error_cases.csv`.',
        '3. Nhóm chuyên môn chốt nhãn cho 388 ứng viên còn lại; ưu tiên các trường hợp dùng thang Naturalness khác nhau.',
        '4. Sau khi chốt, lập gold adjudicated đầy đủ và đánh giá lại T4 trên mẫu holdout có đủ nhãn và nhóm ngôn ngữ.',
        '5. Chỉ sau khi xác minh mới xét dùng LLM để gán tiếp kho ứng viên (silver, không phải gold).',
        '']
    (report/'agreement_analysis.md').write_text('\n'.join(md),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
