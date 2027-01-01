"""Figures of the paper.

    python analysis/attack_type_control.py     # first: writes the tables that this script reads
    python analysis/figures.py

Writes PDF (vector) and PNG files to results/figures/second_round/. Figures of the paper: see paper_tables_and_figures.py. Fig. 1 is an illustration without data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from attack_type_control import load_second
from gains import ROOT, TESTBEDS as NAME

OUT = ROOT / "results" / "figures" / "second_round"
ARMS = ["shared", "types", "exclusive"]
INK,GREY,BLUE,ORANGE,PURPLE='#191919','#555555','#257de0','#f47230','#7a5195'; TINT={BLUE:'#9dc5f1',ORANGE:'#fac0a2'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':GREY,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'mathtext.fontset':'custom','mathtext.it':'sans:italic','mathtext.rm':'sans','mathtext.cal':'sans'})


def save(f, n):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / f"{n}.pdf")
    f.savefig(OUT / f"{n}.png", dpi=600)
    plt.close(f)
    print("written:", OUT / n)


def gains(runs):
    """Gain per testbed, alpha, seed and arm in the main setting."""
    d = runs[(runs["role"] == "types") & (runs["k"] == 10) & (runs["test_set"] == "new")]
    g = d.groupby(["testbed", "alpha", "seed", "arm", "method"])["macro_f1"].mean().unstack("method")
    return (g["fedavg"] - g["local"]).unstack("arm")


def stored_parts():
    t = pd.read_csv(ROOT / "results" / "tables" / "second_round_parts.csv", dtype={"alpha": str})
    out = {}
    for _, r in t[t["alpha"] == "both"].iterrows():
        out[r["testbed"], r["stage"]] = {k: [r[c], r[c + "_ci95_low"], r[c + "_ci95_high"]] for k, c in (("type", "type_part"), ("rec", "recording_part"))}
    return out


def fig1():
    rng=np.random.default_rng(3); TY={1:0,2:0,3:0,4:1,5:1,6:2}; COL=[BLUE,ORANGE,PURPLE]; excl=[[1]*4+[2]*4,[3]*4+[4]*4,[5]*4+[6]*4]
    rows=sum(excl,[]); s=rng.permutation(rows).tolist(); shared=[sorted(s[i*8:i*8+8]) for i in range(3)]
    byt={t:rng.permutation([r for r in rows if TY[r]==t]).tolist() for t in range(3)}; typ=[]
    for c in excl: typ.append(sorted(byt[TY[r]].pop() for r in c))
    fig,ax=plt.subplots(figsize=(5.2,1.95)); ax.set(xlim=(0,520),ylim=(0,195)); ax.axis('off'); w=15.5; g=2.2
    for a,(name,sub,part) in enumerate((('Shared arm','rows dealt at random',shared),('Type-matched arm','rows dealt within each type',typ),('Exclusive arm','whole recordings',excl))):
        x0=48+a*160; ax.text(x0,184,name,weight='bold',va='center'); ax.text(x0,171,sub,va='center',color=GREY)
        for c,rs in enumerate(part):
            y0=122-c*45
            if a==0: ax.text(4,y0+w+g/2,f'Client {c+1}',va='center')
            for i,r in enumerate(rs):
                x=x0+(i%4)*(w+g)+(0); y=y0+(1-i//4)*(w+g); ax.add_patch(Rectangle((x,y),w,w,fc=COL[TY[r]],ec='none')); ax.text(x+w/2,y+w/2-.6,str(r),ha='center',va='center',color='white' if TY[r]!=1 else INK,weight='bold',fontsize=7.5)
            ax.text(x0+4*(w+g)+4,y0+w+g/2,f'{len({TY[r] for r in rs})} type'+('s' if len({TY[r] for r in rs})>1 else '')+f'\n{len(set(rs))} rec.',va='center',color=GREY,fontsize=7,linespacing=1.15)
    for i,t in enumerate(('Type A (recordings 1\u20133)','Type B (4, 5)','Type C (6)')):
        x=(48,208,330)[i]; ax.add_patch(Rectangle((x,4),9,9,fc=COL[i],ec='none')); ax.text(x+13,8.2,t,va='center')
    fig.subplots_adjust(0,0,1,1); save(fig,'Fig1_matched_client_partitions')
    for c in range(3): assert [TY[r] for r in sorted(excl[c])]==[TY[r] for r in typ[c]]


def fig2(G):
    fig,axes=plt.subplots(1,2,figsize=(5.2,2.0),sharey=True)
    for ax,(tb,n) in zip(axes,NAME.items()):
        for al,col,mk,lab in((.3,BLUE,'o',r'$\alpha$ = 0.3 (strong label skew)'),(5.,ORANGE,'s',r'$\alpha$ = 5 (mild label skew)')):
            p=G.loc[tb].loc[al][ARMS]; me=p.mean()
            ax.plot(range(3),p.T.values,color=TINT[col],lw=.7); ax.plot(range(3),me,color=col,lw=2,marker=mk,ms=6,mec='white',mew=.8,zorder=3,label=lab)
            for x,(dx,dy,ha) in enumerate(((-7,0,'right'),(0,-11 if al==5 else 17,'center'),(7,0,'left'))): ax.annotate(f'{me.iloc[x]:.3f}',(x,me.iloc[x]),xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',bbox=dict(fc='white',ec='none',pad=.6),zorder=4)
        ax.set_xticks(range(3),['Shared','Type-\nmatched','Exclusive']); ax.set(xlim=(-.55,2.55),ylim=(-.05,.54),yticks=[0,.1,.2,.3,.4]); ax.set_title(n,loc='left',fontweight='bold'); ax.grid(axis='y',color='#e3e3e3',lw=.6); ax.set_axisbelow(True)
    axes[0].set_ylabel('Federated gain (macro-F1)'); fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='upper center',ncol=2,borderaxespad=0); fig.subplots_adjust(left=.085,right=.995,bottom=.165,top=.82,wspace=.08); save(fig,'Fig2_federated_gain')


def fig3(A):
    rows=[('Main setting (10 clients)','main'),('Common input scaling','common scaling'),('5 clients','5 clients'),('20 clients','20 clients'),('Attack detection','two classes')]
    fig,axes=plt.subplots(1,2,figsize=(5.2,2.05),sharey=True)
    for ax,(tb,n) in zip(axes,NAME.items()):
        ax.axvspan(-.02,.02,color='#ececec',lw=0,zorder=0); ax.axvline(0,color=GREY,lw=.6,zorder=1)
        for i,(l,k) in enumerate(rows):
            r=A.get((n,k))
            if r is None: ax.text(.028,i,'not run',va='center',color=GREY,fontsize=7.5); continue
            for key,col,mk,sh in(('type',BLUE,'o',-.17),('rec',ORANGE,'s',.17)):
                m,lo,hi=r[key][:3]; ax.plot([lo,hi],[i+sh]*2,color=col,lw=1.4,zorder=2); ax.plot(m,i+sh,mk,color=col,ms=4,mec='white',mew=.3,zorder=3,label={'type':'Attack-type part','rec':'Recording part'}[key] if i==0 else None)
        ax.set_yticks(range(len(rows)),[l for l,_ in rows]); ax.set(ylim=(len(rows)-.45,-.55),xlim=(-.026,.15)); ax.set_xticks([0,.05,.1,.15],['0','0.05','0.10','0.15']); ax.tick_params(axis='y',length=0); ax.set_title(n,loc='left',fontweight='bold'); ax.grid(axis='x',color='#e3e3e3',lw=.6); ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='upper center',ncol=2,borderaxespad=0,handletextpad=.4); fig.supxlabel('Part of the change in federated gain (macro-F1)',fontsize=8,x=.62,y=.01,va='bottom'); fig.subplots_adjust(left=.265,right=.968,bottom=.19,top=.82,wspace=.1); save(fig,'Fig3_parts_by_setting')


if __name__ == "__main__":
    runs, *_ = load_second()
    fig1()
    fig2(gains(runs))
    fig3(stored_parts())
