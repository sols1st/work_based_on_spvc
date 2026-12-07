"""Draw the main evidence panels from the archived five-group recount."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recount',type=Path);p.add_argument('image',type=Path)
    a=p.parse_args(); d=json.loads(a.recount.read_text())
    a.image.parent.mkdir(parents=True,exist_ok=True)
    fg='#173f79'; other='#a95730'; gray='#748196'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axs=plt.subplots(2,2,figsize=(11.6,7.5),layout='constrained')
    ax=axs[0,0]; raw=d['aebs']['clean']; f=d['front/summary.json']['arms']
    vals=[raw['spvc']['mae_cm'],f['generated_gray']['conditions']['clean']['mae_cm'],f['camera_gray']['conditions']['clean']['mae_cm'],raw['ours']['mae_cm']]
    bars=ax.bar(range(4),vals,color=[other,gray,gray,fg]); ax.bar_label(bars,fmt='%.2f',padding=4)
    ax.set_xticks(range(4),['SPVC\nfull','Generated\ngray*','Camera\ngray*','RGB\nDINO']);ax.set_ylim(0,160);ax.set_ylabel('Distance MAE (cm; lower is better)');ax.set_title('A   AEBS: clean camera holdout',loc='left',fontweight='bold');ax.text(.03,.97,'* same grayscale network,\n   different training images',transform=ax.transAxes,fontsize=8,va='top')
    ax=axs[0,1]; packs=[d['fresh_aebs'][m] for m in ['spvc','ours']]; bars=ax.bar(['SPVC','RGB DINO'],[100*k['q'] for k in packs],color=[other,fg]);ax.set_ylim(0,365);ax.bar_label(bars,labels=[f"{100*k['q']:.2f} cm\n{k['covered']/k['n_test']:.2%} covered" for k in packs],padding=5);ax.set_ylabel('Trajectory error half-width (cm)');ax.set_title('B   AEBS: same 95% CP target',loc='left',fontweight='bold')
    ax=axs[1,0]; fine=d['refined/summary.json']['steps']; coarse=d['reach_native']['ours_prefix_s4']['steps']; marks=[r['horizon'] for r in fine]; xx=np.arange(len(marks))
    ax.plot(xx,[r['certified'] for r in coarse],'o--',color=gray,label='One box per step');ax.plot(xx,[r['certified'] for r in fine],'s-',color=other,label='Split into four then merge');ax.plot(xx,[2000]*len(xx),'D-',color=fg,label='Local invariant cells');ax.set_ylim(-75,2200);ax.set_xticks(xx,marks);ax.set_xlabel('Checked horizon (steps; displayed categories)');ax.set_ylabel('Certified initial points / 2,000');ax.set_title('C   Lane: same actor and error support',loc='left',fontweight='bold');ax.legend(loc='center right',fontsize=8,frameon=False)
    ax=axs[1,1]; metrics=d['cross/summary.json']; actors=['initial_ppo','spvc','robust']; x=np.arange(len(actors)); width=.35
    for i,(key,label,c) in enumerate([('spvc','SPVC gray reader',other),('ours','RGB DINO reader',fg)]):
        bars=ax.bar(x+(i-.5)*width,[metrics[f'{key}__{actor}']['outcomes']['success'] for actor in actors],width,label=label,color=c)
        ax.bar_label(bars,padding=3,fontsize=8)
    ax.set_ylim(0,2540);ax.set_xticks(x,['Initial PPO','SPVC refined','Our robust']);ax.set_ylabel('Safe successes / 2,000');ax.set_title('D   AEBS: crossover with frozen policies',loc='left',fontweight='bold');ax.legend(loc='upper center',ncols=2,fontsize=8,frameon=False)
    fig.savefig(a.image,dpi=165,bbox_inches='tight',facecolor='white')


if __name__=='__main__':main()
