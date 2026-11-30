"""Publication-style figures for the paired single-seed journal pilot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def aebs(root, output):
    data = read(root/'aebs_shared/summary.json')
    fig, axes = plt.subplots(1,3,figsize=(11,3.35),layout='constrained')
    series = [('ours_shared_terminal','DINO + shared parking','#166f71','o'),
              ('cnn_shared_terminal','RGB CNN + shared parking','#6174b0','D'),
              ('spvc_shared_terminal','SPVC + shared parking','#b64e3b','s'),
              ('ours','DINO frozen','#166f71','x'),('spvc','SPVC frozen','#b64e3b','+')]
    for key,label,color,marker in series:
        folder = root/('aebs_cnn_pair' if key=='cnn_shared_terminal' else 'aebs_shared')
        trace = folder/f'{key}_test.npz'
        if key=='cnn_shared_terminal' and not trace.exists():
            continue
        with np.load(trace) as row:
            settled = row['outcomes']=='settled'
            errors = abs(row['terminal_states'][:,0]-5.5)
        tolerance = np.array([2.,4.,5.,7.5,10.,20.,30.,50.])
        rates = [100*np.mean(settled & (errors<=t/100)) for t in tolerance]
        axes[0].plot(tolerance,rates,label=label,color=color,marker=marker,
                    linestyle='-' if 'terminal' in key else '--',alpha=.85)
    axes[0].set(xlabel='Final parking tolerance (cm)',ylabel='Safe settled success (%)',ylim=(-4,104))
    axes[0].legend(fontsize=7,loc='center right')
    axes[0].grid(alpha=.2)
    for ax,key,title in zip(axes[1:],['ours_shared_terminal','spvc_shared_terminal'],['DINO + parking','SPVC + parking']):
        grid=np.zeros((4,4))
        for cell in data[key]['grid']:
            grid[cell['speed_bin'],cell['distance_bin']]=100*cell['precise_20cm']/cell['n']
        ax.imshow(grid,origin='lower',cmap='YlGn',vmin=0,vmax=100)
        for i,j in np.ndindex(grid.shape):
            ax.text(j,i,f'{grid[i,j]:.0f}%',ha='center',va='center',
                    color='white' if grid[i,j]>=70 else '#172022',fontsize=9)
        ax.set(xticks=range(4),xticklabels=['13–14','14–15','15–15.5','15.5–16'],
               yticks=range(4),yticklabels=['1.5–2','2–2.5','2.5–2.75','2.75–3'],
               xlabel='Initial range (m)',ylabel='Initial speed (m/s)',title=title+' · ±20 cm')
        ax.tick_params(axis='both', labelsize=7)
    fig.savefig(output/'precise_parking.png',dpi=200)
    plt.close(fig)


def lane(root, previous, output):
    path=root/'lane'
    ref=previous/'own_certificate_repair_verified/fresh_paired'
    rows=[
        ('Own repaired',read(ref/'own_repaired_summary.json'),True,'#166f71','o',(-15,11)),
        ('SPVT bound-gap',read(ref/'spvt_summary.json'),False,'#b64e3b','s',(9,-13))]
    for name,color,offset in [('smooth_25','#478e8e',(-50,11)),('smooth_75','#478e8e',(5,8))]:
        rows.append((name.replace('_',' '),read(path/'evaluation_smooth'/f'{name}_summary.json'),False,color,'o',offset))
    if (path/'evaluation_native/spvt_summary.json').is_file():
        total = read(path/'evaluation_native/spvt_summary.json')
        rows.append(('SPVT safety loss',total,False,'#b64e3b','s',(7,8)))
    else:
        total = read(path/'pilot_native/spvt_summary.json')
        rows.append(('SPVT safety loss (20 epochs)',total,False,'#b64e3b','s',(8,-2)))
    fig,ax=plt.subplots(figsize=(6.5,4),layout='constrained')
    for label,stats,proved,color,marker,offset in rows:
        pos=(stats['mean_step_deg'],stats['rmse_cm'])
        ax.scatter(*pos,s=64,marker=marker,edgecolors=color,
                   facecolors=color if proved else 'none',linewidths=1.65)
        ax.annotate(label,pos,xytext=offset,textcoords='offset points',fontsize=8,color=color)
    rmse = [row[1]['rmse_cm'] for row in rows]
    ax.set(xlabel='Mean steering change (degrees per step)',
           ylabel='Whole-trajectory lateral RMSE (cm)',
           xlim=(0,max(row[1]['mean_step_deg'] for row in rows)+.7),
           ylim=(max(0,min(rmse)-.6),max(rmse)+1.05))
    ax.grid(alpha=.2)
    ax.text(.98,.97,'Filled: numerical certificate passed',ha='right',va='top',
            fontsize=8,transform=ax.transAxes)
    fig.savefig(output/'lane_accuracy_smoothness.png',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    parser.add_argument('prior_lane',type=Path)
    parser.add_argument('figures',type=Path)
    args=parser.parse_args()
    args.figures.mkdir(parents=True,exist_ok=True)
    aebs(args.result,args.figures)
    lane(args.result,args.prior_lane,args.figures)
