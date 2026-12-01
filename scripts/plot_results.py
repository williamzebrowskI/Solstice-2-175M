#!/usr/bin/env python3
"""Draw the release figures from the saved measurements with matplotlib 3.10.8."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'docs/figures'
COLORS = ['#586879','#26756e','#985b0b']


def save(fig,name):
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=160,facecolor='white')
    plt.close(fig)


def bars(models, labels, read_value, title, name, upper):
    fig,ax = plt.subplots(figsize=(9,4.5),layout='constrained')
    x = np.arange(len(labels))
    for i,(model,values) in enumerate(models):
        rates = [read_value(values,key)*100 for key in labels]
        group = ax.bar(x+(i-1)*.25,rates,width=.24,color=COLORS[i],label=model)
        ax.bar_label(group,fmt='%.1f',padding=3,fontsize=8)
    ax.set_xticks(x,labels.values())
    ax.set_ylim(0,upper)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title,loc='left',pad=12)
    ax.legend(ncols=3,loc='upper left',frameon=False)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    save(fig,name)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    comparison = json.loads((ROOT/'results/FINAL_COMPARISON.json').read_text())['models']
    models = [(slug.rsplit('/',1)[1],row) for slug,row in comparison.items()]
    bars(models,{'arc_easy':'ARC Easy','arc_challenge':'ARC Challenge','piqa':'PIQA','hellaswag':'HellaSwag'},
         lambda row,key:row['choices'][key]['acc_norm'],'Reasoning benchmarks · normalized accuracy',
         'benchmark-comparison',82)
    bars(models,{('strict','prompt'):'Strict prompts',('strict','instruction'):'Strict instructions',
                 ('loose','prompt'):'Loose prompts',('loose','instruction'):'Loose instructions'},
         lambda row,key:row['ifeval'][key[0]][key[1]+'_accuracy'],'IFEval · instruction following',
         'ifeval-comparison',42)
    with (ROOT/'results/pretraining_steps.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    x = [int(r['tokens'])/1e9 for r in rows]
    fig,(loss,rate) = plt.subplots(2,1,figsize=(9,5.7),sharex=True,layout='constrained')
    loss.plot(x,[float(r['loss']) for r in rows],color=COLORS[1],label='Held-out prose loss')
    rate.plot(x,[float(r['lr']) for r in rows],color=COLORS[2])
    loss.set_title('Pretraining continuation from 42.001B to 80B',loc='left')
    loss.set_ylabel('Token cross-entropy')
    rate.set_ylabel('Learning rate')
    rate.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    rate.set_xlabel('Processed pretraining tokens (billions)')
    for axes in (loss,rate):
        axes.grid(alpha=.18)
        axes.axvline(55.485,color=COLORS[0],ls='--',lw=1)
    loss.text(55.9,max(float(r['loss']) for r in rows), 'Lower-rate transition',
              va='top',fontsize=9,color=COLORS[0])
    save(fig,'pretraining-continuation')


if __name__ == '__main__':
    main()
