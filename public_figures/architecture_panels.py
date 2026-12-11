"""Architecture panels for the four density surrogates (no trained weights needed)."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def panel(kind, out):
    fig, ax = plt.subplots(figsize=(4.15,2.38))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
    color='#273644'
    def box(x,y,w,h,text,shade='blue',size=10):
        palette={'blue':('#eaf4f9','#57809a'),'green':('#ebf5ed','#608565'),'purple':('#f4f0f7','#947d9f')}
        fc,ec=palette[shade]
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.004,rounding_size=0.018',facecolor=fc,edgecolor=ec,linewidth=.85))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.16,color=color)
    def arr(x,y,a,b):
        ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops={'arrowstyle':'->','color':color,'lw':.95,'shrinkA':1,'shrinkB':1})
    y1,y2,y3=.72,.39,.055
    ch=r'$U,\quad x/L,\quad \log_{10}N_D^H$'
    if kind=='deeponet':
        box(.02,y1,.55,.18,r'$U,\ \log_{10}N_D^H$'); box(.625,y1,.35,.18,r'$x/L$')
        box(.02,y2,.55,.19,'Branch network\nwidth 512','purple'); box(.625,y2,.35,.19,'Trunk network\nwidth 256','purple')
        arr(.295,y1,.295,.59); arr(.80,y1,.80,.59)
        box(.07,y3,.86,.18,'Inner product (256 features) → density','green',9.8)
        arr(.295,y2,.35,.24); arr(.80,y2,.70,.24)
    else:
        box(.09,y1,.82,.18,ch); arr(.5,y1,.5,.61)
        if kind=='mlp':
            box(.035,y2,.93,.215,'Flatten grid channels → fully connected layers\n4 hidden layers, width 512; GELU','purple',9.5)
            msg='Output layer → density at 136 points'
        elif kind=='unet':
            box(.025,y2,.95,.215,'1D convolutional encoder and decoder\nDownsampling, upsampling, skip connections','purple',9.2)
            msg='Density on the input grid (136 points)'
        else:
            box(.025,y2,.95,.215,'Lifting → 4 Fourier layers (width 96)\n32 Fourier modes; pointwise linear maps','purple',9.6)
            msg='Pointwise projection → density'
        arr(.50,y2,.50,.24); box(.06,y3,.88,.18,msg,'green',9.7)
    fig.savefig(out/f'architecture_{kind}.pdf',metadata={'Creator':'Matplotlib'})
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path)
    dest=p.parse_args().directory; dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    for k in ('mlp','unet','deeponet','fno'): panel(k,dest)
