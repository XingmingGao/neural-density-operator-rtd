"""Shared paths and the final-layout label/coordinate checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
DATA=Path(__file__).resolve().parent/"data"
OUT=Path(os.environ["PUBLIC_FIGURE_OUTPUT"])

def read(name):
    return json.loads((DATA/name).read_text(encoding="utf8"))

def table(name):
    with (DATA/name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def instrument(fig):
    digest = hashlib.sha256()
    for ax in fig.axes:
        for line in ax.lines:
            for a in (line.get_xdata(),line.get_ydata()):
                digest.update(np.asarray(a,dtype='float64').tobytes())
        for coll in ax.collections:
            digest.update(np.asarray(coll.get_offsets(),dtype='float64').tobytes())
    return digest.hexdigest()

labels = {
 'Traditional self-consistent solver':'Conventional self-consistent solver',
 'Neural-network accelerated solver':'Self-consistent solver with predicted density',
 'Schrödinger / NEGF / Wigner':'Transfer-matrix method',
 'ML / neural network':'Density at the trial potential',
 r'Potential $U_k(x)$':r'Potential energy $U_k(x)$',
 r'$\phi$':r'$U$',
 'MLP offline-best':'MLP','FNO offline-best':'FNO',
 'Same-state density RelL2':'Relative error in the electron density',
 'Next-potential RelL2':'Relative error in the next potential',
 'Density error versus propagated potential error':'One potential update at a prescribed input',
 r'actual error $\|\hat U^\star-U^\star\|_2$':r'computed potential error $\|e\|_2$',
 r'first-order prediction $\|J_\star^{-1}(\hat r-q_e^2\hat\eta)\|_2$':r'first-order prediction $\|p\|_2$',
 'density RelL2':'relative density error',
 r'at own fixed point $\hat U^\star$':r'at the computed endpoint',
 'offline test set':'at test inputs',
}
from matplotlib.text import Text

def relabel(fig):
    before=instrument(fig)
    assert before in ['5acf38514b8bf60680cd80a725c8f60ce288550376e47e48b17fc75f999bc89a', '8529ec59acd52576d436a7071589ae8431a20c2fb8e856e3324e067842018fc2', '07b4abe6f9afbf31832acd2a3106fbd1954e36b3250b48ad902920ba487f9901', 'ae563dfcd85f13f379325c64fb4da0aaba0de185b597a9220d4de1c18055ffdd']
    for artist in fig.findobj(Text):
        old=artist.get_text()
        if old in labels:
            artist.set_text(labels[old])
    assert instrument(fig)==before
