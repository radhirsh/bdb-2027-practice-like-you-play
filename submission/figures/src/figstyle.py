"""Shared style for the submission figures (white background, Okabe-Ito blue/vermillion + greys, large type)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, VERM = '#0072B2', '#D55E00'                 # colour-blind-safe pair (validated: CVD dE 21.9)
INK, DGREY, GREY, LGREY, XLGREY = '#1A1A1A', '#4D4D4D', '#8C8C8C', '#D0D0D0', '#EFEFEF'
SRC = 'Data: NFL Big Data Bowl 2027'
D = 'data/nfl-big-data-bowl-2027/'
FIN = 'analysis/final/'
OUT = 'submission/figures/'
DPI = 200


def style():
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.titlesize': 15, 'axes.labelsize': 14,
        'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5, 'legend.fontsize': 12.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': DGREY, 'axes.labelcolor': INK, 'xtick.color': DGREY, 'ytick.color': DGREY,
        'axes.titlelocation': 'left', 'axes.titleweight': 'bold'})


def header(fig, title, subtitle=None, y=0.975, gap_in=0.42):
    """Finding-stating title + subtitle, left aligned at the figure edge. gap_in = inches per title line."""
    fig.text(0.012, y, title, fontsize=18, fontweight='bold', color=INK, ha='left', va='top')
    if subtitle:
        sy = y - gap_in * (1 + title.count('\n')) / fig.get_figheight()
        fig.text(0.012, sy, subtitle, fontsize=13, color=DGREY, ha='left', va='top', linespacing=1.35)


def footer(fig, note=''):
    fig.text(0.012, 0.012, SRC + ('  |  ' + note if note else ''), fontsize=10.5, color=DGREY, ha='left', va='bottom')


def save(fig, name):
    fig.savefig(OUT + name, dpi=DPI)
    plt.close(fig)
    print('wrote', OUT + name)
