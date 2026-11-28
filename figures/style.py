"""Shared figure typography and colorblind-friendly plotting palettes."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

import os
_CJK_FONT_PATH = os.environ.get('GCD_CJK_FONT') or '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
try:
    fm.fontManager.addfont(_CJK_FONT_PATH)
    _CJK_FAMILY = fm.FontProperties(fname=_CJK_FONT_PATH).get_name()
except Exception:
    _CJK_FAMILY = 'DejaVu Serif'

def apply_style():
    mpl.rcParams.update({
        'font.family': _CJK_FAMILY,
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.labelweight': 'bold',
        'axes.titlesize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8.5,
        'lines.linewidth': 2.0,
        'lines.markersize': 6,
        'errorbar.capsize': 3,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

# Okabe-Ito colorblind-safe palette
C_METHOD = {
    'Direct LLM': '#999999',
    'ReAct + GIS': '#0072B2',
    'ReAct+GIS': '#0072B2',
    'Plan-and-Execute': '#E69F00',
    'Self-Reflection': '#CC79A7',
    'Spatial Graph': '#56B4E9',
    'GeoSpatialAgent': '#D55E00',
}
C_PRODUCT = {
    'CACDv1': '#0072B2',
    'CACD-v1': '#0072B2',
    'CACDorig': '#E69F00',
    'CACD\u539f\u7248': '#E69F00',
    'CACD \u539f\u7248': '#E69F00',
    'CLCD': '#009E73',
}
C_PROVINCE = {
    'Hainan': '#0072B2', '\u6d77\u5357': '#0072B2',
    'Guangdong': '#D55E00', '\u5e7f\u4e1c': '#D55E00',
    'Jiangxi': '#009E73', '\u6c5f\u897f': '#009E73',
    'Guangxi': '#CC79A7', '\u5e7f\u897f': '#CC79A7',
}
SEQ5 = ['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']
OKABE_ITO = ['#E69F00','#56B4E9','#009E73','#F0E442','#0072B2','#D55E00','#CC79A7','#999999']

def savefig_all(fig, path_noext):
    fig.savefig(path_noext + '.pdf')
    fig.savefig(path_noext + '.png', dpi=200)
