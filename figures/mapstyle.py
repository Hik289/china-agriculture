"""地图合规元素: 比例尺, 指北针, 图例, 数据年份标注. 边界=GADM 4.1(项目计算全程使用的权威边界,
与数据探索报告一致); 色盲友好配色(避免纯红绿对比)."""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

def add_scalebar(ax, length_km=100, location=(0.08, 0.06), color='black'):
    """简易比例尺(经纬度图, 按当前纬度估算 km/度)."""
    xlim = ax.get_xlim(); ylim = ax.get_ylim()
    lat_mid = (ylim[0]+ylim[1])/2
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat_mid))
    deg_len = length_km / km_per_deg_lon
    x0 = xlim[0] + location[0]*(xlim[1]-xlim[0])
    y0 = ylim[0] + location[1]*(ylim[1]-ylim[0])
    ax.plot([x0, x0+deg_len], [y0, y0], color=color, lw=2.5, solid_capstyle='butt', zorder=20)
    ax.plot([x0, x0], [y0-0.015*(ylim[1]-ylim[0]), y0+0.015*(ylim[1]-ylim[0])], color=color, lw=1.5, zorder=20)
    ax.plot([x0+deg_len, x0+deg_len], [y0-0.015*(ylim[1]-ylim[0]), y0+0.015*(ylim[1]-ylim[0])], color=color, lw=1.5, zorder=20)
    ax.text(x0+deg_len/2, y0+0.02*(ylim[1]-ylim[0]), f"{length_km} km", ha='center', va='bottom',
            fontsize=7, color=color, zorder=20)

def add_north_arrow(ax, location=(0.94, 0.90), size=0.05):
    xlim = ax.get_xlim(); ylim = ax.get_ylim()
    x0 = xlim[0] + location[0]*(xlim[1]-xlim[0])
    y0 = ylim[0] + location[1]*(ylim[1]-ylim[0])
    dy = size*(ylim[1]-ylim[0])
    ax.annotate('', xy=(x0, y0+dy), xytext=(x0, y0-dy*0.3),
                 arrowprops=dict(arrowstyle='-|>', color='black', lw=1.3, mutation_scale=14), zorder=20)
    ax.text(x0, y0+dy*1.25, 'N', ha='center', va='bottom', fontsize=9, fontweight='bold', zorder=20)

def data_year_note(ax, text, location=(0.02, 0.02)):
    ax.text(location[0], location[1], text, transform=ax.transAxes, fontsize=6.8, zorder=25,
            ha='left', va='bottom', color='#111111',
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#999999', alpha=0.92))

def basemap_note(ax, location=(0.02, 0.98)):
    ax.text(location[0], location[1], "边界: GADM 4.1 (ADM1/ADM3)", transform=ax.transAxes,
            fontsize=6.3, ha='left', va='top', color='#222222', fontweight='bold', zorder=25,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#999999', alpha=0.92))
