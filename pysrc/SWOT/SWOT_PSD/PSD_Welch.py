# -*- coding: utf-8 -*-
# @Author  : Weihang Zhang
# @Email   : zhang.17371@osu.edu
# @File    : PSD_Welch.py
# @Create  : 12/10/26 09:22
# @Project : SAGEA-fluid
# @Software: PyCharm
"""
Description:
"""

import os
import pygmt
import numpy as np
from scipy.signal import welch
from pysrc.SWOT.SWOT_PSD.PSD_Processing import processing_original
from pysrc.SWOT.SWOT_PSD.PSD_Processing import processing_slope
from pysrc.SWOT.SWOT_PSD.PSD_Processing import processing_curvature
from pysrc.SWOT.Settings.SettingSWOT import SignalType

OutputPath = "/Users/zhang.17371/Documents/Codes/PyCodes/SAGEA-fluid/result/SWOT/Figures/PSD/"
if not os.path.exists(OutputPath):
    os.makedirs(OutputPath)

def Plot_Welch(pass_id=56,index=9,type_psd=SignalType.Curvature):
    if type_psd == SignalType.Raw:
        y_ssh, y_mss, y_ged, y_mdt = processing_original(pass_id=pass_id, index=index)
        fig_lables = ["ssh", "mss", "geoid", "mdt", "ssh-mss", "ssh-ged-mdt", "ssh-ged"]
        region = [2e-5, 1e0, 1e-10, 1e5]
        fig_frames = [["WSne", "xa1f3g3p+lcycle/km", "ya10f3g1p+lPSD [m@+2@+/(cycle/km)]"]]

    elif type_psd == SignalType.Slope:
        y_ssh, y_mss, y_ged, y_mdt = processing_slope(pass_id=pass_id, index=index)
        fig_lables = ["@~\266@~ssh/@~\266@~a", "@~\266@~mss/@~\266@~a",
                      "@~\266@~ged/@~\266@~a", "@~\266@~mdt/@~\266@~a",
                      "@~\266@~(ssh-mss)/@~\266@~a", "@~\266@~(ssh-ged-mdt)/@~\266@~a",
                      "@~\266@~(ssh-ged-)/@~\266@~a"]
        region = [2e-5, 1e0, 1e-18, 1e-5]
        fig_frames = [["WSne", "xa1f3g3p+lcycle/km", "ya1f3g1p+lPSD [1/(cycle/km)]"]]

    else:
        y_ssh, y_mss, y_ged, y_mdt = processing_curvature(pass_id=pass_id, index=index)
        fig_lables = ["@~\266@~@+2@+ssh/@~\266@~a@+2@+", "@~\266@~@+2@+mss/@~\266@~a@+2@+",
                      "@~\266@~@+2@+ged/@~\266@~a@+2@+", "@~\266@~@+2@+mdt/@~\266@~a@+2@+",
                      "@~\266@~@+2@+(ssh-mss)/@~\266@~a@+2@+", "@~\266@~@+2@+(ssh-ged-mdt)/@~\266@~a@+2@+",
                      "@~\266@~@+2@+(ssh-ged)/@~\266@~a@+2@+"]
        region = [2e-5, 1e0, 1e-26, 1e-15]
        fig_frames = [["WSne", "xa1f3g3p+lcycle/km", "ya1f3g1p+lPSD [(m@+-1@+)@+2@+/(cycle/km)]"]]
    data_y = [y_ssh, y_mss, y_ged, y_mdt,
              y_ssh - y_mss, y_ssh - y_ged - y_mdt, y_ssh - y_ged]
    fig_colors = ["1.5p,red", "1.5p,blue", "1.5p,green", "1.5p,orange",
                  "1p,darkred", "1p,darkblue", "1p,darkgreen"]

    dx = 2
    fs = 1/dx
    N = len(y_ssh)
    print(f"info:dx,fs,N:{dx}km,{fs}cycle/km,{N}")

    fig_y_psd,fig_k_freq = [],[]
    for i in np.arange(len(data_y)):
        k,psd = welch(data_y[i],fs=1/dx,
                      window="hann",
                      nperseg=838,noverlap=419,
                      detrend="constant",scaling="density",)
        dk = k[1] - k[0]
        variance_spatial = np.var(data_y[i])
        variance_spectral = np.sum(psd) * dk
        print(f"{fig_lables[i]} Spatial variance:{variance_spatial}")
        print(f"{fig_lables[i]} Spectral variance:{variance_spectral}\n")
        fig_y_psd.append(psd)
        fig_k_freq.append(k)

    for i in np.arange(len(fig_y_psd)):
        print(f"range psd:{np.min(fig_y_psd[i][1:])}~{np.max(fig_y_psd[i][1:])}")

    fig = pygmt.Figure()
    pygmt.config(FONT_LABEL='15p,5,black', FONT_ANNOT_PRIMARY='15p,5,black',
                 FONT_TITLE='20,5,black',COLOR_NAN='grey',
                 MAP_TITLE_OFFSET='0.2c', MAP_FRAME_TYPE='plain',
                 MAP_TICK_LENGTH_PRIMARY='8p', MAP_FRAME_PEN='2p,black',
                 MAP_TICK_LENGTH_SECONDARY='5p',MAP_TICK_PEN_PRIMARY='1.5p,black',
                 MAP_TICK_PEN_SECONDARY='1.5p,black',MAP_GRID_PEN_PRIMARY='gray,dashed')
    fig.basemap(region=region, projection="X20cl/10cl",frame=fig_frames[0])
    for j in np.arange(len(fig_y_psd)):
        with pygmt.config(IO_NAN_RECORDS="pass"):
            fig.plot(x=fig_k_freq[j][1:], y=fig_y_psd[j][1:], pen=f"{fig_colors[j]}",
                     label=f"{fig_lables[j]}")
    fig.legend(position="BL", box=False)
    fig.savefig(f"{OutputPath}/Welch_PSD_{type_psd.name}.png")
    fig.show()

def quick_Welch_PSD(dx,y_value):
    dx = dx
    fs = 1 / dx
    N = len(y_value)
    print(f"info:dx,fs,N:{dx}km,{fs}cycle/km,{N}")
    region = [2e-5, 1e0, 1e-10, 1e5]
    fig_frames = ["WSne", "xa1f3g3p+lcycle/km", "ya10f3g1p+lPSD [m@+2@+/(cycle/km)]"]

    k, psd = welch(y_value, fs=1 / dx, window="hann",
                   nperseg=838, noverlap=419,
                   detrend="constant", scaling="density")
    dk = k[1] - k[0]
    variance_spatial = np.var(y_value)
    variance_spectral = np.sum(psd) * dk
    print(f"Spatial variance:{variance_spatial}\nSpectral variance:{variance_spectral}")
    print(f"range psd:{np.min(psd[1:])}~{np.max(psd[1:])}")

    fig = pygmt.Figure()
    pygmt.config(FONT_LABEL='15p,5,black', FONT_ANNOT_PRIMARY='15p,5,black',
                 FONT_TITLE='20,5,black', COLOR_NAN='grey',
                 MAP_TITLE_OFFSET='0.2c', MAP_FRAME_TYPE='plain',
                 MAP_TICK_LENGTH_PRIMARY='8p', MAP_FRAME_PEN='2p,black',
                 MAP_TICK_LENGTH_SECONDARY='5p', MAP_TICK_PEN_PRIMARY='1.5p,black',
                 MAP_TICK_PEN_SECONDARY='1.5p,black', MAP_GRID_PEN_PRIMARY='gray,dashed')
    fig.basemap(region=region, projection="X20cl/10cl", frame=fig_frames)
    with pygmt.config(IO_NAN_RECORDS="pass"):
        fig.plot(x=k[1:], y=psd[1:], pen=f"2,red")
    fig.savefig(f"{OutputPath}/quick_Welch_PSD.png")
    fig.show()

if __name__ == "__main__":
    Plot_Welch(pass_id=56,index=9)

