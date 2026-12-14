# -*- coding: utf-8 -*-
# @Author  : Weihang Zhang
# @Email   : zhang.17371@osu.edu
# @File    : Plots.py
# @Create  : 12/10/26 14:50
# @Project : SAGEA-fluid
# @Software: PyCharm
"""
Description:
"""
import pygmt
import numpy as np
import xarray as xr

def quick_map(data,lat,lon,series=None):
    print(f"range:{np.nanmin(data)}~{np.nanmax(data)}")
    if series is None:
        series = [-100,100,20]
    else:
        series = series
    grid = xr.DataArray(data,dims=["lat","lon"],coords=[lat,lon])
    fig = pygmt.Figure()
    pygmt.config(FONT_LABEL='15p,5,black', FONT_ANNOT_PRIMARY='15p,5,black',
                 FONT_TITLE='20,5,black',COLOR_NAN='grey',
                 MAP_TITLE_OFFSET='-0.5c', MAP_FRAME_TYPE='plain',
                 MAP_TICK_LENGTH_PRIMARY='8p', MAP_FRAME_PEN='2p,black',
                 MAP_TICK_LENGTH_SECONDARY='5p',
                 MAP_TICK_PEN_PRIMARY='1.5p,black', MAP_TICK_PEN_SECONDARY='1.5p,black',
                 MAP_GRID_PEN_PRIMARY='gray,dashed')
    pygmt.makecpt(cmap="panoply",series=series)

    fig.grdimage(grid=grid,projection="Q15c",frame=["a60f10g10"],cmap=True,region="g")
    fig.coast(shorelines="0.5p")
    # fig.colorbar(position="JBC+o0c/1c+w13c/0.3c+e0.5c+h")
    fig.colorbar(position="JBC+o0c/1c+w10c/0.3c+e0.5c+h",frame=f"xa{np.abs(series[0])/2}f{np.abs(series[0])/10}")
    fig.show()