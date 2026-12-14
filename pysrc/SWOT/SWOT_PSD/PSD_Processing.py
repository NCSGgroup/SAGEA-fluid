# -*- coding: utf-8 -*-
# @Author  : Weihang Zhang
# @Email   : zhang.17371@osu.edu
# @File    : PSD_Processing.py
# @Create  : 12/10/26 13:03
# @Project : SAGEA-fluid
# @Software: PyCharm
"""
Description:
"""
import xarray as xr
import numpy as np
from tqdm import tqdm
from pysrc.SWOT.KaRIn.L2LRSSH.Load_Smooth import Load_Smooth
from pysrc.SWOT.ProcessV5.Process_Slope5 import compute_slope_swot
from pysrc.SWOT.Settings.SettingSWOT import ModelingMethod

InputPath = "/Users/zhang.17371/Documents/Datasets/SWOT/"
Modeling = ModelingMethod.SSH_MSS_MDT

def processing_original(pass_id=56,begin_cycle=20,end_cycle=30,index=9):
    b_index, e_index = 1501, 9042
    list_fnames = (Load_Smooth(InputPath=InputPath).
                   return_files_pass_cycle(pass_id=pass_id,begin_cycle=begin_cycle,end_cycle=end_cycle))
    all_ssh,all_mss,all_ged,all_mdt = [],[],[],[]
    all_lat,all_lon = [],[]
    for f_index in tqdm(np.arange(len(list_fnames))):
        ds_swot = xr.open_dataset(list_fnames[f_index])
        num_lines, num_pixels = ds_swot.sizes["num_lines"],ds_swot.sizes["num_pixels"]
        swot_qual = ds_swot.ssh_karin_2_qual
        ssh_mix = ds_swot.ssh_karin_2
        ssh_mix = np.where(swot_qual == 0, ssh_mix, np.nan)

        tides_data = (ds_swot.ocean_tide_fes+ds_swot.ocean_tide_non_eq+
                      ds_swot.pole_tide+ds_swot.solid_earth_tide+ds_swot.internal_tide_hret)
        dac_data = ds_swot.dac

        ssh_data = ssh_mix-tides_data-dac_data
        ssh_data = ssh_data + ds_swot.height_cor_xover

        mss_data = ds_swot.mean_sea_surface_cnescls.values
        ged_data = ds_swot.geoid.values
        mdt_data = ds_swot.mean_dynamic_topography

        all_ssh.append(ssh_data)
        all_mss.append(mss_data)
        all_ged.append(ged_data)
        all_mdt.append(mdt_data)
        all_lat.append(ds_swot.latitude.values)
        all_lon.append(ds_swot.longitude.values)

    all_ssh,all_mss,all_ged,all_mdt = np.array(all_ssh),np.array(all_mss),np.array(all_ged),np.array(all_mdt)
    all_lat,all_lon = np.array(all_lat),np.array(all_lon)
    print(f"all_lat/lon/ssh:{all_lat.shape,all_lon.shape,all_ssh.shape}")

    ssh_value,mss_value = np.nanmean(all_ssh,axis=0)[:,index],np.nanmean(all_mss,axis=0)[:,index]
    ged_value,mdt_value = np.nanmean(all_ged,axis=0)[:,index],np.nanmean(all_mdt,axis=0)[:,index]
    lat_value,lon_value = np.nanmean(all_lat,axis=0)[:,index],np.nanmean(all_lon,axis=0)[:,index]
    print(f"lat/lon/ssh:{lat_value.shape, lon_value.shape, ssh_value.shape}")

    y_ssh = ssh_value[b_index:e_index+1]
    y_mss = mss_value[b_index:e_index+1]
    y_ged = ged_value[b_index:e_index+1]
    y_mdt = mdt_value[b_index:e_index+1]
    return y_ssh,y_mss,y_ged,y_mdt

def processing_slope(pass_id=10,begin_cycle=18,end_cycle=31,index=9):
    b_index, e_index = 1501, 9042
    index_column = index
    da, dc = 2000, 2000
    slope1 = compute_slope_swot(pass_id=pass_id, begin_cycle=begin_cycle, end_cycle=end_cycle,
                                InputPath=InputPath, model_method=ModelingMethod.SSH_MSS_MDT)
    slope2 = compute_slope_swot(pass_id=pass_id, begin_cycle=begin_cycle, end_cycle=end_cycle,
                                InputPath=InputPath, model_method=ModelingMethod.SSH_GED_MDT)
    ssh_da, mss_da = slope1["ssh_da"][:,index], slope1["mod_da"][:,index]
    ged_da, mdt_da = slope2["mod_da"][:,index], slope2["mdt_da"][:,index]
    lat, lon = slope1["lat"], slope1["lon"]

    print(f"slopes of ssh/mss/ged/mdt:{ssh_da.shape, mss_da.shape, ged_da.shape, mdt_da.shape}")

    y_ssh = ssh_da[b_index:e_index + 1]
    y_mss = mss_da[b_index:e_index + 1]
    y_ged = ged_da[b_index:e_index + 1]
    y_mdt = mdt_da[b_index:e_index + 1]
    return y_ssh,y_mss,y_ged,y_mdt

def processing_curvature(pass_id=10,begin_cycle=18,end_cycle=31,index=9):
    b_index, e_index = 1501, 9042
    index_column = index
    da, dc = 2000, 2000
    slope1 = compute_slope_swot(pass_id=pass_id, begin_cycle=begin_cycle, end_cycle=end_cycle,
                                InputPath=InputPath, model_method=ModelingMethod.SSH_MSS_MDT)
    slope2 = compute_slope_swot(pass_id=pass_id, begin_cycle=begin_cycle, end_cycle=end_cycle,
                                InputPath=InputPath, model_method=ModelingMethod.SSH_GED_MDT)
    ssh_da, mss_da = slope1["ssh_da"], slope1["mod_da"]
    ged_da, mdt_da = slope2["mod_da"], slope2["mdt_da"]
    lat, lon = slope1["lat"], slope1["lon"]

    ssh_daa, ssh_dac = np.gradient(ssh_da, da, dc)
    mss_daa, mss_dac = np.gradient(mss_da, da, dc)
    ged_daa, ged_dac = np.gradient(ged_da, da, dc)
    mdt_daa, mdt_dac = np.gradient(mdt_da, da, dc)
    if pass_id % 2 == 0:
        ssh_daa, mss_daa = -ssh_daa, -mss_daa
        ged_daa, mdt_daa = -ged_daa, -mdt_daa

    ssh_daa_one,mss_daa_one = ssh_daa[:,index_column],mss_daa[:,index_column]
    ged_daa_one,mdt_daa_one = ged_daa[:,index_column],mdt_daa[:,index_column]

    print(f"curvature of ssh/mss/ged/mdt:{ssh_daa_one.shape, 
    mss_daa_one.shape, ged_daa_one.shape, mdt_daa_one.shape}")

    valid1 = ~np.isnan(ssh_daa_one)
    print(f"valid1:{valid1}")
    idx = np.where(valid1[1:] != valid1[:-1])[0] + 1
    bounds = np.concatenate(([0], idx, [len(ssh_daa_one)]))
    for start, end in zip(bounds[:-1], bounds[1:]):
        if valid1[start]:
            print(f"index:{start}~{end - 1},total:{end-start}")

    y_ssh = ssh_daa_one[b_index:e_index+1]
    y_mss = mss_daa_one[b_index:e_index+1]
    y_ged = ged_daa_one[b_index:e_index+1]
    y_mdt = mdt_daa_one[b_index:e_index+1]
    return y_ssh,y_mss,y_ged,y_mdt


if __name__ == "__main__":
    # processing_original()
    # processing_slope()
    processing_curvature(pass_id=56,begin_cycle=18,end_cycle=31,index=9)