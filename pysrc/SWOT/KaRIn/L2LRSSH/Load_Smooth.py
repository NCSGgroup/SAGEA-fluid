# -*- coding: utf-8 -*-
# @Author  : Weihang Zhang
# @Email   : zhang.17371@osu.edu
# @File    : Load_Smooth.py
# @Create  : 11/22/26 22:53
# @Project : SAGEA-fluid
# @Software: PyCharm
"""
Description:
"""

import os
import numpy as np
from pysrc.SWOT.Settings.SettingSWOT import CRID,FileIdentifier

class Load_Smooth:
    def __init__(self,InputPath):
        self.InputPath = InputPath
        self.pass_id = None
        self.CRID = ["PGD0_02","PGD0_01"]
        self.range_list = [2024,2025]
        self.FileIdentifier = FileIdentifier.Expert

    def setFileIdentifier(self,Identifier=FileIdentifier.Expert):
        self.FileIdentifier = Identifier
        return self

    def return_files_pass_year(self,pass_id=584,year_range=[2024,2025]):
        all_files = []
        for root, dirs, files in os.walk(self.InputPath):
            for file in files:
                all_files.append(os.path.join(root,file))

        list_fnames, cycle_number = [],[]
        pass_id = f"{pass_id:03d}"
        for i in np.arange(len(self.CRID)):
            if i == 0:
                for file_path in all_files:
                    file = os.path.basename(file_path)
                    if ((f"_{self.FileIdentifier.name}_" in file and
                         f"_{pass_id}_2024" in file or f"_{pass_id}_2025" in file)
                         and f"{self.CRID[i]}" in file):
                        cycle_number.append(file[22:25])
                        list_fnames.append(file_path)
            else:
                for file_path in all_files:
                    file = os.path.basename(file_path)
                    if ((f"_{self.FileIdentifier.name}_" in file and
                         f"_{pass_id}_2024" in file or f"_{pass_id}_2025" in file)
                         and f"{self.CRID[i]}" in file and (file[22:25] not in cycle_number)):
                        cycle_number.append(file[22:25])
                        list_fnames.append(file_path)
        # print(f"list_fnames: {len(list_fnames)}\n{list_fnames}")
        return list_fnames

    def return_files_pass_cycle(self,pass_id=584,begin_cycle=27,end_cycle=27):
        all_files = []
        for root, dirs, files in os.walk(self.InputPath):
            for file in files:
                all_files.append(os.path.join(root, file))

        list_fnames, cycle_number = [], []
        pass_id = f"{pass_id:03d}"
        for cycle_id in np.arange(begin_cycle,end_cycle+1):
            cycle_id = f"{cycle_id:03d}"
            for i in np.arange(len(self.CRID)):
                # print(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_*_{self.CRID[i]}")
                if i == 0:
                    for file_path in all_files:
                        file = os.path.basename(file_path)
                        if (f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" in file and
                            f"{self.CRID[i]}" in file):
                            cycle_number.append(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_")
                            list_fnames.append(file_path)
                else:
                    for file_path in all_files:
                        file = os.path.basename(file_path)
                        if (f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" in file and
                            f"{self.CRID[i]}" in file and
                            f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" not in cycle_number):
                            cycle_number.append(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_")
                            list_fnames.append(file_path)
        # print(f"list_fnames: {len(list_fnames)}\n{list_fnames}")
        return list_fnames

    def return_file_pass_onecycle(self,pass_id=584,cycle_id=27):
        all_files = []
        for root, dirs, files in os.walk(self.InputPath):
            for file in files:
                all_files.append(os.path.join(root, file))

        list_fnames, cycle_number = [], []
        pass_id = f"{pass_id:03d}"
        cycle_id = f"{cycle_id:03d}"
        for i in np.arange(len(self.CRID)):
            # print(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_*_{self.CRID[i]}")
            if i == 0:
                for file_path in all_files:
                    file = os.path.basename(file_path)
                    if (f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" in file and
                        f"{self.CRID[i]}" in file):
                        cycle_number.append(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_")
                        list_fnames.append(file_path)
            else:
                for file_path in all_files:
                    file = os.path.basename(file_path)
                    if (f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" in file and
                        f"{self.CRID[i]}" in file and
                        f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_" not in cycle_number):
                        cycle_number.append(f"_{self.FileIdentifier.name}_{cycle_id}_{pass_id}_")
                        list_fnames.append(file_path)
        # print(f"list_fnames: {len(list_fnames)}\n{list_fnames}")
        return list_fnames

def demo_year_base():
    from tqdm import tqdm
    for pass_index in tqdm(np.arange(584)):
        pass_ind = pass_index+1
        f_list = Load_Smooth(InputPath="/Users/zhang.17371/Documents/Datasets/SWOT/").return_files_pass_year(pass_id=pass_ind)

def demo_cycle_base():
    from tqdm import tqdm
    pass_ind = 569
    f_list = (Load_Smooth(InputPath="/Users/zhang.17371/Documents/Datasets/SWOT/").
              return_files_pass_cycle(pass_id=pass_ind,begin_cycle=20,end_cycle=30))

def demo_one_cycle_base():
    f_list = (Load_Smooth(InputPath="/Users/zhang.17371/Documents/Datasets/SWOT/").
              return_file_pass_onecycle(pass_id=568, cycle_id=27))
    print(f_list)

if __name__ == "__main__":
    # demo_cycle_base()
    demo_one_cycle_base()




