#%% Rename output files of restarted simulations for postprocessing

## WARNING: only handles n_new < 1000!

import os
import numpy as np

# second run folder (rename the newer file so that they follow the old ones)
name_dir = "output"
sts_list = np.array([])
f0_list = np.array([])
pts_list = np.array([])
sts_delta = 60
f0_delta = 10
pts_delta = 15

# create list of files to rename (*0.f0* and sts*), with the corresponding increment
sts_files = np.concatenate((sts_list, [file for file in os.listdir(name_dir) 
                                       if file.startswith("sts")]))
f0_files = np.concatenate((f0_list, [file for file in os.listdir(name_dir) 
                                     if file.startswith("n_") and 
                                     not file.endswith("nek5000")]))
pts_files = np.concatenate((pts_list, [file for file in os.listdir(name_dir) 
                                     if file.startswith("pts")]))

# iterate through files changing the old number with the new
def update_number(n_old, delta):
    n_new = n_old + delta
    if n_new < 100:
        return "00"+str(n_new) if n_new < 10 else "0"+str(n_new)
    else:
        return str(n_new)

f0_files_updated  = [ f[:-3] + update_number(int(f[-3:]), f0_delta) for f in f0_files   ]
sts_files_updated = [ g[:-3] + update_number(int(g[-3:]), sts_delta) for g in sts_files ]
pts_files_updated = [ h[:-3] + update_number(int(h[-3:]), pts_delta) for h in pts_files ]

# rename files
def rename_files(old_file_names, new_file_names, folder_path):
    for old_name, new_name in zip(old_file_names, new_file_names):
        os.rename(os.path.join(folder_path, old_name), os.path.join(folder_path, new_name))

rename_files(sts_files, sts_files_updated, name_dir)
rename_files(f0_files, f0_files_updated, name_dir)
rename_files(pts_files, pts_files_updated, name_dir)

## TO DO: 
#  - find the corresponding increment automatically (find highest number given a list [-2:])

# %%
