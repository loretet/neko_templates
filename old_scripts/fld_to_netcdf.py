#######

#   CODED BY LINNEA, Apr 2025

#   Still haven't double-checked

#######

# %%
import pymech as pm
import xarray as xr
from timeit import default_timer as timer
import glob
import os
import re

# %%
path = "/cfs/klemming/scratch/l/linnealh/mixed_100_TKE"

# Path to Nek5000 output (fld files)
fld_path = f"{path}/output/01"

# Path where new netCDF files will be written
netcdf_path = f"{path}/netcdf"

# Create directory for netCDF files if it doesn't exist already
os.makedirs(netcdf_path, exist_ok=True)
# %%

print(f"Processing {path}\n")

# Get list of matching files
matching_files = glob.glob(f"{fld_path}/n_*0.f00*")
if not matching_files:
    print("No fld files in this directory!")
else:
    for file in matching_files:
        time0 = timer()
        # Extract the filename only
        filename = os.path.basename(file)
        # Use regular expression to extract resolution and output number
        match = re.match(r"n_(\d+)0\.f00(\d+)", filename)

        if match:
            resolution = match.group(1)
            output_num = int(match.group(2))  # Convert to int for zero-padding
            new_name = f"n_{resolution}_{output_num:05d}.nc"
            new_path = os.path.join(netcdf_path, new_name)

            if os.path.exists(new_path):
                print(
                    f"Skipped {new_name}: file already exists ({(timer() - time0)/60:3.2f} min)"
                )
            else:
                ds = pm.open_dataset(f"{fld_path}/{filename}")
                ds.to_netcdf(f"{netcdf_path}/{new_name}")
                print(
                    f"{filename}  -->  {new_name}\t ({(timer() - time0)/60:3.2f} min)"
                )
        else:
            print(f"Filename didn't match expected pattern: {filename}")
# %%
