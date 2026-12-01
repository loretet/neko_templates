
""" how to convert CSV to xarray dataset """


#%%  MAIN AND EXPLANATION OF THE FUNCTION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

basic = 1  # flag for basic or full statistics

if basic:
    vars = [
                "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw"
            ]
else:
    vars = [
                "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw", "uuu", "vvv", "www", 
                "uuv", "uuw", "uvv", "uvw", "vvw", "uww", "vww", "uuuu", "vvvv", "wwww", "ppp", 
                "pppp", "pu", "pv", "pw", "pdudx", "pdudy", "pdudz", "pdvdx", "pdvdy", "pdvdz", 
                "pdwdx", "pdwdy", "pdwdz", "e11", "e22", "e33", "e12", "e13", "e23"
            ]

# read a CSV
df = pd.read_csv('/cfs/klemming/projects/snic/abl-les-ldl/neko/coriolis_debug/f_in/output/fluid_stats0.csv', header=None)

# give column names to CSV (using this list: https://neko.cfd/docs/develop/df/d8f/statistics-guide.html)
# we are keeping the first column, time, and the second, height, as dataset coordinates
num_vars = len(df.columns) - 2  
col_names = ['time', 'z'] + vars
df.columns = col_names 

# now delete the duplicated column (aggregate with the mean)  <- see below for information loss
# necessary to avoid pandas error
# below I try to understand whether I lose data by doing this or not (seems not)
df_grouped = df.groupby(['time', 'z']).mean().reset_index() 

# pivot data (basically split data in two tables, one with z and one with time as indexer)
pivoted_data = {}
for var in col_names[2:]:
    pivoted_data[var] = df_grouped.pivot(index='time', columns='z', values=var)

# create and fill in dataset
ds = xr.Dataset({
    var: xr.DataArray(pivoted_data[var].values, dims=("time", "z"), 
                      coords={"time": pivoted_data[var].index, "z": pivoted_data[var].columns})
    for var in col_names[2:]  
})

#%%  one may wonder if there's any infromation loss
# when plotting averaged values, it seems not:

# variable averaged using the csv file only
u_csv = df.groupby(df['z']).mean()["u"]  
v_csv = df.groupby(df['z']).mean()["v"]

# plot to compare with variable averaged using the xarray dataset
plt.figure()
plt.plot(ds.u.mean(dim="time"), ds.z, label="u, xr",color="red")
plt.plot(ds.v.mean(dim="time"), ds.z, label="v, xr",color="blue")
plt.plot( u_csv.values, u_csv.index,color="b",label="csv",linestyle="dashed")
plt.plot( v_csv.values, v_csv.index,color="r",label="csv",linestyle="dashed")
plt.xlabel('z')
plt.ylabel('u')
plt.title("Same var, CSV vs xarray var as f(z)")
plt.grid(True)

# basically no difference, the same is valid for second-order averaged statistics

#%%  FUNCTION 

def csv_to_xr(df, basic=True):
    """
    Converts csv Neko file into xarray DataSet.

    Input: dataframe (e.g. from pd.read_csv())
           basic (bool): if True, the function assumes the csv file has the "basic"
                         variables from Neko documentation
    Output: xarray DataSet with the time (time) and height (z) as coordinates
    """

    if basic or (len(df.columns)-2==11):
        vars = [
                    "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw"
                ]
    else:
        vars = [
                    "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw", "uuu", "vvv", "www", 
                    "uuv", "uuw", "uvv", "uvw", "vvw", "uww", "vww", "uuuu", "vvvv", "wwww", "ppp", 
                    "pppp", "pu", "pv", "pw", "pdudx", "pdudy", "pdudz", "pdvdx", "pdvdy", "pdvdz", 
                    "pdwdx", "pdwdy", "pdwdz", "e11", "e22", "e33", "e12", "e13", "e23"
                ]

    col_names = ['time', 'z'] + [var for var in vars]
    df.columns = col_names 
    df_grouped = df.groupby(['time', 'z']).mean().reset_index() 

    pivoted_data = {}

    for var in col_names[2:]:
        pivoted_data[var] = df_grouped.pivot(index='time', columns='z', values=var)

    ds = xr.Dataset({
                        var: xr.DataArray(pivoted_data[var].values, dims=("time", "z"), 
                                        coords={"time": pivoted_data[var].index, "z": pivoted_data[var].columns})
                        for var in col_names[2:]  
                    })
    
    return ds