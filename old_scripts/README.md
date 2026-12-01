# pp_ABL
Postprocessing routines for analysing LES simulations of the ABL in Nek5000.

The ultimate goal is to turn these routines into a complete Python package. Debugging is on going now, and the functions are kept as separate files:
- comp.py:   Compares different files from plane-averaged data files <sim_name>.nc (created with time_average.py).
- comp_same_lat.py:   Same as comp.py, but optimised for simulations on the same latitude.
- avg_win:   Runs time_average.py with different eddy turnover time windows and computes y-statistics over them.
