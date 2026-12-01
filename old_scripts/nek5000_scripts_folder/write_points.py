# %%
import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/')

from nektsrs.io import Writer
import numpy as np
import matplotlib.pyplot as plt

# %%
# delta_x = 0.04
# delta_y = 0.04
# delta_z = 0.08
Nx = 192
# Ny = 100
Nz = 192 

Lx = 5000
# Ly = 1000
Lz = 5000

delta_x = Lx / Nx
# delta_y = Ly / Ny
delta_z = Lz / Nz

x = np.arange(0, Lx + delta_x / 2, delta_x)
y = np.array([ 30.0, 57.5, 100.0, 143.75, 200.0, 287.5, 300.0, 350.0, 431.25, 500.0, 517.5, 550.0, 632.5,700.0,747.5])# Assuming a BLH of 575m this is (0.1, 0.25, 0.5, 0.75, 0.9, 1.1, 1.3), 747.5*z_i
z = np.arange(0, Lz + delta_z / 2, delta_z)

locs = np.zeros((len(x) * len(y) * len(z), 3))
i = 0
for xx in x:
    for yy in y:
        for zz in z:
            locs[i, 0] = xx
            locs[i, 1] = yy
            locs[i, 2] = zz

            i += 1


# %%
w = Writer(locs)
w.write()
print(f"Number of points: {locs.shape[0]}")

print(f"Points in x: {len(x)}")
print(f"Points in y: {len(y)}")
print(f"Points in z: {len(z)}")

# %%
with open("Point_locations.txt", "w") as f:
    f.writelines(f"{len(x)}, {len(y)}, {len(z)}")
    f.write(f"\nNumber of points: {locs.shape[0]}")
    f.write(f"\nPoints in x: {len(x)}")
    f.write(f"\nPoints in y: {len(y)}")
    f.write(f"\nPoints in z: {len(z)}")

    f.write(f"\n\nPoint locations:")
    f.write(f"\nx:\t{x}")
    f.write(f"\n\ny:\t{y}")
    f.write(f"\n\nz:\t{z}")

# %%
