#!/bin/bash


parent_dir="/cfs/klemming/projects/snic/abl-les-ldl/coriolis/"

for folder in "$parent_dir"/mixed_*_EW/; do
    if [ -d "$folder" ]; then  # dir check
        
        # change from +10 to -10 in compile/*.usr file
        sed -i 's/ux = 10/ux = -10/g' "$folder/compile/n_40.usr"
        sed -i 's/ugeo = 10/ugeo = -10/g' "$folder/compile/n_40.usr"
        sed -i 's/vtmp(ielem, 1) = 10/vtmp(ielem, 1) = -10/g' "$folder/compile/n_40.usr"
        
    fi
done

