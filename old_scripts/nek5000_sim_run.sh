#!/bin/bash


CWD="/cfs/klemming/projects/snic/abl-les-ldl/coriolis"
FOLDERS="mixed_*"

for dir in "$CWD"/$FOLDERS/; do
    if [ -d "$dir" ]; then

        cd "$dir" || exit 1

        cp /cfs/klemming/projects/snic/abl-les-ldl/coriolis/mixed_20_ref_WE/b_run.sh .

        cd compile/
        cp /cfs/klemming/projects/snic/abl-les-ldl/coriolis/mixed_20_ref_WE/compile/tsrs/tsrs.f tsrs/
        cp /cfs/klemming/projects/snic/abl-les-ldl/coriolis/mixed_20_ref_WE/compile/compile_script .
        cp /cfs/klemming/projects/snic/abl-les-ldl/coriolis/mixed_20_ref_WE/compile/makefile_usr.inc .
        sed -i 's/! call tsrs_main(.true.)/call tsrs_main(.true.)/g' "n_40.usr"
        sed -i 's/! call tsrs_register/call tsrs_register/g' "n_40.usr" 
        sed -i 's/! call tsrs_init/call tsrs_init/g' "n_40.usr"
        sed -i 's/! call tsrs_end/call tsrs_end/g' "n_40.usr"


        rm -rf n_40.f obj/ nek5000 makefile .state
        cd ..

        ./a_preproc.sh

        sbatch b_run.sh
        # sbatch c_python_run.sh 

        cd "$CWD" || exit 1
    fi
done
