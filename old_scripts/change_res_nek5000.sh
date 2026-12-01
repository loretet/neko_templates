old_res=40
new_res=16

sed -i "s/-${old_res}/-${new_res}/g" n_${old_res}.box
rm "n_${old_res}.re2"
rm "n_${old_res}.ma2"

cd "compile"
sed -i "s/res = ${old_res}/res = ${new_res}/g" n_${old_res}.usr
sed -i "s/lx = ${old_res}/lx = ${new_res}/g" n_${old_res}.usr
sed -i "s/lz = ${old_res}/lz = ${new_res}/g" n_${old_res}.usr
sed -i "s/${old_res}, ${old_res}, ${old_res}/${new_res}, ${new_res}, ${new_res}/g" n_${old_res}.usr
rm "n_${old_res}.f"
sed -i "s/n_${old_res}/n_${new_res}/g" compile_script
sed -i "s/lelg=${old_res}/lelg=${new_res}/g" SIZE  

cd ../scripts
sed -i "s/_${old_res}/_${new_res}/g" time_average.py
sed -i "s/n=${old_res}/n=${new_res}/g" time_average.py
sed -i "s/${old_res}/${new_res}/g" points_to_nc.py

cd ..
mv "n_${old_res}.box" "n_${new_res}.box"
mv "n_${old_res}.par" "n_${new_res}.par"
mv "n_${old_res}.his" "n_${new_res}.his"
mv "compile/n_${old_res}.usr" "compile/n_${new_res}.usr"


# The following will NOT be fixed by this script!
# - run genbox and genmap
# - adjust and run write_points.py
# - adjust parameters in SIZE
# - compile the case
# - adjust parameters in run.sh
