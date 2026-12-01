#!/bin/bash -l

DATE="$(date +%F_%H-%M-%S)"

echo "Name of the folder to copy: "
read TARGET_FOLDER
echo "Name of the new folder to create: "
read FOLDER
echo "Creating new folder '$FOLDER' from '$TARGET_FOLDER'..."
echo "Name of the simulation in the folder to copy: "
read NAME_OLD
echo "Name of the simulation in the folder to generate:"
read NAME
echo "Resolution of the simulation to copy: "
read old_res
echo "Resolution of the simulation to create: "
read new_res

mkdir $FOLDER/

cp $TARGET_FOLDER/a_preproc.sh $FOLDER/
cp $TARGET_FOLDER/b_run.sh $FOLDER/
cp $TARGET_FOLDER/c_python_run.sh $FOLDER/
cp $TARGET_FOLDER/d_clean_case.sh $FOLDER/

cp -r $TARGET_FOLDER/compile/ $FOLDER
cp -r $TARGET_FOLDER/scripts/ $FOLDER
rm $FOLDER/compile/$NAME_OLD.f
mv $FOLDER/compile/$NAME_OLD.usr $FOLDER/compile/$NAME.usr

cp $TARGET_FOLDER/$NAME_OLD.par $FOLDER/
mv $FOLDER/$NAME_OLD.par $FOLDER/$NAME.par
cp $TARGET_FOLDER/$NAME_OLD.box $FOLDER/
mv $FOLDER/$NAME_OLD.box $FOLDER/$NAME.box
cp $TARGET_FOLDER/$NAME_OLD.his $FOLDER/
mv $FOLDER/$NAME_OLD.his $FOLDER/$NAME.his
sed -i '6,$d' $FOLDER/$NAME.his


mkdir $FOLDER/data/
mkdir $FOLDER/output/
mkdir $FOLDER/logfiles/
mkdir $FOLDER/postprocess/

touch $FOLDER/README.md 
STRING="Folder case automatically generated from \"$TARGET_FOLDER\" on ${DATE}."
sed -i "1s|.*|$STRING|" "$FOLDER/README.md"

if [ $old_res -ne $new_res ]
then
    sed -i "s/-${old_res}/-${new_res}/g" $FOLDER/$NAME.box

    cd "$FOLDER/compile"
    sed -i "s/res = ${old_res}/res = ${new_res}/g" $NAME.usr
    sed -i "s/lx = ${old_res}/lx = ${new_res}/g" $NAME.usr
    sed -i "s/lz = ${old_res}/lz = ${new_res}/g" $NAME.usr
    sed -i "s/${old_res}, ${old_res}, ${old_res}/${new_res}, ${new_res}, ${new_res}/g" $NAME.usr
    sed -i "s/$NAME_OLD/$NAME/g" compile_script
    sed -i "s/lelg=${old_res}/lelg=${new_res}/g" SIZE  

    cd ../scripts
    sed -i "s/_${old_res}/_${new_res}/g" time_average.py
    sed -i "s/n=${old_res}/n=${new_res}/g" time_average.py
    sed -i "s/${old_res}/${new_res}/g" points_to_nc.py

fi

echo "New case created."

# The following will NOT be fixed by this script!
# - adjust and run write_points.py
# - adjust parameters in SIZE
# - compile the case
# - adjust parameters in run.sh





