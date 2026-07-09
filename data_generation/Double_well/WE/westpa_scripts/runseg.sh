#!/bin/bash

if [ -n "$SEG_DEBUG" ] ; then
  set -x
  env | sort
fi

cd $WEST_SIM_ROOT
mkdir -pv $WEST_CURRENT_SEG_DATA_REF
cd $WEST_CURRENT_SEG_DATA_REF

#ln -sv $WEST_SIM_ROOT/common_files/ALA_imp.prmtop ALA.prmtop
#ln -sv $WEST_SIM_ROOT/common_files/gamd-restart.dat .

if [ "$WEST_CURRENT_SEG_INITPOINT_TYPE" = "SEG_INITPOINT_CONTINUES" ]; then
  sed "s/RAND/$WEST_RAND16/g" $WEST_SIM_ROOT/common_files/westpa_MB.py > westpa_MB.py
  cp  $WEST_PARENT_DATA_REF/final.dat ./final.dat
elif [ "$WEST_CURRENT_SEG_INITPOINT_TYPE" = "SEG_INITPOINT_NEWTRAJ" ]; then
  sed "s/RAND/$WEST_RAND16/g" $WEST_SIM_ROOT/common_files/westpa_MB.py > westpa_MB.py
  cp  $WEST_PARENT_DATA_REF ./final.dat
fi

export CUDA_DEVICES=(`echo $CUDA_VISIBLE_DEVICES_ALLOCATED | tr , ' '`)
export CUDA_VISIBLE_DEVICES=${CUDA_DEVICES[$WM_PROCESS_INDEX]}

echo "RUNSEG.SH: CUDA_VISIBLE_DEVICES_ALLOCATED = " $CUDA_VISIBLE_DEVICES_ALLOCATED
echo "RUNSEG.SH: WM_PROCESS_INDEX = " $WM_PROCESS_INDEX
echo "RUNSEG.SH: CUDA_VISIBLE_DEVICES = " $CUDA_VISIBLE_DEVICES

#while ! grep -q "Final Performance Info" seg.log; do
python westpa_MB.py --total-ps 100 --dt-fs 2 --output-interval-steps 500
#done

RMSD=traj.dat
#RG=psi.dat
#COMMAND="         parm ALA.prmtop\n"
#COMMAND="${COMMAND} trajin $WEST_CURRENT_SEG_DATA_REF/parent.rst\n"
#COMMAND="${COMMAND} trajin $WEST_CURRENT_SEG_DATA_REF/seg.nc\n"
#COMMAND="${COMMAND} reference $WEST_SIM_ROOT/common_files/chignolin.pdb\n"
#COMMAND="${COMMAND} dihedral phi :1@C :2@N :2@CA :2@C  out $RMSD \n"
#COMMAND="${COMMAND} dihedral psi :2@N :2@CA :2@C :3@N out $RG  \n"
#COMMAND="${COMMAND} go\n"

#echo -e $COMMAND | $CPPTRAJ
#cat $RMSD > rmsd.dat
#cat $RG > rg.dat
#paste <(cat phi.dat | tail -n +2 | awk {'print $2'}) <(cat psi.dat | tail -n +2 | awk {'print $2'})>$WEST_PCOORD_RETURN
paste <(awk '!/^#/ {print $3}' traj.dat) <(awk '!/^#/ {print $4}' traj.dat) > $WEST_PCOORD_RETURN
#cat $TEMP | tail -n +2 | awk '{print $2}' > $WEST_PCOORD_RETURN
#paste <(cat $TEMP | tail -n 1 | awk {'print $2'}) <(cat $RG | tail -n 1 | awk {'print $2'})>$WEST_PCOORD_RETURN
#cat $TEMP >pcoord.dat
# Clean up
#rm -f $TEMP md.in seg.nfo seg.pdb
