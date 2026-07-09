#!/bin/bash

if [ -n "$SEG_DEBUG" ] ; then
  set -x
  env | sort
fi

cd $WEST_SIM_ROOT

#RMSD=$(mktemp)
#RG=$(mktemp)

#COMMAND="parm $WEST_SIM_ROOT/common_files/ALA.prmtop \n"
#COMMAND="${COMMAND} trajin $WEST_STRUCT_DATA_REF \n"
#COMMAND="${COMMAND} reference $WEST_SIM_ROOT/common_files/chignolin.pdb \n"
#COMMAND="${COMMAND} dihedral phi :1@C :2@N :2@CA :2@C out $RMSD \n"
#COMMAND="${COMMAND} dihedral psi :2@N :2@CA :2@C :3@N out $RG\n"
#COMMAND="${COMMAND} go"

#echo -e "${COMMAND}" | $CPPTRAJ

#cat $DIST | tail -n +2 | awk '{print $2}' > $WEST_PCOORD_RETURN
#paste <(cat $RMSD | tail -n 1 | awk {'print $2'}) <(cat $RG | tail -n 1 | awk {'print $2'})>$WEST_PCOORD_RETURN
#rm $DIST
awk 'NF>=2 && $1 !~ /^#/ {print $1, $2; exit}' bstates.dat > "$WEST_PCOORD_RETURN"
#paste <(awk '!/^#/ {print $1}' bstates.dat) <(awk '!/^#/ {print $2}' bstates.dat) > $WEST_PCOORD_RETURN

if [ -n "$SEG_DEBUG" ] ; then
  head -v $WEST_PCOORD_RETURN
fi
