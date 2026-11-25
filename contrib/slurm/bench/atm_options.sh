# Shared d3/kang benchmark arguments (distances in Angstrom).
KC="cutoff 50.2021628 cn_cutoff 21.1670904"
rcut3=unused
case ${ATM:-0} in
  0) atm=off ;;
  1) atm=on
     rcut3=${RCUT3:-21.1670904}
     awk -v r="$rcut3" 'BEGIN {exit !(r ~ /^[0-9]+([.][0-9]+)?$/ && r+0 > 0 && r+0 <= 21.1670904)}' ||
       { echo "RCUT3 must be positive and <= 21.1670904" >&2; exit 2; }
     KC+=" three_body yes rcut3 $rcut3" ;;
  *) echo "ATM must be 0 or 1" >&2; exit 2 ;;
esac
atm_tag="atm_${atm}_rcut3_${rcut3}"
