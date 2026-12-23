#!/bin/sh
# CPU speed of every model on s01-s12 (s01/s02 warm up each voice and are left out of the figure)
cd "$(dirname "$0")/.."
mkdir -p runs/logs
ONLY=s01,s02,s03,s04,s05,s06,s07,s08,s09,s10,s11,s12
for m in $(python3 -c "import json; print(' '.join(k for k, v in json.load(open('models.json')).items() if 'run' in v))"); do
  cmd=$(python3 -c "import json,sys; print(json.load(open('models.json'))[sys.argv[1]]['run'])" $m | sed "s#runs/$m#runs/speed/$m#; s/--takes [0-9]*//")
  [ -f runs/speed/$m/take1/time.json ] || sh -c "$cmd --cpu --takes 1 --only $ONLY" > runs/logs/speed-$m.log 2>&1
done
