#!/usr/bin/env bash
# pause | unpause | status  -- only containers of the CLM-Urban image used by this project
act=${1:-status}
ids=$(docker ps -q --filter ancestor=envdes/clmu-app:1.1)
n=$(echo $ids | wc -w)
case $act in
  pause)   [ $n -gt 0 ] && docker pause $ids > /dev/null; echo "paused $n";;
  unpause) p=$(docker ps -q --filter ancestor=envdes/clmu-app:1.1 --filter status=paused); [ -n "$p" ] && docker unpause $p > /dev/null; echo "unpaused $(echo $p | wc -w)";;
esac
docker ps --filter ancestor=envdes/clmu-app:1.1 --format '{{.Status}}' | sed 's/ [0-9].*//; s/(Paused)/paused/' | sort | uniq -c
