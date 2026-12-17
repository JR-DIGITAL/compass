#!/bin/bash
# rss_watch.sh <limit_GB> <cmd...>: run cmd, kill it (own PID only) if its RSS exceeds the limit.
LIM=$(( $1 * 1024 * 1024 )); shift
"$@" &
PID=$!
while kill -0 $PID 2>/dev/null; do
  RSS=$(ps -o rss= -p $PID 2>/dev/null | tr -d ' ')
  if [ -n "$RSS" ] && [ "$RSS" -gt "$LIM" ]; then echo "RSS $RSS kB > limit, killing $PID" >&2; kill $PID; fi
  sleep 5
done
wait $PID
