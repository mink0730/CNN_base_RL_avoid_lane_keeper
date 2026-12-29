#!/bin/sh
# Start sonar_server and avoid_drive --sonar-ipc together; one Ctrl+C (or the time limit)
# stops both.
#
#   ./run_avoid.sh                  ccw, 40 s, no log / pictures
#   ./run_avoid.sh cw               other direction
#   ./run_avoid.sh ccw --seconds 90 extra avoid_drive options override the defaults
#   ./run_avoid.sh ccw --log run.csv --save-every 15   keep the CSV log and save pictures
cd "$(dirname "$0")" || exit 1

DIRECTION=ccw
case "$1" in
    ccw|cw) DIRECTION=$1; shift ;;
esac
# Later options on the command line win.
DEFAULTS="--unit 4 --policy avoid.bin --sonar-range 0.5 --seconds 40 --log /dev/null"

./sonar_server > sonar_server.log 2>&1 &
server=$!
stop_server() {
    kill -TERM "$server" 2>/dev/null       # sonar_server stops cleanly on SIGTERM
    wait "$server" 2>/dev/null
}
trap 'stop_server; exit 1' TERM HUP
trap ':' INT                                # Ctrl+C: avoid_drive stops the car, then we clean up

# Wait (up to 3 s) until the server has registered its name.
i=0
while [ ! -e /dev/name/local/raspbot_sonar ]; do
    if ! kill -0 "$server" 2>/dev/null || [ $i -ge 3 ]; then
        echo "sonar_server did not start:"; cat sonar_server.log
        stop_server
        exit 1
    fi
    sleep 1
    i=$((i + 1))
done

# shellcheck disable=SC2086
./avoid_drive "$DIRECTION" $DEFAULTS "$@" --sonar-ipc
status=$?
stop_server
echo "sonar_server stopped"
exit $status
