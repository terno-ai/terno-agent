#!/bin/bash
# Retry git push to cloudxlab with timeout handling
# SSH can hang indefinitely; this script retries with timeouts

REMOTE="origin"
BRANCH="${1:-master}"
MAX_ATTEMPTS=10
TIMEOUT=30

for i in $(seq 1 $MAX_ATTEMPTS); do
    echo "=== Attempt $i/$MAX_ATTEMPTS ==="

    echo "Pulling from $REMOTE $BRANCH (timeout ${TIMEOUT}s)..."
    timeout $TIMEOUT git pull $REMOTE "$BRANCH" 2>&1
    pull_exit=$?

    if [ $pull_exit -eq 124 ]; then
        echo "Pull timed out. Retrying..."
        continue
    elif [ $pull_exit -ne 0 ]; then
        echo "Pull failed (exit $pull_exit). Trying push anyway..."
    fi

    echo "Pushing to $REMOTE $BRANCH (timeout ${TIMEOUT}s)..."
    timeout $TIMEOUT git push $REMOTE "$BRANCH" 2>&1
    push_exit=$?

    if [ $push_exit -eq 0 ]; then
        echo "Push succeeded!"
        exit 0
    elif [ $push_exit -eq 124 ]; then
        echo "Push timed out. Retrying..."
    else
        echo "Push failed (exit $push_exit). Retrying..."
    fi

    sleep 2
done

echo "Failed after $MAX_ATTEMPTS attempts."
exit 1
