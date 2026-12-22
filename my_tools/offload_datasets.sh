#!/bin/bash
# Move datasets/fanii1/* (except the in-use toyblocks_r7) to the My Passport drive.
# Each one: copy, verify by checksum, then replace with a symlink so old paths keep working.
set -u
cd "$(dirname "$0")/.."
DST="/media/farhan/My Passport/physical-ai-datasets/fanii1"
LOG=logs_r7/offload.txt
mkdir -p "$DST"
for src in datasets/fanii1/*/; do
  src=${src%/}; n=$(basename "$src")
  [ "$n" = toyblocks_r7 ] && continue
  [ -L "$src" ] && continue
  echo "$(date '+%F %T') copy $n $(du -sh "$src" | cut -f1)" >> $LOG
  rsync -rt "$src/" "$DST/$n/" || { echo "FAILED copy $n" >> $LOG; exit 1; }
  diff=$(rsync -rc --dry-run --out-format='%n' "$src/" "$DST/$n/" | command grep -v '/$')
  [ -z "$diff" ] || { echo "FAILED verify $n: $diff" >> $LOG; exit 1; }
  a=$(find "$src" -type f | wc -l); b=$(find "$DST/$n" -type f | wc -l)
  [ "$a" = "$b" ] || { echo "FAILED count $n $a/$b" >> $LOG; exit 1; }
  rm -rf "$src" && ln -s "$DST/$n" "$src"
  echo "$(date '+%F %T') moved $n ($a files) free=$(df -h --output=avail . | tail -1)" >> $LOG
done
echo "$(date '+%F %T') OFFLOAD DONE" >> $LOG
