#!/usr/bin/env bash
# Download COCO val2014 images needed by an annotation file in parallel.
set -euo pipefail
LIST=${1:-prelim/../coco_images_needed.txt}
OUTDIR=${2:-prelim/coco_images}
JOBS=${JOBS:-16}
mkdir -p "$OUTDIR"
fetch() {
  name="$1"
  [ -s "$OUTDIR/$name" ] && return 0
  for try in 1 2 3 4 5; do
    curl -sL --max-time 120 -o "$OUTDIR/$name.part" "http://images.cocodataset.org/val2014/$name" && \
      mv "$OUTDIR/$name.part" "$OUTDIR/$name" && return 0
    sleep 3
  done
  echo "FAILED $name" >> "$OUTDIR/_failed.txt"
}
export -f fetch
export OUTDIR
cut -d, -f1 "$LIST" | xargs -P "$JOBS" -I{} bash -c 'fetch "$@"' _ {}
