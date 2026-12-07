#!/bin/sh
# 下载一次运行里已经传上来的结果 (运行没完也行): sh fetch.sh <run id> <目录>
run=$1; dir=$2
mkdir -p "$dir"
gh api "repos/dkjsiogu/gripper-sweeps/actions/runs/$run/artifacts?per_page=100" -q '.artifacts[]|[.id,.name]|@tsv' |
while IFS="$(printf '\t')" read id name; do
  [ -d "$dir/$name" ] && continue
  mkdir -p "$dir/$name" && gh api "repos/dkjsiogu/gripper-sweeps/actions/artifacts/$id/zip" > "$dir/$name.zip" &&
    (cd "$dir/$name" && unzip -q -o "../$name.zip") && rm "$dir/$name.zip"
done
ls "$dir" | wc -l
