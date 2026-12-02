#!/usr/bin/env bash
# Run inside each exact candidate digest; library package suffixes vary by ABI.
set -euo pipefail
export LC_ALL=C
dpkg-query -W -f='${db:Status-Status} ${binary:Package} ${Version}\n' ffmpeg 'libx264-*' 'libx265-*' |
    awk '
        $1 != "installed" { next }
        $2 == "ffmpeg" { ffmpeg = 1 }
        $2 ~ /^libx264-[0-9]+(:[^ ]+)?$/ { x264 = 1 }
        $2 ~ /^libx265-[0-9]+(:[^ ]+)?$/ { x265 = 1 }
        $2 == "ffmpeg" || $2 ~ /^libx26[45]-[0-9]+(:[^ ]+)?$/ { print "  " $2 "=" $3 }
        END {
            if (!ffmpeg || !x264 || !x265) {
                print "Missing installed ffmpeg, x264 or x265 runtime package" > "/dev/stderr"
                exit 1
            }
        }
    '
