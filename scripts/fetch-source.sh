#!/usr/bin/env bash
set -euo pipefail

# Fetch a versioned source tree into the current build directory.
package=$1
version=$2
source_dir="$package-$version"
case "$package" in
    opencv)
        url="https://github.com/opencv/opencv/archive/refs/tags/$version.tar.gz"
        required_file=CMakeLists.txt
        ;;
    ffmpeg)
        url="https://ffmpeg.org/releases/$source_dir.tar.bz2"
        required_file=configure
        ;;
    *) echo "Unknown source package: $package" >&2; exit 1 ;;
esac

if [[ -f "$source_dir/$required_file" ]]; then
    exit 0
elif [[ -e "$source_dir" ]]; then
    echo "Existing $source_dir is missing $required_file" >&2
    exit 1
fi

# A failed extraction must never look like a cached source tree on the next run.
staging=$(mktemp -d ./.fetch-source.XXXXXXXX)
trap 'rm -rf "$staging"' EXIT
for attempt in 1 2 3 4; do
    echo "Downloading $url (attempt $attempt/4)"
    mkdir "$staging/$attempt"
    if curl --fail --location --silent --show-error --connect-timeout 15 --max-time 300 \
            --output "$staging/archive" "$url" &&
        tar -xf "$staging/archive" -C "$staging/$attempt" &&
        [[ -f "$staging/$attempt/$source_dir/$required_file" ]]; then
        mv "$staging/$attempt/$source_dir" "$source_dir"
        exit 0
    fi
    if [[ $attempt -lt 4 ]]; then
        echo "Could not fetch a valid $source_dir archive, retrying..." >&2
        sleep "$((2 ** (attempt - 1)))"
    fi
done

echo "Failed to fetch a valid $source_dir archive from $url after 4 attempts" >&2
exit 1
