#!/usr/bin/env bash
# Pull new phone takes from the attached iPhone into <data_dir>/phone_takes/.
#
#   tools/mac/pull_phone_takes.sh [--host HOST] [--device ID] [--remote-root DIR]
#                                 [--dry-run]
#
# What it does:
#   1. asks the Mac mini (`xcrun devicectl`) for the app container's
#      Recordings and Application Support listings;
#   2. compares take ids with those already under `data/phone_takes/<date>/`
#      on Linux and copies only takes with no local file yet — every schema
#      file of a new take (`.mov`, `.json`, `.pose.json`, `.diagnostics.json`);
#   3. copies the SwiftData store (`default.store`, plus `-shm`/`-wal`
#      sidecars when present) into a dated snapshot directory;
#   4. rsyncs the private staging tree `~/handstand-private/phone_takes/` to
#      the Linux data directory without `--delete`, leaving the phone
#      untouched (read-only devicectl copy-from commands only).
#
# The store snapshot lands in `<data_dir>/phone_takes/app_state/<today>/` and
# new takes in `<data_dir>/phone_takes/<YYYY-MM-DD>/`, derived from the take
# id's `YYYYMMDD-HHMMSS` prefix. A second pull with the same phone contents
# copies nothing new; the store snapshot for today is refreshed.
#
# Options:
#   --host HOST         Mac mini SSH host (default: $HANDSTAND_MAC_HOST or macmini)
#   --device ID         iPhone identifier/UDID/name (default: auto-select paired
#                       iOS device, or $HANDSTAND_PHONE_DEVICE)
#   --remote-root DIR   Staging dir relative to the Mac home
#                       (default: handstand-private/phone_takes)
#   --dry-run           List what would be pulled; copy nothing.
#
# Env: HANDSTAND_DATA (default /mnt/sharedOs/handstand-workspace/data),
#      HANDSTAND_MAC_HOST, HANDSTAND_PHONE_DEVICE.
set -euo pipefail

usage() { sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; }

die() { echo "pull_phone_takes: $*" >&2; exit 1; }

host="${HANDSTAND_MAC_HOST:-macmini}"
device="${HANDSTAND_PHONE_DEVICE:-}"
remote_root="handstand-private/phone_takes"
data_dir="${HANDSTAND_DATA:-/mnt/sharedOs/handstand-workspace/data}"
dry_run=0
bundle_id="com.nanoccsafe.handstand"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) host="${2:?--host needs a value}"; shift 2 ;;
        --device) device="${2:?--device needs a value}"; shift 2 ;;
        --remote-root) remote_root="${2:?--remote-root needs a value}"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

[[ "$remote_root" =~ ^[A-Za-z0-9._/-]+$ && "$remote_root" != /* && "$remote_root" != *..* ]] \
    || die "remote root must be a safe relative path under the Mac home: '$remote_root'"
[[ -z "$device" || "$device" =~ ^[A-Za-z0-9._:-]+$ ]] \
    || die "device identifier has unsupported characters: '$device'"

phone_dir="$data_dir/phone_takes"
pull_date="$(date +%F)"
[[ "$pull_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "unexpected date: '$pull_date'"

local_tmp="$(mktemp -d "${TMPDIR:-/tmp}/handstand_phone_takes.XXXXXX")"
trap 'rm -rf "$local_tmp"' EXIT

# --------------------------------------------------------------------------- #
# 1. Device discovery and container listing (read-only on the Mac/phone)
# --------------------------------------------------------------------------- #

remote_json() {
    # Run a read-only devicectl JSON command on the Mac; emit its JSON file.
    local json_path="$1"
    shift
    local args=""
    local arg
    for arg in "$@"; do
        args+=" $(printf '%q' "$arg")"
    done
    ssh "$host" "export PATH=\"/opt/homebrew/bin:\${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}\"; \
        tmp=\$(mktemp \"\${TMPDIR:-/tmp}/handstand_devicectl.XXXXXX\") || exit 1; \
        trap 'rm -f \"\$tmp\"' EXIT; \
        xcrun devicectl $args -q --json-output \"\$tmp\" --timeout 60 >/dev/null && cat \"\$tmp\"" \
        > "$json_path"
}

if [[ -z "$device" ]]; then
    echo "== discovering paired iPhone on $host"
    devices_json="$local_tmp/devices.json"
    remote_json "$devices_json" list devices \
        || die "xcrun devicectl list devices failed on $host"
    device="$(python3 - "$devices_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
devices = (payload.get("result") or {}).get("devices") or []
paired = [
    item
    for item in devices
    if (item.get("hardwareProperties") or {}).get("platform") == "iOS"
    and (item.get("connectionProperties") or {}).get("pairingState") == "paired"
]
if not paired:
    names = [
        (item.get("deviceProperties") or {}).get("name")
        or item.get("identifier")
        or "?"
        for item in devices
    ]
    print(
        "pull_phone_takes: no paired iOS device found (known: "
        + (", ".join(map(str, names)) or "none")
        + "); set HANDSTAND_PHONE_DEVICE",
        file=sys.stderr,
    )
    raise SystemExit(1)
paired.sort(
    key=lambda item: (item.get("connectionProperties") or {}).get("tunnelState")
    != "connected"
)
print(paired[0]["identifier"])
PY
)" || die "could not select an iPhone on $host (pass --device or set HANDSTAND_PHONE_DEVICE)"
fi
echo "== device: $device"

store_subdir="Library/Application Support"
recordings_subdir="$store_subdir/Recordings"
manifest_json="$local_tmp/recordings.json"
echo "== listing $bundle_id: $recordings_subdir on $device"
remote_json "$manifest_json" device info files --device "$device" \
    --domain-type appDataContainer --domain-identifier "$bundle_id" \
    --subdirectory "$recordings_subdir" \
    || die "devicectl device info files failed on $host for device $device"

store_manifest_json="$local_tmp/store_files.json"
echo "== listing $bundle_id: $store_subdir on $device"
remote_json "$store_manifest_json" device info files --device "$device" \
    --domain-type appDataContainer --domain-identifier "$bundle_id" \
    --subdirectory "$store_subdir" \
    || die "devicectl device info files failed on $host for $store_subdir"

store_components_csv="$(python3 - "$store_manifest_json" <<'PY'
import json
import pathlib
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
entries = (payload.get("result") or {}).get("files") or []
names: set[str] = set()
for entry in entries:
    if (entry.get("resources") or {}).get("isDirectory"):
        continue
    raw_name = entry.get("name")
    if not isinstance(raw_name, str) or not raw_name:
        raw_name = str(entry.get("relativePath") or "")
    name = pathlib.PurePosixPath(raw_name).name if raw_name else ""
    if name:
        names.add(name)
if "default.store" not in names:
    print(
        "pull_phone_takes: default.store is missing from the phone app container",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(
    ",".join(
        component
        for component in ("default.store", "default.store-shm", "default.store-wal")
        if component in names
    )
)
PY
)" || die "SwiftData store not found in $store_subdir on $device"
store_label="${store_components_csv//,/, }"

# --------------------------------------------------------------------------- #
# 2. Work out which takes are new (compared by take id)
# --------------------------------------------------------------------------- #

new_files="$local_tmp/new_files.tsv"
new_takes="$local_tmp/new_takes.tsv"
python3 - "$manifest_json" "$phone_dir" "$pull_date" "$new_files" "$new_takes" <<'PY'
import datetime as dt
import json
import pathlib
import re
import sys

manifest_path, phone_dir, pull_date, new_files_path, new_takes_path = sys.argv[1:]
SUFFIXES = (".diagnostics.json", ".pose.json", ".json", ".mov")
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TAKE_ID = re.compile(r"^(\d{4})(\d{2})(\d{2})-\d{6}(?:-\d+)?$")


def take_id_of(name: str) -> str | None:
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return None


def take_date(take_id: str) -> str:
    match = TAKE_ID.match(take_id)
    if match:
        try:
            return dt.date(*(int(part) for part in match.groups())).isoformat()
        except ValueError:
            pass
    return pull_date


with open(manifest_path, encoding="utf-8") as handle:
    payload = json.load(handle)
entries = (payload.get("result") or {}).get("files") or []
phone_takes: dict[str, list[str]] = {}
for entry in entries:
    if (entry.get("resources") or {}).get("isDirectory"):
        continue
    name = entry.get("name") or pathlib.PurePosixPath(
        str(entry.get("relativePath") or "")
    ).name
    if not isinstance(name, str) or not name:
        continue
    take_id = take_id_of(name)
    if take_id is None:
        continue
    if not SAFE_NAME.match(name):
        print(f"pull_phone_takes: unsafe phone file name: {name!r}", file=sys.stderr)
        raise SystemExit(1)
    phone_takes.setdefault(take_id, []).append(name)

local_ids: set[str] = set()
root = pathlib.Path(phone_dir)
if root.is_dir():
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if "app_state" in relative.parts or any(p.startswith(".") for p in relative.parts):
            continue
        take_id = take_id_of(path.name)
        if take_id is not None:
            local_ids.add(take_id)

new_ids = sorted(set(phone_takes) - local_ids)
with open(new_files_path, "w", encoding="utf-8") as files_handle:
    for take_id in new_ids:
        date_dir = take_date(take_id)
        for name in sorted(phone_takes[take_id]):
            files_handle.write(f"{date_dir}\t{name}\n")
with open(new_takes_path, "w", encoding="utf-8") as takes_handle:
    for take_id in new_ids:
        takes_handle.write(f"{take_id}\t{take_date(take_id)}\t{len(phone_takes[take_id])}\n")
print(f"phone takes: {len(phone_takes)} total, {len(local_ids)} already local, {len(new_ids)} new")
PY

copy_args=()
while IFS=$'\t' read -r date_dir name; do
    [[ -n "${date_dir:-}" ]] || continue
    copy_args+=("$date_dir" "$name")
done < "$new_files"

if [[ "$dry_run" -eq 1 ]]; then
    if [[ ${#copy_args[@]} -eq 0 ]]; then
        echo "== dry run: no new takes to copy"
    else
        new_take_count="$(wc -l < "$new_takes" | tr -d ' ')"
        echo "== dry run: would copy $(( ${#copy_args[@]} / 2 )) file(s) for $new_take_count take(s):"
        while IFS=$'\t' read -r take_id date_dir count; do
            [[ -n "${take_id:-}" ]] || continue
            echo "  $date_dir/$take_id ($count file(s))"
        done < "$new_takes"
    fi
    echo "== dry run: would pull store snapshot ($store_label) into $phone_dir/app_state/$pull_date/"
    exit 0
fi

# --------------------------------------------------------------------------- #
# 3. Copy new take files and the store snapshot into the Mac staging tree
# --------------------------------------------------------------------------- #

echo "== copying $(( ${#copy_args[@]} / 2 )) new file(s) and store snapshot on $host:$remote_root"
ssh "$host" bash -s -- "$device" "$remote_root" "$pull_date" "$store_components_csv" "${copy_args[@]}" <<'REMOTE'
set -euo pipefail
export PATH="/opt/homebrew/bin:${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}"

device="$1"
remote_root="$2"
pull_date="$3"
store_components_csv="$4"
shift 4
bundle_id="com.nanoccsafe.handstand"
recordings="Library/Application Support/Recordings"
stage="$HOME/$remote_root"

(( $# % 2 == 0 )) || { echo "pull_phone_takes: odd file argument count" >&2; exit 1; }
mkdir -p "$stage"

while (( $# >= 2 )); do
    date_dir="$1"
    name="$2"
    shift 2
    dest_dir="$stage/$date_dir"
    mkdir -p "$dest_dir"
    dest="$dest_dir/$name"
    if [[ -f "$dest" ]]; then
        echo "  staged: $date_dir/$name (already staged)"
        continue
    fi
    if ! xcrun devicectl device copy from --device "$device" \
        --domain-type appDataContainer --domain-identifier "$bundle_id" \
        --source "$recordings/$name" --destination "$dest" --timeout 120 >/dev/null; then
        rm -f "$dest"
        echo "pull_phone_takes: copy failed for $recordings/$name" >&2
        exit 1
    fi
    [[ -f "$dest" ]] || {
        echo "pull_phone_takes: no destination after copy: $dest" >&2
        exit 1
    }
    echo "  staged: $date_dir/$name"
done

snapshot_dir="$stage/app_state/$pull_date"
snapshot_tmp="$stage/app_state/.${pull_date}.tmp.$$"
rm -rf "$snapshot_tmp"
mkdir -p "$snapshot_tmp"
cleanup_snapshot() { rm -rf "$snapshot_tmp"; }
trap cleanup_snapshot EXIT

for component in default.store default.store-shm default.store-wal; do
    case ",$store_components_csv," in
        *",$component,"*) ;;
        *)
            if [[ "$component" == "default.store" ]]; then
                echo "pull_phone_takes: default.store is missing on the phone" >&2
                exit 1
            fi
            echo "  skipped: app_state/$pull_date/$component (not present on phone)"
            continue
            ;;
    esac
    dest="$snapshot_tmp/$component"
    if ! xcrun devicectl device copy from --device "$device" \
        --domain-type appDataContainer --domain-identifier "$bundle_id" \
        --source "Library/Application Support/$component" \
        --destination "$dest" --timeout 120 >/dev/null; then
        echo "pull_phone_takes: store copy failed for Library/Application Support/$component" >&2
        exit 1
    fi
    [[ -f "$dest" ]] || {
        echo "pull_phone_takes: no destination after store copy: $dest" >&2
        exit 1
    }
done

rm -rf "$snapshot_dir"
mv "$snapshot_tmp" "$snapshot_dir"
trap - EXIT
remote_store_label="${store_components_csv//,/, }"
echo "  staged: app_state/$pull_date ($remote_store_label)"
REMOTE

# --------------------------------------------------------------------------- #
# 4. Rsync the staging tree into the Linux data directory (never --delete)
# --------------------------------------------------------------------------- #

echo "== rsync $host:~/$remote_root/ -> $phone_dir/ (no --delete)"
mkdir -p "$phone_dir"
rsync -a "$host:~/$remote_root/" "$phone_dir/" || die "rsync from $host failed"

# Refresh today's snapshot: drop sidecars the phone no longer has so a stale
# -wal/-shm never sits beside the newly pulled default.store.
for component in default.store-shm default.store-wal; do
    case ",$store_components_csv," in
        *",$component,"*) ;;
        *) rm -f "$phone_dir/app_state/$pull_date/$component" ;;
    esac
done

# --------------------------------------------------------------------------- #
# 5. Print what was new
# --------------------------------------------------------------------------- #

echo "== summary"
new_count="$(wc -l < "$new_takes" | tr -d ' ')"
if [[ "$new_count" -eq 0 ]]; then
    echo "  new takes: 0 (all phone takes already present locally)"
else
    echo "  new takes: $new_count"
    while IFS=$'\t' read -r take_id date_dir count; do
        [[ -n "${take_id:-}" ]] || continue
        echo "    $date_dir/$take_id ($count file(s))"
    done < "$new_takes"
fi
echo "  store snapshot: app_state/$pull_date ($store_label)"
[[ -f "$phone_dir/app_state/$pull_date/default.store" ]] \
    || die "missing local store component: app_state/$pull_date/default.store"
for component in default.store-shm default.store-wal; do
    case ",$store_components_csv," in
        *",$component,"*)
            [[ -f "$phone_dir/app_state/$pull_date/$component" ]] \
                || die "missing local store component: app_state/$pull_date/$component"
            ;;
    esac
done
while IFS=$'\t' read -r date_dir name; do
    [[ -n "${date_dir:-}" ]] || continue
    [[ -f "$phone_dir/$date_dir/$name" ]] \
        || die "missing local take file: $date_dir/$name"
done < "$new_files"
