#!/usr/bin/env bash
# Host-side, no device access. CATLASS revision 4de8fe570a184d55f45787cdd807884458291297.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
headers=$(cd "${CATLASS_ROOT:?set CATLASS_ROOT to the checked-out header tree}" && pwd -P)
out="$root/netinfer/w8.so"
image=quay.io/ascend/vllm-ascend@sha256:d1e08b0bf3d85124c20a253adfa9d8ff10754367c432fd1e8cfb27bd8a8e070e
[[ ! -e "$out" ]] || { echo "Output already exists at $out" >&2; exit 1; }
tmp=$(mktemp -d "$root/netinfer/.build-XXXXXX")
trap 'rm -f "$tmp/w8.so"; rmdir "$tmp"' EXIT
python3 - "$headers" <<'PY'
import hashlib
import sys
from pathlib import Path

base = Path(sys.argv[1])
digest = hashlib.sha256()
for p in sorted((base / "include").rglob("*")):
    if p.is_file():
        digest.update(p.relative_to(base).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
if digest.hexdigest() != "be241d305e0feb35b5ee6994996860960a087e20a0a3fbbe2dd67eb786deebb7":
    raise SystemExit("Expected the CATLASS include tree at 4de8fe570a")
PY
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=2g,mode=1777 \
    -v "$root/native:/source:ro" -v "$headers/include:/headers:ro" -v "$tmp:/out" -w /tmp \
    "$image" bash -ec '
    a=$ASCEND_HOME_PATH
    exec bisheng -xasc -fPIC -shared -O3 -std=gnu++17 --npu-arch=dav-2201 -DCATLASS_ARCH=2201 \
        -I/headers -I"$a"/include -I"$a"/pkg_inc -I"$a"/pkg_inc/runtime \
        -I"$a"/asc/include -I"$a"/asc/include/adv_api -I"$a"/asc/include/impl -I"$a"/asc/include/interface \
        -I"$a"/tools/tikcpp/tikcfw -I"$a"/tools/tikcpp/tikcfw/impl -I"$a"/tools/tikcpp/tikcfw/interface \
        -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
        -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-dcci-insert-for-scalar=false \
        -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value -Wno-unused-command-line-argument \
        /source/w8.cpp -L"$a"/lib64 -lascendcl -lruntime -lc_sec -o /out/w8.so'
mv "$tmp/w8.so" "$out"
sha256sum "$out"
