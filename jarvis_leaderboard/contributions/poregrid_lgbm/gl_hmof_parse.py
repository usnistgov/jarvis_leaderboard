"""Stream-parse the hMOF zip (never writes the uncompressed JSON) -> compact npz with structures only.
Stored: id, lattice (3x3), atomic numbers, fractional coords. Sibling-task quantities in the records are NOT kept."""
import sys, json, zipfile, numpy as np, time
src, dst = sys.argv[1], sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
from pymatgen.core.periodic_table import Element
ZMAP = {}
def zof(s):
    if s not in ZMAP: ZMAP[s] = Element(s.strip()).Z
    return ZMAP[s]
dec = json.JSONDecoder()
def records(fh, chunk=1 << 22):
    buf = ""; started = False
    import codecs
    rd = codecs.getreader("utf-8")(fh)
    while True:
        data = rd.read(chunk)
        buf += data
        if not started:
            buf = buf.lstrip(); assert buf[0] == "["; buf = buf[1:]; started = True
        while True:
            buf = buf.lstrip(" ,\n\r\t")
            if not buf: break
            if buf[0] == "]": return
            try: obj, end = dec.raw_decode(buf)
            except json.JSONDecodeError:
                break                       # incomplete object: need more data
            yield obj; buf = buf[end:]
        if not data:
            assert buf.strip(" ,\n\r\t]") == "", "trailing garbage"; return
z = zipfile.ZipFile(src); fh = z.open(z.infolist()[0])
ids, lat, nat, Zs, xyz = [], [], [], [], []; keys = None; t0 = time.time(); ncart = 0
for i, r in enumerate(records(fh)):
    if keys is None:
        keys = sorted(r.keys()); print("record keys:", keys, "| atoms keys:", sorted(r["atoms"].keys()), flush=True)
        print("atoms meta:", {k: r["atoms"][k] for k in r["atoms"] if k not in ("coords", "elements", "lattice_mat")}, flush=True)
    a = r["atoms"]; L = np.asarray(a["lattice_mat"], np.float64); c = np.asarray(a["coords"], np.float64)
    if a.get("cartesian", False): c = c @ np.linalg.inv(L); ncart += 1
    ids.append(r["id"]); lat.append(L.astype(np.float32)); nat.append(len(c))
    Zs.append(np.array([zof(e) for e in a["elements"]], np.uint8)); xyz.append((c % 1.0).astype(np.float32))
    if i % 20000 == 0: print(i, round(time.time() - t0), flush=True)
    if limit and i + 1 >= limit: break
off = np.r_[0, np.cumsum(nat)].astype(np.int64)
np.savez_compressed(dst, ids=np.array(ids), lattice=np.stack(lat), offsets=off, Z=np.concatenate(Zs), frac=np.concatenate(xyz))
print("DONE n", len(ids), "atoms", int(off[-1]), "cartesian-converted", ncart, "max natoms", max(nat), "median", int(np.median(nat)), "sec", round(time.time() - t0), flush=True)
