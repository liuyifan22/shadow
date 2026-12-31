"""Parquet shard writer for shadownet/gen.py.

Layout under `dest`:
  <split>/<source>/<tag>-<k>.parquet   rows of complete units (one split/source per shard)
  manifests/<tag>.jsonl               one line per committed shard: path, rows, bytes, complete `units`,
                                      `partial_units` (failed mid-way; their rows are ignored by readers)
A shard is closed at ~SHARD_BYTES (only at unit boundaries), verified (row count from the parquet footer)
and only then recorded in the manifest, so readers (shadownet/predictor/data.py) only see complete shards
and complete units. Shards are written to `<final>.tmp` and renamed, or, with `stage` set (e.g. a fast
local disk), written there, copied to `dest`, verified and the local copy removed.
"""
import json
import os
import shutil
import socket
import time

import pyarrow as pa
import pyarrow.parquet as pq

SHARD_BYTES = 1 << 30
ROW_GROUP = 64

SCHEMA = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("split", pa.string()), ("scene", pa.string()),
    ("room_type", pa.string()), ("unit", pa.string()), ("view", pa.int32()), ("lighting", pa.int32()),
    ("rgb", pa.binary()), ("albedo", pa.binary()), ("depth", pa.binary()), ("normal", pa.binary()),
    ("instance", pa.binary()), ("mask", pa.binary()), ("shadows", pa.list_(pa.binary())),
    ("n_lights", pa.int8()), ("meta", pa.string()),
    ("hdr", pa.binary()), ("hdr_lights", pa.list_(pa.binary())),  # optional (null unless --hdr)
])


def row_bytes(row):
    """Encoded size of a row: binary columns plus every element of list<binary> columns."""
    n = 0
    for v in row.values():
        if isinstance(v, bytes):
            n += len(v)
        elif isinstance(v, list) and v and isinstance(v[0], bytes):
            n += sum(len(b) for b in v)
    return n


class ShardWriter:
    def __init__(self, worker_tag, dest, stage=None):
        self.tag, self.dest = worker_tag, os.path.abspath(dest)
        self.stage = os.path.join(stage, worker_tag) if stage else None
        if self.stage:
            os.makedirs(self.stage, exist_ok=True)
        self.k = self._next_index()
        self.rows, self.bytes, self.units, self.partial, self.cur_unit = [], 0, set(), set(), None
        self.writer, self.path, self.final, self.n_written, self.shard_bytes = None, None, None, 0, 0
        self.cur_key = None
        os.makedirs(os.path.join(self.dest, "manifests"), exist_ok=True)

    def _next_index(self):
        mf = os.path.join(self.dest, "manifests", f"{self.tag}.jsonl")
        if not os.path.exists(mf):
            return 0
        with open(mf) as f:
            return sum(1 for _ in f)

    def add(self, row):
        key = (row["split"], row["source"])
        if self.cur_key is not None and key != self.cur_key:
            self.close_shard()  # only happens at unit boundaries: a unit has one split/source
        self.cur_key = key
        self.rows.append(row)
        self.bytes += row_bytes(row)
        self.cur_unit = row["unit"]
        if len(self.rows) >= ROW_GROUP:
            self._flush()

    def end_unit(self, unit):
        """Call after the last row of a unit: shards only close at unit boundaries, so a unit
        listed in a manifest's `units` is complete."""
        self.units.add(unit); self.cur_unit = None
        if self.shard_bytes + self.bytes >= SHARD_BYTES:
            self.close_shard()

    def abort_unit(self, unit):
        """A unit failed: drop unflushed rows; rows already written are listed as partial
        (readers keep only rows whose unit is in the manifest's `units`)."""
        self.rows = [r for r in self.rows if r["unit"] != unit]
        self.bytes = sum(row_bytes(r) for r in self.rows)
        self.partial.add(unit); self.cur_unit = None

    def _flush(self):
        if not self.rows:
            return
        if self.writer is None:
            split, source = self.cur_key
            ddir = os.path.join(self.dest, split, source)
            os.makedirs(ddir, exist_ok=True)
            name = f"{self.tag}-{self.k:05d}.parquet"
            self.final = os.path.join(ddir, name)
            self.path = os.path.join(self.stage, name) if self.stage else self.final + ".tmp"
            self.writer = pq.ParquetWriter(self.path, SCHEMA, compression="zstd", compression_level=3)
        tbl = pa.Table.from_pylist(self.rows, schema=SCHEMA)
        self.writer.write_table(tbl, row_group_size=ROW_GROUP)
        self.n_written += len(self.rows); self.shard_bytes += self.bytes
        self.rows, self.bytes = [], 0

    def _verify(self, path):
        n = pq.read_metadata(path).num_rows
        if n != self.n_written:
            raise IOError(f"verify failed: rows {n} vs {self.n_written}")

    def close_shard(self):
        self._flush()
        if self.writer is None:
            return
        self.writer.close()
        final = self.final
        if self.stage:
            for attempt in range(5):
                try:
                    shutil.copyfile(self.path, final + ".tmp")
                    os.replace(final + ".tmp", final)
                    self._verify(final)
                    if os.path.getsize(final) != os.path.getsize(self.path):
                        raise IOError("verify failed: size mismatch")
                    break
                except Exception as e:  # transient network-FS error: retry, keep the staged copy until verified
                    print(f"[shards] copy retry {attempt}: {e}", flush=True)
                    time.sleep(30)
            else:
                raise IOError(f"could not move {self.path}")
            os.remove(self.path)
        else:
            self._verify(self.path)
            os.replace(self.path, final)
        with open(os.path.join(self.dest, "manifests", f"{self.tag}.jsonl"), "a") as f:
            f.write(json.dumps({"shard": final, "rows": self.n_written, "bytes": os.path.getsize(final),
                                "units": sorted(self.units), "partial_units": sorted(self.partial),
                                "host": socket.gethostname(), "time": time.time()}) + "\n")
        print(f"[shards] {final} rows {self.n_written} {os.path.getsize(final)/1e6:.0f} MB", flush=True)
        self.k += 1
        self.writer, self.path, self.final, self.n_written, self.shard_bytes = None, None, None, 0, 0
        self.units, self.partial = set(), set()


def done_units(dest):
    """Units recorded as complete in any manifest under dest."""
    out = set()
    md = os.path.join(dest, "manifests")
    if not os.path.isdir(md):
        return out
    for fn in os.listdir(md):
        if fn.endswith(".jsonl"):
            with open(os.path.join(md, fn)) as f:
                for line in f:
                    try:
                        out.update(json.loads(line)["units"])
                    except Exception:
                        pass
    return out
