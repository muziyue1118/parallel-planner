"""Show two public memory snapshots using byte ranges, without mirroring the log."""
import hashlib
import json
import re
from urllib.request import Request, urlopen


URL = ("https://huggingface.co/bigscience/tr11-176B-logs/resolve/"
       "67ef5a3a19e97dd114efe55be55ffaca37683638/logs/main/main_log.txt")


def snapshot(start, step, mbs, gbs):
    size = 1572864
    request = Request(URL, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urlopen(request, timeout=30) as response:
        if not response.getheader("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError("Server returned an unexpected range")
        data = response.read(size)
    text = data.decode("utf-8", errors="replace")
    assert "using world size: 384, data-parallel-size: 8, tensor-model-parallel size: 4, pipeline-model-parallel size: 12" in text
    assert re.search(r"micro_batch_size [ .]+" + str(mbs) + r"\b", text)
    assert re.search(r"iteration\s+" + str(step) + r"/[^\n]*global batch size:\s+" + str(gbs) + r"\b", text)
    pattern = r"\[Rank (\d+)\] \(after " + str(step) + r" iterations\) memory \(MB\)[^\n]*?max allocated: ([\d.]+)"
    found = {int(k):float(v) for k, v in re.findall(pattern, text)}
    assert set(found) == {32 * i + j for i in range(12) for j in range(4)}
    return dict(offset=start, log_range_sha256=hashlib.sha256(data).hexdigest(),
                per_stage_max_mib=[max(found[32*i+j] for j in range(4)) for i in range(12)])


if __name__ == "__main__":
    print(json.dumps([snapshot(0, 1, 1, 192), snapshot(42000000, 21681, 2, 2048)], indent=2))
