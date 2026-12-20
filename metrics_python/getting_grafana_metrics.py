"""지정한 구간의 Prometheus 지표를 분석용 1초 wide CSV로 저장한다 (Python 3.8+, pandas 필요).

result/metrics_<시작>_<끝>_1s.csv : 행 = 1초(KST), 열 = series
  - gauge            → 그 1초의 마지막 값                       (metric{labels})
  - counter(_total)  → 초당 증가량                               (metric{labels}:rate)
  - histogram        → 초당 관측 수·구간 평균 (_count/_sum 차분) (base{labels}:rate, :mean)
  - bucket·_created·런타임 내부 지표는 빼고, node는 CPU 비유휴 비율·메모리·load만 남긴다
  - 값이 없는 초는 비워 둔다 (수집이 빠진 구간이 그대로 보인다)

원본(long) CSV는 기본으로 만들지 않는다 (main의 주석 처리된 부분). 필요한 series만 메모리에 모아 바로 변환한다.
원본이 필요하면 Prometheus에 그대로 남아 있다 (retention 범위 안).
"""
import argparse
import json
import os
import re
import sys
import tempfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit("pandas가 필요합니다 (pip install pandas)")

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
KST = timezone(timedelta(hours=9), "KST")  # 한국은 서머타임이 없어 고정 오프셋으로 충분
MS = timedelta(milliseconds=1)

# ---- 저장 대상 필터 ----
DROP_PREFIX = ("http_", "python_", "process_", "go_", "promhttp_", "scrape_samples", "scrape_series")
DROP_SUFFIX = ("_bucket", "_created")
# node-exporter는 series가 많아서 실험에 쓰는 것만 남긴다
NODE_KEEP = re.compile(r"node_(load1|memory_MemAvailable_bytes|memory_MemTotal_bytes|cpu_seconds_total)$")
# 서버에서 먼저 걸러 전송량을 줄인다. node 세부 필터는 RE2에 lookahead가 없어 Python(keep_metric)에서 한다.
_DROP_RE = "(" + "|".join(DROP_PREFIX) + ").*|.*(" + "|".join(DROP_SUFFIX) + ")"
DEFAULT_MATCH = '{job=~"vllm|dcgm|node",__name__!~"' + _DROP_RE + '"}'
# series 구분에 의미 없는 라벨 (값이 고정이거나 컨테이너마다 바뀜)
DROP_LABELS = {"instance", "hostname", "UUID", "pci_bus_id", "device", "modelName",
               "DCGM_FI_DRIVER_VERSION", "model_name", "engine", "Hostname"}
CPU_METRIC = "node_cpu_seconds_total"


def keep_metric(name):
    if name.startswith(DROP_PREFIX) or name.endswith(DROP_SUFFIX):
        return False
    return not name.startswith("node_") or bool(NODE_KEEP.match(name))


def wide_column(metric, labels):
    keep = {k: v for k, v in labels.items() if k not in DROP_LABELS}
    inner = ",".join(f"{k}={keep[k]}" for k in sorted(keep))
    return f"{metric}{{{inner}}}" if inner else metric


# ---- 인자 ----
def parse_time(value):
    """20261209170500 (KST). 시간대를 붙인 ISO 형식(…+09:00, …Z)도 받는다."""
    try:
        if re.fullmatch(r"\d{14}", value):
            stamp = datetime.strptime(value, "%Y%m%d%H%M%S")
        else:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=KST)  # 실행 환경 시간대와 무관하게 KST로 해석
        return stamp.astimezone(timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError("예: 20261209170500 (KST)")


def positive_minutes(value):
    minutes = float(value)
    if minutes <= 0:
        raise argparse.ArgumentTypeError("0보다 커야 합니다.")
    return minutes


def kst(stamp, compact=False):
    stamp = stamp.astimezone(KST)
    return stamp.strftime("%Y%m%d%H%M%S") if compact else stamp.isoformat(timespec="seconds")


def to_ms(stamp, ceil=False):
    # 정수 ms로 다뤄야 float 오차 없이 경계를 비교할 수 있다.
    delta = stamp - EPOCH
    return -((-delta) // MS) if ceil else delta // MS


# ---- 조회 ----
def query(base_url, expr, at_ms, timeout):
    params = urlencode({"query": expr, "time": f"{at_ms / 1000:.3f}"})
    try:
        with urlopen(f"{base_url.rstrip('/')}/api/v1/query?{params}", timeout=timeout) as response:
            payload = json.load(response)
    except HTTPError as error:
        # 400/422 응답 본문에 실제 원인이 들어 있다.
        with error:
            try:
                payload = json.load(error)
            except ValueError:
                raise OSError(f"HTTP {error.code} {error.reason}") from None
    if payload.get("status") != "success":
        raise ValueError(f"Prometheus 오류({payload.get('errorType')}): {payload.get('error')}")
    for warning in payload.get("warnings", []):
        print(f"Prometheus 경고: {warning}", file=sys.stderr)
    return payload["data"]["result"]


def fetch_chunk(args, lo, hi):
    """(lo, hi] 구간을 조회해 [(key, ms 목록, 값 목록)]과 지표 이름 집합들을 돌려준다. 스레드에서 실행된다."""
    # +1ms: Prometheus 3.x(왼쪽 열림)와 2.x(양쪽 닫힘) 어느 쪽이든 (lo, hi]를 덮는다.
    expr = f"{args.match}[{hi - lo + 1}ms]"
    blocks, seen, histograms = [], set(), set()
    for series in query(args.prometheus, expr, hi, args.timeout):
        labels = dict(series["metric"])
        name = labels.pop("__name__")
        if "histograms" in series:
            histograms.add(name)
        if not keep_metric(name):
            continue
        ms, vals = [], []
        for timestamp, value in series.get("values", []):
            t = round(float(timestamp) * 1000)
            if lo < t <= hi:
                ms.append(t)
                vals.append(float(value))  # "NaN", "+Inf"도 float()로 처리된다
        if ms:
            mode = labels.get("mode", "") if name == CPU_METRIC else ""
            blocks.append(((name, wide_column(name, labels), mode), ms, vals))
            seen.add(name)
    return blocks, seen, histograms


def iter_chunks(start_ms, end_ms, step):
    lo = start_ms - 1  # 청크는 (lo, hi]. 첫 청크만 start를 포함하도록 1ms 당긴다.
    while lo < end_ms:
        hi = min(lo + step, end_ms)
        yield lo, hi
        lo = hi


def fetch_all(args, start_ms, end_ms):
    """전 구간을 청크 단위로 병렬 조회해 series별로 모은다."""
    step = max(1, int(args.chunk * 60_000))
    store = defaultdict(lambda: ([], []))  # key → (ms 목록, 값 목록)
    seen, histograms = set(), set()

    def drain(future):
        blocks, s, h = future.result()
        seen.update(s)
        histograms.update(h)
        for key, ms, vals in blocks:
            times, values = store[key]
            times.extend(ms)
            values.extend(vals)

    # 동시에 떠 있는 청크 수를 workers*2로 묶어 메모리를 제한한다.
    pending = deque()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            for lo, hi in iter_chunks(start_ms, end_ms, step):
                pending.append(pool.submit(fetch_chunk, args, lo, hi))
                if len(pending) >= args.workers * 2:
                    drain(pending.popleft())
            while pending:
                drain(pending.popleft())
        finally:
            for future in pending:  # 실패 시 아직 시작 안 한 청크는 버린다.
                future.cancel()
    return store, seen, histograms


# ---- 1초 wide 변환 ----
def to_long(store):
    parts = [
        pd.DataFrame({"ms": np.asarray(ms, dtype="int64"), "value": np.asarray(vals, dtype="float64"),
                      "metric": metric, "col": col, "mode": mode})
        for (metric, col, mode), (ms, vals) in store.items()
    ]
    df = pd.concat(parts, ignore_index=True)
    df["t"] = pd.to_datetime(df["ms"], unit="ms", utc=True)
    df["sec"] = df["t"].dt.floor("s")
    return df.sort_values("t", kind="stable")


def gauge_frame(df):
    return df.pivot_table(index="sec", columns="col", values="value", aggfunc="last")


def counter_frame(df):
    # 초당 증가량. 재시작으로 값이 줄면 그 구간은 비운다
    g = df.groupby("col")
    dv = g["value"].diff()
    df = df.assign(rate=(dv / g["t"].diff().dt.total_seconds()).where(dv >= 0))
    return df.pivot_table(index="sec", columns="col", values="rate", aggfunc="last").add_suffix(":rate")


def histogram_frames(df):
    df = df.assign(base=df["col"].str.replace(r"_(sum|count)(\{|$)", r"\2", regex=True),
                   kind=df["metric"].str.rsplit("_", n=1).str[1])
    wide = df.pivot_table(index=["sec", "base"], columns="kind", values="value", aggfunc="last")
    wide = wide.reindex(columns=["sum", "count"]).reset_index().sort_values("sec")
    d = wide.groupby("base")[["sum", "count"]].diff()
    dt = wide.groupby("base")["sec"].diff().dt.total_seconds()
    ok = d["count"] >= 0
    wide["rate"] = (d["count"] / dt).where(ok)
    wide["mean"] = (d["sum"] / d["count"]).where(ok & (d["count"] > 0))
    return [wide.pivot_table(index="sec", columns="base", values=k, aggfunc="last").add_suffix(f":{k}")
            for k in ("rate", "mean")]


def cpu_frame(df):
    # node CPU는 코어×모드 series가 수백 개라 "비유휴 비율" 한 열로 합친다
    tot = df.groupby(["t", "sec"])["value"].sum()
    idle = df[df["mode"] == "idle"].groupby(["t", "sec"])["value"].sum()
    s = pd.DataFrame({"tot": tot, "idle": idle}).reset_index().sort_values("t")
    busy = 1 - s["idle"].diff() / s["tot"].diff()
    return pd.DataFrame({"node_cpu_busy_ratio": busy.values}, index=s["sec"]).groupby(level=0).last()


def to_wide(df):
    is_cpu = df["metric"].eq(CPU_METRIC)
    is_total = df["metric"].str.endswith("_total") & ~is_cpu
    is_hist = df["metric"].str.endswith(("_sum", "_count")) & ~is_total & ~is_cpu
    is_gauge = ~(is_cpu | is_total | is_hist)

    frames = []
    if is_gauge.any():
        frames.append(gauge_frame(df[is_gauge]))
    if is_total.any():
        frames.append(counter_frame(df[is_total]))
    if is_hist.any():
        frames.extend(histogram_frames(df[is_hist]))
    if is_cpu.any():
        frames.append(cpu_frame(df[is_cpu]))

    result = pd.concat(frames, axis=1).sort_index()
    full = pd.date_range(result.index.min(), result.index.max(), freq="s", tz="UTC")
    result = result.reindex(full).sort_index(axis=1)  # 빠진 초도 행으로 남긴다
    result.index = result.index.tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S")
    result.index.name = "time_kst"
    return result


def save_csv(frame, out):
    """완성된 파일만 공개한다. link는 대상이 이미 있으면 실패하므로 기존 실험을 덮어쓰지 않는다."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".part", dir=out.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            frame.to_csv(f)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, out)
    finally:
        os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, type=parse_time, help="시작 시각 KST (포함). 예: 20261209170500")
    parser.add_argument("--end", required=True, type=parse_time, help="종료 시각 KST (포함). 예: 20261209171500")
    parser.add_argument("--out", type=Path,
                        help="저장할 CSV 경로 (기본: ./result/metrics_<시작>_<끝>_1s.csv, 기존 파일은 덮어쓰지 않음)")
    parser.add_argument("--prometheus", default="http://localhost:9090", help="Prometheus 주소")
    parser.add_argument("--match", default=DEFAULT_MATCH, help="조회할 series 셀렉터 (기본: vllm|dcgm|node job)")
    parser.add_argument("--chunk", type=positive_minutes, default=60, help="한 번에 조회할 구간(분, 기본 60)")
    parser.add_argument("--timeout", type=float, default=30, help="요청당 타임아웃(초, 기본 30)")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4, metavar="1-16",
                        help="동시 조회 수 (기본 4)")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("종료 시각이 시작 시각보다 빠릅니다.")
    if not re.fullmatch(r"[A-Za-z_:][A-Za-z0-9_:]*(\{.*\})?|\{.+\}", args.match.strip()):
        parser.error('--match는 series 셀렉터여야 합니다. 예: \'{job="vllm"}\' 또는 vllm:num_requests_waiting')
    if args.out is None:
        args.out = Path("result") / f"metrics_{kst(args.start, True)}_{kst(args.end, True)}_1s.csv"
    print(f"구간(KST): {kst(args.start)} ~ {kst(args.end)}", file=sys.stderr)
    if args.out.exists():
        raise FileExistsError(f"이미 있는 파일입니다: {args.out}")

    store, seen, histograms = fetch_all(args, to_ms(args.start, ceil=True), to_ms(args.end))
    if not store:
        raise ValueError("해당 구간에 샘플이 없습니다. 입력 시각과 --match를 확인해 주세요.")
    samples = sum(len(ms) for ms, _ in store.values())
    print(f"지표 {len(seen)}종, series {len(store):,}개, 샘플 {samples:,}개", file=sys.stderr)
    if histograms:
        print("native histogram 샘플은 제외: " + ", ".join(sorted(histograms)), file=sys.stderr)

    df = to_long(store)
    del store
    # 원본(long) CSV 저장 — 용량이 커서 꺼 둠. 필요하면 아래 두 줄 주석 해제.
    # (필터를 거친 series만 저장되고, 라벨은 labels_json 대신 정리된 열 이름(col)으로 남는다)
    # raw = df[["t", "metric", "col", "value"]].set_index("t")
    # save_csv(raw, args.out.with_name(args.out.name.replace("_1s.csv", "_raw.csv")))
    result = to_wide(df)
    del df
    save_csv(result, args.out)
    rows, cols = result.shape
    print(f"분석용 {rows:,}초 × {cols:,}열 → {args.out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
