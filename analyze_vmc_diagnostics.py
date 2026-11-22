"""Analyze one diagnostics segment using NumPy only."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def analyze(run, first=None, last=None):
    if not (run/"metadata.json").exists():
        raise ValueError("请指定含 metadata.json 的单次诊断目录")
    if first is not None and last is not None and first > last:
        raise ValueError("--start must be <= --end")
    selected = lambda step: (first is None or step >= first) and (last is None or step <= last)
    meta = json.loads((run/"metadata.json").read_text())
    out = run/"analysis"
    out.mkdir(exist_ok=True)
    path = out/("analysis.log" if first is None and last is None else
                f"analysis_{first or 'first'}_{last or 'last'}.log")
    counts = Counter()
    with (run/"summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if selected(int(r["step"]))]
    if not rows:
        raise ValueError("所选范围内没有已完成的诊断步")
    events = [r for r in rows if r["event"] not in ("", "recovery")]
    peak = max(rows, key=lambda r: abs(float(r["mean"])) if np.isfinite(float(r["mean"])) else -1)
    with path.open("w") as f:
        def line(s):
            print(s,file=f)
        line(f"运行目录 {run}，分析第 {rows[0]['step']} 至 {rows[-1]['step']} 步，共 {len(rows)} 步")
        line("首次触发 "+(str(events[0]) if events else "无"))
        line("绝对均值最大步 "+str(peak))
        line("链索引依次为 device/configuration/chain；异常贡献为相对当步中位数的偏移。")
        inspect_steps = {int(peak["step"])} | ({int(events[0]["step"])} if events else set())
        event_steps = {int(r["step"]) for r in events}
        for block in sorted((run/"energies").glob("*.npyseq")):
            step = int(block.stem)
            if step > int(rows[-1]["step"]) or step+99 < int(rows[0]["step"]):
                continue
            with block.open("rb") as stream:
                while stream.tell()<block.stat().st_size and step<=int(rows[-1]["step"]):
                    raw, _ = np.load(stream,allow_pickle=False)
                    if step in event_steps or step in inspect_steps:
                        finite = np.isfinite(raw)
                        if finite.any():
                            med = np.median(raw[finite])
                            shifts = raw-med
                            mask = finite & (np.abs(shifts)>max(10.,30*np.median(np.abs(shifts[finite]))))
                        else:
                            shifts = np.full_like(raw,np.nan)
                            mask = finite
                        counts.update(tuple(i) for i in np.argwhere(mask | ~finite))
                        if step in inspect_steps:
                            ids = np.flatnonzero(finite)
                            ids = ids[np.argsort(-np.abs(shifts.flat[ids]))[:5]]
                            line(f"step {step}, 尾部链 {mask.sum()}, 非有限 {np.sum(~finite)}, "
                                 f"主要链及贡献 Ha {[(np.unravel_index(i,raw.shape),float(shifts.flat[i])/raw.size) for i in ids]}")
                    step += 1
        line(f"重复触发的尾部链（标识、出现步数） {counts.most_common(10)}")
        for step in sorted(inspect_steps):
            event = run/"events"/f"{step:09d}.npz"
            if not event.exists():
                line(f"step {step} 没有详细快照")
                continue
            with np.load(event) as z:
                for i,chain in enumerate(z["chain_id"]):
                    line(f"step {step} flat_chain {chain} T,Vei,Vee,Vii={z['terms'][i]} "
                         f"raw={z['raw'][i]} 分项和偏差={z['terms'][i].sum()-z['raw'][i]:.5g} "
                         f"同坐标能量 前一步/当步/更新后={z['energy_previous'][i]:.7g}/"
                         f"{z['raw'][i]:.7g}/{z['energy_after'][i]:.7g}")
                if "cancellation" in z:
                    ref = np.nanargmin(abs(z["raw"]-float(next(r["median"] for r in rows if int(r["step"])==step)))) if np.isfinite(z["raw"]).any() else 0
                    line(f"对照 flat_chain={z['chain_id'][ref]}, 行列式抵消比例 {z['cancellation']}")
                    # Compare like orders and layer outputs, with the same electron batch.
                    order = list(dict.fromkeys(k.split("_")[0] for k in z.files
                                               if k.endswith("_out")))
                    for i, chain in enumerate(z["chain_id"]):
                        if i == ref:
                            continue
                        first_difference = None
                        for layer in order:
                            keys = [k for k in z.files if k.startswith(layer+"_") and k.endswith("_out")]
                            if any(z[k][i] > 10 * max(float(z[k][ref]), 1e-8) for k in keys):
                                first_difference = layer
                                break
                        line(f"flat_chain {chain} 首个输出 RMS 超过对照 10 倍的层 {first_difference or '无'}")
                    for k in z.files:
                        if k.endswith("_bilinear"):
                            line(f"{k} RMS (按上述链顺序) {z[k]}")
        line(f"段起始 epoch={meta['start_epoch']}。分项及各层对照属于所选样本。")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--start",type=int)
    parser.add_argument("--end",type=int)
    args = parser.parse_args()
    print(analyze(args.run,args.start,args.end))
