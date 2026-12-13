"""Fixed exported-score diagnostics, original labels and upstream tie ordering."""
import argparse
import json
from pathlib import Path
import numpy as np

from bordereye.ml.bev.benchmark.label_audit import read_raw_labels
from bordereye.ml.bev.benchmark.provenance import sha256_file
from bordereye.ml.bev.benchmark.wisar22 import DISTANCE_THRESHOLDS_M
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES


def match_frame(boxes, predictions, threshold):
    used, matches, false_positives = set(), [], []
    # Upstream breaks score ties using reverse input order.
    for i in sorted(range(len(predictions)), key=lambda i:(predictions[i]['score'],i), reverse=True):
        row = predictions[i]
        available = [j for j in range(len(boxes)) if j not in used]
        if available:
            distances = [float(np.linalg.norm(boxes[j,:2]-[row['cx'],row['cy']])) for j in available]
            k = int(np.argmin(distances))
            if distances[k] < threshold:
                used.add(available[k])
                matches.append(dict(prediction_index=i, gt_index=available[k], center_error_m=distances[k]))
                continue
        false_positives.append(i)
    return matches, false_positives, [j for j in range(len(boxes)) if j not in used]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation-dir',type=Path,required=True)
    p.add_argument('--labels-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists(): raise FileExistsError(args.out_dir)
    manifest_path=args.evaluation_dir/'wisar22_official_metrics.json'
    manifest=json.loads(manifest_path.read_text())
    if manifest['split']!='test' or manifest['confidence_floor']!=.01:
        raise ValueError('Expected official-validation export with frozen 0.01 threshold')
    frames=[Path(n).stem.removeprefix('wisar_') for n in manifest['tile_names']]
    rows={f:{c:[] for c in WISAR3D_CLASSES} for f in frames}
    pred_path=args.evaluation_dir/'wisar22_predictions.jsonl'
    with pred_path.open() as stream:
        for line in stream:
            row=json.loads(line)
            rows[row['frame']][row['class']].append(row)
    summary={c:dict(tp=0,fp=0,fn=0,gt=0) for c in WISAR3D_CLASSES}
    records=[]
    candidates={c:[] for c in WISAR3D_CLASSES}
    for frame in frames:
        boxes,classes=read_raw_labels(args.labels_dir/(frame+'.txt'))
        for cid,c in enumerate(WISAR3D_CLASSES):
            truth=boxes[classes==cid]
            predictions=rows[frame][c]
            matches,fp,fn=match_frame(truth,predictions,DISTANCE_THRESHOLDS_M[c][1])
            rec=dict(frame=frame,class_name=c,tp=len(matches),fp=len(fp),fn=len(fn),gt=len(truth))
            records.append(rec)
            for key in ('tp','fp','fn','gt'): summary[c][key]+=rec[key]
            for m in matches:
                candidates[c].append(dict(frame=frame,**m,gt_box=truth[m['gt_index']].tolist(),
                    prediction=predictions[m['prediction_index']]))
    selected={}
    for c,s in summary.items():
        s['precision']=s['tp']/(s['tp']+s['fp']) if s['tp']+s['fp'] else None
        s['recall']=s['tp']/s['gt'] if s['gt'] else None
        s['fp_per_strip']=s['fp']/len(frames)
        ranked=sorted(candidates[c],key=lambda r:(r['center_error_m'],r['frame'],r['gt_index']))
        class_records=[r for r in records if r['class_name']==c]
        selected[c]=dict(typical_match=ranked[(len(ranked)-1)//2] if ranked else None,
            worst_center_match=ranked[-1] if ranked else None,
            most_misses_frame=sorted(class_records,key=lambda r:(-r['fn'],r['frame']))[0],
            most_false_positives_frame=sorted(class_records,key=lambda r:(-r['fp'],r['frame']))[0])
    args.out_dir.mkdir(parents=True)
    result=dict(scope='Diagnostics on retained predictions at export floor 0.01; not AP or an operational threshold',
        frames=len(frames),matching='Same-class XY, strict middle distance threshold; reverse index ties',
        prediction_sha256=sha256_file(pred_path),manifest_sha256=sha256_file(manifest_path),
        summary=summary,selected_examples=selected)
    (args.out_dir/'errors.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (args.out_dir/'per_frame.jsonl').open('w') as stream:
        for row in records: stream.write(json.dumps(row)+'\n')
    lines=['# Kihagyások és téves találatok – diagnosztika','',
        'Küszöb: a meglévő export 0,01 értéke. Nem üzemi ajánlás és nem AP. A legfeljebb 500 megtartott predikcióból számolunk; a korábban elnyomott találatokat nem látjuk.',
        'A téves találat jelentése: az adott osztály középső XY-küszöbénél nem illesztett predikció. Ez lehet rossz osztály, duplikátum vagy középponthiba is, nem kizárólag háttérriasztás.','',
        '| Osztály | TP | FP | FN | Precision % | Recall % | FP/strip |','|---|---:|---:|---:|---:|---:|---:|']
    for c,s in summary.items():
        pr='N/A' if s['precision'] is None else f"{100*s['precision']:.2f}"
        re='N/A' if s['recall'] is None else f"{100*s['recall']:.2f}"
        lines.append(f"| {c} | {s['tp']} | {s['fp']} | {s['fn']} | {pr} | {re} | {s['fp_per_strip']:.2f} |")
    lines+=['','A tipikus példa az illesztett találatok középponthiba szerinti alsó mediánja; a rossz példa a legnagyobb középponthibájú még illesztett találat. Ez nem a legrosszabb yaw-eset. A legtöbb FN/FP példát teljes strip-szinten választjuk; azonos értéknél a kisebb frame ID dönt. A kiválasztási adatok az errors.json fájlban vannak.']
    (args.out_dir/'hibak.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({c:summary[c] for c in ('Standing_person','Sitting_person','Pipe','Cone')},indent=2))


if __name__=='__main__': main()
