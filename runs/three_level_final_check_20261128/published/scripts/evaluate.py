#!/usr/bin/env python3
"""Offline evaluation only: labels and human comparisons never enter run_final.py."""
import argparse
import bisect
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from amp.common import TRAITS
from amp.evaluate import spearman

OUT=Path(__file__).resolve().parents[1]
LEVELS=['low','medium','high']
MERGE={'very_low':0,'low':0,'medium':1,'high':2,'very_high':2,None:None}

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def quantile(values,q):
    values=sorted(values);i=(len(values)-1)*q;lo=int(i);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(i-lo)
def stats(rows):
    covered=[r for r in rows if r['p'] is not None]
    n=len(rows); nc=len(covered)
    return dict(n=n,covered=nc,accuracy=sum(r['p']==r['y'] for r in rows)/n if n else None,
                mae=sum(abs(r['p']-r['y']) for r in covered)/nc if nc else None,
                conditional_accuracy=sum(r['p']==r['y'] for r in covered)/nc if nc else None,
                prediction_distribution={level:sum(r['p']==i for r in rows) for i,level in enumerate(LEVELS)}|{'null':n-nc},
                truth_distribution={level:sum(r['y']==i for r in rows) for i,level in enumerate(LEVELS)},
                spearman_raw_prediction=spearman([r['raw'] for r in covered],[r['p'] for r in covered]))
def agreement(pairs):
    nonempty=[(a,b) for a,b in pairs if a is not None and b is not None]
    return dict(n=len(pairs),matches=sum(a==b for a,b in pairs),rate=sum(a==b for a,b in pairs)/len(pairs) if pairs else None,
                nonnull_n=len(nonempty),nonnull_matches=sum(a==b for a,b in nonempty),
                nonnull_rate=sum(a==b for a,b in nonempty)/len(nonempty) if nonempty else None)
def summarize(rows, repeated=False):
    result=dict(traits={t:stats([r for r in rows if r['trait']==t]) for t in TRAITS},pooled=stats(rows))
    if repeated:
        def pairs(subset):
            grouped={}
            for r in subset:grouped.setdefault((r['sample_id'],r['trait']),{})[r['k']]=r['p']
            return [(v[1],v[2]) for v in grouped.values() if set(v)=={1,2}]
        result['repeat_consistency']={'traits':{t:agreement(pairs([r for r in rows if r['trait']==t])) for t in TRAITS},
                                      'pooled':agreement(pairs(rows))}
    return result

def human_comparisons(directory, ids, rows):
    lookup={(r['arm'],r['sample_id'],r['k'],r['trait']):r['p'] for r in rows}
    names={v.lower():k for k,v in TRAITS.items()}
    result={}
    for filename,column in [('human_annotation_results.csv','human_winner'),('second_review_results.csv','final_winner')]:
        path=directory/filename;eligible=[]
        with path.open(newline='') as f:
            for index,r in enumerate(csv.DictReader(f)):
                a,b='IELTS:'+str(int(r['person_a'])),'IELTS:'+str(int(r['person_b']))
                if a in ids and b in ids:
                    eligible.append(dict(source_row=index+2,person_a=a,person_b=b,trait=names[r['dimension'].lower()],
                                         human_winner=r[column].strip().upper()))
        arm_results={}
        for arm in ['A','B']:
            comparisons=[]
            for pair in eligible:
                for k in [1,2]:
                    a=lookup.get((arm,pair['person_a'],k,pair['trait']))
                    b=lookup.get((arm,pair['person_b'],k,pair['trait']))
                    predicted=None if a is None or b is None else 'A' if a>b else 'B' if b>a else 'TIE'
                    human=pair['human_winner']; valid=human in ('A','B','TIE')
                    comparisons.append(dict(**pair,k=k,predicted_winner=predicted,valid_human=valid,
                                            agrees=valid and predicted==human,nonnull=a is not None and b is not None))
            def score(cs):
                valid=[c for c in cs if c['valid_human']]
                return dict(n=len(valid),matches=sum(c['agrees'] for c in valid),
                            accuracy=sum(c['agrees'] for c in valid)/len(valid) if valid else None,
                            nonnull=sum(c['nonnull'] for c in valid),strictly_ordered=sum(c['predicted_winner'] in ('A','B') for c in valid))
            arm_results[arm]=dict(pooled=score(comparisons),traits={t:score([c for c in comparisons if c['trait']==t]) for t in TRAITS},pairs=comparisons)
        result[filename]=dict(sha256=sha(path),eligible_rows=len(eligible),
                              unique_person_pairs=len({tuple(sorted((p['person_a'],p['person_b']))) for p in eligible}),arms=arm_results,
                              caveat='仅六人内部配对；同一人物/重复/二审不独立，不足以作泛化判断。')
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,default=Path('/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/runs/data/train.jsonl'))
    parser.add_argument('--human-dir',type=Path,default=Path('/mnt/r6_hdd4t/lhlu/ACM_MM/IELTS/labels'))
    parser.add_argument('--test-summary',type=Path)
    args=parser.parse_args()
    manifest=load(OUT/'input_manifest.json');ids={r['sample_id'] for r in manifest['inputs']}
    train=[json.loads(l) for l in args.train.read_text().splitlines() if l.strip()]
    train=[r for r in train if r['dataset']=='IELTS' and r['split']=='train']
    assert len(train)==len({r['person_id'] for r in train})
    lookup={r['id']:r for r in train};assert ids<=lookup.keys()
    edges={t:[quantile([r['labels_raw'][t] for r in train],q) for q in [1/3,2/3]] for t in TRAITS}
    bins=lambda r,t:bisect.bisect_right(edges[t],r['labels_raw'][t])
    modes={t:max(range(3),key=lambda i:(sum(bins(r,t)==i for r in train),-i)) for t in TRAITS}
    base=[dict(sample_id=id,trait=t,y=bins(lookup[id],t),raw=lookup[id]['labels_raw'][t]) for id in sorted(ids) for t in TRAITS]
    baselines={name:summarize([dict(r,p=(1 if name=='always_medium' else modes[r['trait']])) for r in base]) for name in ['always_medium','train_tertile_mode']}
    calls=load(OUT/'final_calls.json') if (OUT/'final_calls.json').exists() else []
    rows=[]
    for c in calls:
        for item in c['traits']:
            t=item['trait'];raw=lookup[c['sample_id']]['labels_raw'][t]
            rows.append(dict(sample_id=c['sample_id'],arm=c['arm'],k=c['k'],trait=t,p=MERGE[item['level']],
                             y=bisect.bisect_right(edges[t],raw),raw=raw))
    arms={arm:summarize([r for r in rows if r['arm']==arm],True) for arm in ['A','B']}
    execution=load(OUT/'execution.json') if (OUT/'execution.json').exists() else None
    complete=len(calls)==24 and execution and execution['api_calls']==24 and all(c['final_status']!='api_error' for c in calls)
    checks=None
    if complete:
        checks=dict(accuracy_increased=arms['B']['pooled']['accuracy']>arms['A']['pooled']['accuracy'],
                    at_least_medium=arms['B']['pooled']['accuracy']>=baselines['always_medium']['pooled']['accuracy'],
                    N_not_collapsed=len({r['p'] for r in rows if r['arm']=='B' and r['trait']=='N' and r['p'] is not None})>1)
    verdict=('三档改善' if all(checks.values()) else '仅改档位不能改善') if checks else '执行受阻，尚不能判定三档是否改善'
    human=human_comparisons(args.human_dir,ids,rows)
    report=dict(verdict=verdict,preregistered_checks=checks,complete=bool(complete),execution=execution,
                blocked_reason=None if complete else '尚未完成24次Final API调用；缺少DASHSCOPE_API_KEY或调用失败。',
                manifest=manifest,truth=dict(train_path=str(args.train),sha256=sha(args.train),n_train=len(train),edges=edges,
                                           train_modes={t:LEVELS[i] for t,i in modes.items()},
                                           train_counts={t:[sum(bins(r,t)==i for r in train) for i in range(3)] for t in TRAITS}),
                baselines=baselines,arms=arms,human=human,
                predictions=[{k:v for k,v in r.items() if k!='raw'} for r in rows],
                validation=load(args.test_summary) if args.test_summary else None,
                limitations=['n=6，方向性证据；同人重复非独立。','合并raw Spearman含跨特质尺度差异。','null在accuracy中计错，MAE/相关按非空计算。'])
    dump(OUT/'report.json',report)
    conclusion=f'结论：{verdict}。\n'
    if complete:
        conclusion+=f"合并 accuracy：A={arms['A']['pooled']['accuracy']:.4f}，B={arms['B']['pooled']['accuracy']:.4f}，始终 medium={baselines['always_medium']['pooled']['accuracy']:.4f}，Train 三分位众数={baselines['train_tertile_mode']['pooled']['accuracy']:.4f}。\n"
        conclusion+=f"预登记三项判定：{checks}；n=6，仅为方向性证据。\n"
    else:conclusion+='六条输入均已冻结；尚未发出API调用，不以旧Final或模拟结果替代新实验。\n'
    conclusion+='人工比较纳入行数：'+', '.join(f'{name}={v["eligible_rows"]}' for name,v in human.items())+'；详见 report.json。\n'
    conclusion+='\n单元测试：'+(f"{report['validation']['result']}，{report['validation']['tests']} tests，skipped={report['validation']['skipped']}。\n" if report['validation'] else '见 validation.json。\n')
    if complete:
        conclusion+=f"合并 ordinal MAE：A={arms['A']['pooled']['mae']:.4f}，B={arms['B']['pooled']['mae']:.4f}。\n"
        conclusion+=f"N 预测分布：A={arms['A']['traits']['N']['prediction_distribution']}；B={arms['B']['traits']['N']['prediction_distribution']}。\n"
        conclusion+=f"两次重复合并一致率：A={arms['A']['repeat_consistency']['pooled']['rate']:.4f}，B={arms['B']['repeat_consistency']['pooled']['rate']:.4f}。\n"
        conclusion+='实际执行24次Final；Jev及重做观察均为0。每次逐特质结果见 final_predictions.jsonl，所有逐特质指标见 report.json。\n'
    conclusion+='\n复现：在仓库根目录 PYTHONPATH=. python <published>/scripts/run_final.py --prepare-only；配置 DASHSCOPE_API_KEY 后去掉 --prepare-only；随后 PYTHONPATH=. python <published>/scripts/evaluate.py。已有 final_calls.json 时拒绝重跑，避免重复API开销。\n\n'
    (OUT/'README.txt').write_text(conclusion+'以下为原样保留的运行前预登记（“待运行”指登记时状态）：\n\n'+(OUT/'preregistration.txt').read_text())
    print(json.dumps(dict(verdict=verdict,checks=checks,baseline=baselines['always_medium']['pooled']['accuracy'],human_rows={k:v['eligible_rows'] for k,v in human.items()}),ensure_ascii=False))
if __name__=='__main__':main()
