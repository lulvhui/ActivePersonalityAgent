"""ONLY this phase reads labels, after automatic choice and ablation are frozen."""
import bisect
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import TRAITS,LEVELS,read_json,read_jsonl,write_json
MAIN=Path('/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent')
RUN=ROOT/'runs/final_validity_check_20261129'
PUB=RUN/'published'


def quantile(values,q):
    values=sorted(values);index=(len(values)-1)*q;lo=int(index);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


def metric(rows,flag=None):
    group=[r for r in rows if flag is None or r['automatic_two_checks_pass']==flag]
    covered=[r for r in group if r['predicted_tertile'] is not None]
    correct=sum(r['predicted_tertile']==r['label_tertile'] for r in covered)
    fixed=sum(r['fixed_predicted_tertile']==r['label_tertile'] for r in covered)
    return dict(total=len(group),covered=len(covered),null=len(group)-len(covered),correct=correct,
        accuracy=correct/len(covered) if covered else None,
        fixed_mapping_correct=fixed,fixed_mapping_accuracy=fixed/len(covered) if covered else None)


def train_diagnostic(rows):
    train=[r for r in read_jsonl(MAIN/'runs/data/train.jsonl') if r['dataset']=='IELTS' and r['split']=='train']
    labels={r['id']:r['labels_raw'] for r in train}
    bins=read_json(MAIN/'runs/data/label_bins.json')['IELTS']
    edges={t:[quantile([r['labels_raw'][t] for r in train],q) for q in (1/3,2/3)] for t in TRAITS}
    for r in rows:
        t=r['trait'];level=r['level']
        index=None if level is None else LEVELS.index(level)
        r['raw_label']=labels[r['sample_id']][t]
        r['label_tertile']=bisect.bisect_right(edges[t],r['raw_label'])
        r['predicted_tertile']=None if level is None else bisect.bisect_right(edges[t],bins[t]['centers'][index])
        r['fixed_predicted_tertile']=None if level is None else [0,0,1,2,2][index]
    pertrait={}
    for t in TRAITS:
        group=[r for r in rows if r['trait']==t]
        passed=metric(group,True);failed=metric(group,False)
        pertrait[t]=dict(passed=passed,not_passed=failed,
            accuracy_difference_passed_minus_not=passed['accuracy']-failed['accuracy'] if passed['accuracy'] is not None and failed['accuracy'] is not None else None)
    return dict(source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (MAIN/'runs/data/train.jsonl',MAIN/'runs/data/label_bins.json')},train_people=len(train),quantiles='Linear interpolation at 1/3 and 2/3; bisect_right for equal-edge values.',
        edges=edges,train_class_counts={t:dict(Counter(bisect.bisect_right(edges[t],r['labels_raw'][t]) for r in train)) for t in TRAITS},
        level_to_tertile={t:[bisect.bisect_right(edges[t],v) for v in bins[t]['centers']] for t in TRAITS},
        note='Predict ordinal level -> prior Train quintile center -> Train tertile. Fixed [0,0,1,2,2] mapping also reported as sensitivity. Null excluded from accuracy; coverage shown.',
        overall=dict(passed=metric(rows,True),not_passed=metric(rows,False)),per_trait=pertrait,
        limitation='Only six Train people; traits and repeated candidates are dependent. Descriptive difference only, no reliable generalization or significance claim.')


def human_diagnostic(rows):
    bykey={(r['sample_id'].split(':')[1],r['trait']):r for r in rows}
    people={key[0] for key in bykey}
    trait_map={name.lower():trait for trait,name in TRAITS.items()}
    sources=[]
    union={}

    def summary(records):
        output={}
        selectors=dict(all=lambda r:True,both_pass=lambda r:r['pass_a'] and r['pass_b'],
            both_not_pass=lambda r:not r['pass_a'] and not r['pass_b'],mixed=lambda r:r['pass_a']!=r['pass_b'],
            any_pass_endpoint=lambda r:r['pass_a'] or r['pass_b'],
            any_not_pass_endpoint=lambda r:not r['pass_a'] or not r['pass_b'])
        for name,select in selectors.items():
            chosen=[r for r in records if select(r)]
            covered=[r for r in chosen if r['predicted_direction'] is not None]
            decisive=[r for r in covered if r['predicted_direction']!=0]
            matches=sum(r['predicted_direction']==r['human_direction'] for r in covered)
            output[name]=dict(pairs=len(chosen),covered=len(covered),null_predictions=len(chosen)-len(covered),
                predicted_ties=sum(r['predicted_direction']==0 for r in covered),correct=matches,
                agreement=matches/len(covered) if covered else None,
                decisive_predictions=len(decisive),decisive_coverage=len(decisive)/len(covered) if covered else None,
                decisive_agreement=sum(r['predicted_direction']==r['human_direction'] for r in decisive)/len(decisive) if decisive else None)
        return output

    for filename,winner_column in (('human_annotation_results.csv','human_winner'),('second_review_results.csv','final_winner')):
        path=Path('/mnt/r6_hdd4t/lhlu/ACM_MM/IELTS/labels')/filename
        with path.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream);columns=reader.fieldnames;data=list(reader)
        filtered=[]
        for index,row in enumerate(data):
            a,b=str(int(row['person_a'])),str(int(row['person_b']))
            if a not in people or b not in people:continue
            trait=trait_map[row['dimension'].lower()]
            winner=row[winner_column].strip().upper()
            assert winner in ('A','B'),winner
            direction=1 if winner=='A' else -1
            ra,rb=bykey[a,trait],bykey[b,trait]
            la,lb=ra['level'],rb['level']
            prediction=None if la is None or lb is None else (LEVELS.index(la)>LEVELS.index(lb))-(LEVELS.index(la)<LEVELS.index(lb))
            record=dict(person_a=a,person_b=b,trait=trait,human_direction=direction,predicted_direction=prediction,
                pass_a=ra['automatic_two_checks_pass'],pass_b=rb['automatic_two_checks_pass'],source_row=index+2)
            filtered.append(record)
            if int(a)<int(b):key=(a,b,trait);canonical=record
            else:
                key=(b,a,trait)
                canonical=dict(record,person_a=b,person_b=a,human_direction=-direction,
                    predicted_direction=None if prediction is None else -prediction,pass_a=record['pass_b'],pass_b=record['pass_a'])
            union.setdefault(key,[]).append(canonical)
        sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            columns=columns,winner_column=winner_column,rows_scanned=len(data),qualifying_rows=len(filtered),
            unique_pair_traits=len({tuple(sorted((r['person_a'],r['person_b']),key=int))+ (r['trait'],) for r in filtered}),
            overall=summary(filtered),per_trait={t:summary([r for r in filtered if r['trait']==t]) for t in TRAITS},rows=filtered))
    combined=[];conflicts=[]
    for key,records in union.items():
        if len({r['human_direction'] for r in records})==1:combined.append(records[0])
        else:conflicts.append(dict(person_a=key[0],person_b=key[1],trait=key[2],directions=sorted({r['human_direction'] for r in records})))
    return dict(people=sorted(people,key=int),sources=sources,
        combined_nonconflicting=dict(unique_pair_traits=len(combined),overall=summary(combined),
            per_trait={t:summary([r for r in combined if r['trait']==t]) for t in TRAITS},conflicts=conflicts),
        grouping='both-pass / both-not-pass / mixed are disjoint. Any-pass-endpoint and any-not-pass-endpoint each count a pair once; mixed pairs enter both, so those groups overlap.',
        ties='Exact ordinal direction agreement; a prediction tie does not match an A/B human preference. Decisive coverage and conditional agreement are reported separately.',
        source_policy='Use human_winner and final_winner only. Ignore ai_winner, is_match and free-text reasons. Combined canonical pair/trait duplicates count once only if all human directions agree; conflicts are not adjudicated.',
        conclusion='No qualifying human comparison pairs in either file; agreement and differences between automatic-pass and not-pass traits are not estimable.' if not union else 'Very small dependent pair sample; descriptive comparison only.')


def main():
    assert (RUN/'ablations.json').exists(),'Do not read labels before automatic validation finishes'
    rows=read_json(PUB/'automatic_trait_results.json')
    freeze=read_json(PUB/'label_blind_freeze.json')
    frozen=freeze['sha256']
    assert all(hashlib.sha256((RUN/p).read_bytes()).hexdigest()==value for p,value in frozen.items())
    before=frozen['final/final_reviews.json']
    train=train_diagnostic(rows)
    pairs=human_diagnostic(rows)
    assert all(hashlib.sha256((RUN/p).read_bytes()).hexdigest()==value for p,value in frozen.items())
    write_json(PUB/'offline_diagnostic_rows.json',rows)
    result=dict(label_use='Offline diagnosis only; candidates, chosen, ablations and blank trait judgments frozen before this script reads any labels.',
        label_blind_freeze=freeze,frozen_artifact_sha256=frozen,train_tertile_accuracy=train,human_pair_consistency=pairs)
    write_json(PUB/'offline_diagnostics.json',result)
    report=read_json(PUB/'report.json');report['offline_diagnostics']=result
    write_json(PUB/'report.json',report)

if __name__=='__main__':main()
