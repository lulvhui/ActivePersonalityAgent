"""Summarize genuine outputs and tokenizer checks. This script never reads labels."""
from collections import Counter
import json
import re
from pathlib import Path
import shutil
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import read_json,write_json,digest
from amp.state import record_source
from amp import curation
RUN=ROOT/'runs/perception_acquisition_20261129'
PUB=RUN/'published'


def tokenization():
    from transformers import AutoTokenizer
    model=read_json(PUB/'config.json')['model']
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    spans=[]
    for f in sorted((RUN/'raw').glob('*/generations/*.json')):
        obj=read_json(f)
        d=obj.get('decision')
        if d is None:continue
        text=d['text']
        ids=tokenizer.encode(text,add_special_tokens=False)
        spans.append(dict(sample=f.parent.parent.name,file=f.name,kind=d['kind'],
            tokens=len(ids),roundtrip=tokenizer.decode(ids,skip_special_tokens=False,
                clean_up_tokenization_spaces=False)==text,finish_reason=d.get('finish_reason')))
    result=dict(student_model=model,segments=len(spans),all_roundtrip=all(s['roundtrip'] for s in spans),
        failed_roundtrips=sum(not s['roundtrip'] for s in spans),max_target_tokens=max((s['tokens'] for s in spans),default=0),
        note='Checks generated response text only, including partial/truncated responses. Does not test multimodal expanded positions, training, or optimizer updates.',spans=spans)
    write_json(PUB/'student_tokenization.json',result)
    return {k:v for k,v in result.items() if k!='spans'}


def reason_type(reason):
    text=reason.lower()
    if re.search(r'text-only|modalit|prosod|audio/video',text):return 'channel_or_prosody_limit'
    if re.search(r'transcript.*(?:not match|not align)|timing',text):return 'transcript_media_alignment'
    if re.search(r'transcript|transcription|mishearing|does not contain|not supported by.*media|available text|unverified',text):return 'source_content_or_asr'
    return 'behavior_or_interpretation_dispute'


def main():
    plan=read_json(PUB/'plan.json')
    batch=read_json(PUB/'batch_status.json')
    complete=read_json(RUN/'complete_trajectories.json')
    reviews=read_json(RUN/'prescreen/reviews.json') if (RUN/'prescreen/reviews.json').exists() else []
    judge=read_json(RUN/'prescreen/judge_checks.json') if (RUN/'prescreen/judge_checks.json').exists() else {}
    runtime=read_json(RUN/'prescreen_runtime.json') if (RUN/'prescreen_runtime.json').exists() else {}
    judge_log=(RUN/'prescreen.log').read_text() if (RUN/'prescreen.log').exists() else ''
    prescreen_complete=(RUN/'prescreen/reviews.json').exists() and (RUN/'prescreen/review_packet.md').exists()
    fingerprint_errors=[]
    for t in complete:
        for record in t['memory']['observations']:
            check=judge.get(t['sample_id'],{}).get(record['id'],{})
            if check.get('record_fingerprint')!=digest(record) or check.get('source_fingerprint')!=digest(record_source(record,t['observations'])):
                fingerprint_errors.append(dict(sample_id=t['sample_id'],record_id=record['id']))
    if prescreen_complete:assert not fingerprint_errors,fingerprint_errors
    people=[]
    for s in batch:
        sid=s['sample_id'];rr=[r for r in reviews if r['sample_id']==sid]
        checks=judge.get(sid,{})
        raw_trajectories=read_json(RUN/'raw'/sid.replace(':','_')/'trajectories.json')
        rejected=read_json(RUN/'raw'/sid.replace(':','_')/'rejected.json')
        partial_steps=max((len((r.get('partial') or {}).get('steps',[])) for r in rejected),default=0)
        protocol_issues=[dict(kind=d['kind'],step=d['step'],candidate_status=d.get('candidate_status'),followup_status=d.get('followup_status'),memory_update_status=d.get('memory_update_status'),rejected_candidates=d.get('rejected_candidates'),generation_failed=d.get('generation_failed')) for t in raw_trajectories for d in t['decisions'] if d.get('candidate_output_valid') is False or d.get('generation_failed') or d.get('candidate_status') in ('partial','rejected') or d.get('action_status')=='rejected' or d.get('memory_update_status') in ('partial','rejected')]
        assert all(t['cost']['jev_api_calls']==0 for t in raw_trajectories)
        scan=raw_trajectories[0]['global_scan'] if raw_trajectories else {}
        unsupported=[(k,v) for k,v in checks.items() if v.get('supported') is False]
        records={r['id']:r for t in raw_trajectories for r in t['memory']['observations']}
        people.append(dict(sample_id=sid,status=s['status'],api_calls=s.get('api_calls',0),
            observations=s.get('active_observations',partial_steps),stop_reason=s.get('stop_reason'),
            final_status=s.get('final_status'),error=s.get('error'),
            full_audio_coverage=scan.get('full_audio_coverage'),duration_seconds=scan.get('duration'),video_coverage=scan.get('video_coverage'),
            builtin_validation_repairs=s.get('validation_repairs'),builtin_candidate_parameter_repairs=s.get('candidate_parameter_repairs'),protocol_issues=protocol_issues,
            prescreen_items=len(rr),priorities=dict(Counter(r['priority'] for r in rr)),
            rule_flagged_items=sum(bool(r['flags']) for r in rr),
            rule_flags=dict(Counter(f for r in rr for f in r['flags'])),
            judge_records=len(checks),judge_unsupported=len(unsupported),
            judge_unsupported_by_modality=dict(Counter(records[k]['modality'] for k,v in unsupported)),
            judge_unsupported_types=dict(Counter(reason_type(v.get('reason','')) for k,v in unsupported)),
            judge_unsupported_reasons=[dict(record_id=k,reason_type=reason_type(v.get('reason','')),reason=v.get('reason')) for k,v in unsupported]))
    for name in ('reviews.json','review_packet.md','judge_checks.json','excluded.json'):
        source=RUN/'prescreen'/name
        if source.exists():shutil.copy2(source,PUB/name)
    assert all(r['action'] is None and not r['reviewer'] for r in reviews)
    testlog=(RUN/'unit_tests.log').read_text()
    cached=read_json(PUB/'student_tokenization.json') if (PUB/'student_tokenization.json').exists() else {}
    student={k:v for k,v in cached.items() if k!='spans'} if cached.get('segments')==sum(s.get('api_calls',0) for s in batch) else tokenization()
    report=dict(source_commit=plan['source_commit'],plan=plan,
        conclusion='Acquired one genuine full-video rollout per selected Train person. All outputs await human source/semantic review; zero approved SFT rows.',
        source_diff=dict(command='git diff 4cdc434 HEAD -- amp',files=['amp/cli.py','amp/curation.py'],
            perception_execution_changed=False,note='Only Final resampling/trait support/stability/ablation/export filtering changed; prescreen and perception rollout behavior are unchanged. Full diff saved in source_diff.patch.'),
        people=people,status_counts=dict(Counter(s['status'] for s in batch)),
        api_calls=sum(s.get('api_calls',0) for s in batch),observations=sum(p['observations'] for p in people),
        jev_api_calls=0,complete_trajectories=len(complete),
        prescreen=dict(status='completed' if prescreen_complete else 'failed_or_incomplete',
            execution_location='Outside sandbox, run on GPU by user/Claude after aborting the CPU attempt',
            exit_code=None,exit_code_note='External GPU launcher exit code was not captured by this sandbox; completion is verified from full output artifacts and record coverage.',
            input_record_and_source_fingerprint_errors=fingerprint_errors,
            external_gpu_execution_attested_by_user=True,
            cpu_attempt='Aborted by user before completion; preserved as logs/prescreen_cpu_aborted.log, not used for final verdicts',
            traceback_in_log='Traceback (most recent call last)' in judge_log,
            runtime=runtime,judge_records=sum(len(checks) for checks in judge.values()),
            expected_records=sum(len(t['memory']['observations']) for t in complete),
            judge_model=plan['judge_model'],sample_rate=.2,review_items=len(reviews),
            priorities=dict(Counter(r['priority'] for r in reviews)),rule_flags=dict(Counter(f for r in reviews for f in r['flags'])),
            judge_unsupported=sum(v.get('supported') is False for checks in judge.values() for v in checks.values()),
            rule_flagged_items=sum(p['rule_flagged_items'] for p in people),
            judge_unsupported_types=dict(Counter(reason_type(v.get('reason','')) for checks in judge.values() for v in checks.values() if v.get('supported') is False)),
            judge_unsupported_by_modality=dict(sum((Counter(p['judge_unsupported_by_modality']) for p in people),Counter())),
            type_classification_note='Keyword summary of Judge reasons, not an independent judgment: modality/text-only/prosody first; transcript mismatch/timing next; transcript/ASR/missing content next; remaining behavior/interpretation disputes. Exact reasons retained per record.',
            judge_unknown=sum(v.get('supported') is None for checks in judge.values() for v in checks.values()),
            judge_type_note='Exact Judge reasons and source modality are reported per person; reason text is not a human diagnosis. Judge checks saved Memory records, not candidate_scan outputs.',
            human_decisions_filled=0),student_tokenization=student,
        unit_tests=dict(command='python -m unittest discover -s tests',passed='\nOK' in testlog,log='logs/unit_tests.log'),
        startup_note='Initial preflight stopped before API calls because FFmpeg was absent from PATH; retained under archives. Existing Conda bin was added to PATH. No completed or partial rollout was rerun or manually repaired. Existing internal protocol/parameter correction calls are preserved and counted per person.',
        code_findings=[dict(command='curate-prescreen',log='logs/prescreen.log',note='External GPU run raised a traceback; see preserved log, no amp edits applied.')] if 'Traceback (most recent call last)' in judge_log else [],sft_exported=False,human_review=False)
    write_json(PUB/'report.json',report)
    summary='\n'.join(f"{p['sample_id']}: {p['status']}, API={p['api_calls']}, observations={p['observations']}, priorities={p['priorities']}, rule_flags={p['rule_flags']}, Judge unsupported={p['judge_unsupported']}" for p in people)
    (PUB/'README.txt').write_text(f"结论：已按固定 seed 无标签抽取 10 位 IELTS Train 人物，每人一次完整视频 rollout；complete={len(complete)}/10。尚无人工作出感知审核，未导出或批准任何 SFT。\n\nAPI 调用 {report['api_calls']}，观察 {report['observations']}；Jev=0。失败和 partial 原样保留，不补跑。\nJudge 实际设备为 GPU（{runtime.get('device')}，{runtime.get('dtype')}），由沙箱外进程执行；CPU 尝试已被用户中止，旧日志保留，未用于最终判定。\nPrescreen 覆盖 9 条 complete、{report['prescreen']['judge_records']} 条 Memory；{len(reviews)} 项：must={report['prescreen']['priorities'].get('must',0)}，sample={report['prescreen']['priorities'].get('sample',0)}，optional={report['prescreen']['priorities'].get('optional',0)}。\n规则 flags={report['prescreen']['rule_flags']}；Judge 不支持={report['prescreen']['judge_unsupported']}，类型（仅按 Judge reason 关键词归类）={report['prescreen']['judge_unsupported_types']}，来源通道={report['prescreen']['judge_unsupported_by_modality']}。逐条 reason 见 report.json，以上都不是人工审核结论。\n学生 tokenizer: {report['student_tokenization']}\n\n{summary}\n\n源版本 {plan['source_commit']}；git diff 4cdc434 HEAD -- amp 仅涉及 amp/cli.py、amp/curation.py 的 Final 筛选，感知流程未变，见 source_diff.patch。\n选择规则、排除集合、完整候选集合见 plan.json。视频 task unit 沿用历史实验，为完整 part1 文件，不裁为个别片段。\nreviews.json 与 review_packet.md 留给人工，action/reviewer 均未填写。请先审核来源忠实度，不看标签。\n\narchives 保存原始输出（含失败）、API usage 与响应；不含媒体、凭据或权重。index.json/SHA256SUMS 用于完整性校验；解包后按归档中的绝对媒体路径引用主仓库缓存。scripts 提供重现步骤，运行 acquisition 必须使用新输出目录，避免覆盖原始尝试。\n测试见 logs/unit_tests.log。当前会话 .git 只读，提交使用独立 Git 元数据 /tmp/apa-0665451-git，工作树 /tmp/apa-0665451。\n",encoding='utf-8')

if __name__=='__main__':main()
