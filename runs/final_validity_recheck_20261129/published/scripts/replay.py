"""Offline, fail-closed replay of archived Final responses. No model/network loading."""
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
SOURCE = Path('/tmp/apa-0665451/runs/final_validity_check_20261129')
sys.path.insert(0, str(ROOT))
from amp.agent import ActiveAgent
from amp.common import TRAITS, digest, read_json, write_json
from amp.curation import ABLATION_PASS, ablate_final, final_gate, stability


def payload(messages):
    found = []
    for message in messages:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            if part.get('type') != 'text':
                continue
            try:
                obj = json.loads(part['text'])
            except ValueError:
                continue
            if isinstance(obj, dict) and 'memory' in obj:
                found.append(obj)
    assert len(found) == 1, 'Expected exactly one Memory payload'
    return found[0]


class ReplayBackend:
    def generate(self, messages, kind, step):
        text, decision = self.generate_text(messages, kind, step)
        assert decision.get('finish_reason') == 'stop', 'Incomplete archived response'
        return json.loads(text), decision

    def __init__(self, archive):
        with tarfile.open(archive) as tar:
            def load(name):
                return json.load(tar.extractfile(name))
            self.calls = load('curate-ablate/api_calls.json')
            self.requests = [load(f'curate-ablate/request_inputs/{i:04d}.json')
                             for i in range(len(self.calls))]
            self.responses = {}
            for name in tar.getnames():
                if name.startswith('curate-ablate/generations/') and name.endswith('.json'):
                    obj = load(name)
                    key = obj['decision']['response_id']
                    assert key not in self.responses
                    self.responses[key] = (name, obj)
        assert len(self.calls) == len(self.responses) == 30
        self.index = 0
        self.audit = []
        self.current = None

    def generate_text(self, messages, kind, step):
        i = self.index
        assert i < len(self.calls), 'Replay exhausted; no fallback permitted'
        request, call = self.requests[i], self.calls[i]
        name, obj = self.responses[call['response_id']]
        new, old = payload(messages), payload(request['messages'])
        assert kind == request['kind'] == call['kind'] == 'final'
        assert step == request['step'] == call['step']
        assert new['memory'] == old['memory'], f'Memory mismatch at call {i}'
        assert digest(new['memory']) == request['memory_view_sha256']
        # Stronger than the required Memory check: all user payload fields match.
        assert new == old, f'Payload mismatch at call {i}'
        raw = obj['response']
        assert raw['id'] == call['response_id']
        text = raw['choices'][0]['message']['content']
        assert text == obj['decision']['text']
        decision = deepcopy(obj['decision'])
        decision['messages'] = deepcopy(messages)
        self.audit.append(dict(index=i, sample_id=self.current, response_id=raw['id'],
                               archive_member=name, memory_equal=True, payload_equal=True,
                               memory_fingerprint=digest(new['memory']),
                               text_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.index += 1
        return text, decision


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def packet(ablations):
    lines = ['# 去证据依据人工判定包', '',
             '仅包含已保存的模型结论与观察发现，不含真实标签。N 的 6 例优先。', '',
             '每项请选择 regrounded（依据保留发现重新成立）、persisted_removed（复述已删除发现）或 unsupported（保留发现不足以支持）。', '',
             '共享 reasoning 保留全文，避免按特质词筛句遗漏隐含指代；每句独立列出，可同时涉及多个特质。', '']
    entries = [(a, t, a['traits'][t]) for t in ['N', 'O', 'C', 'E', 'A'] for a in ablations
               if a['traits'][t]['status'] == 'needs_grounding_review']
    for a, t, item in entries:
        lines += [f"## {a['sample_id']} / {t} ({TRAITS[t]})", '',
                  f"模型等级：{item['level_before']} → {item['level_after']}；K=4 等级集合：{', '.join(map(str, item['resampled_levels']))}。", '',
                  '人工判定：________；依据：________', '', '### 删除的记录发现', '']
        for ref, findings in item['removed_findings'].items():
            lines += [f'#### {ref}', ''] + ['- ' + f for f in findings] + ['']
        for side, title in [('before', '删除前'), ('after', '删除后')]:
            lines += [f'### {title} contextual 描述与引用', '']
            for c in item[side]['contextual']:
                lines += [f"- 类型：{c['context_type']}；情境：{c['context']}",
                          f"- 描述：{c['expression']}", f"- 引用：{', '.join(c['citations']) or '无'}", '']
            if not item[side]['contextual']:
                lines += ['（无）', '']
            lines += [f'### {title}共享 reasoning（逐句，含本特质及跨特质讨论）', '']
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'])', item[side]['reasoning'] or '')
            lines += ['- ' + s for s in sentences if s] + ['']
        lines += ['### 删除后引用的保留记录发现', '']
        for ref, findings in item['after']['cited_findings'].items():
            assert ref not in item['removed'], (a['sample_id'], t, ref)
            lines += [f'#### {ref}', ''] + ['- ' + f for f in findings] + ['']
    (OUT / 'grounding_packet.md').write_text('\n'.join(lines) + '\n')
    return len(entries)


def main():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert head == '5baefaeb289b58b332d79b00545dfb9ad10c7134', head
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() == 'feature/bounded-refinement'
    trajectories = {x['sample_id']: x for x in read_json(SOURCE / 'trajectories.json')}
    items = {x['sample_id']: x for x in read_json(SOURCE / 'final/final_candidates.json')}
    choices = read_json(SOURCE / 'final/final_reviews.json')
    old = {x['sample_id']: x for x in read_json(SOURCE / 'ablations.json')}
    archive = SOURCE / 'published/archives/final_validation.tar.xz'
    backend = ReplayBackend(archive)
    agent = ActiveAgent(backend, None, None, read_json(SOURCE / 'published/config.json'))
    result = []
    for choice in choices:
        sid = choice['sample_id']
        item = items[sid]
        assert choice['chosen'] is not None and choice['memory_fingerprint'] == item['memory_fingerprint']
        assert len(item['candidates']) == 4 and digest(item['memory']) == item['memory_fingerprint']
        backend.current = sid
        a = ablate_final(agent, trajectories[sid], item, choice['chosen'])
        assert a['chosen'] == old[sid]['chosen']
        for t in TRAITS:
            assert a['traits'][t]['level_after'] == old[sid]['traits'][t]['level_after'], (sid, t, 'level_after mismatch')
            assert a['traits'][t]['removed'] == old[sid]['traits'][t]['removed'], (sid, t, 'removed mismatch')
        result.append(a)
    assert backend.index == 30, 'Unconsumed archived calls'
    # Persist outputs only after every replay consistency assertion has passed.
    write_json(OUT / 'ablations_v2.json', result)
    statuses = ['null', 'abstained', 'level_changed', 'unsupported', 'uncited', 'unavailable', 'needs_grounding_review']
    old_statuses = ['changed', 'unchanged', 'uncited', 'null']
    distribution, cross = {}, {}
    for scope in [*TRAITS, 'all']:
        pairs = [(old[a['sample_id']]['traits'][t]['status'], a['traits'][t]['status'])
                 for a in result for t in TRAITS if scope == 'all' or scope == t]
        counts = Counter(n for _, n in pairs)
        distribution[scope] = {s: counts[s] for s in statuses}
        cross[scope] = {o: {n: pairs.count((o, n)) for n in statuses} for o in old_statuses}
    final_rows, trait_counts = [], Counter()
    for a, choice in zip(result, choices):
        sid = a['sample_id']; item = items[sid]; stable = stability(item, choice['chosen'])
        valid = item['candidates'][choice['chosen']]['final_status'] == 'generated' and not item['candidates'][choice['chosen']]['contextual_errors']
        old_pass = []; new_pass = []; pending = []
        for t in TRAITS:
            base = valid and stable[t]
            old_pass.append(base and old[sid]['traits'][t]['status'] in ('changed', 'null'))
            new_pass.append(base and a['traits'][t]['status'] in ABLATION_PASS)
            pending.append(base and a['traits'][t]['status'] == 'needs_grounding_review')
        trait_counts.update(old_automatic_pass=sum(old_pass), new_automatic_pass=sum(new_pass), pending_grounding=sum(pending))
        final_rows.append(dict(sample_id=sid, old_automatic_pass=all(old_pass), new_automatic_pass=all(new_pass),
                               potentially_pass_after_grounding=all(x or y for x,y in zip(new_pass,pending)),
                               actual_final_gate=final_gate(item, choice, a)))
    n = packet(result)
    summary = dict(head=head, source=str(SOURCE), calls=backend.index, memory_matches=30,
                   level_after_matches=30, status_distribution=distribution, old_new_cross_table=cross,
                   needs_grounding_review=n, trait_automatic_counts=dict(trait_counts), finals=final_rows,
                   note='Full Final validity still requires trait support review; saved final_reviews traits are blank. Grounding verdicts remain unset.')
    write_json(OUT / 'replay_audit.json', dict(head=head, calls=backend.audit, all_memory_equal=True,
                                             all_level_after_equal=True, all_removed_equal=True))
    write_json(OUT / 'summary.json', summary)
    lines = ['# Final 去证据判定重评', '', f'HEAD: `{head}`；离线回放 30/30，Memory、完整用户 payload、level_after、删除记录均一致。', '',
             '## 新 status 分布', '', table(['特质', *statuses], [[s, *distribution[s].values()] for s in distribution]), '']
    for scope in cross:
        lines += [f'## 旧 → 新对照：{scope}', '', table(['旧 status', *statuses], [[o, *cross[scope][o].values()] for o in old_statuses]), '']
    lines += ['## 合法性计数的范围', '',
              f"特质层面（有效格式 + 稳定性 + 去证据）：旧自动通过 {trait_counts['old_automatic_pass']}/30，新自动通过 {trait_counts['new_automatic_pass']}/30，待依据判定 {n}/30。", '',
              f"完整 Final 的自动条件通过：旧 {sum(r['old_automatic_pass'] for r in final_rows)}/6，新 {sum(r['new_automatic_pass'] for r in final_rows)}/6；若全部所需依据判定为 regrounded，则最多 {sum(r['potentially_pass_after_grounding'] for r in final_rows)}/6 满足这些自动条件。", '',
              '原 final_reviews 中特质支持判定仍为空，所以严格完整合法 Final 两轮均为 0/6；不能将自动检查通过等同于可导出。未运行 curate-ground，未填任何 grounding 判定。', '']
    (OUT / 'report.md').write_text('\n'.join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
