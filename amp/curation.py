"""Teacher data curation for SFT: automatic pre-screen, human review, Final resampling, split export.

Perception targets (coarse scan and Observe outputs) are judged only for fidelity to
their source. Final targets are resampled on the reviewed Memory and gated without
labels by validity checks: a reviewer who does not see labels judges whether the cited
evidence supports each trait conclusion; the chosen level must recur across resamples;
and removing a trait's cited records must change that trait's conclusion. Labels never
enter curation. Rule flags and Judge verdicts prioritize review; they are not verdicts.
"""
import random
import re
from collections import Counter
from copy import deepcopy
from .common import TRAITS, digest, parse_json
from .perception import decode_observation
from .state import memory_records, record_source

RULES = {
    'numeric_measurement': r'\b\d+(?:\.\d+)?\s?(?:Hz|kHz|ms|milliseconds?|semitones?|dB|%)(?![A-Za-z])|\bF0\b',
    'inferred_motive': r'\b(?:genuine(?:ly)?|authentic(?:ity|ally)?|performed|performative|rehears\w*|decept\w*|deceiv\w*|fake|masking|impression management|true motive)',
}
# Missing-channel words: a video-only read cannot hear, an audio-only read cannot see.
MISSING_CHANNEL = {
    'video': r'\b(?:says?|said|saying|voice|tone|pitch|hear[sd]?|audible|laugh(?:s|ed|ing)?|filler|intonation)\b',
    'audio': r'\b(?:gaze|gestur\w*|smil\w*|nod(?:s|ded|ding)?|posture|eye contact|frown\w*|lean(?:s|ed|ing)?|facial)\b',
}
ACTIONS = ('keep', 'edit', 'drop')
REASON_CODES = ('measurement', 'motive', 'modality', 'unsupported', 'timing', 'speaker', 'other')
PERCEPTION_KINDS = ('candidate_scan', 'memory')
TRAIT_VERDICTS = ('supported', 'unsupported')


def rule_flags(text, modality=None):
    flags = [name for name, pattern in RULES.items() if re.search(pattern, text, re.I)]
    if modality in MISSING_CHANNEL and re.search(MISSING_CHANNEL[modality], text, re.I):
        flags.append('missing_channel')
    return flags


def decision_observation(trajectory, decision):
    """The source observation a decision responded to."""
    if decision['kind'] == 'candidate_scan':
        return trajectory['observations'][decision['source_observation_id']]
    return trajectory['observations'][next(s['observation_id'] for s in trajectory['steps'] if s['index'] == decision['step'])]


def decision_source(trajectory, decision):
    source = decision_observation(trajectory, decision)
    return dict(time=list(source['time']), modality=source['modality'])


def decision_fingerprint(trajectory, index):
    decision = trajectory['decisions'][index]
    return digest(dict(sample_id=trajectory['sample_id'], index=index, kind=decision['kind'], text=decision['text'],
                       source=decision_source(trajectory, decision)))


def perception_items(trajectory):
    """Reviewable perception decisions; failed, truncated or invalid outputs are excluded with a reason."""
    items, excluded = [], []
    for index, decision in enumerate(trajectory['decisions']):
        if decision['kind'] not in PERCEPTION_KINDS:
            continue
        reason = ('generation_failed' if decision.get('generation_failed') else 'truncated' if decision.get('truncated')
                  else 'invalid_candidates' if decision.get('candidate_output_valid') is False else None)
        if reason is None and decision['kind'] == 'memory' and not decision.get('proposal_repair') and decode_observation(decision['text'])['errors']:
            reason = 'invalid_observation_protocol'
        if reason:
            excluded.append(dict(sample_id=trajectory['sample_id'], decision_index=index, reason=reason))
            continue
        record_id = (decision.get('stored_ids') or [None])[0] if decision['kind'] == 'memory' and not decision.get('proposal_repair') else None
        items.append(dict(index=index, decision=decision, record_id=record_id, source=decision_source(trajectory, decision)))
    return items, excluded


def review_text(decision):
    if decision['kind'] == 'memory' and not decision.get('proposal_repair'):
        obj = parse_json(decision['text'])
        return '\n'.join(obj['observations'])
    return decision['text']


def prescreen(trajectories, judge_checks=None, sample_rate=.2, seed=42):
    """Review template: flagged or Judge-unsupported items must be reviewed, a sample of the rest checks the Judge."""
    if not 0 <= sample_rate <= 1:
        raise ValueError('sample_rate must be in [0,1]')
    rng = random.Random(seed)
    reviews, excluded = [], []
    for trajectory in trajectories:
        if trajectory.get('split') != 'train' or trajectory.get('offline'):
            raise ValueError('Curation uses genuine train trajectories only')
        checks = (judge_checks or {}).get(trajectory['sample_id'])
        items, skipped = perception_items(trajectory)
        excluded.extend(skipped)
        for item in items:
            decision, record_id = item['decision'], item['record_id']
            flags = rule_flags(review_text(decision), item['source']['modality'])
            check = checks.get(record_id) if checks is not None and record_id else None
            judged = check.get('supported') if check else None
            priority = 'must' if flags or judged is False or (record_id and checks is None) else None
            if priority is None:
                priority = 'sample' if rng.random() < sample_rate else 'optional'
            reviews.append(dict(key=f"{trajectory['sample_id']}#{item['index']}", sample_id=trajectory['sample_id'],
                                decision_index=item['index'], kind=decision['kind'], record_id=record_id,
                                proposal_repair=bool(decision.get('proposal_repair')), source=item['source'],
                                fingerprint=decision_fingerprint(trajectory, item['index']), priority=priority, flags=flags,
                                judge=dict(supported=judged, reason=check.get('reason')) if check else None,
                                action=None, corrected_text=None, reason_code=None, reason='', reviewer=''))
    return reviews, excluded


def validate_corrected(kind, text, proposal_repair=False):
    obj = parse_json(text)
    if kind == 'memory' and not proposal_repair:
        if decode_observation(text)['errors']:
            raise ValueError('corrected_text must be {"observations":[...],"candidates":[...]}')
    elif kind == 'memory':
        if not isinstance(obj, dict) or set(obj) != {'candidates'} or not isinstance(obj['candidates'], list):
            raise ValueError('corrected_text must be {"candidates":[...]}')
    else:
        if not isinstance(obj, dict) or set(obj) != {'summary', 'candidates'} or not isinstance(obj['summary'], str) or not obj['summary'].strip():
            raise ValueError('corrected_text must be {"summary":"...","candidates":[...]}')
    candidates = obj['candidates']
    if not isinstance(candidates, list) or any(not isinstance(c, dict) or set(c) != {'local_time', 'modality', 'hint', 'goal'} for c in candidates):
        raise ValueError('Each candidate needs local_time, modality, hint and goal')


def check_reviews(trajectories, reviews):
    """Return (errors, pending): structural problems and required items that are not reviewed yet."""
    by_id = {t['sample_id']: t for t in trajectories}
    errors, pending, seen = [], [], set()
    for review in reviews:
        key = review['key']
        if key in seen:
            errors.append(dict(key=key, error='duplicate review'))
            continue
        seen.add(key)
        trajectory = by_id.get(review['sample_id'])
        try:
            if trajectory is None or decision_fingerprint(trajectory, review['decision_index']) != review['fingerprint']:
                raise ValueError('stale review: the decision or its source changed')
        except (IndexError, KeyError, StopIteration):
            errors.append(dict(key=key, error='stale review: the decision or its source changed'))
            continue
        except ValueError as error:
            errors.append(dict(key=key, error=str(error)))
            continue
        action = review.get('action')
        if action is None:
            if review['priority'] in ('must', 'sample'):
                pending.append(key)
            continue
        if action not in ACTIONS:
            errors.append(dict(key=key, error=f'action must be one of {ACTIONS}'))
            continue
        if not str(review.get('reviewer') or '').strip():
            errors.append(dict(key=key, error='reviewer is required'))
        if action in ('edit', 'drop') and review.get('reason_code') not in REASON_CODES:
            errors.append(dict(key=key, error=f'reason_code must be one of {REASON_CODES}'))
        if action == 'edit':
            try:
                validate_corrected(review['kind'], review.get('corrected_text') or '', review.get('proposal_repair'))
            except (ValueError, TypeError) as error:
                errors.append(dict(key=key, error=f'corrected_text: {error}'))
        elif review.get('corrected_text'):
            errors.append(dict(key=key, error='corrected_text is only used with action edit'))
    return errors, pending


def accepted(review):
    """Accepted perception target: a human keep/edit; or, unsampled and unflagged, a record the Judge supported
    or a scan/parameter-repair output (the Judge does not check those)."""
    if review.get('action') in ('keep', 'edit'):
        return 'human_edit' if review['action'] == 'edit' else 'human_keep'
    if review.get('action') is None and review['priority'] == 'optional':
        if review.get('record_id'):
            return 'judge' if (review.get('judge') or {}).get('supported') is True else None
        return 'unflagged'
    return None


def agreement(reviews):
    """Judge and rule flags against human decisions on items that have both."""
    pairs = [(r['judge']['supported'], r['action'] == 'keep') for r in reviews
             if r.get('action') and r.get('judge') and isinstance(r['judge'].get('supported'), bool)]
    flagged = [r['action'] == 'keep' for r in reviews if r.get('action') and r['flags']]
    count = Counter((j, h) for j, h in pairs)
    judge_ok = count[True, True]+count[True, False]
    judge_bad = count[False, True]+count[False, False]
    return dict(
        judged_and_reviewed=len(pairs),
        agreement=(count[True, True]+count[False, False])/len(pairs) if pairs else None,
        judge_miss_rate=count[True, False]/judge_ok if judge_ok else None,
        judge_false_alarm_rate=count[False, True]/judge_bad if judge_bad else None,
        flagged_reviewed=len(flagged),
        flag_precision=sum(not keep for keep in flagged)/len(flagged) if flagged else None,
        reason_codes=dict(Counter(r['reason_code'] for r in reviews if r.get('action') in ('edit', 'drop'))),
        actions=dict(Counter(r.get('action') or 'unreviewed' for r in reviews)))


def reviewed_memory(trajectory, reviews, judge_checks=None):
    """Apply record reviews to Memory; return (memory, record checks usable by Final judging, dropped record IDs).

    Records without an accepted review (dropped, invalid or not supported) leave the Memory Final reads.
    """
    by_record = {r['record_id']: r for r in reviews if r['sample_id'] == trajectory['sample_id'] and r.get('record_id')}
    memory = deepcopy(trajectory['memory'])
    kept, checks, dropped = [], {}, []
    for record in memory_records(memory).values():
        review = by_record.get(record['id'])
        basis = accepted(review) if review else None
        if basis is None:
            dropped.append(record['id'])
            continue
        if review['action'] == 'edit':
            record['content'] = review['corrected_text']
            record['semantic_review'] = 'human_edited'
        elif basis == 'human_keep':
            record['semantic_review'] = 'human_kept'
        kept.append(record)
        source = record_source(record, trajectory['observations'])
        if basis == 'judge':
            checks[record['id']] = (judge_checks or {})[record['id']]
        else:
            checks[record['id']] = dict(supported=True, reason='Human review against the source',
                                        record_fingerprint=digest(record), source_fingerprint=digest(source))
    memory['observations'] = kept
    return memory, checks, dropped


def final_inputs(trajectory):
    pending = sum(x.get('status') == 'pending' for x in trajectory.get('pool', []))
    perception_end = dict(reason=trajectory['stop_reason'], observations=len(trajectory['steps']), pending_candidates=pending)
    question = next((o.get('question', '') for o in trajectory['observations'].values()), '')
    return perception_end, question


def resample_final(agent, trajectory, memory, k):
    """K Final generations on fixed (reviewed) Memory, with the trajectory's own perception end and question."""
    if k < 2:
        raise ValueError('k must be at least 2: the stability check compares resampled Finals')
    perception_end, question = final_inputs(trajectory)
    candidates = []
    for index in range(k):
        result = agent.final_stage(memory, trajectory['observations'], question, perception_end, trajectory['score'], len(trajectory['steps']))
        candidates.append(dict(index=index, **{key: result[key] for key in ('final', 'final_explanation', 'final_status', 'final_error',
                                                                             'contextual', 'contextual_errors', 'decision')}))
    return dict(sample_id=trajectory['sample_id'], memory=memory, memory_fingerprint=digest(memory), candidates=candidates)


def final_review_template(resampled):
    """Choose a candidate, then judge each trait of it: supported (the cited findings warrant this level, or null when
    support is missing) or unsupported (setting-required, absent or cut-off behavior used as strong evidence, opposing
    findings ignored, or a level where null is warranted)."""
    return dict(sample_id=resampled['sample_id'], memory_fingerprint=resampled['memory_fingerprint'],
                candidates=len(resampled['candidates']), chosen=None, traits={t: None for t in TRAITS},
                reviewer='', reason='', labels_seen=False)


def stability(resampled, chosen):
    """Per trait: the chosen level (or null) recurs in at least half of the resampled Finals."""
    candidates = resampled['candidates']
    levels = {t: [c['final'][t]['level'] for c in candidates] for t in TRAITS}
    target = candidates[chosen]['final']
    return {t: 2*levels[t].count(target[t]['level']) >= len(candidates) for t in TRAITS}


def trait_citations(candidate):
    cited = {t: [] for t in TRAITS}
    for item in candidate['contextual']:
        cited[item['trait']] += [ref for ref in item['citations'] if ref not in cited[item['trait']]]
    return cited


GROUNDING_VERDICTS = ('regrounded', 'persisted_removed', 'unsupported')
ABLATION_PASS = ('null', 'abstained', 'level_changed')


def ablation_status(level_before, level_after, resampled_levels, citations_after):
    """Outcome of re-running Final without a trait's cited records, against the resampling noise on full Memory.

    abstained: null after removal; level_changed: a level no full-Memory resample produced; unsupported: the
    level stays within resampling noise with no remaining citation; needs_grounding_review: the level stays within
    noise and the description cites remaining records, so whether it re-grounds on them must be judged.
    """
    if level_after is None:
        return 'abstained'
    if level_after not in resampled_levels:
        return 'level_changed'
    if not citations_after:
        return 'unsupported'
    return 'needs_grounding_review'


def findings(record):
    text = decode_observation(record['content'])['observations']
    return [line for line in text.split('\n') if line.strip()]


def ablate_final(agent, trajectory, resampled, chosen):
    """Evidence reliance: for each non-null trait, re-run Final without that trait's cited records.

    A same level is not proof of ignoring evidence (other records may describe the same behavior) and a changed
    level may be sampling noise, so the level is compared with all resampled levels, and the description after
    removal (its contextual items, citations and shared reasoning) is kept for a grounding review: does it re-ground
    on remaining records, or restate removed content? Uncited: reliance cannot be shown. One call per cited trait.
    Run greedily where possible.
    """
    candidate = resampled['candidates'][chosen]
    perception_end, question = final_inputs(trajectory)
    records = memory_records(resampled['memory'])
    traits = {}
    for t, refs in trait_citations(candidate).items():
        level = candidate['final'][t]['level']
        levels = list(dict.fromkeys(c['final'][t]['level'] for c in resampled['candidates']))
        base = dict(level_before=level, resampled_levels=levels, removed=refs, grounding=None, judge_grounding=None,
                    before=dict(contextual=[c for c in candidate['contextual'] if c['trait'] == t], reasoning=candidate['final_explanation']))
        if level is None:
            traits[t] = dict(base, status='null', level_after=None)
            continue
        if not refs:
            traits[t] = dict(base, status='uncited', level_after=None)
            continue
        memory = deepcopy(resampled['memory'])
        memory['observations'] = [r for r in memory['observations'] if r['id'] not in refs]
        result = agent.final_stage(memory, trajectory['observations'], question, perception_end, trajectory['score'], len(trajectory['steps']))
        after_items = [c for c in result['contextual'] if c['trait'] == t]
        citations = list(dict.fromkeys(ref for c in after_items for ref in c['citations']))
        base.update(removed_findings={ref: findings(records[ref]) for ref in refs},
                    after=dict(contextual=after_items, reasoning=result['final_explanation'], citations=citations,
                               cited_findings={ref: findings(records[ref]) for ref in citations if ref in records}))
        if result['final_status'] != 'generated':
            traits[t] = dict(base, status='unavailable', level_after=None)
            continue
        after = result['final'][t]['level']
        traits[t] = dict(base, status=ablation_status(level, after, levels, citations), level_after=after)
    return dict(sample_id=resampled['sample_id'], memory_fingerprint=resampled['memory_fingerprint'], chosen=chosen, traits=traits)


def judge_grounding(judge, ablations):
    """Fill judge_grounding (with its reason) for traits that need a grounding review; human grounding stays separate."""
    result = deepcopy(ablations)
    for ablation in result:
        for t in TRAITS:
            item = ablation['traits'][t]
            if item['status'] == 'needs_grounding_review':
                verdict = judge.check_grounding(t, item)
                item.update(judge_grounding=verdict['verdict'], judge_reason=verdict['reason'])
    return result


def ablation_verdict(ablation):
    """(reason or None, basis) for the evidence-reliance gate. A human grounding verdict overrides the Judge's."""
    statuses = [ablation['traits'][t]['status'] for t in TRAITS]
    if any(s not in ABLATION_PASS+('needs_grounding_review',) for s in statuses):
        return 'evidence_insensitive', None
    review = [ablation['traits'][t] for t in TRAITS if ablation['traits'][t]['status'] == 'needs_grounding_review']
    verdicts = [(r.get('grounding'), 'human') if r.get('grounding') else (r.get('judge_grounding'), 'judge') for r in review]
    if any(v is None for v, _ in verdicts):
        return 'grounding_review_missing', None
    if any(v != 'regrounded' for v, _ in verdicts):
        return 'evidence_not_regrounded', None
    bases = {b for _, b in verdicts}
    return None, 'automatic' if not bases else 'judge' if 'judge' in bases else 'human'


def final_gate(item, choice, ablation):
    """The first failed check for a chosen Final, or None when it passes every label-free check."""
    if item is None or item['memory_fingerprint'] != choice['memory_fingerprint']:
        return 'stale_or_missing_resample'
    if choice.get('chosen') is None:
        return 'no_candidate_chosen'
    if not str(choice.get('reviewer') or '').strip():
        return 'reviewer_missing'
    if choice.get('labels_seen'):
        return 'chosen_with_labels_visible'
    candidate = item['candidates'][choice['chosen']]
    if candidate['final_status'] != 'generated' or candidate['contextual_errors']:
        return 'invalid_final'
    verdicts = choice.get('traits') or {}
    if any(verdicts.get(t) not in TRAIT_VERDICTS for t in TRAITS):
        return 'trait_review_missing'
    if any(verdicts[t] != 'supported' for t in TRAITS):
        return 'trait_unsupported'
    if not all(stability(item, choice['chosen']).values()):
        return 'unstable'
    if ablation is None or ablation['memory_fingerprint'] != item['memory_fingerprint'] or ablation['chosen'] != choice['chosen']:
        return 'ablation_missing'
    return ablation_verdict(ablation)[0]


def export_curated(trajectories, reviews, resampled, final_reviews, ablations, tokenizer):
    """Return (perception rows, Final rows, report). No label is read: Final rows pass label-free validity checks."""
    errors, pending = check_reviews(trajectories, reviews)
    if errors or pending:
        raise ValueError(f'Reviews are incomplete: {len(errors)} errors, {len(pending)} required items unreviewed')
    if tokenizer is None or not getattr(tokenizer, 'eos_token', None):
        raise ValueError('Export requires the student tokenizer and its EOS token')
    by_id = {t['sample_id']: t for t in trajectories}

    def row(decision, text, sample_id, edited, basis, key):
        result = {k: v for k, v in decision.items() if k not in ('failed_attempts', 'format_mode', 'choice_texts')} if edited else dict(decision)
        result.update(text=text, sample_id=sample_id, split='train', curation=dict(basis=basis, human_edited=edited, review_key=key))
        if edited or not decision.get('tokens'):
            result['tokens'] = tokenizer.encode(text+tokenizer.eos_token, add_special_tokens=False)
            result['tokenization'] = 'student_tokenizer'
        return result

    perception, final_rows, dropped = [], [], []
    for review in reviews:
        basis = accepted(review)
        if basis is None:
            dropped.append(dict(key=review['key'], reason=review.get('reason_code') or 'not_accepted'))
            continue
        decision = by_id[review['sample_id']]['decisions'][review['decision_index']]
        edited = review.get('action') == 'edit'
        perception.append(row(decision, review['corrected_text'] if edited else decision['text'], review['sample_id'], edited, basis, review['key']))
    resampled_by_id = {r['sample_id']: r for r in resampled}
    ablation_by_id = {a['sample_id']: a for a in ablations}
    for choice in final_reviews:
        sample_id = choice['sample_id']
        item = resampled_by_id.get(sample_id)
        reason = final_gate(item, choice, ablation_by_id.get(sample_id))
        if reason:
            dropped.append(dict(key=f'{sample_id}#final', reason=reason))
            continue
        candidate = item['candidates'][choice['chosen']]
        final_row = row(candidate['decision'], candidate['decision']['text'], sample_id, False, 'human_choice_validity_gated', f'{sample_id}#final')
        final_row['curation']['ablation_basis'] = ablation_verdict(ablation_by_id[sample_id])[1]
        final_rows.append(final_row)
    report = dict(perception_rows=len(perception), final_rows=len(final_rows),
                  perception_by_basis=dict(Counter(r['curation']['basis'] for r in perception)),
                  final_dropped=dict(Counter(d['reason'] for d in dropped if d['key'].endswith('#final'))),
                  dropped=dropped, agreement=agreement(reviews),
                  note='labels never enter curation: perception rows are source-reviewed; Final rows need per-trait support review, '
                       'stability across resamples, and after removing cited evidence an abstention, a level outside resampling '
                       'noise, or a description re-grounded on remaining records.')
    return perception, final_rows, report


def review_packet(trajectories, reviews):
    """Markdown for reviewers: one section per item, with source window, flags, Judge verdict and original text."""
    by_id = {t['sample_id']: t for t in trajectories}
    lines = ['# Perception review (labels are not shown)', '',
             'For each item, watch the source window and set action in reviews.json: keep, edit (corrected_text in the same JSON shape) or drop.',
             f'Edits and drops need reason_code ({", ".join(REASON_CODES)}) and a reviewer. Items marked must or sample are required.', '']
    for review in sorted(reviews, key=lambda r: (r['priority'] != 'must', r['priority'] != 'sample', r['key'])):
        trajectory = by_id[review['sample_id']]
        decision = trajectory['decisions'][review['decision_index']]
        media = [m.get('video') or m.get('audio') or m.get('image') for m in decision_observation(trajectory, decision).get('media', [])]
        lines += [f"## {review['key']}  [{review['priority']}]  {review['kind']}{' ' + review['record_id'] if review['record_id'] else ''}",
                  f"- source: {review['source']['modality']} {review['source']['time']} (recording seconds){'; media ' + ', '.join(map(str, media)) if media else ''}",
                  f"- flags: {', '.join(review['flags']) or 'none'}; judge: {review['judge'] if review['judge'] else 'not run'}", '',
                  '```', review_text(decision), '```', '']
    return '\n'.join(lines)


def final_packet(resampled):
    lines = ['# Final choice (labels are not shown)', '',
             'Choose the candidate whose levels are best supported by cited findings, that does not use setting-required or absent behavior as strong evidence, '
             'and that returns null when support is missing. Then mark each trait of the chosen candidate supported or unsupported '
             '(unsupported: the cited findings do not warrant the level, opposing findings are ignored, or null is warranted). '
             'Set chosen, traits, reviewer and reason in final_reviews.json.', '']
    for item in resampled:
        lines += [f"## {item['sample_id']}", '']
        for candidate in item['candidates']:
            levels = ' '.join(f"{t}={candidate['final'][t]['level'] or 'null'}" for t in TRAITS)
            lines += [f"### candidate {candidate['index']}  {levels}  ({candidate['final_status']})", '',
                      candidate['final_explanation'] or '', '']
            lines += [f"- [{c['trait']}/{c['context_type']}] {c['context']}: {c['expression']} ({', '.join(c['citations'])})" for c in candidate['contextual']]
            lines.append('')
    return '\n'.join(lines)


def level_distribution(finals):
    """Counts per trait level, for detecting collapse to one level."""
    return {t: dict(Counter(f[t]['level'] or 'null' for f in finals)) for t in TRAITS}

