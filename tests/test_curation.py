"""Teacher curation: pre-screen, human review contract, reviewed Memory, Final resampling and split export."""
import copy, json, unittest
from amp import curation
from amp.agent import ActiveAgent
from amp.common import TRAITS, LEVELS
from amp.evaluate import majority_baseline
from amp.scoring import OfflineTraitScorer
from amp.smoke import SyntheticMedia
from test_simple_memory import Reader, CFG

ROW = dict(id='IELTS:1', dataset='IELTS', split='train', person_id='p1', segments=[])


class Tokenizer:
    eos_token = '<eos>'

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class FinalReader(Reader):
    """Final levels follow a counter so resampled candidates differ."""
    def __init__(self):
        super().__init__(text=json.dumps(dict(observations=['Says she bakes cakes for her parents.'], candidates=[])))
        self.finals = 0

    def generate(self, messages, kind, step):
        if kind != 'final':
            return super().generate(messages, kind, step)
        level = LEVELS[self.finals % 5];self.finals += 1
        obj = {**{t: level for t in TRAITS}, 'reasoning': f'Candidate {self.finals}.',
               'contextual': [dict(trait='A', context_type='reported', context='family', expression='bakes for parents', citations=['M1'])]}
        text = json.dumps(obj)
        return obj, dict(messages=messages, kind=kind, step=step, text=text, tokens=[], offline=True)


def teacher(reader=None):
    reader = reader or FinalReader()
    t = ActiveAgent(reader, OfflineTraitScorer(), SyntheticMedia(), dict(CFG, selection_policy='queue', max_steps=2)).run(ROW)
    t['offline'] = False
    return t, reader


def review_all(reviews, action='keep'):
    for r in reviews:
        r.update(action=action, reviewer='rater1')
    return reviews


class RuleTests(unittest.TestCase):
    def test_rule_flags(self):
        self.assertEqual(curation.rule_flags('Pitch drops by 20 Hz on "good".'), ['numeric_measurement'])
        self.assertEqual(curation.rule_flags('A genuine smile, not a performed one.'), ['inferred_motive'])
        self.assertEqual(curation.rule_flags('She says she likes music.', 'video'), ['missing_channel'])
        self.assertEqual(curation.rule_flags('She says she likes music.', 'audio_video'), [])
        self.assertEqual(curation.rule_flags('Leans forward and smiles.', 'audio'), ['missing_channel'])


class PrescreenTests(unittest.TestCase):
    def test_without_judge_every_record_must_be_reviewed(self):
        t, _ = teacher()
        reviews, excluded = curation.prescreen([t], sample_rate=0.)
        records = [r for r in reviews if r['record_id']]
        self.assertTrue(records)
        self.assertTrue(all(r['priority'] == 'must' for r in records))
        self.assertTrue(any(r['kind'] == 'candidate_scan' for r in reviews))
        self.assertEqual(excluded, [])

    def test_judge_support_and_flags_set_priority(self):
        t, _ = teacher()
        checks = {t['sample_id']: {m['id']: dict(supported=True, reason='ok') for m in t['memory']['observations']}}
        reviews, _ = curation.prescreen([t], checks, sample_rate=0.)
        self.assertTrue(all(r['priority'] == 'optional' for r in reviews if r['record_id']))
        checks[t['sample_id']]['M1']['supported'] = False
        reviews, _ = curation.prescreen([t], checks, sample_rate=0.)
        self.assertEqual(next(r for r in reviews if r['record_id'] == 'M1')['priority'], 'must')
        sampled, _ = curation.prescreen([t], checks, sample_rate=1.)
        self.assertTrue(all(r['priority'] in ('must', 'sample') for r in sampled))

    def test_non_train_or_offline_is_refused(self):
        t, _ = teacher()
        for change in (dict(split='dev'), dict(offline=True)):
            with self.assertRaises(ValueError):
                curation.prescreen([dict(t, **change)])

    def test_packet_lists_items_without_labels(self):
        t, _ = teacher()
        t['labels'] = {k: 4 for k in TRAITS}
        reviews, _ = curation.prescreen([t])
        packet = curation.review_packet([t], reviews)
        self.assertIn('labels are not shown', packet)
        self.assertNotIn('"labels"', packet)
        self.assertIn('Says she bakes cakes', packet)


class ReviewContractTests(unittest.TestCase):
    def setUp(self):
        self.t, _ = teacher()
        self.reviews, _ = curation.prescreen([self.t], sample_rate=0.)

    def test_required_items_must_be_reviewed(self):
        errors, pending = curation.check_reviews([self.t], self.reviews)
        self.assertEqual(errors, [])
        self.assertTrue(pending)
        errors, pending = curation.check_reviews([self.t], review_all(self.reviews))
        self.assertEqual((errors, pending), ([], []))

    def test_review_errors(self):
        reviews = review_all(self.reviews)
        record = next(r for r in reviews if r['record_id'])
        record.update(action='edit', corrected_text='not json')
        errors, _ = curation.check_reviews([self.t], reviews)
        self.assertEqual({e['error'].split(':')[0] for e in errors}, {'reason_code must be one of (\'measurement\', \'motive\', \'modality\', \'unsupported\', \'timing\', \'speaker\', \'other\')', 'corrected_text'})
        record.update(reason_code='motive', corrected_text=json.dumps(dict(observations=['Says she bakes cakes.'], candidates=[])), reviewer='')
        errors, _ = curation.check_reviews([self.t], reviews)
        self.assertEqual([e['error'] for e in errors], ['reviewer is required'])
        record['action'] = 'approve'
        self.assertIn('action must be', curation.check_reviews([self.t], reviews)[0][0]['error'])

    def test_changed_decision_makes_review_stale(self):
        reviews = review_all(self.reviews)
        changed = copy.deepcopy(self.t)
        index = next(r['decision_index'] for r in reviews if r['record_id'])
        changed['decisions'][index]['text'] = json.dumps(dict(observations=['Something else.'], candidates=[]))
        errors, _ = curation.check_reviews([changed], reviews)
        self.assertEqual([e['error'] for e in errors], ['stale review: the decision or its source changed'])

    def test_agreement_against_judge_and_flags(self):
        reviews = [dict(action='keep', judge=dict(supported=True), flags=[], reason_code=None),
                   dict(action='edit', judge=dict(supported=True), flags=['inferred_motive'], reason_code='motive'),
                   dict(action='drop', judge=dict(supported=False), flags=['numeric_measurement'], reason_code='measurement'),
                   dict(action='keep', judge=dict(supported=False), flags=[], reason_code=None)]
        a = curation.agreement(reviews)
        self.assertEqual(a['judged_and_reviewed'], 4)
        self.assertEqual((a['agreement'], a['judge_miss_rate'], a['judge_false_alarm_rate'], a['flag_precision']), (.5, .5, .5, 1.))
        self.assertEqual(a['reason_codes'], dict(motive=1, measurement=1))


class ReviewedMemoryTests(unittest.TestCase):
    def test_edit_drop_and_unaccepted_records(self):
        t, _ = teacher()
        reviews, _ = curation.prescreen([t], sample_rate=0.)
        review_all(reviews)
        record = next(r for r in reviews if r['record_id'] == 'M1')
        fixed = json.dumps(dict(observations=['Says she bakes for her parents.'], candidates=[]))
        record.update(action='edit', reason_code='unsupported', corrected_text=fixed)
        memory, checks, dropped = curation.reviewed_memory(t, reviews)
        self.assertEqual(memory['observations'][0]['content'], fixed)
        self.assertEqual(memory['observations'][0]['semantic_review'], 'human_edited')
        self.assertTrue(checks['M1']['supported'])
        self.assertEqual(t['memory']['observations'][0]['content'], t['decisions'][record['decision_index']]['text'])  # original untouched
        record.update(action='drop', corrected_text=None)
        memory, checks, dropped = curation.reviewed_memory(t, reviews)
        self.assertNotIn('M1', [r['id'] for r in memory['observations']])
        self.assertIn('M1', dropped)


class FinalAndExportTests(unittest.TestCase):
    def setUp(self):
        self.t, self.reader = teacher()
        self.reviews = review_all(curation.prescreen([self.t], sample_rate=0.)[0])
        memory, _, _ = curation.reviewed_memory(self.t, self.reviews)
        self.agent = ActiveAgent(self.reader, None, None, CFG)
        self.resampled = [curation.resample_final(self.agent, self.t, memory, 3)]

    def test_resample_uses_reviewed_memory_and_differs(self):
        item = self.resampled[0]
        self.assertEqual(len(item['candidates']), 3)
        self.assertEqual(len({c['final']['O']['level'] for c in item['candidates']}), 3)
        payload = json.loads(item['candidates'][0]['decision']['messages'][-1]['content'][-1]['text'])
        self.assertIn('Says she bakes cakes', json.dumps(payload['memory']))
        self.assertNotIn('labels', json.dumps(payload))
        packet = curation.final_packet(self.resampled)
        self.assertIn('labels are not shown', packet)
        self.assertIn('supported', packet)

    def choose(self, index, verdict='supported', **change):
        choice = curation.final_review_template(self.resampled[0])
        choice.update(chosen=index, reviewer='rater1', reason='best supported', **change)
        if index is not None:
            choice['traits'] = {t: verdict for t in TRAITS}
        return [choice]

    def stable(self, levels=('low', 'low', 'medium')):
        """Candidates whose levels follow `levels`; every trait cites M1 so it can be ablated."""
        for candidate, level in zip(self.resampled[0]['candidates'], levels):
            for t in TRAITS:
                candidate['final'][t]['level'] = level
            candidate['contextual'] = [dict(trait=t, context_type='reported', context='family', expression='bakes',
                                            citations=['M1']) for t in TRAITS]

    def ablations(self, choices, status='changed'):
        item = self.resampled[0]
        return [dict(sample_id=item['sample_id'], memory_fingerprint=item['memory_fingerprint'], chosen=choices[0]['chosen'],
                     traits={t: dict(status=status, level_after=None) for t in TRAITS})]

    def export(self, choices, ablations=None):
        return curation.export_curated([self.t], self.reviews, self.resampled, choices,
                                       self.ablations(choices) if ablations is None else ablations, Tokenizer())

    def test_export_gates_final_without_labels(self):
        self.stable()
        perception, final, report = self.export(self.choose(0))
        self.assertEqual(len(perception), len(self.reviews))
        self.assertTrue(all(r['split'] == 'train' and r['tokens'] for r in perception))
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]['curation']['basis'], 'human_choice_validity_gated')
        self.assertEqual(final[0]['tokens'][-5:], [ord(c) for c in '<eos>'])
        self.assertEqual(report['final_rows'], 1)
        self.assertNotIn('label', json.dumps(report['note']).replace('labels never', ''))

    def test_each_validity_gate_drops_the_final(self):
        self.stable()
        cases = [(self.choose(0, verdict='unsupported'), None, 'trait_unsupported'),
                 (self.choose(0, verdict=None), None, 'trait_review_missing'),
                 (self.choose(2), None, 'unstable'),  # medium appears once in three
                 (self.choose(0), [], 'ablation_missing'),
                 (self.choose(0), 'unchanged', 'evidence_insensitive'),
                 (self.choose(0), 'uncited', 'evidence_insensitive'),
                 (self.choose(0, labels_seen=True), None, 'chosen_with_labels_visible'),
                 (self.choose(None), None, 'no_candidate_chosen')]
        for choices, ablation, reason in cases:
            ablations = self.ablations(choices, ablation) if isinstance(ablation, str) else ablation
            _, final, report = self.export(choices, ablations)
            self.assertEqual(final, [], reason)
            self.assertEqual(report['dropped'][-1]['reason'], reason)

    def test_stability_uses_share_of_candidates(self):
        self.stable(('low', 'low', 'medium'))
        stable = curation.stability(self.resampled[0], 0)
        self.assertTrue(all(stable.values()))
        self.assertFalse(any(curation.stability(self.resampled[0], 2).values()))

    def test_ablation_removes_cited_records_per_trait(self):
        class Sensitive(FinalReader):
            """High while M1 is in Memory; null once it is removed."""
            def generate(self, messages, kind, step):
                if kind != 'final':
                    return super().generate(messages, kind, step)
                self.calls = getattr(self, 'calls', 0)+1
                memory = json.loads(messages[-1]['content'][-1]['text'])['memory']
                level = 'high' if 'Says she bakes' in json.dumps(memory) else None
                obj = {**{t: level for t in TRAITS}, 'reasoning': 'r', 'contextual': []}
                return obj, dict(messages=messages, kind=kind, step=step, text=json.dumps(obj), tokens=[], offline=True)
        self.stable(('high', 'high', 'high'))
        self.resampled[0]['candidates'][0]['contextual'] = [dict(trait='A', context_type='reported', context='family',
                                                                 expression='bakes', citations=['M1'])]
        reader = Sensitive()
        agent = ActiveAgent(reader, None, None, CFG)
        result = curation.ablate_final(agent, self.t, self.resampled[0], 0)
        self.assertEqual(result['traits']['A'], dict(status='changed', level_after=None, removed=['M1']))
        self.assertEqual(result['traits']['O']['status'], 'uncited')
        self.assertEqual(reader.calls, 1)  # only the one cited, non-null trait is re-run
        self.assertEqual(result['memory_fingerprint'], self.resampled[0]['memory_fingerprint'])

    def test_edited_perception_target_is_retokenized(self):
        self.stable()
        record = next(r for r in self.reviews if r['record_id'] == 'M1')
        fixed = json.dumps(dict(observations=['Says she bakes for her parents.'], candidates=[]))
        record.update(action='edit', reason_code='unsupported', corrected_text=fixed)
        perception, _, report = self.export(self.choose(0))
        row = next(r for r in perception if r['curation']['review_key'] == record['key'])
        self.assertEqual(row['text'], fixed)
        self.assertEqual(row['tokens'], [ord(c) for c in fixed+'<eos>'])
        self.assertTrue(row['curation']['human_edited'])
        self.assertNotIn('format_mode', row)
        self.assertEqual(report['perception_by_basis'].get('human_edit'), 1)

    def test_incomplete_reviews_block_export(self):
        self.reviews[0]['action'] = None
        self.reviews[0]['priority'] = 'must'
        with self.assertRaises(ValueError):
            self.export(self.choose(0))


class MajorityBaselineTests(unittest.TestCase):
    def test_majority_level_per_trait(self):
        train = [dict(dataset='IELTS', split='train', labels={t: level for t in TRAITS}) for level in (1, 1, 2)]
        lookup = {'a': dict(labels={t: 1 for t in TRAITS}), 'b': dict(labels={t: 3 for t in TRAITS})}
        base = majority_baseline([dict(sample_id='a'), dict(sample_id='b')], lookup, train, 'IELTS')
        self.assertEqual(base['traits']['O']['level'], 'low')
        self.assertEqual((base['mean_accuracy'], base['mean_ordinal_mae']), (.5, 1.))
        self.assertIsNone(majority_baseline([], lookup, train, 'RecruitView'))


if __name__ == '__main__':
    unittest.main()
