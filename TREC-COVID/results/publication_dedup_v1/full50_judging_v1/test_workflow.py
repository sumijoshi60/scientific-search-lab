"""Strict evidence-bound decision fixtures, with no network or models."""
from copy import deepcopy
import unittest

from workflow import check_packet,stable_publication_top10


class DecisionChecks(unittest.TestCase):
    def packet(self,scope='title_and_abstract',kind='abstract'):
        return dict(packet_id='JG-fixture',evidence_scope=scope,
            questions=[dict(query_id='Q')],blocks=[dict(locator='/abstract',kind=kind,text='Clear useful evidence for the requested comparison.')])

    def decision(self):
        return [dict(packet_id='JG-fixture',query_id='Q',grade=1,status='graded',
            evidence_excerpt='Clear useful evidence',source_locator='/abstract',rationale='Useful partial evidence.',uncertainty='')]

    def test_original_abstract_evidence_is_allowed(self):
        self.assertEqual(check_packet(self.packet(),self.decision())['Q']['grade'],1)

    def test_full_text_cannot_be_graded_from_abstract(self):
        with self.assertRaises(AssertionError):check_packet(self.packet('verified_full_text'),self.decision())

    def test_title_or_reference_only_evidence_is_rejected(self):
        for kind in ['title','reference','references']:
            with self.assertRaises(AssertionError):check_packet(self.packet(kind=kind),self.decision())

    def test_invented_quote_wrong_query_or_invalid_grade_rejected(self):
        for edit in [dict(evidence_excerpt='not in this source'),dict(query_id='OTHER'),dict(grade=True),dict(grade=3)]:
            row=self.decision();row[0].update(edit)
            with self.assertRaises(AssertionError):check_packet(self.packet(),row)

    def test_unknown_evidence_can_stay_ungraded(self):
        row=self.decision();row[0].update(grade=None,status='needs_review',evidence_excerpt='',source_locator='')
        self.assertIsNone(check_packet(self.packet(),row)['Q']['grade'])

    def test_duplicate_questions_and_locators_are_rejected(self):
        with self.assertRaises(AssertionError):check_packet(self.packet(),self.decision()*2)
        p=self.packet();p['blocks']*=2
        with self.assertRaises(AssertionError):check_packet(p,self.decision())

    def test_stable_collapse_reaches_ten_unique_publications(self):
        class Groups:
            def group_for(self,d):return 'same' if d in ['a','b']else d
        ranking=['a','b']+[str(i)for i in range(20)]
        self.assertEqual(stable_publication_top10(ranking,Groups()),['a']+[str(i)for i in range(9)])


if __name__=='__main__':unittest.main()
