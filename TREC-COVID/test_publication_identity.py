"""Identity conflict/bridge and runtime selection contracts for publication grouping."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from publication_identity import PublicationGroups,author_keys,clean_identifiers,group_records


def record(i,title='Clinical outcome comparison for a distinctive respiratory intervention',doi=None,pmid=None,
           authors='Smith, Alice',year='2020',kind='journal',s2=None):
    return dict(id=i,title=title,identifiers=clean_identifiers({'dois':[doi]if doi else [],'pmids':[pmid]if pmid else []}),
                authors=author_keys(authors),years={year}if year else set(),kind=kind,conflicted=False,s2_work_ids={s2}if s2 else set())


class IdentityTests(unittest.TestCase):
    def test_known_style_missing_identifier_alias(self):
        a=record('A',title='The timing of labor epidurals in COVID-19 parturients: a balance of risk and benefit.',doi='10.1213/ane.0000000000004974',authors='Mullington, Christopher J; Kua, Justin; Malhotra, Surbhi')
        b=record('B',title='The timing of labor epidurals in COVID-19 parturients: a balance of risk and benefit',authors='Mullington, Christopher J.; Kua, Justin; Malhotra, Surbhi')
        self.assertEqual(group_records([a,b])[0],[['A','B']])

    def test_generic_title_without_ids_not_combined(self):
        self.assertEqual(group_records([record('A',title='COVID-19'),record('B',title='COVID-19')])[0],[])

    def test_conflicting_doi_rejects_whole_identifierless_bridge(self):
        groups,_,reject=group_records([record('A',doi='10.1000/one'),record('B'),record('C',doi='10.1000/two')])
        self.assertEqual(groups,[]);self.assertTrue(reject)

    def test_conflicting_other_ids_rejects_strong_component(self):
        groups,_,reject=group_records([record('A',doi='10.1000/one',pmid='1'),record('B',doi='10.1000/one',pmid='2')])
        self.assertEqual(groups,[]);self.assertTrue(reject)

    def test_different_authors_years_and_titles_not_weak_matches(self):
        for other in [record('B',authors='Smith, Bob'),record('B',year='2019'),record('B',title='Different respiratory intervention clinical outcomes')]:
            self.assertEqual(group_records([record('A'),other])[0],[])

    def test_known_preprint_journal_versions_remain_separate(self):
        self.assertEqual(group_records([record('A',kind='preprint'),record('B',kind='journal')])[0],[])
        self.assertEqual(group_records([record('A',kind='preprint',doi='10.1000/one'),record('B',kind='journal',doi='10.1000/one')])[0],[])

    def test_correction_title_not_merged_by_shared_identifier(self):
        self.assertEqual(group_records([record('A',doi='10.1000/one'),record('B',title='Correction: Clinical outcome comparison for a distinctive respiratory intervention',doi='10.1000/one')])[0],[])

    def test_verified_bilingual_full_title_segment(self):
        title='Safety and efficacy of anesthetic regimens for parturients undergoing Cesarean delivery'
        a=record('A',title="Sécurité et efficacité de différents modes anesthésiques pendant la césarienne./ "+title,s2='123')
        b=record('B',title=title,s2='123',doi='10.1000/paper')
        groups,methods,_=group_records([a,b])
        self.assertEqual(groups,[['A','B']]);self.assertIn('shared_recorded_s2_work_title_variant_authors_year',methods[('A','B')])

    def test_verified_coronavirus_expansion(self):
        a=record('A',title='Considerations for Heart Failure Care During the COVID-19 Pandemic',s2='123')
        b=record('B',title='Considerations for Heart Failure Care During the Coronavirus Disease 2019 (COVID-19) Pandemic',s2='123',doi='10.1000/paper')
        self.assertEqual(group_records([a,b])[0],[['A','B']])

    def test_title_variant_needs_same_work_authors_and_year(self):
        title='Considerations for Heart Failure Care During the Coronavirus Disease 2019 (COVID-19) Pandemic'
        a=record('A',title='Considerations for Heart Failure Care During the COVID-19 Pandemic',s2='123')
        for b in [record('B',title=title,s2='456'),record('B',title=title),
                  record('B',title=title,s2='123',authors='Smith, Bob'),record('B',title=title,s2='123',year='2019')]:
            self.assertEqual(group_records([a,b])[0],[])

    def test_variant_whole_component_identifiers_and_versions_guard(self):
        title='Considerations for Heart Failure Care During the Coronavirus Disease 2019 (COVID-19) Pandemic'
        for kwargs in [dict(doi='10.1000/two'),dict(kind='preprint')]:
            a=record('A',title='Considerations for Heart Failure Care During the COVID-19 Pandemic',s2='123',doi='10.1000/one')
            b=record('B',title=title,s2='123',**kwargs)
            self.assertEqual(group_records([a,b])[0],[])
        # The identifier-less middle member must not bridge two DOIs via variants.
        a=record('A',title=title,s2='123',doi='10.1000/one')
        b=record('B',title='Considerations for Heart Failure Care During the COVID-19 Pandemic',s2='123')
        c=record('C',title=title,s2='123',doi='10.1000/two')
        self.assertEqual(group_records([a,b,c])[0],[])

    def test_s2_alone_or_arbitrary_substring_never_suffices(self):
        title='Clinical outcome comparison for a distinctive respiratory intervention'
        a=record('A',title=title,s2='123')
        for other in [record('B',title='A follow-up report about '+title,s2='123'),
                      record('B',title='Introduction / '+title,s2='123'),
                      record('B',title='COVID-19',s2='123')]:
            self.assertEqual(group_records([a,other])[0],[])

    def test_runtime_keeps_first_candidate_without_score_or_payload_change(self):
        payload={'document_ids':['A','B','C','D'],'groups':{'pub:g':{'aliases':['A','B'],'representative_id':'B'}}}
        model=PublicationGroups(payload,{'groups_sha256':'x','dataset':{}})
        pairs=[('A',5.0),('B',4.0),('C',3.0),('D',2.0)]
        self.assertEqual(model.unique_candidates(pairs,limit=3),[pairs[0],pairs[2],pairs[3]])
        self.assertEqual(pairs[1],('B',4.0));self.assertEqual(model.aliases('A'),['A','B'])
        with self.assertRaises(KeyError):model.group_for('missing')

    def test_group_file_tampering_rejected(self):
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'groups.json';payload={'format_version':1,'dataset':{},'document_ids':['A'],'groups':{}}
            raw=json.dumps(payload).encode();path.write_bytes(raw)
            path.with_name('manifest.json').write_text(json.dumps({'dataset':{},'groups_sha256':hashlib.sha256(raw).hexdigest()}))
            self.assertEqual(PublicationGroups.load(path).group_for('A'),'id:A')
            path.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):PublicationGroups.load(path)

    def test_dataset_id_order_and_count_must_match(self):
        payload={'document_ids':['A','B'],'groups':{}}
        digest=hashlib.sha256(json.dumps(['A','B'],separators=(',',':')).encode()).hexdigest()
        manifest={'groups_sha256':'x','dataset':{'documents':2,'ordered_ids_sha256':digest}}
        self.assertEqual(PublicationGroups(payload,manifest).group_for('B'),'id:B')
        with self.assertRaises(ValueError):PublicationGroups(dict(payload,document_ids=['B','A']),manifest)
        with self.assertRaises(ValueError):PublicationGroups(dict(payload,document_ids=['A']),manifest)


if __name__=='__main__':unittest.main()
