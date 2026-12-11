"""Live isolated-database checks for matching rules and input handling."""
import json
from pathlib import Path
import unittest

import psycopg
from postgres_search import connect,PostgresSearch,ROOT

class PostgresRuleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn=connect()
        cls.conn.execute('CREATE TEMP TABLE toy(paper_id text PRIMARY KEY,body text,vec tsvector)')
        papers=[('A','dexamethasone mortality'),('B','dexamethasone dosage'),('C','mortality risk'),
                ('D','weather temperature'),('E','café children COVID-19'),('Z','')]
        with cls.conn.cursor() as cursor:
            cursor.executemany("INSERT INTO toy VALUES (%s,%s,to_tsvector('english',%s))",[(i,t,t) for i,t in papers])

    @classmethod
    def tearDownClass(cls):cls.conn.close()

    def test_or_is_any_normalized_lexeme_and_and_is_strict(self):
        cases=['dexamethasone mortality','Dexamethasone DEXAMETHASONE','CAFÉ café',"children's",'COVID-19',
               'the and of','zzzxxyyunknown','','foo | !bar',"'); DROP TABLE lab.papers; --"]
        docs={i:set(words) for i,words in self.conn.execute('SELECT paper_id,tsvector_to_array(vec) FROM toy')}
        for query in cases:
            with self.subTest(query=query):
                words=set(self.conn.execute("SELECT tsvector_to_array(to_tsvector('english',%s))",(query,)).fetchone()[0])
                expected={i for i,terms in docs.items() if words & terms}
                actual={r[0] for r in self.conn.execute("SELECT paper_id FROM toy WHERE vec @@ lab.make_query(%s,'or')",(query,))}
                self.assertEqual(actual,expected)
                strict={r[0] for r in self.conn.execute("SELECT paper_id FROM toy WHERE vec @@ lab.make_query(%s,'and')",(query,))}
                direct={r[0] for r in self.conn.execute("SELECT paper_id FROM toy WHERE vec @@ plainto_tsquery('english',%s)",(query,))}
                self.assertEqual(strict,direct);self.assertTrue(strict<=actual)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM lab.papers').fetchone()[0],171332)

    def test_example_and_unknown_rule(self):
        for mode,wanted in [('or',{'A','B','C'}),('and',{'A'})]:
            rows={r[0] for r in self.conn.execute('SELECT paper_id FROM toy WHERE vec @@ lab.make_query(%s,%s)',('dexamethasone mortality',mode))}
            self.assertEqual(rows,wanted)
        with self.assertRaises(psycopg.errors.RaiseException):self.conn.execute("SELECT lab.make_query('mortality','unknown')")

    def test_full_corpus_counts_and_stable_rank_prefixes(self):
        self.assertEqual(self.conn.execute("SELECT count(*),count(*) FILTER(WHERE title=''),count(*) FILTER(WHERE abstract='') FROM lab.papers").fetchone(),(171332,7,42140))
        for mode in ['or','and']:
            engine=PostgresSearch(mode)
            try:
                a=engine.search('dexamethasone mortality',100)
                b=engine.search('dexamethasone mortality',10)
                self.assertEqual(a[:10],b)
                self.assertEqual(len({r['document_id'] for r in a}),len(a))
                self.assertEqual(a,sorted(a,key=lambda r:(-r['score'],r['document_id'])))
                self.assertEqual(engine.search('zzzxxyyunknown',100),[])
            finally:engine.close()

if __name__=='__main__':unittest.main()
