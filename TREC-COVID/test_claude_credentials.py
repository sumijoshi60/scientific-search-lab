"""Offline checks using fake tokens only; no Anthropic requests."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from urllib.error import HTTPError

from claude_credentials import save_key,load_key,validate_key,check_key,MODEL

FAKE='sk-ant-api03-'+'a'*80


class ClaudeKeyChecks(unittest.TestCase):
    def test_private_storage_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{},clear=True):
            path=Path(folder)/'.env.claude';save_key(FAKE,path)
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            self.assertEqual(load_key(path),FAKE)
            with self.assertRaises(FileExistsError):save_key(FAKE,path)
            link=Path(folder)/'symlink';link.symlink_to(path)
            with self.assertRaises(OSError):load_key(link)
            os.chmod(path,0o644)
            with self.assertRaises(ValueError):load_key(path)

    def test_readonly_lookup_and_redacted_error(self):
        opener=Mock()
        opener.open.return_value=contextlib.closing(io.StringIO(json.dumps({'id':MODEL,'secret':FAKE,'account':'private'})))
        with patch('urllib.request.build_opener',return_value=opener):result=check_key(FAKE)
        self.assertTrue(result['authenticated']);self.assertNotIn(FAKE,json.dumps(result))
        request=opener.open.call_args.args[0]
        self.assertEqual(request.get_method(),'GET')
        self.assertEqual(request.full_url,'https://api.anthropic.com/v1/models/'+MODEL)
        self.assertEqual(result['inference_requests_made'],0)
        opener.open.side_effect=HTTPError(request.full_url,401,FAKE,{},None)
        with patch('urllib.request.build_opener',return_value=opener):
            with self.assertRaises(ValueError) as e:check_key(FAKE)
        self.assertNotIn(FAKE,str(e.exception));self.assertIn('401',str(e.exception))

    def test_surrounding_paste_artifacts_normalized(self):
        for value in [' '+FAKE+'\n','\u00a0'+FAKE+'\u00a0','\ufeff\u200b'+FAKE+'\u2060',
                      '"'+FAKE+'"','“'+FAKE+'”',"'"+FAKE+"'"]:
            self.assertEqual(validate_key(value),FAKE)
        #Do not assume the secret suffix alphabet; the API confirms validity.
        self.assertEqual(validate_key(FAKE+'='),FAKE+'=')
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{},clear=True):
            path=Path(folder)/'.env.claude'
            save_key(' '+FAKE+'\n',path)
            self.assertEqual(load_key(path),FAKE)

    def test_wrong_provider_masked_and_internal_whitespace_rejected(self):
        for key in ['sk-or-v1-'+'a'*64,'not-a-key','',FAKE[:20]+'…',FAKE[:20]+'...',
                    'sk-ant-oat01-'+'a'*60,FAKE[:20]+' '+FAKE[20:],FAKE+'\u200b'+'x']:
            with self.assertRaises(ValueError):validate_key(key)


if __name__=='__main__':unittest.main()
