"""Offline checks of secret storage and error redaction, using fake tokens."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from openrouter_credentials import save_key,load_key,check_key

FAKE = 'sk-or-v1-'+'0'*64


class CredentialChecks(unittest.TestCase):
    def test_private_storage_no_overwrite_and_no_symlinks(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{},clear=True):
            path = Path(folder)/'.env.openrouter'
            save_key(FAKE,path)
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            self.assertEqual(load_key(path),FAKE)
            with self.assertRaises(FileExistsError):save_key(FAKE,path)
            link = Path(folder)/'link'
            link.symlink_to(path)
            with self.assertRaises(OSError):load_key(link)
            os.chmod(path,0o644)
            with self.assertRaises(ValueError):load_key(path)

    def test_allowlisted_response_and_errors_do_not_leak_token(self):
        body = '{"data":{"label":"sensitive-label","key":"'+FAKE+'","free_model_daily_requests":{"remaining":5,"unwanted":"secret"}}}'
        opener = unittest.mock.Mock()
        opener.open.return_value = contextlib.closing(io.StringIO(body))
        with patch('urllib.request.build_opener',return_value=opener):
            result = check_key(FAKE)
        self.assertEqual(result,dict(authenticated=True,free_model_daily_requests={'remaining':5},model_requests_made=0))
        opener.open.side_effect = HTTPError('https://openrouter.ai/api/v1/key',401,FAKE,{},None)
        with patch('urllib.request.build_opener',return_value=opener):
            with self.assertRaises(ValueError) as captured:check_key(FAKE)
        self.assertNotIn(FAKE,str(captured.exception))
        self.assertIn('401',str(captured.exception))


if __name__=='__main__':
    unittest.main()
