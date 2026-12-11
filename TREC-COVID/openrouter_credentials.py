"""Private local key setup and read-only authentication check; no model calls."""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import stat
import sys
import urllib.error
import urllib.request

KEY_FILE = Path(__file__).resolve().parent/'.env.openrouter'


def validate_key(key):
    if not re.fullmatch(r'sk-or-v1-[0-9a-f]{64}',key):
        raise ValueError('Expected an OpenRouter API key. Copy it without quotes or spaces.')
    return key


def save_key(key,path=KEY_FILE):
    validate_key(key)
    # Exclusive creation refuses existing files and symlinks; permissions apply
    # before any credential bytes are written.
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as stream:
        stream.write('OPENROUTER_API_KEY='+key+'\n')


def load_key(path=KEY_FILE):
    value = os.environ.get('OPENROUTER_API_KEY')
    if value:
        return validate_key(value)
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode & 0o077:
            raise ValueError('The local key file must be owned by you with permissions600.')
        content = stream.read(4096)
    prefix = 'OPENROUTER_API_KEY='
    if not content.startswith(prefix):
        raise ValueError('The local key file has an unexpected format.')
    return validate_key(content[len(prefix):].strip())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None  #Never forward a credential to a redirected destination.


def check_key(key):
    request = urllib.request.Request('https://openrouter.ai/api/v1/key',
        headers={'Authorization':'Bearer '+validate_key(key),'Accept':'application/json'})
    try:
        with urllib.request.build_opener(NoRedirect).open(request,timeout=20) as response:
            data = json.load(response)['data']
    except urllib.error.HTTPError as error:
        raise ValueError(f'OpenRouter key check returned HTTP {error.code}. No model request was made.') from None
    except (urllib.error.URLError,TimeoutError,OSError):
        raise ValueError('Could not reach OpenRouter for the key check. No model request was made.') from None
    except (ValueError,KeyError,TypeError):
        raise ValueError('OpenRouter returned an unexpected key-check response.') from None
    #Allowlist output fields: never return the raw response, key label or token.
    quota = data.get('free_model_daily_requests')
    safe_quota = {k:quota[k] for k in ('used','limit','remaining') if k in quota} if isinstance(quota,dict) else None
    return dict(authenticated=True,free_model_daily_requests=safe_quota,
                model_requests_made=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['setup','check'])
    args = parser.parse_args()
    try:
        if args.action=='setup':
            if KEY_FILE.exists() or KEY_FILE.is_symlink():
                raise ValueError('A local key file already exists. Run this script with check instead.')
            if not sys.stdin.isatty():
                raise ValueError('Run setup in your own Terminal for hidden key entry. Do not pipe or pass the key as an argument.')
            key = validate_key(getpass.getpass('Paste your OpenRouter key (input hidden), then press Enter: '))
            report = check_key(key)
            save_key(key)
            print('Key verified and saved privately to TREC-COVID/.env.openrouter (permissions600).')
        else:
            report = check_key(load_key())
        print(json.dumps(report,indent=2))
        print('No inference, credit purchase or paid request was made.')
    except FileNotFoundError:
        print('No local key configured. Run this script with setup.',file=sys.stderr)
        return 1
    except (ValueError,FileExistsError,PermissionError) as error:
        print(str(error),file=sys.stderr)
        return 1
    except (KeyboardInterrupt,EOFError):
        print('\nSetup cancelled; key not printed.',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
