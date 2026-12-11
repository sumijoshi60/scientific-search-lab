"""Private Claude Console key setup; authentication/model lookup only, no inference."""
import argparse
import getpass
import json
import os
from pathlib import Path
import stat
import sys
import urllib.error
import urllib.request

KEY_FILE=Path(__file__).resolve().parent/'.env.claude'
MODEL='claude-haiku-5-5'
API_VERSION='2026-10-21'


def validate_key(key):
    #Only normalize surrounding copy/paste artifacts. Anthropic, rather than
    #a guessed suffix regex or fixed minimum length, authenticates the secret.
    if not isinstance(key,str):raise ValueError('Paste the full secret from the Claude Console key creation dialog.')
    def trim(value):
        edge=lambda c:c.isspace() or c in '\ufeff\u200b\u2060'
        while value and edge(value[0]):value=value[1:]
        while value and edge(value[-1]):value=value[:-1]
        return value
    key=trim(key)
    for opening,closing in [('"','"'),("'","'"),('“','”'),('‘','’')]:
        if len(key)>=2 and key.startswith(opening) and key.endswith(closing):
            key=trim(key[1:-1]);break
    if not key:raise ValueError('Nothing was entered. Paste the full key at the hidden prompt and press Enter.')
    if '...' in key or '…' in key or '*' in key or '•' in key:
        raise ValueError('This looks like a masked or shortened key. Create a new key and use Copy in the creation dialog; the key-list preview is not the full secret.')
    if key.startswith('sk-ant-oat'):
        raise ValueError('This looks like a Claude Code sign-in token. Use an API key created in Claude Console instead.')
    if not key.startswith('sk-ant-'):
        raise ValueError('This is not a Claude API key. Use the full secret from Claude Console, not its name or key ID.')
    if any(ord(c)<33 or ord(c)>126 for c in key):
        raise ValueError('The key contains a space, line break or invisible character inside it. Copy the complete secret again; only surrounding whitespace is removed.')
    return key


def save_key(key,path=KEY_FILE):
    key=validate_key(key)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as stream:stream.write('ANTHROPIC_API_KEY='+key+'\n')


def load_key(path=KEY_FILE):
    value=os.environ.get('ANTHROPIC_API_KEY')
    if value:return validate_key(value)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as stream:
        info=os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode & 0o077:
            raise ValueError('The Claude key file must be owned by you with permissions600.')
        content=stream.read(4096)
    prefix='ANTHROPIC_API_KEY='
    if not content.startswith(prefix):raise ValueError('The Claude key file has an unexpected format.')
    return validate_key(content[len(prefix):].strip())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def check_key(key):
    request=urllib.request.Request('https://api.anthropic.com/v1/models/'+MODEL,
        headers={'Authorization':'Bearer '+validate_key(key),'anthropic-version':API_VERSION,
                 'Accept':'application/json'})
    try:
        with urllib.request.build_opener(NoRedirect).open(request,timeout=20) as r:data=json.load(r)
    except urllib.error.HTTPError as error:
        raise ValueError(f'Claude model-access check returned HTTP {error.code}. No inference request was made.') from None
    except (urllib.error.URLError,TimeoutError,OSError):
        raise ValueError('Could not reach the Claude API. No inference request was made.') from None
    except (ValueError,TypeError):
        raise ValueError('The Claude API returned an unexpected model response.') from None
    if not isinstance(data,dict) or not isinstance(data.get('id'),str) or not data['id'].startswith(MODEL):
        raise ValueError('The key check did not confirm the requested Haiku model. No other model was selected.')
    #Return an allowlist only; never print raw headers, account details or key.
    return dict(authenticated=True,haiku_available=True,model_id=data['id'],
                api_version=API_VERSION,inference_requests_made=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['setup','check'])
    args=parser.parse_args()
    try:
        if args.action=='setup':
            if KEY_FILE.exists() or KEY_FILE.is_symlink():
                raise ValueError('A local Claude key file already exists. Use check to verify it.')
            if not sys.stdin.isatty():
                raise ValueError('Run setup in your own Terminal for hidden entry. Do not pipe the key or pass it as an argument.')
            key=validate_key(getpass.getpass('Paste your Claude Console API key (input hidden), then press Enter: '))
            result=check_key(key)
            save_key(key)
            print('Key verified and saved privately to TREC-COVID/.env.claude (permissions600).')
        else:result=check_key(load_key())
        print(json.dumps(result,indent=2))
        print('Only a read-only model-access check was made. No generation or credit purchase occurred.')
    except FileNotFoundError:
        print('No Claude key configured. Run this script with setup.',file=sys.stderr);return 1
    except (ValueError,FileExistsError,PermissionError) as error:
        print(str(error),file=sys.stderr);return 1
    except (KeyboardInterrupt,EOFError):
        print('\nSetup cancelled; key not printed.',file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
