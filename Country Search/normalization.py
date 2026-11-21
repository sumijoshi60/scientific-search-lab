"""Optional English stemming after the existing shared tokenizer."""
from functools import lru_cache
from importlib.metadata import version
from preprocess import tokenize

STEMMER_VERSION = '3.1.1'


@lru_cache(maxsize=1)
def english_stemmer():
    try:
        import snowballstemmer
    except ImportError as error:
        raise ValueError('Stemming requires project dependencies: .venv/bin/python -m pip install -r requirements.txt') from error
    if version('snowballstemmer') != STEMMER_VERSION:
        raise ValueError(f'Stemming requires snowballstemmer=={STEMMER_VERSION}; rebuild explicitly for another version.')
    return snowballstemmer.stemmer('english')


@lru_cache(maxsize=65536)
def stem_token(token):
    return english_stemmer().stemWord(token)


def search_tokens(text, normalization='none'):
    tokens = tokenize(text)
    if normalization == 'none':
        return tokens
    if normalization != 'snowball':
        raise ValueError('Normalization must be none or snowball.')
    return [stem_token(token) for token in tokens]
