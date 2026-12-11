"""Pilot-specific Sonnet pricing and conservative spending reservations."""
from decimal import Decimal

INPUT_RATE=Decimal('2')/1_000_000
OUTPUT_RATE=Decimal('10')/1_000_000
MAX_INPUT=25000
MAX_OUTPUT=1024
CAP=Decimal('0.65')


class Budget:
    def __init__(self):self.calls=0;self.reserved=Decimal(0)

    def authorize(self,counted_input):
        if not isinstance(counted_input,int) or not 0<counted_input<=20000:
            raise ValueError('Token count outside conservative Sonnet pilot bounds')
        amount=MAX_INPUT*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE
        if self.calls>=10 or self.reserved+amount>CAP:
            raise ValueError('Sonnet pilot request or spending reservation cap reached')
        self.calls+=1;self.reserved+=amount
        return str(amount)


def usage_cost(usage):
    if any(usage.get(k,0) for k in ['cache_creation_input_tokens','cache_read_input_tokens']):
        raise ValueError('Unexpected cache billing; stop for inspection')
    a,b=usage.get('input_tokens'),usage.get('output_tokens')
    if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<=MAX_INPUT or not 0<=b<=MAX_OUTPUT:
        raise ValueError('Usage outside reserved Sonnet pilot bounds')
    return a*INPUT_RATE+b*OUTPUT_RATE
