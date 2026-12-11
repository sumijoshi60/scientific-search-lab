"""Explicit separate free alternative after Gemma's shared pool rejected all calls."""
import run_gemma_top20_pilot as pilot

if __name__=='__main__':
    #Reuse exactly the same fixed protocol and prompt in a separate process.
    #No random router, paid fallback, or mixing models within a run.
    pilot.MODEL = 'nvidia/nemotron-3.5-super-vl:free'
    pilot.OUT = pilot.ROOT/'resource_pilots/llm_nemotron_top20_v1'
    pilot.main()
