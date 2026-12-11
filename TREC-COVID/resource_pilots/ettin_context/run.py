"""Run one isolated configuration at a time, retaining failures and logs."""
import json
from pathlib import Path
import subprocess
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

if __name__=='__main__':
    protocol = json.loads((HERE/'protocol.json').read_text())
    status = []
    for name in protocol['configurations']:
        if (HERE/f'{name}.json').exists():raise FileExistsError('Configuration already measured')
        tick = perf_counter()
        try:
            with (HERE/f'{name}.log').open('w') as stream:
                result = subprocess.run([str(ROOT/'.venv-ettin32/bin/python'),'-u',str(HERE/'worker.py'),
                    '--configuration',name],stdout=stream,stderr=subprocess.STDOUT,
                    timeout=protocol['common']['worker_wall_limit_seconds'])
            row = dict(configuration=name,returncode=result.returncode,wall_seconds=perf_counter()-tick)
        except subprocess.TimeoutExpired:
            row = dict(configuration=name,status='timeout',wall_seconds=perf_counter()-tick)
        status.append(row)
        (HERE/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(row,flush=True)
        if row.get('returncode')!=0:
            print('Stopped at first error; inspect before continuing.',flush=True)
            break
