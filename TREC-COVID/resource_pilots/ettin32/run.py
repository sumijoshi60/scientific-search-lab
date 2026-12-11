"""Run the fixed resource checks serially in fresh isolated processes."""
import json
from pathlib import Path
import subprocess
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PYTHON = ROOT/'.venv-ettin32/bin/python'


def main():
    protocol = json.loads((HERE/'protocol.json').read_text())
    results = []
    for device in protocol['devices']:
        for batch in protocol['batch_sizes']:
            target = HERE/f'{device}_batch{batch}.json'
            if target.exists():
                raise FileExistsError('Measured configuration already exists')
            log = HERE/f'{device}_batch{batch}.log'
            tick = perf_counter()
            try:
                with log.open('w') as stream:
                    process = subprocess.run([str(PYTHON),'-u',str(HERE/'worker.py'),
                        '--device',device,'--batch',str(batch)],stdout=stream,stderr=subprocess.STDOUT,
                        timeout=protocol['stop_limits']['configuration_wall_seconds'])
                row = dict(device=device,batch_size=batch,returncode=process.returncode,
                           process_wall_seconds=perf_counter()-tick)
            except subprocess.TimeoutExpired:
                row = dict(device=device,batch_size=batch,status='timeout',
                           process_wall_seconds=perf_counter()-tick)
            results.append(row)
            (HERE/'run_status.json').write_text(json.dumps(results,indent=2)+'\n')
            print(row,flush=True)
            if row.get('returncode') != 0:
                print('Stopped at first error; inspect log before continuing.',flush=True)
                return


if __name__ == '__main__':
    main()
