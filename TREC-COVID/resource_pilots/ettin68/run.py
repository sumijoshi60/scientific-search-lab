"""Serial fresh-process runs for 68M, then matched current-32M controls."""
import json
from pathlib import Path
import subprocess
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


if __name__=='__main__':
    protocol = json.loads((HERE/'protocol.json').read_text())
    tasks = [(False,device,batch) for device in protocol['devices'] for batch in protocol['batch_sizes']]
    tasks += [(True,'cpu',4),(True,'mps',8)]
    status = []
    for control,device,batch in tasks:
        folder = HERE/'ettin32_control' if control else HERE
        if (folder/f'{device}_batch{batch}.json').exists():raise FileExistsError('Measurement already present')
        command = [str(ROOT/'.venv-ettin32/bin/python'),'-u',str(HERE/'worker.py'),
                   '--device',device,'--batch',str(batch)]
        if control:command.append('--control')
        tick = perf_counter()
        try:
            with (folder/f'{device}_batch{batch}.log').open('w') as log:
                result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                        timeout=protocol['stop_limits']['configuration_wall_seconds'])
            row = dict(model='ettin32_control' if control else 'ettin68',device=device,batch=batch,
                       returncode=result.returncode,wall_seconds=perf_counter()-tick)
        except subprocess.TimeoutExpired:
            row = dict(model='ettin32_control' if control else 'ettin68',device=device,batch=batch,
                       status='timeout',wall_seconds=perf_counter()-tick)
        status.append(row)
        (HERE/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(row,flush=True)
        if row.get('returncode')!=0:
            print('Stopped at first error for inspection; no further model runs.',flush=True)
            break
