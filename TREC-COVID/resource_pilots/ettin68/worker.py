"""Use the unchanged tested resource worker with separate pinned model assets."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))

if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--control',action='store_true')
    args,remaining = parser.parse_known_args()
    from resource_pilots.ettin32 import worker as tested
    tested.HERE = HERE/'ettin32_control' if args.control else HERE
    sys.argv = [sys.argv[0]]+remaining
    tested.main()
