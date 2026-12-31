"""go.py plan.json out.json [seconds]: the entries of a plan one after the other (card80.main); says when another program was on the card before or after"""
import sys, json, os, subprocess, card80 as c
def others(): return [int(x) for x in subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.split() if x.isdigit() and int(x) != os.getpid()]
a = others(); c.main(json.load(open(sys.argv[1])), float(sys.argv[3]) if len(sys.argv) > 3 else 48, sys.argv[2]); b = others(); print('others on the card before/after:', a, b)
