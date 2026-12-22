"""read.py SETTING BOOK FIRST LAST TAG [SEED]: the first Haiku read (called by run.sh). CHAPTERS, DIRECT, LEAN_ONE, MODEL and CLI_ENV come from the environment."""
import sys,os,asyncio,argparse
sys.path.insert(0,'scripts/ai_eval')
import haiku_cli_eval as H
setting,book,first,last,tag=sys.argv[1:6]; seed=sys.argv[6] if len(sys.argv)>6 else None
effort,think=setting.split('-')          # e.g. medium-on
orig=H.LeanCLI.turn
async def turn(self,system,*a,**k):
    k['effort']=effort; system+=os.environ.get('DIRECT',''); a=(system,)+a; return await orig(self,*a,**k)
H.LeanCLI.turn=turn
import haiku_lean as L, dataclasses
if os.environ.get('LEAN_ONE'):
    _j=L.LeanRun.__init__
    def init1(self,ins,rt,chapters,sink,lean,*a,**k): _j(self,ins,rt,chapters,sink,dataclasses.replace(lean,one_turn=True),*a,**k)
    L.LeanRun.__init__=init1
if os.environ.get('LEAN_RULES')=='0':
    _i=L.LeanRun.__init__
    def init(self,ins,rt,chapters,sink,lean,*a,**k): _i(self,ins,rt,chapters,sink,dataclasses.replace(lean,rules=False),*a,**k)
    L.LeanRun.__init__=init
os.environ['LEAN_KEEP_REPLIES']=f'downloads/ai_eval/haiku-cli/{book}.{tag}.replies.jsonl'
sys.argv=['x','--lean','--no-effort-low','--model',os.environ.get('MODEL','claude-haiku-5-5'),'--book',book,'--first',first,'--last',last,'--tag',tag,'--chapters',os.environ['CHAPTERS']]+(['--think'] if think=='on' else [])+(['--seed',seed] if seed else [])+[x for kv in os.environ.get('CLI_ENV','').split(',') if kv for x in ('--env',kv)]
H.main()
