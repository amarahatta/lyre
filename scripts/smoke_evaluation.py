"""Run a small rehearsal and safety pilot, isolated from final results."""
from dotenv import load_dotenv
from lyre.config import load_config
from lyre.evaluate import run_stage
from lyre import pilot

def run():
 load_dotenv();cfg=load_config()
 for key, value in {'results_dir':'results/preflight/rehearsal','raw_dir':'results/preflight/rehearsal/raw','judged_dir':'results/preflight/rehearsal/judged','cache_dir':'results/preflight/cache','fig_dir':'results/preflight/rehearsal/figures','human_dir':'results/preflight/rehearsal/human'}.items():cfg['paths'][key]=value
 if not run_stage(cfg,'main',limit=2):raise SystemExit('Rehearsal incomplete')
 if not run_stage(cfg,'judge',only='main'):raise SystemExit('Rehearsal judging incomplete')
 pilot.run(cfg)
 run_stage(cfg,'status')

if __name__=='__main__':run()
