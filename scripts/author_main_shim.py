"""Run the authors' unmodified src/main.py with wandb and dotenv replaced by inert stubs (no network, no .env)."""
import runpy
import sys
import types

src = sys.argv[1]
wandb = types.ModuleType("wandb")
dotenv = types.ModuleType("dotenv")
dotenv.load_dotenv = lambda *a, **k: False
sys.modules["wandb"] = wandb
sys.modules["dotenv"] = dotenv
sys.path.insert(0, src)
sys.argv = [f"{src}/main.py", *sys.argv[2:]]
runpy.run_path(f"{src}/main.py", run_name="__main__")
