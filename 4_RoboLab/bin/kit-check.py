from pathlib import Path
from fast_rua.envs.robolab.kit_runtime import KitRuntime
out=Path.cwd()
kit_args=KitRuntime.KIT_ARGS+f' --portable --portable-root {out / "kit"} --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0'
runtime=KitRuntime(['--output-dir',str(out),'--headless','--enable_cameras','--device','cuda:0','--kit_args',kit_args])
with runtime.running():
 import robolab.constants
 from robolab.core.environments.config import parse_env_cfg
 from robolab.core.environments.runtime import create_env
 from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
 from robolab.registrations.droid.camera_presets import WRIST_LEFT
 from robolab.variations.camera import with_depth
 from fast_rua.envs.robolab.controller import MotionController
 for task in ('RubiksCubeTask','Stack3RubiksCubeTask'):
  auto_register_droid_abs_ik_envs(task=[task],cameras=WRIST_LEFT)
  cfg=parse_env_cfg(task,device='cuda:0',seed=0,num_envs=1)
  print('CHECKED',task,cfg.episode_length_s,cfg.decimation,cfg.sim.dt,flush=True)
