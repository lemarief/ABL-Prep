"""Run the existing ERA5 remapping and selected ABL postprocessing workflow."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from abl_config import stage_config
from finalize_abl import FIELDS, DIAGNOSTICS, export_file

ROOT = Path(__file__).resolve().parent


def read_config(path):
    return json.loads(path.read_text())


def absolute(base, value):
    return (base / Path(value).expanduser()).resolve()


def run_stage(script, config, work, name):
    path = work / (name + '.json')
    path.write_text(json.dumps(config, indent=2))
    subprocess.run([sys.executable, '-u', str(script), str(path)], cwd=script.parent, check=True)


def prepare(config_path):
    config_path = Path(config_path).resolve()
    cfg = read_config(config_path)
    base = config_path.parent
    mode = cfg['mode']
    if mode not in FIELDS:
        raise ValueError('mode must be ABL1d or ABL3d')
    output = absolute(base, cfg['paths']['output_dir'])
    overwrite = cfg['output'].get('overwrite', False)
    diagnostics = mode == 'ABL3d' and cfg['ABL3d'].get('write_diagnostics', False)
    remap = stage_config(config_path, 'remap')
    if mode == 'ABL1d':
        post = stage_config(config_path, 'pressure')
        post['pressure_gradient']['overwrite'] = False
        script = ROOT / 'remap/diagnose_hpg_or_ugeos.py'
    else:
        post = stage_config(config_path, 'turbulence')
        for key in ('bulk_library', 'tke_library'):
            if not Path(post[key]).is_file():
                raise FileNotFoundError(f'{post[key]}: compile libraries in turb/ first')
        script = ROOT / 'turb/add_turbulence_to_abl_era5.py'
    grid = stage_config(config_path, 'grid')
    subprocess.run([sys.executable, str(ROOT / 'vgrid/vgrid.py'), str(config_path)], check=True)
    output.mkdir(parents=True, exist_ok=True)
    # Isolate each run from stale files and preserve the original configurations.
    with tempfile.TemporaryDirectory(prefix='.abl-work-', dir=output) as directory:
        work = Path(directory)
        remap.setdefault('output', {}).update(directory=str(work), filename_prefix='ABL_ERA5_WORK')
        run_stage(ROOT / 'remap/era5_to_abl.py', remap, work, 'remap')
        files = sorted(work.glob('ABL_ERA5_WORK_y????m??d??.nc'))
        if not files:
            raise RuntimeError('Remapping produced no daily work files')
        jobs = []
        for source in files:
            tag = source.stem.removeprefix('ABL_ERA5_WORK_')
            jobs.append((source, output / f'{mode}_ERA5_{tag}.nc', FIELDS[mode]))
            if diagnostics:
                jobs.append((source, output / f'ABL3d_DIAG_ERA5_{tag}.nc', DIAGNOSTICS))
        if not overwrite:
            for _, destination, _ in jobs:
                if destination.exists():
                    raise FileExistsError(destination)
        post.update(input_dir=str(work), file_pattern='ABL_ERA5_WORK_y????m??d??.nc')
        run_stage(script, post, work, 'postprocess')
        for source, destination, fields in jobs:
            export_file(source, destination, fields, mode, overwrite)
        if cfg["output"].get("keep_intermediate_files", False):
            import shutil
            retained = Path(tempfile.mkdtemp(prefix="abl-work-", dir=output))
            for source in files:
                shutil.copy2(source, retained / source.name)
            print(f"Work files retained in {retained}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    prepare(args.config)


if __name__ == '__main__':
    main()
