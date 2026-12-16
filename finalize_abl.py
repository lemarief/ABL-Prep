"""Export minimal ABL forcing products from the internal daily work files."""
from pathlib import Path
import argparse
import os
import tempfile

COORDS = ('time', 'lat', 'lon', 'ght')
COMMON = ('uwnd', 'vwnd', 'humi', 'tpot', 'patm')
FIELDS = {'ABL1d': COMMON + ('uhpg', 'vhpg'),
          'ABL3d': COMMON + ('exnr', 'rhom', 'sst', 'avm', 'avt')}
DIAGNOSTICS = ('tke', 'z0', 'ustar', 'bulk_wind', 'cd', 'ch', 'ce', 'mxlm', 'mxld')


def export_file(source, destination, fields, mode, overwrite=False):
    from netCDF4 import Dataset
    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    if Path(source).resolve() == destination.resolve():
        raise ValueError('Source and destination must differ')
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix='.nc', dir=destination.parent)
    os.close(fd)
    try:
        with Dataset(source) as src, Dataset(temporary, 'w', format='NETCDF4') as dst:
            mapping = {name: ('sp' if name == 'patm' else name) for name in COORDS + tuple(fields)}
            missing = set(mapping.values()) - set(src.variables)
            if missing:
                raise KeyError(f'{source}: missing {sorted(missing)}')
            if len(src.dimensions['time']) == 0:
                raise ValueError(f'{source}: empty time dimension')
            for name in dict.fromkeys(d for s in mapping.values() for d in src[s].dimensions):
                dim = src.dimensions[name]
                dst.createDimension(name, None if dim.isunlimited() else len(dim))
            dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
            dst.abl_mode = mode
            dst.title = f'{mode} ERA5 ' + ('turbulence diagnostics' if tuple(fields) == DIAGNOSTICS else 'forcing')
            if mode == 'ABL1d' and 'horizontal_pressure_forcing' not in src.ncattrs():
                raise ValueError('Missing horizontal_pressure_forcing metadata')
            for name, original in mapping.items():
                var = src[original]
                var.set_auto_maskandscale(False)
                attrs = {k: var.getncattr(k) for k in var.ncattrs()}
                kwargs = {}
                if '_FillValue' in attrs:
                    kwargs['fill_value'] = attrs.pop('_FillValue')
                filters = var.filters() or {}
                if filters.get('zlib'):
                    kwargs.update(zlib=True, complevel=filters['complevel'], shuffle=filters['shuffle'])
                out = dst.createVariable(name, var.datatype, var.dimensions, **kwargs)
                out.setncatts(attrs)
                out.set_auto_maskandscale(False)
                if var.dimensions and var.dimensions[0] == 'time':
                    for i in range(var.shape[0]):
                        out[i, ...] = var[i, ...]
                else:
                    out[...] = var[...]
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f'Exported {destination}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--mode', choices=FIELDS, required=True)
    p.add_argument('--diagnostics', type=Path)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.diagnostics and a.mode != 'ABL3d':
        p.error('--diagnostics requires ABL3d')
    export_file(a.source, a.destination, FIELDS[a.mode], a.mode, a.overwrite)
    if a.diagnostics:
        export_file(a.source, a.diagnostics, DIAGNOSTICS, a.mode, a.overwrite)


if __name__ == '__main__':
    main()
