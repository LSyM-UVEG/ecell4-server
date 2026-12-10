"""Exercise the complete packaged HTTP and standalone Python paths."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import numpy as np
from smoke_engine import running_engine, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_geometry import CURVED_SOURCE, PATH_SOURCE


def verify(url):
    assert 'filament-path-v1' in request(url, '/version')['capabilities']
    payload=json.loads((Path(__file__).parent/'fixtures/filament_path.json').read_text())
    generated=request(url, '/generate_script', payload)['code']
    assert 'FilamentPathGeometry' in generated and 'Union(' not in generated
    result=request(url, '/simulate', payload, timeout=120)
    scope={'np':np}; exec(CURVED_SOURCE+PATH_SOURCE,scope)
    params=payload['structures'][0]['shape']['params']
    geometry=scope['FilamentPathGeometry'](result['geometry_center'], params['thickness'],params['segments'],np.eye(3))
    assert len(result['positions_history'])==21
    for frame in result['positions_history']:
        assert len(frame['Citosol'])==150 and len(frame['Membrana'])==100
        assert np.all(geometry.distances(frame['Citosol'])<=1e-10)
        distances=geometry.distances(frame['Membrana'])
        assert np.all(distances<=1e-10) and np.all(distances>=-2*result['voxel_radius']-1e-10)
    for name in ['Citosol','Membrana']:
        assert result['positions_history'][0][name]!=result['positions_history'][-1][name]
    # Adsorption/desorption must couple the same cytoplasm and its only membrane.
    reacting=copy.deepcopy(payload)
    reacting['structure_sites']=[dict(id='sites', name='Filamento_surface', location='Filamento',dimension=2)]
    reacting['reactions']=[dict(id='bind',reactants=['sites','Citosol'],products=['Membrana'],k=.05),
                           dict(id='release',reactants=['Membrana'],products=['Citosol'],k=.5)]
    reaction_result=request(url,'/simulate',reacting,timeout=120)
    assert all(len(f['Citosol'])+len(f['Membrana'])==250 for f in reaction_result['positions_history'])
    assert len(reaction_result['positions_history'][-1]['Citosol'])!=150
    print('FILAMENT PATH: HTTP, geometry, two diffusion domains, conservation and membrane exchange verified',flush=True)
    return result


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as work:
        with running_engine(Path(sys.argv[1]).resolve(), ['--port','0'], Path(work), 'filament-path') as url:
            verify(url)
