"""Exercise the new format through the packaged HTTP boundary on either OS."""
import math
from pathlib import Path
import sys
import tempfile
from smoke_engine import running_engine, request
from test_world_sampling import adsorption_payload

def verify(url):
    version = request(url, '/version')
    assert {'world-sampling-v1', 'structure-sites-v1'} <= set(version['capabilities'])
    raw = adsorption_payload()
    raw['simulation']['edge_lengths'] = [1, 1.1, 1.2]
    result = request(url, '/simulate', raw)
    assert result['geometry_center'] == [v/2 for v in result['edge_lengths']]
    assert len(set(result['edge_lengths'])) == 3
    assert len(result['history_times']) == 5
    assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(result['history_times'], [0,.04,.08,.12,.13]))
    assert result['species_names'] == ['A', 'M']
    assert result['site_occupancy'][0]['occupied'] == result['timeseries'][0][-1][2]
    assert result['site_occupancy'][0]['total'] > result['site_occupancy'][0]['occupied']
    print('RECTANGULAR LATTICE, EXACT SNAPSHOT INTERVALS, INDEPENDENT COUNTS AND FREE SITES VERIFIED', flush=True)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        with running_engine(Path(sys.argv[1]).resolve(), ['--port','0'], Path(work), 'world-sampling') as url:
            verify(url)
