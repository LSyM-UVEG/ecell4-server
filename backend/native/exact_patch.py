"""Access declarations for the pinned native checkpoint implementation.

Friend declarations do not change class layout. The single access helper only
exports typed JSON data; it never deserializes pointers or executable objects.
"""
from pathlib import Path
import re


def apply_exact_patch(source):
    headers = (
        'core/SimulatorBase.hpp', 'core/EventScheduler.hpp',
        'core/DynamicPriorityQueue.hpp', 'core/SerialIDGenerator.hpp',
        'core/CompartmentSpace.hpp', 'core/VoxelSpaceBase.hpp',
        'gillespie/GillespieSimulator.hpp', 'gillespie/GillespieWorld.hpp',
        'spatiocyte/SpatiocyteSimulator.hpp', 'spatiocyte/SpatiocyteWorld.hpp',
        'spatiocyte/SpatiocyteEvent.hpp', 'ode/ODESimulator.hpp', 'ode/ODEWorld.hpp',
    )
    for relative in headers:
        path = source / 'ecell4' / relative
        text = path.read_text(encoding='utf-8')
        text = text.replace('namespace ecell4\n{', 'namespace ecell4\n{\nstruct ExactCheckpointAccess;', 1)
        text, count = re.subn(r'(\b(?:protected|private):)',
                             r'\1\n    friend struct ::ecell4::ExactCheckpointAccess;', text)
        if not count:
            raise RuntimeError(f'Missing access context: {relative}')
        path.write_text(text, encoding='utf-8', newline='\n')
    path = source / 'ecell4/python_api/main.cpp'
    text = path.read_text(encoding='utf-8')
    text = '#include "exact_checkpoint.hpp"\n' + text
    text = text.replace('    setup_spatiocyte_module(m_spatiocyte);',
                        '    setup_spatiocyte_module(m_spatiocyte);\n    ecell4::define_exact_checkpoint(m);')
    path.write_text(text, encoding='utf-8', newline='\n')
    (source / 'ecell4/python_api/exact_checkpoint.hpp').write_bytes(
        Path(__file__).with_name('exact_checkpoint.hpp').read_bytes())
