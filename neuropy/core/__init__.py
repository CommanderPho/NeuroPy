from importlib import import_module

# Lazy re-exports: importing neuropy.core.<submodule> must not pull ratemap plotting / matplotlib.
_LAZY_ATTRS = {
    'Epoch': ('.epoch', 'Epoch'),
    'Position': ('.position', 'Position'),
    'DataWriter': ('.datawriter', 'DataWriter'),
    'Neurons': ('.neurons', 'Neurons'),
    'BinnedSpiketrain': ('.neurons', 'BinnedSpiketrain'),
    'Mua': ('.neurons', 'Mua'),
    'NeuronType': ('.neuron_identities', 'NeuronType'),
    'Shank': ('.probe', 'Shank'),
    'Probe': ('.probe', 'Probe'),
    'ProbeGroup': ('.probe', 'ProbeGroup'),
    'Signal': ('.signal', 'Signal'),
    'Ratemap': ('.ratemap', 'Ratemap'),
    'Animal': ('.animal', 'Animal'),
    'Laps': ('.laps', 'Laps'),
    'FlattenedSpiketrains': ('.flattened_spiketrains', 'FlattenedSpiketrains'),
    'ClusterlessSpikeEvents': ('.clusterless_spike_events', 'ClusterlessSpikeEvents'),
    'CLUSTERLESS_SPIKE_EVENTS_FILE_VERSION': ('.clusterless_spike_events', 'CLUSTERLESS_SPIKE_EVENTS_FILE_VERSION'),
    'default_clusterless_spike_events_path': ('.clusterless_spike_events', 'default_clusterless_spike_events_path'),
    'load_clusterless_spike_events': ('.clusterless_spike_events', 'load_clusterless_spike_events'),
    'save_clusterless_spike_events': ('.clusterless_spike_events', 'save_clusterless_spike_events'),
}

__all__ = list(_LAZY_ATTRS.keys())


def __getattr__(name: str):
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS))
