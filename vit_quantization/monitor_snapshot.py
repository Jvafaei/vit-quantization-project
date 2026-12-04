"""Pack tiny quantizer observations into one host transfer per device."""
import torch


class _PackedSnapshot:
    def __init__(self):
        self.parts = {}
        self.lengths = {}
        self.host = {}

    def add(self, tensor):
        value = tensor.detach().reshape(-1)
        device = value.device
        start = self.lengths.get(device, 0)
        self.parts.setdefault(device, []).append(value.to(dtype=torch.float64))
        self.lengths[device] = start + value.numel()
        return device, start, start + value.numel()

    @staticmethod
    def _transfer(parts):
        # The single blocking GPU-to-CPU read for this device in this batch.
        return torch.cat(parts).cpu().tolist()

    def collect(self):
        self.host = {device:self._transfer(parts) for device,parts in self.parts.items()}

    def read(self, reference):
        device,start,end = reference
        return self.host[device][start:end]

    def scalar(self, reference):
        values = self.read(reference)
        if len(values) != 1:raise ValueError('Expected scalar monitor observation')
        return values[0]

    def add_scale(self, module, name):
        buffer = self.add(getattr(module,name))
        learned = getattr(module,'learned_scales',{})
        if name not in learned:return buffer,None,None
        scale = learned[name]
        return buffer,self.add(scale.initialized),self.add(scale.effective_value())

    def read_scale(self, references):
        buffer,initialized,learned = references
        return self.read(learned if initialized is not None and self.scalar(initialized) else buffer)


def capture_quantizer_values(modules, activation_modules, channel_index, allow_uninitialized, stage):
    snapshot = _PackedSnapshot()
    layernorm, activations = [], []
    active = lambda module: stage is None or any(p.requires_grad for p in module.parameters())
    # No CUDA scalar reads or branching on tensor values while constructing the packet.
    with torch.no_grad():
        for _,_,path,module in modules:
            if not active(module):
                layernorm.append(None)
                continue
            theta = snapshot.add(module.channel_exponents[channel_index]) if module.channel_exponents.numel() > channel_index else None
            layernorm.append((path,snapshot.add(module.shared_initialized),
                              snapshot.add_scale(module,'shared_scaling_factor'),theta,
                              2**module.exponent_bitwidth-1))
        for kind,_,path,module in activation_modules:
            name = 'softmax_output_scaling_factor' if kind == 'softmax' else 'scaling_factor'
            # Shape metadata can be read without synchronizing the device.
            shape = getattr(module,name).numel()
            if not active(module):
                activations.append((path,shape,None,None))
                continue
            counter = 'softmax_output_runtime_calibration_steps' if kind == 'softmax' else 'runtime_calibration_steps'
            activations.append((path,shape,snapshot.add(getattr(module,counter)),snapshot.add_scale(module,name)))
        snapshot.collect()
    values,exponents,thetas = [],[],[]
    for entry in layernorm:
        if entry is None:
            values.append(None);exponents.append(None);thetas.append(None)
            continue
        path,initialized,scale,theta,maximum = entry
        if not snapshot.scalar(initialized):
            if not allow_uninitialized:raise RuntimeError(f'{path}: shared scale has not initialized')
            values.append(None);exponents.append(None);thetas.append(None)
            continue
        if theta is None:raise ValueError(f'{path}: channel {channel_index+1} is unavailable')
        scale_values = snapshot.read_scale(scale)
        if len(scale_values) != 1:raise ValueError(f'{path}: common scale must be scalar')
        value = snapshot.scalar(theta)
        # Python and PyTorch both use ties-to-even rounding. Clip also handles infinities.
        exponent = 0 if value <= 0 else maximum if value >= maximum else round(value)
        values.append(scale_values[0]);exponents.append(int(exponent));thetas.append(value)
    activation_scales, sizes = {},{}
    for path,size,counter,scale in activations:
        observed = snapshot.read_scale(scale) if counter is not None and snapshot.scalar(counter) else None
        activation_scales[path] = observed
        sizes[path] = len(observed) if observed is not None else size
    return values,exponents,thetas,activation_scales,sizes
