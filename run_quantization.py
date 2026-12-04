"""
Root command-line runner for ViT/DeiT quantization configuration.
"""

from vit_quantization.cli import main


if __name__ == "__main__":
    try:
        main()
    finally:
        # Measure in the evaluation process, which owns the CUDA allocations.
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            try:
                for device in range(torch.cuda.device_count()):
                    allocated = torch.cuda.max_memory_allocated(device) / 1024**3
                    reserved = torch.cuda.max_memory_reserved(device) / 1024**3
                    print(
                        "GPU {} peak PyTorch memory: allocated={:.3f} GiB, reserved={:.3f} GiB".format(
                            device, allocated, reserved,
                        ), flush=True,
                    )
            except Exception as error:
                print("GPU memory statistics unavailable: {}".format(error), flush=True)
