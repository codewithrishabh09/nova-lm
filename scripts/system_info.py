import platform

import torch


def main() -> None:
    print("=" * 50)
    print("NOVA-LM SYSTEM INFORMATION")
    print("=" * 50)

    print(f"Python       : {platform.python_version()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"OS           : {platform.system()} {platform.release()}")

    cuda_available = torch.cuda.is_available()

    print(f"CUDA         : {cuda_available}")

    if cuda_available:
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        print(f"CUDA version : {torch.version.cuda}")
        print(
            f"GPU memory   : "
            f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB"
        )
    else:
        print("GPU          : CPU only")


if __name__ == "__main__":
    main()