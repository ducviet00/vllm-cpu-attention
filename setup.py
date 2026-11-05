import importlib.util
import platform
import subprocess
import sys
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
import torch

ROOT_DIR = Path(__file__).resolve().parent
VLLM_CSRC_DIR = ROOT_DIR / "third_party" / "vllm" / "csrc"
VLLM_CPU_DIR = VLLM_CSRC_DIR / "cpu"


def _compiler_supports_flag(flag: str) -> bool:
    try:
        res = subprocess.run(
            ["c++", "-x", "c++", flag, "-E", "-"],
            input=b"",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def _get_compile_and_link_args() -> tuple[list[str], list[str]]:
    cxx_args = ["-O3", "-std=c++20", "-DVLLM_CPU_EXTENSION", "-DVLLM_NUMA_DISABLED"]
    link_args: list[str] = []

    if sys.platform == "darwin":
        cxx_args.extend(["-Xpreprocessor", "-fopenmp"])
    else:
        cxx_args.append("-fopenmp")
        link_args.append("-fopenmp")

    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        cxx_args.append("-mf16c")
        if torch.cpu._is_avx512_supported():
            cxx_args.extend(["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq"])
            if torch.cpu._is_avx512_bf16_supported():
                cxx_args.extend([
                    "-mamx-bf16",
                    "-mamx-tile",
                    "-mavx512bf16",
                    "-mavx512vnni",
                    "-DCPU_CAPABILITY_AMXBF16",
                ])
                if _compiler_supports_flag("-mamx-fp8"):
                    cxx_args.extend(["-mamx-fp8", "-DCPU_CAPABILITY_AMXFP8"])
        else:
            cxx_args.append("-mavx2")
    elif machine in ("aarch64", "arm64"):
        cpuinfo = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
        has_bf16 = "bf16" in cpuinfo or sys.platform == "darwin"
        march = "-march=armv8.2-a+bf16+dotprod+fp16" if has_bf16 else "-march=armv8.2-a+dotprod+fp16"
        if has_bf16:
            cxx_args.append("-DARM_BF16_SUPPORT")
        if "i8mm" in cpuinfo:
            march += "+i8mm"
            cxx_args.append("-DARM_I8MM_SUPPORT")
        cxx_args.append(march)
    elif machine.startswith(("ppc", "power")):
        cxx_args.extend(["-mvsx", "-mcpu=native", "-mtune=native"])
    elif machine.startswith("s390"):
        cxx_args.extend(["-mvx", "-mzvector", "-march=native", "-mtune=native"])
    elif machine.startswith("riscv"):
        cpuinfo = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
        vlen = 256 if "zvl256b" in cpuinfo else (128 if "zvl128b" in cpuinfo else 0)
        if vlen and "zvfbfmin" in cpuinfo:
            cxx_args.extend([f"-march=rv64gcv_zvfh_zfbfmin_zvfbfmin_zvl{vlen}b", "-mrvv-vector-bits=zvl", "-mabi=lp64d"])
        elif vlen and "zvfhmin" in cpuinfo:
            cxx_args.extend([f"-march=rv64gcv_zvfh_zvl{vlen}b", "-mrvv-vector-bits=zvl", "-mabi=lp64d"])
        else:
            cxx_args.append("-march=rv64gc")

    return cxx_args, link_args


class DispatchBuildExt(BuildExtension):
    def build_extensions(self) -> None:
        if not VLLM_CPU_DIR.exists():
            raise RuntimeError(
                f"Missing vLLM submodule at {VLLM_CPU_DIR}. "
                "Run `git submodule update --init --depth 1` first."
            )
        gen_script = VLLM_CPU_DIR / "generate_cpu_attn_dispatch.py"
        spec = importlib.util.spec_from_file_location("generate_cpu_attn_dispatch", gen_script)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        gen_dir = Path(self.build_temp) / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "cpu_attn_dispatch_generated.h").write_text(mod.generate_header_file())

        for ext in self.extensions:
            ext.include_dirs.insert(0, str(gen_dir.resolve()))
        super().build_extensions()


cxx_args, link_args = _get_compile_and_link_args()

setup(
    ext_modules=[
        CppExtension(
            name="vllm_cpu_attn._C",
            sources=[
                "csrc/bindings.cpp",
                "third_party/vllm/csrc/cpu/cpu_attn.cpp",
                "third_party/vllm/csrc/cpu/cpu_isa.cpp",
                "third_party/vllm/csrc/cpu/utils.cpp",
                "third_party/vllm/csrc/cpu/mla_decode.cpp",
            ],
            include_dirs=[
                str(VLLM_CSRC_DIR),
                str(VLLM_CPU_DIR),
            ],
            extra_compile_args={"cxx": cxx_args},
            extra_link_args=link_args,
        )
    ],
    cmdclass={"build_ext": DispatchBuildExt},
)
