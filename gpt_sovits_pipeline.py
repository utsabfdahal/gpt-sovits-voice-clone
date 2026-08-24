"""Run zero-shot inference, V2 fine-tuning, and comparison synthesis."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "GPT-SoVITS"
DATASET = ROOT / "dataset"
MANIFEST = DATASET / "gpt_sovits.list"
WAV_DIR = DATASET / "wavs"
REFERENCE_DIR = DATASET / "reference"
COMPARISON_DIR = DATASET / "comparison"
REFERENCE_AUDIO = REFERENCE_DIR / "reference.wav"
REFERENCE_TEXT = REFERENCE_DIR / "reference.txt"
TARGET_TEXT = COMPARISON_DIR / "target.txt"
EXPERIMENT = "my_voice"
SOVITS_EPOCHS = 8
GPT_EPOCHS = 10
EXP_DIR = REPO / "logs" / EXPERIMENT
TEMP_DIR = REPO / "TEMP"

PRETRAINED_DIR = REPO / "GPT_SoVITS" / "pretrained_models"
V2_DIR = PRETRAINED_DIR / "gsv-v2final-pretrained"
BASE_GPT = V2_DIR / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE_SOVITS_G = V2_DIR / "s2G2333k.pth"
BASE_SOVITS_D = V2_DIR / "s2D2333k.pth"
BERT_DIR = PRETRAINED_DIR / "chinese-roberta-wwm-ext-large"
HUBERT_DIR = PRETRAINED_DIR / "chinese-hubert-base"
SOVITS_WEIGHT_DIR = REPO / "SoVITS_weights_v2"
GPT_WEIGHT_DIR = REPO / "GPT_weights_v2"


def runtime_env(**updates: str) -> dict[str, str]:
    env = os.environ.copy()
    python_path = [str(REPO), str(REPO / "GPT_SoVITS")]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(python_path),
            "CUDA_VISIBLE_DEVICES": "0",
            "_CUDA_VISIBLE_DEVICES": "0",
            "is_half": "True",
            "version": "v2",
            "hz": "25hz",
            "language": "en_US",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:64,garbage_collection_threshold:0.8",
        }
    )
    env.update(updates)
    return env


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("\n>", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=REPO, env=env or runtime_env(), check=True)


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def preflight() -> None:
    require_files(
        [
            MANIFEST,
            REFERENCE_AUDIO,
            REFERENCE_TEXT,
            TARGET_TEXT,
            BASE_GPT,
            BASE_SOVITS_G,
            BASE_SOVITS_D,
            BERT_DIR,
            HUBERT_DIR,
        ]
    )
    code = (
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA is unavailable'; "
        "p=torch.cuda.get_device_properties(0); "
        "print(torch.__version__, torch.version.cuda, p.name, round(p.total_memory/2**30,2), 'GiB')"
    )
    run([sys.executable, "-c", code])


def merge_single_part(part_path: Path, final_path: Path, header: str | None = None) -> None:
    if not part_path.exists():
        raise FileNotFoundError(part_path)
    content = part_path.read_text(encoding="utf-8").strip()
    if not content:
        raise RuntimeError(f"Formatting produced an empty file: {part_path}")
    final_content = f"{header}\n{content}\n" if header else f"{content}\n"
    final_path.write_text(final_content, encoding="utf-8")
    part_path.unlink()


def prepare_dataset(rebuild: bool = False) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    common = {
        "inp_text": str(MANIFEST),
        "inp_wav_dir": str(WAV_DIR),
        "exp_name": EXPERIMENT,
        "opt_dir": str(EXP_DIR),
        "i_part": "0",
        "all_parts": "1",
    }

    text_path = EXP_DIR / "2-name2text.txt"
    if rebuild and text_path.exists():
        text_path.unlink()
    if not text_path.exists():
        env = runtime_env(**common, bert_pretrained_dir=str(BERT_DIR))
        run([sys.executable, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], env)
        merge_single_part(EXP_DIR / "2-name2text-0.txt", text_path)

    if rebuild:
        shutil.rmtree(EXP_DIR / "4-cnhubert", ignore_errors=True)
        shutil.rmtree(EXP_DIR / "5-wav32k", ignore_errors=True)
    env = runtime_env(**common, cnhubert_base_dir=str(HUBERT_DIR))
    run([sys.executable, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], env)

    semantic_path = EXP_DIR / "6-name2semantic.tsv"
    if rebuild and semantic_path.exists():
        semantic_path.unlink()
    if not semantic_path.exists():
        env = runtime_env(
            **common,
            pretrained_s2G=str(BASE_SOVITS_G),
            s2config_path="GPT_SoVITS/configs/s2.json",
        )
        run([sys.executable, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], env)
        merge_single_part(
            EXP_DIR / "6-name2semantic-0.tsv",
            semantic_path,
            header="item_name\tsemantic_audio",
        )

    expected = sum(1 for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip())
    counts = {
        "manifest": expected,
        "text": len(text_path.read_text(encoding="utf-8").strip().splitlines()),
        "hubert": len(list((EXP_DIR / "4-cnhubert").glob("*.pt"))),
        "wav32k": len(list((EXP_DIR / "5-wav32k").glob("*.wav"))),
        "semantic": len(semantic_path.read_text(encoding="utf-8").strip().splitlines()) - 1,
    }
    print("Formatted dataset counts:", counts)
    if any(count != expected for key, count in counts.items() if key != "manifest"):
        raise RuntimeError(f"Formatted dataset is incomplete: {counts}")


def write_sovits_config() -> Path:
    config = json.loads((REPO / "GPT_SoVITS/configs/s2.json").read_text(encoding="utf-8"))
    config["train"].update(
        {
            "batch_size": 1,
            "epochs": SOVITS_EPOCHS,
            "fp16_run": True,
            "text_low_lr_rate": 0.4,
            "pretrained_s2G": str(BASE_SOVITS_G),
            "pretrained_s2D": str(BASE_SOVITS_D),
            "if_save_latest": True,
            "if_save_every_weights": True,
            "save_every_epoch": 1,
            "gpu_numbers": "0",
            "grad_ckpt": False,
            "num_workers": 2,
        }
    )
    config["model"]["version"] = "v2"
    config["data"]["exp_dir"] = str(EXP_DIR)
    config["s2_ckpt_dir"] = str(EXP_DIR)
    config["save_weight_dir"] = str(SOVITS_WEIGHT_DIR)
    config["name"] = EXPERIMENT
    config["version"] = "v2"
    (EXP_DIR / "logs_s2_v2").mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    path = TEMP_DIR / f"{EXPERIMENT}_s2_v2_4gb.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def write_gpt_config() -> Path:
    import yaml

    path = REPO / "GPT_SoVITS/configs/s1longer-v2.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["train"].update(
        {
            "batch_size": 1,
            "epochs": GPT_EPOCHS,
            "precision": "16-mixed",
            "save_every_n_epoch": 5,
            "if_save_every_weights": True,
            "if_save_latest": True,
            "if_dpo": False,
            "half_weights_save_dir": str(GPT_WEIGHT_DIR),
            "exp_name": EXPERIMENT,
        }
    )
    config["data"]["max_sec"] = 12
    config["data"]["num_workers"] = 2
    config["pretrained_s1"] = str(BASE_GPT)
    config["train_semantic_path"] = str(EXP_DIR / "6-name2semantic.tsv")
    config["train_phoneme_path"] = str(EXP_DIR / "2-name2text.txt")
    config["output_dir"] = str(EXP_DIR / "logs_s1_v2")
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    output = TEMP_DIR / f"{EXPERIMENT}_s1_v2_4gb.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return output


def latest_weight(directory: Path, pattern: str) -> Path | None:
    candidates = list(directory.glob(pattern))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def train_models() -> tuple[Path, Path]:
    SOVITS_WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    GPT_WEIGHT_DIR.mkdir(parents=True, exist_ok=True)

    sovits = latest_weight(SOVITS_WEIGHT_DIR, f"{EXPERIMENT}_e{SOVITS_EPOCHS}_s*.pth")
    if sovits is None:
        run([sys.executable, "-s", "GPT_SoVITS/s2_train.py", "--config", str(write_sovits_config())])
        sovits = latest_weight(SOVITS_WEIGHT_DIR, f"{EXPERIMENT}_e{SOVITS_EPOCHS}_s*.pth")
    if sovits is None:
        raise RuntimeError("SoVITS training finished without producing a compact weight file")

    gpt = latest_weight(GPT_WEIGHT_DIR, f"{EXPERIMENT}-e{GPT_EPOCHS}.ckpt")
    if gpt is None:
        run([sys.executable, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(write_gpt_config())])
        gpt = latest_weight(GPT_WEIGHT_DIR, f"{EXPERIMENT}-e{GPT_EPOCHS}.ckpt")
    if gpt is None:
        raise RuntimeError("GPT training finished without producing a compact weight file")

    print("Fine-tuned SoVITS:", sovits)
    print("Fine-tuned GPT:", gpt)
    return gpt, sovits


def synthesize(name: str, gpt_model: Path, sovits_model: Path, force: bool = False) -> Path:
    output = COMPARISON_DIR / f"{name}.wav"
    if output.exists() and not force:
        print(f"Using existing {output}")
        return output

    temp_output = COMPARISON_DIR / f".{name}"
    shutil.rmtree(temp_output, ignore_errors=True)
    temp_output.mkdir(parents=True)
    command = [
        sys.executable,
        "-s",
        "GPT_SoVITS/inference_cli.py",
        "--gpt_model",
        str(gpt_model),
        "--sovits_model",
        str(sovits_model),
        "--ref_audio",
        str(REFERENCE_AUDIO),
        "--ref_text",
        str(REFERENCE_TEXT),
        "--ref_language",
        "英文",
        "--target_text",
        str(TARGET_TEXT),
        "--target_language",
        "英文",
        "--output_path",
        str(temp_output),
    ]
    run(command, runtime_env(gpt_path=str(gpt_model), sovits_path=str(sovits_model)))
    produced = temp_output / "output.wav"
    if not produced.exists():
        raise RuntimeError(f"Inference did not produce {produced}")
    shutil.move(str(produced), output)
    shutil.rmtree(temp_output)
    print("Wrote", output)
    return output


def verify_outputs() -> None:
    run([sys.executable, str(ROOT / "verify_gpt_sovits_outputs.py")])


def serve() -> None:
    gpt = latest_weight(GPT_WEIGHT_DIR, f"{EXPERIMENT}-e{GPT_EPOCHS}.ckpt")
    sovits = latest_weight(SOVITS_WEIGHT_DIR, f"{EXPERIMENT}_e{SOVITS_EPOCHS}_s*.pth")
    require_files([gpt, sovits] if gpt and sovits else [])
    if gpt is None or sovits is None:
        raise RuntimeError("Train the models before starting the fine-tuned WebUI")
    env = runtime_env(gpt_path=str(gpt), sovits_path=str(sovits), infer_ttswebui="9872")
    run([sys.executable, "GPT_SoVITS/inference_webui.py", "en"], env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["all", "zero-shot", "prepare", "train", "fine-tuned", "verify", "serve"],
        default="all",
    )
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--force-inference", action="store_true")
    args = parser.parse_args()

    preflight()
    if args.stage in {"all", "zero-shot"}:
        synthesize("zero_shot", BASE_GPT, BASE_SOVITS_G, args.force_inference)
    if args.stage in {"all", "prepare"}:
        prepare_dataset(args.rebuild_features)
    if args.stage in {"all", "train"}:
        train_models()
    if args.stage in {"all", "fine-tuned"}:
        gpt = latest_weight(GPT_WEIGHT_DIR, f"{EXPERIMENT}-e{GPT_EPOCHS}.ckpt")
        sovits = latest_weight(SOVITS_WEIGHT_DIR, f"{EXPERIMENT}_e{SOVITS_EPOCHS}_s*.pth")
        if gpt is None or sovits is None:
            raise RuntimeError("Fine-tuned weights are missing; run --stage train first")
        synthesize("fine_tuned", gpt, sovits, args.force_inference)
    if args.stage in {"all", "verify"}:
        verify_outputs()
    if args.stage == "serve":
        serve()


if __name__ == "__main__":
    main()